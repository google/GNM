# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared cache, staging, download, and verification helpers for checkpoints."""

import hashlib
import http.client
import os
import pathlib
import secrets
import shutil
import tarfile
import tempfile
from typing import BinaryIO
import urllib.error
import urllib.request

from absl import logging
from etils import epath
from gnm.prediction.models import catalog

_MAX_UNIQUE_NAME_ATTEMPTS = 100


def get_default_prediction_cache_dir() -> epath.Path:
  """Returns the default local cache directory for prediction checkpoints."""
  if env_pred_cache := os.getenv('GNM_PREDICTION_CACHE_DIR'):
    return epath.Path(env_pred_cache)
  if env_cache := os.getenv('GNM_CACHE_DIR'):
    return epath.Path(env_cache) / 'prediction'
  if xdg_cache := os.getenv('XDG_CACHE_HOME'):
    return epath.Path(xdg_cache) / 'gnm' / 'prediction'
  return epath.Path(pathlib.Path('~/.cache/gnm/prediction').expanduser())


def is_checkpoint_ready(
    checkpoint_dir: epath.Path,
    model_format: catalog.ModelFormat,
) -> bool:
  """Returns whether the checkpoint directory contains complete files."""
  if not (checkpoint_dir / 'metadata.json').exists():
    return False
  if model_format == catalog.ModelFormat.SAVED_MODEL:
    return (checkpoint_dir / 'saved_model.pb').exists()
  return len(list(checkpoint_dir.glob('*.tflite'))) == 1


def verify_sha256(file_path: epath.Path, expected_sha256: str) -> None:
  """Verifies that the SHA-256 checksum of file_path matches expected_sha256."""
  hasher = hashlib.sha256()
  with file_path.open('rb') as f:
    for chunk in iter(lambda: f.read(64 * 1024), b''):
      hasher.update(chunk)
  actual_sha256 = hasher.hexdigest()
  if actual_sha256.lower() == expected_sha256.lower():
    return
  raise ValueError(
      f'SHA-256 checksum mismatch for {file_path}: expected'
      f' {expected_sha256}, got {actual_sha256}'
  )


def copy_file_streaming(source_path: epath.Path, dest_path: epath.Path) -> None:
  """Copies `source_path` to `dest_path` using streaming I/O."""
  with source_path.open('rb') as src_f, dest_path.open('wb') as dst_f:
    shutil.copyfileobj(src_f, dst_f)


def _random_sibling_path(path: epath.Path, kind: str) -> epath.Path:
  """Returns a random hidden `.<name>.<kind>.<hex>` path beside `path`."""
  return path.parent / f'.{path.name}.{kind}.{secrets.token_hex(8)}'


def _create_exclusive_temp_file(
    destination: epath.Path,
) -> tuple[epath.Path, BinaryIO]:
  """Exclusively creates a randomly named temp file beside `destination`.

  Unlike `tempfile.NamedTemporaryFile`, which always uses mode 0600, the file
  is created with mode 0666 filtered by the process umask, so the cached file
  gets the same permissions as any other file the user creates (0644 under
  umask 022, 0664 for a group-shared cache under umask 002). `O_CREAT | O_EXCL`
  makes creation fail instead of following or truncating a pre-existing file or
  symlink at the chosen path.

  Args:
    destination: Final destination path; the temp file is created in its
      parent directory.

  Returns:
    Tuple of the temp file path and a binary file object open for writing.

  Raises:
    FileExistsError: If no unused temp file name could be found.
  """
  flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_BINARY', 0)
  for _ in range(_MAX_UNIQUE_NAME_ATTEMPTS):
    temp_path = _random_sibling_path(destination, 'tmp')
    try:
      fd = os.open(temp_path, flags, 0o666)
    except FileExistsError:
      continue
    return temp_path, os.fdopen(fd, 'wb')
  raise FileExistsError(
      f'Could not create a unique temporary file next to {destination}.'
  )


def _create_exclusive_dir(target_dir: epath.Path, kind: str) -> epath.Path:
  """Exclusively creates a randomly named directory beside `target_dir`.

  Unlike `tempfile.mkdtemp`, which always uses mode 0700, the directory is
  created with mode 0777 filtered by the process umask. This matters because
  the staging directory is renamed into place as the cached checkpoint
  directory, which must stay traversable in shared caches.

  Args:
    target_dir: Directory whose parent receives the new directory.
    kind: Short label embedded in the directory name (e.g. `'staging'`).

  Returns:
    Path of the newly created, empty directory.

  Raises:
    FileExistsError: If no unused directory name could be found.
  """
  for _ in range(_MAX_UNIQUE_NAME_ATTEMPTS):
    dir_path = _random_sibling_path(target_dir, kind)
    try:
      os.mkdir(dir_path, 0o777)
    except FileExistsError:
      continue
    return dir_path
  raise FileExistsError(
      f'Could not create a unique {kind} directory next to {target_dir}.'
  )


def download_file(
    url: str,
    destination: epath.Path,
    timeout: int = 120,
    *,
    expected_sha256: str | None = None,
) -> epath.Path:
  """Downloads a remote file via HTTP/HTTPS to `destination` atomically.

  Args:
    url: Remote HTTP/HTTPS URL to fetch.
    destination: Final destination file path.
    timeout: Socket timeout in seconds.
    expected_sha256: Optional expected hex SHA-256 digest verified on the
      temporary file before moving it onto `destination`.

  Returns:
    Resolved `destination` path once verified and moved into place.

  Raises:
    FileNotFoundError: If downloading or writing the temporary file fails.
    ValueError: If `expected_sha256` is provided and does not match the
      downloaded file's SHA-256 digest.
  """
  destination.parent.mkdir(parents=True, exist_ok=True)
  logging.info('Downloading %s to %s...', url, destination)

  req = urllib.request.Request(
      url,
      headers={'User-Agent': 'gnm-client-python'},
  )

  temp_destination: epath.Path | None = None
  try:
    with urllib.request.urlopen(req, timeout=timeout) as response:
      temp_destination, out_f = _create_exclusive_temp_file(destination)
      with out_f:
        bytes_read = 0
        while True:
          chunk = response.read(64 * 1024)
          if not chunk:
            break
          out_f.write(chunk)
          bytes_read += len(chunk)

      content_length_header = response.headers.get('Content-Length')
      if content_length_header is not None:
        expected_length = int(content_length_header)
        if bytes_read != expected_length:
          raise http.client.IncompleteRead(b'', expected_length - bytes_read)
  except (
      OSError,
      http.client.HTTPException,
      urllib.error.URLError,
      ValueError,
  ) as err:
    if temp_destination is not None and temp_destination.exists():
      temp_destination.unlink()
    raise FileNotFoundError(
        f'Could not download file from {url} to {destination}: {err}'
    ) from err

  if expected_sha256 is not None:
    try:
      verify_sha256(temp_destination, expected_sha256)
    except ValueError:
      if temp_destination.exists():
        temp_destination.unlink()
      raise

  temp_destination.replace(destination)
  return destination


def extract_tar_gz(archive_path: epath.Path, target_dir: epath.Path) -> None:
  """Extracts a tar.gz archive into target_dir."""
  target_dir.mkdir(parents=True, exist_ok=True)
  with tarfile.open(str(archive_path), 'r:gz') as archive:
    archive.extractall(path=str(target_dir), filter='data')


def create_staging_dir(target_dir: epath.Path) -> epath.Path:
  """Creates a unique sibling staging directory for atomic checkpoint writes."""
  target_dir.parent.mkdir(parents=True, exist_ok=True)
  return _create_exclusive_dir(target_dir, 'staging')


def commit_staged_dir(
    staging_dir: epath.Path,
    target_dir: epath.Path,
    model_format: catalog.ModelFormat,
    force_download: bool,
) -> epath.Path:
  """Validates `staging_dir` and atomically promotes it to `target_dir`."""
  if not is_checkpoint_ready(staging_dir, model_format):
    shutil.rmtree(str(staging_dir), ignore_errors=True)
    raise FileNotFoundError(
        f'Checkpoint in {target_dir} is incomplete after download.'
    )

  backup_root: epath.Path | None = None
  if target_dir.exists():
    if not force_download and is_checkpoint_ready(target_dir, model_format):
      shutil.rmtree(str(staging_dir), ignore_errors=True)
      return target_dir

    backup_root = epath.Path(
        tempfile.mkdtemp(
            dir=str(target_dir.parent),
            prefix=f'.{target_dir.name}.old.',
        )
    )
    os.rename(str(target_dir), str(backup_root / 'prev'))

  try:
    os.rename(str(staging_dir), str(target_dir))
  except OSError:
    shutil.rmtree(str(staging_dir), ignore_errors=True)
    if is_checkpoint_ready(target_dir, model_format):
      if backup_root is not None:
        shutil.rmtree(str(backup_root), ignore_errors=True)
      return target_dir
    if backup_root is not None:
      prev_dir = backup_root / 'prev'
      if prev_dir.exists() and not target_dir.exists():
        os.rename(str(prev_dir), str(target_dir))
      shutil.rmtree(str(backup_root), ignore_errors=True)
    raise

  if backup_root is not None:
    shutil.rmtree(str(backup_root), ignore_errors=True)
  return target_dir
