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
import shutil
import tarfile
import tempfile
import urllib.error
import urllib.request

from absl import logging
from etils import epath
from gnm.prediction.models import catalog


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
    with (
        urllib.request.urlopen(req, timeout=timeout) as response,
        tempfile.NamedTemporaryFile(
            mode='wb',
            dir=str(destination.parent),
            prefix=f'.{destination.name}.',
            suffix='.tmp',
            delete=False,
        ) as out_f,
    ):
      temp_destination = epath.Path(out_f.name)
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
    except BaseException:
      if temp_destination.exists():
        temp_destination.unlink()
      raise

  try:
    temp_destination.replace(destination)
  except BaseException:
    if temp_destination.exists():
      temp_destination.unlink()
    raise
  return destination


def extract_tar_gz(archive_path: epath.Path, target_dir: epath.Path) -> None:
  """Extracts a tar.gz archive into target_dir."""
  target_dir.mkdir(parents=True, exist_ok=True)
  with tarfile.open(str(archive_path), 'r:gz') as archive:
    archive.extractall(path=str(target_dir), filter='data')


def create_staging_dir(target_dir: epath.Path) -> epath.Path:
  """Creates a unique sibling staging directory for atomic checkpoint writes."""
  target_dir.parent.mkdir(parents=True, exist_ok=True)
  return epath.Path(
      tempfile.mkdtemp(
          dir=str(target_dir.parent),
          prefix=f'.{target_dir.name}.staging.',
      )
  )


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
    try:
      os.rename(str(target_dir), str(backup_root / 'prev'))
    except OSError:
      shutil.rmtree(str(backup_root), ignore_errors=True)
      shutil.rmtree(str(staging_dir), ignore_errors=True)
      raise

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
