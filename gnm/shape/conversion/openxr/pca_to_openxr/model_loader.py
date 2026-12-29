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

"""Model path resolution and remote loaders for OpenXR expression mappers."""

import hashlib
import http.client
import importlib
import os
import pathlib
import secrets
import shutil
import tempfile
from typing import BinaryIO
import urllib.error
import urllib.parse
import urllib.request

from absl import logging
from etils import epath
from gnm import gnm_specs
from gnm.shape import gnm_shape_specs
from gnm.shape.conversion.openxr.pca_to_openxr import catalog

DEFAULT_HF_CDN_BASE_URL = 'https://huggingface.co/{repo_id}/resolve/main'
_ALLOWED_AUTH_HOSTS = frozenset({'huggingface.co'})
_AUTH_TOKEN_ENV_VARS = ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN')
_MAX_UNIQUE_NAME_ATTEMPTS = 100


def resolve_local_path(path: epath.PathLike) -> epath.Path:
  """Resolves a local `.tflite` file or mapper directory path."""
  return epath.Path(path)


def get_default_mapper_cache_dir() -> epath.Path:
  """Returns the default local cache root shared with GNM shape models."""
  if env_cache := os.getenv('GNM_CACHE_DIR'):
    return epath.Path(env_cache)
  if xdg_cache := os.getenv('XDG_CACHE_HOME'):
    return epath.Path(xdg_cache) / 'gnm' / 'models'
  return epath.Path(pathlib.Path('~/.cache/gnm/models').expanduser())


def resolve_openxr_mapper_dir_from_remote(
    version: gnm_specs.GNMMajorVersion,
    source: gnm_shape_specs.GNMRemoteSource = (
        gnm_shape_specs.GNMRemoteSource.HTTP
    ),
    *,
    cache_dir: epath.PathLike | None = None,
    force_download: bool = False,
) -> epath.Path:
  """Resolves and caches an OpenXR expression mapper directory from remote.

  Args:
    version: Target `gnm_specs.GNMMajorVersion`.
    source: Remote artifact source (`HTTP`, `HUGGING_FACE`, or `KAGGLE`).
    cache_dir: Optional local cache root overriding the default cache directory.
    force_download: Whether to re-download even if cached files already exist.

  Returns:
    Resolved local directory path containing `metadata.json` and the `.tflite`
    mapper file.

  Raises:
    ImportError: If `source` is `KAGGLE` and `kagglehub` is not installed.
    FileNotFoundError: If downloading any remote artifact fails or an expected
      file is missing from the downloaded bundle.
    ValueError: If `version` is not configured, `source` is unsupported, or
      SHA-256 verification fails.
  """
  spec = catalog.get_openxr_expression_mapper_spec(version)
  if cache_dir is None:
    base_cache = get_default_mapper_cache_dir()
  else:
    base_cache = epath.Path(cache_dir)

  mapper_cache_root = base_cache / 'mappers' / 'openxr'

  if source in (gnm_shape_specs.GNMRemoteSource.HTTP, 'http'):
    target_dir = mapper_cache_root / 'http' / spec.remote_subdir
    return _resolve_via_http(spec, target_dir, force_download)
  if source in (
      gnm_shape_specs.GNMRemoteSource.HUGGING_FACE,
      'huggingface',
      'hf',
  ):
    return _resolve_via_huggingface(spec, mapper_cache_root, force_download)
  if source in (gnm_shape_specs.GNMRemoteSource.KAGGLE, 'kaggle'):
    return _resolve_via_kaggle(spec, mapper_cache_root, force_download)

  raise ValueError(f'Unsupported remote source: {source}')


def _is_mapper_dir_ready(
    mapper_dir: epath.Path,
    spec: catalog.OpenXRExpressionMapperSpec,
) -> bool:
  """Returns whether `mapper_dir` has all expected verified artifact files."""
  for filename in spec.remote_files:
    file_path = mapper_dir / filename
    if not file_path.is_file():
      return False
    expected_sha256 = spec.sha256_by_file.get(filename)
    if expected_sha256 is not None:
      try:
        _verify_sha256(file_path, expected_sha256)
      except (OSError, ValueError):
        return False
  return True


def _get_hf_auth_token() -> str | None:
  """Returns the first non-empty Hugging Face auth token from environment."""
  for env_var in _AUTH_TOKEN_ENV_VARS:
    token = os.getenv(env_var)
    if token and token.strip():
      return token.strip()
  return None


def _build_request(url: str) -> urllib.request.Request:
  """Builds a request with Bearer auth restricted to allowed HTTPS hosts."""
  request = urllib.request.Request(
      url, headers={'User-Agent': 'gnm-client-python'}
  )
  parsed = urllib.parse.urlparse(url)
  if (
      parsed.scheme.lower() == 'https'
      and parsed.hostname is not None
      and parsed.hostname.lower() in _ALLOWED_AUTH_HOSTS
  ):
    token = _get_hf_auth_token()
    if token is not None:
      request.add_unredirected_header('Authorization', f'Bearer {token}')
  return request


def _verify_sha256(file_path: epath.Path, expected_sha256: str) -> None:
  """Verifies that the SHA-256 checksum of `file_path` matches expected."""
  hasher = hashlib.sha256()
  with file_path.open('rb') as file_handle:
    for chunk in iter(lambda: file_handle.read(64 * 1024), b''):
      hasher.update(chunk)
  actual_sha256 = hasher.hexdigest()
  if actual_sha256.lower() == expected_sha256.lower():
    return
  raise ValueError(
      f'SHA-256 checksum mismatch for {file_path}: expected'
      f' {expected_sha256}, got {actual_sha256}.'
  )


def _copy_file_streaming(
    source_path: epath.Path, dest_path: epath.Path
) -> None:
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
  the staging directory is renamed into place as the cached mapper directory,
  which must stay traversable in shared caches.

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


def _download_file(
    url: str,
    destination: epath.Path,
    timeout: int = 120,
    *,
    expected_sha256: str | None = None,
) -> epath.Path:
  """Downloads a remote file via HTTP/HTTPS to `destination` atomically."""
  destination.parent.mkdir(parents=True, exist_ok=True)
  logging.info('Downloading %s to %s...', url, destination)
  request = _build_request(url)
  temp_destination: epath.Path | None = None
  try:
    with urllib.request.urlopen(request, timeout=timeout) as response:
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
      _verify_sha256(temp_destination, expected_sha256)
    except ValueError:
      if temp_destination.exists():
        temp_destination.unlink()
      raise

  temp_destination.replace(destination)
  return destination


def _create_staging_dir(target_dir: epath.Path) -> epath.Path:
  """Creates a unique staging directory beside `target_dir`."""
  target_dir.parent.mkdir(parents=True, exist_ok=True)
  return _create_exclusive_dir(target_dir, 'staging')


def _commit_staged_dir(
    staging_dir: epath.Path,
    target_dir: epath.Path,
    spec: catalog.OpenXRExpressionMapperSpec,
    force_download: bool,
) -> epath.Path:
  """Validates `staging_dir` and atomically promotes it to `target_dir`."""
  if not _is_mapper_dir_ready(staging_dir, spec):
    shutil.rmtree(str(staging_dir), ignore_errors=True)
    raise FileNotFoundError(
        f'Downloaded mapper artifacts in {target_dir} are incomplete;'
        f' expected files: {spec.remote_files}.'
    )

  backup_root: epath.Path | None = None
  if target_dir.exists():
    if not force_download and _is_mapper_dir_ready(target_dir, spec):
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
    if _is_mapper_dir_ready(target_dir, spec):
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


def _resolve_via_http(
    spec: catalog.OpenXRExpressionMapperSpec,
    target_dir: epath.Path,
    force_download: bool,
) -> epath.Path:
  """Resolves mapper files via direct HTTP/HTTPS download."""
  if not force_download and _is_mapper_dir_ready(target_dir, spec):
    return target_dir

  cdn_base = DEFAULT_HF_CDN_BASE_URL.format(repo_id=spec.hf_repo_id)
  staging_dir = _create_staging_dir(target_dir)
  try:
    for filename in spec.remote_files:
      url = f'{cdn_base}/{spec.remote_subdir}/{filename}'
      _download_file(
          url,
          staging_dir / filename,
          expected_sha256=spec.sha256_by_file.get(filename),
      )
    return _commit_staged_dir(staging_dir, target_dir, spec, force_download)
  except BaseException:
    shutil.rmtree(str(staging_dir), ignore_errors=True)
    raise


def _resolve_via_huggingface(
    spec: catalog.OpenXRExpressionMapperSpec,
    mapper_cache_root: epath.Path,
    force_download: bool,
) -> epath.Path:
  """Resolves mapper files via Hugging Face Hub or HTTP CDN fallback."""
  target_dir = mapper_cache_root / 'hf' / spec.remote_subdir
  if not force_download and _is_mapper_dir_ready(target_dir, spec):
    return target_dir

  try:
    huggingface_hub = importlib.import_module('huggingface_hub')
  except ImportError:
    fallback_target_dir = mapper_cache_root / 'hf_cdn' / spec.remote_subdir
    return _resolve_via_http(spec, fallback_target_dir, force_download)

  hf_hub_cache = str(mapper_cache_root / 'hf_hub')
  staging_dir = _create_staging_dir(target_dir)
  try:
    for filename in spec.remote_files:
      hf_remote_path = f'{spec.remote_subdir}/{filename}'
      try:
        downloaded_str = huggingface_hub.hf_hub_download(
            repo_id=spec.hf_repo_id,
            filename=hf_remote_path,
            revision='main',
            cache_dir=hf_hub_cache,
            force_download=force_download,
        )
      except Exception as err:
        raise FileNotFoundError(
            f'Could not download {hf_remote_path} from Hugging Face repo'
            f' {spec.hf_repo_id}: {err}'
        ) from err
      hf_file_path = epath.Path(downloaded_str)
      if filename in spec.sha256_by_file:
        _verify_sha256(hf_file_path, spec.sha256_by_file[filename])
      _copy_file_streaming(hf_file_path, staging_dir / filename)
    return _commit_staged_dir(staging_dir, target_dir, spec, force_download)
  except BaseException:
    shutil.rmtree(str(staging_dir), ignore_errors=True)
    raise


def _resolve_via_kaggle(
    spec: catalog.OpenXRExpressionMapperSpec,
    mapper_cache_root: epath.Path,
    force_download: bool,
) -> epath.Path:
  """Resolves mapper files via Kaggle Models."""
  try:
    kagglehub = importlib.import_module('kagglehub')
  except ImportError as err:
    raise ImportError(
        'Loading from Kaggle requires kagglehub. Run: pip install kagglehub'
    ) from err

  target_dir = mapper_cache_root / 'kaggle' / spec.remote_subdir
  if not force_download and _is_mapper_dir_ready(target_dir, spec):
    return target_dir

  try:
    downloaded_dir = epath.Path(
        kagglehub.model_download(
            spec.kaggle_handle, force_download=force_download
        )
    )
  except Exception as err:
    raise FileNotFoundError(
        f'Could not download Kaggle model {spec.kaggle_handle}: {err}'
    ) from err

  staging_dir = _create_staging_dir(target_dir)
  try:
    for filename in spec.remote_files:
      source_file = downloaded_dir / filename
      if not source_file.is_file():
        raise FileNotFoundError(
            f'Expected artifact {filename} missing from Kaggle download'
            f' {downloaded_dir}.'
        )
      if filename in spec.sha256_by_file:
        _verify_sha256(source_file, spec.sha256_by_file[filename])
      _copy_file_streaming(source_file, staging_dir / filename)
    return _commit_staged_dir(staging_dir, target_dir, spec, force_download)
  except BaseException:
    shutil.rmtree(str(staging_dir), ignore_errors=True)
    raise
