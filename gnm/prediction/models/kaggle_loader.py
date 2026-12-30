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

"""Kaggle Models checkpoint loader for GNM prediction."""

import importlib
import shutil

from etils import epath
from gnm.prediction.models import catalog
from gnm.prediction.models import checkpoint_staging


def resolve_kaggle_checkpoint(
    kaggle_spec: catalog.KaggleSpec,
    model_format: catalog.ModelFormat,
    target_dir: epath.Path,
    force_download: bool,
) -> epath.Path:
  """Resolves checkpoint files from Kaggle Models using `kagglehub`.

  Args:
    kaggle_spec: Kaggle model specification containing `handle` and `files`.
    model_format: Expected serialized checkpoint format.
    target_dir: Local cache directory for the extracted checkpoint.
    force_download: Whether to re-download even if cached files already exist.

  Returns:
    Resolved `target_dir` containing `metadata.json` and model weights.

  Raises:
    ValueError: If `kaggle_spec.handle` is empty or SHA-256 verification fails.
    ImportError: If `kagglehub` is not installed and the checkpoint must be
      downloaded.
    FileNotFoundError: If downloading fails or expected files are missing.
  """
  if not kaggle_spec.handle:
    raise ValueError('KaggleSpec.handle must be non-empty.')
  if not force_download and checkpoint_staging.is_checkpoint_ready(
      target_dir, model_format
  ):
    return target_dir

  try:
    kagglehub = importlib.import_module('kagglehub')
  except ImportError as err:
    raise ImportError(
        'Loading from Kaggle requires kagglehub. Run: pip install kagglehub'
    ) from err

  try:
    downloaded_dir = epath.Path(
        kagglehub.model_download(
            kaggle_spec.handle, force_download=force_download
        )
    )
  except Exception as err:
    raise FileNotFoundError(
        f'Could not download Kaggle model {kaggle_spec.handle}: {err}'
    ) from err

  staging_dir = checkpoint_staging.create_staging_dir(target_dir)
  try:
    for filename in kaggle_spec.files:
      source_file = downloaded_dir / filename
      if not source_file.exists():
        raise FileNotFoundError(
            f'Expected artifact {filename} missing from Kaggle download'
            f' {downloaded_dir}.'
        )
      if filename in kaggle_spec.sha256_by_file:
        checkpoint_staging.verify_sha256(
            source_file, kaggle_spec.sha256_by_file[filename]
        )
      if filename.endswith('.tar.gz'):
        checkpoint_staging.extract_tar_gz(source_file, staging_dir)
      else:
        checkpoint_staging.copy_file_streaming(
            source_file, staging_dir / filename
        )
    return checkpoint_staging.commit_staged_dir(
        staging_dir, target_dir, model_format, force_download
    )
  except BaseException:
    shutil.rmtree(str(staging_dir), ignore_errors=True)
    raise
