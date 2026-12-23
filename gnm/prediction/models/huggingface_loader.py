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

"""Hugging Face Hub and HTTP CDN checkpoint loaders for GNM prediction."""

import importlib
import shutil

from etils import epath
from gnm.prediction.models import catalog
from gnm.prediction.models import checkpoint_staging


def resolve_http_checkpoint(
    hf_spec: catalog.HuggingFaceRepoSpec,
    model_format: catalog.ModelFormat,
    target_dir: epath.Path,
    force_download: bool,
) -> epath.Path:
  """Resolves checkpoint files via direct HTTPS from Hugging Face CDN."""
  if not force_download and checkpoint_staging.is_checkpoint_ready(
      target_dir, model_format
  ):
    return target_dir

  cdn_base = (
      f'https://huggingface.co/{hf_spec.repo_id}/resolve/{hf_spec.revision}'
  )
  staging_dir = checkpoint_staging.create_staging_dir(target_dir)
  try:
    for filename in hf_spec.files:
      url = f'{cdn_base}/{hf_spec.subdir}/{filename}'
      dest_path = staging_dir / filename
      checkpoint_staging.download_file(
          url,
          dest_path,
          expected_sha256=hf_spec.sha256_by_file.get(filename),
      )
      if filename.endswith('.tar.gz'):
        checkpoint_staging.extract_tar_gz(dest_path, staging_dir)
        dest_path.unlink()
    return checkpoint_staging.commit_staged_dir(
        staging_dir, target_dir, model_format, force_download
    )
  except BaseException:
    shutil.rmtree(str(staging_dir), ignore_errors=True)
    raise


def resolve_huggingface_checkpoint(
    hf_spec: catalog.HuggingFaceSpec,
    model_format: catalog.ModelFormat,
    target_dir: epath.Path,
    fallback_dir: epath.Path,
    hf_hub_cache: epath.Path,
    force_download: bool,
) -> epath.Path:
  """Resolves checkpoint files via `huggingface_hub` or HTTP CDN fallback."""
  if not force_download and checkpoint_staging.is_checkpoint_ready(
      target_dir, model_format
  ):
    return target_dir

  try:
    huggingface_hub = importlib.import_module('huggingface_hub')
  except ImportError:
    return resolve_http_checkpoint(
        hf_spec, model_format, fallback_dir, force_download
    )

  staging_dir = checkpoint_staging.create_staging_dir(target_dir)
  try:
    for filename in hf_spec.files:
      hf_remote_path = f'{hf_spec.subdir}/{filename}'
      try:
        downloaded_str = huggingface_hub.hf_hub_download(
            repo_id=hf_spec.repo_id,
            filename=hf_remote_path,
            revision=hf_spec.revision,
            cache_dir=str(hf_hub_cache),
            force_download=force_download,
        )
      except Exception as err:
        raise FileNotFoundError(
            f'Could not download {hf_remote_path} from Hugging Face repo'
            f' {hf_spec.repo_id}: {err}'
        ) from err
      hf_file_path = epath.Path(downloaded_str)
      if filename in hf_spec.sha256_by_file:
        checkpoint_staging.verify_sha256(
            hf_file_path, hf_spec.sha256_by_file[filename]
        )
      if filename.endswith('.tar.gz'):
        checkpoint_staging.extract_tar_gz(hf_file_path, staging_dir)
      else:
        checkpoint_staging.copy_file_streaming(
            hf_file_path, staging_dir / filename
        )
    return checkpoint_staging.commit_staged_dir(
        staging_dir, target_dir, model_format, force_download
    )
  except BaseException:
    shutil.rmtree(str(staging_dir), ignore_errors=True)
    raise
