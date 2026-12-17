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

"""Remote model loader dispatcher for GNM prediction checkpoints."""

from etils import epath
from gnm.prediction.models import catalog
from gnm.prediction.models import checkpoint_staging
from gnm.prediction.models import huggingface_loader
from gnm.prediction.models import kaggle_loader

get_default_prediction_cache_dir = (
    checkpoint_staging.get_default_prediction_cache_dir
)


def resolve_remote_checkpoint_dir(
    spec: catalog.ModelArtifactSpec,
    *,
    cache_dir: epath.PathLike | None = None,
    force_download: bool = False,
) -> epath.Path:
  """Downloads and extracts `spec` into a local checkpoint directory.

  Args:
    spec: Catalog specification bound to a concrete `OSSRemoteSpec`.
    cache_dir: Optional local cache root overriding the default cache directory.
    force_download: Whether to re-download even if cached files already exist.

  Returns:
    Resolved local directory path containing `metadata.json` and model weights.

  Raises:
    ImportError: If `spec.remote_spec` is `KaggleSpec` and `kagglehub` is not
      installed.
    FileNotFoundError: If downloading any remote artifact fails or the
      extracted checkpoint is incomplete.
    ValueError: If `spec.remote_spec` is unsupported or SHA-256 verification
      fails.
  """
  if cache_dir is None:
    base_cache = checkpoint_staging.get_default_prediction_cache_dir()
  else:
    base_cache = epath.Path(cache_dir)

  match spec.remote_spec:
    case catalog.HuggingFaceHttpSpec() as http_spec:
      return huggingface_loader.resolve_http_checkpoint(
          http_spec,
          spec.model_format,
          base_cache / spec.cache_subdir,
          force_download,
      )
    case catalog.HuggingFaceSpec() as hf_spec:
      return huggingface_loader.resolve_huggingface_checkpoint(
          hf_spec,
          spec.model_format,
          base_cache / 'hf' / spec.cache_subdir,
          base_cache / 'hf_cdn' / spec.cache_subdir,
          base_cache / 'hf_hub',
          force_download,
      )
    case catalog.KaggleSpec() as kaggle_spec:
      return kaggle_loader.resolve_kaggle_checkpoint(
          kaggle_spec,
          spec.model_format,
          base_cache / 'kaggle' / spec.cache_subdir,
          force_download,
      )
    case _:
      raise ValueError(
          f'Unsupported remote spec: {type(spec.remote_spec).__name__}'
      )
