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

"""Checkpoint loading and metadata normalization for GNM prediction."""

import dataclasses
import json

from etils import epath
from gnm import gnm_specs
from gnm.prediction.models import catalog
from gnm.prediction.models import oss_model_loaders
from gnm.prediction.predictors.backends import base as backends_base
from gnm.prediction.predictors.backends import tflite
from gnm.prediction.predictors.metadata import inference_metadata
from gnm.shape import gnm_shape_specs


@dataclasses.dataclass(frozen=True, kw_only=True)
class LoadedCheckpoint:
  """Loaded inference backend, normalized metadata, and checkpoint path.

  Attributes:
    backend: Instantiated `InferenceBackend` (`TFLiteBackend` or caller-supplied
      `backend_cls`).
    metadata: Normalized `InferenceMetadata` configuration.
    checkpoint_dir: Resolved directory path of the loaded checkpoint.
  """

  backend: backends_base.InferenceBackend
  metadata: inference_metadata.InferenceMetadata
  checkpoint_dir: epath.Path


def load_checkpoint_from_directory(
    checkpoint_dir: epath.PathLike,
    *,
    backend_cls: type[backends_base.InferenceBackend] | None = None,
    accelerator: backends_base.Accelerator | str | None = None,
    backend_options: backends_base.BackendOptions | None = None,
) -> LoadedCheckpoint:
  """Loads a checkpoint directory and `metadata.json`.

  Args:
    checkpoint_dir: Local checkpoint directory path.
    backend_cls: Optional `InferenceBackend` class override. When `None`,
      auto-detects `TFLiteBackend` (single `*.tflite` file).
    accelerator: Optional target hardware accelerator shortcut (`'cpu'`,
      `'gpu'`, or `Accelerator`). Mutually exclusive with `backend_options`.
    backend_options: Optional backend-specific execution options (for example,
      `TFLiteOptions`). Mutually exclusive with `accelerator`.

  Returns:
    `LoadedCheckpoint` bundling the backend, normalized metadata, and path.

  Raises:
    FileNotFoundError: If `checkpoint_dir` or `metadata.json` does not exist.
    ValueError: If `accelerator` is unsupported, both `accelerator` and
      `backend_options` are set, or `backend_cls` is `None` and a single
      `*.tflite` file is not found in `checkpoint_dir`.
  """
  resolved_options = backends_base.resolve_backend_options(
      accelerator=accelerator, backend_options=backend_options
  )
  return _load_checkpoint_from_resolved_dir(
      epath.Path(checkpoint_dir),
      backend_cls=backend_cls,
      backend_options=resolved_options,
  )


def load_landmark_checkpoint_from_remote(
    version: gnm_specs.GNMMajorVersion,
    variant: gnm_shape_specs.GNMShapeVariant,
    preset: catalog.LandmarkModelPreset = (
        catalog.LandmarkModelPreset.VIT_LARGE
    ),
    source: gnm_shape_specs.GNMRemoteSource = (
        gnm_shape_specs.GNMRemoteSource.HTTP
    ),
    *,
    cache_dir: epath.PathLike | None = None,
    force_download: bool = False,
    accelerator: backends_base.Accelerator | str | None = None,
    backend_options: backends_base.BackendOptions | None = None,
) -> LoadedCheckpoint:
  """Downloads and loads a released landmark checkpoint from a remote source.

  Args:
    version: Target `GNMMajorVersion`.
    variant: Target `GNMShapeVariant`.
    preset: Landmark architecture preset to load.
    source: Remote artifact source (`HTTP`, `HUGGING_FACE`, or `KAGGLE`).
    cache_dir: Optional local cache root overriding the default cache directory.
    force_download: Whether to re-download even if cached files already exist.
    accelerator: Optional target hardware accelerator shortcut (`'cpu'`,
      `'gpu'`, or `Accelerator`). Mutually exclusive with `backend_options`.
    backend_options: Optional backend-specific execution options (for example,
      `TFLiteOptions`). Mutually exclusive with `accelerator`.

  Returns:
    `LoadedCheckpoint` for the requested landmark model preset.

  Raises:
    ValueError: If `accelerator` is unsupported, both `accelerator` and
      `backend_options` are set, or the preset is unregistered.
  """
  resolved_options = backends_base.resolve_backend_options(
      accelerator=accelerator, backend_options=backend_options
  )
  spec = catalog.get_landmark_model_spec(
      version, variant, preset, source=source
  )
  checkpoint_dir = oss_model_loaders.resolve_remote_checkpoint_dir(
      spec, cache_dir=cache_dir, force_download=force_download
  )
  return load_checkpoint_from_directory(
      checkpoint_dir, backend_options=resolved_options
  )


def load_gmr_checkpoint_from_remote(
    version: gnm_specs.GNMMajorVersion,
    variant: gnm_shape_specs.GNMShapeVariant,
    preset: catalog.GMRModelPreset = catalog.GMRModelPreset.VIT_LARGE,
    source: gnm_shape_specs.GNMRemoteSource = (
        gnm_shape_specs.GNMRemoteSource.HTTP
    ),
    *,
    cache_dir: epath.PathLike | None = None,
    force_download: bool = False,
    accelerator: backends_base.Accelerator | str | None = None,
    backend_options: backends_base.BackendOptions | None = None,
) -> LoadedCheckpoint:
  """Downloads and loads a released GMR checkpoint from a remote source.

  Args:
    version: Target `GNMMajorVersion`.
    variant: Target `GNMShapeVariant`.
    preset: GMR architecture preset to load.
    source: Remote artifact source (`HTTP`, `HUGGING_FACE`, or `KAGGLE`).
    cache_dir: Optional local cache root overriding the default cache directory.
    force_download: Whether to re-download even if cached files already exist.
    accelerator: Optional target hardware accelerator shortcut (`'cpu'`,
      `'gpu'`, or `Accelerator`). Mutually exclusive with `backend_options`.
    backend_options: Optional backend-specific execution options (for example,
      `TFLiteOptions`). Mutually exclusive with `accelerator`.

  Returns:
    `LoadedCheckpoint` for the requested GMR model preset.

  Raises:
    ValueError: If `accelerator` is unsupported, both `accelerator` and
      `backend_options` are set, or the preset is unregistered.
  """
  resolved_options = backends_base.resolve_backend_options(
      accelerator=accelerator, backend_options=backend_options
  )
  spec = catalog.get_gmr_model_spec(version, variant, preset, source=source)
  checkpoint_dir = oss_model_loaders.resolve_remote_checkpoint_dir(
      spec, cache_dir=cache_dir, force_download=force_download
  )
  return load_checkpoint_from_directory(
      checkpoint_dir, backend_options=resolved_options
  )


def _load_checkpoint_from_resolved_dir(
    resolved_dir: epath.Path,
    *,
    backend_cls: type[backends_base.InferenceBackend] | None = None,
    backend_options: backends_base.BackendOptions | None = None,
) -> LoadedCheckpoint:
  """Loads checkpoint metadata and backend from a resolved path."""
  if not resolved_dir.is_dir():
    raise FileNotFoundError(
        f'Checkpoint directory does not exist: {resolved_dir}'
    )

  metadata_path = resolved_dir / 'metadata.json'
  if not metadata_path.is_file():
    raise FileNotFoundError(f'Metadata file does not exist: {metadata_path}')

  raw_json = metadata_path.read_text(encoding='utf-8')
  metadata = inference_metadata.InferenceMetadata.from_proto_json_dict(
      json.loads(raw_json)
  )
  backend = _instantiate_backend(
      resolved_dir,
      backend_cls=backend_cls,
      backend_options=backend_options,
  )

  return LoadedCheckpoint(
      backend=backend,
      metadata=metadata,
      checkpoint_dir=resolved_dir,
  )


def _instantiate_backend(
    checkpoint_dir: epath.Path,
    *,
    backend_cls: type[backends_base.InferenceBackend] | None = None,
    backend_options: backends_base.BackendOptions | None = None,
) -> backends_base.InferenceBackend:
  """Instantiates the inference backend for `checkpoint_dir`."""
  if backend_cls is not None:
    return backend_cls.from_path(checkpoint_dir, options=backend_options)

  tflite_files = list(checkpoint_dir.glob('*.tflite'))
  if len(tflite_files) == 1:
    return tflite.TFLiteBackend.from_path(
        checkpoint_dir, options=backend_options
    )

  raise ValueError(
      f'Could not detect model format in {checkpoint_dir}. '
      'Expected a single *.tflite file.'
  )
