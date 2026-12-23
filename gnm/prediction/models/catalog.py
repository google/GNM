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

"""Model catalog definitions for GNM prediction checkpoints."""

import abc
from collections.abc import Mapping
import dataclasses
import enum

from gnm import gnm_specs
from gnm.shape import gnm_shape_specs
import immutabledict


class PredictionTask(enum.StrEnum):
  """Prediction model task family."""

  LANDMARKS = 'landmarks'
  GMR = 'gmr'


class ModelFormat(enum.StrEnum):
  """Serialized model artifact format."""

  SAVED_MODEL = 'saved_model'
  TFLITE = 'tflite'


class LandmarkModelPreset(enum.StrEnum):
  """Publicly supported landmark detector model presets."""

  VIT_LARGE = 'vit_large'
  EDGE_XXS = 'edge_xxs'


class GMRModelPreset(enum.StrEnum):
  """Publicly supported 3D GMR mesh regressor model presets."""

  VIT_LARGE = 'vit_large'


@dataclasses.dataclass(frozen=True, kw_only=True)
class RemoteSpec(abc.ABC):
  """Abstract base specification for a remote checkpoint location."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class OSSRemoteSpec(RemoteSpec, abc.ABC):
  """Shared fields for open-source downloadable checkpoint locations."""

  files: tuple[str, ...]
  sha256_by_file: Mapping[str, str] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True, kw_only=True)
class KaggleSpec(OSSRemoteSpec):
  """Kaggle Models variation specification."""

  handle: str


@dataclasses.dataclass(frozen=True, kw_only=True)
class HuggingFaceRepoSpec(OSSRemoteSpec, abc.ABC):
  """Shared fields for Hugging Face repository-backed checkpoint locations."""

  repo_id: str
  subdir: str
  revision: str = 'main'


@dataclasses.dataclass(frozen=True, kw_only=True)
class HuggingFaceSpec(HuggingFaceRepoSpec):
  """Hugging Face Hub repository specification."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class HuggingFaceHttpSpec(HuggingFaceRepoSpec):
  """Direct HTTPS CDN specification backed by a Hugging Face repository."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class ModelArtifactSpec:
  """Catalog specification for a released GNM prediction checkpoint.

  Attributes:
    task: Prediction task family (`LANDMARKS` or `GMR`).
    version: Target GNM major version (e.g. `GNMMajorVersion.V4`).
    minor_version: Non-negative model minor version within `version` (e.g. `0`
      for `v4_0`), versioned independently of `GNMShapeVersion`.
    variant: Target GNM shape variant (e.g. `GNMShapeVariant.HEAD`).
    preset_name: Canonical string identifier of the architecture preset.
    model_format: Exported runtime format (`SAVED_MODEL` or `TFLITE`).
    default_signature: Default serving signature bound by `from_remote`.
    remote_spec: Source-specific remote location specification.
  """

  task: PredictionTask
  version: gnm_specs.GNMMajorVersion
  minor_version: int
  variant: gnm_shape_specs.GNMShapeVariant
  preset_name: str
  model_format: ModelFormat
  default_signature: str
  remote_spec: RemoteSpec

  def __post_init__(self) -> None:
    if isinstance(self.minor_version, bool) or self.minor_version < 0:
      raise ValueError(
          'minor_version must be a non-negative integer, got'
          f' {self.minor_version!r}.'
      )

  @property
  def cache_subdir(self) -> str:
    """Returns the relative local cache subdirectory for this model spec."""
    return (
        f'v{self.version}_{self.minor_version}/{self.task.value}/'
        f'{self.variant.value}/{self.preset_name}'
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _CatalogEntry:
  """Internal registry entry holding all remote specs for one model."""

  task: PredictionTask
  version: gnm_specs.GNMMajorVersion
  minor_version: int
  variant: gnm_shape_specs.GNMShapeVariant
  preset_name: str
  model_format: ModelFormat
  default_signature: str
  kaggle: KaggleSpec
  huggingface: HuggingFaceSpec

  def to_spec(
      self,
      source: gnm_shape_specs.GNMRemoteSource = (
          gnm_shape_specs.GNMRemoteSource.HTTP
      ),
  ) -> ModelArtifactSpec:
    """Builds a `ModelArtifactSpec` for the requested OSS `source`."""
    match source:
      case gnm_shape_specs.GNMRemoteSource.HTTP:
        remote_spec: RemoteSpec = HuggingFaceHttpSpec(
            repo_id=self.huggingface.repo_id,
            subdir=self.huggingface.subdir,
            revision=self.huggingface.revision,
            files=self.huggingface.files,
            sha256_by_file=self.huggingface.sha256_by_file,
        )
      case gnm_shape_specs.GNMRemoteSource.HUGGING_FACE:
        remote_spec = self.huggingface
      case gnm_shape_specs.GNMRemoteSource.KAGGLE:
        remote_spec = self.kaggle
      case _:
        raise ValueError(f'Unsupported remote source: {source}')

    return ModelArtifactSpec(
        task=self.task,
        version=self.version,
        minor_version=self.minor_version,
        variant=self.variant,
        preset_name=self.preset_name,
        model_format=self.model_format,
        default_signature=self.default_signature,
        remote_spec=remote_spec,
    )


def get_landmark_model_spec(
    version: gnm_specs.GNMMajorVersion,
    variant: gnm_shape_specs.GNMShapeVariant,
    preset: LandmarkModelPreset = LandmarkModelPreset.VIT_LARGE,
    source: gnm_shape_specs.GNMRemoteSource = (
        gnm_shape_specs.GNMRemoteSource.HTTP
    ),
) -> ModelArtifactSpec:
  """Returns catalog spec for landmark `(version, variant, preset, source)`.

  Args:
    version: Target `GNMMajorVersion`.
    variant: Target `GNMShapeVariant`.
    preset: Landmark architecture preset to resolve.
    source: Remote artifact source (`HTTP`, `HUGGING_FACE`, or `KAGGLE`).

  Returns:
    Registered `ModelArtifactSpec` for the requested preset and source.

  Raises:
    ValueError: If `(version, variant, preset)` is not in the catalog or
      `source` is unsupported.
  """
  key = (version, variant, preset)
  if key not in _LANDMARK_SPECS:
    raise ValueError(
        f'No landmark model found for version={version}, variant={variant},'
        f' preset={preset}'
    )
  return _LANDMARK_SPECS[key].to_spec(source)


def get_gmr_model_spec(
    version: gnm_specs.GNMMajorVersion,
    variant: gnm_shape_specs.GNMShapeVariant,
    preset: GMRModelPreset = GMRModelPreset.VIT_LARGE,
    source: gnm_shape_specs.GNMRemoteSource = (
        gnm_shape_specs.GNMRemoteSource.HTTP
    ),
) -> ModelArtifactSpec:
  """Returns catalog spec for GMR `(version, variant, preset, source)`.

  Args:
    version: Target `GNMMajorVersion`.
    variant: Target `GNMShapeVariant`.
    preset: GMR architecture preset to resolve.
    source: Remote artifact source (`HTTP`, `HUGGING_FACE`, or `KAGGLE`).

  Returns:
    Registered `ModelArtifactSpec` for the requested preset and source.

  Raises:
    ValueError: If `(version, variant, preset)` is not in the catalog or
      `source` is unsupported.
  """
  key = (version, variant, preset)
  if key not in _GMR_SPECS:
    raise ValueError(
        f'No GMR model found for version={version}, variant={variant},'
        f' preset={preset}'
    )
  return _GMR_SPECS[key].to_spec(source)


def list_landmark_model_specs(
    *,
    version: gnm_specs.GNMMajorVersion | None = None,
    variant: gnm_shape_specs.GNMShapeVariant | None = None,
    source: gnm_shape_specs.GNMRemoteSource = (
        gnm_shape_specs.GNMRemoteSource.HTTP
    ),
) -> tuple[ModelArtifactSpec, ...]:
  """Lists registered landmark model specs filtered by `version` / `variant`."""
  specs = []
  for entry in _LANDMARK_SPECS.values():
    matches_version = version is None or entry.version == version
    matches_variant = variant is None or entry.variant == variant
    if matches_version and matches_variant:
      specs.append(entry.to_spec(source))
  return tuple(specs)


def list_gmr_model_specs(
    *,
    version: gnm_specs.GNMMajorVersion | None = None,
    variant: gnm_shape_specs.GNMShapeVariant | None = None,
    source: gnm_shape_specs.GNMRemoteSource = (
        gnm_shape_specs.GNMRemoteSource.HTTP
    ),
) -> tuple[ModelArtifactSpec, ...]:
  """Lists registered GMR model specs filtered by `version` / `variant`."""
  specs = []
  for entry in _GMR_SPECS.values():
    matches_version = version is None or entry.version == version
    matches_variant = variant is None or entry.variant == variant
    if matches_version and matches_variant:
      specs.append(entry.to_spec(source))
  return tuple(specs)


# Immutable Hugging Face commits holding the released artifacts, and the digests
# published next to them in `checksums.sha256`. Update both for a new release.
_GLR_V4_HF_REVISION = 'e7139c988ea7c1c6f0fc481fc0a5d7198f0f217a'
_GMR_V4_HF_REVISION = 'd035e2875e132e7b82924862c5e05974b041364c'

_GLR_HEAD_LARGE_SHA256: Mapping[str, str] = immutabledict.immutabledict({
    'metadata.json': (
        '6e3426d4e9d84eeef0fc6fd29b00ed01ce7ea57d7da85e729a00c16bf41102b2'
    ),
    'model.tflite': (
        '78a9d416fa61f290d0c1a22be8a60626e0b6ce4befab048b8f8ba0e5039459cc'
    ),
})
_GLR_HEAD_SMALL_SHA256: Mapping[str, str] = immutabledict.immutabledict({
    'metadata.json': (
        '6e3426d4e9d84eeef0fc6fd29b00ed01ce7ea57d7da85e729a00c16bf41102b2'
    ),
    'model.tflite': (
        '3bc19356b095dd4973e9781c771eb0838787f7dc5c3e1544b56c7670d01cb174'
    ),
})
_GMR_HEAD_SHA256: Mapping[str, str] = immutabledict.immutabledict({
    'metadata.json': (
        '2f5a27643cbf29a6d534668f2228aa8b86e2d701e61c9c78d19225025dad15e8'
    ),
    'model.tflite': (
        '6ad55f8ce0404940b7ac1da758ec7a663f7b433de20f6d3146c41506ddf7e877'
    ),
})

_LANDMARK_SPECS: Mapping[
    tuple[
        gnm_specs.GNMMajorVersion,
        gnm_shape_specs.GNMShapeVariant,
        LandmarkModelPreset,
    ],
    _CatalogEntry,
] = {
    (
        gnm_specs.GNMMajorVersion.V4,
        gnm_shape_specs.GNMShapeVariant.HEAD,
        LandmarkModelPreset.VIT_LARGE,
    ): _CatalogEntry(
        task=PredictionTask.LANDMARKS,
        version=gnm_specs.GNMMajorVersion.V4,
        minor_version=0,
        variant=gnm_shape_specs.GNMShapeVariant.HEAD,
        preset_name=LandmarkModelPreset.VIT_LARGE.value,
        model_format=ModelFormat.TFLITE,
        default_signature='serving_default',
        kaggle=KaggleSpec(
            handle='google/glr-v4/tfLite/glr_head_large_v4_0',
            files=('metadata.json', 'model.tflite'),
            sha256_by_file=_GLR_HEAD_LARGE_SHA256,
        ),
        huggingface=HuggingFaceSpec(
            repo_id='google/glr-v4',
            subdir='v4_0/tflite/glr_head_large',
            revision=_GLR_V4_HF_REVISION,
            files=('metadata.json', 'model.tflite'),
            sha256_by_file=_GLR_HEAD_LARGE_SHA256,
        ),
    ),
    (
        gnm_specs.GNMMajorVersion.V4,
        gnm_shape_specs.GNMShapeVariant.HEAD,
        LandmarkModelPreset.EDGE_XXS,
    ): _CatalogEntry(
        task=PredictionTask.LANDMARKS,
        version=gnm_specs.GNMMajorVersion.V4,
        minor_version=0,
        variant=gnm_shape_specs.GNMShapeVariant.HEAD,
        preset_name=LandmarkModelPreset.EDGE_XXS.value,
        model_format=ModelFormat.TFLITE,
        default_signature='serving_default',
        kaggle=KaggleSpec(
            handle='google/glr-v4/tfLite/glr_head_small_v4_0',
            files=('metadata.json', 'model.tflite'),
            sha256_by_file=_GLR_HEAD_SMALL_SHA256,
        ),
        huggingface=HuggingFaceSpec(
            repo_id='google/glr-v4',
            subdir='v4_0/tflite/glr_head_small',
            revision=_GLR_V4_HF_REVISION,
            files=('metadata.json', 'model.tflite'),
            sha256_by_file=_GLR_HEAD_SMALL_SHA256,
        ),
    ),
}

_GMR_SPECS: Mapping[
    tuple[
        gnm_specs.GNMMajorVersion,
        gnm_shape_specs.GNMShapeVariant,
        GMRModelPreset,
    ],
    _CatalogEntry,
] = {
    (
        gnm_specs.GNMMajorVersion.V4,
        gnm_shape_specs.GNMShapeVariant.HEAD,
        GMRModelPreset.VIT_LARGE,
    ): _CatalogEntry(
        task=PredictionTask.GMR,
        version=gnm_specs.GNMMajorVersion.V4,
        minor_version=0,
        variant=gnm_shape_specs.GNMShapeVariant.HEAD,
        preset_name=GMRModelPreset.VIT_LARGE.value,
        model_format=ModelFormat.TFLITE,
        default_signature='inference',
        kaggle=KaggleSpec(
            handle='google/gmr-v4/tfLite/gmr_head_v4_0',
            files=('metadata.json', 'model.tflite'),
            sha256_by_file=_GMR_HEAD_SHA256,
        ),
        huggingface=HuggingFaceSpec(
            repo_id='google/gmr-v4',
            subdir='v4_0/tflite/gmr_head',
            revision=_GMR_V4_HF_REVISION,
            files=('metadata.json', 'model.tflite'),
            sha256_by_file=_GMR_HEAD_SHA256,
        ),
    ),
}
