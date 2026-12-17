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

"""Public factory classmethod mixins for prediction models."""

from typing import Self, TYPE_CHECKING

from etils import epath
from gnm import gnm_specs
from gnm.prediction.models import catalog
from gnm.prediction.models import model_loader
from gnm.prediction.predictors.backends import base as backends_base
from gnm.prediction.predictors.core import region_of_interest
from gnm.prediction.predictors.metadata import inference_metadata
from gnm.shape import gnm_shape_specs


class _ROIModelFactoryMixin:
  """Shared local directory factory mixin for ROI-based prediction models."""

  if TYPE_CHECKING:

    def __init__(
        self,
        *,
        backend: backends_base.InferenceBackend,
        metadata: inference_metadata.InferenceMetadata,
        signature: str,
        roi_framing_policy: region_of_interest.ROIFramingPolicy = (
            region_of_interest.ROIFramingPolicy.FIT_ASPECT_RATIO
        ),
    ) -> None:
      """Initializes a model bound to `backend`, `metadata`, and `signature`."""

  @classmethod
  def from_custom_dir(
      cls,
      checkpoint_dir: epath.PathLike,
      *,
      signature: str | None = None,
      roi_framing_policy: region_of_interest.ROIFramingPolicy = (
          region_of_interest.ROIFramingPolicy.FIT_ASPECT_RATIO
      ),
      backend_cls: type[backends_base.InferenceBackend] | None = None,
      accelerator: backends_base.Accelerator | str | None = None,
      backend_options: backends_base.BackendOptions | None = None,
  ) -> Self:
    """Loads a model from a local checkpoint directory.

    Args:
      checkpoint_dir: Local checkpoint directory containing weights and
        `metadata.json`.
      signature: Optional signature override; defaults to
        `metadata.default_signature`.
      roi_framing_policy: Framing policy used by ROI extraction helpers.
      backend_cls: Optional `InferenceBackend` class override.
      accelerator: Optional accelerator selection (`'cpu'`, `'gpu'`, or
        `Accelerator`); mutually exclusive with `backend_options`.
      backend_options: Optional backend-specific `BackendOptions`; mutually
        exclusive with `accelerator`.

    Returns:
      Initialized model instance bound to the resolved signature.

    Raises:
      ValueError: If both `accelerator` and `backend_options` are provided, if
        `signature` is empty, if `signature` is `None` and
        `metadata.default_signature` is empty, or if the resolved signature is
        not declared in `metadata.signatures`.
    """
    loaded = model_loader.load_checkpoint_from_directory(
        checkpoint_dir,
        backend_cls=backend_cls,
        accelerator=accelerator,
        backend_options=backend_options,
    )
    return cls._build_from_loaded_checkpoint(
        loaded,
        signature=signature,
        roi_framing_policy=roi_framing_policy,
    )

  @classmethod
  def _build_from_loaded_checkpoint(
      cls,
      loaded: model_loader.LoadedCheckpoint,
      *,
      signature: str | None = None,
      roi_framing_policy: region_of_interest.ROIFramingPolicy = (
          region_of_interest.ROIFramingPolicy.FIT_ASPECT_RATIO
      ),
  ) -> Self:
    """Instantiates `cls` from `loaded` with resolved signature and policy."""
    resolved_signature = (
        loaded.metadata.default_signature if signature is None else signature
    )
    if not resolved_signature:
      raise ValueError(
          'signature must be a non-empty string when'
          ' metadata.default_signature is unset.'
      )
    return cls(
        backend=loaded.backend,
        metadata=loaded.metadata,
        signature=resolved_signature,
        roi_framing_policy=roi_framing_policy,
    )


class LandmarkModelFactoryMixin(_ROIModelFactoryMixin):
  """Public factory classmethod mixin for `LandmarkModel`."""

  @classmethod
  def from_remote(
      cls,
      version: gnm_specs.GNMMajorVersion,
      variant: gnm_shape_specs.GNMShapeVariant,
      preset: catalog.LandmarkModelPreset = (
          catalog.LandmarkModelPreset.VIT_LARGE
      ),
      source: gnm_shape_specs.GNMRemoteSource = (
          gnm_shape_specs.GNMRemoteSource.HTTP
      ),
      *,
      signature: str | None = None,
      roi_framing_policy: region_of_interest.ROIFramingPolicy = (
          region_of_interest.ROIFramingPolicy.FIT_ASPECT_RATIO
      ),
      cache_dir: epath.PathLike | None = None,
      force_download: bool = False,
      accelerator: backends_base.Accelerator | str | None = None,
      backend_options: backends_base.BackendOptions | None = None,
  ) -> Self:
    """Loads a released `LandmarkModel` preset from a remote repository.

    Args:
      version: Target `GNMMajorVersion`.
      variant: Target `GNMShapeVariant`.
      preset: Landmark model architecture preset.
      source: Remote source (`HTTP`, `HUGGING_FACE`, or `KAGGLE`).
      signature: Optional serving signature override; defaults to the catalog
        preset's `default_signature`.
      roi_framing_policy: Framing policy used by ROI extraction helpers.
      cache_dir: Optional local cache directory override.
      force_download: Whether to re-download cached checkpoint artifacts.
      accelerator: Optional accelerator selection (`'cpu'`, `'gpu'`, or
        `Accelerator`); mutually exclusive with `backend_options`.
      backend_options: Optional backend-specific `BackendOptions`; mutually
        exclusive with `accelerator`.

    Returns:
      Initialized `LandmarkModel` bound to the resolved signature.
    """
    spec = catalog.get_landmark_model_spec(version, variant, preset)
    loaded = model_loader.load_landmark_checkpoint_from_remote(
        version,
        variant,
        preset,
        source=source,
        cache_dir=cache_dir,
        force_download=force_download,
        accelerator=accelerator,
        backend_options=backend_options,
    )
    resolved_signature = (
        signature if signature is not None else spec.default_signature
    )
    return cls._build_from_loaded_checkpoint(
        loaded,
        signature=resolved_signature,
        roi_framing_policy=roi_framing_policy,
    )


class GMRModelFactoryMixin(_ROIModelFactoryMixin):
  """Public factory classmethod mixin for `GMRModel`."""

  @classmethod
  def from_remote(
      cls,
      version: gnm_specs.GNMMajorVersion,
      variant: gnm_shape_specs.GNMShapeVariant,
      preset: catalog.GMRModelPreset = catalog.GMRModelPreset.VIT_LARGE,
      source: gnm_shape_specs.GNMRemoteSource = (
          gnm_shape_specs.GNMRemoteSource.HTTP
      ),
      *,
      signature: str | None = None,
      roi_framing_policy: region_of_interest.ROIFramingPolicy = (
          region_of_interest.ROIFramingPolicy.FIT_ASPECT_RATIO
      ),
      cache_dir: epath.PathLike | None = None,
      force_download: bool = False,
      accelerator: backends_base.Accelerator | str | None = None,
      backend_options: backends_base.BackendOptions | None = None,
  ) -> Self:
    """Loads a released `GMRModel` preset from a remote repository.

    Args:
      version: Target `GNMMajorVersion`.
      variant: Target `GNMShapeVariant`.
      preset: GMR architecture preset.
      source: Remote source (`HTTP`, `HUGGING_FACE`, or `KAGGLE`).
      signature: Optional serving signature override; defaults to the catalog
        preset's `default_signature`.
      roi_framing_policy: Framing policy used by ROI extraction helpers.
      cache_dir: Optional local cache directory override.
      force_download: Whether to re-download cached checkpoint artifacts.
      accelerator: Optional accelerator selection (`'cpu'`, `'gpu'`, or
        `Accelerator`); mutually exclusive with `backend_options`.
      backend_options: Optional backend-specific `BackendOptions`; mutually
        exclusive with `accelerator`.

    Returns:
      Initialized `GMRModel` bound to the resolved signature.
    """
    spec = catalog.get_gmr_model_spec(version, variant, preset)
    loaded = model_loader.load_gmr_checkpoint_from_remote(
        version,
        variant,
        preset,
        source=source,
        cache_dir=cache_dir,
        force_download=force_download,
        accelerator=accelerator,
        backend_options=backend_options,
    )
    resolved_signature = (
        signature if signature is not None else spec.default_signature
    )
    return cls._build_from_loaded_checkpoint(
        loaded,
        signature=resolved_signature,
        roi_framing_policy=roi_framing_policy,
    )
