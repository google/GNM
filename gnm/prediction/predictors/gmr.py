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

"""3D GMR parameter output container, decoder, and inference model."""

from collections.abc import Mapping
import dataclasses
import functools
from typing import Final

from gnm import gnm_specs
from gnm.prediction.predictors import roi_inference_model
from gnm.prediction.predictors.core import camera
from gnm.prediction.predictors.metadata import gmr_metadata
from gnm.shape import gnm_shape_specs
from gnm.shape import gnm_shape_specs_utils
import jaxtyping as jt
import numpy as np
from scipy.spatial import transform
import typeguard
from typing_extensions import override

from gnm.prediction.predictors import factory_mixins

_CAMERA_TO_IMAGE_KEY: Final[str] = 'camera_to_image'
_IMAGE_PADDING_KEY: Final[str] = 'image_padding'
_IS_VALID_INTRINSICS_KEY: Final[str] = 'is_valid_intrinsics'


@jt.jaxtyped(typechecker=typeguard.typechecked)
@dataclasses.dataclass(frozen=True, kw_only=True)
class GMRPrediction:
  """Regressed 3D GNM parameters and the GNM model they apply to.

  Attributes:
    identity: Identity shape coefficients of shape `[B, D_id]`.
    expression: Expression coefficients of shape `[B, D_exp]`.
    rotations: Joint rotations in axis-angle format of shape `[B, J, 3]`.
    translation: Root 3D translation of shape `[B, 3]`.
    gnm_shape_version: Full `major.minor` version of the target GNM Shape model
      (e.g. `4.0`).
    gnm_shape_variant: Variant of the target GNM Shape model (e.g. `HEAD`).
    gnm_major_version: Major version of the target GNM model (e.g. `4`).
  """

  identity: jt.Float[np.ndarray, 'B D_id']
  expression: jt.Float[np.ndarray, 'B D_exp']
  rotations: jt.Float[np.ndarray, 'B J 3']
  translation: jt.Float[np.ndarray, 'B 3']
  gnm_shape_version: gnm_shape_specs.GNMShapeVersion
  gnm_shape_variant: gnm_shape_specs.GNMShapeVariant

  @property
  def gnm_major_version(self) -> gnm_specs.GNMMajorVersion:
    """Major version of the target GNM model."""
    return gnm_shape_specs_utils.full_version_to_major(self.gnm_shape_version)


@dataclasses.dataclass(frozen=True, kw_only=True)
class GMRDecoder:
  """Decodes raw outputs into `GMRPrediction` with rotation normalization.

  Attributes:
    metadata: Parsed `GMRMetadata` configuration.
  """

  metadata: gmr_metadata.GMRMetadata

  def __post_init__(self) -> None:
    if self.metadata.rotation_representation not in (
        gmr_metadata.RotationRepresentation.ROTMATS,
        gmr_metadata.RotationRepresentation.AXIS_ANGLE,
    ):
      raise ValueError(
          'Unsupported rotation_representation:'
          f' {self.metadata.rotation_representation}. Expected ROTMATS or'
          ' AXIS_ANGLE.'
      )
    empty_keys = [
        key_name
        for key_name, key_value in (
            ('identity_key', self.metadata.identity_key),
            ('expression_key', self.metadata.expression_key),
            ('rotations_key', self.metadata.rotations_key),
            ('translation_key', self.metadata.translation_key),
        )
        if not key_value
    ]
    if empty_keys:
      raise ValueError(
          f'GMRMetadata output keys must not be empty: {empty_keys}.'
      )

  def __call__(self, raw_outputs: Mapping[str, np.ndarray]) -> GMRPrediction:
    """Decodes raw GMR dictionary outputs into `GMRPrediction`."""
    identity = np.asarray(
        raw_outputs[self.metadata.identity_key], dtype=np.float32
    )
    expression = np.asarray(
        raw_outputs[self.metadata.expression_key], dtype=np.float32
    )
    raw_rotations = np.asarray(
        raw_outputs[self.metadata.rotations_key], dtype=np.float32
    )
    translation = np.asarray(
        raw_outputs[self.metadata.translation_key], dtype=np.float32
    )

    match self.metadata.rotation_representation:
      case gmr_metadata.RotationRepresentation.ROTMATS:
        if raw_rotations.ndim != 4 or raw_rotations.shape[-2:] != (3, 3):
          raise ValueError(
              'Expected ROTMATS of shape (B, J, 3, 3), got'
              f' {raw_rotations.shape}.'
          )
        rotation_vectors = transform.Rotation.from_matrix(
            raw_rotations.reshape(-1, 3, 3)
        ).as_rotvec()
        rotations = np.asarray(rotation_vectors, dtype=np.float32).reshape(
            *raw_rotations.shape[:-2], 3
        )
      case _:
        rotations = raw_rotations

    return GMRPrediction(
        identity=identity,
        expression=expression,
        rotations=rotations,
        translation=translation,
        gnm_shape_version=self.metadata.gnm_shape_version,
        gnm_shape_variant=self.metadata.gnm_shape_variant,
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class GMRModel(
    factory_mixins.GMRModelFactoryMixin,
    roi_inference_model.ROIInferenceModel[GMRPrediction],
):
  """High-level GMR parameter regression model bound to one signature.

  Wraps an `ROIInferenceModel` with GMR-specific input preprocessing, `ROI`
  construction from bounding boxes or 2D points, and `GMRPrediction`
  decoding.

  Any `camera_to_image` (or `PinholeIntrinsics`) passed to `predict_from_rois`
  must already be in ROI crop space (for example via
  `PinholeIntrinsics.crop(roi)`), matching `predict`.

  Attributes:
    backend: Inference backend used to execute model signatures.
    metadata: Parsed `InferenceMetadata` protobuf for the loaded model.
    signature: Name of the active serving signature bound to this instance.
    roi_framing_policy: Strategy for constructing an `ROI` from a source
      bounding rectangle, inherited from `ROIInferenceModel`.
    decoder: `GMRDecoder` built from the active signature's GMR task.
    image_key: Input tensor name for the image, from GMR task metadata.
    roi_size: Model input `(width, height)` from `metadata.roi_info.roi_size`.
    roi_expansion_factor: ROI expansion factor from `metadata.roi_info`.
    crop_to_image: Whether `metadata.roi_info.crop_to_image` is enabled.
    padding_mode: `PaddingMode` from `metadata.roi_info.padding_mode`.
    border_mode: OpenCV border mode resolved from `padding_mode`.
  """

  @functools.cached_property
  def decoder(self) -> GMRDecoder:
    """Built from the GMR task of the current signature."""
    tasks = [
        task.gmr for task in self._signature_group.tasks if task.gmr is not None
    ]
    if len(tasks) != 1:
      raise ValueError(
          f'Expected exactly 1 gmr task in signature {self.signature!r},'
          f' found {len(tasks)}.'
      )
    return GMRDecoder(metadata=tasks[0])

  @property
  def image_key(self) -> str:
    """Input name of the image, from the GMR task metadata."""

    return self.decoder.metadata.image_key or super().image_key

  @override
  def _normalize_roi_kwargs(
      self,
      kwargs: Mapping[str, object],
  ) -> dict[str, np.ndarray]:
    """Unwraps `PinholeIntrinsics` into sliceable `camera_to_image` arrays.

    Any `camera_to_image` passed to `predict_from_rois` must already be in ROI
    crop space (for example via `PinholeIntrinsics.crop(roi)`), matching
    `predict`.
    """
    normalized: dict[str, np.ndarray] = {}
    for key, value in kwargs.items():
      if key == _CAMERA_TO_IMAGE_KEY and isinstance(
          value, camera.PinholeIntrinsics
      ):
        normalized[key] = value.camera_to_image
      else:
        normalized[key] = np.asarray(value)
    return normalized

  @override
  def _prepare_inputs(
      self,
      images: jt.UInt8[np.ndarray, 'B H W 3'],
      kwargs: Mapping[str, object],
  ) -> dict[str, np.ndarray]:
    """Unwraps `PinholeIntrinsics` and fills default GMR auxiliary tensors."""
    prepared = self._normalize_roi_kwargs(kwargs)
    required = self._signature_group.required_arguments
    if _IMAGE_PADDING_KEY in required and _IMAGE_PADDING_KEY not in prepared:
      prepared[_IMAGE_PADDING_KEY] = _default_image_padding(images)
    if (
        _IS_VALID_INTRINSICS_KEY in required
        and _IS_VALID_INTRINSICS_KEY not in prepared
    ):
      prepared[_IS_VALID_INTRINSICS_KEY] = _default_is_valid_intrinsics(images)
    return prepared


def _default_image_padding(
    images: jt.UInt8[np.ndarray, 'B H W 3'],
) -> jt.UInt8[np.ndarray, 'B H W 1']:
  """Default all-ones valid pixel mask of shape `(B, H, W, 1)`."""
  return np.ones((*images.shape[:3], 1), dtype=np.uint8)


def _default_is_valid_intrinsics(
    images: jt.UInt8[np.ndarray, 'B H W 3'],
) -> jt.Bool[np.ndarray, 'B']:
  """Default all-True intrinsics validity mask of shape `(B,)`."""
  return np.ones((images.shape[0],), dtype=bool)
