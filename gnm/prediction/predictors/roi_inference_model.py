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

"""Base class for ROI-based high-level inference models."""

import abc
from collections.abc import Mapping, Sequence
import dataclasses
from typing import Final, Self, TypeVar

from etils import epath
from gnm.prediction.predictors import inference_model
from gnm.prediction.predictors.backends import base as backends_base
from gnm.prediction.predictors.core import rectangle
from gnm.prediction.predictors.core import region_of_interest
from gnm.prediction.predictors.metadata import inference_metadata
import jaxtyping as jt
import numpy as np
import typeguard

OutputT = TypeVar('OutputT')

DEFAULT_ROI_BATCH_SIZE: Final[int] = 32


@dataclasses.dataclass(frozen=True, kw_only=True)
class ROIInferenceModel(inference_model.InferenceModel[OutputT], abc.ABC):
  """Base class for inference models operating on region-of-interest crops.

  Extends `InferenceModel` with ROI metadata properties (`roi_size`,
  `roi_expansion_factor`, `crop_to_image`, `padding_mode`, `border_mode`),
  ROI framing helpers (`roi_from_box`, `roi_from_points`, `full_image_roi`),
  and chunked ROI extraction and batched inference via `predict_from_rois()`.

  Attributes:
    backend: Runtime-agnostic execution backend shared across model instances.
    metadata: Parsed InferenceMetadata protobuf message.
    signature: Active serving signature name bound to this model.
    roi_framing_policy: Framing policy used by `roi_from_box`,
      `roi_from_points`, and `full_image_roi`.
    available_signatures: Names of all signatures supported by this model.
    required_arguments: Required input tensor names for the bound signature.
    input_spec: Input tensor specifications keyed by argument name for
      signature.
    output_spec: Output tensor specifications keyed by output name for
      signature.
    batch_size: Static leading batch size for `image_key`, or `None` when
      dynamic.
    decoder: Task decoder callable built from the current signature.
    image_key: Input name of the image tensor in the current signature.
    roi_size: Model input `(width, height)` from `metadata.roi_info.roi_size`.
    roi_expansion_factor: ROI expansion factor from
      `metadata.roi_info.expansion_factor`.
    crop_to_image: Whether `metadata.roi_info.crop_to_image` is enabled.
    padding_mode: ROI border padding policy from
      `metadata.roi_info.padding_mode`.
    border_mode: OpenCV border mode from `metadata.roi_info.padding_mode`.
  """

  roi_framing_policy: region_of_interest.ROIFramingPolicy = (
      region_of_interest.ROIFramingPolicy.FIT_ASPECT_RATIO
  )

  def __post_init__(self) -> None:
    super().__post_init__()
    # Validate padding_mode eagerly while allowing models with unset roi_size
    # to call predict() directly.
    _ = self.padding_mode

  @classmethod
  def from_path_and_metadata(
      cls,
      checkpoint_path: epath.PathLike,
      *,
      backend_cls: type[backends_base.InferenceBackend],
      metadata: inference_metadata.InferenceMetadata,
      signature: str | None = None,
      roi_framing_policy: region_of_interest.ROIFramingPolicy = (
          region_of_interest.ROIFramingPolicy.FIT_ASPECT_RATIO
      ),
      accelerator: backends_base.Accelerator | str | None = None,
      backend_options: backends_base.BackendOptions | None = None,
  ) -> Self:
    """Constructs an ROI model from a checkpoint path, backend, and metadata.

    Args:
      checkpoint_path: Path to the exported model directory.
      backend_cls: InferenceBackend subclass to load `checkpoint_path`.
      metadata: Parsed `InferenceMetadata` configuration.
      signature: Optional signature override; defaults to
        `metadata.default_signature`.
      roi_framing_policy: Framing policy used by `roi_from_box`,
        `roi_from_points`, and `full_image_roi`.
      accelerator: Optional accelerator selection (`'cpu'`, `'gpu'`, or
        `Accelerator`); mutually exclusive with `backend_options`.
      backend_options: Optional backend-specific `BackendOptions`; mutually
        exclusive with `accelerator`.

    Returns:
      An initialized `ROIInferenceModel` subclass instance.

    Raises:
      ValueError: If both `accelerator` and `backend_options` are provided, if
        `signature` is empty, if `signature` is `None` and
        `metadata.default_signature` is unset or empty, or if the resolved
        signature is not declared in `metadata.signatures`.
    """
    model = super().from_path_and_metadata(
        checkpoint_path,
        backend_cls=backend_cls,
        metadata=metadata,
        signature=signature,
        accelerator=accelerator,
        backend_options=backend_options,
    )
    return dataclasses.replace(model, roi_framing_policy=roi_framing_policy)

  @property
  def roi_size(self) -> tuple[int, int]:
    """Model input `(width, height)` from `metadata.roi_info.roi_size`.

    Raises:
      ValueError: If `metadata.roi_info.roi_size` is unset.
    """
    size = self.metadata.roi_info.roi_size
    if size is None:
      raise ValueError('metadata.roi_info.roi_size is unset.')
    return (int(size.width), int(size.height))

  @property
  def roi_expansion_factor(self) -> float:
    """ROI expansion factor from `metadata.roi_info.expansion_factor`."""
    return float(self.metadata.roi_info.expansion_factor)

  @property
  def crop_to_image(self) -> bool:
    """Whether `metadata.roi_info.crop_to_image` is enabled."""
    return bool(self.metadata.roi_info.crop_to_image)

  @property
  def padding_mode(self) -> region_of_interest.PaddingMode:
    """ROI border padding policy from `metadata.roi_info.padding_mode`."""
    return region_of_interest.PaddingMode.from_string(
        self.metadata.roi_info.padding_mode or ''
    )

  @property
  def border_mode(self) -> int:
    """OpenCV border mode resolved from `metadata.roi_info.padding_mode`."""
    return self.padding_mode.border_mode

  def roi_from_box(self, box: rectangle.Rectangle) -> region_of_interest.ROI:
    """Creates an `ROI` from `box` using model `ROIInfo` and framing policy.

    Args:
      box: Source bounding `Rectangle` in image coordinates.

    Returns:
      `ROI` mapping the framed source rectangle to `roi_size`.
    """
    return region_of_interest.ROI.from_box(
        box,
        self.roi_size,
        self.roi_expansion_factor,
        framing_policy=self.roi_framing_policy,
    )

  def roi_from_points(
      self,
      points: jt.Float[np.ndarray, 'N 2'],
      *,
      weights: jt.Float[np.ndarray, 'N'] | None = None,
      mask: jt.Bool[np.ndarray, 'N'] | None = None,
      image_size: tuple[int, int] | None = None,
      clip_to_image: bool | None = None,
  ) -> region_of_interest.ROI:
    """Creates an `ROI` bounding valid 2D image-space `points`.

    Args:
      points: 2D `(x, y)` point coordinates of shape `[N, 2]`.
      weights: Optional per-point confidence/precision weights `[N]`; entries
        with `weights <= 0` or non-finite weights are excluded.
      mask: Optional boolean validity mask `[N]`; `False` entries are excluded.
      image_size: Optional `(width, height)` of the source image.
      clip_to_image: Whether to clip valid points to `[0, width] x [0, height]`
        before computing their bounding box. Defaults to `True` if `image_size`
        is provided, and `False` otherwise. Independent of `self.crop_to_image`.

    Returns:
      `ROI` bounding the filtered (and optionally clipped) points.

    Raises:
      ValueError: If `points` does not have shape `(N, 2)`, if `weights` or
        `mask` does not have shape `(N,)`, if `clip_to_image` is `True` while
        `image_size` is `None`, if zero finite valid points remain after
        filtering, or if valid points produce a degenerate zero-area bounding
        box.
    """
    return region_of_interest.ROI.from_points(
        points,
        self.roi_size,
        self.roi_expansion_factor,
        framing_policy=self.roi_framing_policy,
        image_size=image_size,
        weights=weights,
        mask=mask,
        clip_to_image=clip_to_image,
    )

  def full_image_roi(
      self, image: jt.UInt8[np.ndarray, 'H W 3']
  ) -> region_of_interest.ROI:
    """Creates an `ROI` spanning the full `(width, height)` of `image`."""
    return region_of_interest.ROI.from_image(
        image,
        self.roi_size,
        self.roi_expansion_factor,
        framing_policy=self.roi_framing_policy,
    )

  def predict_from_rois(
      self,
      images: (
          jt.UInt8[np.ndarray, 'B H W 3']
          | Sequence[jt.UInt8[np.ndarray, 'H W 3']]
      ),
      rois: Sequence[region_of_interest.ROI],
      *,
      batch_size: int | None = None,
      **kwargs: object,
  ) -> OutputT:
    """Extracts `rois` from `images`, runs chunked inference, and decodes once.

    Args:
      images: Batched or sequential RGB images to extract `rois` from.
      rois: Sequence of `ROI` instances defining the crop for each image.
      batch_size: Maximum batch size per chunk during inference. Defaults to
        `self.batch_size` when static, otherwise `DEFAULT_ROI_BATCH_SIZE` (32).
        When `self.batch_size` is static, any non-`None` value must equal
        `self.batch_size`, and partial trailing chunks are padded to
        `self.batch_size` by repeating the last element and sliced back to the
        original chunk length after inference.
      **kwargs: Additional model inputs batched along the leading dimension `B`.

    Returns:
      Decoded task prediction produced by `self.decoder` over concatenated
      chunk outputs.

    Raises:
      jaxtyping.TypeCheckError: If any image in `images` does not have dtype
        `uint8` and shape `(H, W, 3)`.
      ValueError: If `rois` is empty, if `len(rois) != len(images)`, if any
        `ROI` has an empty source or destination rectangle or non-uniform
        destination size, if `self.batch_size` is static and `batch_size` is
        provided with a different value, if `batch_size <= 0`, if
        `self.image_key` is duplicated in `**kwargs`, if any entry in `**kwargs`
        does not have leading dimension `len(rois)`, or if any required
        signature arguments are missing.
    """
    if not rois:
      raise ValueError('rois must not be empty.')
    if len(rois) != len(images):
      raise ValueError(
          f'Expected len(rois) == len(images), got {len(rois)} !='
          f' {len(images)}.'
      )
    _validate_rois(rois)
    static_batch_size = self.batch_size
    if static_batch_size is not None:
      if batch_size is not None and batch_size != static_batch_size:
        raise ValueError(
            f'Model has static batch_size={static_batch_size}; got'
            f' batch_size={batch_size}.'
        )
      resolved_batch_size = static_batch_size
    else:
      resolved_batch_size = (
          batch_size if batch_size is not None else DEFAULT_ROI_BATCH_SIZE
      )
      if resolved_batch_size <= 0:
        raise ValueError(
            f'batch_size must be positive, got {resolved_batch_size}.'
        )
    image_key = self.image_key
    if image_key in kwargs:
      raise ValueError(
          f'Input {image_key!r} is passed positionally via images and must not'
          ' be duplicated in **kwargs.'
      )
    normalized_kwargs = self._normalize_roi_kwargs(kwargs)
    num_rois = len(rois)
    for name, value in normalized_kwargs.items():
      if value.ndim < 1 or value.shape[0] != num_rois:
        raise ValueError(
            f'Expected {name!r} to have leading batch dimension {num_rois},'
            f' got shape {value.shape}.'
        )
    for image in images:
      _validate_rgb_image(image)
    border_mode = self.border_mode
    roi_images = [
        roi.extract_image(image, border_mode=border_mode)
        for roi, image in zip(rois, images, strict=True)
    ]
    stacked_roi_images = np.stack(roi_images, axis=0)
    combined_outputs = self._run_chunked_raw_batches(
        stacked_roi_images,
        normalized_kwargs,
        chunk_size=resolved_batch_size,
        static_batch_size=static_batch_size,
    )
    return self.decoder(combined_outputs)

  def _run_chunked_raw_batches(
      self,
      stacked_roi_images: jt.UInt8[np.ndarray, 'B H W 3'],
      normalized_kwargs: Mapping[str, np.ndarray],
      *,
      chunk_size: int,
      static_batch_size: int | None,
  ) -> dict[str, np.ndarray]:
    """Runs `_run_raw_batch` in chunks, padding trailing static batches."""
    num_items = stacked_roi_images.shape[0]
    raw_chunks: list[dict[str, np.ndarray]] = []
    for start in range(0, num_items, chunk_size):
      end = min(start + chunk_size, num_items)
      chunk_len = end - start
      chunk_images = stacked_roi_images[start:end]
      chunk_kwargs = {
          name: value[start:end] for name, value in normalized_kwargs.items()
      }
      if static_batch_size is not None and chunk_len < static_batch_size:
        chunk_images = _pad_batch_axis(chunk_images, static_batch_size)
        chunk_kwargs = {
            name: _pad_batch_axis(value, static_batch_size)
            for name, value in chunk_kwargs.items()
        }
        raw_chunk = self._run_raw_batch(chunk_images, chunk_kwargs)
        raw_chunk = {key: value[:chunk_len] for key, value in raw_chunk.items()}
      else:
        raw_chunk = self._run_raw_batch(chunk_images, chunk_kwargs)
      raw_chunks.append(raw_chunk)

    if len(raw_chunks) == 1:
      return raw_chunks[0]
    return {
        key: np.concatenate([chunk[key] for chunk in raw_chunks], axis=0)
        for key in raw_chunks[0]
    }

  def _normalize_roi_kwargs(
      self,
      kwargs: Mapping[str, object],
  ) -> dict[str, np.ndarray]:
    """Normalizes `predict_from_rois` kwargs into sliceable arrays."""
    return {key: np.asarray(value) for key, value in kwargs.items()}


def _validate_rois(rois: Sequence[region_of_interest.ROI]) -> None:
  """Validates each ROI and checks that all destination sizes match."""
  expected_size: tuple[int, int] | None = None
  for index, roi in enumerate(rois):
    roi.validate()
    destination_size = roi.destination_size
    if expected_size is None:
      expected_size = destination_size
    elif destination_size != expected_size:
      raise ValueError(
          f'Expected uniform ROI destination sizes, got {destination_size}'
          f' at index {index} vs {expected_size} at index 0.'
      )


@jt.jaxtyped(typechecker=typeguard.typechecked)
def _validate_rgb_image(
    image: jt.UInt8[np.ndarray, 'H W 3'],
) -> None:
  """Validates that `image` is a 3-channel uint8 RGB array."""
  del image


def _pad_batch_axis(
    array: jt.Shaped[np.ndarray, 'B *rest'], target_batch_size: int
) -> jt.Shaped[np.ndarray, 'B_pad *rest']:
  """Pads `array` along axis 0 to `target_batch_size` by repeating the last."""
  pad_count = target_batch_size - array.shape[0]
  if pad_count <= 0:
    return array
  pad_tail = np.repeat(array[-1:], pad_count, axis=0)
  return np.concatenate([array, pad_tail], axis=0)
