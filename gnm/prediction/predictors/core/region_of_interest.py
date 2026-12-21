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

"""A Region Of Interest for extracting a rectangle from an input image."""

import dataclasses
import enum
from typing import Final, Self

import cv2
from gnm.prediction.predictors.core import rectangle
import jaxtyping as jt
import numpy as np

_OPENCV_MAX_SIZE: Final[int] = int(np.iinfo(np.short).max)
_PRESCALE_FACTOR: Final[float] = 2.0


class PaddingMode(enum.Enum):
  """Image border padding policy for ROI extraction.

  Attributes:
    REPLICATE: Replicate edge pixels (`cv2.BORDER_REPLICATE`).
    CONSTANT: Pad with constant zeros (`cv2.BORDER_CONSTANT`).
    REFLECT: Mirror pixels across the border (`cv2.BORDER_REFLECT`).
    border_mode: Corresponding OpenCV `cv2.BORDER_*` integer constant.
  """

  REPLICATE = 'replicate'
  CONSTANT = 'constant'
  REFLECT = 'reflect'

  @classmethod
  def from_string(cls, padding_mode: str) -> Self:
    """Parses a serialized metadata `padding_mode` string into `PaddingMode`.

    Args:
      padding_mode: One of `''`, `'replicate'`, `'constant'`, or `'reflect'`
        (case-insensitive, surrounding whitespace ignored). Empty string
        defaults to `PaddingMode.REPLICATE`.

    Returns:
      Resolved `PaddingMode` enum member.

    Raises:
      ValueError: If `padding_mode` is not supported.
    """
    match padding_mode.strip().lower():
      case '' | 'replicate':
        return cls.REPLICATE
      case 'constant':
        return cls.CONSTANT
      case 'reflect':
        return cls.REFLECT
      case _:
        raise ValueError(f'Unsupported padding mode: {padding_mode!r}')

  @property
  def border_mode(self) -> int:
    """Corresponding OpenCV `cv2.BORDER_*` integer constant."""
    match self:
      case PaddingMode.REPLICATE:
        return cv2.BORDER_REPLICATE
      case PaddingMode.CONSTANT:
        return cv2.BORDER_CONSTANT
      case PaddingMode.REFLECT:
        return cv2.BORDER_REFLECT


def padding_mode_to_border_mode(padding_mode: PaddingMode | str) -> int:
  """Maps a `PaddingMode` or metadata string to an OpenCV `cv2.BORDER_*` code.

  Args:
    padding_mode: Either a `PaddingMode` enum member or one of `''`,
      `'replicate'`, `'constant'`, or `'reflect'` (case-insensitive). Empty
      string defaults to `PaddingMode.REPLICATE`.

  Returns:
    Corresponding OpenCV `cv2.BORDER_*` integer constant.

  Raises:
    ValueError: If a string `padding_mode` is not supported.
  """
  resolved_mode = (
      padding_mode
      if isinstance(padding_mode, PaddingMode)
      else PaddingMode.from_string(padding_mode)
  )
  return resolved_mode.border_mode


class ROIFramingPolicy(enum.Enum):
  """Strategy for constructing an `ROI` from a source bounding rectangle.

  Attributes:
    FIT_ASPECT_RATIO: Adjusts the source rectangle aspect ratio to match the
      destination canvas before applying `expansion_factor`.
    DIRECT_RESIZE: Preserves the source rectangle aspect ratio and relies on
      anisotropic resizing into the destination canvas.
  """

  FIT_ASPECT_RATIO = 'fit_aspect_ratio'
  DIRECT_RESIZE = 'direct_resize'


class OpenCVImageSizeTooLargeError(ValueError):
  """Image size is too large for OpenCV's warpAffine."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class ROI:
  """A Region Of Interest for extracting a rectangle from an input image.

  Supports axis-aligned rectangles as source and destination (aka ROI) regions.

  Attributes:
    source_rectangle: The rectangle in the source region which to be extracted.
    destination_rectangle: The rectangle which the source will be warped to. For
      an ROI of size 256x320: Rectangle(top_left=(0, 0), size=(256, 320)).
    destination_size: Integer `(width, height)` pixel dimensions of
      `destination_rectangle`.
    source_to_roi_transform: Source to ROI transformation.
    roi_to_source_transform: ROI to source affine transformation.
  """

  source_rectangle: rectangle.Rectangle
  destination_rectangle: rectangle.Rectangle

  @property
  def destination_size(self) -> tuple[int, int]:
    """Integer `(width, height)` pixel size of `destination_rectangle`."""
    return (
        int(self.destination_rectangle.width),
        int(self.destination_rectangle.height),
    )

  def validate(self) -> None:
    """Validates finite, non-empty rectangles and positive pixel output size.

    Raises:
      ValueError: If `source_rectangle` or `destination_rectangle` has
        non-finite coordinates or is empty, or if `destination_size` has a
        non-positive integer dimension (e.g., sub-pixel size `< 1`).
    """
    source_finite = np.all(
        np.isfinite(self.source_rectangle.top_left)
    ) and np.all(np.isfinite(self.source_rectangle.size))
    if not source_finite or self.source_rectangle.is_empty:
      raise ValueError(
          'ROI has an invalid or empty source rectangle:'
          f' {self.source_rectangle}.'
      )
    dest_finite = np.all(
        np.isfinite(self.destination_rectangle.top_left)
    ) and np.all(np.isfinite(self.destination_rectangle.size))
    if not dest_finite or self.destination_rectangle.is_empty:
      raise ValueError(
          'ROI has an invalid or empty destination rectangle:'
          f' {self.destination_rectangle}.'
      )
    dest_width, dest_height = self.destination_size
    if dest_width < 1 or dest_height < 1:
      raise ValueError(
          'ROI destination size must be at least 1x1 pixels, got'
          f' {self.destination_rectangle.size}.'
      )

  @property
  def source_to_roi_transform(self) -> jt.Float32[np.ndarray, '2 3']:
    return self.source_rectangle.get_affine_transform_to(
        self.destination_rectangle
    )

  @property
  def roi_to_source_transform(self) -> jt.Float32[np.ndarray, '2 3']:
    return self.destination_rectangle.get_affine_transform_to(
        self.source_rectangle
    )

  @property
  def roi_scale(self) -> float:
    """The scale of the ROI with respect to the original region in the image."""
    return float(
        np.mean(
            np.asarray(self.destination_rectangle.size)
            / np.asarray(self.source_rectangle.size)
        )
    )

  @property
  def is_source_empty(self) -> bool:
    """Whether the source rectangle is empty (width <= 0 or height <= 0)."""
    return self.source_rectangle.is_empty

  @property
  def exceeds_opencv_max_size(self) -> bool:
    """Returns True if the destination rectangle exceeds OpenCV max size."""
    dest_width, dest_height = self.destination_rectangle.size
    return dest_height >= _OPENCV_MAX_SIZE or dest_width >= _OPENCV_MAX_SIZE

  def will_prescale_to_empty(self, height_width: tuple[int, int]) -> bool:
    """Checks if prescaling rounds either image dimension to zero or less.

    Args:
      height_width: The `(height, width)` shape of the image.

    Returns:
      `True` if prescaling runs and rounds either dimension to `<= 0`, `False`
      otherwise.
    """
    prescaled = self._prescaled_height_width(height_width)
    if prescaled is None:
      return False
    scaled_height, scaled_width = prescaled
    return scaled_height <= 0 or scaled_width <= 0

  def will_trigger_opencv_error(self, height_width: tuple[int, int]) -> bool:
    """Checks if extracting the ROI raises OpenCVImageSizeTooLargeError.

    Args:
      height_width: The (height, width) shape of the image.

    Returns:
      True if extract_image will raise OpenCVImageSizeTooLargeError, False
      otherwise.
    """
    if self.exceeds_opencv_max_size:
      return True

    prescaled = self._prescaled_height_width(height_width)
    if prescaled is not None:
      scaled_height, scaled_width = prescaled
      return (
          scaled_height <= 0
          or scaled_width <= 0
          or scaled_height >= _OPENCV_MAX_SIZE
          or scaled_width >= _OPENCV_MAX_SIZE
      )
    height, width = height_width
    return height >= _OPENCV_MAX_SIZE or width >= _OPENCV_MAX_SIZE

  def percent_outside_image(
      self, image: jt.Shaped[np.ndarray, 'H W ...']
  ) -> float:
    """The percentage of the ROI that is outside the image, in [0, 1]."""
    rect = self.source_rectangle
    bounds = rectangle.Rectangle.from_image(image)
    return 1.0 - rect.intersection(bounds).area / rect.area

  def extract_image(
      self,
      source_image: (
          jt.UInt8[np.ndarray, 'H W ...'] | jt.Float[np.ndarray, 'H W ...']
      ),
      border_mode: int = cv2.BORDER_REPLICATE,
  ) -> (
      jt.UInt8[np.ndarray, 'H_out W_out ...']
      | jt.Float[np.ndarray, 'H_out W_out ...']
  ):
    """Extracts the ROI from the source-region in an image.

    Args:
      source_image: The image from which to extract the ROI.
      border_mode: The border mode to use for the OpenCV warpAffine function.

    Returns:
      An image sized destination_rectangle.size containing the source_rectangle
      from the source image.
    Raises:
      OpenCVImageSizeTooLargeError: If the height or width of the image is
        larger than the maximum short int.
    """
    if self.will_trigger_opencv_error(source_image.shape[:2]):
      # `cv2.warpAffine` will not process images with size larger than the
      # largest short integer (SHRT_MAX). OpenCV has an assertion that checks
      # for this condition, which will cause a SEGFAULT if we do not raise this
      # error.
      height, width = source_image.shape[:2]
      raise OpenCVImageSizeTooLargeError(
          'Image or ROI size too large for OpenCV warpAffine: image (H, W) ='
          f' ({height}, {width}), destination size ='
          f' {self.destination_rectangle.size}, max = {_OPENCV_MAX_SIZE}.'
      )

    # NOTE: cv2.INTER_AREA not implemented for cv2.warpAffine(), so we first
    # resize the image down before extracting the ROI region with warpAffine.
    # Without this, we will get resampling artifacts in the extracted ROI.
    transform = self.source_to_roi_transform
    scale = self.roi_scale * _PRESCALE_FACTOR  # 2x to prevent over-blurring.
    if scale < 1.0:
      source_image_resized = cv2.resize(
          source_image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
      )
      # Map resized pixel coordinates back to the source image. `cv2.resize`
      # aligns pixel centers, `x = (u + 0.5) / scale - 0.5`, rather than
      # mapping `x = u / scale`.
      offset = 0.5 / scale - 0.5
      resized_to_source = np.array([
          [1.0 / scale, 0.0, offset],
          [0.0, 1.0 / scale, offset],
          [0.0, 0.0, 1.0],
      ])
      transform = transform @ resized_to_source
    else:
      source_image_resized = source_image

    return cv2.warpAffine(
        source_image_resized,
        transform,
        self.destination_size,
        flags=cv2.INTER_LINEAR,
        borderMode=border_mode,
    )

  def map_roi_points_to_source(
      self, points: jt.Float[np.ndarray, 'N 2']
  ) -> jt.Float[np.ndarray, 'N 2']:
    """Maps points from ROI-space to the source rectangle.

    Args:
      points: The 2D points in the space of the ROI.

    Returns:
      2D points in the space of the source image.
    """
    return np.insert(points, 2, 1.0, 1) @ self.roi_to_source_transform.T

  def map_source_points_to_roi(
      self, points: jt.Float[np.ndarray, 'N 2']
  ) -> jt.Float[np.ndarray, 'N 2']:
    """Maps points from the source image to the ROI.

    Args:
      points: The 2D points in the source image.

    Returns:
      2D points in the space of the ROI image.
    """
    return np.insert(points, 2, 1.0, 1) @ self.source_to_roi_transform.T

  @classmethod
  def from_box(
      cls,
      box: rectangle.Rectangle,
      roi_size: tuple[int, int],
      expansion_factor: float = 0.0,
      *,
      framing_policy: ROIFramingPolicy = ROIFramingPolicy.FIT_ASPECT_RATIO,
  ) -> Self:
    """Creates an `ROI` from `box` according to `framing_policy`.

    Args:
      box: Source bounding `Rectangle` in image coordinates.
      roi_size: Destination `(width, height)` of the extracted ROI.
      expansion_factor: Fractional expansion applied to the framed box.
      framing_policy: Strategy for framing `box` into the destination canvas.

    Returns:
      `ROI` mapping the framed source rectangle to `roi_size`.

    Raises:
      ValueError: If `framing_policy` is not a recognized `ROIFramingPolicy`.
    """
    roi_width, roi_height = roi_size
    source_rectangle = box
    match framing_policy:
      case ROIFramingPolicy.FIT_ASPECT_RATIO:
        source_rectangle = source_rectangle.set_aspect_ratio(
            roi_width / roi_height
        )
      case ROIFramingPolicy.DIRECT_RESIZE:
        pass
      case _:
        raise ValueError(f'Unsupported framing_policy: {framing_policy!r}')
    source_rectangle = source_rectangle.expand(expansion_factor)
    return cls(
        source_rectangle=source_rectangle,
        destination_rectangle=rectangle.Rectangle(size=(roi_width, roi_height)),
    )

  @classmethod
  def from_points(
      cls,
      points: jt.Float[np.ndarray, 'N 2'],
      roi_size: tuple[int, int],
      expansion_factor: float = 0.0,
      *,
      framing_policy: ROIFramingPolicy = ROIFramingPolicy.FIT_ASPECT_RATIO,
      image_size: tuple[int, int] | None = None,
      weights: jt.Float[np.ndarray, 'N'] | None = None,
      mask: jt.Bool[np.ndarray, 'N'] | None = None,
      clip_to_image: bool | None = None,
  ) -> Self:
    """Creates an `ROI` bounding valid 2D image-space `points`.

    Args:
      points: 2D `(x, y)` point coordinates of shape `[N, 2]`.
      roi_size: Destination `(width, height)` of the extracted ROI.
      expansion_factor: Fractional expansion applied to the framed box.
      framing_policy: Strategy for framing the point bounding box.
      image_size: Optional `(width, height)` of the source image.
      weights: Optional per-point confidence/precision weights `[N]`; entries
        with `weights <= 0` or non-finite weights are excluded.
      mask: Optional boolean validity mask `[N]`; `False` entries are excluded.
      clip_to_image: Whether to clip valid point coordinates to `[0, width] x
        [0, height]` before computing the tight bounding box. Defaults to `True`
        if `image_size` is provided, and `False` otherwise.

    Returns:
      `ROI` bounding the filtered (and optionally clipped) points.

    Raises:
      ValueError: If `points` does not have shape `(N, 2)`, if `weights` or
        `mask` does not have shape `(N,)`, if `clip_to_image` is `True` while
        `image_size` is `None`, if zero finite valid points remain after
        filtering, or if the valid points produce a degenerate zero-area
        bounding box (e.g., single point, collinear points, or all points
        clipped onto an image edge).
    """
    if clip_to_image is None:
      clip_to_image = image_size is not None
    if clip_to_image and image_size is None:
      raise ValueError(
          'image_size must be provided when clip_to_image is True.'
      )
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2:
      raise ValueError(f'Expected points of shape (N, 2), got {points.shape}.')
    num_points = points.shape[0]
    valid_mask = np.all(np.isfinite(points), axis=-1)
    if weights is not None:
      weights_array = np.asarray(weights, dtype=np.float32)
      if weights_array.shape != (num_points,):
        raise ValueError(
            f'Expected weights of shape ({num_points},), got'
            f' {weights_array.shape}.'
        )
      valid_mask = (
          valid_mask & np.isfinite(weights_array) & (weights_array > 0.0)
      )
    if mask is not None:
      mask_array = np.asarray(mask, dtype=bool)
      if mask_array.shape != (num_points,):
        raise ValueError(
            f'Expected mask of shape ({num_points},), got {mask_array.shape}.'
        )
      valid_mask = valid_mask & mask_array
    if not np.any(valid_mask):
      raise ValueError(
          'At least one finite valid point is required to compute an ROI.'
      )
    points = points[valid_mask]
    if clip_to_image:
      assert image_size is not None
      width, height = image_size
      points = np.clip(points, (0.0, 0.0), (float(width), float(height)))
    box = rectangle.Rectangle.from_points(points)
    if box.is_empty:
      raise ValueError(
          'Valid points produce a degenerate zero-area bounding box with size'
          f' {tuple(box.size)}.'
      )
    return cls.from_box(
        box,
        roi_size,
        expansion_factor,
        framing_policy=framing_policy,
    )

  @classmethod
  def from_image(
      cls,
      image: jt.Shaped[np.ndarray, 'H W ...'],
      roi_size: tuple[int, int],
      expansion_factor: float = 0.0,
      *,
      framing_policy: ROIFramingPolicy = ROIFramingPolicy.FIT_ASPECT_RATIO,
  ) -> Self:
    """Creates an `ROI` spanning the full `(width, height)` of `image`."""
    return cls.from_box(
        rectangle.Rectangle.from_image(image),
        roi_size,
        expansion_factor,
        framing_policy=framing_policy,
    )

  def _prescaled_height_width(
      self, height_width: tuple[int, int]
  ) -> tuple[int, int] | None:
    """Returns prescaled `(height, width)` when downscaling, else `None`."""
    scale = self.roi_scale * _PRESCALE_FACTOR
    if scale < 1.0:
      height, width = height_width
      return (int(round(scale * height)), int(round(scale * width)))
    return None
