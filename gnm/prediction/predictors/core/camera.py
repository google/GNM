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

"""Camera intrinsics for standalone predictors."""

from collections.abc import Sequence
import dataclasses
from typing import Self

from gnm.prediction.predictors.core import region_of_interest
import jaxtyping as jt
import numpy as np

_DEFAULT_FOV_RADIANS = np.deg2rad(60.0)


@dataclasses.dataclass(frozen=True, kw_only=True)
class PinholeIntrinsics:
  """Batched pinhole camera intrinsics passed from predictors to GNM.

  Attributes:
    camera_to_image: 3x3 camera intrinsic matrices of shape `[B, 3, 3]`, mapping
      camera-space points to pixel coordinates.
  """

  camera_to_image: jt.Float32[np.ndarray, 'B 3 3']

  def __post_init__(self) -> None:
    dtype, shape = self.camera_to_image.dtype, self.camera_to_image.shape
    if dtype != np.float32 or len(shape) != 3 or shape[1:] != (3, 3):
      raise ValueError(
          'Expected float32 camera_to_image of shape (B, 3, 3), got'
          f' dtype={dtype}, shape={shape}.'
      )

  @classmethod
  def from_image_sizes(cls, image_sizes: Sequence[tuple[int, int]]) -> Self:
    """Estimates per-item 60-deg FOV full-image intrinsics.

    Args:
      image_sizes: One full-image `(width, height)` in pixels per batch item.

    Returns:
      Full-image intrinsics with float32 `camera_to_image` of shape `[B, 3, 3]`.

    Raises:
      ValueError: If `image_sizes` is empty, does not have shape `(B, 2)`, or
        has a non-positive size.
    """
    sizes = np.asarray(image_sizes, dtype=np.float32)
    if (
        sizes.ndim != 2
        or sizes.shape[1] != 2
        or not sizes.size
        or np.any(sizes <= 0)
    ):
      raise ValueError(
          'image_sizes must be a non-empty (B, 2) sequence > 0; got'
          f' {image_sizes}.'
      )
    camera_to_image = np.zeros((len(sizes), 3, 3), dtype=np.float32)
    diagonal = np.hypot(*sizes.T)
    focal_length = diagonal / (2.0 * np.tan(0.5 * _DEFAULT_FOV_RADIANS))
    camera_to_image[:, 0, 0] = camera_to_image[:, 1, 1] = focal_length
    camera_to_image[:, :2, 2] = sizes / 2.0
    camera_to_image[:, 2, 2] = 1.0
    return cls(camera_to_image=camera_to_image)

  def crop(self, rois: Sequence[region_of_interest.ROI]) -> Self:
    """Returns intrinsics mapped into the crop space of each ROI.

    Args:
      rois: One ROI per batch item: the exact ROIs used to crop the input images
        (after aspect adjustment and expansion).

    Returns:
      Crop-space intrinsics with float32 `camera_to_image` of shape `[B, 3, 3]`.

    Raises:
      ValueError: If `len(rois)` does not match the batch size or any ROI has an
        empty source rectangle.
    """
    batch_size = self.camera_to_image.shape[0]
    if len(rois) != batch_size:
      raise ValueError(f'Expected {batch_size} rois, got {len(rois)}.')
    if any(roi.is_source_empty for roi in rois):
      raise ValueError('rois must have non-empty source rectangles.')
    source_to_roi = np.stack([
        np.vstack([roi.source_to_roi_transform, [0.0, 0.0, 1.0]])
        for roi in rois
    ])
    return type(self)(
        camera_to_image=np.asarray(
            source_to_roi @ self.camera_to_image, dtype=np.float32
        )
    )
