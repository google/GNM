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

"""Multi-scale sliding-window ROI generation."""

from collections.abc import Sequence
import itertools

from gnm.prediction.predictors.core import rectangle
from gnm.prediction.predictors.core import region_of_interest
import jaxtyping as jt
import numpy as np

_STEP_ROUNDING_TOLERANCE = 1e-9


def prepare_multiscale_sliding_window_rois(
    search_rectangle: rectangle.Rectangle,
    destination_size: tuple[int, int] | Sequence[int],
    roi_size_ratios: Sequence[float] = (0.75, 1.0, 1.25),
    overlap: float = 0.8,
    padding: float = 0.2,
    eps: float = 1e-4,
) -> Sequence[region_of_interest.ROI]:
  """Returns multi-scale sliding-window ROIs covering `search_rectangle`.

  Args:
    search_rectangle: The bounding rectangle to cover with sliding windows.
    destination_size: The (width, height) output dimensions of each ROI.
    roi_size_ratios: Ratios scaling the search rectangle's smallest dimension.
    overlap: Desired fraction of overlap between adjacent windows in [0.0, 1.0).
    padding: Fractional padding around the search rectangle.
    eps: Small constant to ensure non-zero step size.

  Returns:
    A sequence of ROIs covering the search rectangle at multiple scales.

  Raises:
    ValueError: If `search_rectangle.is_empty` is `True`, if
      `destination_size` has non-positive width or height, if any entry in
      `roi_size_ratios` is non-positive, if `overlap` is outside `[0.0, 1.0)`,
      or if `padding < 0.0`.
  """
  if search_rectangle.is_empty:
    raise ValueError(
        'search_rectangle must be non-empty, got size'
        f' ({search_rectangle.width}, {search_rectangle.height}).'
    )
  roi_width, roi_height = destination_size[0], destination_size[1]
  if roi_width <= 0 or roi_height <= 0:
    raise ValueError(
        'destination_size width and height must both be positive values'
        f' greater than 0, got ({roi_width}, {roi_height}).'
    )
  if any(ratio <= 0.0 for ratio in roi_size_ratios):
    raise ValueError(
        f'roi_size_ratios must all be positive, got {tuple(roi_size_ratios)}.'
    )
  if overlap < 0.0 or overlap >= 1.0:
    raise ValueError(f'overlap must be in [0.0, 1.0), got {overlap}.')
  if padding < 0.0:
    raise ValueError(f'padding must be non-negative, got {padding}.')

  roi_aspect_ratio = roi_width / roi_height
  search_width = float(search_rectangle.width)
  search_height = float(search_rectangle.height)
  smallest_dimension = min(search_height, search_width)
  overlap = float(overlap)
  padding = float(padding)
  eps = float(eps)
  destination_rectangle = rectangle.Rectangle(size=(roi_width, roi_height))

  rois: list[region_of_interest.ROI] = []
  for roi_size_ratio in roi_size_ratios:
    height = smallest_dimension * float(roi_size_ratio)
    width = height * roi_aspect_ratio
    x_padding = width * padding
    y_padding = height * padding
    stride_x = max(eps, width * (1.0 - overlap))
    stride_y = max(eps, height * (1.0 - overlap))
    x_coordinates = _generate_1d_coordinates(
        -x_padding, search_width + x_padding - width, stride_x
    )
    y_coordinates = _generate_1d_coordinates(
        -y_padding, search_height + y_padding - height, stride_y
    )
    for y_coordinate, x_coordinate in itertools.product(
        y_coordinates, x_coordinates
    ):
      rois.append(
          region_of_interest.ROI(
              source_rectangle=rectangle.Rectangle(
                  top_left=(
                      float(x_coordinate + search_rectangle.left),
                      float(y_coordinate + search_rectangle.top),
                  ),
                  size=(float(width), float(height)),
              ),
              destination_rectangle=destination_rectangle,
          )
      )
  return tuple(rois)


def _generate_1d_coordinates(
    start: float,
    end: float,
    stride: float,
) -> jt.Float32[np.ndarray, 'K']:
  """Generates 1D float32 window coordinates covering `[start, end]`.

  When `end < start` the window is wider than the padded search range, so a
  single window centered on that range is returned.
  """
  # Compute in float64 and subtract a small tolerance so exact rational ratios
  # such as (w + 2 * padding * width - width) / (width * (1 - 0.8)) do not
  # round up by 1 due to IEEE-754 representation error.
  span = float(end) - float(start)
  if span < 0.0:
    return np.array([0.5 * (float(start) + float(end))], dtype=np.float32)
  num_steps = (
      max(0, int(np.ceil(span / float(stride) - _STEP_ROUNDING_TOLERANCE))) + 1
  )
  return np.linspace(float(start), float(end), num_steps, dtype=np.float32)
