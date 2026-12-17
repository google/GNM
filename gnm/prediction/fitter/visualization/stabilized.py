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

"""Temporally stabilized ROI crop visualizer for Collections."""

import itertools

import cv2
from gnm.prediction.fitter import bounding_box
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.visualization import base
from gnm.prediction.fitter.visualization import canvas as canvas_module
import jaxtyping as jt
import numpy as np


@pytree.pytree_dataclass
class StabilizedVisualizer(base.Visualizer):
  """Crops child visualizer output to temporally smoothed ROIs per person/view.

  Attributes:
    visualizer: Child Visualizer used to render the full-frame canvas when
      `canvas` is not provided to `visualize`.
    boxes_key: Routing path to a BoundingBox container used to compute per-frame
      ROIs.
    mask_key: Optional routing path to the collection validity mask.
    roi_size: Output `(width, height)` destination size in pixels for each
      extracted ROI crop.
    smoothing_factor: Exponential moving average factor in `[0.0, 1.0)`
      weighting the previous frame's smoothed source rectangle.
    min_width_ratio: Minimum ratio `box_width / max_valid_width` required for a
      frame's ROI to be considered valid when filtering outliers.
    expansion_factor: Multiplicative expansion factor applied to the box
      dimensions.
  """

  visualizer: base.Visualizer = pytree.field(
      default_factory=canvas_module.ImageCanvasInitializer,
      pytree_node=False,
  )
  boxes_key: routing.Key[bounding_box.BoundingBox] = routing.key(
      "collection.boxes",
      access=routing.Access.READ,
      payload_type=bounding_box.BoundingBox,
  )
  mask_key: routing.Key[object] | None = routing.key(
      "collection.mask", access=routing.Access.READ, optional=True
  )
  roi_size: tuple[int, int] = pytree.field(
      default=(512, 512), pytree_node=False
  )
  smoothing_factor: float = pytree.field(default=0.9, pytree_node=False)
  min_width_ratio: float = pytree.field(default=0.3, pytree_node=False)
  expansion_factor: float = pytree.field(default=0.1, pytree_node=False)

  def __post_init__(self) -> None:
    super().__post_init__()
    base.validate_positive_size(self.roi_size, "roi_size")
    base.validate_range(
        self.smoothing_factor,
        0.0,
        1.0,
        "smoothing_factor",
        include_max=False,
    )
    base.validate_min_value(self.min_width_ratio, 0.0, "min_width_ratio")
    base.validate_min_value(self.expansion_factor, 0.0, "expansion_factor")

  def visualize(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters | None = None,
      *,
      canvas: base.CanvasArray | None = None,
  ) -> base.CanvasArray:
    """Renders child visualizer output and crops to smoothed per-person ROIs.

    Args:
      collection: Observation Collection to visualize.
      parameters: Optional FittingParameters.
      canvas: Optional existing full-frame canvas. When omitted, `visualizer` is
        used to generate the full-frame canvas.

    Returns:
      Rendered uint8 canvas cropped to stabilized ROIs with shape
      `(num_people, num_frames, num_views, roi_height, roi_width, 3)`.
    """
    source_canvas = self.resolve_canvas(
        collection, parameters, canvas, canvas_initializer=self.visualizer
    )

    boxes_resolved = self.resolve(self.boxes_key, collection, parameters)
    boxes_obj = pending.require(
        boxes_resolved, str(self.boxes_key), bounding_box.BoundingBox
    )

    batch_shape = collection.batch_shape
    num_people, num_frames, num_views = batch_shape

    boxes_xyxy = np.broadcast_to(
        np.asarray(boxes_obj.xyxy, dtype=np.float32), (*batch_shape, 4)
    )
    boxes_mask = np.broadcast_to(
        np.asarray(boxes_obj.mask, dtype=bool), batch_shape
    )

    valid_mask = np.copy(boxes_mask)
    collection_mask_resolved = (
        self.resolve(self.mask_key, collection, parameters)
        if self.mask_key is not None
        else None
    )
    coll_mask_arr: jt.Bool[np.ndarray, "P F U"] | None = None
    if (
        collection_mask_resolved is not None
        and collection_mask_resolved is not pending.PENDING
    ):
      coll_mask_arr = np.broadcast_to(
          np.asarray(collection_mask_resolved, dtype=bool), batch_shape
      )
      valid_mask = valid_mask & coll_mask_arr

    roi_width, roi_height = self.roi_size
    output = np.zeros(
        (num_people, num_frames, num_views, roi_height, roi_width, 3),
        dtype=np.uint8,
    )

    for person_index, view_index in itertools.product(
        range(num_people), range(num_views)
    ):
      _process_track(
          output=output,
          source_canvas=source_canvas,
          boxes_xyxy=boxes_xyxy,
          valid_mask=valid_mask,
          coll_mask_arr=coll_mask_arr,
          person_index=person_index,
          view_index=view_index,
          num_frames=num_frames,
          roi_width=roi_width,
          roi_height=roi_height,
          expansion_factor=self.expansion_factor,
          min_width_ratio=self.min_width_ratio,
          smoothing_factor=self.smoothing_factor,
      )

    return output


def _process_track(
    *,
    output: jt.UInt8[np.ndarray, "P F U H W 3"],
    source_canvas: base.CanvasArray,
    boxes_xyxy: jt.Float[np.ndarray, "P F U 4"],
    valid_mask: jt.Bool[np.ndarray, "P F U"],
    coll_mask_arr: jt.Bool[np.ndarray, "P F U"] | None,
    person_index: int,
    view_index: int,
    num_frames: int,
    roi_width: int,
    roi_height: int,
    expansion_factor: float,
    min_width_ratio: float,
    smoothing_factor: float,
) -> None:
  """Processes a single (person, view) track across frames."""
  track_valid = np.zeros(num_frames, dtype=bool)
  track_boxes = np.zeros((num_frames, 4), dtype=np.float32)

  for frame_index in range(num_frames):
    if valid_mask[person_index, frame_index, view_index]:
      x_min, y_min, x_max, y_max = boxes_xyxy[
          person_index, frame_index, view_index
      ]
      if x_max > x_min and y_max > y_min:
        track_valid[frame_index] = True
        track_boxes[frame_index] = [x_min, y_min, x_max, y_max]

  if not np.any(track_valid):
    return

  if min_width_ratio > 0.0:
    widths = track_boxes[track_valid, 2] - track_boxes[track_valid, 0]
    max_valid_width = float(np.max(widths))
    for frame_index in range(num_frames):
      if track_valid[frame_index]:
        box_w = track_boxes[frame_index, 2] - track_boxes[frame_index, 0]
        if box_w < min_width_ratio * max_valid_width:
          track_valid[frame_index] = False

  if not np.any(track_valid):
    return

  src_person_index = 0 if source_canvas.shape[0] == 1 else person_index
  sample_frame = source_canvas[src_person_index, 0, view_index]
  src_height, src_width = int(sample_frame.shape[0]), int(sample_frame.shape[1])

  states = np.zeros((num_frames, 4), dtype=np.float32)
  for frame_index in range(num_frames):
    if track_valid[frame_index]:
      states[frame_index] = _compute_frame_state(
          track_boxes[frame_index],
          roi_width=roi_width,
          roi_height=roi_height,
          src_width=src_width,
          src_height=src_height,
          expansion_factor=expansion_factor,
      )

  _interpolate_missing_states(states, track_valid, num_frames)

  if smoothing_factor > 0.0:
    for frame_index in range(1, num_frames):
      states[frame_index] = (
          smoothing_factor * states[frame_index - 1]
          + (1.0 - smoothing_factor) * states[frame_index]
      )

  for frame_index in range(num_frames):
    if (
        coll_mask_arr is not None
        and not coll_mask_arr[person_index, frame_index, view_index]
    ):
      continue

    frame_img = source_canvas[src_person_index, frame_index, view_index]
    center_x, center_y, box_width, box_height = states[frame_index]
    x_min = center_x - 0.5 * box_width
    y_min = center_y - 0.5 * box_height

    scale_x = float(roi_width) / float(box_width)
    scale_y = float(roi_height) / float(box_height)
    matrix = np.array(
        [[scale_x, 0.0, -x_min * scale_x], [0.0, scale_y, -y_min * scale_y]],
        dtype=np.float32,
    )
    warped = cv2.warpAffine(
        frame_img,
        matrix,
        dsize=(roi_width, roi_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    output[person_index, frame_index, view_index] = warped


def _compute_frame_state(
    box_xyxy: jt.Float[np.ndarray, "4"],
    *,
    roi_width: int,
    roi_height: int,
    src_width: int,
    src_height: int,
    expansion_factor: float,
) -> tuple[float, float, float, float]:
  """Computes expanded, aspect-adjusted, clamped `(cx, cy, width, height)`."""
  x_min, y_min, x_max, y_max = box_xyxy
  center_x = float(0.5 * (x_min + x_max))
  center_y = float(0.5 * (y_min + y_max))
  width = float(x_max - x_min) * (1.0 + 2.0 * expansion_factor)
  height = float(y_max - y_min) * (1.0 + 2.0 * expansion_factor)

  target_ratio = float(roi_width) / float(roi_height)
  current_ratio = width / height
  if current_ratio < target_ratio:
    width = height * target_ratio
  else:
    height = width / target_ratio

  if width <= src_width:
    if center_x - 0.5 * width < 0.0:
      center_x = 0.5 * width
    elif center_x + 0.5 * width > src_width:
      center_x = src_width - 0.5 * width

  if height <= src_height:
    if center_y - 0.5 * height < 0.0:
      center_y = 0.5 * height
    elif center_y + 0.5 * height > src_height:
      center_y = src_height - 0.5 * height

  return (center_x, center_y, width, height)


def _interpolate_missing_states(
    states: jt.Float[np.ndarray, "F 4"],
    track_valid: jt.Bool[np.ndarray, "F"],
    num_frames: int,
) -> None:
  """Linearly interpolates states across invalid frames in-place."""
  valid_indices = np.where(track_valid)[0]
  first_index = int(valid_indices[0])
  last_index = int(valid_indices[-1])

  for frame_index in range(first_index):
    states[frame_index] = states[first_index]

  for frame_index in range(last_index + 1, num_frames):
    states[frame_index] = states[last_index]

  for i in range(len(valid_indices) - 1):
    start = int(valid_indices[i])
    end = int(valid_indices[i + 1])
    if end - start > 1:
      for frame_index in range(start + 1, end):
        alpha = float(frame_index - start) / float(end - start)
        states[frame_index] = (1.0 - alpha) * states[start] + alpha * states[
            end
        ]
