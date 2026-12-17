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

"""2D bounding box visualizer and rendering utilities."""

from collections.abc import Sequence
import dataclasses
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
from gnm.prediction.fitter.visualization import text as text_module
import jaxtyping as jt
import numpy as np

_MINT: base.RgbColor = (0, 255, 128)
_ORANGE: base.RgbColor = (255, 128, 0)
_SKY_BLUE: base.RgbColor = (64, 196, 255)
_MAGENTA: base.RgbColor = (255, 64, 196)
_GOLD: base.RgbColor = (255, 220, 64)
_LAVENDER: base.RgbColor = (160, 128, 255)


@dataclasses.dataclass(frozen=True, kw_only=True)
class BoxStyle:
  """Styling options for rendering 2D bounding boxes.

  Attributes:
    thickness: Line thickness in pixels.
    corner_radius: Radius for rounded corners; 0 for standard rectangular boxes.
    show_score: Whether to overlay confidence scores.
    palette: Sequence of RGB colors cycled by color index.
  """

  thickness: int = 2
  corner_radius: int = 0
  show_score: bool = False
  palette: tuple[base.RgbColor, ...] = (
      _MINT,
      _ORANGE,
      _SKY_BLUE,
      _MAGENTA,
      _GOLD,
      _LAVENDER,
  )


def draw_single_box(
    image: jt.UInt8[np.ndarray, "H W 3"],
    box_coords: jt.Float[np.ndarray, "4"],
    *,
    color: base.RgbColor,
    style: BoxStyle = BoxStyle(),
    confidence: float | None = None,
    copy: bool = False,
) -> jt.UInt8[np.ndarray, "H W 3"]:
  """Draws a single 2D bounding box on an RGB image."""
  output_image = image.copy() if copy else image
  box_np = np.asarray(box_coords)
  if np.any(np.isnan(box_np)):
    return output_image

  coord_x1 = int(round(float(box_np[0])))
  coord_y1 = int(round(float(box_np[1])))
  coord_x2 = int(round(float(box_np[2])))
  coord_y2 = int(round(float(box_np[3])))

  min_x = min(coord_x1, coord_x2)
  max_x = max(coord_x1, coord_x2)
  min_y = min(coord_y1, coord_y2)
  max_y = max(coord_y1, coord_y2)

  radius = style.corner_radius
  box_width = max_x - min_x
  box_height = max_y - min_y
  if radius > 0 and box_width > 2 * radius and box_height > 2 * radius:
    _draw_rounded_rectangle(
        output_image,
        min_x,
        min_y,
        max_x,
        max_y,
        radius,
        color,
        style.thickness,
    )
  else:
    cv2.rectangle(
        output_image,
        (min_x, min_y),
        (max_x, max_y),
        color,
        style.thickness,
    )

  if style.show_score and confidence is not None:
    score_text = f"{confidence:.2f}"
    text_style = text_module.TextStyle(
        font_scale=1.0,
        thickness=1,
        color=color,
        location=(min_x, max(0, min_y - 14)),
    )
    text_module.image_with_text(
        output_image, score_text, style=text_style, copy=False
    )

  return output_image


def draw_boxes_on_image(
    image: jt.UInt8[np.ndarray, "H W 3"],
    boxes_xyxy: jt.Float[np.ndarray, "N 4"],
    *,
    confidences: jt.Float[np.ndarray, "N"] | None = None,
    color_indices: Sequence[int] | None = None,
    style: BoxStyle = BoxStyle(),
    copy: bool = True,
) -> jt.UInt8[np.ndarray, "H W 3"]:
  """Draws 2D bounding boxes on an RGB image."""
  output_image = image.copy() if copy else image
  boxes_np = np.asarray(boxes_xyxy)
  if boxes_np.shape[0] == 0:
    return output_image

  palette = style.palette
  palette_len = len(palette)
  num_boxes = int(boxes_np.shape[0])

  for box_index in range(num_boxes):
    color_index = (
        color_indices[box_index] if color_indices is not None else box_index
    )
    box_color = palette[color_index % palette_len]
    confidence = (
        float(confidences[box_index]) if confidences is not None else None
    )
    draw_single_box(
        output_image,
        boxes_np[box_index],
        color=box_color,
        style=style,
        confidence=confidence,
        copy=False,
    )

  return output_image


@pytree.pytree_dataclass
class BoundingBoxVisualizer(base.Visualizer):
  """Visualizes 2D bounding boxes across frames, views, and people.

  Attributes:
    boxes_key: Routing path to the BoundingBox container on collection.
    mask_key: Optional routing path to collection validity mask.
    style: BoxStyle configuration.
    canvas_initializer: Visualizer used when canvas is None.
  """

  boxes_key: routing.Key[bounding_box.BoundingBox] = routing.key(
      "collection.boxes",
      access=routing.Access.READ,
      payload_type=bounding_box.BoundingBox,
  )
  mask_key: routing.Key[object] | None = routing.key(
      "collection.mask", access=routing.Access.READ, optional=True
  )
  style: BoxStyle = pytree.field(default_factory=BoxStyle, pytree_node=False)
  canvas_initializer: base.Visualizer = pytree.field(
      default_factory=canvas_module.ImageCanvasInitializer,
      pytree_node=False,
  )

  def visualize(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters | None = None,
      *,
      canvas: base.CanvasArray | None = None,
  ) -> base.CanvasArray:
    """Draws bounding boxes onto canvas."""
    output_canvas = self.resolve_canvas(
        collection,
        parameters,
        canvas,
        canvas_initializer=self.canvas_initializer,
    )

    boxes_val = self.resolve(self.boxes_key, collection, parameters)
    boxes_obj = pending.require(boxes_val, str(self.boxes_key))
    boxes_xyxy = np.asarray(boxes_obj.xyxy)
    boxes_conf = np.asarray(boxes_obj.confidence)
    boxes_mask = np.asarray(boxes_obj.mask, dtype=bool)

    collection_mask: jt.Bool[np.ndarray, "P F U"] | None = None
    if self.mask_key is not None:
      raw_mask = self.resolve(self.mask_key, collection, parameters)
      if raw_mask is not None and raw_mask is not pending.PENDING:
        collection_mask = np.asarray(raw_mask, dtype=bool)

    num_people = collection.num_people
    num_frames = collection.num_frames
    num_views = collection.num_views
    num_canvases = output_canvas.shape[0]
    palette = self.style.palette
    palette_len = len(palette)

    for frame_index, view_index in itertools.product(
        range(num_frames), range(num_views)
    ):
      for person_index in range(num_people):
        if (
            collection_mask is not None
            and not collection_mask[person_index, frame_index, view_index]
        ):
          continue
        if not boxes_mask[person_index, frame_index, view_index]:
          continue

        canvas_person_index = 0 if num_canvases == 1 else person_index
        image_slice = output_canvas[
            canvas_person_index, frame_index, view_index
        ]
        draw_single_box(
            image=image_slice,
            box_coords=boxes_xyxy[person_index, frame_index, view_index],
            color=palette[person_index % palette_len],
            style=self.style,
            confidence=float(boxes_conf[person_index, frame_index, view_index]),
            copy=False,
        )

    return output_canvas


def _draw_rounded_rectangle(
    image: jt.UInt8[np.ndarray, "H W 3"],
    min_x: int,
    min_y: int,
    max_x: int,
    max_y: int,
    radius: int,
    color: base.RgbColor,
    thickness: int,
) -> None:
  """Draws a rounded rectangle using border lines and corner arcs."""
  cv2.line(
      image,
      (min_x + radius, min_y),
      (max_x - radius, min_y),
      color,
      thickness,
  )
  cv2.line(
      image,
      (min_x + radius, max_y),
      (max_x - radius, max_y),
      color,
      thickness,
  )
  cv2.line(
      image,
      (min_x, min_y + radius),
      (min_x, max_y - radius),
      color,
      thickness,
  )
  cv2.line(
      image,
      (max_x, min_y + radius),
      (max_x, max_y - radius),
      color,
      thickness,
  )
  cv2.ellipse(
      image,
      (min_x + radius, min_y + radius),
      (radius, radius),
      180,
      0,
      90,
      color,
      thickness,
  )
  cv2.ellipse(
      image,
      (max_x - radius, min_y + radius),
      (radius, radius),
      270,
      0,
      90,
      color,
      thickness,
  )
  cv2.ellipse(
      image,
      (max_x - radius, max_y - radius),
      (radius, radius),
      0,
      0,
      90,
      color,
      thickness,
  )
  cv2.ellipse(
      image,
      (min_x + radius, max_y - radius),
      (radius, radius),
      90,
      0,
      90,
      color,
      thickness,
  )
