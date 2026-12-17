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

"""Draws text on an image."""

import dataclasses

import cv2
import jaxtyping as jt
import numpy as np

WHITE: tuple[int, int, int] = (255, 255, 255)
BLACK: tuple[int, int, int] = (0, 0, 0)


@dataclasses.dataclass(frozen=True, kw_only=True)
class TextStyle:
  """Configuration for drawing outlined text overlays on images.

  Attributes:
    font_scale: Font scale factor multiplied by the font-specific base size.
    thickness: Stroke thickness of the foreground text in pixels.
    color: Foreground text color as an RGB tuple in [0, 255].
    outline_thickness: Border thickness around the text in pixels. Set to 0 to
      disable the outline border.
    outline_color: Outline border color as an RGB tuple in [0, 255].
    location: Top-left offset `(x, y)` in pixels before adding text height.
    font_type: OpenCV Hershey font constant (for example,
      `cv2.FONT_HERSHEY_PLAIN`).
  """

  font_scale: float = 2.0
  thickness: int = 2
  color: tuple[int, int, int] = WHITE
  outline_thickness: int = 2
  outline_color: tuple[int, int, int] = BLACK
  location: tuple[int, int] = (14, 28)
  font_type: int = cv2.FONT_HERSHEY_PLAIN


def _blend_stroke_mask(
    image: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int],
) -> None:
  """Alpha-blends a uint8 stroke mask into overlapping channels of `image`."""
  alpha = mask.astype(np.float32) / 255.0
  if image.ndim == 3:
    num_channels = min(image.shape[2], len(color))
    target = image[..., :num_channels]
    alpha = alpha[..., np.newaxis]
    color_value = np.asarray(color[:num_channels], dtype=np.float32)
  else:
    target = image
    color_value = np.float32(color[0])
  blended = target.astype(np.float32) * (1.0 - alpha) + color_value * alpha
  target[:] = np.clip(blended + 0.5, 0.0, 255.0).astype(np.uint8)


def image_with_text(
    image: jt.UInt8[np.ndarray, "H W C"],
    text: str,
    style: TextStyle = TextStyle(),
    copy: bool = True,
) -> jt.UInt8[np.ndarray, "H W C"]:
  """Draws text on an image using the provided style configuration.

  The height is determined by the thickness and the font type, see
  `cv2.getTextSize`.

  Args:
    image: The image to draw text on.
    text: The text to draw.
    style: Text styling configuration controlling font, colors, thickness,
      outline, and location.
    copy: Whether to copy the image before drawing.

  Returns:
    The image with text drawn on it.
  """
  if copy:
    image = image.copy()

  (_, text_height), _ = cv2.getTextSize(
      text,
      style.font_type,
      style.font_scale,
      style.thickness,
  )

  coord_x, coord_y = style.location

  coord_x += text_height
  coord_y += text_height

  has_extra_channels = image.ndim == 3 and image.shape[2] > len(style.color)
  if style.outline_thickness > 0 or has_extra_channels:
    # OpenCV 5 caps Hershey putText thickness, so thicker secondary strokes do
    # not expand past the foreground; build the outline by dilating the stroke,
    # and blend masks on extra-channel (e.g. RGBA) images to preserve alpha.
    foreground_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.putText(
        foreground_mask,
        text,
        (coord_x, coord_y),
        style.font_type,
        style.font_scale,
        255,
        thickness=style.thickness,
        lineType=cv2.LINE_AA,
    )
    if style.outline_thickness > 0:
      radius = style.outline_thickness
      kernel = cv2.getStructuringElement(
          cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
      )
      outline_mask = cv2.dilate(foreground_mask, kernel)
      _blend_stroke_mask(image, outline_mask, style.outline_color)
    if has_extra_channels:
      _blend_stroke_mask(image, foreground_mask, style.color)
      return image
  cv2.putText(
      image,
      text,
      (coord_x, coord_y),
      style.font_type,
      style.font_scale,
      style.color,
      thickness=style.thickness,
      lineType=cv2.LINE_AA,
  )
  return image
