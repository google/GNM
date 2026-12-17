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

"""An axis-aligned 2D rectangle."""

from collections.abc import Sequence
import dataclasses
from typing import Self

import jaxtyping as jt
import numpy as np


@dataclasses.dataclass(frozen=True, kw_only=True)
class Rectangle:
  """An axis-aligned 2D rectangle.

  Attributes:
    top_left: The 2D coordinates of the rectangle's top-left corner.
    size: The size of the rectangle: (width, height).
    top: The y-coordinate of the top of the rectangle.
    left: The x-coordinate of the left of the rectangle.
    bottom: The y-coordinate of the bottom of the rectangle.
    right: The x-coordinate of the right of the rectangle.
    width: The width of the rectangle.
    height: The height of the rectangle.
    center: The middle of the rectangle.
    top_right: The 2D coordinates of the rectangle's top-right corner.
    bottom_right: The 2D coordinates of the rectangle's bottom-right corner.
    area: The area of the rectangle.
    xyxy: Rectangle coordinates as [left, top, right, bottom].
    ios: The intersection-over-self with another rectangle.
    intersection: The intersection of the rectangle with another rectangle.
    iou: The intersection-over-union of the rectangle with another rectangle.
  """

  top_left: jt.Float32[np.ndarray, '2'] | Sequence[float] = dataclasses.field(
      default_factory=lambda: np.zeros(2, dtype=np.float32)
  )
  size: jt.Float32[np.ndarray, '2'] | Sequence[float] = dataclasses.field(
      default_factory=lambda: np.ones(2, dtype=np.float32)
  )

  def __post_init__(self) -> None:
    """Ensures top_left and size as NumPy arrays."""
    top_left = np.asarray(self.top_left, dtype=np.float32)
    size = np.asarray(self.size, dtype=np.float32)
    if top_left.shape != (2,) or size.shape != (2,):
      raise ValueError('Expecting top_left and size to be 2D.')
    object.__setattr__(self, 'top_left', top_left)
    object.__setattr__(self, 'size', size)

  @property
  def top(self) -> float:
    return float(self.top_left[1])

  @property
  def left(self) -> float:
    return float(self.top_left[0])

  @property
  def bottom(self) -> float:
    return self.top + self.height

  @property
  def right(self) -> float:
    return self.left + self.width

  @property
  def width(self) -> float:
    return float(self.size[0])

  @property
  def height(self) -> float:
    return float(self.size[1])

  @property
  def center(self) -> jt.Float32[np.ndarray, '2']:
    return np.asarray(self.top_left) + np.asarray(self.size) / 2.0

  @property
  def top_right(self) -> jt.Float32[np.ndarray, '2']:
    return np.array([self.left + self.width, self.top], dtype=np.float32)

  @property
  def bottom_right(self) -> jt.Float32[np.ndarray, '2']:
    return np.asarray(self.top_left) + np.asarray(self.size)

  @property
  def xyxy(self) -> jt.Float32[np.ndarray, '4']:
    """Returns rectangle coordinates as `[left, top, right, bottom]`."""
    return np.concatenate([self.top_left, self.bottom_right], axis=0).astype(
        np.float32
    )

  @property
  def area(self) -> float:
    return self.width * self.height

  @property
  def is_empty(self) -> bool:
    """Returns True if the rectangle is empty (width <= 0 or height <= 0)."""
    return self.width <= 0 or self.height <= 0

  def intersection(self, other: Self) -> Self:
    """Returns the intersection of this rectangle with another rectangle."""
    top_left = np.maximum(self.top_left, other.top_left)
    bottom_right = np.minimum(self.bottom_right, other.bottom_right)
    size = np.maximum(bottom_right - top_left, 0.0)
    return dataclasses.replace(self, top_left=top_left, size=size)

  def clip_to_image(self, image_width: float, image_height: float) -> Self:
    """Clips this rectangle to `[0, image_width] x [0, image_height]`."""
    top_left = np.maximum(self.top_left, 0.0)
    bottom_right = np.minimum(
        self.bottom_right,
        np.array([float(image_width), float(image_height)], dtype=np.float32),
    )
    size = np.maximum(bottom_right - top_left, 0.0)
    return dataclasses.replace(self, top_left=top_left, size=size)

  def iou(self, other: Self) -> float:
    """Returns the intersection-over-union with `other` (`0.0` if empty)."""
    if self.is_empty or other.is_empty:
      return 0.0
    intersection_area = self.intersection(other).area
    union_area = self.area + other.area - intersection_area
    if union_area <= 0.0:
      return 0.0
    return float(intersection_area / union_area)

  def ios(self, other: Self) -> float:
    """Returns the intersection-over-self with `other` (`0.0` if empty)."""
    if self.is_empty:
      return 0.0
    return float(self.intersection(other).area / self.area)

  def expand(self, factor: float) -> Self:
    """Returns a Rectangle scaled up about its center by `1.0 + factor`.

    Args:
      factor: The amount to scale up the Rectangle, e.g. 0.1 to expand by 10%.
    """
    # Note: The Rectangle's center will not move during expansion.
    new_size = np.asarray(self.size) * (1.0 + factor)
    return dataclasses.replace(
        self,
        top_left=self.center - new_size / 2.0,
        size=new_size,
    )

  def set_aspect_ratio(self, aspect_ratio: float) -> Self:
    """Returns a Rectangle updated to have a desired aspect ratio.

    Args:
      aspect_ratio: width / height, e.g. 1.0 for a square.
    """

    # Option 1: keep the same width, but change height.
    new_height_1 = self.width * (1.0 / aspect_ratio)
    new_area_1 = self.width * new_height_1

    # Option 2: keep the same height, but change width.
    new_width_2 = self.height * aspect_ratio
    new_area_2 = new_width_2 * self.height

    # Pick the option with the biggest area.
    new_width = self.width if new_area_2 < new_area_1 else new_width_2
    new_height = new_height_1 if new_area_2 < new_area_1 else self.height

    new_size = np.array([new_width, new_height], dtype=np.float32)
    new_top_left = self.center - new_size / 2.0

    return dataclasses.replace(self, top_left=new_top_left, size=new_size)

  def get_affine_transform_to(
      self, other: Self
  ) -> jt.Float32[np.ndarray, '2 3']:
    """The 2x3 affine transform from this Rectangle to another Rectangle.

    Args:
      other: The target Rectangle.

    Returns:
      A 2x3 matrix transforming this Rectangle into another Rectangle.
    """
    scale = np.asarray(other.size) / np.asarray(self.size)
    delta = -np.asarray(self.top_left) * scale + np.asarray(other.top_left)
    return np.hstack([np.diag(scale), delta[:, np.newaxis]])

  @classmethod
  def from_points(cls, points: jt.Real[np.ndarray, 'N 2']) -> Self:
    """Returns a Rectangle of the bounds of a set of 2D points."""
    if not points.ndim == points.shape[-1] == 2:
      raise ValueError('points must be shaped (N, 2).')
    return cls(top_left=np.min(points, axis=0), size=np.ptp(points, axis=0))

  @classmethod
  def from_image(cls, image: jt.Shaped[np.ndarray, 'H W ...']) -> Self:
    """Returns a Rectangle of the bounds of an image."""
    height, width = image.shape[:2]
    return cls(
        top_left=np.zeros(2, dtype=np.float32),
        size=(width, height),
    )

  def contains(
      self, points: jt.Real[np.ndarray, 'N 2']
  ) -> jt.Bool[np.ndarray, 'N']:
    """Returns booleans indicating if each point is inside the rectangle."""
    lower_bound = points >= self.top_left
    upper_bound = points <= self.bottom_right
    return np.all(lower_bound, axis=-1) & np.all(upper_bound, axis=-1)

  def __add__(self, other: Self) -> Self:
    """Adds two rectangles together."""
    return dataclasses.replace(
        self,
        top_left=np.asarray(self.top_left) + np.asarray(other.top_left),
        size=np.asarray(self.size) + np.asarray(other.size),
    )

  def __mul__(self, scale: float) -> Self:
    """Scales the rectangle."""
    return dataclasses.replace(
        self,
        top_left=np.asarray(self.top_left) * scale,
        size=np.asarray(self.size) * scale,
    )
