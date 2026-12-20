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

"""Container and constructors for 2D bounding boxes in JAX."""

from typing import Self

from gnm.prediction.fitter import data_container
from gnm.prediction.fitter import pytree
import jax
import jax.numpy as jnp
import jaxtyping as jt


@pytree.pytree_dataclass
class BoundingBox(data_container.DataContainer):
  """Container for 2D bounding boxes in canonical (P, F, U, 4) format.

  Bounding box coordinates are stored in [x1, y1, x2, y2] format:
    x1, y1: top-left corner coordinates (minimum x and y)
    x2, y2: bottom-right corner coordinates (maximum x and y)

  Attributes:
    xyxy: Bounding box coordinates of shape (P, F, U, 4).
    confidence: Per-box detection confidence of shape (P, F, U).
    mask: Per-box boolean validity mask of shape (P, F, U).
  """

  xyxy: jt.Float[jt.Array, "P F U 4"]
  confidence: jt.Float[jt.Array, "P F U"]
  mask: jt.Bool[jt.Array, "P F U"]

  @classmethod
  def create(
      cls,
      xyxy: jt.Float[jt.ArrayLike, "... 4"],
      confidence: jt.Float[jt.ArrayLike, "..."] | None = None,
      mask: jt.Bool[jt.ArrayLike, "..."] | None = None,
  ) -> Self:
    """Creates a BoundingBox instance normalized to (P, F, U, 4) shape.

    Args:
      xyxy: Bounding box coordinates in [x1, y1, x2, y2] format with shape (4,),
        (F, 4), (P, F, 4), or (P, F, U, 4).
      confidence: Optional detection confidence broadcastable to (P, F, U).
        Defaults to all ones.
      mask: Optional boolean validity mask broadcastable to (P, F, U). Defaults
        to `isfinite(xyxy).all(axis=-1) & (confidence > 0)`.

    Returns:
      A standardized BoundingBox instance.

    Raises:
      ValueError: If `xyxy` has an unsupported number of dimensions or its last
        dimension is not 4, or if `confidence` / `mask` cannot be broadcast to
        `(P, F, U)`.
    """
    xyxy_array = jnp.asarray(xyxy, dtype=jnp.float32)
    if xyxy_array.ndim < 1 or xyxy_array.shape[-1] != 4:
      raise ValueError(
          "Expected at least 1D bounding box with last dimension 4"
          f" ([x1, y1, x2, y2]), got shape {xyxy_array.shape}."
      )

    if xyxy_array.ndim == 1:
      standard_xyxy = xyxy_array[jnp.newaxis, jnp.newaxis, jnp.newaxis, :]
    elif xyxy_array.ndim == 2:
      standard_xyxy = xyxy_array[jnp.newaxis, :, jnp.newaxis, :]
    elif xyxy_array.ndim == 3:
      standard_xyxy = xyxy_array[:, :, jnp.newaxis, :]
    elif xyxy_array.ndim == 4:
      standard_xyxy = xyxy_array
    else:
      raise ValueError(
          "Expected bounding box array to have 1, 2, 3, or 4 dimensions, got"
          f" {xyxy_array.ndim} with shape {xyxy_array.shape}."
      )

    target_batch_shape = standard_xyxy.shape[:3]
    confidence_array = _normalize_box_scalar(
        confidence,
        target_batch_shape=target_batch_shape,
        dtype=jnp.float32,
        default_value=1.0,
        name="confidence",
    )
    if mask is None:
      mask_array = jnp.isfinite(standard_xyxy).all(axis=-1) & (
          confidence_array > 0.0
      )
    else:
      mask_array = _normalize_box_scalar(
          mask,
          target_batch_shape=target_batch_shape,
          dtype=jnp.bool_,
          default_value=True,
          name="mask",
      )

    return cls(
        xyxy=standard_xyxy,
        confidence=confidence_array,
        mask=mask_array,
    )

  @classmethod
  def from_xywh(
      cls,
      xywh: jt.Float[jt.ArrayLike, "... 4"],
      confidence: jt.Float[jt.ArrayLike, "..."] | None = None,
      mask: jt.Bool[jt.ArrayLike, "..."] | None = None,
  ) -> Self:
    """Creates a BoundingBox from [x, y, width, height] format."""
    xywh_array = jnp.asarray(xywh, dtype=jnp.float32)
    if xywh_array.ndim < 1 or xywh_array.shape[-1] != 4:
      raise ValueError(
          "Expected at least 1D bounding box with last dimension 4"
          f" ([x, y, width, height]), got shape {xywh_array.shape}."
      )
    x_min = xywh_array[..., 0]
    y_min = xywh_array[..., 1]
    width = xywh_array[..., 2]
    height = xywh_array[..., 3]
    xyxy = jnp.stack(
        [x_min, y_min, x_min + width, y_min + height],
        axis=-1,
    )
    return cls.create(xyxy, confidence=confidence, mask=mask)

  @classmethod
  def from_cxcywh(
      cls,
      cxcywh: jt.Float[jt.ArrayLike, "... 4"],
      confidence: jt.Float[jt.ArrayLike, "..."] | None = None,
      mask: jt.Bool[jt.ArrayLike, "..."] | None = None,
  ) -> Self:
    """Creates a BoundingBox from [center_x, center_y, width, height] format."""
    cxcywh_array = jnp.asarray(cxcywh, dtype=jnp.float32)
    if cxcywh_array.ndim < 1 or cxcywh_array.shape[-1] != 4:
      raise ValueError(
          "Expected at least 1D bounding box with last dimension 4"
          " ([center_x, center_y, width, height]), got shape"
          f" {cxcywh_array.shape}."
      )
    center_x = cxcywh_array[..., 0]
    center_y = cxcywh_array[..., 1]
    width = cxcywh_array[..., 2]
    height = cxcywh_array[..., 3]
    xyxy = jnp.stack(
        [
            center_x - 0.5 * width,
            center_y - 0.5 * height,
            center_x + 0.5 * width,
            center_y + 0.5 * height,
        ],
        axis=-1,
    )
    return cls.create(xyxy, confidence=confidence, mask=mask)

  @classmethod
  def from_points(
      cls,
      points: jt.Float[jt.ArrayLike, "... L 2"],
      expansion_factor: float = 0.0,
      mask: jt.Bool[jt.ArrayLike, "... L"] | None = None,
      *,
      confidence: jt.Float[jt.ArrayLike, "..."] | None = None,
      ignore_nans: bool = False,
  ) -> Self:
    """Computes bounding boxes tightly enclosing 2D landmark coordinates.

    Args:
      points: Coordinate array of shape (..., L, 2).
      expansion_factor: Fraction to expand the bounding box width and height
        (e.g., 0.1 for 10% padding).
      mask: Optional boolean mask of shape (..., L) indicating valid points.
      confidence: Optional per-box detection confidence broadcastable to (P, F,
        U).
      ignore_nans: If True, ignores NaN/Inf points when computing bounds.

    Returns:
      A BoundingBox instance enclosing the points.

    Raises:
      ValueError: If `points` has fewer than 2 dimensions, its last dimension is
        not 2, or its landmark axis `L` is empty (`0`).
    """
    points_array = jnp.asarray(points, dtype=jnp.float32)
    if points_array.ndim < 2 or points_array.shape[-1] != 2:
      raise ValueError(
          "Expected points with at least 2 dimensions and last dimension 2,"
          f" got shape {points_array.shape}."
      )
    if points_array.shape[-2] == 0:
      raise ValueError(
          "Cannot compute bounding box from empty landmark axis (L=0) with"
          f" shape {points_array.shape}."
      )

    if mask is None:
      point_mask = jnp.ones(points_array.shape[:-1], dtype=jnp.bool_)
    else:
      point_mask = jnp.asarray(mask, dtype=jnp.bool_)

    if ignore_nans:
      point_mask = point_mask & jnp.isfinite(points_array).all(axis=-1)

    has_valid_points = jnp.any(point_mask, axis=-1)
    mask_expanded = point_mask[..., jnp.newaxis]
    points_for_min = jnp.where(mask_expanded, points_array, jnp.inf)
    points_for_max = jnp.where(mask_expanded, points_array, -jnp.inf)

    top_left = jnp.min(points_for_min, axis=-2)
    bottom_right = jnp.max(points_for_max, axis=-2)

    valid_box_expanded = has_valid_points[..., jnp.newaxis]
    top_left = jnp.where(valid_box_expanded, top_left, 0.0)
    bottom_right = jnp.where(valid_box_expanded, bottom_right, 0.0)

    if expansion_factor != 0.0:
      box_size = bottom_right - top_left
      expanded_size = box_size * (1.0 + expansion_factor)
      center_pt = (top_left + bottom_right) * 0.5
      top_left = center_pt - expanded_size * 0.5
      bottom_right = center_pt + expanded_size * 0.5

    xyxy = jnp.concatenate([top_left, bottom_right], axis=-1)
    box = cls.create(xyxy, confidence=confidence)
    valid_points_mask = _normalize_box_scalar(
        has_valid_points,
        target_batch_shape=box.batch_shape,
        dtype=jnp.bool_,
        default_value=True,
        name="mask",
    )
    return box.replace(mask=box.mask & valid_points_mask)

  @property
  def boxes(self) -> jt.Float[jt.Array, "P F U 4"]:
    """Alias for `xyxy` bounding box coordinates of shape (P, F, U, 4)."""
    return self.xyxy

  @property
  def num_people(self) -> int:
    """Number of people in the bounding box batch."""
    return int(self.xyxy.shape[0])

  @property
  def num_frames(self) -> int:
    """Number of frames per person."""
    return int(self.xyxy.shape[1])

  @property
  def num_views(self) -> int:
    """Number of camera views per frame."""
    return int(self.xyxy.shape[2])

  @property
  def batch_shape(self) -> tuple[int, int, int]:
    """Leading 3D batch dimensions (num_people, num_frames, num_views)."""
    return (self.num_people, self.num_frames, self.num_views)

  @property
  def top_left(self) -> jt.Float[jt.Array, "P F U 2"]:
    """Top-left corner coordinates [x1, y1]."""
    return self.xyxy[..., :2]

  @property
  def bottom_right(self) -> jt.Float[jt.Array, "P F U 2"]:
    """Bottom-right corner coordinates [x2, y2]."""
    return self.xyxy[..., 2:]

  @property
  def width(self) -> jt.Float[jt.Array, "P F U"]:
    """Width of each bounding box."""
    return self.xyxy[..., 2] - self.xyxy[..., 0]

  @property
  def height(self) -> jt.Float[jt.Array, "P F U"]:
    """Height of each bounding box."""
    return self.xyxy[..., 3] - self.xyxy[..., 1]

  @property
  def size(self) -> jt.Float[jt.Array, "P F U 2"]:
    """Dimensions [width, height] of each bounding box."""
    return self.bottom_right - self.top_left

  @property
  def center(self) -> jt.Float[jt.Array, "P F U 2"]:
    """Center coordinates [center_x, center_y] of each bounding box."""
    return (self.top_left + self.bottom_right) * 0.5

  @property
  def cx(self) -> jt.Float[jt.Array, "P F U"]:
    """Center x-coordinate of each bounding box."""
    return self.center[..., 0]

  @property
  def cy(self) -> jt.Float[jt.Array, "P F U"]:
    """Center y-coordinate of each bounding box."""
    return self.center[..., 1]

  @property
  def cxcywh(self) -> jt.Float[jt.Array, "P F U 4"]:
    """Center-size coordinates [cx, cy, width, height] of shape (P, F, U, 4)."""
    return jnp.concatenate([self.center, self.size], axis=-1)

  @property
  def area(self) -> jt.Float[jt.Array, "P F U"]:
    """Area of each bounding box."""
    return self.width * self.height


def _normalize_box_scalar(
    value: jt.Shaped[jt.ArrayLike, "..."] | None,
    *,
    target_batch_shape: tuple[int, ...],
    dtype: jax.typing.DTypeLike,
    default_value: float | bool,
    name: str,
) -> jt.Shaped[jt.Array, "P F U"]:
  """Normalizes and broadcasts a per-box scalar array to (P, F, U)."""
  if value is None:
    return jnp.full(target_batch_shape, default_value, dtype=dtype)
  arr = jnp.asarray(value, dtype=dtype)
  original_arr = arr
  if (
      arr.ndim == 1
      and target_batch_shape[0] == 1
      and target_batch_shape[2] == 1
  ):
    arr = arr[jnp.newaxis, :, jnp.newaxis]
  elif arr.ndim == 2 and target_batch_shape[2] == 1:
    arr = arr[:, :, jnp.newaxis]
  try:
    return jnp.broadcast_to(arr, target_batch_shape)
  except ValueError:
    # Prefer the existing compact layouts when they fit, but also accept
    # already-broadcastable shapes such as (F, 1) shared across people.
    try:
      return jnp.broadcast_to(original_arr, target_batch_shape)
    except ValueError as err:
      raise ValueError(
          f"BoundingBox {name} shape {original_arr.shape} is not broadcastable"
          f" to {target_batch_shape}."
      ) from err
