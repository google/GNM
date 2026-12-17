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

"""PyTree container structure holding all fitting observations."""

from typing import Self, TypeAlias

from gnm.prediction.fitter import bounding_box
from gnm.prediction.fitter import correspondences as correspondences_module
from gnm.prediction.fitter import data_container
from gnm.prediction.fitter import landmarks as landmarks_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import slicing
import jax.numpy as jnp
import jaxtyping as jt

ImageArray: TypeAlias = jt.UInt8[jt.Array, "#P F U H W 3"]
ImageArrayLike: TypeAlias = jt.UInt8[jt.ArrayLike, "... H W 3"]


@pytree.pytree_dataclass
class Collection(data_container.DataContainer):
  """PyTree container holding all observations for GNM fitting.

  Attributes:
    landmarks: Standardized dense landmarks container of shape (P, F, U, L, 2)
      or PENDING sentinel.
    image: Optional uint8 RGB observation image(s) of shape (#P, F, U, H, W, 3)
      or PENDING sentinel.
    boxes: Optional 2D bounding boxes of shape (P, F, U, 4) or PENDING sentinel.
    mask: Optional boolean observation validity mask of shape (P, F, U).
  """

  landmarks: pending.Pending[landmarks_module.Landmarks] = pending.PENDING
  image: pending.Pending[ImageArray] = pending.PENDING
  boxes: pending.Pending[bounding_box.BoundingBox] = pending.PENDING
  mask: jt.Bool[jt.Array, "P F U"] | None = None

  @classmethod
  def create(
      cls,
      landmarks: pending.Pending[landmarks_module.Landmarks] = pending.PENDING,
      image: pending.Pending[ImageArrayLike] = pending.PENDING,
      boxes: pending.Pending[bounding_box.BoundingBox] = pending.PENDING,
      mask: jt.Bool[jt.ArrayLike, "..."] | None = None,
  ) -> Self:
    """Creates an observation Collection wrapping a Landmarks instance.

    Args:
      landmarks: Optional Landmarks container or PENDING sentinel.
      image: Optional observation image or PENDING sentinel.
      boxes: Optional BoundingBox container or PENDING sentinel.
      mask: Optional boolean validity mask of shape broadcastable to (P, F, U).

    Returns:
      Collection containing the observations.
    """
    normalized_image = _normalize_optional_image(image)
    intermediate = cls(
        landmarks=landmarks,
        image=normalized_image,
        boxes=boxes,
        mask=None,
    )
    normalized_mask = (
        _normalize_optional_mask(mask, intermediate.batch_shape)
        if mask is not None
        else None
    )
    return intermediate.replace(mask=normalized_mask)

  @classmethod
  def from_single_image(
      cls,
      points: jt.Float[jt.ArrayLike, "L 2"],
      correspondences: (
          correspondences_module.CorrespondencesProtocol | None
      ) = None,
      weights: jt.Float[jt.ArrayLike, "L"] | None = None,
      landmark_mask: jt.Bool[jt.ArrayLike, "L"] | None = None,
      image: pending.Pending[ImageArrayLike] = pending.PENDING,
      boxes: pending.Pending[bounding_box.BoundingBox] = pending.PENDING,
      mask: jt.Bool[jt.ArrayLike, "..."] | None = None,
  ) -> Self:
    """Creates an observation Collection for a single image with 1 person."""
    landmarks_obj = landmarks_module.Landmarks.from_single_image(
        points=points,
        correspondences=correspondences,
        weights=weights,
        mask=landmark_mask,
    )
    return cls.create(
        landmarks=landmarks_obj, image=image, boxes=boxes, mask=mask
    )

  @classmethod
  def from_same_person_images(
      cls,
      points: jt.Float[jt.ArrayLike, "F L 2"],
      correspondences: (
          correspondences_module.CorrespondencesProtocol | None
      ) = None,
      weights: jt.Float[jt.ArrayLike, "F L"] | None = None,
      landmark_mask: jt.Bool[jt.ArrayLike, "F L"] | None = None,
      image: pending.Pending[ImageArrayLike] = pending.PENDING,
      boxes: pending.Pending[bounding_box.BoundingBox] = pending.PENDING,
      mask: jt.Bool[jt.ArrayLike, "..."] | None = None,
  ) -> Self:
    """Creates a Collection for multiple frames of the same person."""
    landmarks_obj = landmarks_module.Landmarks.from_same_person_images(
        points=points,
        correspondences=correspondences,
        weights=weights,
        mask=landmark_mask,
    )
    return cls.create(
        landmarks=landmarks_obj, image=image, boxes=boxes, mask=mask
    )

  @classmethod
  def from_multi_person_images(
      cls,
      points: jt.Float[jt.ArrayLike, "P L 2"],
      correspondences: (
          correspondences_module.CorrespondencesProtocol | None
      ) = None,
      weights: jt.Float[jt.ArrayLike, "P L"] | None = None,
      landmark_mask: jt.Bool[jt.ArrayLike, "P L"] | None = None,
      image: pending.Pending[ImageArrayLike] = pending.PENDING,
      boxes: pending.Pending[bounding_box.BoundingBox] = pending.PENDING,
      mask: jt.Bool[jt.ArrayLike, "..."] | None = None,
  ) -> Self:
    """Creates a Collection for multiple people in a single frame."""
    points_array = jnp.asarray(points, dtype=jnp.float32)
    if points_array.ndim != 3 or points_array.shape[-1] != 2:
      raise ValueError(
          "Expected 3D points array (P, L, 2), got"
          f" {points_array.ndim}D with shape {points_array.shape}."
      )
    expanded_points = points_array[:, jnp.newaxis, jnp.newaxis, :, :]
    if weights is not None:
      weights_array = jnp.asarray(weights, dtype=jnp.float32)
      expanded_weights = (
          weights_array[:, jnp.newaxis, jnp.newaxis, :]
          if weights_array.ndim == 2
          else weights_array
      )
    else:
      expanded_weights = None
    if landmark_mask is not None:
      mask_array = jnp.asarray(landmark_mask, dtype=jnp.bool_)
      expanded_mask = (
          mask_array[:, jnp.newaxis, jnp.newaxis, :]
          if mask_array.ndim == 2
          else mask_array
      )
    else:
      expanded_mask = None
    landmarks_obj = landmarks_module.Landmarks.create(
        points=expanded_points,
        correspondences=correspondences,
        weights=expanded_weights,
        mask=expanded_mask,
    )
    if image is not pending.PENDING:
      image_array = jnp.asarray(image)
      if image_array.ndim == 4:
        image = image_array[:, jnp.newaxis, jnp.newaxis, ...]
    if mask is not None:
      collection_mask_array = jnp.asarray(mask, dtype=jnp.bool_)
      if collection_mask_array.ndim == 1:
        mask = collection_mask_array[:, jnp.newaxis, jnp.newaxis]
    return cls.create(
        landmarks=landmarks_obj, image=image, boxes=boxes, mask=mask
    )

  @classmethod
  def from_video(
      cls,
      points: jt.Float[jt.ArrayLike, "F L 2"],
      correspondences: (
          correspondences_module.CorrespondencesProtocol | None
      ) = None,
      weights: jt.Float[jt.ArrayLike, "F L"] | None = None,
      landmark_mask: jt.Bool[jt.ArrayLike, "F L"] | None = None,
      image: pending.Pending[ImageArrayLike] = pending.PENDING,
      boxes: pending.Pending[bounding_box.BoundingBox] = pending.PENDING,
      mask: jt.Bool[jt.ArrayLike, "..."] | None = None,
  ) -> Self:
    """Creates an observation Collection for a video sequence of 1 person."""
    landmarks_obj = landmarks_module.Landmarks.from_video(
        points=points,
        correspondences=correspondences,
        weights=weights,
        mask=landmark_mask,
    )
    return cls.create(
        landmarks=landmarks_obj, image=image, boxes=boxes, mask=mask
    )

  @property
  def num_people(self) -> int:
    """Number of distinct individuals in the observation batch."""
    return self.batch_shape[0]

  @property
  def num_frames(self) -> int:
    """Number of temporal frames per individual."""
    return self.batch_shape[1]

  @property
  def num_views(self) -> int:
    """Number of camera views per frame."""
    return self.batch_shape[2]

  @property
  def num_landmarks(self) -> int:
    """Number of 2D landmarks per observation."""
    if self.landmarks is pending.PENDING or self.landmarks is None:
      raise ValueError("landmarks is not populated (got PENDING or None).")
    return self.landmarks.num_landmarks

  @property
  def batch_shape(self) -> tuple[int, int, int]:
    """Leading 3D batch dimensions (num_people, num_frames, num_views)."""
    shapes: list[tuple[int, int, int]] = []
    if self.landmarks is not pending.PENDING and self.landmarks is not None:
      shapes.append(self.landmarks.batch_shape)
    if self.boxes is not pending.PENDING and self.boxes is not None:
      shapes.append(self.boxes.batch_shape)
    if self.mask is not None and self.mask is not pending.PENDING:
      shapes.append((
          int(self.mask.shape[0]),
          int(self.mask.shape[1]),
          int(self.mask.shape[2]),
      ))
    if self.image is not pending.PENDING and self.image is not None:
      shapes.append((
          int(self.image.shape[0]),
          int(self.image.shape[1]),
          int(self.image.shape[2]),
      ))
    if not shapes:
      raise ValueError(
          "Cannot infer batch_shape from empty Collection (all fields are"
          " PENDING or None)."
      )
    max_people = max(shape[0] for shape in shapes)
    max_frames = max(shape[1] for shape in shapes)
    max_views = max(shape[2] for shape in shapes)
    for shape in shapes:
      if shape[0] not in (1, max_people):
        raise ValueError(
            f"Incompatible person batch dimension {shape[0]} vs max"
            f" {max_people}."
        )
      if shape[1] not in (1, max_frames):
        raise ValueError(
            f"Incompatible frame batch dimension {shape[1]} vs max"
            f" {max_frames}."
        )
      if shape[2] not in (1, max_views):
        raise ValueError(
            f"Incompatible view batch dimension {shape[2]} vs max {max_views}."
        )
    return (max_people, max_frames, max_views)

  @property
  def image_size(self) -> tuple[int, int] | None:
    """Returns `(width, height)` when `image` is populated, else `None`."""
    if self.image is pending.PENDING or self.image is None:
      return None
    height = int(self.image.shape[-3])
    width = int(self.image.shape[-2])
    return (width, height)

  @property
  def points(self) -> jt.Float[jt.Array, "P F U L 2"]:
    """Extracted 2D landmark point coordinates."""
    if self.landmarks is pending.PENDING or self.landmarks is None:
      raise ValueError("landmarks is not populated (got PENDING or None).")
    return self.landmarks.points

  @property
  def weights(self) -> jt.Float[jt.Array, "P F U L"]:
    """Extracted landmark confidence weights."""
    if self.landmarks is pending.PENDING or self.landmarks is None:
      raise ValueError("landmarks is not populated (got PENDING or None).")
    return self.landmarks.weights

  @property
  def landmark_mask(self) -> jt.Bool[jt.Array, "P F U L"]:
    """Extracted per-landmark boolean validity mask."""
    if self.landmarks is pending.PENDING or self.landmarks is None:
      raise ValueError("landmarks is not populated (got PENDING or None).")
    return self.landmarks.mask

  @property
  def correspondences(
      self,
  ) -> correspondences_module.CorrespondencesProtocol | None:
    """Extracted landmark correspondence mapping."""
    if self.landmarks is pending.PENDING or self.landmarks is None:
      return None
    return self.landmarks.correspondences

  def get_person(self, person_index: int) -> Self:
    """Returns a `(1, F, U)` slice for `person_index`."""
    return self[person_index, :, :]

  def get_frame(self, frame_index: int) -> Self:
    """Returns a `(P, 1, U)` slice for `frame_index`."""
    return self[:, frame_index, :]

  def get_view(self, view_index: int) -> Self:
    """Returns a `(P, F, 1)` slice for `view_index`."""
    return self[:, :, view_index]

  def __getitem__(self, key: slicing.IndexKey) -> Self:
    """Slices the collection along (P, F, U) while preserving batch rank."""
    if key is None:
      return self
    sliced = super().__getitem__(key)
    has_populated = (
        (
            sliced.landmarks is not pending.PENDING
            and sliced.landmarks is not None
        )
        or (sliced.boxes is not pending.PENDING and sliced.boxes is not None)
        or (sliced.mask is not None and sliced.mask is not pending.PENDING)
        or (sliced.image is not pending.PENDING and sliced.image is not None)
    )
    if has_populated:
      new_mask = slicing.apply_sampled_mask(
          key, sliced.mask, sliced.batch_shape
      )
      if new_mask is not sliced.mask:
        return sliced.replace(mask=new_mask)
    return sliced

  def validate(self) -> None:
    """Validates structural invariants and dimension consistency."""
    if self.landmarks is not pending.PENDING and self.landmarks is not None:
      if not isinstance(self.landmarks, landmarks_module.Landmarks):
        raise TypeError(
            "Expected landmarks to be a Landmarks instance, got"
            f" {type(self.landmarks)}."
        )
      self.landmarks.validate()
    if self.boxes is not pending.PENDING and self.boxes is not None:
      if not isinstance(self.boxes, bounding_box.BoundingBox):
        raise TypeError(
            "Expected boxes to be a BoundingBox instance, got"
            f" {type(self.boxes)}."
        )
    if self.mask is not None and self.mask is not pending.PENDING:
      if self.mask.ndim != 3:
        raise ValueError(
            "Expected 3D collection mask with shape (P, F, U), got"
            f" {self.mask.ndim}D with shape {self.mask.shape}."
        )
    if self.image is not pending.PENDING and self.image is not None:
      if self.image.ndim != 6 or self.image.shape[-1] != 3:
        raise ValueError(
            "Expected 6D image array with shape (#P, F, U, H, W, 3), got"
            f" shape {self.image.shape}."
        )
      if self.image.dtype != jnp.uint8:
        raise ValueError(
            f"Expected uint8 image array, got dtype {self.image.dtype}."
        )

    has_populated = (
        (self.landmarks is not pending.PENDING and self.landmarks is not None)
        or (self.boxes is not pending.PENDING and self.boxes is not None)
        or (self.mask is not None and self.mask is not pending.PENDING)
        or (self.image is not pending.PENDING and self.image is not None)
    )
    if not has_populated:
      return

    batch_shape = self.batch_shape
    if (
        self.landmarks is not pending.PENDING
        and self.landmarks is not None
        and self.landmarks.batch_shape != batch_shape
    ):
      raise ValueError(
          f"Landmarks batch dimensions {self.landmarks.batch_shape} do not"
          f" match collection batch dimensions {batch_shape}."
      )
    if (
        self.boxes is not pending.PENDING
        and self.boxes is not None
        and self.boxes.batch_shape != batch_shape
    ):
      raise ValueError(
          f"Bounding box batch dimensions {self.boxes.batch_shape} do not"
          f" match collection batch dimensions {batch_shape}."
      )
    if (
        self.mask is not None
        and self.mask is not pending.PENDING
        and self.mask.shape != batch_shape
    ):
      raise ValueError(
          f"Collection mask shape {self.mask.shape} does not match"
          f" collection batch shape {batch_shape}."
      )
    if self.image is not pending.PENDING and self.image is not None:
      if self.image.shape[0] not in (1, self.num_people) or (
          self.image.shape[1:3] != (self.num_frames, self.num_views)
      ):
        raise ValueError(
            f"Image batch dimensions {self.image.shape[:3]} are incompatible"
            f" with collection batch shape {batch_shape}."
        )


def _normalize_optional_image(
    image: pending.Pending[ImageArrayLike],
) -> pending.Pending[ImageArray]:
  """Normalizes optional uint8 images to a 6D (#P, F, U, H, W, 3) array."""
  if image is pending.PENDING:
    return pending.PENDING
  image_array = jnp.asarray(image)
  if image_array.dtype != jnp.uint8:
    raise ValueError(
        f"Expected uint8 image array, got dtype {image_array.dtype}."
    )
  if image_array.ndim == 3:
    return image_array[jnp.newaxis, jnp.newaxis, jnp.newaxis, ...]
  if image_array.ndim == 4:
    return image_array[jnp.newaxis, :, jnp.newaxis, ...]
  if image_array.ndim == 5:
    return image_array[:, :, jnp.newaxis, ...]
  if image_array.ndim == 6:
    return image_array
  raise ValueError(
      "Expected image array with 3, 4, 5, or 6 dimensions (..., H, W, 3), got"
      f" {image_array.ndim}D with shape {image_array.shape}."
  )


def _normalize_optional_mask(
    mask: jt.Bool[jt.ArrayLike, "..."] | None,
    batch_shape: tuple[int, int, int],
) -> jt.Bool[jt.Array, "P F U"] | None:
  """Normalizes and broadcasts an optional validity mask to (P, F, U)."""
  if mask is None:
    return None
  mask_array = jnp.asarray(mask, dtype=jnp.bool_)
  if mask_array.ndim == 1 and batch_shape[0] == 1 and batch_shape[2] == 1:
    mask_array = mask_array[jnp.newaxis, :, jnp.newaxis]
  elif mask_array.ndim == 2 and batch_shape[2] == 1:
    mask_array = mask_array[:, :, jnp.newaxis]
  try:
    return jnp.broadcast_to(mask_array, batch_shape)
  except ValueError as err:
    raise ValueError(
        f"Collection mask shape {mask_array.shape} is not broadcastable to"
        f" {batch_shape}."
    ) from err
