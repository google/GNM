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

"""Standardized 2D landmark containers and (P, F, U) dimension normalization."""

from typing import Self

import chex
from gnm.prediction.fitter import correspondences as correspondences_module
from gnm.prediction.fitter import data_container
from gnm.prediction.fitter import pytree
import jax.numpy as jnp
import jaxtyping as jt


@pytree.pytree_dataclass
class Landmarks(data_container.DataContainer):
  """Standardized container for 2D target landmarks, weights, and validity mask.

  Normalizes input dimensions to the canonical 5D `(P, F, U, L, 2)` shape:
    points: (P, F, U, L, 2) where P=people, F=frames, U=views, L=landmarks
    weights: (P, F, U, L) observation confidence / visibility weights
    mask: (P, F, U, L) boolean validity mask
    correspondences: Optional mapping relating landmarks to mesh vertices.
    connectivity: Optional landmark graph edge indices of shape (E, 2).

  Attributes:
    points: 2D landmark coordinates of shape (P, F, U, L, 2).
    weights: Per-landmark confidence weights of shape (P, F, U, L).
    mask: Per-landmark boolean validity mask of shape (P, F, U, L).
    correspondences: Optional correspondence mapping from 3D mesh vertices to
      landmarks, marked `pytree_node=True` and `batched=False`.
    connectivity: Optional static landmark edge connectivity of shape (E, 2),
      marked `pytree_node=True` and `batched=False`.
  """

  points: jt.Float[jt.Array, "P F U L 2"]
  weights: jt.Float[jt.Array, "P F U L"]
  mask: jt.Bool[jt.Array, "P F U L"]
  correspondences: correspondences_module.CorrespondencesProtocol | None = (
      pytree.field(default=None, pytree_node=True, batched=False)
  )
  connectivity: jt.Int[jt.Array, "E 2"] | None = pytree.field(
      default=None, pytree_node=True, batched=False
  )

  @classmethod
  def create(
      cls,
      points: (
          jt.Float[jt.ArrayLike, "P F U L 2"]
          | jt.Float[jt.ArrayLike, "P F L 2"]
      ),
      correspondences: (
          correspondences_module.CorrespondencesProtocol | None
      ) = None,
      weights: jt.Float[jt.ArrayLike, "... L"] | None = None,
      mask: jt.Bool[jt.ArrayLike, "... L"] | None = None,
      connectivity: jt.Int[jt.ArrayLike, "E 2"] | None = None,
  ) -> Self:
    """Creates a standardized Landmarks instance from 4D or 5D inputs.

    Args:
      points: Landmark coordinates of shape (P, F, U, L, 2) or (P, F, L, 2). 4D
        inputs are normalized by inserting a singleton view axis `U=1` at axis
        2.
      correspondences: Optional landmark correspondence mapping to mesh
        vertices.
      weights: Optional observation confidence weights broadcastable to (P, F,
        U, L). If None, defaults to all ones with shape (P, F, U, L).
      mask: Optional boolean validity mask broadcastable to (P, F, U, L). If
        None, defaults to `isfinite(points).all(axis=-1) & (weights > 0)`.
        Weights at masked-out entries (`~mask`) are zeroed.
      connectivity: Optional landmark graph edge indices of shape (E, 2).

    Returns:
      A `Landmarks` instance with canonical 5D `points`, 4D `weights`, and 4D
      `mask`.

    Raises:
      ValueError: If `points` does not have 4 or 5 dimensions or last dimension
        != 2, if `correspondences` landmark count does not match `points`
        landmark count, or if `weights` / `mask` / `connectivity` have invalid
        shapes.
    """
    points_array, points_was_4d = _normalize_points_array(points)
    num_landmarks = points_array.shape[-2]
    if (
        correspondences is not None
        and correspondences.num_points != num_landmarks
    ):
      raise ValueError(
          "Correspondence count should match landmark count"
          f" ({correspondences.num_points} vs {num_landmarks})."
      )

    target_shape = points_array.shape[:-1]
    weights_array = _normalize_landmark_weights(
        weights,
        target_shape=target_shape,
        num_landmarks=num_landmarks,
        points_was_4d=points_was_4d,
    )
    mask_array = _normalize_landmark_mask(
        mask,
        points_array=points_array,
        weights_array=weights_array,
        target_shape=target_shape,
        num_landmarks=num_landmarks,
        points_was_4d=points_was_4d,
    )
    weights_array = jnp.where(mask_array, weights_array, 0.0)
    connectivity_array = _parse_connectivity(connectivity)

    return cls(
        points=points_array,
        weights=weights_array,
        mask=mask_array,
        correspondences=correspondences,
        connectivity=connectivity_array,
    )

  @classmethod
  def from_single_image(
      cls,
      points: jt.Float[jt.ArrayLike, "L 2"],
      correspondences: (
          correspondences_module.CorrespondencesProtocol | None
      ) = None,
      weights: jt.Float[jt.ArrayLike, "L"] | None = None,
      mask: jt.Bool[jt.ArrayLike, "L"] | None = None,
      connectivity: jt.Int[jt.ArrayLike, "E 2"] | None = None,
  ) -> Self:
    """Creates a Landmarks instance for a single image of 1 person."""
    points_array = jnp.asarray(points, dtype=jnp.float32)
    try:
      chex.assert_shape(points_array, (None, 2))
    except AssertionError as error:
      raise ValueError(
          f"Expected 2D points array (L, 2), got shape {points_array.shape}."
      ) from error
    expanded_points = points_array[jnp.newaxis, jnp.newaxis, jnp.newaxis, :, :]
    expanded_weights: jt.Float[jt.Array, "1 1 1 L"] | None = None
    if weights is not None:
      expanded_weights = jnp.asarray(weights, dtype=jnp.float32)[
          jnp.newaxis, jnp.newaxis, jnp.newaxis, :
      ]
    expanded_mask: jt.Bool[jt.Array, "1 1 1 L"] | None = None
    if mask is not None:
      expanded_mask = jnp.asarray(mask, dtype=jnp.bool_)[
          jnp.newaxis, jnp.newaxis, jnp.newaxis, :
      ]
    return cls.create(
        points=expanded_points,
        correspondences=correspondences,
        weights=expanded_weights,
        mask=expanded_mask,
        connectivity=connectivity,
    )

  @classmethod
  def from_same_person_images(
      cls,
      points: jt.Float[jt.ArrayLike, "F L 2"],
      correspondences: (
          correspondences_module.CorrespondencesProtocol | None
      ) = None,
      weights: jt.Float[jt.ArrayLike, "F L"] | None = None,
      mask: jt.Bool[jt.ArrayLike, "F L"] | None = None,
      connectivity: jt.Int[jt.ArrayLike, "E 2"] | None = None,
  ) -> Self:
    """Creates a Landmarks instance for multiple frames of the same person."""
    points_array = jnp.asarray(points, dtype=jnp.float32)
    try:
      chex.assert_shape(points_array, (None, None, 2))
    except AssertionError as error:
      raise ValueError(
          f"Expected 3D points array (F, L, 2), got shape {points_array.shape}."
      ) from error
    expanded_points = points_array[jnp.newaxis, :, jnp.newaxis, :, :]
    if weights is not None:
      weights_arr = jnp.asarray(weights, dtype=jnp.float32)
      expanded_weights = (
          weights_arr[jnp.newaxis, :, jnp.newaxis, :]
          if weights_arr.ndim == 2
          else weights_arr
      )
    else:
      expanded_weights = None
    if mask is not None:
      mask_arr = jnp.asarray(mask, dtype=jnp.bool_)
      expanded_mask = (
          mask_arr[jnp.newaxis, :, jnp.newaxis, :]
          if mask_arr.ndim == 2
          else mask_arr
      )
    else:
      expanded_mask = None
    return cls.create(
        points=expanded_points,
        correspondences=correspondences,
        weights=expanded_weights,
        mask=expanded_mask,
        connectivity=connectivity,
    )

  @classmethod
  def from_video(
      cls,
      points: jt.Float[jt.ArrayLike, "F L 2"],
      correspondences: (
          correspondences_module.CorrespondencesProtocol | None
      ) = None,
      weights: jt.Float[jt.ArrayLike, "F L"] | None = None,
      mask: jt.Bool[jt.ArrayLike, "F L"] | None = None,
      connectivity: jt.Int[jt.ArrayLike, "E 2"] | None = None,
  ) -> Self:
    """Creates a Landmarks instance for a video sequence of 1 person."""
    return cls.from_same_person_images(
        points=points,
        correspondences=correspondences,
        weights=weights,
        mask=mask,
        connectivity=connectivity,
    )

  @property
  def num_people(self) -> int:
    """Number of people in the landmark observation batch."""
    return int(self.points.shape[0])

  @property
  def num_frames(self) -> int:
    """Number of temporal frames per person."""
    return int(self.points.shape[1])

  @property
  def num_views(self) -> int:
    """Number of camera views per frame."""
    return int(self.points.shape[2])

  @property
  def num_landmarks(self) -> int:
    """Number of 2D landmark points."""
    return int(self.points.shape[3])

  @property
  def batch_shape(self) -> tuple[int, int, int]:
    """Leading 3D batch dimensions (num_people, num_frames, num_views)."""
    return (self.num_people, self.num_frames, self.num_views)

  def validate(self) -> None:
    """Validates structural invariants and dimension consistency."""
    try:
      chex.assert_shape(self.points, (None, None, None, None, 2))
    except AssertionError as error:
      raise ValueError(
          "Expected 5D landmark points array with shape (P, F, U, L, 2), got"
          f" {self.points.ndim}D with shape {self.points.shape}."
      ) from error
    try:
      chex.assert_shape(self.weights, self.points.shape[:-1])
    except AssertionError as error:
      raise ValueError(
          "Weights shape does not match points batch dimensions:"
          f" {self.weights.shape} vs {self.points.shape[:-1]}."
      ) from error
    try:
      chex.assert_shape(self.mask, self.points.shape[:-1])
    except AssertionError as error:
      raise ValueError(
          "Mask shape does not match points batch dimensions:"
          f" {self.mask.shape} vs {self.points.shape[:-1]}."
      ) from error
    if (
        self.correspondences is not None
        and self.correspondences.num_points != self.num_landmarks
    ):
      raise ValueError(
          "Correspondence count does not match landmark count"
          f" ({self.correspondences.num_points} vs {self.num_landmarks})."
      )
    if self.connectivity is not None:
      _parse_connectivity(self.connectivity)


def _normalize_points_array(
    points: (
        jt.Float[jt.ArrayLike, "P F U L 2"] | jt.Float[jt.ArrayLike, "P F L 2"]
    ),
) -> tuple[jt.Float[jt.Array, "P F U L 2"], bool]:
  """Normalizes 4D or 5D landmark coordinate inputs to 5D `(P, F, U, L, 2)`."""
  points_array = jnp.asarray(points, dtype=jnp.float32)
  points_was_4d = points_array.ndim == 4 and points_array.shape[-1] == 2
  if points_was_4d:
    points_array = points_array[:, :, jnp.newaxis, :, :]
  try:
    chex.assert_shape(points_array, (None, None, None, None, 2))
  except AssertionError as error:
    raise ValueError(
        "Expected 4D (P, F, L, 2) or 5D (P, F, U, L, 2) landmark points"
        f" array, got {points_array.ndim}D with shape {points_array.shape}."
    ) from error
  return points_array, points_was_4d


def _normalize_landmark_weights(
    weights: jt.Float[jt.ArrayLike, "... L"] | None,
    *,
    target_shape: tuple[int, ...],
    num_landmarks: int,
    points_was_4d: bool,
) -> jt.Float[jt.Array, "P F U L"]:
  """Normalizes and broadcasts landmark weights to `(P, F, U, L)`."""
  if weights is None:
    return jnp.ones(target_shape, dtype=jnp.float32)
  weights_array = jnp.asarray(weights, dtype=jnp.float32)
  if weights_array.ndim == 5 and weights_array.shape[-1] == 1:
    weights_array = jnp.squeeze(weights_array, axis=-1)
  if (
      points_was_4d
      and weights_array.ndim == 3
      and weights_array.shape[-1] == num_landmarks
  ):
    weights_array = weights_array[:, :, jnp.newaxis, :]
  try:
    chex.assert_is_broadcastable(weights_array.shape, target_shape)
  except AssertionError as error:
    raise ValueError(
        f"Weights shape {weights_array.shape} is not broadcastable to"
        f" {target_shape}."
    ) from error
  return jnp.broadcast_to(weights_array, target_shape)


def _normalize_landmark_mask(
    mask: jt.Bool[jt.ArrayLike, "... L"] | None,
    *,
    points_array: jt.Float[jt.Array, "P F U L 2"],
    weights_array: jt.Float[jt.Array, "P F U L"],
    target_shape: tuple[int, ...],
    num_landmarks: int,
    points_was_4d: bool,
) -> jt.Bool[jt.Array, "P F U L"]:
  """Normalizes and broadcasts a landmark validity mask to `(P, F, U, L)`."""
  if mask is None:
    return jnp.isfinite(points_array).all(axis=-1) & (weights_array > 0.0)
  mask_array = jnp.asarray(mask, dtype=jnp.bool_)
  if (
      points_was_4d
      and mask_array.ndim == 3
      and mask_array.shape[-1] == num_landmarks
  ):
    mask_array = mask_array[:, :, jnp.newaxis, :]
  try:
    chex.assert_is_broadcastable(mask_array.shape, target_shape)
  except AssertionError as error:
    raise ValueError(
        f"Mask shape {mask_array.shape} is not broadcastable to {target_shape}."
    ) from error
  return jnp.broadcast_to(mask_array, target_shape)


def _parse_connectivity(
    connectivity: jt.Int[jt.ArrayLike, "E 2"] | None,
) -> jt.Int[jt.Array, "E 2"] | None:
  """Validates and converts optional landmark connectivity edges to int32."""
  if connectivity is None:
    return None
  connectivity_arr = jnp.asarray(connectivity, dtype=jnp.int32)
  if connectivity_arr.ndim != 2 or connectivity_arr.shape[-1] != 2:
    raise ValueError(
        f"Connectivity must have shape (E, 2), got {connectivity_arr.shape}."
    )
  return connectivity_arr
