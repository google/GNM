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

"""Landmark correspondence definitions and file loading utilities."""

import io
from typing import Protocol, Self, runtime_checkable

from etils import epath
from gnm.prediction.fitter import pytree
from gnm.shape import gnm_landmarks
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np


@runtime_checkable
class CorrespondencesProtocol(Protocol):
  """Protocol for landmark correspondence mappings."""

  def apply(
      self,
      vertices: jt.Float[jt.Array, "... V 3"],
  ) -> jt.Float[jt.Array, "... L 3"]:
    """Applies correspondence mapping to vertex attributes."""

  @property
  def num_points(self) -> int:
    """Number of landmark points defined by this correspondence mapping."""
    ...


@pytree.pytree_dataclass
class LandmarkCorrespondences(pytree.PyTreeNode):
  """Correspondences mapping GNM mesh vertices to landmarks.

  Attributes:
    indices: Mesh vertex indices corresponding to each landmark point.
    weights: Optional barycentric or interpolation weights matching indices.
  """

  indices: jt.Int[jt.Array, "L ..."]
  weights: jt.Float[jt.Array, "L ..."] | None = None

  @classmethod
  def create(
      cls,
      indices: jt.Int[jt.ArrayLike, "..."],
      weights: jt.Float[jt.ArrayLike, "..."] | None = None,
  ) -> Self:
    """Creates a LandmarkCorrespondences instance from array-like inputs.

    Args:
      indices: Vertex indices of shape (num_landmarks,) for direct indexing or
        (num_landmarks, num_vertices_per_landmark) for barycentric
        interpolation.
      weights: Optional interpolation weights matching the indices shape.

    Returns:
      A LandmarkCorrespondences instance with JAX array fields.

    Raises:
      ValueError: If `indices` does not have 1 or 2 dimensions, if `weights`
        is provided for 1D `indices`, or if `weights` shape does not match
        2D `indices` shape.
    """
    indices_array = jnp.asarray(indices, dtype=jnp.int32)
    if indices_array.ndim not in (1, 2):
      raise ValueError(
          "Expected indices to have 1 or 2 dimensions, got"
          f" {indices_array.ndim}."
      )
    if weights is not None:
      if indices_array.ndim == 1:
        raise ValueError("Weights cannot be provided when indices are 1D.")
      weights_array = jnp.asarray(weights, dtype=jnp.float32)
      if weights_array.shape != indices_array.shape:
        raise ValueError(
            f"Weights shape {weights_array.shape} must match indices shape"
            f" {indices_array.shape}."
        )
    else:
      weights_array = None
    return cls(indices=indices_array, weights=weights_array)

  @classmethod
  def from_file(cls, filepath: epath.PathLike) -> Self:
    """Parses index-weight correspondence pairs from a text file.

    Extracts even columns as integer indices and odd columns as float weights.

    Args:
      filepath: Path to the text file containing landmark correspondences.

    Returns:
      A LandmarkCorrespondences instance.

    Raises:
      ValueError: If the file is empty or has an odd number of columns.
    """
    raw_text = epath.Path(filepath).read_text()
    raw_data = np.loadtxt(io.StringIO(raw_text), dtype=np.float64)
    if raw_data.size == 0:
      raise ValueError(f"Correspondence file '{filepath}' is empty.")
    if raw_data.ndim == 1:
      raw_data = raw_data[np.newaxis, :]
    if raw_data.shape[1] % 2 != 0:
      raise ValueError(
          f"Correspondence file '{filepath}' must have an even number of"
          f" columns (index-weight pairs), got {raw_data.shape[1]}."
      )
    indices_np = np.ascontiguousarray(raw_data[:, ::2], dtype=np.int32)
    weights_np = np.ascontiguousarray(raw_data[:, 1::2], dtype=np.float32)
    return cls(
        indices=jnp.asarray(indices_np),
        weights=jnp.asarray(weights_np),
    )

  @classmethod
  def from_gnm(
      cls,
      landmarks_type: gnm_landmarks.GNMLandmarksType,
  ) -> Self:
    """Creates `LandmarkCorrespondences` from a `GNMLandmarksType` preset.

    Args:
      landmarks_type: Packaged GNM landmark topology identifier (for example,
        `GNMLandmarksType.HEAD_DENSE_599` or `GNMLandmarksType.HEAD_SPARSE_68`).

    Returns:
      A `LandmarkCorrespondences` instance populated with `indices` and
      `weights` from `gnm_landmarks.load_landmarks(landmarks_type)`.
    """
    config = gnm_landmarks.load_landmarks(landmarks_type)
    return cls.create(indices=config.indices, weights=config.weights)

  def apply(
      self,
      vertices: jt.Float[jt.Array, "... V 3"],
  ) -> jt.Float[jt.Array, "... L 3"]:
    """Applies correspondences mapping to vertex positions.

    Supports both 1D index lookup and 2D barycentric weighted interpolation
    across arbitrary batch dimensions.

    Args:
      vertices: Mesh vertices array of shape (..., num_vertices, 3).

    Returns:
      Extracted 3D landmarks of shape (..., num_landmarks, 3).

    Raises:
      ValueError: If indices tensor has an unsupported number of dimensions.
    """
    vertex_array = jnp.asarray(vertices)
    if self.indices.ndim == 1:
      return vertex_array[..., self.indices, :]
    if self.indices.ndim == 2:
      gathered_points = vertex_array[..., self.indices, :]
      if self.weights is not None:
        expanded_weights = self.weights[..., jnp.newaxis]
        return jnp.sum(gathered_points * expanded_weights, axis=-2)
      return jnp.mean(gathered_points, axis=-2)
    raise ValueError(
        f"Expected indices to have 1 or 2 dimensions, got {self.indices.ndim}."
    )

  @property
  def num_points(self) -> int:
    """Number of landmark points defined by this correspondence mapping."""
    return int(self.indices.shape[0])
