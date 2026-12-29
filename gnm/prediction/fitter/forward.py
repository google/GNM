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

"""GNM forward model evaluation routines."""

import copy
import dataclasses
from typing import Protocol, Self

from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import data_container
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import slicing
from gnm.shape import gnm_jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np


@pytree.pytree_dataclass
class GNMForwardOutput(data_container.DataContainer):
  """Container for raw outputs computed from GNM evaluation.

  Attributes:
    vertices: Deformed vertices in model space of shape (P, F, #U, V, 3).
    joint_transforms: Joint transformations of shape (P, F, #U, J, 4, 4).
    neutral_vertices: Neutral face shape vertices in bind pose of shape (P, F,
      #U, V, 3).
    just_expression_vertices: Face shape vertices with expressions applied in
      bind pose of shape (P, F, #U, V, 3).
  """

  vertices: jt.Float[jt.Array, "P F #U V 3"]
  joint_transforms: jt.Float[jt.Array, "P F #U J 4 4"]
  just_expression_vertices: jt.Float[jt.Array, "P F #U V 3"]
  neutral_vertices: jt.Float[jt.Array, "P F #U V 3"] | None = None

  @property
  def joints(self) -> jt.Float[jt.Array, "P F #U J 3"]:
    """Returns joint translation centers extracted from joint transforms."""
    return self.joint_transforms[..., :3, 3]


@pytree.pytree_dataclass
class ForwardOutput(data_container.DataContainer):
  """Container for outputs of the differentiable GNM forward pass.

  Attributes:
    gnm_output: Container with raw GNM evaluation vertices and joint transforms.
    camera: Realized `Camera` instance used for 2D projection.
    landmarks_3d: Posed 3D landmarks in world space of shape (P, F, #U, L, 3).
    landmarks_2d: Projected 2D landmarks in pixel space of shape (P, F, U, L,
      2).
    vertices_2d: Optional projected 2D mesh vertices of shape (P, F, U, V, 2).
  """

  gnm_output: GNMForwardOutput
  camera: camera_module.Camera = pytree.field(batched=False)
  landmarks_3d: jt.Float[jt.Array, "P F #U L 3"] | None = None
  landmarks_2d: jt.Float[jt.Array, "P F U L 2"] | None = None
  vertices_2d: jt.Float[jt.Array, "P F U V 2"] | None = None

  @property
  def vertices(self) -> jt.Float[jt.Array, "P F #U V 3"]:
    """Returns posed 3D mesh vertices from `gnm_output`."""
    return self.gnm_output.vertices

  @property
  def joint_transforms(self) -> jt.Float[jt.Array, "P F #U J 4 4"]:
    """Returns world-space 4x4 joint transforms from `gnm_output`."""
    return self.gnm_output.joint_transforms

  @property
  def neutral_vertices(self) -> jt.Float[jt.Array, "P F #U V 3"] | None:
    """Returns optional neutral face shape vertices in bind pose."""
    return self.gnm_output.neutral_vertices

  @property
  def just_expression_vertices(self) -> jt.Float[jt.Array, "P F #U V 3"]:
    """Returns expression vertices in bind pose from `gnm_output`."""
    return self.gnm_output.just_expression_vertices

  def __getitem__(self, key: slicing.IndexKey) -> Self:
    sliced = super().__getitem__(key)
    return sliced.replace(camera=self.camera[key])


class ForwardFn(Protocol):
  """Protocol for forward model evaluation functions."""

  def __call__(
      self,
      parameters: param_module.FittingParameters,
      collection: collection_module.Collection,
  ) -> ForwardOutput:
    """Evaluates the forward model from parameters and collection."""
    ...


def _normalize_vertex_indices(
    vertex_indices: jt.Int[jt.ArrayLike, "K"],
    num_vertices: int,
) -> np.ndarray:
  """Validates and returns sorted unique 1D int32 vertex indices."""
  indices_np = np.asarray(vertex_indices)
  if indices_np.ndim != 1:
    raise ValueError(
        f"active_vertex_indices must be 1D, got shape {indices_np.shape}."
    )
  if indices_np.size == 0:
    raise ValueError("active_vertex_indices must be non-empty.")
  if not np.issubdtype(indices_np.dtype, np.integer):
    raise ValueError(
        "active_vertex_indices must have an integer dtype, got"
        f" {indices_np.dtype}."
    )
  unique_indices = np.unique(indices_np.astype(np.int32, copy=False))
  if unique_indices[0] < 0 or unique_indices[-1] >= num_vertices:
    raise ValueError(
        "active_vertex_indices contains out-of-range index for"
        f" num_vertices={num_vertices} (min={int(unique_indices[0])},"
        f" max={int(unique_indices[-1])})."
    )
  return unique_indices


def _slice_gnm_vertices(
    gnm_jnp: gnm_jax.GNM,
    keep_indices: jt.Int[jnp.ndarray, "K"],
) -> gnm_jax.GNM:
  """Returns a shallow copy of `gnm_jnp` with forward arrays sliced to `K`."""
  subset_gnm = copy.copy(gnm_jnp)
  num_vertices = gnm_jnp.num_vertices
  subset_gnm.template_vertex_positions = jnp.take(
      gnm_jnp.template_vertex_positions, keep_indices, axis=0
  )
  subset_gnm.vertex_identity_basis = jnp.take(
      gnm_jnp.vertex_identity_basis, keep_indices, axis=1
  )
  subset_gnm.expression_basis = jnp.take(
      gnm_jnp.expression_basis, keep_indices, axis=1
  )
  subset_gnm.skinning_weights = jnp.take(
      gnm_jnp.skinning_weights, keep_indices, axis=1
  )
  if gnm_jnp.pose_correctives_regressor is not None:
    pose_correctives = jnp.reshape(
        gnm_jnp.pose_correctives_regressor,
        (gnm_jnp.num_joints * 9, num_vertices, 3),
    )
    pose_correctives = jnp.take(pose_correctives, keep_indices, axis=1)
    subset_gnm.pose_correctives_regressor = jnp.reshape(
        pose_correctives, (-1, keep_indices.shape[0] * 3)
    )
  if gnm_jnp.deformation_rig is not None:
    sliced_rig_weights = jnp.take(
        gnm_jnp.deformation_rig.skinning_weights, keep_indices, axis=1
    )
    subset_gnm.deformation_rig = dataclasses.replace(
        gnm_jnp.deformation_rig,
        skinning_weights=sliced_rig_weights,
    )
  return subset_gnm


def _scatter_vertices(
    subset_vertices: jt.Float[jt.Array, "... K 3"],
    keep_indices: jt.Int[jnp.ndarray, "K"],
    num_vertices: int,
) -> jt.Float[jt.Array, "... V 3"]:
  """Scatters `K` subset vertex positions back into a `(..., V, 3)` array."""
  full_shape = (*subset_vertices.shape[:-2], num_vertices, 3)
  full_vertices = jnp.zeros(full_shape, dtype=subset_vertices.dtype)
  return full_vertices.at[..., keep_indices, :].set(subset_vertices)


def _landmark_fitting_forward_impl(
    parameters: param_module.FittingParameters,
    collection: collection_module.Collection,
    *,
    gnm_jnp: gnm_jax.GNM,
    subset_gnm: gnm_jax.GNM | None,
    keep_indices: jt.Int[jnp.ndarray, "K"] | None,
) -> ForwardOutput:
  """Core forward pass using an optional pre-sliced vertex subset model."""
  landmarks = pending.require(collection.landmarks, "collection.landmarks")
  resolved_correspondences = landmarks.correspondences
  if resolved_correspondences is None:
    raise ValueError("collection.landmarks.correspondences must not be None.")

  gnm_params = pending.require(parameters.gnm, "parameters.gnm")
  camera = pending.require(parameters.camera, "parameters.camera")
  num_people, num_frames, _ = collection.batch_shape

  broadcasted_gnm = gnm_params.broadcast_to((num_people, num_frames, 1))
  effective_camera = camera.broadcast_to(collection.batch_shape)

  rotations_axis_angle = broadcasted_gnm.rotations.value
  identity_value = broadcasted_gnm.identity.value
  expression_value = broadcasted_gnm.expression.value
  translation_value = broadcasted_gnm.translation.value

  eval_gnm = gnm_jnp if subset_gnm is None else subset_gnm
  just_expression_vertices = eval_gnm.vertex_positions_bind_pose(
      identity_value, expression_value
  )
  bind_joints = gnm_jnp.joint_positions_bind_pose(identity_value)
  pose_correctives = eval_gnm.compute_pose_correctives(rotations_axis_angle)
  vertices_3d = eval_gnm.vertex_positions_world(
      just_expression_vertices + pose_correctives,
      bind_joints,
      rotations_axis_angle,
      translation_value,
  )
  joint_transforms = gnm_jnp.joint_transforms_world(
      bind_joints, rotations_axis_angle, translation_value
  )

  if keep_indices is not None:
    vertices_3d = _scatter_vertices(
        jnp.asarray(vertices_3d), keep_indices, gnm_jnp.num_vertices
    )
    just_expression_vertices = _scatter_vertices(
        jnp.asarray(just_expression_vertices),
        keep_indices,
        gnm_jnp.num_vertices,
    )

  landmarks_3d = resolved_correspondences.apply(vertices_3d)
  landmarks_2d = effective_camera.project(landmarks_3d)

  gnm_output = GNMForwardOutput(
      vertices=jnp.asarray(vertices_3d),
      joint_transforms=jnp.asarray(joint_transforms),
      just_expression_vertices=jnp.asarray(just_expression_vertices),
  )

  return ForwardOutput(
      gnm_output=gnm_output,
      camera=effective_camera,
      landmarks_3d=jnp.asarray(landmarks_3d),
      landmarks_2d=jnp.asarray(landmarks_2d),
  )


def make_landmark_fitting_forward(
    *,
    gnm_jnp: gnm_jax.GNM,
    active_vertex_indices: jt.Int[jt.ArrayLike, "K"] | None = None,
) -> ForwardFn:
  """Builds a `ForwardFn` that optionally evaluates only a vertex subset.

  When `active_vertex_indices` is provided, the vertex-indexed model arrays are
  sliced once up front. Unreferenced vertices in `ForwardOutput.vertices` and
  `ForwardOutput.just_expression_vertices` are filled with zeros, so callers
  should only pass a subset covering every vertex read by active losses and
  correspondences (see
  `gnm.prediction.fitter.vertex_subset.collect_required_vertex_indices`).

  Args:
    gnm_jnp: JAX GNM mesh generator model instance (`gnm_jax.GNM`).
    active_vertex_indices: Optional 1D integer array of vertex indices to
      evaluate. When `None`, evaluates the full mesh.

  Returns:
    A `ForwardFn` callable mapping `(parameters, collection)` to
    `ForwardOutput`.

  Raises:
    ValueError: If `active_vertex_indices` is not 1D, is empty, has a
      non-integer dtype, or contains indices outside
      `[0, gnm_jnp.num_vertices)`.
  """
  if active_vertex_indices is None:
    subset_gnm = None
    keep_indices = None
  else:
    unique_indices = _normalize_vertex_indices(
        active_vertex_indices, gnm_jnp.num_vertices
    )
    if unique_indices.size == gnm_jnp.num_vertices:
      subset_gnm = None
      keep_indices = None
    else:
      keep_indices = jnp.asarray(unique_indices, dtype=jnp.int32)
      subset_gnm = _slice_gnm_vertices(gnm_jnp, keep_indices)

  def _forward(
      parameters: param_module.FittingParameters,
      collection: collection_module.Collection,
  ) -> ForwardOutput:
    return _landmark_fitting_forward_impl(
        parameters=parameters,
        collection=collection,
        gnm_jnp=gnm_jnp,
        subset_gnm=subset_gnm,
        keep_indices=keep_indices,
    )

  return _forward


def landmark_fitting_forward(
    parameters: param_module.FittingParameters,
    collection: collection_module.Collection,
    *,
    gnm_jnp: gnm_jax.GNM,
) -> ForwardOutput:
  """Executes batched forward evaluation from parameters to 2D landmarks.

  Args:
    parameters: Composite fitting parameters containing GNM and camera states.
    collection: Collection observations holding landmarks and correspondences.
    gnm_jnp: JAX GNM mesh generator model instance (`gnm_jax.GNM`).

  Returns:
    ForwardOutput container with 3D vertices, 3D/2D landmarks, camera, joint
    transforms, and bind-pose expression vertices.

  Raises:
    ValueError: If `collection.landmarks.correspondences` is None.
  """
  return _landmark_fitting_forward_impl(
      parameters=parameters,
      collection=collection,
      gnm_jnp=gnm_jnp,
      subset_gnm=None,
      keep_indices=None,
  )
