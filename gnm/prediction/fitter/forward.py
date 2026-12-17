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

  just_expression_vertices = gnm_jnp.vertex_positions_bind_pose(
      identity_value, expression_value
  )
  bind_joints = gnm_jnp.joint_positions_bind_pose(identity_value)
  pose_correctives = gnm_jnp.compute_pose_correctives(rotations_axis_angle)
  vertices_3d = gnm_jnp.vertex_positions_world(
      just_expression_vertices + pose_correctives,
      bind_joints,
      rotations_axis_angle,
      translation_value,
  )
  joint_transforms = gnm_jnp.joint_transforms_world(
      bind_joints, rotations_axis_angle, translation_value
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
