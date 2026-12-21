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

"""Tests for the backend-agnostic GNM math."""

# pylint: disable=protected-access


from collections.abc import Iterator, Sequence
import contextlib
import math
from typing import Any, assert_type
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from etils import enp
from gnm.shape import gnm_common
import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import tensorflow as tf
import torch

# The array backends supported by the GNM math, as (name, xnp module) pairs.
# Every test is run against all of them so that backend-specific regressions
# are caught. The xnp modules mirror those used by the per-backend GNM classes
# (gnm_numpy, gnm_jax, gnm_tensorflow, gnm_pytorch).
_XNP_BACKENDS = (
    ('numpy', np),
    ('jax', enp.lazy.jnp),
    ('tensorflow', enp.lazy.tnp),
    ('pytorch', enp.lazy.torch),
)
_XNP_MODULES = tuple(xnp for _, xnp in _XNP_BACKENDS)


def _to_backend_array(
    array: np.ndarray,
    xnp: enp.NpModule,
) -> np.ndarray | jax.Array | tf.Tensor | torch.Tensor:
  """Converts a NumPy array to an array on the backend of `xnp`."""
  if enp.lazy.is_torch_xnp(xnp):
    return xnp.tensor(array, dtype=enp.lazy.as_torch_dtype(array.dtype))
  return xnp.asarray(array)


@contextlib.contextmanager
def _maybe_enable_jax_x64(
    xnp: enp.NpModule, needs_x64: bool
) -> Iterator[None]:
  """Enables JAX 64-bit mode when running float64 cases on JAX."""
  if enp.lazy.is_jax_xnp(xnp) and needs_x64:
    with jax.enable_x64(True):
      yield
  else:
    yield


class ArrayHelpersTest(parameterized.TestCase):
  """Tests for the backend-agnostic array helpers."""

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_take_selects_along_axis(self, xnp: enp.NpModule):
    array = xnp.asarray([[0, 1, 2], [3, 4, 5], [6, 7, 8]], dtype=xnp.float32)
    indices = xnp.asarray([0, 2], dtype=xnp.int32)
    taken = gnm_common.take(array, indices, axis=0, xnp=xnp)
    np.testing.assert_array_equal(np.asarray(taken), [[0, 1, 2], [6, 7, 8]])

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_take_selects_along_last_axis(self, xnp: enp.NpModule):
    array = xnp.asarray([[0, 1, 2], [3, 4, 5]], dtype=xnp.float32)
    indices = xnp.asarray([2, 0], dtype=xnp.int32)
    taken = gnm_common.take(array, indices, axis=-1, xnp=xnp)
    np.testing.assert_array_equal(np.asarray(taken), [[2, 0], [5, 3]])

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_eye_returns_identity(self, xnp: enp.NpModule):
    reference = xnp.asarray([0.0, 0.0, 0.0, 0.0], dtype=xnp.float32)
    identity = gnm_common.eye(
        3, dtype=xnp.float32, reference_array=reference, xnp=xnp
    )
    self.assertEqual(tuple(identity.shape), (3, 3))
    np.testing.assert_array_equal(np.asarray(identity), np.eye(3))

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_reshape_with_batch_dims(self, xnp: enp.NpModule):
    reference = xnp.asarray(np.zeros((2, 5, 3)), dtype=xnp.float32)
    array = xnp.asarray(np.arange(2 * 6), dtype=xnp.float32)
    reshaped = gnm_common.reshape_with_batch_dims(
        array,
        target_suffix=(6,),
        reference_array=reference,
        num_reference_non_batch_dims=2,
    )
    self.assertEqual(tuple(reshaped.shape), (2, 6))

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_zeros_with_batch_dims(self, xnp: enp.NpModule):
    reference = xnp.asarray(np.ones((4, 5, 3)), dtype=xnp.float32)
    zeros = gnm_common.zeros_with_batch_dims(
        reference,
        num_reference_non_batch_dims=2,
        suffix_shape=(4, 4),
        dtype=xnp.float32,
    )
    self.assertEqual(tuple(zeros.shape), (4, 4, 4))
    np.testing.assert_array_equal(np.asarray(zeros), np.zeros((4, 4, 4)))


class AxisAngleToRotationMatrixTest(parameterized.TestCase):
  """Tests for axis_angle_to_rotation_matrix."""

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_zero_returns_identity(self, xnp: enp.NpModule):
    axis_angle = xnp.asarray([0.0, 0.0, 0.0], dtype=xnp.float32)
    matrix = np.asarray(gnm_common.axis_angle_to_rotation_matrix(axis_angle))
    np.testing.assert_allclose(matrix, np.eye(3), atol=1e-5)

  @parameterized.product(
      xnp=tuple(xnp for _, xnp in _XNP_BACKENDS),
      case=(
          ([np.pi / 2, 0.0, 0.0], [1.0, 0.0, 0.0]),
          ([0.0, np.pi / 2, 0.0], [0.0, 1.0, 0.0]),
          ([0.0, 0.0, np.pi / 2], [0.0, 0.0, 1.0]),
      ),
  )
  def test_axis_is_invariant(
      self,
      xnp: enp.NpModule,
      case: tuple[Sequence[float], Sequence[float]],
  ) -> None:
    # Rotating about an axis leaves that axis unchanged.
    axis_angle, axis = case
    matrix = np.asarray(
        gnm_common.axis_angle_to_rotation_matrix(
            xnp.asarray(axis_angle, dtype=xnp.float32)
        )
    )
    np.testing.assert_allclose(matrix @ np.asarray(axis), axis, atol=1e-5)

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_ninety_degrees_about_z(self, xnp: enp.NpModule):
    axis_angle = xnp.asarray([0.0, 0.0, np.pi / 2], dtype=xnp.float32)
    matrix = np.asarray(gnm_common.axis_angle_to_rotation_matrix(axis_angle))
    expected = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(matrix, expected, atol=1e-5)

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_matrix_is_orthonormal_with_unit_determinant(self, xnp: enp.NpModule):
    rng = np.random.default_rng(0)
    axis_angle = rng.uniform(-3.0, 3.0, size=(8, 3))
    matrices = np.asarray(
        gnm_common.axis_angle_to_rotation_matrix(
            xnp.asarray(axis_angle, dtype=xnp.float32)
        )
    )
    self.assertEqual(matrices.shape, (8, 3, 3))
    identity = np.einsum('...ij,...kj->...ik', matrices, matrices)
    np.testing.assert_allclose(
        identity, np.broadcast_to(np.eye(3), (8, 3, 3)), atol=1e-4
    )
    np.testing.assert_allclose(np.linalg.det(matrices), np.ones(8), atol=1e-4)

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_preserves_batch_shape(self, xnp: enp.NpModule):
    axis_angle = xnp.asarray(np.zeros((2, 4, 3)), dtype=xnp.float32)
    matrices = gnm_common.axis_angle_to_rotation_matrix(axis_angle)
    self.assertEqual(tuple(matrices.shape), (2, 4, 3, 3))


class RotationMatrixToAxisAnglesTest(parameterized.TestCase):
  """Tests for rotation_matrix_to_axis_angles."""

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_identity_returns_zero(self, xnp: enp.NpModule):
    matrix = xnp.asarray(np.eye(3), dtype=xnp.float32)
    axis_angle = np.asarray(
        gnm_common.rotation_matrix_to_axis_angles(matrix)
    )
    np.testing.assert_allclose(axis_angle, np.zeros(3), atol=1e-5)

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_ninety_degrees_about_z(self, xnp: enp.NpModule):
    matrix = xnp.asarray(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=xnp.float32,
    )
    axis_angle = np.asarray(
        gnm_common.rotation_matrix_to_axis_angles(matrix)
    )
    expected = np.array([0.0, 0.0, np.pi / 2], dtype=np.float32)
    np.testing.assert_allclose(axis_angle, expected, atol=1e-5)

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_preserves_batch_shape(self, xnp: enp.NpModule):
    matrices = xnp.asarray(
        np.broadcast_to(np.eye(3), (2, 4, 3, 3)), dtype=xnp.float32
    )
    axis_angles = gnm_common.rotation_matrix_to_axis_angles(matrices)
    self.assertEqual(tuple(axis_angles.shape), (2, 4, 3))

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_roundtrip(self, xnp: enp.NpModule):
    rng = np.random.default_rng(0)
    # Generate random rotation vectors with angle in [0, pi - 0.05]
    axis = rng.normal(size=(10, 3))
    axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    angle = rng.uniform(0.01, np.pi - 0.05, size=(10, 1))
    axis_angle_np = (axis * angle).astype(np.float32)

    axis_angle_xnp = xnp.asarray(axis_angle_np, dtype=xnp.float32)
    matrices = gnm_common.axis_angle_to_rotation_matrix(axis_angle_xnp)
    recovered_axis_angle = np.asarray(
        gnm_common.rotation_matrix_to_axis_angles(matrices)
    )

    np.testing.assert_allclose(
        recovered_axis_angle, axis_angle_np, atol=1e-5
    )

    recovered_matrices = np.asarray(
        gnm_common.axis_angle_to_rotation_matrix(
            xnp.asarray(recovered_axis_angle, dtype=xnp.float32)
        )
    )
    np.testing.assert_allclose(
        recovered_matrices, np.asarray(matrices), atol=1e-5
    )


class JointTransformsWorldTest(parameterized.TestCase):
  """Tests for the forward-kinematics joint transforms."""

  def setUp(self):
    super().setUp()
    # A simple two-joint chain: joint 1 is a child of the root joint 0.
    self.joints = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    self.parents = [0, 0]

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_rest_pose_places_joints_at_bind_positions(self, xnp: enp.NpModule):
    transforms = np.asarray(
        gnm_common.joint_transforms_world(
            xnp.asarray(self.joints, dtype=xnp.float32),
            xnp.asarray(np.zeros((2, 3)), dtype=xnp.float32),
            xnp.asarray(np.zeros(3), dtype=xnp.float32),
            self.parents,
        )
    )
    self.assertEqual(transforms.shape, (2, 4, 4))
    np.testing.assert_allclose(transforms[..., :3, 3], self.joints, atol=1e-5)
    # No rotation, so both rotation blocks are the identity.
    np.testing.assert_allclose(
        transforms[:, :3, :3],
        np.broadcast_to(np.eye(3), (2, 3, 3)),
        atol=1e-5,
    )

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_global_translation_shifts_all_joints(self, xnp: enp.NpModule):
    transforms = np.asarray(
        gnm_common.joint_transforms_world(
            xnp.asarray(self.joints, dtype=xnp.float32),
            xnp.asarray(np.zeros((2, 3)), dtype=xnp.float32),
            xnp.asarray([5.0, 0.0, 0.0], dtype=xnp.float32),
            self.parents,
        )
    )
    np.testing.assert_allclose(
        transforms[..., :3, 3],
        [[5.0, 0.0, 0.0], [6.0, 0.0, 0.0]],
        atol=1e-5,
    )

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_root_rotation_propagates_to_child(self, xnp: enp.NpModule):
    # Rotate the root 90 degrees about z; the child at (1, 0, 0) maps to
    # (0, 1, 0).
    rotations = xnp.asarray(
        [[0.0, 0.0, np.pi / 2], [0.0, 0.0, 0.0]], dtype=xnp.float32
    )
    transforms = np.asarray(
        gnm_common.joint_transforms_world(
            xnp.asarray(self.joints, dtype=xnp.float32),
            rotations,
            xnp.asarray(np.zeros(3), dtype=xnp.float32),
            self.parents,
        )
    )
    np.testing.assert_allclose(
        transforms[..., :3, 3][1], [0.0, 1.0, 0.0], atol=1e-5
    )

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_from_rotation_matrices_matches_rotations(self, xnp: enp.NpModule):
    rotations = xnp.asarray(
        [[0.1, -0.2, 0.3], [0.4, 0.5, -0.6]], dtype=xnp.float32
    )
    rotation_matrices = gnm_common.axis_angle_to_rotation_matrix(rotations)
    translation = xnp.asarray([1.0, 2.0, 3.0], dtype=xnp.float32)
    joints = xnp.asarray(self.joints, dtype=xnp.float32)

    transforms_rot = np.asarray(
        gnm_common.joint_transforms_world(
            joints, rotations, translation, self.parents
        )
    )
    transforms_mat = np.asarray(
        gnm_common.joint_transforms_world_from_rotation_matrices(
            joints, rotation_matrices, translation, self.parents
        )
    )
    np.testing.assert_allclose(transforms_mat, transforms_rot, atol=1e-5)


class LinearBlendSkinningTest(parameterized.TestCase):
  """Tests for linear_blend_skinning."""

  def setUp(self):
    super().setUp()
    self.joints = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    self.parents = [0, 0]
    # One-hot skinning weights (J, V): each vertex is bound to a single joint.
    self.weights = [[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    self.vertices = [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [1.0, 1.0, 0.0]]

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_rest_pose_is_identity(self, xnp: enp.NpModule):
    posed = np.asarray(
        gnm_common.linear_blend_skinning(
            xnp.asarray(self.vertices, dtype=xnp.float32),
            xnp.asarray(self.joints, dtype=xnp.float32),
            xnp.asarray(np.zeros((2, 3)), dtype=xnp.float32),
            xnp.asarray(np.zeros(3), dtype=xnp.float32),
            xnp.asarray(self.weights, dtype=xnp.float32),
            self.parents,
        )
    )
    self.assertEqual(posed.shape, (3, 3))
    np.testing.assert_allclose(posed, self.vertices, atol=1e-5)

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_global_translation_translates_vertices(self, xnp: enp.NpModule):
    translation = [10.0, 0.0, 0.0]
    posed = np.asarray(
        gnm_common.linear_blend_skinning(
            xnp.asarray(self.vertices, dtype=xnp.float32),
            xnp.asarray(self.joints, dtype=xnp.float32),
            xnp.asarray(np.zeros((2, 3)), dtype=xnp.float32),
            xnp.asarray(translation, dtype=xnp.float32),
            xnp.asarray(self.weights, dtype=xnp.float32),
            self.parents,
        )
    )
    np.testing.assert_allclose(
        posed, np.asarray(self.vertices) + translation, atol=1e-5
    )

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_preserves_batch_shape(self, xnp: enp.NpModule):
    batch_vertices = np.array(np.broadcast_to(self.vertices, (4, 3, 3)))
    batch_joints = np.array(np.broadcast_to(self.joints, (4, 2, 3)))
    posed = gnm_common.linear_blend_skinning(
        xnp.asarray(batch_vertices, dtype=xnp.float32),
        xnp.asarray(batch_joints, dtype=xnp.float32),
        xnp.asarray(np.zeros((4, 2, 3)), dtype=xnp.float32),
        xnp.asarray(np.zeros((4, 3)), dtype=xnp.float32),
        xnp.asarray(self.weights, dtype=xnp.float32),
        self.parents,
    )
    self.assertEqual(tuple(posed.shape), (4, 3, 3))

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_from_rotation_matrices_matches_rotations(self, xnp: enp.NpModule):
    rotations = xnp.asarray(
        [[0.1, -0.2, 0.3], [0.4, 0.5, -0.6]], dtype=xnp.float32
    )
    rotation_matrices = gnm_common.axis_angle_to_rotation_matrix(rotations)
    translation = xnp.asarray([1.0, 2.0, 3.0], dtype=xnp.float32)
    vertices = xnp.asarray(self.vertices, dtype=xnp.float32)
    joints = xnp.asarray(self.joints, dtype=xnp.float32)
    weights = xnp.asarray(self.weights, dtype=xnp.float32)

    posed_rot = np.asarray(
        gnm_common.linear_blend_skinning(
            vertices, joints, rotations, translation, weights, self.parents
        )
    )
    posed_mat = np.asarray(
        gnm_common.linear_blend_skinning_from_rotation_matrices(
            vertices,
            joints,
            rotation_matrices,
            translation,
            weights,
            self.parents,
        )
    )
    np.testing.assert_allclose(posed_mat, posed_rot, atol=1e-5)

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_apply_with_transforms_matches_from_rotation_matrices(
      self, xnp: enp.NpModule
  ) -> None:
    rotations = xnp.asarray(
        [[0.1, -0.2, 0.3], [0.4, 0.5, -0.6]], dtype=xnp.float32
    )
    rotation_matrices = gnm_common.axis_angle_to_rotation_matrix(rotations)
    translation = xnp.asarray([1.0, 2.0, 3.0], dtype=xnp.float32)
    vertices = xnp.asarray(self.vertices, dtype=xnp.float32)
    joints = xnp.asarray(self.joints, dtype=xnp.float32)
    weights = xnp.asarray(self.weights, dtype=xnp.float32)

    transforms = gnm_common.joint_transforms_world_from_rotation_matrices(
        joints, rotation_matrices, translation, self.parents
    )
    posed_with_transforms = np.asarray(
        gnm_common.apply_linear_blend_skinning_with_transforms(
            local_vertices=vertices,
            joint_positions=joints,
            joint_transforms_world_local=transforms,
            skinning_weights=weights,
        )
    )
    posed_from_mat = np.asarray(
        gnm_common.linear_blend_skinning_from_rotation_matrices(
            vertices,
            joints,
            rotation_matrices,
            translation,
            weights,
            self.parents,
        )
    )
    np.testing.assert_allclose(posed_with_transforms, posed_from_mat, atol=1e-5)

  def test_jax_symbolic_batch_with_numpy_template_arrays(self) -> None:
    (symbolic_b,) = jax.export.symbolic_shape('b')
    identity_spec = jax.ShapeDtypeStruct((symbolic_b, 2), jax.numpy.float32)
    expression_spec = jax.ShapeDtypeStruct((symbolic_b, 2), jax.numpy.float32)
    rotation_matrices_spec = jax.ShapeDtypeStruct(
        (symbolic_b, 2, 3, 3), jax.numpy.float32
    )
    translation_spec = jax.ShapeDtypeStruct((symbolic_b, 3), jax.numpy.float32)

    template_vertices = np.asarray(self.vertices, dtype=np.float32)
    template_joints = np.asarray(self.joints, dtype=np.float32)
    vertex_identity_basis = np.ones((2, 3, 3), dtype=np.float32) * 0.01
    joint_identity_basis = np.ones((2, 2, 3), dtype=np.float32) * 0.02
    expression_basis = np.ones((2, 3, 3), dtype=np.float32) * 0.03
    skinning_weights = np.asarray(self.weights, dtype=np.float32)
    pose_correctives_regressor = (
        np.arange(2 * 9 * 3 * 3).reshape(2 * 9, 3 * 3).astype(np.float32)
        * 0.001
    )

    def _pipeline_fn(identity, expression, rotation_matrices, translation):
      vertices_bind_pose = gnm_common.vertex_positions_bind_pose(
          identity=identity,
          expression=expression,
          template_vertex_positions=template_vertices,
          vertex_identity_basis=vertex_identity_basis,
          expression_basis=expression_basis,
      )
      joints = gnm_common.joint_positions_bind_pose(
          identity=identity,
          template_joint_positions=template_joints,
          joint_identity_basis=joint_identity_basis,
      )
      pose_correctives = (
          gnm_common.compute_pose_correctives_from_rotation_matrices(
              rotation_matrices=rotation_matrices,
              pose_correctives_regressor=pose_correctives_regressor,
              template_vertex_positions=template_vertices,
              num_joints=2,
              num_vertices=3,
          )
      )
      joint_transforms = (
          gnm_common.joint_transforms_world_from_rotation_matrices(
              joints, rotation_matrices, translation, tuple(self.parents)
          )
      )
      vertices_posed = gnm_common.apply_linear_blend_skinning_with_transforms(
          local_vertices=vertices_bind_pose + pose_correctives,
          joint_positions=joints,
          joint_transforms_world_local=joint_transforms,
          skinning_weights=skinning_weights,
      )
      return vertices_bind_pose, vertices_posed, joint_transforms

    exported = jax.export.export(jax.jit(_pipeline_fn))(
        identity_spec,
        expression_spec,
        rotation_matrices_spec,
        translation_spec,
    )
    self.assertEqual(exported.out_avals[0].shape, (symbolic_b, 3, 3))
    self.assertEqual(exported.out_avals[1].shape, (symbolic_b, 3, 3))
    self.assertEqual(exported.out_avals[2].shape, (symbolic_b, 2, 4, 4))


class BindPoseTest(parameterized.TestCase):
  """Tests for the bind-pose vertex and joint helpers."""

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_vertex_positions_none_params_return_template(
      self, xnp: enp.NpModule
  ):
    template = xnp.asarray(np.ones((3, 3)), dtype=xnp.float32)
    identity_basis = xnp.asarray(np.zeros((2, 3, 3)), dtype=xnp.float32)
    expression_basis = xnp.asarray(np.zeros((2, 3, 3)), dtype=xnp.float32)
    result = gnm_common.vertex_positions_bind_pose(
        None, None, template, identity_basis, expression_basis
    )
    np.testing.assert_allclose(np.asarray(result), np.ones((3, 3)), atol=1e-5)

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_vertex_positions_apply_identity_and_expression(
      self, xnp: enp.NpModule
  ):
    template = xnp.asarray(np.zeros((2, 3)), dtype=xnp.float32)
    # (I=1, V=2, 3)
    identity_basis = xnp.asarray(
        [[[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], dtype=xnp.float32
    )
    # (E=1, V=2, 3)
    expression_basis = xnp.asarray(
        [[[0.0, 0.0, 0.0], [0.0, 2.0, 0.0]]], dtype=xnp.float32
    )
    result = gnm_common.vertex_positions_bind_pose(
        xnp.asarray([3.0], dtype=xnp.float32),
        xnp.asarray([1.0], dtype=xnp.float32),
        template,
        identity_basis,
        expression_basis,
    )
    expected = [[3.0, 0.0, 0.0], [0.0, 2.0, 0.0]]
    np.testing.assert_allclose(np.asarray(result), expected, atol=1e-5)

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_joint_positions_none_identity_returns_template(
      self, xnp: enp.NpModule
  ):
    template = xnp.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=xnp.float32
    )
    joint_basis = xnp.asarray(np.zeros((2, 2, 3)), dtype=xnp.float32)
    result = gnm_common.joint_positions_bind_pose(None, template, joint_basis)
    np.testing.assert_allclose(
        np.asarray(result), [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], atol=1e-5
    )

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_joint_positions_apply_identity(self, xnp: enp.NpModule):
    template = xnp.asarray(np.zeros((2, 3)), dtype=xnp.float32)
    # (I=1, J=2, 3)
    joint_basis = xnp.asarray(
        [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=xnp.float32
    )
    result = gnm_common.joint_positions_bind_pose(
        xnp.asarray([2.0], dtype=xnp.float32), template, joint_basis
    )
    np.testing.assert_allclose(
        np.asarray(result), [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]], atol=1e-5
    )


class PoseCorrectivesTest(parameterized.TestCase):
  """Tests for compute_pose_correctives."""

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_none_inputs_return_zeros(self, xnp: enp.NpModule):
    template = xnp.asarray(np.ones((3, 3)), dtype=xnp.float32)
    result = gnm_common.compute_pose_correctives(
        None, None, template, num_joints=2, num_vertices=3
    )
    self.assertEqual(tuple(result.shape), (3, 3))
    np.testing.assert_array_equal(np.asarray(result), np.zeros((3, 3)))

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_zero_rotations_produce_no_correctives(self, xnp: enp.NpModule):
    template = xnp.asarray(np.ones((3, 3)), dtype=xnp.float32)
    regressor = xnp.asarray(np.ones((2 * 9, 3 * 3)), dtype=xnp.float32)
    result = gnm_common.compute_pose_correctives(
        xnp.asarray(np.zeros((2, 3)), dtype=xnp.float32),
        regressor,
        template,
        num_joints=2,
        num_vertices=3,
    )
    self.assertEqual(tuple(result.shape), (3, 3))
    np.testing.assert_allclose(np.asarray(result), np.zeros((3, 3)), atol=1e-5)

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_preserves_batch_shape(self, xnp: enp.NpModule):
    template = xnp.asarray(np.ones((3, 3)), dtype=xnp.float32)
    regressor = xnp.asarray(np.ones((2 * 9, 3 * 3)), dtype=xnp.float32)
    result = gnm_common.compute_pose_correctives(
        xnp.asarray(np.zeros((4, 2, 3)), dtype=xnp.float32),
        regressor,
        template,
        num_joints=2,
        num_vertices=3,
    )
    self.assertEqual(tuple(result.shape), (4, 3, 3))

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_from_rotation_matrices_matches_rotations(self, xnp: enp.NpModule):
    template = xnp.asarray(np.ones((3, 3)), dtype=xnp.float32)
    regressor = xnp.asarray(
        np.arange(2 * 9 * 3 * 3).reshape(2 * 9, 3 * 3) / 100.0,
        dtype=xnp.float32,
    )
    rotations = xnp.asarray(
        [[0.1, -0.2, 0.3], [0.4, 0.5, -0.6]], dtype=xnp.float32
    )
    rotation_matrices = gnm_common.axis_angle_to_rotation_matrix(rotations)

    correctives_rot = np.asarray(
        gnm_common.compute_pose_correctives(
            rotations,
            regressor,
            template,
            num_joints=2,
            num_vertices=3,
        )
    )
    correctives_mat = np.asarray(
        gnm_common.compute_pose_correctives_from_rotation_matrices(
            rotation_matrices,
            regressor,
            template,
            num_joints=2,
            num_vertices=3,
        )
    )
    np.testing.assert_allclose(correctives_mat, correctives_rot, atol=1e-5)

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_early_return_preserves_rotation_matrices_dtype(
      self, xnp: enp.NpModule
  ) -> None:
    template = xnp.asarray(np.ones((3, 3)), dtype=xnp.float32)
    rotation_matrices = xnp.asarray(
        np.broadcast_to(np.eye(3), (2, 2, 3, 3)), dtype=xnp.float16
    )
    result = gnm_common.compute_pose_correctives_from_rotation_matrices(
        rotation_matrices=rotation_matrices,
        pose_correctives_regressor=None,
        template_vertex_positions=template,
        num_joints=2,
        num_vertices=3,
    )
    self.assertEqual(tuple(result.shape), (2, 3, 3))
    self.assertEqual(result.dtype, rotation_matrices.dtype)

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_none_regressor_skips_rotation_conversion_and_returns_zeros(
      self, xnp: enp.NpModule
  ) -> None:
    template = xnp.asarray(np.ones((3, 3)), dtype=xnp.float32)
    rotations = xnp.asarray(
        np.broadcast_to(np.array([0.1, -0.2, 0.3]), (2, 2, 3)),
        dtype=xnp.float16,
    )
    with mock.patch.object(
        gnm_common, 'axis_angle_to_rotation_matrix', autospec=True
    ) as mock_convert:
      result = gnm_common.compute_pose_correctives(
          rotations=rotations,
          pose_correctives_regressor=None,
          template_vertex_positions=template,
          num_joints=2,
          num_vertices=3,
      )
    mock_convert.assert_not_called()
    self.assertIs(enp.get_np_module(result), xnp)
    self.assertEqual(result.dtype, rotations.dtype)
    self.assertEqual(tuple(result.shape), (2, 3, 3))
    np.testing.assert_array_equal(
        np.asarray(result), np.zeros((2, 3, 3), dtype=np.float16)
    )


class TestConstantBatch(parameterized.TestCase):
  """Tests for _is_constant_batch."""

  def test_single_or_empty_batch(self):
    self.assertTrue(gnm_common._is_constant_batch(np.ones((1, 5)), np))
    self.assertTrue(gnm_common._is_constant_batch(np.ones((5,)), np))
    self.assertTrue(gnm_common._is_constant_batch(np.ones((4, 0)), np))

  def test_constant_batch_detected(self):
    tiled = np.tile(np.array([1.0, 2.0, 3.0]), (10, 1))
    self.assertTrue(gnm_common._is_constant_batch(tiled, np))

    broadcast = np.broadcast_to(np.array([1.0, 2.0, 3.0]), (10, 3))
    self.assertTrue(gnm_common._is_constant_batch(broadcast, np))

  def test_varying_batch_not_constant(self):
    varying = np.arange(20.0).reshape(10, 2)
    self.assertFalse(gnm_common._is_constant_batch(varying, np))

    middle_diff = np.tile(np.array([1.0, 2.0]), (5, 1))
    middle_diff[2] = [3.0, 4.0]
    self.assertFalse(gnm_common._is_constant_batch(middle_diff, np))


class ApplyLinearBasisTest(parameterized.TestCase):
  """Tests for _apply_linear_basis."""

  def test_apply_linear_basis_constant(self):
    params = np.tile(np.array([1.0, 2.0]), (4, 1)).astype(np.float32)
    basis = np.arange(12, dtype=np.float32).reshape(2, 3, 2)
    expected = np.einsum('...i,ijk->...jk', params, basis)
    result = gnm_common._apply_linear_basis(params, basis, np)
    np.testing.assert_allclose(result, expected)

  def test_apply_linear_basis_varying(self):
    params = np.arange(8, dtype=np.float32).reshape(4, 2)
    basis = np.arange(12, dtype=np.float32).reshape(2, 3, 2)
    expected = np.einsum('...i,ijk->...jk', params, basis)
    result = gnm_common._apply_linear_basis(params, basis, np)
    np.testing.assert_allclose(result, expected)

  def test_apply_linear_basis_empty_features(self):
    params = np.zeros((2, 3, 0), dtype=np.float32)
    basis = np.zeros((0, 4, 3), dtype=np.float32)
    expected = np.einsum('...i,ijk->...jk', params, basis)
    result = gnm_common._apply_linear_basis(params, basis, np)
    np.testing.assert_allclose(result, expected)
    self.assertEqual(result.shape, (2, 3, 4, 3))


class ToNumpyTest(parameterized.TestCase):
  """Tests for to_numpy."""

  @parameterized.product(
      xnp=_XNP_MODULES,
      dtype_name=('float32', 'float64', 'int32'),
      shape=((), (3,), (2, 3), (0, 3)),
  )
  def test_preserves_values_shape_and_dtype(
      self,
      xnp: enp.NpModule,
      dtype_name: str,
      shape: tuple[int, ...],
  ) -> None:
    numpy_dtype = np.dtype(dtype_name)
    needs_x64 = numpy_dtype == np.dtype(np.float64)
    expected = np.arange(1, math.prod(shape) + 1, dtype=numpy_dtype).reshape(
        shape
    )

    with _maybe_enable_jax_x64(xnp, needs_x64):
      source = _to_backend_array(expected.copy(), xnp)
      result = gnm_common.to_numpy(source)

    self.assertIsInstance(result, np.ndarray)
    self.assertEqual(result.shape, expected.shape)
    self.assertEqual(result.dtype, expected.dtype)
    np.testing.assert_array_equal(result, expected)

  @parameterized.product(
      xnp=_XNP_MODULES,
      requested_dtype=(np.float32, np.dtype('float32'), 'float32'),
  )
  def test_converts_float64_to_requested_dtype(
      self, xnp: enp.NpModule, requested_dtype: npt.DTypeLike
  ) -> None:
    source_float64 = np.array([[1.25, -2.5], [3.75, 0.0]], dtype=np.float64)
    expected = np.array(source_float64, dtype=np.float32, copy=True)

    with _maybe_enable_jax_x64(xnp, True):
      backend_array = _to_backend_array(source_float64.copy(), xnp)
      result = gnm_common.to_numpy(backend_array, dtype=requested_dtype)

    self.assertIsInstance(result, np.ndarray)
    self.assertEqual(result.dtype, np.dtype(np.float32))
    self.assertEqual(result.shape, expected.shape)
    np.testing.assert_array_equal(result, expected)

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_converts_int64_to_int32(self, xnp: enp.NpModule) -> None:
    source_int64 = np.array([0, 2, 1], dtype=np.int64)
    with _maybe_enable_jax_x64(xnp, True):
      backend_array = _to_backend_array(source_int64.copy(), xnp)
      result = gnm_common.to_numpy(backend_array, dtype=np.int32)

    self.assertIsInstance(result, np.ndarray)
    self.assertEqual(result.dtype, np.dtype(np.int32))
    np.testing.assert_array_equal(result, np.array([0, 2, 1], dtype=np.int32))

  def test_static_return_type_matches_requested_dtype_or_any(self) -> None:
    # Checked statically (type_checking = True); assert_type is a runtime no-op.
    source = _to_backend_array(np.array([1.0, 2.0], dtype=np.float32), np)

    float32_array = assert_type(
        gnm_common.to_numpy(source, dtype=np.float32),
        npt.NDArray[np.float32],
    )
    floating_array: npt.NDArray[np.floating] = float32_array
    int32_array = assert_type(
        gnm_common.to_numpy(source, np.int32),
        npt.NDArray[np.int32],
    )
    float64_array = assert_type(
        gnm_common.to_numpy(source, dtype=np.dtype(np.float64)),
        npt.NDArray[np.float64],
    )
    named_float32_dtype_array = assert_type(
        gnm_common.to_numpy(source, dtype=np.dtype('float32')),
        npt.NDArray[np.float32],
    )
    default_array = assert_type(gnm_common.to_numpy(source), npt.NDArray[Any])
    default_as_float32: npt.NDArray[np.float32] = default_array
    explicit_none_array = assert_type(
        gnm_common.to_numpy(source, dtype=None),
        npt.NDArray[Any],
    )
    string_dtype_array = assert_type(
        gnm_common.to_numpy(source, dtype='float32'),
        npt.NDArray[Any],
    )
    builtin_dtype_array = assert_type(
        gnm_common.to_numpy(source, dtype=float),
        npt.NDArray[Any],
    )

    self.assertEqual(floating_array.dtype, np.dtype(np.float32))
    self.assertEqual(int32_array.dtype, np.dtype(np.int32))
    self.assertEqual(float64_array.dtype, np.dtype(np.float64))
    self.assertEqual(named_float32_dtype_array.dtype, np.dtype(np.float32))
    self.assertEqual(default_as_float32.dtype, np.dtype(np.float32))
    self.assertEqual(explicit_none_array.dtype, np.dtype(np.float32))
    self.assertEqual(string_dtype_array.dtype, np.dtype(np.float32))
    self.assertEqual(builtin_dtype_array.dtype, np.dtype(np.float64))

  @parameterized.product(
      xnp=_XNP_MODULES,
      requested_dtype=(None, np.float32),
  )
  def test_returns_owned_copy_isolated_from_source(
      self, xnp: enp.NpModule, requested_dtype: npt.DTypeLike | None
  ) -> None:
    original = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    source = _to_backend_array(original.copy(), xnp)
    result = gnm_common.to_numpy(source, dtype=requested_dtype)

    self.assertTrue(result.flags.owndata)
    self.assertIsNone(result.base)
    result[0, 0] = 999.0

    source_after = (
        source.detach().cpu().numpy()
        if isinstance(source, torch.Tensor)
        else np.asarray(source)
    )
    np.testing.assert_array_equal(source_after, original)

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_invalid_dtype_raises_type_error(self, xnp: enp.NpModule) -> None:
    source = _to_backend_array(np.array([1.0, 2.0], dtype=np.float32), xnp)
    with self.assertRaisesRegex(TypeError, 'not understood'):
      gnm_common.to_numpy(source, dtype='not_a_dtype')

  def test_unconvertible_values_raises_value_error(self) -> None:
    with self.assertRaisesRegex(ValueError, 'could not convert'):
      gnm_common.to_numpy(np.array(['not_a_number']), dtype=np.float32)

  def test_overflowing_values_raises_overflow_error(self) -> None:
    with self.assertRaisesRegex(OverflowError, 'too large|too big'):
      gnm_common.to_numpy(np.array([2**100], dtype=object), dtype=np.int64)

  def test_jax_jit_tracer_raises_tracer_array_conversion_error(self) -> None:
    @jax.jit
    def call_to_numpy_on_tracer(tracer):
      return gnm_common.to_numpy(tracer)

    sample_jax = jnp.array([1.0, 2.0], dtype=jnp.float32)
    with self.assertRaisesRegex(
        jax.errors.TracerArrayConversionError, 'Tracer'
    ):
      call_to_numpy_on_tracer(sample_jax)

  def test_tensorflow_symbolic_tensor_raises_not_implemented_error(
      self,
  ) -> None:
    @tf.function
    def call_to_numpy_on_symbolic(tensor):
      return gnm_common.to_numpy(tensor)

    sample_tensorflow = tf.constant([1.0, 2.0], dtype=tf.float32)
    with self.assertRaisesRegex(NotImplementedError, 'numpy|Cannot convert'):
      call_to_numpy_on_symbolic(sample_tensorflow)

  def test_tensorflow_variable_returns_isolated_numpy_copy(self) -> None:
    original = np.array([[1.5, -2.5], [0.5, 4.0]], dtype=np.float32)
    variable = tf.Variable(original.copy(), dtype=tf.float32)

    result_default = gnm_common.to_numpy(variable)
    direct_default = np.array(variable, dtype=None, copy=True)
    self.assertIsInstance(result_default, np.ndarray)
    self.assertEqual(result_default.dtype, direct_default.dtype)
    self.assertEqual(result_default.shape, direct_default.shape)
    np.testing.assert_array_equal(result_default, direct_default)

    result_float64 = gnm_common.to_numpy(variable, dtype=np.float64)
    direct_float64 = np.array(variable, dtype=np.float64, copy=True)
    self.assertEqual(result_float64.dtype, np.dtype(np.float64))
    np.testing.assert_array_equal(result_float64, direct_float64)

    result_default[0, 0] = -100.0
    np.testing.assert_array_equal(variable.numpy(), original)

    variable.assign(np.zeros_like(original))
    np.testing.assert_array_equal(result_float64, direct_float64)

  def test_pytorch_requires_grad_and_view_return_isolated_numpy_copies(
      self,
  ) -> None:
    original = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    leaf_tensor = torch.tensor(
        original.copy(), dtype=torch.float32, requires_grad=True
    )
    non_leaf_tensor = leaf_tensor * 2.0
    transposed_view = leaf_tensor.T

    leaf_numpy = gnm_common.to_numpy(leaf_tensor)
    self.assertIsInstance(leaf_numpy, np.ndarray)
    self.assertEqual(leaf_numpy.dtype, np.dtype(np.float32))
    self.assertEqual(leaf_numpy.shape, original.shape)
    np.testing.assert_array_equal(leaf_numpy, original)
    self.assertTrue(leaf_tensor.requires_grad)

    leaf_numpy[0, 0] = 999.0
    np.testing.assert_array_equal(leaf_tensor.detach().numpy(), original)
    self.assertTrue(leaf_tensor.requires_grad)

    non_leaf_float64 = gnm_common.to_numpy(non_leaf_tensor, dtype=np.float64)
    self.assertEqual(non_leaf_float64.dtype, np.dtype(np.float64))
    np.testing.assert_array_equal(
        non_leaf_float64, (original * 2.0).astype(np.float64)
    )
    self.assertTrue(non_leaf_tensor.requires_grad)

    transposed_numpy = gnm_common.to_numpy(transposed_view)
    self.assertEqual(transposed_numpy.shape, (3, 2))
    np.testing.assert_array_equal(transposed_numpy, original.T)
    self.assertTrue(transposed_view.requires_grad)

  def test_pytorch_cuda_tensor_returns_isolated_cpu_numpy_copy(self) -> None:
    if not torch.cuda.is_available():
      self.skipTest('CUDA is not available.')

    original = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    cuda_tensor = torch.tensor(
        original.copy(), dtype=torch.float32, device='cuda', requires_grad=True
    )

    result_default = gnm_common.to_numpy(cuda_tensor)
    result_float64 = gnm_common.to_numpy(cuda_tensor, dtype=np.float64)

    self.assertIsInstance(result_default, np.ndarray)
    self.assertEqual(result_default.dtype, np.dtype(np.float32))
    np.testing.assert_array_equal(result_default, original)
    self.assertEqual(result_float64.dtype, np.dtype(np.float64))
    np.testing.assert_array_equal(result_float64, original.astype(np.float64))

    result_default[0, 0] = 999.0
    self.assertEqual(cuda_tensor.device.type, 'cuda')
    self.assertTrue(cuda_tensor.requires_grad)
    np.testing.assert_array_equal(cuda_tensor.detach().cpu().numpy(), original)


class AsarrayLikeTest(parameterized.TestCase):
  """Tests for asarray_like."""

  @parameterized.product(
      xnp=_XNP_MODULES,
      dtype_name=('float32', 'float64'),
      values=(
          np.array([1.0, -2.5, 3.0], dtype=np.float32),
          np.array([[0.5, 1.5]], dtype=np.float64),
          np.float32(1.0),
          np.bool_(True),
          1.0,
          2,
          [0.25, -0.5, 0.75],
          (1.0, 2.0),
      ),
  )
  def test_default_dtype_matches_reference(
      self,
      xnp: enp.NpModule,
      dtype_name: str,
      values: npt.ArrayLike,
  ) -> None:
    numpy_dtype = np.dtype(dtype_name)
    needs_x64 = numpy_dtype == np.dtype(np.float64)
    expected_numpy = np.asarray(values, dtype=numpy_dtype)

    with _maybe_enable_jax_x64(xnp, needs_x64):
      reference = _to_backend_array(np.zeros((2, 3), dtype=numpy_dtype), xnp)
      result = gnm_common.asarray_like(values, reference)

    self.assertIs(enp.get_np_module(result), xnp)
    self.assertEqual(result.dtype, reference.dtype)
    self.assertEqual(tuple(result.shape), expected_numpy.shape)
    np.testing.assert_array_equal(gnm_common.to_numpy(result), expected_numpy)

  @parameterized.product(
      xnp=_XNP_MODULES,
      case=(
          (np.array([0, 2, 1], dtype=np.int64), np.int32, np.dtype(np.int32)),
          ([0, 2, 1], np.int32, np.dtype(np.int32)),
          ([3, 1], np.dtype('int32'), np.dtype(np.int32)),
          ((1, 0), 'int32', np.dtype(np.int32)),
          (4, np.int32, np.dtype(np.int32)),
          (np.int64(4), np.int32, np.dtype(np.int32)),
          (np.bool_(True), np.bool_, np.dtype(np.bool_)),
          (np.bool_(False), np.bool_, np.dtype(np.bool_)),
          (np.empty((0,), dtype=np.int32), np.int32, np.dtype(np.int32)),
          (
              np.array([1.0, 2.5], dtype=np.float32),
              np.float64,
              np.dtype(np.float64),
          ),
      ),
  )
  def test_explicit_dtype_overrides_reference_dtype(
      self,
      xnp: enp.NpModule,
      case: tuple[npt.ArrayLike, npt.DTypeLike, np.dtype[np.generic]],
  ) -> None:
    values, requested_dtype, expected_numpy_dtype = case
    expected_numpy = np.asarray(values, dtype=expected_numpy_dtype)

    with _maybe_enable_jax_x64(xnp, True):
      reference = _to_backend_array(np.zeros((2, 3), dtype=np.float32), xnp)
      result = gnm_common.asarray_like(values, reference, dtype=requested_dtype)

    self.assertIs(enp.get_np_module(result), xnp)
    self.assertEqual(enp.lazy.as_np_dtype(result.dtype), expected_numpy_dtype)
    self.assertEqual(tuple(result.shape), expected_numpy.shape)
    np.testing.assert_array_equal(gnm_common.to_numpy(result), expected_numpy)

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_int32_result_selects_elements_with_take(
      self, xnp: enp.NpModule
  ) -> None:
    data_numpy = np.arange(24, dtype=np.float32).reshape(2, 4, 3)
    data = _to_backend_array(data_numpy, xnp)

    indices_1d_numpy = np.array([2, 0, 2, 3], dtype=np.int32)
    indices_1d = gnm_common.asarray_like(indices_1d_numpy, data, dtype=np.int32)
    taken_1d = gnm_common.take(data, indices_1d, axis=-2, xnp=xnp)
    self.assertIs(enp.get_np_module(taken_1d), xnp)
    self.assertEqual(taken_1d.dtype, data.dtype)
    np.testing.assert_array_equal(
        gnm_common.to_numpy(taken_1d),
        np.take(data_numpy, indices_1d_numpy, axis=-2),
    )

    indices_2d_list = [[3, 1], [0, 2]]
    indices_2d = gnm_common.asarray_like(indices_2d_list, data, dtype=np.int32)
    taken_2d = gnm_common.take(data, indices_2d, axis=-2, xnp=xnp)
    self.assertIs(enp.get_np_module(taken_2d), xnp)
    self.assertEqual(taken_2d.dtype, data.dtype)
    np.testing.assert_array_equal(
        gnm_common.to_numpy(taken_2d),
        np.take(data_numpy, np.array(indices_2d_list, dtype=np.int32), axis=-2),
    )

  def test_unsupported_reference_raises_type_error(self) -> None:
    unsupported_reference: Any = [0.0, 0.0]
    with self.assertRaisesRegex(TypeError, 'Cannot infer'):
      gnm_common.asarray_like([1.0, 2.0], unsupported_reference)

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_invalid_dtype_raises_type_error(self, xnp: enp.NpModule) -> None:
    reference = _to_backend_array(np.zeros((2,), dtype=np.float32), xnp)
    with self.assertRaisesRegex(TypeError, 'not understood|Cannot convert'):
      gnm_common.asarray_like([1.0, 2.0], reference, dtype='not_a_dtype')

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_ragged_values_raises_value_error(self, xnp: enp.NpModule) -> None:
    reference = _to_backend_array(np.zeros((2,), dtype=np.float32), xnp)
    with self.assertRaisesRegex(
        ValueError, 'inhomogeneous|non-rectangular|expected sequence'
    ):
      gnm_common.asarray_like([[1.0, 2.0], [3.0]], reference)

  def test_pytorch_unmapped_dtype_raises_key_error(self) -> None:
    reference = torch.zeros((1,), dtype=torch.float32)
    with self.assertRaisesRegex(KeyError, r"dtype\('<U'\)"):
      gnm_common.asarray_like(['a'], reference, dtype=np.str_)

  def test_tensorflow_variable_reference_matches_backend_and_dtype(
      self,
  ) -> None:
    variable_float32 = tf.Variable(np.ones((4, 3), dtype=np.float32))
    variable_float64 = tf.Variable(np.ones((4, 3), dtype=np.float64))

    values_float32 = gnm_common.asarray_like([1.0, 2.0], variable_float32)
    self.assertIs(enp.get_np_module(values_float32), enp.lazy.tnp)
    self.assertEqual(values_float32.dtype, tf.float32)
    np.testing.assert_array_equal(
        values_float32.numpy(), np.array([1.0, 2.0], dtype=np.float32)
    )

    values_float64 = gnm_common.asarray_like(1.0, variable_float64)
    self.assertIs(enp.get_np_module(values_float64), enp.lazy.tnp)
    self.assertEqual(values_float64.dtype, tf.float64)
    np.testing.assert_array_equal(values_float64.numpy(), np.float64(1.0))

    indices = gnm_common.asarray_like([2, 0], variable_float32, dtype=np.int32)
    self.assertEqual(indices.dtype, tf.int32)
    taken = gnm_common.take(variable_float32, indices, axis=0)
    self.assertEqual(tuple(taken.shape), (2, 3))

  def test_pytorch_device_memory_isolation_and_no_grad(self) -> None:
    reference = torch.zeros((2, 3), dtype=torch.float32, requires_grad=True)
    values = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    original_values = values.copy()

    result = gnm_common.asarray_like(values, reference)

    self.assertIsInstance(result, torch.Tensor)
    self.assertEqual(result.device, reference.device)
    self.assertEqual(result.dtype, torch.float32)
    self.assertFalse(result.requires_grad)
    self.assertTrue(reference.requires_grad)
    np.testing.assert_array_equal(result.numpy(), original_values)

    result[0] = 999.0
    np.testing.assert_array_equal(values, original_values)

    values[1] = -999.0
    self.assertEqual(float(result[1]), 2.0)

    indices_numpy = np.array([2, 0, 1], dtype=np.int32)
    original_indices = indices_numpy.copy()
    indices_tensor = gnm_common.asarray_like(
        indices_numpy, reference, dtype=np.int32
    )
    self.assertEqual(indices_tensor.device, reference.device)
    self.assertEqual(indices_tensor.dtype, torch.int32)
    self.assertFalse(indices_tensor.requires_grad)
    indices_tensor[0] = 99
    np.testing.assert_array_equal(indices_numpy, original_indices)

    readonly_values = original_values.copy()
    readonly_values.setflags(write=False)
    from_readonly = gnm_common.asarray_like(readonly_values, reference)
    self.assertFalse(from_readonly.requires_grad)
    np.testing.assert_array_equal(from_readonly.numpy(), original_values)

    negative_stride_values = original_values[::-1]
    from_negative_stride = gnm_common.asarray_like(
        negative_stride_values, reference
    )
    self.assertFalse(from_negative_stride.requires_grad)
    np.testing.assert_array_equal(
        from_negative_stride.numpy(), original_values[::-1]
    )

  def test_numpy_matches_np_asarray_without_extra_copy(self) -> None:
    reference = np.zeros((2,), dtype=np.float32)
    values = np.array([1.0, 2.0], dtype=np.float32)
    result = gnm_common.asarray_like(values, reference)
    direct = np.asarray(values, dtype=np.float32)
    self.assertIs(result, direct)
    self.assertIs(result, values)

  def test_inside_jax_jit_traces_and_differentiates(self) -> None:
    indices_numpy = np.array([2, 0, 1], dtype=np.int32)
    scale_numpy = np.array([0.5, 1.5, -2.0], dtype=np.float32)

    @jax.jit
    def traced_compute(reference_array):
      one = gnm_common.asarray_like(1.0, reference_array)
      scales = gnm_common.asarray_like(scale_numpy, reference_array)
      indices = gnm_common.asarray_like(
          indices_numpy, reference_array, dtype=np.int32
      )
      gathered = gnm_common.take(reference_array, indices, axis=0)
      return gathered * scales[:, None] + one

    input_array = jnp.arange(9, dtype=jnp.float32).reshape(3, 3)
    result = traced_compute(input_array)
    expected = (
        np.take(np.asarray(input_array), indices_numpy, axis=0)
        * scale_numpy[:, None]
        + 1.0
    )

    self.assertIs(enp.get_np_module(result), jnp)
    self.assertEqual(result.dtype, jnp.float32)
    np.testing.assert_allclose(np.asarray(result), expected, atol=1e-6)

    gradient = jax.jit(jax.grad(lambda value: jnp.sum(traced_compute(value))))(
        input_array
    )
    self.assertTrue(np.all(np.isfinite(np.asarray(gradient))))

  @parameterized.named_parameters(('graph', False), ('xla_jit_compile', True))
  def test_inside_tf_function_without_autograph_warnings(
      self, jit_compile: bool
  ) -> None:
    indices_numpy = np.array([2, 0, 1], dtype=np.int32)
    scale_numpy = np.array([0.5, 1.5, -2.0], dtype=np.float32)
    variable = tf.Variable(
        np.arange(6, dtype=np.float32).reshape(3, 2), dtype=tf.float32
    )

    @tf.function(
        jit_compile=jit_compile,
        input_signature=[tf.TensorSpec([None, 3, 2], tf.float32)],
    )
    def traced_compute(reference_array):
      with tf.GradientTape() as tape:
        tape.watch(reference_array)
        one = gnm_common.asarray_like(1.0, reference_array)
        scales = gnm_common.asarray_like(scale_numpy, reference_array)
        indices = gnm_common.asarray_like(
            indices_numpy, reference_array, dtype=np.int32
        )
        gathered = gnm_common.take(reference_array, indices, axis=-2)
        output = gathered * scales[:, None] + one
        loss = tf.reduce_sum(output)
      return output, tape.gradient(loss, reference_array)

    @tf.function(jit_compile=jit_compile)
    def traced_variable_compute():
      indices = gnm_common.asarray_like(indices_numpy, variable, dtype=np.int32)
      scales = gnm_common.asarray_like(scale_numpy, variable)
      return gnm_common.take(variable, indices, axis=0) * scales[:, None]

    input_numpy = np.arange(12, dtype=np.float32).reshape(2, 3, 2)
    input_tensor = tf.constant(input_numpy, dtype=tf.float32)

    with self.assertNoLogs(level='WARNING'):
      output, gradient = traced_compute(input_tensor)
      variable_output = traced_variable_compute()

    expected = (
        np.take(input_numpy, indices_numpy, axis=-2) * scale_numpy[:, None]
        + 1.0
    )
    self.assertIs(enp.get_np_module(output), enp.lazy.tnp)
    self.assertEqual(output.dtype, tf.float32)
    np.testing.assert_allclose(output.numpy(), expected, atol=1e-6)
    self.assertIsNotNone(gradient)
    self.assertTrue(np.all(np.isfinite(gradient.numpy())))

    expected_variable = (
        np.take(np.arange(6, dtype=np.float32).reshape(3, 2), indices_numpy, 0)
        * scale_numpy[:, None]
    )
    self.assertEqual(variable_output.dtype, tf.float32)
    np.testing.assert_allclose(
        variable_output.numpy(), expected_variable, atol=1e-6
    )

  def test_pytorch_cuda_reference_allocates_isolated_cuda_tensor(
      self,
  ) -> None:
    if not torch.cuda.is_available():
      self.skipTest('CUDA is not available.')

    reference = torch.arange(12, dtype=torch.float32, device='cuda').reshape(
        4, 3
    )
    reference.requires_grad_(True)
    values = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    original_values = values.copy()

    result_float = gnm_common.asarray_like(values, reference)
    self.assertEqual(result_float.device, reference.device)
    self.assertEqual(result_float.dtype, torch.float32)
    self.assertFalse(result_float.requires_grad)
    np.testing.assert_array_equal(result_float.cpu().numpy(), original_values)

    result_float[0] = 999.0
    np.testing.assert_array_equal(values, original_values)

    indices = gnm_common.asarray_like([2, 0, 2], reference, dtype=np.int32)
    self.assertEqual(indices.device, reference.device)
    self.assertEqual(indices.dtype, torch.int32)
    self.assertFalse(indices.requires_grad)
    taken = gnm_common.take(reference, indices, axis=0)
    self.assertEqual(taken.device, reference.device)
    np.testing.assert_array_equal(
        taken.detach().cpu().numpy(),
        np.take(np.arange(12, dtype=np.float32).reshape(4, 3), [2, 0, 2], 0),
    )


class PyTorchDevicePlacementTest(absltest.TestCase):

  def test_asarray_like_scalar_preserves_meta_device(self) -> None:
    reference = torch.empty(
        (2, 3), dtype=torch.float32, device='meta', requires_grad=True
    )
    for scalar in (True, 2, 1.5, np.bool_(False), np.int64(3), np.float32(0.5)):
      result = gnm_common.asarray_like(scalar, reference)
      self.assertEqual(result.device.type, 'meta')
      self.assertEqual(tuple(result.shape), ())
      self.assertEqual(result.dtype, torch.float32)
      self.assertFalse(result.requires_grad)

    flag = gnm_common.asarray_like(np.bool_(True), reference, dtype=np.bool_)
    self.assertEqual(flag.device.type, 'meta')
    self.assertEqual(tuple(flag.shape), ())
    self.assertEqual(flag.dtype, torch.bool)
    self.assertFalse(flag.requires_grad)

  def test_axis_angle_to_rotation_matrix_preserves_device(self) -> None:
    axis_angle = torch.empty((2, 3), dtype=torch.float32, device='meta')
    matrices = gnm_common.axis_angle_to_rotation_matrix(axis_angle)
    self.assertEqual(matrices.device.type, 'meta')
    self.assertEqual(tuple(matrices.shape), (2, 3, 3))

  def test_rotation_matrix_to_axis_angles_preserves_device(self) -> None:
    matrices = torch.empty((2, 3, 3), dtype=torch.float32, device='meta')
    axis_angles = gnm_common.rotation_matrix_to_axis_angles(matrices)
    self.assertEqual(axis_angles.device.type, 'meta')
    self.assertEqual(tuple(axis_angles.shape), (2, 3))

  def test_joint_transforms_world_from_rotation_matrices_preserves_device(
      self,
  ) -> None:
    joints = torch.empty((2, 3, 3), dtype=torch.float32, device='meta')
    rotation_matrices = torch.empty(
        (2, 3, 3, 3), dtype=torch.float32, device='meta'
    )
    translation = torch.empty((2, 3), dtype=torch.float32, device='meta')
    transforms = gnm_common.joint_transforms_world_from_rotation_matrices(
        joints=joints,
        rotation_matrices=rotation_matrices,
        translation=translation,
        joint_parent_indices=[0, 0, 1],
    )
    self.assertEqual(transforms.device.type, 'meta')
    self.assertEqual(tuple(transforms.shape), (2, 3, 4, 4))

  def test_linear_blend_skinning_preserves_device(self) -> None:
    local_vertices = torch.empty((2, 5, 3), dtype=torch.float32, device='meta')
    joint_positions = torch.empty((2, 3, 3), dtype=torch.float32, device='meta')
    rotations = torch.empty((2, 3, 3), dtype=torch.float32, device='meta')
    translation = torch.empty((2, 3), dtype=torch.float32, device='meta')
    skinning_weights = torch.empty((3, 5), dtype=torch.float32, device='meta')
    posed = gnm_common.linear_blend_skinning(
        local_vertices=local_vertices,
        joint_positions=joint_positions,
        rotations=rotations,
        translation=translation,
        skinning_weights=skinning_weights,
        joint_parent_indices=[0, 0, 1],
    )
    self.assertEqual(posed.device.type, 'meta')
    self.assertEqual(tuple(posed.shape), (2, 5, 3))


if __name__ == '__main__':
  absltest.main()
