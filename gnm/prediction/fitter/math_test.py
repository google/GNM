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

from absl.testing import absltest
from absl.testing import parameterized
from etils import enp
from gnm.prediction.fitter import math as fitting_math
from gnm.shape import gnm_common
import jax
import jax.numpy as jnp
import numpy as np


def setUpModule():
  jax.config.update("jax_enable_x64", True)


class MathTest(parameterized.TestCase):

  @parameterized.parameters(
      (np.float32, np),
      (np.float64, np),
      (jnp.float32, jnp),
      (jnp.float64, jnp),
  )
  def test_safe_norm_evaluates_correctly(self, data_type, backend):
    input_vector = backend.array([3.0, 4.0], dtype=data_type)
    norm_result = fitting_math.safe_norm(input_vector)
    np.testing.assert_allclose(norm_result, 5.0, rtol=1e-5)

  @parameterized.parameters(
      (np.float32, np),
      (np.float64, np),
      (jnp.float32, jnp),
      (jnp.float64, jnp),
  )
  def test_safe_norm_at_zero(self, data_type, backend):
    zero_vector = backend.zeros((3,), dtype=data_type)
    norm_result = fitting_math.safe_norm(zero_vector)
    np.testing.assert_allclose(norm_result, 0.0, atol=1e-7)

  @parameterized.parameters(
      (np.float32, np),
      (np.float64, np),
      (jnp.float32, jnp),
      (jnp.float64, jnp),
  )
  def test_safe_sqrt_evaluates_correctly(self, data_type, backend):
    input_value = backend.array(9.0, dtype=data_type)
    sqrt_result = fitting_math.safe_sqrt(input_value)
    np.testing.assert_allclose(sqrt_result, 3.0, rtol=1e-5)

    zero_value = backend.array(0.0, dtype=data_type)
    sqrt_zero_result = fitting_math.safe_sqrt(zero_value)
    np.testing.assert_allclose(sqrt_zero_result, 0.0, atol=1e-7)

  @parameterized.parameters(jnp.float32, jnp.float64)
  def test_safe_norm_jax_gradients(self, data_type):
    # Gradient at non-zero input
    nonzero_vector = jnp.array([3.0, 4.0], dtype=data_type)
    grad_nonzero = jax.grad(fitting_math.safe_norm)(nonzero_vector)
    expected_grad = nonzero_vector / 5.0
    np.testing.assert_allclose(grad_nonzero, expected_grad, rtol=1e-5)

    # Gradient at exact zero input should be finite (0.0) without NaN or Inf
    zero_vector = jnp.zeros((3,), dtype=data_type)
    grad_zero = jax.grad(fitting_math.safe_norm)(zero_vector)
    self.assertTrue(np.all(np.isfinite(grad_zero)))
    np.testing.assert_allclose(
        grad_zero, np.zeros((3,), dtype=data_type), atol=1e-6
    )

  @parameterized.parameters(jnp.float32, jnp.float64)
  def test_safe_sqrt_jax_gradients(self, data_type):
    # Gradient at non-zero input
    nonzero_scalar = jnp.array(4.0, dtype=data_type)
    grad_nonzero = jax.grad(fitting_math.safe_sqrt)(nonzero_scalar)
    np.testing.assert_allclose(grad_nonzero, 0.25, rtol=1e-5)

    # Gradient at exact zero should be finite (0.0)
    zero_scalar = jnp.array(0.0, dtype=data_type)
    grad_zero = jax.grad(fitting_math.safe_sqrt)(zero_scalar)
    self.assertTrue(np.isfinite(grad_zero))
    np.testing.assert_allclose(grad_zero, 0.0, atol=1e-6)

  def test_default_epsilon_constant(self):
    self.assertEqual(fitting_math._DEFAULT_EPSILON, 1e-7)

  def test_get_epsilon_explicit_override(self):
    input_vector = jnp.array([1.0, 2.0], dtype=jnp.float32)
    explicit_epsilon = 1e-4
    self.assertEqual(
        fitting_math.get_epsilon(input_vector, explicit_epsilon),
        explicit_epsilon,
    )

  def test_get_epsilon_dtype(self):
    float32_vector = jnp.array([1.0, 2.0], dtype=jnp.float32)
    float64_vector = jnp.array([1.0, 2.0], dtype=jnp.float64)
    self.assertAlmostEqual(
        fitting_math.get_epsilon(float32_vector),
        float(jnp.finfo(jnp.float32).eps),
    )
    self.assertAlmostEqual(
        fitting_math.get_epsilon(float64_vector),
        float(jnp.finfo(jnp.float64).eps),
    )

  @parameterized.parameters(
      (np.float32, np),
      (np.float64, np),
      (jnp.float32, jnp),
      (jnp.float64, jnp),
  )
  def test_safe_normalize_unit_length(self, data_type, backend):
    vector = backend.array([3.0, 4.0, 0.0], dtype=data_type)
    normalized = fitting_math.safe_normalize(vector)
    expected = backend.array([0.6, 0.8, 0.0], dtype=data_type)
    np.testing.assert_allclose(normalized, expected, rtol=1e-5)
    norm = np.linalg.norm(np.asarray(normalized))
    np.testing.assert_allclose(norm, 1.0, rtol=1e-5)

  @parameterized.parameters(
      (np.float32, np),
      (np.float64, np),
      (jnp.float32, jnp),
      (jnp.float64, jnp),
  )
  def test_safe_normalize_zero_vector(self, data_type, backend):
    zero_vector = backend.zeros((3,), dtype=data_type)
    normalized = fitting_math.safe_normalize(zero_vector)
    np.testing.assert_allclose(
        normalized, np.zeros((3,), dtype=data_type), atol=1e-7
    )

  @parameterized.parameters(jnp.float32, jnp.float64)
  def test_safe_normalize_jax_gradients(self, data_type):
    nonzero_vector = jnp.array([3.0, 4.0, 0.0], dtype=data_type)
    jacobian_nonzero = jax.jacobian(fitting_math.safe_normalize)(nonzero_vector)
    self.assertTrue(np.all(np.isfinite(jacobian_nonzero)))

    zero_vector = jnp.zeros((3,), dtype=data_type)
    grad_zero = jax.jacobian(fitting_math.safe_normalize)(zero_vector)
    self.assertTrue(np.all(np.isfinite(grad_zero)))
    np.testing.assert_allclose(
        grad_zero, np.zeros((3, 3), dtype=data_type), atol=1e-6
    )

  def test_safe_angle_between_vectors_values(self):
    vector_x = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32)
    vector_y = jnp.array([0.0, 2.0, 0.0], dtype=jnp.float32)
    angle_ortho, dot_ortho = fitting_math.safe_angle_between_vectors(
        vector_x, vector_y
    )
    np.testing.assert_allclose(angle_ortho, np.pi / 2, rtol=1e-5)
    np.testing.assert_allclose(dot_ortho, 0.0, atol=1e-6)

    vector_parallel = jnp.array([3.0, 0.0, 0.0], dtype=jnp.float32)
    angle_parallel, dot_parallel = fitting_math.safe_angle_between_vectors(
        vector_x, vector_parallel
    )
    np.testing.assert_allclose(angle_parallel, 0.0, atol=1e-6)
    np.testing.assert_allclose(dot_parallel, 3.0, rtol=1e-5)

    vector_antiparallel = jnp.array([-4.0, 0.0, 0.0], dtype=jnp.float32)
    angle_antiparallel, dot_antiparallel = (
        fitting_math.safe_angle_between_vectors(vector_x, vector_antiparallel)
    )
    np.testing.assert_allclose(angle_antiparallel, np.pi, rtol=1e-5)
    np.testing.assert_allclose(dot_antiparallel, -4.0, rtol=1e-5)

    zero_vector = jnp.zeros((3,), dtype=jnp.float32)
    angle_zero, dot_zero = fitting_math.safe_angle_between_vectors(
        zero_vector, zero_vector
    )
    np.testing.assert_allclose(angle_zero, 0.0, atol=1e-6)
    np.testing.assert_allclose(dot_zero, 0.0, atol=1e-6)

  def test_safe_angle_between_vectors_jax_gradients(self):
    def angle_scalar_sum(vec_a, vec_b):
      angle_val, _ = fitting_math.safe_angle_between_vectors(vec_a, vec_b)
      return jnp.sum(angle_val)

    grad_fn = jax.grad(angle_scalar_sum, argnums=(0, 1))

    vector_x = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32)
    vector_y = jnp.array([0.0, 1.0, 0.0], dtype=jnp.float32)
    grad_ortho_a, grad_ortho_b = grad_fn(vector_x, vector_y)
    self.assertTrue(np.all(np.isfinite(grad_ortho_a)))
    self.assertTrue(np.all(np.isfinite(grad_ortho_b)))

    vector_parallel = jnp.array([2.0, 0.0, 0.0], dtype=jnp.float32)
    grad_par_a, grad_par_b = grad_fn(vector_x, vector_parallel)
    self.assertTrue(np.all(np.isfinite(grad_par_a)))
    self.assertTrue(np.all(np.isfinite(grad_par_b)))

    vector_antiparallel = jnp.array([-2.0, 0.0, 0.0], dtype=jnp.float32)
    grad_antipar_a, grad_antipar_b = grad_fn(vector_x, vector_antiparallel)
    self.assertTrue(np.all(np.isfinite(grad_antipar_a)))
    self.assertTrue(np.all(np.isfinite(grad_antipar_b)))

    zero_vector = jnp.zeros((3,), dtype=jnp.float32)
    grad_zero_a, grad_zero_b = grad_fn(zero_vector, zero_vector)
    self.assertTrue(np.all(np.isfinite(grad_zero_a)))
    self.assertTrue(np.all(np.isfinite(grad_zero_b)))

  def test_compute_vertex_normals_single_triangle(self):
    # Triangle in the XY plane with counter-clockwise winding
    vertices = jnp.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=jnp.float32,
    )
    triangles = jnp.array([[0, 1, 2]], dtype=jnp.int32)
    normals = fitting_math.compute_vertex_normals(vertices, triangles)
    expected_normals = jnp.array(
        [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        dtype=jnp.float32,
    )
    np.testing.assert_allclose(normals, expected_normals, atol=1e-6)

  def test_compute_vertex_normals_batched(self):
    vertices_mesh1 = jnp.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
        dtype=jnp.float32,
    )
    vertices_mesh2 = jnp.array(
        [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
        dtype=jnp.float32,
    )
    batched_vertices = jnp.stack(
        [vertices_mesh1, vertices_mesh2], axis=0
    )  # (2, 4, 3)
    triangles = jnp.array([[0, 1, 2]], dtype=jnp.int32)  # (1, 3)
    normals = fitting_math.compute_vertex_normals(batched_vertices, triangles)
    self.assertEqual(normals.shape, (2, 4, 3))
    # Mesh 1 normal on triangle vertices is +Z
    np.testing.assert_allclose(
        normals[0, :3, :],
        jnp.broadcast_to(jnp.array([[0.0, 0.0, 1.0]]), (3, 3)),
        atol=1e-6,
    )
    # Mesh 2 has reversed winding on vertex 1 and 2, producing -Z
    np.testing.assert_allclose(
        normals[1, :3, :],
        jnp.broadcast_to(jnp.array([[0.0, 0.0, -1.0]]), (3, 3)),
        atol=1e-6,
    )

  def test_compute_vertex_normals_isolated_vertex_and_gradients(self):
    # 4 vertices where vertex 3 is unreferenced
    vertices = jnp.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [5.0, 5.0, 5.0]],
        dtype=jnp.float32,
    )
    triangles = jnp.array([[0, 1, 2]], dtype=jnp.int32)
    normals = fitting_math.compute_vertex_normals(vertices, triangles)
    np.testing.assert_allclose(
        normals[3], jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32), atol=1e-6
    )

    # Check finite gradients w.r.t vertices including the isolated vertex
    def loss_fn(verts):
      norm_output = fitting_math.compute_vertex_normals(verts, triangles)
      return jnp.sum(norm_output)

    grad_vertices = jax.grad(loss_fn)(vertices)
    self.assertTrue(np.all(np.isfinite(grad_vertices)))

  def test_compute_vertex_normals_angle_weighting(self):
    # Vertex 0 shared on 90-degree dihedral edge between XY plane (+Z normal)
    # and XZ plane (+Y normal). XY plane has two 45-degree triangles, XZ plane
    # has one 90-degree triangle with large area. Angle weighting gives equal
    # pi/2 weight to both faces: [0, 1/sqrt(2), 1/sqrt(2)].
    vertices = jnp.array(
        [
            [0.0, 0.0, 0.0],  # v0 (corner)
            [1.0, 0.0, 0.0],  # v1 (edge)
            [1.0, 1.0, 0.0],  # v2 (XY plane)
            [0.0, 1.0, 0.0],  # v3 (XY plane)
            [0.0, 0.0, 5.0],  # v4 (XZ plane, large area)
        ],
        dtype=jnp.float32,
    )
    triangles = jnp.array(
        [
            [0, 1, 2],  # Face A1: angle pi/4 at v0, normal +Z
            [0, 2, 3],  # Face A2: angle pi/4 at v0, normal +Z
            [0, 4, 1],  # Face B: angle pi/2 at v0, normal +Y
        ],
        dtype=jnp.int32,
    )
    normals = fitting_math.compute_vertex_normals(vertices, triangles)
    expected_v0_normal = jnp.array(
        [0.0, 1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)], dtype=jnp.float32
    )
    np.testing.assert_allclose(normals[0], expected_v0_normal, atol=1e-5)

  def test_compute_vertex_normals_degenerate_zero_area(self):
    # Collinear vertices forming a zero-area degenerate triangle
    vertices = jnp.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        dtype=jnp.float32,
    )
    triangles = jnp.array([[0, 1, 2]], dtype=jnp.int32)
    normals = fitting_math.compute_vertex_normals(vertices, triangles)
    expected_normals = jnp.broadcast_to(
        jnp.array([[1.0, 0.0, 0.0]], dtype=jnp.float32), (3, 3)
    )
    np.testing.assert_allclose(normals, expected_normals, atol=1e-6)

    def loss_fn(verts):
      return jnp.sum(fitting_math.compute_vertex_normals(verts, triangles))

    grad_verts = jax.grad(loss_fn)(vertices)
    self.assertTrue(np.all(np.isfinite(grad_verts)))

  def test_point_to_plane_distance(self):
    points = jnp.array(
        [[0.0, 0.0, 2.5], [1.0, 2.0, 0.0], [0.0, 0.0, -1.5]],
        dtype=jnp.float32,
    )
    plane_points = jnp.zeros((3, 3), dtype=jnp.float32)
    plane_normals = jnp.array(
        [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        dtype=jnp.float32,
    )
    distances = fitting_math.point_to_plane_distance(
        points, plane_points, plane_normals
    )
    expected_distances = jnp.array([2.5, 0.0, -1.5], dtype=jnp.float32)
    np.testing.assert_allclose(distances, expected_distances, atol=1e-6)

  def test_smooth_ramp_values(self):
    ramp_start_val = 2.0
    ramp_width_val = 4.0
    # Test values below, at start, at midpoint, at end, and above end
    test_inputs = jnp.array([1.0, 2.0, 4.0, 6.0, 7.0], dtype=jnp.float32)
    ramp_values = fitting_math.smooth_ramp(
        test_inputs, ramp_start_val, ramp_width_val
    )
    expected_values = jnp.array([0.0, 0.0, 0.5, 1.0, 1.0], dtype=jnp.float32)
    np.testing.assert_allclose(ramp_values, expected_values, atol=1e-6)

  def test_smooth_ramp_zero_derivative_at_endpoints(self):
    ramp_start_val = 2.0
    ramp_width_val = 4.0
    grad_fn = jax.grad(
        lambda val: fitting_math.smooth_ramp(
            val, ramp_start_val, ramp_width_val
        )
    )

    grad_at_start = grad_fn(jnp.array(2.0, dtype=jnp.float32))
    np.testing.assert_allclose(grad_at_start, 0.0, atol=1e-6)

    grad_at_end = grad_fn(jnp.array(6.0, dtype=jnp.float32))
    np.testing.assert_allclose(grad_at_end, 0.0, atol=1e-6)

  @parameterized.parameters(jnp.float32, jnp.float64)
  def test_safe_div_at_zero_and_gradients(self, data_type):
    numerator = jnp.array(2.0, dtype=data_type)
    zero_denominator = jnp.array(0.0, dtype=data_type)

    result = fitting_math.safe_div(numerator, zero_denominator)
    self.assertTrue(np.isfinite(result))  # pyrefly: ignore[no-matching-overload]

    grad_num, grad_den = jax.grad(fitting_math.safe_div, argnums=(0, 1))(
        numerator, zero_denominator
    )
    self.assertTrue(np.isfinite(grad_num))
    self.assertTrue(np.isfinite(grad_den))

  @parameterized.parameters(jnp.float32, jnp.float64)
  def test_safe_div_sign_preservation_and_nonzero_agreement(self, data_type):
    eps = 1e-4
    numerator = jnp.array([1.0, 1.0, 6.0, -6.0], dtype=data_type)
    denominator = jnp.array([1e-6, -1e-6, 2.0, -3.0], dtype=data_type)
    result = fitting_math.safe_div(numerator, denominator, epsilon=eps)

    self.assertGreater(float(result[0]), 0.0)
    self.assertLess(float(result[1]), 0.0)
    np.testing.assert_allclose(result[0], 1.0 / eps, rtol=1e-5)
    np.testing.assert_allclose(result[1], -1.0 / eps, rtol=1e-5)
    np.testing.assert_allclose(result[2], 3.0, rtol=1e-6)
    np.testing.assert_allclose(result[3], 2.0, rtol=1e-6)

  def test_python_float_and_arraylike_inputs(self):
    self.assertAlmostEqual(
        fitting_math.get_epsilon(1.0),
        float(np.finfo(np.float64).eps),
    )
    np.testing.assert_allclose(fitting_math.safe_sqrt(9.0), 3.0, rtol=1e-6)
    np.testing.assert_allclose(fitting_math.safe_sqrt(0.0), 0.0, atol=1e-7)
    np.testing.assert_allclose(
        fitting_math.safe_norm(np.array([3.0, 4.0])), 5.0, rtol=1e-6
    )
    np.testing.assert_allclose(
        fitting_math.safe_normalize(np.array([3.0, 4.0, 0.0])),
        np.array([0.6, 0.8, 0.0]),
        rtol=1e-6,
    )

  def test_safe_angle_between_small_vectors_is_scale_invariant(self):
    small_a = jnp.array([1e-5, 0.0, 0.0], dtype=jnp.float32)
    small_b = jnp.array([1e-5, 1e-5, 0.0], dtype=jnp.float32)
    angle, dot_product = fitting_math.safe_angle_between_vectors(
        small_a, small_b
    )
    np.testing.assert_allclose(angle, np.pi / 4.0, rtol=1e-5)
    np.testing.assert_allclose(dot_product, 1e-10, rtol=1e-5)

    def angle_only(vec_a, vec_b):
      angle_val, _ = fitting_math.safe_angle_between_vectors(vec_a, vec_b)
      return angle_val

    grad_a, grad_b = jax.grad(angle_only, argnums=(0, 1))(small_a, small_b)
    self.assertTrue(np.all(np.isfinite(grad_a)))
    self.assertTrue(np.all(np.isfinite(grad_b)))


class TransformGnmParametersTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("numpy", np),
      ("jax", jnp),
  )
  def test_identity_transform_preserves_parameters(self, xnp: enp.NpModule):
    root_rotation = xnp.asarray([0.2, -0.3, 0.4], dtype=xnp.float32)
    translation = xnp.asarray([1.0, -2.0, 3.0], dtype=xnp.float32)
    root_joint_bind_pose = xnp.asarray([0.5, 0.25, -0.75], dtype=xnp.float32)
    transform_rotation = xnp.asarray(np.eye(3), dtype=xnp.float32)
    transform_translation = xnp.asarray([0.0, 0.0, 0.0], dtype=xnp.float32)

    new_root_rotation, new_translation = fitting_math.transform_gnm_parameters(
        root_rotation=root_rotation,
        translation=translation,
        root_joint_bind_pose=root_joint_bind_pose,
        transform_rotation=transform_rotation,
        transform_translation=transform_translation,
    )
    np.testing.assert_allclose(
        np.asarray(new_root_rotation), np.asarray(root_rotation), atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(new_translation), np.asarray(translation), atol=1e-5
    )

  @parameterized.named_parameters(
      ("numpy", np),
      ("jax", jnp),
  )
  def test_rigid_transform_with_nonzero_pivot_matches_lbs(
      self, xnp: enp.NpModule
  ):
    root_rotation = xnp.asarray([0.1, -0.2, 0.3], dtype=xnp.float32)
    translation = xnp.asarray([0.4, -0.5, 0.6], dtype=xnp.float32)
    root_joint_bind_pose = xnp.asarray([0.2, 1.1, -0.3], dtype=xnp.float32)
    transform_axis_angle = xnp.asarray([0.3, 0.5, -0.4], dtype=xnp.float32)
    transform_rotation = gnm_common.axis_angle_to_rotation_matrix(
        transform_axis_angle
    )
    transform_translation = xnp.asarray([-1.5, 2.0, 0.75], dtype=xnp.float32)

    new_root_rotation, new_translation = fitting_math.transform_gnm_parameters(
        root_rotation=root_rotation,
        translation=translation,
        root_joint_bind_pose=root_joint_bind_pose,
        transform_rotation=transform_rotation,
        transform_translation=transform_translation,
    )

    vertices = xnp.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.5, -0.25], [-0.5, 1.2, 0.8]],
        dtype=xnp.float32,
    )
    joints = root_joint_bind_pose[xnp.newaxis, :]
    weights = xnp.asarray([[1.0, 1.0, 1.0]], dtype=xnp.float32)
    parents = [0]

    posed_original = gnm_common.linear_blend_skinning(
        vertices,
        joints,
        root_rotation[xnp.newaxis, :],
        translation,
        weights,
        parents,
    )
    posed_expected = (
        xnp.einsum("ij,vj->vi", transform_rotation, posed_original)
        + transform_translation
    )
    posed_transformed = gnm_common.linear_blend_skinning(
        vertices,
        joints,
        new_root_rotation[xnp.newaxis, :],
        new_translation,
        weights,
        parents,
    )
    np.testing.assert_allclose(
        np.asarray(posed_transformed), np.asarray(posed_expected), atol=1e-5
    )

  def test_batched_numpy_and_jax_parity(self):
    rng = np.random.default_rng(42)
    batch_shape = (2, 4)
    root_rotation_np = rng.uniform(-0.8, 0.8, size=(*batch_shape, 3)).astype(
        np.float32
    )
    translation_np = rng.normal(size=(*batch_shape, 3)).astype(np.float32)
    root_joint_bind_pose_np = rng.normal(size=(*batch_shape, 3)).astype(
        np.float32
    )
    transform_axis_angle_np = rng.uniform(
        -0.8, 0.8, size=(*batch_shape, 3)
    ).astype(np.float32)
    transform_rotation_np = gnm_common.axis_angle_to_rotation_matrix(
        transform_axis_angle_np
    )
    transform_translation_np = rng.normal(size=(*batch_shape, 3)).astype(
        np.float32
    )

    new_rot_np, new_trans_np = fitting_math.transform_gnm_parameters(
        root_rotation=root_rotation_np,
        translation=translation_np,
        root_joint_bind_pose=root_joint_bind_pose_np,
        transform_rotation=transform_rotation_np,
        transform_translation=transform_translation_np,
    )

    new_rot_jax, new_trans_jax = fitting_math.transform_gnm_parameters(
        root_rotation=jnp.asarray(root_rotation_np),
        translation=jnp.asarray(translation_np),
        root_joint_bind_pose=jnp.asarray(root_joint_bind_pose_np),
        transform_rotation=jnp.asarray(transform_rotation_np),
        transform_translation=jnp.asarray(transform_translation_np),
    )

    self.assertEqual(new_rot_np.shape, (*batch_shape, 3))
    self.assertEqual(new_trans_np.shape, (*batch_shape, 3))
    self.assertEqual(tuple(new_rot_jax.shape), (*batch_shape, 3))
    self.assertEqual(tuple(new_trans_jax.shape), (*batch_shape, 3))
    np.testing.assert_allclose(np.asarray(new_rot_jax), new_rot_np, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(new_trans_jax), new_trans_np, atol=1e-5
    )


class AverageRotationsSO3Test(absltest.TestCase):

  def test_identity_rotations(self) -> None:
    rotations = np.zeros((4, 3), dtype=np.float32)
    mean_rot = fitting_math.average_rotations_so3(rotations)
    self.assertEqual(mean_rot.dtype, np.float32)
    self.assertEqual(mean_rot.shape, (3,))
    np.testing.assert_allclose(
        mean_rot, np.zeros((3,), dtype=np.float32), atol=1e-6
    )

  def test_single_rotation(self) -> None:
    rotations = np.array([[0.25, -0.4, 0.15]], dtype=np.float32)
    mean_rot = fitting_math.average_rotations_so3(rotations)
    self.assertEqual(mean_rot.dtype, np.float32)
    self.assertEqual(mean_rot.shape, (3,))
    np.testing.assert_allclose(mean_rot, rotations[0], atol=1e-6)

  def test_symmetric_rotations_cancel_to_identity(self) -> None:
    rotations = np.array([[0.0, 0.5, 0.0], [0.0, -0.5, 0.0]], dtype=np.float32)
    mean_rot = fitting_math.average_rotations_so3(rotations)
    self.assertEqual(mean_rot.dtype, np.float32)
    self.assertEqual(mean_rot.shape, (3,))
    np.testing.assert_allclose(
        mean_rot, np.zeros((3,), dtype=np.float32), atol=1e-6
    )

  def test_weighted_average(self) -> None:
    rotations = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    weights = np.array([3.0, 1.0], dtype=np.float32)
    mean_rot = fitting_math.average_rotations_so3(rotations, weights=weights)
    self.assertEqual(mean_rot.dtype, np.float32)
    self.assertEqual(mean_rot.shape, (3,))
    expected_angle = float(np.arctan2(np.sin(1.0), 3.0 + np.cos(1.0)))
    np.testing.assert_allclose(
        mean_rot,
        np.array([0.0, 0.0, expected_angle], dtype=np.float32),
        atol=1e-6,
    )

  def test_small_angles_and_antipodal_quaternions(self) -> None:
    small_rotations = np.array(
        [[1e-6, -2e-6, 3e-6], [1e-6, -2e-6, 3e-6]], dtype=np.float32
    )
    mean_small = fitting_math.average_rotations_so3(small_rotations)
    self.assertEqual(mean_small.dtype, np.float32)
    self.assertEqual(mean_small.shape, (3,))
    np.testing.assert_allclose(mean_small, small_rotations[0], atol=1e-6)

    # Rotations near pi with opposite signs represent the same 180-deg rotation.
    antipodal = np.array(
        [[np.pi - 1e-3, 0.0, 0.0], [-(np.pi - 1e-3), 0.0, 0.0]],
        dtype=np.float32,
    )
    mean_antipodal = fitting_math.average_rotations_so3(antipodal)
    self.assertEqual(mean_antipodal.dtype, np.float32)
    self.assertEqual(mean_antipodal.shape, (3,))
    self.assertAlmostEqual(
        float(np.linalg.norm(mean_antipodal)), np.pi, delta=2e-3
    )

  def test_empty_rotations_raises_value_error(self) -> None:
    empty_rotations = np.zeros((0, 3), dtype=np.float32)
    with self.assertRaises(ValueError):
      fitting_math.average_rotations_so3(empty_rotations)


if __name__ == "__main__":
  absltest.main()
