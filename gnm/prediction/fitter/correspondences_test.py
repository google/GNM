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
from gnm.prediction.fitter import correspondences as correspondences_module
from gnm.shape import gnm_landmarks
import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np


class LandmarkCorrespondencesTest(parameterized.TestCase):

  def test_protocol_implementation(self) -> None:
    indices_array = jnp.array([0, 1, 2], dtype=jnp.int32)
    correspondences = correspondences_module.LandmarkCorrespondences.create(
        indices=indices_array
    )
    self.assertIsInstance(
        correspondences, correspondences_module.CorrespondencesProtocol
    )
    self.assertEqual(correspondences.num_points, 3)

  def test_1d_vertex_indexing_unbatched_and_batched(self) -> None:
    vertex_positions = jnp.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
            [10.0, 11.0, 12.0],
        ],
        dtype=jnp.float32,
    )
    correspondences = correspondences_module.LandmarkCorrespondences.create(
        indices=jnp.array([3, 1, 4], dtype=jnp.int32)
    )

    unbatched_landmarks = correspondences.apply(vertex_positions)
    expected_unbatched = jnp.array(
        [
            [7.0, 8.0, 9.0],
            [1.0, 2.0, 3.0],
            [10.0, 11.0, 12.0],
        ],
        dtype=jnp.float32,
    )
    self.assertEqual(unbatched_landmarks.shape, (3, 3))
    np.testing.assert_allclose(unbatched_landmarks, expected_unbatched)

    batched_vertices = jnp.broadcast_to(vertex_positions, (2, 4, 5, 3))
    batched_landmarks = correspondences.apply(batched_vertices)
    self.assertEqual(batched_landmarks.shape, (2, 4, 3, 3))
    np.testing.assert_allclose(
        batched_landmarks,
        jnp.broadcast_to(expected_unbatched, (2, 4, 3, 3)),
    )

  def test_2d_barycentric_weighted_interpolation(self) -> None:
    vertex_positions = jnp.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 2.0],
        ],
        dtype=jnp.float32,
    )
    indices_2d = jnp.array(
        [
            [0, 1, 0],
            [1, 2, 3],
        ],
        dtype=jnp.int32,
    )
    weights_2d = jnp.array(
        [
            [0.25, 0.75, 0.0],
            [0.5, 0.3, 0.2],
        ],
        dtype=jnp.float32,
    )
    correspondences = correspondences_module.LandmarkCorrespondences.create(
        indices=indices_2d, weights=weights_2d
    )
    interpolated_landmarks = correspondences.apply(vertex_positions)
    expected_interpolated = jnp.array(
        [
            [1.5, 0.0, 0.0],
            [1.0, 0.6, 0.4],
        ],
        dtype=jnp.float32,
    )
    self.assertEqual(interpolated_landmarks.shape, (2, 3))
    np.testing.assert_allclose(
        interpolated_landmarks, expected_interpolated, rtol=1e-6
    )

    unweighted_correspondences = (
        correspondences_module.LandmarkCorrespondences.create(
            indices=indices_2d, weights=None
        )
    )
    mean_landmarks = unweighted_correspondences.apply(vertex_positions)
    expected_mean = jnp.array([
        (vertex_positions[0] + vertex_positions[1] + vertex_positions[0]) / 3.0,
        (vertex_positions[1] + vertex_positions[2] + vertex_positions[3]) / 3.0,
    ])
    np.testing.assert_allclose(mean_landmarks, expected_mean, rtol=1e-6)

    batched_vertices = jnp.broadcast_to(vertex_positions, (3, 4, 3))
    batched_interpolated = correspondences.apply(batched_vertices)
    self.assertEqual(batched_interpolated.shape, (3, 2, 3))
    np.testing.assert_allclose(
        batched_interpolated,
        jnp.broadcast_to(expected_interpolated, (3, 2, 3)),
        rtol=1e-6,
    )

  def test_from_file_parsing(self) -> None:
    file_content = "10 0.4 20 0.6\n30 0.1 40 0.9\n"
    temp_file = self.create_tempfile(content=file_content)

    correspondences = correspondences_module.LandmarkCorrespondences.from_file(
        temp_file.full_path
    )
    self.assertEqual(correspondences.num_points, 2)
    expected_indices = np.array([[10, 20], [30, 40]], dtype=np.int32)
    expected_weights = np.array([[0.4, 0.6], [0.1, 0.9]], dtype=np.float32)
    self.assertIsNotNone(correspondences.weights)
    assert correspondences.weights is not None
    np.testing.assert_allclose(correspondences.indices, expected_indices)
    np.testing.assert_allclose(correspondences.weights, expected_weights)

  def test_from_file_preserves_large_indices_and_rejects_invalid_files(
      self,
  ) -> None:
    large_index = (1 << 24) + 1
    temp_large = self.create_tempfile(content=f"{large_index} 0.5 2 0.5\n")
    correspondences = correspondences_module.LandmarkCorrespondences.from_file(
        temp_large.full_path
    )
    self.assertEqual(int(correspondences.indices[0, 0]), large_index)

    temp_empty = self.create_tempfile(content="")
    with self.assertRaises(ValueError):
      correspondences_module.LandmarkCorrespondences.from_file(
          temp_empty.full_path
      )

    temp_odd = self.create_tempfile(content="10 0.5 20\n")
    with self.assertRaises(ValueError):
      correspondences_module.LandmarkCorrespondences.from_file(
          temp_odd.full_path
      )

  def test_pytree_and_jit_compatibility(self) -> None:
    indices_array = jnp.array([[1, 2], [3, 4]], dtype=jnp.int32)
    weights_array = jnp.array([[0.5, 0.5], [0.2, 0.8]], dtype=jnp.float32)
    correspondences = correspondences_module.LandmarkCorrespondences.create(
        indices=indices_array, weights=weights_array
    )

    pytree_leaves, tree_definition = jax.tree_util.tree_flatten(correspondences)
    reconstructed_instance = jax.tree_util.tree_unflatten(
        tree_definition, pytree_leaves
    )
    np.testing.assert_allclose(
        reconstructed_instance.indices, correspondences.indices
    )
    self.assertIsNotNone(correspondences.weights)
    self.assertIsNotNone(reconstructed_instance.weights)
    assert correspondences.weights is not None
    assert reconstructed_instance.weights is not None
    np.testing.assert_allclose(
        reconstructed_instance.weights, correspondences.weights
    )

    doubled_weights = jax.tree_util.tree_map(
        lambda leaf_array: leaf_array * 2.0, correspondences
    )
    self.assertIsNotNone(doubled_weights.weights)
    assert doubled_weights.weights is not None
    np.testing.assert_allclose(doubled_weights.weights, weights_array * 2.0)

    vertex_positions = jnp.arange(18, dtype=jnp.float32).reshape(6, 3)

    @jax.jit
    def jitted_apply(
        correspondences_node: correspondences_module.LandmarkCorrespondences,
        mesh_vertices: jt.Float[jt.Array, "... V 3"],
    ) -> jt.Float[jt.Array, "... L 3"]:
      return correspondences_node.apply(mesh_vertices)

    eager_result = correspondences.apply(vertex_positions)
    jitted_result = jitted_apply(correspondences, vertex_positions)
    np.testing.assert_allclose(jitted_result, eager_result)

  def test_invalid_indices_ndim_and_weights_validation_raises(self) -> None:
    indices_3d = jnp.zeros((2, 3, 4), dtype=jnp.int32)
    with self.assertRaises(ValueError):
      correspondences_module.LandmarkCorrespondences.create(indices=indices_3d)

    corr_3d = correspondences_module.LandmarkCorrespondences(indices=indices_3d)
    with self.assertRaises(ValueError):
      corr_3d.apply(jnp.zeros((10, 3), dtype=jnp.float32))

    with self.assertRaises(ValueError):
      correspondences_module.LandmarkCorrespondences.create(
          indices=jnp.array([0, 1], dtype=jnp.int32),
          weights=jnp.array([0.5, 0.5], dtype=jnp.float32),
      )

    with self.assertRaises(ValueError):
      correspondences_module.LandmarkCorrespondences.create(
          indices=jnp.array([[0, 1], [2, 3]], dtype=jnp.int32),
          weights=jnp.array(
              [[0.5, 0.5, 0.0], [0.5, 0.5, 0.0]], dtype=jnp.float32
          ),
      )

  def test_from_gnm_head_sparse_68(self) -> None:
    correspondences = correspondences_module.LandmarkCorrespondences.from_gnm(
        gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68
    )
    self.assertEqual(correspondences.num_points, 68)
    self.assertEqual(correspondences.indices.shape, (68, 3))
    self.assertIsNotNone(correspondences.weights)
    assert correspondences.weights is not None
    self.assertEqual(correspondences.weights.shape, (68, 3))

    config = gnm_landmarks.load_landmarks(
        gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68
    )
    num_vertices = int(np.max(config.indices)) + 1
    key = jax.random.key(42)
    vertices = jax.random.normal(key, (num_vertices, 3))

    extracted_landmarks = correspondences.apply(vertices)
    self.assertEqual(extracted_landmarks.shape, (68, 3))

    expected_landmarks = jnp.sum(
        vertices[config.indices] * config.weights[..., jnp.newaxis], axis=-2
    )
    np.testing.assert_allclose(
        extracted_landmarks, expected_landmarks, atol=1e-6
    )


if __name__ == "__main__":
  absltest.main()
