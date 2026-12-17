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
from gnm.prediction.fitter import landmarks as landmarks_module
import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np


class LandmarksTest(parameterized.TestCase):

  def test_create_from_4d_points(self) -> None:
    points_4d = jnp.zeros((1, 1, 68, 2), dtype=jnp.float32)
    landmarks_instance = landmarks_module.Landmarks.create(points_4d)

    self.assertEqual(landmarks_instance.points.shape, (1, 1, 1, 68, 2))
    self.assertEqual(landmarks_instance.weights.shape, (1, 1, 1, 68))
    self.assertEqual(landmarks_instance.mask.shape, (1, 1, 1, 68))
    self.assertEqual(landmarks_instance.num_people, 1)
    self.assertEqual(landmarks_instance.num_frames, 1)
    self.assertEqual(landmarks_instance.num_views, 1)
    self.assertEqual(landmarks_instance.num_landmarks, 68)
    self.assertEqual(landmarks_instance.batch_shape, (1, 1, 1))
    np.testing.assert_allclose(
        landmarks_instance.weights, np.ones((1, 1, 1, 68))
    )
    self.assertTrue(np.all(landmarks_instance.mask))

  def test_create_from_5d_points(self) -> None:
    points_5d = jnp.zeros((2, 3, 4, 68, 2), dtype=jnp.float32)
    landmarks_instance = landmarks_module.Landmarks.create(points_5d)

    self.assertEqual(landmarks_instance.points.shape, (2, 3, 4, 68, 2))
    self.assertEqual(landmarks_instance.weights.shape, (2, 3, 4, 68))
    self.assertEqual(landmarks_instance.mask.shape, (2, 3, 4, 68))
    self.assertEqual(landmarks_instance.num_people, 2)
    self.assertEqual(landmarks_instance.num_frames, 3)
    self.assertEqual(landmarks_instance.num_views, 4)
    self.assertEqual(landmarks_instance.num_landmarks, 68)
    self.assertEqual(landmarks_instance.batch_shape, (2, 3, 4))
    np.testing.assert_allclose(
        landmarks_instance.weights, np.ones((2, 3, 4, 68))
    )
    self.assertTrue(np.all(landmarks_instance.mask))

  def test_create_with_mask_and_connectivity(self) -> None:
    points_4d = jnp.zeros((1, 1, 4, 2), dtype=jnp.float32)
    mask = jnp.array([True, False, True, False])
    edges = jnp.array([[0, 1], [2, 3]], dtype=jnp.int32)
    landmarks_instance = landmarks_module.Landmarks.create(
        points_4d, mask=mask, connectivity=edges
    )

    self.assertEqual(landmarks_instance.mask.shape, (1, 1, 1, 4))
    np.testing.assert_array_equal(
        landmarks_instance.mask[0, 0, 0], np.array([True, False, True, False])
    )
    np.testing.assert_allclose(
        landmarks_instance.weights[0, 0, 0], np.array([1.0, 0.0, 1.0, 0.0])
    )
    self.assertIsNotNone(landmarks_instance.connectivity)
    np.testing.assert_array_equal(landmarks_instance.connectivity, edges)

  def test_from_single_image(self) -> None:
    points_2d = jnp.zeros((68, 2), dtype=jnp.float32)
    landmarks_instance = landmarks_module.Landmarks.from_single_image(points_2d)

    self.assertEqual(landmarks_instance.points.shape, (1, 1, 1, 68, 2))
    self.assertEqual(landmarks_instance.weights.shape, (1, 1, 1, 68))
    self.assertEqual(landmarks_instance.mask.shape, (1, 1, 1, 68))
    self.assertEqual(landmarks_instance.num_people, 1)
    self.assertEqual(landmarks_instance.num_frames, 1)
    self.assertEqual(landmarks_instance.num_views, 1)
    self.assertEqual(landmarks_instance.batch_shape, (1, 1, 1))

  def test_from_same_person_images(self) -> None:
    points_3d = jnp.zeros((10, 68, 2), dtype=jnp.float32)
    landmarks_instance = landmarks_module.Landmarks.from_same_person_images(
        points_3d
    )

    self.assertEqual(landmarks_instance.points.shape, (1, 10, 1, 68, 2))
    self.assertEqual(landmarks_instance.weights.shape, (1, 10, 1, 68))
    self.assertEqual(landmarks_instance.mask.shape, (1, 10, 1, 68))
    self.assertEqual(landmarks_instance.num_people, 1)
    self.assertEqual(landmarks_instance.num_frames, 10)
    self.assertEqual(landmarks_instance.num_views, 1)
    self.assertEqual(landmarks_instance.batch_shape, (1, 10, 1))

  def test_from_video(self) -> None:
    points_3d = jnp.zeros((8, 68, 2), dtype=jnp.float32)
    weights_2d = jnp.full((8, 68), 0.75, dtype=jnp.float32)
    mask_2d = jnp.ones((8, 68), dtype=jnp.bool_)
    correspondences = correspondences_module.LandmarkCorrespondences.create(
        indices=jnp.arange(68, dtype=jnp.int32)
    )
    connectivity = jnp.array([[0, 1], [1, 2]], dtype=jnp.int32)

    landmarks_instance = landmarks_module.Landmarks.from_video(
        points=points_3d,
        correspondences=correspondences,
        weights=weights_2d,
        mask=mask_2d,
        connectivity=connectivity,
    )

    self.assertEqual(landmarks_instance.points.shape, (1, 8, 1, 68, 2))
    self.assertEqual(landmarks_instance.weights.shape, (1, 8, 1, 68))
    self.assertEqual(landmarks_instance.mask.shape, (1, 8, 1, 68))
    self.assertIs(landmarks_instance.correspondences, correspondences)
    assert landmarks_instance.connectivity is not None
    self.assertEqual(landmarks_instance.connectivity.shape, (2, 2))
    self.assertEqual(landmarks_instance.num_people, 1)
    self.assertEqual(landmarks_instance.num_frames, 8)
    self.assertEqual(landmarks_instance.num_views, 1)
    self.assertEqual(landmarks_instance.batch_shape, (1, 8, 1))

    with self.assertRaises(ValueError):
      landmarks_module.Landmarks.from_video(
          jnp.zeros((68, 2), dtype=jnp.float32)
      )

  def test_with_correspondences(self) -> None:
    correspondences = correspondences_module.LandmarkCorrespondences.create(
        indices=jnp.arange(68, dtype=jnp.int32)
    )
    points_4d = jnp.zeros((1, 1, 68, 2), dtype=jnp.float32)
    landmarks_instance = landmarks_module.Landmarks.create(
        points=points_4d,
        correspondences=correspondences,
    )
    self.assertIs(landmarks_instance.correspondences, correspondences)

    mismatched_corr = correspondences_module.LandmarkCorrespondences.create(
        indices=jnp.arange(50, dtype=jnp.int32)
    )
    with self.assertRaises(ValueError):
      landmarks_module.Landmarks.create(
          points=points_4d,
          correspondences=mismatched_corr,
      )

  def test_weights_broadcasting(self) -> None:
    points_4d = jnp.zeros((2, 5, 68, 2), dtype=jnp.float32)
    weights_1d = jnp.arange(68, dtype=jnp.float32) + 1.0
    landmarks_instance = landmarks_module.Landmarks.create(
        points_4d, weights=weights_1d
    )

    self.assertEqual(landmarks_instance.weights.shape, (2, 5, 1, 68))
    np.testing.assert_allclose(
        landmarks_instance.weights[0, 0, 0], np.arange(68) + 1.0
    )
    np.testing.assert_allclose(
        landmarks_instance.weights[1, 4, 0], np.arange(68) + 1.0
    )

    incompatible_weights = jnp.zeros((3, 68), dtype=jnp.float32)
    with self.assertRaises(ValueError):
      landmarks_module.Landmarks.create(points_4d, weights=incompatible_weights)

  def test_single_landmark_multiview_canonical_weights_not_squeezed(
      self,
  ) -> None:
    points_5d = jnp.zeros((2, 3, 4, 1, 2), dtype=jnp.float32)
    weights_4d = jnp.arange(2 * 3 * 4, dtype=jnp.float32).reshape(2, 3, 4, 1)
    weights_4d = weights_4d + 1.0
    landmarks_instance = landmarks_module.Landmarks.create(
        points_5d, weights=weights_4d
    )
    self.assertEqual(landmarks_instance.weights.shape, (2, 3, 4, 1))
    np.testing.assert_allclose(landmarks_instance.weights, weights_4d)

  def test_broadcastable_4d_weights_and_5d_3d_right_aligned(
      self,
  ) -> None:
    # (P, F, U, 1) weights broadcast across L without squeezing.
    points_mv = jnp.zeros((2, 3, 4, 5, 2), dtype=jnp.float32)
    per_view_weights = (
        jnp.arange(2 * 3 * 4, dtype=jnp.float32).reshape(2, 3, 4, 1) + 1.0
    )
    lm_mv = landmarks_module.Landmarks.create(
        points_mv, weights=per_view_weights
    )
    self.assertEqual(lm_mv.weights.shape, (2, 3, 4, 5))
    np.testing.assert_allclose(
        lm_mv.weights, jnp.broadcast_to(per_view_weights, (2, 3, 4, 5))
    )

    # (P, 1, 1, 1) weights stay aligned on axis 0 (person), not shifted to F.
    per_person_weights = jnp.array([[[[1.0]]], [[[2.0]]]], dtype=jnp.float32)
    lm_person = landmarks_module.Landmarks.create(
        jnp.zeros((2, 2, 1, 5, 2), dtype=jnp.float32),
        weights=per_person_weights,
    )
    np.testing.assert_allclose(lm_person.weights[0], np.ones((2, 1, 5)))
    np.testing.assert_allclose(lm_person.weights[1], np.full((2, 1, 5), 2.0))

    # 5D (P=2, F=3, U=1, L=5, 2) with 3D (F=3, U=1, L=5) weights/mask must
    # right-align across P rather than shifting to (3, 1, 1, 5).
    points_5d = jnp.zeros((2, 3, 1, 5, 2), dtype=jnp.float32)
    frame_weights = jnp.arange(3 * 5, dtype=jnp.float32).reshape(3, 1, 5) + 1.0
    frame_mask = jnp.ones((3, 1, 5), dtype=jnp.bool_)
    lm_right_aligned = landmarks_module.Landmarks.create(
        points_5d, weights=frame_weights, mask=frame_mask
    )
    self.assertEqual(lm_right_aligned.weights.shape, (2, 3, 1, 5))
    np.testing.assert_allclose(lm_right_aligned.weights[0], frame_weights)
    np.testing.assert_allclose(lm_right_aligned.weights[1], frame_weights)

  def test_invalid_points_shape(self) -> None:
    with self.assertRaises(ValueError):
      landmarks_module.Landmarks.create(jnp.zeros((68, 2), dtype=jnp.float32))

    with self.assertRaises(ValueError):
      landmarks_module.Landmarks.create(
          jnp.zeros((1, 1, 68, 3), dtype=jnp.float32)
      )

  def test_pytree_operations(self) -> None:
    points_4d = jnp.ones((1, 1, 10, 2), dtype=jnp.float32)
    correspondences = correspondences_module.LandmarkCorrespondences.create(
        indices=jnp.arange(10, dtype=jnp.int32)
    )
    edges = jnp.array([[0, 1], [1, 2]], dtype=jnp.int32)
    landmarks_instance = landmarks_module.Landmarks.create(
        points_4d, correspondences=correspondences, connectivity=edges
    )

    scaled_landmarks = jax.tree.map(
        lambda leaf_array: leaf_array * 3.0, landmarks_instance
    )
    np.testing.assert_allclose(
        scaled_landmarks.points, np.ones((1, 1, 1, 10, 2)) * 3.0
    )
    np.testing.assert_allclose(
        scaled_landmarks.weights, np.ones((1, 1, 1, 10)) * 3.0
    )
    self.assertIsNotNone(scaled_landmarks.correspondences)
    np.testing.assert_allclose(
        scaled_landmarks.correspondences.indices,
        jnp.arange(10, dtype=jnp.int32) * 3,
    )
    self.assertIsNotNone(scaled_landmarks.connectivity)
    np.testing.assert_allclose(scaled_landmarks.connectivity, edges * 3)

  def test_rank_preserving_getitem_slicing(self) -> None:
    points_5d = jnp.arange(2 * 3 * 4 * 5 * 2, dtype=jnp.float32).reshape(
        (2, 3, 4, 5, 2)
    )
    correspondences = correspondences_module.LandmarkCorrespondences.create(
        indices=jnp.arange(5, dtype=jnp.int32)
    )
    landmarks_instance = landmarks_module.Landmarks.create(
        points=points_5d,
        correspondences=correspondences,
    )

    sliced = landmarks_instance[0, 1, 2]
    self.assertEqual(sliced.points.shape, (1, 1, 1, 5, 2))
    self.assertEqual(sliced.weights.shape, (1, 1, 1, 5))
    self.assertEqual(sliced.mask.shape, (1, 1, 1, 5))
    self.assertEqual(sliced.batch_shape, (1, 1, 1))
    np.testing.assert_allclose(sliced.points[0, 0, 0], points_5d[0, 1, 2])
    self.assertIs(sliced.correspondences, correspondences)

    sliced_range = landmarks_instance[:1, 1:3, :2]
    self.assertEqual(sliced_range.points.shape, (1, 2, 2, 5, 2))
    self.assertEqual(sliced_range.weights.shape, (1, 2, 2, 5))
    self.assertEqual(sliced_range.mask.shape, (1, 2, 2, 5))
    self.assertEqual(sliced_range.batch_shape, (1, 2, 2))

  def test_jit_equality_and_unsliced_preservation(self) -> None:
    correspondences = correspondences_module.LandmarkCorrespondences.create(
        indices=jnp.arange(10, dtype=jnp.int32)
    )
    edges = jnp.array([[0, 1], [1, 2]], dtype=jnp.int32)
    landmarks_a = landmarks_module.Landmarks.create(
        jnp.zeros((1, 1, 10, 2), dtype=jnp.float32),
        correspondences=correspondences,
        connectivity=edges,
    )
    landmarks_b = landmarks_a.replace()

    @jax.jit
    def jit_sum(
        landmarks_input: landmarks_module.Landmarks,
    ) -> jt.Float[jt.Array, ""]:
      return jnp.sum(landmarks_input.points)

    self.assertEqual(jit_sum(landmarks_a), 0.0)
    self.assertEqual(
        jax.tree.structure(landmarks_a), jax.tree.structure(landmarks_b)
    )
    for leaf_a, leaf_b in zip(
        jax.tree.leaves(landmarks_a), jax.tree.leaves(landmarks_b), strict=True
    ):
      np.testing.assert_array_equal(leaf_a, leaf_b)

    sliced = landmarks_a[0, 0, 0]
    self.assertEqual(sliced.batch_shape, (1, 1, 1))
    self.assertIs(sliced.correspondences, correspondences)
    self.assertIs(sliced.connectivity, edges)

  def test_scalar_weights_broadcast(self) -> None:
    landmarks_obj = landmarks_module.Landmarks.create(
        jnp.zeros((2, 3, 1, 10, 2), dtype=jnp.float32),
        weights=0.5,
    )
    self.assertEqual(landmarks_obj.weights.shape, (2, 3, 1, 10))
    np.testing.assert_allclose(landmarks_obj.weights, 0.5)


if __name__ == "__main__":
  absltest.main()
