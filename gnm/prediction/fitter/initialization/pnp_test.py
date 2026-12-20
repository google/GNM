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

from typing import cast
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import cv2
from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import test_fixtures
from gnm.prediction.fitter.initialization import pnp
from gnm.shape import gnm_common
from gnm.shape import gnm_numpy
import jax.numpy as jnp
import numpy as np


class MockGNMModel:

  def __init__(self, template_vertices: np.ndarray) -> None:
    self.template_vertices = template_vertices
    self.num_joints = 4
    self.identity_dim = 10
    self.expression_dim = 10

  def __call__(
      self,
      identity: np.ndarray | None = None,
      expression: np.ndarray | None = None,
      rotations: np.ndarray | None = None,
      translation: np.ndarray | None = None,
  ) -> np.ndarray:
    del identity, expression, rotations
    if translation is not None:
      trans_np = np.asarray(translation, dtype=np.float32)
      return np.asarray(
          self.template_vertices + trans_np[..., np.newaxis, :],
          dtype=np.float32,
      )
    return np.asarray(self.template_vertices, dtype=np.float32)


class PnPTest(parameterized.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.camera = camera_module.Camera.create(
        orientation=jnp.eye(3),
        position=jnp.array([0.0, 0.0, 0.0]),
        focal_length=jnp.array(500.0),
        principal_point=jnp.array([256.0, 256.0]),
        image_size=(512, 512),
    )

  def test_extrinsics_from_pnp_single_frame(self) -> None:
    points_3d = np.array(
        [
            [-0.1, -0.1, 1.0],
            [0.1, -0.1, 1.0],
            [0.0, 0.1, 1.0],
            [-0.05, 0.0, 1.2],
            [0.05, 0.0, 1.2],
            [0.0, -0.05, 0.9],
        ],
        dtype=np.float64,
    )

    true_rotation_vector = jnp.array([0.05, -0.1, 0.02], dtype=jnp.float64)
    true_rotation_matrix = np.array(
        gnm_common.axis_angle_to_rotation_matrix(true_rotation_vector)
    )
    true_translation_vector = np.array([0.02, -0.03, 0.1], dtype=np.float64)

    points_camera = (
        true_rotation_matrix @ points_3d.T
    ).T + true_translation_vector

    focal_x = 500.0
    focal_y = 500.0
    center_x = 256.0
    center_y = 256.0
    pixel_x = focal_x * (points_camera[:, 0] / points_camera[:, 2]) + center_x
    pixel_y = focal_y * (points_camera[:, 1] / points_camera[:, 2]) + center_y
    points_2d = np.stack([pixel_x, pixel_y], axis=-1)
    weights = np.ones(len(points_2d), dtype=np.float64)

    result_camera = pnp.extrinsics_from_pnp_single_frame(
        landmarks_2d=points_2d,
        weights=weights,
        landmarks_3d=points_3d,
        camera=self.camera,
    )
    self.assertTrue(result_camera.success)
    np.testing.assert_allclose(
        result_camera.rotation, true_rotation_matrix, atol=1e-3
    )
    np.testing.assert_allclose(
        result_camera.translation, true_translation_vector, atol=1e-3
    )

  def test_extrinsics_from_pnp_single_frame_respects_mask(self) -> None:
    points_3d = np.array(
        [
            [-0.1, -0.1, 1.0],
            [0.1, -0.1, 1.0],
            [0.0, 0.1, 1.0],
            [-0.05, 0.0, 1.2],
            [0.05, 0.0, 1.2],
            [0.0, -0.05, 0.9],
        ],
        dtype=np.float64,
    )
    points_2d = np.full((6, 2), 256.0, dtype=np.float64)
    weights = np.ones(6, dtype=np.float64)
    mask_insufficient = np.array(
        [True, True, False, False, False, False], dtype=bool
    )
    result = pnp.extrinsics_from_pnp_single_frame(
        landmarks_2d=points_2d,
        weights=weights,
        landmarks_3d=points_3d,
        camera=self.camera,
        mask=mask_insufficient,
    )
    self.assertFalse(result.success)

  def test_extrinsics_from_pnp_single_frame_success_implies_valid_pose(
      self,
  ) -> None:
    # Four noisy landmarks for which the solver can return success together
    # with a non-finite translation.
    points_3d = np.array(
        [
            [-0.05535668507218361, 0.34361833333969116, 0.09031734615564346],
            [-0.052923183888196945, 0.3357303738594055, 0.09661917388439178],
            [-0.05171623080968857, 0.3321656882762909, 0.09938167035579681],
            [-0.05534723401069641, 0.32443147897720337, 0.09695988148450851],
        ],
        dtype=np.float64,
    )
    points_2d = np.array(
        [
            [125.82193459462765, 341.92763190914366],
            [159.24242138596964, 359.61871251644715],
            [117.37754937212621, 361.83572240578627],
            [137.47423831799256, 362.78438069341775],
        ],
        dtype=np.float64,
    )
    camera = camera_module.Camera.create(
        orientation=jnp.eye(3),
        position=jnp.array([0.0, 0.0, 0.0]),
        focal_length=jnp.array(640.0),
        principal_point=jnp.array([320.0, 240.0]),
        image_size=(640, 480),
    )

    result = pnp.extrinsics_from_pnp_single_frame(
        landmarks_2d=points_2d,
        weights=np.ones(len(points_2d), dtype=np.float64),
        landmarks_3d=points_3d,
        camera=camera,
    )
    self.assertTrue(np.all(np.isfinite(result.rotation)))
    self.assertTrue(np.all(np.isfinite(result.translation)))
    if result.success:
      depths = points_3d @ result.rotation[2] + result.translation[2]
      self.assertTrue(np.all(depths > 0.0))

  @parameterized.product(
      use_ransac=(True, False),
      solver_pose=(
          ((0.0, 0.0, 0.0), (np.nan, np.nan, np.nan)),
          ((np.nan, np.nan, np.nan), (0.0, 0.0, 1.0)),
          ((0.0, 0.0, 0.0), (0.0, 0.0, -2.0)),
      ),
  )
  def test_extrinsics_from_pnp_single_frame_rejects_invalid_solver_pose(
      self,
      use_ransac: bool,
      solver_pose: tuple[tuple[float, ...], tuple[float, ...]],
  ) -> None:
    points_3d = np.array(
        [
            [-0.1, -0.1, 1.0],
            [0.1, -0.1, 1.0],
            [0.0, 0.1, 1.0],
            [-0.05, 0.0, 1.2],
            [0.05, 0.0, 1.2],
            [0.0, -0.05, 0.9],
        ],
        dtype=np.float64,
    )
    points_2d = np.full((6, 2), 256.0, dtype=np.float64)
    rotation_vector, translation_vector = (
        np.array(values, dtype=np.float64).reshape(3, 1)
        for values in solver_pose
    )

    # The solver returns success for a pose that is non-finite or that places
    # the landmarks behind the camera.
    with (
        mock.patch.object(
            cv2,
            "solvePnPRansac",
            return_value=(True, rotation_vector, translation_vector, None),
        ),
        mock.patch.object(
            cv2,
            "solvePnP",
            return_value=(True, rotation_vector, translation_vector),
        ),
    ):
      result = pnp.extrinsics_from_pnp_single_frame(
          landmarks_2d=points_2d,
          weights=np.ones(len(points_2d), dtype=np.float64),
          landmarks_3d=points_3d,
          camera=self.camera,
          solve_params=pnp.SolvePnPParams(use_ransac=use_ransac),
      )
    self.assertFalse(result.success)
    np.testing.assert_array_equal(result.rotation, np.eye(3))
    np.testing.assert_array_equal(result.translation, np.zeros(3))

  def test_solve_pnp_params(self) -> None:
    default_params = pnp.SolvePnPParams()
    self.assertTrue(default_params.use_ransac)
    self.assertEqual(default_params.iterations_count, 100)
    self.assertAlmostEqual(default_params.reprojection_error, 8.0)
    self.assertAlmostEqual(default_params.confidence, 0.99)

    custom_params = pnp.SolvePnPParams(
        use_ransac=False,
        iterations_count=50,
        reprojection_error=4.0,
        confidence=0.95,
    )
    self.assertFalse(custom_params.use_ransac)
    self.assertEqual(custom_params.iterations_count, 50)
    self.assertAlmostEqual(custom_params.reprojection_error, 4.0)
    self.assertAlmostEqual(custom_params.confidence, 0.95)

  def test_pnp_result(self) -> None:
    rotations = np.eye(3)[np.newaxis, ...]
    translations = np.zeros((1, 3))
    valid_mask = np.array([True])
    result = pnp.PnPResult(
        rotations=rotations,
        translations=translations,
        valid_mask=valid_mask,
    )
    np.testing.assert_array_equal(result.rotations, rotations)
    np.testing.assert_array_equal(result.translations, translations)
    np.testing.assert_array_equal(result.valid_mask, valid_mask)

  def test_iter_posed_landmarks_3d_include_pose_and_chunking(self) -> None:
    points_3d = np.array(
        [
            [-0.1, -0.1, 1.0],
            [0.1, -0.1, 1.0],
            [0.0, 0.1, 1.0],
            [-0.05, 0.0, 1.2],
            [0.05, 0.0, 1.2],
            [0.0, -0.05, 0.9],
        ],
        dtype=np.float64,
    )
    gnm_model = MockGNMModel(template_vertices=points_3d)
    gnm_params = param_module.GNMParameters.default(
        cast(gnm_numpy.GNM, gnm_model), num_people=2, num_frames=2
    )
    offset = jnp.array([0.1, 0.2, 0.3])
    gnm_params = gnm_params.replace(
        translation=gnm_params.translation.replace(
            value=jnp.broadcast_to(offset, gnm_params.translation.value.shape)
        )
    )
    correspondences = test_fixtures.MockCorrespondences(
        num_landmarks=None, reported_num_points=6
    )

    chunks_posed = list(
        pnp.iter_posed_landmarks_3d(
            gnm_np=cast(gnm_numpy.GNM, gnm_model),
            gnm_params=gnm_params,
            correspondences=correspondences,
            include_pose=True,
            batch_size=2,
        )
    )
    self.assertLen(chunks_posed, 2)
    self.assertEqual(chunks_posed[0][0], 0)
    self.assertEqual(chunks_posed[0][1], 2)
    self.assertEqual(chunks_posed[1][0], 2)
    self.assertEqual(chunks_posed[1][1], 4)
    np.testing.assert_allclose(
        chunks_posed[0][2][0], points_3d + np.array([0.1, 0.2, 0.3]), atol=1e-5
    )

    chunks_neutral = list(
        pnp.iter_posed_landmarks_3d(
            gnm_np=cast(gnm_numpy.GNM, gnm_model),
            gnm_params=gnm_params,
            correspondences=correspondences,
            include_pose=False,
            batch_size=4,
        )
    )
    self.assertLen(chunks_neutral, 1)
    np.testing.assert_allclose(chunks_neutral[0][2][0], points_3d, atol=1e-5)

  def test_iter_posed_landmarks_3d_invalid_batch_size_raises(self) -> None:
    points_3d = np.zeros((6, 3), dtype=np.float64)
    gnm_model = MockGNMModel(template_vertices=points_3d)
    gnm_params = param_module.GNMParameters.default(
        cast(gnm_numpy.GNM, gnm_model), num_people=1, num_frames=1
    )
    correspondences = test_fixtures.MockCorrespondences(
        num_landmarks=None, reported_num_points=6
    )
    with self.assertRaisesRegex(ValueError, "batch_size must be a positive"):
      list(
          pnp.iter_posed_landmarks_3d(
              gnm_np=cast(gnm_numpy.GNM, gnm_model),
              gnm_params=gnm_params,
              correspondences=correspondences,
              batch_size=0,
          )
      )
    with self.assertRaisesRegex(ValueError, "batch_size must be a positive"):
      list(
          pnp.iter_posed_landmarks_3d(
              gnm_np=cast(gnm_numpy.GNM, gnm_model),
              gnm_params=gnm_params,
              correspondences=correspondences,
              batch_size=-1,
          )
      )

  def test_skew_camera_pnp_accuracy(self) -> None:
    points_3d = np.array(
        [
            [-0.1, -0.1, 1.0],
            [0.1, -0.1, 1.0],
            [0.0, 0.1, 1.0],
            [-0.05, 0.0, 1.2],
            [0.05, 0.0, 1.2],
            [0.0, -0.05, 0.9],
            [0.08, 0.08, 1.1],
            [-0.08, 0.08, 1.1],
        ],
        dtype=np.float64,
    )
    true_rotation_vector = jnp.array([0.05, -0.08, 0.02], dtype=jnp.float64)
    true_rotation_matrix = np.array(
        gnm_common.axis_angle_to_rotation_matrix(true_rotation_vector)
    )
    true_translation_vector = np.array([0.02, -0.03, 0.1], dtype=np.float64)

    points_camera = (
        true_rotation_matrix @ points_3d.T
    ).T + true_translation_vector

    camera_with_skew = camera_module.Camera.create(
        orientation=jnp.eye(3),
        position=jnp.zeros(3),
        focal_length=jnp.array(500.0),
        principal_point=jnp.array([256.0, 256.0]),
        image_size=(512, 512),
        skew=15.0,
    )

    points_2d = np.asarray(camera_with_skew.project(points_camera))
    weights = np.ones(len(points_2d), dtype=np.float64)

    result = pnp.extrinsics_from_pnp_single_frame(
        landmarks_2d=points_2d,
        weights=weights,
        landmarks_3d=points_3d,
        camera=camera_with_skew,
    )
    self.assertTrue(result.success)
    np.testing.assert_allclose(result.rotation, true_rotation_matrix, atol=1e-3)
    np.testing.assert_allclose(
        result.translation, true_translation_vector, atol=1e-3
    )

  def test_reduce_camera_rotations(self) -> None:
    rot1 = np.eye(3)
    rot2 = np.array([
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    rot3 = np.array([
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    rotations = np.stack([rot2, rot3], axis=0)

    mean_rot = pnp.reduce_camera_rotations(rotations, axes=0, keepdims=True)
    self.assertEqual(mean_rot.shape, (1, 3, 3))
    np.testing.assert_allclose(mean_rot[0], rot1, atol=1e-5)

    mean_rot_squeezed = pnp.reduce_camera_rotations(
        rotations, axes=0, keepdims=False
    )
    self.assertEqual(mean_rot_squeezed.shape, (3, 3))
    np.testing.assert_allclose(mean_rot_squeezed, rot1, atol=1e-5)

    weights = np.array([1.0, 0.0])
    weighted_mean = pnp.reduce_camera_rotations(
        rotations, axes=0, weights=weights, keepdims=False
    )
    np.testing.assert_allclose(weighted_mean, rot2, atol=1e-5)

    zero_weights = np.array([0.0, -1.0])
    fallback_mean = pnp.reduce_camera_rotations(
        rotations, axes=0, weights=zero_weights, keepdims=False
    )
    np.testing.assert_allclose(fallback_mean, np.eye(3), atol=1e-5)

  def test_interpolate_and_smooth_trajectories(self) -> None:
    num_people = 1
    num_frames = 5
    num_views = 1

    rotations = np.zeros((num_people, num_frames, num_views, 3, 3))
    translations = np.zeros((num_people, num_frames, num_views, 3))
    valid_mask = np.array([[[False], [True], [False], [True], [False]]])

    rot_f1 = np.eye(3)
    rot_f3 = np.array([
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    trans_f1 = np.array([0.0, 0.0, 1.0])
    trans_f3 = np.array([0.4, 0.0, 1.0])

    rotations[0, 1, 0] = rot_f1
    rotations[0, 3, 0] = rot_f3
    translations[0, 1, 0] = trans_f1
    translations[0, 3, 0] = trans_f3

    interpolated_rotations, interpolated_translations = (
        pnp.interpolate_and_smooth_trajectories(
            rotations, translations, valid_mask, smoothing_window=1
        )
    )
    self.assertEqual(interpolated_rotations.shape, (1, 5, 1, 3, 3))
    self.assertEqual(interpolated_translations.shape, (1, 5, 1, 3))

    np.testing.assert_allclose(
        interpolated_rotations[0, 0, 0], rot_f1, atol=1e-5
    )
    np.testing.assert_allclose(
        interpolated_translations[0, 0, 0], trans_f1, atol=1e-5
    )

    mid_rot = np.array([
        [np.cos(np.pi / 4), -np.sin(np.pi / 4), 0.0],
        [np.sin(np.pi / 4), np.cos(np.pi / 4), 0.0],
        [0.0, 0.0, 1.0],
    ])
    np.testing.assert_allclose(
        interpolated_rotations[0, 2, 0], mid_rot, atol=1e-5
    )
    np.testing.assert_allclose(
        interpolated_translations[0, 2, 0], [0.2, 0.0, 1.0], atol=1e-5
    )

    np.testing.assert_allclose(
        interpolated_rotations[0, 4, 0], rot_f3, atol=1e-5
    )
    np.testing.assert_allclose(
        interpolated_translations[0, 4, 0], trans_f3, atol=1e-5
    )

    all_invalid = np.zeros((1, 5, 1), dtype=bool)
    fallback_rotations, fallback_translations = (
        pnp.interpolate_and_smooth_trajectories(
            rotations, translations, all_invalid, smoothing_window=1
        )
    )
    for frame_index in range(5):
      np.testing.assert_allclose(
          fallback_rotations[0, frame_index, 0], np.eye(3), atol=1e-5
      )
      np.testing.assert_allclose(
          fallback_translations[0, frame_index, 0], np.zeros(3), atol=1e-5
      )

    smoothed_rotations, smoothed_translations = (
        pnp.interpolate_and_smooth_trajectories(
            rotations, translations, valid_mask, smoothing_window=3
        )
    )
    self.assertEqual(smoothed_rotations.shape, (1, 5, 1, 3, 3))
    self.assertEqual(smoothed_translations.shape, (1, 5, 1, 3))

    with self.assertRaisesRegex(ValueError, "smoothing_window must be >= 1"):
      pnp.interpolate_and_smooth_trajectories(
          rotations, translations, valid_mask, smoothing_window=0
      )

  def test_reduce_camera_rotations_axis_bounds_and_empty_axes(self) -> None:
    rotations_f32 = np.broadcast_to(
        np.eye(3, dtype=np.float32), (2, 3, 3, 3)
    ).copy()
    unchanged = pnp.reduce_camera_rotations(rotations_f32, axes=())
    self.assertEqual(unchanged.dtype, np.float32)
    np.testing.assert_allclose(unchanged, rotations_f32)

    with self.assertRaises(ValueError):
      pnp.reduce_camera_rotations(np.eye(3, dtype=np.float32), axes=0)
    with self.assertRaises(ValueError):
      pnp.reduce_camera_rotations(rotations_f32, axes=2)
    with self.assertRaises(ValueError):
      pnp.reduce_camera_rotations(rotations_f32, axes=-3)


if __name__ == "__main__":
  absltest.main()
