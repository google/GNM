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

import dataclasses
from typing import cast

from absl.testing import absltest
from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import landmarks as landmarks_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.processors import pnp_initializer
from gnm.shape import gnm_common
from gnm.shape import gnm_numpy
import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np


class SyntheticGNMModel:
  """Synthetic GNM model returning transformed 3D vertices."""

  def __init__(self, template_vertices: jt.Float[np.ndarray, "V 3"]) -> None:
    self.template_vertices = template_vertices
    self.identity_dim: int = 10
    self.expression_dim: int = 10
    self.num_joints: int = 4

  def joint_positions_bind_pose(
      self, identity: jt.Float[np.ndarray, "... D"]
  ) -> jt.Float[np.ndarray, "... J 3"]:
    batch_shape = identity.shape[:-1]
    return np.zeros((*batch_shape, self.num_joints, 3), dtype=np.float32)

  def __call__(
      self,
      identity: jt.Float[jt.ArrayLike, "... D"] | None = None,
      expression: jt.Float[jt.ArrayLike, "... E"] | None = None,
      rotations: jt.Float[jt.ArrayLike, "... J 3"] | None = None,
      translation: jt.Float[jt.ArrayLike, "... 3"] | None = None,
  ) -> jt.Float[jt.Array, "V 3"]:
    del identity, expression, rotations, translation
    return jnp.asarray(self.template_vertices, dtype=jnp.float32)


class IdentityCorrespondences:
  """Identity correspondence mapping that passes through 3D vertices."""

  def apply(
      self,
      vertices: jt.Float[jt.Array, "... V 3"],
      batch_dims: int = 0,
  ) -> jt.Float[jt.Array, "... V 3"]:
    del batch_dims
    return vertices

  @property
  def num_points(self) -> int:
    return 6


class MockGNMModelWithPivot:
  """Mock GNM model with bind-pose root joint pivot offset."""

  def __init__(
      self,
      template_vertices: jt.Float[np.ndarray, "V 3"],
      root_joint_bind_pose: jt.Float[np.ndarray, "3"],
  ) -> None:
    self.template_vertices = template_vertices
    self.root_joint_bind_pose = root_joint_bind_pose
    self.identity_dim: int = 10
    self.expression_dim: int = 10
    self.num_joints: int = 4

  def joint_positions_bind_pose(
      self, identity: jt.Float[np.ndarray, "... D"]
  ) -> jt.Float[np.ndarray, "... J 3"]:
    _ = identity.strides
    batch_shape = identity.shape[:-1]
    root_joint = np.asarray(self.root_joint_bind_pose, dtype=np.float32)
    broadcast_root = np.broadcast_to(root_joint, (*batch_shape, 1, 3))
    remaining_joints = np.zeros((*batch_shape, 3, 3), dtype=np.float32)
    return np.concatenate([broadcast_root, remaining_joints], axis=-2)

  def forward(
      self,
      identity: (
          param_module.GNMParameters | jt.Float[jt.ArrayLike, "... D"] | None
      ) = None,
      expression: jt.Float[jt.ArrayLike, "... E"] | None = None,
      rotations: jt.Float[jt.ArrayLike, "... J 3"] | None = None,
      translation: jt.Float[jt.ArrayLike, "... 3"] | None = None,
  ) -> jt.Float[jt.Array, "... V 3"]:
    del expression
    if isinstance(identity, param_module.GNMParameters):
      rotations = identity.rotations.value
      translation = identity.translation.value

    if rotations is None:
      rotations = jnp.zeros((1, 1, 1, 4, 3), dtype=jnp.float32)
    if translation is None:
      translation = jnp.zeros((1, 1, 1, 3), dtype=jnp.float32)

    rotations_array = jnp.asarray(rotations, dtype=jnp.float32)
    translation_array = jnp.asarray(translation, dtype=jnp.float32)
    root_rotation = rotations_array[..., 0, :]
    root_rotation_matrix = gnm_common.axis_angle_to_rotation_matrix(
        root_rotation
    )
    template_vertices = jnp.asarray(self.template_vertices, dtype=jnp.float32)
    root_joint = jnp.asarray(self.root_joint_bind_pose, dtype=jnp.float32)

    centered_vertices = template_vertices - root_joint
    rotated_vertices = jnp.matmul(
        centered_vertices, jnp.swapaxes(root_rotation_matrix, -1, -2)
    )
    posed_vertices = (
        rotated_vertices + root_joint + translation_array[..., jnp.newaxis, :]
    )
    return posed_vertices

  def __call__(
      self,
      identity: (
          param_module.GNMParameters | jt.Float[jt.ArrayLike, "... D"] | None
      ) = None,
      expression: jt.Float[jt.ArrayLike, "... E"] | None = None,
      rotations: jt.Float[jt.ArrayLike, "... J 3"] | None = None,
      translation: jt.Float[jt.ArrayLike, "... 3"] | None = None,
  ) -> jt.Float[jt.Array, "... V 3"]:
    return self.forward(
        identity=identity,
        expression=expression,
        rotations=rotations,
        translation=translation,
    )


class PnPInitializerTest(absltest.TestCase):

  def setUp(self) -> None:
    super().setUp()
    # 6 non-coplanar 3D points in object coordinates
    self.template_vertices = np.array(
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
    self.gnm_np: gnm_numpy.GNM = cast(
        gnm_numpy.GNM, SyntheticGNMModel(self.template_vertices)
    )
    self.correspondences = IdentityCorrespondences()

    # Camera with non-zero world position
    self.camera_position = jnp.array([0.0, 0.0, -1.0], dtype=jnp.float32)
    self.camera_rotation = jnp.zeros((3,), dtype=jnp.float32)
    self.camera = camera_module.Camera.create(
        rotation=self.camera_rotation,
        position=self.camera_position,
        focal_length=jnp.array(500.0),
        principal_point=jnp.array([256.0, 256.0]),
        image_size=(512, 512),
    )

  def test_gnm_pnp_initializer_recovers_world_pose_with_offset_camera(
      self,
  ) -> None:
    ground_truth_rotation = np.array([0.05, -0.1, 0.02], dtype=np.float64)
    ground_truth_translation = np.array([0.02, -0.03, 0.1], dtype=np.float64)

    observations, initial_parameters = self._generate_synthetic_data(
        ground_truth_rotation=ground_truth_rotation,
        ground_truth_translation=ground_truth_translation,
        camera=self.camera,
    )

    initializer = pnp_initializer.GNMPnPInitializer(
        gnm_np=self.gnm_np,
        initialize_translations=True,
        initialize_rotations=True,
    )

    returned_observations, updated_parameters = initializer.process(
        collection=observations,
        parameters=initial_parameters,
    )

    self.assertIs(returned_observations, observations)

    updated_gnm = pending.require(updated_parameters.gnm, "gnm")
    recovered_translation = np.array(updated_gnm.translation.value[0, 0, 0])
    np.testing.assert_allclose(
        recovered_translation, ground_truth_translation, atol=1e-3
    )

    recovered_root_rotation = np.array(updated_gnm.rotations.value[0, 0, 0, 0])
    np.testing.assert_allclose(
        recovered_root_rotation, ground_truth_rotation, atol=1e-3
    )

    non_root_rotations = np.array(updated_gnm.rotations.value[0, 0, 0, 1:])
    np.testing.assert_allclose(
        non_root_rotations, np.zeros_like(non_root_rotations), atol=1e-7
    )

  def test_gnm_pnp_initializer_with_default_camera(self) -> None:
    ground_truth_rotation = np.array([0.05, -0.1, 0.02], dtype=np.float64)
    ground_truth_translation = np.array([0.02, -0.03, 0.1], dtype=np.float64)

    default_camera = camera_module.Camera.create(
        focal_length=jnp.array(500.0),
        principal_point=jnp.array([256.0, 256.0]),
        image_size=(512, 512),
    )
    observations, initial_parameters = self._generate_synthetic_data(
        ground_truth_rotation=ground_truth_rotation,
        ground_truth_translation=ground_truth_translation,
        camera=default_camera,
    )

    initializer = pnp_initializer.GNMPnPInitializer(
        gnm_np=self.gnm_np,
    )
    unused_observations, updated_parameters = initializer.process(
        collection=observations,
        parameters=initial_parameters,
    )
    updated_gnm = pending.require(updated_parameters.gnm, "gnm")
    recovered_translation = np.array(updated_gnm.translation.value[0, 0, 0])
    np.testing.assert_allclose(
        recovered_translation, ground_truth_translation, atol=1e-3
    )
    recovered_root_rotation = np.array(updated_gnm.rotations.value[0, 0, 0, 0])
    np.testing.assert_allclose(
        recovered_root_rotation, ground_truth_rotation, atol=1e-3
    )

  def test_gnm_pnp_initializer_respects_flags(self) -> None:
    ground_truth_rotation = np.array([0.05, -0.1, 0.02], dtype=np.float64)
    ground_truth_translation = np.array([0.02, -0.03, 0.1], dtype=np.float64)

    observations, initial_parameters = self._generate_synthetic_data(
        ground_truth_rotation=ground_truth_rotation,
        ground_truth_translation=ground_truth_translation,
        camera=self.camera,
    )

    rotations_only_initializer = pnp_initializer.GNMPnPInitializer(
        gnm_np=self.gnm_np,
        initialize_translations=False,
        initialize_rotations=True,
    )
    unused_observations, params_rotations_only = (
        rotations_only_initializer.process(
            collection=observations,
            parameters=initial_parameters,
        )
    )

    initial_gnm = pending.require(initial_parameters.gnm, "gnm")
    params_rotations_gnm = pending.require(params_rotations_only.gnm, "gnm")
    np.testing.assert_allclose(
        params_rotations_gnm.translation.value,
        initial_gnm.translation.value,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        params_rotations_gnm.rotations.value[0, 0, 0, 0],
        ground_truth_rotation,
        atol=1e-3,
    )

    translations_only_initializer = pnp_initializer.GNMPnPInitializer(
        gnm_np=self.gnm_np,
        initialize_translations=True,
        initialize_rotations=False,
    )
    unused_observations, params_translations_only = (
        translations_only_initializer.process(
            collection=observations,
            parameters=initial_parameters,
        )
    )

    params_translations_gnm = pending.require(
        params_translations_only.gnm, "gnm"
    )
    np.testing.assert_allclose(
        params_translations_gnm.rotations.value,
        initial_gnm.rotations.value,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        params_translations_gnm.translation.value[0, 0, 0],
        ground_truth_translation,
        atol=1e-3,
    )

  def test_gnm_pnp_initializer_compensates_for_root_joint_pivot(self) -> None:
    root_joint_offset = np.array([0.0, -0.12, -0.05], dtype=np.float64)
    mock_model = MockGNMModelWithPivot(
        template_vertices=self.template_vertices,
        root_joint_bind_pose=root_joint_offset,
    )

    ground_truth_rotation = np.array([0.05, -0.1, 0.02], dtype=np.float64)
    ground_truth_translation = np.array([0.02, -0.03, 0.1], dtype=np.float64)

    observations, initial_parameters = self._generate_synthetic_data(
        ground_truth_rotation=ground_truth_rotation,
        ground_truth_translation=ground_truth_translation,
        camera=self.camera,
    )

    initializer = pnp_initializer.GNMPnPInitializer(
        gnm_np=cast(gnm_numpy.GNM, mock_model),
        initialize_translations=True,
        initialize_rotations=True,
    )

    returned_observations, updated_parameters = initializer.process(
        collection=observations,
        parameters=initial_parameters,
    )

    self.assertIs(returned_observations, observations)

    target_rotation_matrix = np.array(
        gnm_common.axis_angle_to_rotation_matrix(
            jnp.asarray(ground_truth_rotation, dtype=jnp.float32)
        )
    )

    expected_translation = (
        target_rotation_matrix @ root_joint_offset
        - root_joint_offset
        + ground_truth_translation
    )

    updated_gnm = pending.require(updated_parameters.gnm, "gnm")
    recovered_translation = np.array(updated_gnm.translation.value[0, 0, 0])
    np.testing.assert_allclose(
        recovered_translation, expected_translation, atol=1e-4
    )

    recovered_root_rotation = np.array(updated_gnm.rotations.value[0, 0, 0, 0])
    np.testing.assert_allclose(
        recovered_root_rotation, ground_truth_rotation, atol=1e-4
    )

    target_3d_vertices = (
        target_rotation_matrix @ self.template_vertices.T
    ).T + ground_truth_translation

    model_vertices = mock_model.forward(
        rotations=updated_gnm.rotations.value,
        translation=updated_gnm.translation.value,
    )
    np.testing.assert_allclose(
        model_vertices[0, 0, 0], target_3d_vertices, atol=1e-4
    )

  def test_pnp_initializer_missing_correspondences_raises_error(self) -> None:
    ground_truth_rotation = np.array([0.05, -0.1, 0.02], dtype=np.float64)
    ground_truth_translation = np.array([0.02, -0.03, 0.1], dtype=np.float64)

    observations, initial_parameters = self._generate_synthetic_data(
        ground_truth_rotation=ground_truth_rotation,
        ground_truth_translation=ground_truth_translation,
        camera=self.camera,
    )
    landmarks_without_corr = dataclasses.replace(
        pending.require(observations.landmarks, "landmarks"),
        correspondences=None,
    )
    observations_without_corr = collection_module.Collection.create(
        landmarks=landmarks_without_corr
    )

    initializer = pnp_initializer.GNMPnPInitializer(
        gnm_np=self.gnm_np,
    )

    with self.assertRaisesRegex(ValueError, "Correspondences not found"):
      initializer.process(
          collection=observations_without_corr,
          parameters=initial_parameters,
      )

  def test_gnm_pnp_initializer_multi_person_with_root_joint_pivot(self) -> None:
    root_joint_offset = np.array([0.0, -0.12, -0.05], dtype=np.float64)
    mock_model = MockGNMModelWithPivot(
        template_vertices=self.template_vertices,
        root_joint_bind_pose=root_joint_offset,
    )

    ground_truth_rotation = np.array([0.05, -0.1, 0.02], dtype=np.float64)
    ground_truth_translation = np.array([0.02, -0.03, 0.1], dtype=np.float64)

    single_observations, _ = self._generate_synthetic_data(
        ground_truth_rotation=ground_truth_rotation,
        ground_truth_translation=ground_truth_translation,
        camera=self.camera,
    )
    single_landmarks = pending.require(
        single_observations.landmarks, "landmarks"
    )
    multi_points = jnp.broadcast_to(
        single_landmarks.points,
        (2, 1, 1, len(self.template_vertices), 2),
    )
    multi_weights = jnp.ones(
        (2, 1, 1, len(self.template_vertices)), dtype=jnp.float32
    )
    multi_landmarks = landmarks_module.Landmarks.create(
        points=multi_points,
        weights=multi_weights,
        correspondences=self.correspondences,
    )
    multi_observations = collection_module.Collection.create(
        landmarks=multi_landmarks
    )
    gnm_parameters = param_module.GNMParameters.default(
        cast(gnm_numpy.GNM, mock_model),
        num_people=2,
        num_frames=1,
    )
    multi_parameters = param_module.FittingParameters.create(
        gnm=gnm_parameters,
        camera=self.camera,
    )

    initializer = pnp_initializer.GNMPnPInitializer(
        gnm_np=cast(gnm_numpy.GNM, mock_model),
    )
    _, updated_parameters = initializer.process(
        collection=multi_observations,
        parameters=multi_parameters,
    )
    updated_gnm = pending.require(updated_parameters.gnm, "gnm")
    self.assertEqual(
        updated_gnm.translation.value.shape,
        (2, 1, 1, 3),
    )
    np.testing.assert_allclose(
        updated_gnm.rotations.value[0, 0, 0, 0],
        ground_truth_rotation,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        updated_gnm.rotations.value[1, 0, 0, 0],
        ground_truth_rotation,
        atol=1e-4,
    )

  def test_gnm_pnp_initializer_chunked_batch_size(self) -> None:
    ground_truth_rotation = np.array([0.05, -0.1, 0.02], dtype=np.float64)
    ground_truth_translation = np.array([0.02, -0.03, 0.1], dtype=np.float64)

    single_observations, _ = self._generate_synthetic_data(
        ground_truth_rotation=ground_truth_rotation,
        ground_truth_translation=ground_truth_translation,
        camera=self.camera,
    )
    single_landmarks = pending.require(
        single_observations.landmarks, "landmarks"
    )
    num_frames = 3
    multi_points = jnp.broadcast_to(
        single_landmarks.points,
        (1, num_frames, 1, len(self.template_vertices), 2),
    )
    multi_weights = jnp.ones(
        (1, num_frames, 1, len(self.template_vertices)), dtype=jnp.float32
    )
    multi_landmarks = landmarks_module.Landmarks.create(
        points=multi_points,
        weights=multi_weights,
        correspondences=self.correspondences,
    )
    multi_observations = collection_module.Collection.create(
        landmarks=multi_landmarks
    )
    gnm_parameters = param_module.GNMParameters.default(
        cast(gnm_numpy.GNM, self.gnm_np),
        num_people=1,
        num_frames=num_frames,
    )
    multi_parameters = param_module.FittingParameters.create(
        gnm=gnm_parameters,
        camera=self.camera,
    )

    gnm_initializer_chunked = pnp_initializer.GNMPnPInitializer(
        gnm_np=self.gnm_np, batch_size=1
    )
    gnm_initializer_unbatched = pnp_initializer.GNMPnPInitializer(
        gnm_np=self.gnm_np, batch_size=None
    )
    _, gnm_params_chunked = gnm_initializer_chunked.process(
        collection=multi_observations,
        parameters=multi_parameters,
    )
    _, gnm_params_unbatched = gnm_initializer_unbatched.process(
        collection=multi_observations,
        parameters=multi_parameters,
    )
    gnm_chunked = pending.require(gnm_params_chunked.gnm, "gnm")
    gnm_unbatched = pending.require(gnm_params_unbatched.gnm, "gnm")
    np.testing.assert_allclose(
        gnm_chunked.rotations.value,
        gnm_unbatched.rotations.value,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        gnm_chunked.translation.value,
        gnm_unbatched.translation.value,
        atol=1e-5,
    )

  def test_gnm_pnp_initializer_invalid_batch_size_raises(self) -> None:
    with self.assertRaisesRegex(
        ValueError, "batch_size must be a positive integer"
    ):
      pnp_initializer.GNMPnPInitializer(gnm_np=self.gnm_np, batch_size=0)

  def test_gnm_pnp_initializer_invalid_smoothing_window_raises(self) -> None:
    with self.assertRaisesRegex(ValueError, "smoothing_window must be >= 1"):
      pnp_initializer.GNMPnPInitializer(gnm_np=self.gnm_np, smoothing_window=0)

  def test_gnm_pnp_initializer_respects_landmark_and_collection_mask(
      self,
  ) -> None:
    ground_truth_rotation = np.array([0.05, -0.1, 0.02], dtype=np.float64)
    ground_truth_translation = np.array([0.02, -0.03, 0.1], dtype=np.float64)
    observations, initial_parameters = self._generate_synthetic_data(
        ground_truth_rotation=ground_truth_rotation,
        ground_truth_translation=ground_truth_translation,
        camera=self.camera,
    )
    masked_observations = observations.replace(
        mask=jnp.zeros((1, 1, 1), dtype=jnp.bool_)
    )
    initializer = pnp_initializer.GNMPnPInitializer(gnm_np=self.gnm_np)
    _, updated_parameters = initializer.process(
        collection=masked_observations,
        parameters=initial_parameters,
    )
    updated_gnm = pending.require(updated_parameters.gnm, "gnm")
    initial_gnm = pending.require(initial_parameters.gnm, "gnm")
    np.testing.assert_allclose(
        updated_gnm.translation.value,
        initial_gnm.translation.value,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        updated_gnm.rotations.value,
        initial_gnm.rotations.value,
        atol=1e-7,
    )

  def test_gnm_pnp_initializer_multi_view_weighted_rotation_averaging(
      self,
  ) -> None:
    ground_truth_rotation = np.array([0.05, -0.1, 0.02], dtype=np.float64)
    ground_truth_translation = np.array([0.02, -0.03, 0.1], dtype=np.float64)

    obs_single, params_single = self._generate_synthetic_data(
        ground_truth_rotation=ground_truth_rotation,
        ground_truth_translation=ground_truth_translation,
        camera=self.camera,
    )
    single_landmarks = pending.require(obs_single.landmarks, "landmarks")
    points_u0 = single_landmarks.points
    points_u1 = single_landmarks.points
    multi_points = jnp.concatenate([points_u0, points_u1], axis=2)

    weights_u0 = jnp.ones_like(points_u0[..., 0]) * 1.0
    weights_u1 = jnp.ones_like(points_u1[..., 0]) * 3.0
    multi_weights = jnp.concatenate([weights_u0, weights_u1], axis=2)

    multi_landmarks = landmarks_module.Landmarks.create(
        points=multi_points,
        weights=multi_weights,
        correspondences=self.correspondences,
    )
    observations = collection_module.Collection.create(
        landmarks=multi_landmarks
    )

    initializer = pnp_initializer.GNMPnPInitializer(
        gnm_np=self.gnm_np,
    )
    _, updated_parameters = initializer.process(
        collection=observations,
        parameters=params_single,
    )

    updated_gnm = pending.require(updated_parameters.gnm, "gnm")
    np.testing.assert_allclose(
        updated_gnm.translation.value[0, 0, 0],
        ground_truth_translation,
        atol=1e-3,
    )
    np.testing.assert_allclose(
        updated_gnm.rotations.value[0, 0, 0, 0],
        ground_truth_rotation,
        atol=1e-3,
    )

  def test_gnm_pnp_initializer_missing_middle_frame_interpolation(
      self,
  ) -> None:
    ground_truth_rotation = np.array([0.05, -0.1, 0.02], dtype=np.float64)
    t0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    t2 = np.array([0.04, 0.0, 1.0], dtype=np.float64)
    expected_t1 = 0.5 * (t0 + t2)

    obs0, _ = self._generate_synthetic_data(
        ground_truth_rotation=ground_truth_rotation,
        ground_truth_translation=t0,
        camera=self.camera,
    )
    obs2, _ = self._generate_synthetic_data(
        ground_truth_rotation=ground_truth_rotation,
        ground_truth_translation=t2,
        camera=self.camera,
    )
    obs0_landmarks = pending.require(obs0.landmarks, "landmarks")
    obs2_landmarks = pending.require(obs2.landmarks, "landmarks")
    pts0 = obs0_landmarks.points
    pts2 = obs2_landmarks.points
    pts1 = jnp.zeros_like(pts0)
    three_frame_points = jnp.concatenate([pts0, pts1, pts2], axis=1)

    w0 = jnp.ones_like(pts0[..., 0])
    w1 = jnp.zeros_like(pts0[..., 0])
    w2 = jnp.ones_like(pts0[..., 0])
    three_frame_weights = jnp.concatenate([w0, w1, w2], axis=1)

    three_frame_landmarks = landmarks_module.Landmarks.create(
        points=three_frame_points,
        weights=three_frame_weights,
        correspondences=self.correspondences,
    )
    observations = collection_module.Collection.create(
        landmarks=three_frame_landmarks
    )

    gnm_params = param_module.GNMParameters.default(
        cast(gnm_numpy.GNM, self.gnm_np),
        num_people=1,
        num_frames=3,
    )
    parameters = param_module.FittingParameters.create(
        gnm=gnm_params,
        camera=self.camera,
    )

    initializer = pnp_initializer.GNMPnPInitializer(
        gnm_np=self.gnm_np,
        smoothing_window=3,
    )
    _, updated_params = initializer.process(
        collection=observations,
        parameters=parameters,
    )

    updated_gnm = pending.require(updated_params.gnm, "gnm")
    recovered_t1 = np.array(updated_gnm.translation.value[0, 1, 0])
    np.testing.assert_allclose(recovered_t1, expected_t1, atol=1e-3)

  def test_gnm_pnp_initializer_root_prefixed_routing_keys(self) -> None:
    ground_truth_rotation = np.array([0.05, -0.1, 0.02], dtype=np.float64)
    ground_truth_translation = np.array([0.02, -0.03, 0.1], dtype=np.float64)

    observations, initial_parameters = self._generate_synthetic_data(
        ground_truth_rotation=ground_truth_rotation,
        ground_truth_translation=ground_truth_translation,
        camera=self.camera,
    )

    gnm_init = pnp_initializer.GNMPnPInitializer(
        gnm_np=self.gnm_np,
        landmark_key=routing.Key("collection.landmarks"),
        camera_key=routing.Key("parameters.camera"),
        gnm_key=routing.Key("parameters.gnm"),
    )
    _, updated_params = gnm_init.process(
        collection=observations,
        parameters=initial_parameters,
    )
    updated_gnm = pending.require(updated_params.gnm, "gnm")
    np.testing.assert_allclose(
        updated_gnm.translation.value[0, 0, 0],
        ground_truth_translation,
        atol=1e-3,
    )

  def test_gnm_pnp_initializer_use_ransac_false(self) -> None:
    ground_truth_rotation = np.array([0.05, -0.1, 0.02], dtype=np.float64)
    ground_truth_translation = np.array([0.02, -0.03, 0.1], dtype=np.float64)

    observations, initial_parameters = self._generate_synthetic_data(
        ground_truth_rotation=ground_truth_rotation,
        ground_truth_translation=ground_truth_translation,
        camera=self.camera,
    )

    gnm_init = pnp_initializer.GNMPnPInitializer(
        gnm_np=self.gnm_np,
        use_ransac=False,
    )
    _, updated_params = gnm_init.process(
        collection=observations,
        parameters=initial_parameters,
    )
    updated_gnm = pending.require(updated_params.gnm, "gnm")
    np.testing.assert_allclose(
        updated_gnm.translation.value[0, 0, 0],
        ground_truth_translation,
        atol=1e-3,
    )

  def _generate_synthetic_data(
      self,
      ground_truth_rotation: jt.Float[np.ndarray, "3"],
      ground_truth_translation: jt.Float[np.ndarray, "3"],
      camera: camera_module.Camera,
  ) -> tuple[collection_module.Collection, param_module.FittingParameters]:
    """Projects object vertices into camera pixel coordinates."""
    object_rotation_matrix = np.array(
        gnm_common.axis_angle_to_rotation_matrix(
            jnp.asarray(ground_truth_rotation, dtype=jnp.float32)
        )
    )
    world_points = (
        object_rotation_matrix @ self.template_vertices.T
    ).T + ground_truth_translation

    camera_rotation_matrix = np.array(
        gnm_common.axis_angle_to_rotation_matrix(camera.rotation.value)
    )
    camera_center = np.array(camera.position.value)
    camera_frame_points = (
        camera_rotation_matrix @ (world_points - camera_center).T
    ).T

    focal_distance = float(np.asarray(camera.focal_length.value).flat[0])
    principal_point = np.asarray(camera.principal_point.value, dtype=np.float64)
    pixel_x = (
        focal_distance * (camera_frame_points[:, 0] / camera_frame_points[:, 2])
        + principal_point[0]
    )
    pixel_y = (
        focal_distance * (camera_frame_points[:, 1] / camera_frame_points[:, 2])
        + principal_point[1]
    )
    points_2d = np.stack([pixel_x, pixel_y], axis=-1)

    batched_points_2d = jnp.asarray(
        points_2d[np.newaxis, np.newaxis, np.newaxis, ...], dtype=jnp.float32
    )
    batched_weights = jnp.ones(
        (1, 1, 1, len(self.template_vertices)), dtype=jnp.float32
    )
    landmarks_instance = landmarks_module.Landmarks.create(
        points=batched_points_2d,
        weights=batched_weights,
        correspondences=self.correspondences,
    )
    observations = collection_module.Collection.create(
        landmarks=landmarks_instance
    )

    gnm_parameters = param_module.GNMParameters.default(
        cast(gnm_numpy.GNM, self.gnm_np),
        num_people=1,
        num_frames=1,
    )
    camera_parameters = camera.replace(
        rotation=camera.rotation.replace(optimize=True),
        position=camera.position.replace(optimize=True),
    )
    fitting_parameters = param_module.FittingParameters.create(
        gnm=gnm_parameters,
        camera=camera_parameters,
    )
    return observations, fitting_parameters

  def test_gnm_pnp_initializer_routing_key_metadata(self) -> None:
    gnm_initializer = pnp_initializer.GNMPnPInitializer(gnm_np=self.gnm_np)
    self.assertEqual(
        gnm_initializer.input_keys,
        (gnm_initializer.landmark_key, gnm_initializer.camera_key),
    )
    self.assertEqual(
        gnm_initializer.input_output_keys,
        (gnm_initializer.gnm_key,),
    )
    self.assertEqual(gnm_initializer.landmark_key.access, routing.Access.READ)
    self.assertEqual(gnm_initializer.camera_key.access, routing.Access.READ)
    self.assertEqual(gnm_initializer.gnm_key.access, routing.Access.READ_WRITE)
    self.assertEmpty(jax.tree.leaves(gnm_initializer))

  def test_gnm_pnp_initializer_translations_only_with_pivot(self) -> None:
    root_joint_offset = np.array([0.0, -0.12, -0.05], dtype=np.float64)
    mock_model = MockGNMModelWithPivot(
        template_vertices=self.template_vertices,
        root_joint_bind_pose=root_joint_offset,
    )

    ground_truth_rotation = np.array([0.05, -0.1, 0.02], dtype=np.float64)
    ground_truth_translation = np.array([0.02, -0.03, 0.1], dtype=np.float64)

    observations, initial_parameters = self._generate_synthetic_data(
        ground_truth_rotation=ground_truth_rotation,
        ground_truth_translation=ground_truth_translation,
        camera=self.camera,
    )

    # Set initial rotations to ground truth, translations to zero
    initial_gnm = pending.require(initial_parameters.gnm, "gnm")
    gnm_with_rotation = initial_gnm.replace(
        rotations=initial_gnm.rotations.update(
            jnp.broadcast_to(
                jnp.asarray(ground_truth_rotation, dtype=jnp.float32),
                (1, 1, 1, 4, 3),
            )
        ),
        translation=initial_gnm.translation.update(
            jnp.zeros((1, 1, 1, 3), dtype=jnp.float32)
        ),
    )
    initial_parameters = initial_parameters.replace(gnm=gnm_with_rotation)

    initializer = pnp_initializer.GNMPnPInitializer(
        gnm_np=cast(gnm_numpy.GNM, mock_model),
        initialize_translations=True,
        initialize_rotations=False,
    )

    returned_observations, updated_parameters = initializer.process(
        collection=observations,
        parameters=initial_parameters,
    )

    self.assertIs(returned_observations, observations)

    updated_gnm = pending.require(updated_parameters.gnm, "gnm")
    model_vertices = mock_model.forward(
        rotations=updated_gnm.rotations.value,
        translation=updated_gnm.translation.value,
    )
    target_rotation_matrix = np.array(
        gnm_common.axis_angle_to_rotation_matrix(
            jnp.asarray(ground_truth_rotation, dtype=jnp.float32)
        )
    )
    target_3d_vertices = (
        target_rotation_matrix @ self.template_vertices.T
    ).T + ground_truth_translation
    np.testing.assert_allclose(
        np.array(model_vertices[0, 0, 0]), target_3d_vertices, atol=1e-3
    )

  def test_gnm_pnp_initializer_translations_only_nonzero_trans_with_pivot(
      self,
  ) -> None:
    root_joint_offset = np.array([0.0, -0.12, -0.05], dtype=np.float64)
    mock_model = MockGNMModelWithPivot(
        template_vertices=self.template_vertices,
        root_joint_bind_pose=root_joint_offset,
    )
    target_rotation = np.array([0.05, -0.1, 0.02], dtype=np.float64)
    target_translation = np.array([0.02, -0.03, 0.1], dtype=np.float64)
    observations, initial_parameters = self._generate_synthetic_data(
        ground_truth_rotation=target_rotation,
        ground_truth_translation=target_translation,
        camera=self.camera,
    )
    initial_gnm = pending.require(initial_parameters.gnm, "gnm")
    initial_parameters = initial_parameters.replace(
        gnm=initial_gnm.replace(
            translation=initial_gnm.translation.update(
                jnp.array([[[[0.01, 0.02, -0.03]]]], dtype=jnp.float32)
            )
        )
    )
    initializer = pnp_initializer.GNMPnPInitializer(
        gnm_np=cast(gnm_numpy.GNM, mock_model),
        initialize_translations=True,
        initialize_rotations=False,
    )
    _, updated_parameters = initializer.process(
        collection=observations,
        parameters=initial_parameters,
    )
    updated_gnm = pending.require(updated_parameters.gnm, "gnm")
    target_rot_mat = np.array(
        gnm_common.axis_angle_to_rotation_matrix(
            jnp.asarray(target_rotation, dtype=jnp.float32)
        )
    )
    np.testing.assert_allclose(
        np.array(updated_gnm.rotations.value),
        np.array(initial_gnm.rotations.value),
        atol=1e-6,
    )
    expected_pivot_world = (
        target_rot_mat @ root_joint_offset + target_translation
    )
    actual_pivot_world = (
        np.array(updated_gnm.translation.value[0, 0, 0]) + root_joint_offset
    )
    np.testing.assert_allclose(
        actual_pivot_world, expected_pivot_world, atol=1e-3
    )

  def test_multiview_missing_view_does_not_corrupt_observed_frame(self) -> None:
    # Frame 0 observed in both views at t0; frame 1 observed only in view 0
    # at t1 (view 1 invalid). Reducing views before temporal interpolation
    # ensures frame 1 matches t1 rather than averaging t1 with held t0.
    t0 = np.array([0.0, 0.0, 0.5], dtype=np.float64)
    t1 = np.array([0.2, 0.0, 0.5], dtype=np.float64)
    r0 = np.zeros(3, dtype=np.float64)

    obs_f0, _ = self._generate_synthetic_data(
        ground_truth_rotation=r0,
        ground_truth_translation=t0,
        camera=self.camera,
    )
    obs_f1, _ = self._generate_synthetic_data(
        ground_truth_rotation=r0,
        ground_truth_translation=t1,
        camera=self.camera,
    )
    lm0 = pending.require(obs_f0.landmarks, "landmarks")
    lm1 = pending.require(obs_f1.landmarks, "landmarks")
    num_lm = len(self.template_vertices)

    # Build (P=1, F=2, U=2, L, 2): view 1 on frame 1 has zero weights.
    pts_f0 = jnp.concatenate([lm0.points, lm0.points], axis=2)
    pts_f1 = jnp.concatenate([lm1.points, jnp.zeros_like(lm1.points)], axis=2)
    points = jnp.concatenate([pts_f0, pts_f1], axis=1)
    weights = jnp.ones((1, 2, 2, num_lm), dtype=jnp.float32)
    weights = weights.at[0, 1, 1, :].set(0.0)

    multi_obs = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(
            points=points,
            weights=weights,
            correspondences=self.correspondences,
        )
    )
    params = param_module.FittingParameters.create(
        gnm=param_module.GNMParameters.default(
            cast(gnm_numpy.GNM, self.gnm_np), num_people=1, num_frames=2
        ),
        camera=self.camera,
    )
    initializer = pnp_initializer.GNMPnPInitializer(
        gnm_np=self.gnm_np, smoothing_window=1
    )
    _, updated_params = initializer.process(
        collection=multi_obs, parameters=params
    )
    updated_gnm = pending.require(updated_params.gnm, "gnm")
    np.testing.assert_allclose(
        np.array(updated_gnm.translation.value[0, 0, 0]), t0, atol=1e-3
    )
    np.testing.assert_allclose(
        np.array(updated_gnm.translation.value[0, 1, 0]), t1, atol=1e-3
    )

  def test_multiview_distinct_per_view_intrinsics_and_extrinsics(self) -> None:
    target_translation = np.array([0.05, -0.02, 0.6], dtype=np.float64)
    target_rotation = np.array([0.08, -0.12, 0.04], dtype=np.float64)

    cam_v0 = camera_module.Camera.create(
        image_size=(640, 480),
        focal_length=(500.0, 500.0),
        principal_point=(320.0, 240.0),
        rotation=np.zeros(3, dtype=np.float32),
        position=np.zeros(3, dtype=np.float32),
    )
    cam_v1 = camera_module.Camera.create(
        image_size=(800, 600),
        focal_length=(900.0, 900.0),
        principal_point=(400.0, 300.0),
        rotation=np.array([0.0, -0.25, 0.0], dtype=np.float32),
        position=np.array([0.2, 0.0, 0.0], dtype=np.float32),
    )
    obs_v0, _ = self._generate_synthetic_data(
        ground_truth_rotation=target_rotation,
        ground_truth_translation=target_translation,
        camera=cam_v0,
    )
    obs_v1, _ = self._generate_synthetic_data(
        ground_truth_rotation=target_rotation,
        ground_truth_translation=target_translation,
        camera=cam_v1,
    )
    lm0 = pending.require(obs_v0.landmarks, "landmarks")
    lm1 = pending.require(obs_v1.landmarks, "landmarks")
    points = jnp.concatenate([lm0.points, lm1.points], axis=2)
    weights = jnp.ones(
        (1, 1, 2, len(self.template_vertices)), dtype=jnp.float32
    )

    multi_obs = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(
            points=points,
            weights=weights,
            correspondences=self.correspondences,
        )
    )
    per_view_camera = camera_module.Camera.create(
        image_size=np.array([[640.0, 480.0], [800.0, 600.0]], dtype=np.float32),
        focal_length=np.array(
            [[500.0, 500.0], [900.0, 900.0]], dtype=np.float32
        ),
        principal_point=np.array(
            [[320.0, 240.0], [400.0, 300.0]], dtype=np.float32
        ),
        rotation=np.array(
            [[0.0, 0.0, 0.0], [0.0, -0.25, 0.0]], dtype=np.float32
        ),
        position=np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]], dtype=np.float32),
        sharing=parameter_container.ParameterSharing.PER_VIEW,
        intrinsics_sharing=parameter_container.ParameterSharing.PER_VIEW,
    )
    params = param_module.FittingParameters.create(
        gnm=param_module.GNMParameters.default(
            cast(gnm_numpy.GNM, self.gnm_np), num_people=1, num_frames=1
        ),
        camera=per_view_camera,
    )
    initializer = pnp_initializer.GNMPnPInitializer(
        gnm_np=self.gnm_np, smoothing_window=1
    )
    _, updated_params = initializer.process(
        collection=multi_obs, parameters=params
    )
    updated_gnm = pending.require(updated_params.gnm, "gnm")
    np.testing.assert_allclose(
        np.array(updated_gnm.translation.value[0, 0, 0]),
        target_translation,
        atol=1e-3,
    )
    np.testing.assert_allclose(
        np.array(updated_gnm.rotations.value[0, 0, 0, 0]),
        target_rotation,
        atol=1e-3,
    )

  def test_gnm_pnp_initializer_distinct_sharing_and_pending_validation(
      self,
  ) -> None:
    ground_truth_rotation = np.array([0.05, -0.1, 0.02], dtype=np.float64)
    ground_truth_translation = np.array([0.02, -0.03, 0.1], dtype=np.float64)
    single_obs, _ = self._generate_synthetic_data(
        ground_truth_rotation=ground_truth_rotation,
        ground_truth_translation=ground_truth_translation,
        camera=self.camera,
    )
    single_landmarks = pending.require(single_obs.landmarks, "landmarks")
    num_frames = 2
    multi_points = jnp.broadcast_to(
        single_landmarks.points,
        (1, num_frames, 1, len(self.template_vertices), 2),
    )
    multi_weights = jnp.ones(
        (1, num_frames, 1, len(self.template_vertices)), dtype=jnp.float32
    )
    multi_obs = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(
            points=multi_points,
            weights=multi_weights,
            correspondences=self.correspondences,
        )
    )
    base_gnm_params = param_module.GNMParameters.default(
        cast(gnm_numpy.GNM, self.gnm_np),
        num_people=1,
        num_frames=num_frames,
    )
    gnm_params = base_gnm_params.replace(
        rotations=base_gnm_params.rotations.replace(
            value=base_gnm_params.rotations.value[:, :1],
            sharing=parameter_container.ParameterSharing.PER_PERSON,
        )
    )
    params = param_module.FittingParameters.create(
        gnm=gnm_params, camera=self.camera
    )
    initializer = pnp_initializer.GNMPnPInitializer(
        gnm_np=self.gnm_np, smoothing_window=1
    )
    _, updated_params = initializer.process(
        collection=multi_obs, parameters=params
    )
    updated_gnm = pending.require(updated_params.gnm, "gnm")
    self.assertEqual(updated_gnm.rotations.value.shape[:3], (1, 1, 1))
    self.assertEqual(
        updated_gnm.translation.value.shape[:3], (1, num_frames, 1)
    )
    np.testing.assert_allclose(
        np.array(updated_gnm.rotations.value[0, 0, 0, 0]),
        ground_truth_rotation,
        atol=1e-3,
    )
    for frame_index in range(num_frames):
      np.testing.assert_allclose(
          np.array(updated_gnm.translation.value[0, frame_index, 0]),
          ground_truth_translation,
          atol=1e-3,
      )

    with self.assertRaises(ValueError):
      initializer.process(
          collection=multi_obs,
          parameters=param_module.FittingParameters.create(gnm=gnm_params),
      )


if __name__ == "__main__":
  absltest.main()
