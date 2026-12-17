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
from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import pending
import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np


class CameraTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.camera_instance = camera_module.Camera.create(
        image_size=(640, 480),
        focal_length=(500.0, 500.0),
        principal_point=(320.0, 240.0),
    )

  def test_camera_create_defaults(self):
    self.assertEqual(self.camera_instance.image_size.value[0], 640)
    self.assertEqual(self.camera_instance.image_size.value[1], 480)
    np.testing.assert_allclose(self.camera_instance.rotation.value, np.zeros(3))
    np.testing.assert_allclose(self.camera_instance.orientation, np.eye(3))
    np.testing.assert_allclose(self.camera_instance.position.value, np.zeros(3))
    self.assertFalse(self.camera_instance.rotation.optimize)
    self.assertFalse(self.camera_instance.position.optimize)

  def test_camera_create_with_axis_angle_rotation(self):
    rotation_vector = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    camera_instance = camera_module.Camera.create(
        image_size=(640, 480),
        rotation=rotation_vector,
        optimize_rotation=True,
        optimize_position=True,
    )
    np.testing.assert_allclose(
        camera_instance.rotation.value, rotation_vector, atol=1e-6
    )
    self.assertEqual(camera_instance.orientation.shape, (3, 3))
    self.assertTrue(camera_instance.rotation.optimize)
    self.assertTrue(camera_instance.position.optimize)

  def test_camera_create_rejects_person_varying_extrinsics(self):
    with self.assertRaises(ValueError):
      camera_module.Camera.create(
          image_size=(640, 480),
          sharing=parameter_container.ParameterSharing.PER_PERSON,
      )
    with self.assertRaises(ValueError):
      camera_module.Camera.create(
          image_size=(640, 480),
          sharing=parameter_container.ParameterSharing.UNIQUE,
      )

  def test_project_points_arraylike(self):
    points_numpy = np.array([[0.0, 0.0, 2.0]], dtype=np.float32)
    projected = self.camera_instance.project(points_numpy)
    np.testing.assert_allclose(projected, np.array([[320.0, 240.0]]), atol=1e-4)

  def test_get_opencv_matrices_batched(self):
    batched_camera = camera_module.Camera.create(
        rotation=jnp.zeros((8, 3), dtype=jnp.float32),
        position=jnp.zeros((8, 3), dtype=jnp.float32),
        focal_length=jnp.full((8, 2), 500.0, dtype=jnp.float32),
        principal_point=jnp.full((8, 2), 320.0, dtype=jnp.float32),
        image_size=jnp.tile(jnp.array([640, 480], dtype=jnp.int32), (8, 1)),
        skew=jnp.full((8,), 0.2, dtype=jnp.float32),
        sharing=parameter_container.ParameterSharing.PER_FRAME,
    )
    world_to_cam, intrinsic = batched_camera.get_opencv_matrices()
    self.assertEqual(world_to_cam.shape, (8, 4, 4))
    self.assertEqual(intrinsic.shape, (8, 3, 3))
    np.testing.assert_allclose(intrinsic[:, 0, 1], np.full((8,), 0.2))
    np.testing.assert_allclose(
        world_to_cam, batched_camera.world_to_camera_matrix
    )
    np.testing.assert_allclose(intrinsic, batched_camera.intrinsic_matrix)

  def test_project_points_closed_form(self):
    camera = camera_module.Camera.create(
        image_size=(640, 480),
        rotation=jnp.zeros((3,), dtype=jnp.float32),
        position=jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32),
        focal_length=(500.0, 400.0),
        principal_point=(320.0, 240.0),
        skew=1.5,
    )
    points_3d = jnp.array([[3.0, 6.0, 5.0]], dtype=jnp.float32)
    projected = camera.project(points_3d)
    np.testing.assert_allclose(
        projected, jnp.array([[823.0, 1040.0]]), atol=1e-5
    )

  def test_project_silence_nans_finite_and_gradients(self):
    camera_silent = camera_module.Camera.create(
        image_size=(640, 480),
        focal_length=(500.0, 500.0),
        principal_point=(320.0, 240.0),
        silence_nans=True,
    )
    points_at_camera = jnp.array([[0.0, 0.0, 0.0]], dtype=jnp.float32)
    projected = camera_silent.project(points_at_camera)
    self.assertTrue(jnp.all(jnp.isfinite(projected)))

    def project_sum(pts: jt.Float[jt.Array, "1 3"]) -> jt.Float[jt.Array, ""]:
      return jnp.sum(camera_silent.project(pts))

    grad_pts = jax.grad(project_sum)(points_at_camera)
    self.assertTrue(jnp.all(jnp.isfinite(grad_pts)))

    camera_noisy = camera_module.Camera.create(
        image_size=(640, 480),
        focal_length=(500.0, 500.0),
        principal_point=(320.0, 240.0),
        silence_nans=False,
    )
    projected_noisy = camera_noisy.project(points_at_camera)
    self.assertTrue(jnp.any(~jnp.isfinite(projected_noisy)))

  def test_jit_projection(self):
    @jax.jit
    def jit_project(
        camera: camera_module.Camera,
        points_tensor: jt.Float[jt.Array, "... 3"],
    ) -> jt.Float[jt.Array, "... 2"]:
      return camera.project(points_tensor)

    points_tensor = jnp.array([[0.1, -0.2, 1.5]], dtype=jnp.float32)
    result = jit_project(self.camera_instance, points_tensor)
    np.testing.assert_allclose(
        result, self.camera_instance.project(points_tensor), atol=1e-5
    )

  def test_focal_length_shape_normalization(self):
    # Scalar float
    scalar_camera = camera_module.Camera.create(
        image_size=(640, 480), focal_length=500.0
    )
    self.assertEqual(scalar_camera.focal_length.value.shape, (2,))
    np.testing.assert_allclose(
        scalar_camera.focal_length.value, np.array([500.0, 500.0])
    )

    # 0D array
    array_0d_camera = camera_module.Camera.create(
        image_size=(640, 480), focal_length=jnp.array(500.0)
    )
    self.assertEqual(array_0d_camera.focal_length.value.shape, (2,))
    np.testing.assert_allclose(
        array_0d_camera.focal_length.value, np.array([500.0, 500.0])
    )

    # 1D array of shape (1,)
    array_1d_camera = camera_module.Camera.create(
        image_size=(640, 480), focal_length=jnp.array([500.0])
    )
    self.assertEqual(array_1d_camera.focal_length.value.shape, (2,))
    np.testing.assert_allclose(
        array_1d_camera.focal_length.value, np.array([500.0, 500.0])
    )

    # Batched array with trailing dimension 1
    batched_camera = camera_module.Camera.create(
        rotation=jnp.zeros((3, 3)),
        image_size=(640, 480),
        focal_length=jnp.full((3, 1), 500.0),
        sharing=parameter_container.ParameterSharing.PER_FRAME,
    )
    self.assertEqual(batched_camera.focal_length.value.shape, (3, 2))
    np.testing.assert_allclose(
        batched_camera.focal_length.value, np.full((3, 2), 500.0)
    )

    # Default focal length (None) expands image width
    default_camera = camera_module.Camera.create(image_size=(640, 480))
    self.assertEqual(default_camera.focal_length.value.shape, (2,))
    np.testing.assert_allclose(
        default_camera.focal_length.value, np.array([640.0, 640.0])
    )

  def test_post_init_validation_trailing_dimensions(self):
    valid_rotation = parameter_container.Parameter.create(
        jnp.zeros((3,)),
        sharing=parameter_container.ParameterSharing.GLOBAL,
        semantic_rank=1,
    )
    valid_position = parameter_container.Parameter.create(
        jnp.zeros((3,)),
        sharing=parameter_container.ParameterSharing.GLOBAL,
        semantic_rank=1,
    )
    valid_focal = parameter_container.Parameter.create(
        jnp.array([500.0, 500.0]),
        sharing=parameter_container.ParameterSharing.GLOBAL,
        semantic_rank=1,
    )
    valid_point = parameter_container.Parameter.create(
        jnp.array([320.0, 240.0]),
        sharing=parameter_container.ParameterSharing.GLOBAL,
        semantic_rank=1,
    )
    valid_size = parameter_container.Parameter.create(
        jnp.array([640.0, 480.0]),
        sharing=parameter_container.ParameterSharing.GLOBAL,
        semantic_rank=1,
    )

    # Invalid rotation trailing dimension
    with self.assertRaises(ValueError):
      camera_module.Camera(
          rotation=parameter_container.Parameter.create(
              jnp.zeros((4,)),
              sharing=parameter_container.ParameterSharing.GLOBAL,
              semantic_rank=1,
          ),
          position=valid_position,
          focal_length=valid_focal,
          principal_point=valid_point,
          image_size=valid_size,
      )

    # Invalid position trailing dimension
    with self.assertRaises(ValueError):
      camera_module.Camera(
          rotation=valid_rotation,
          position=parameter_container.Parameter.create(
              jnp.zeros((2,)),
              sharing=parameter_container.ParameterSharing.GLOBAL,
              semantic_rank=1,
          ),
          focal_length=valid_focal,
          principal_point=valid_point,
          image_size=valid_size,
      )

    # Invalid focal_length trailing dimension
    with self.assertRaises(ValueError):
      camera_module.Camera(
          rotation=valid_rotation,
          position=valid_position,
          focal_length=parameter_container.Parameter.create(
              jnp.zeros((3,)),
              sharing=parameter_container.ParameterSharing.GLOBAL,
              semantic_rank=1,
          ),
          principal_point=valid_point,
          image_size=valid_size,
      )

    # Invalid principal_point trailing dimension
    with self.assertRaises(ValueError):
      camera_module.Camera(
          rotation=valid_rotation,
          position=valid_position,
          focal_length=valid_focal,
          principal_point=parameter_container.Parameter.create(
              jnp.zeros((1,)),
              sharing=parameter_container.ParameterSharing.GLOBAL,
              semantic_rank=1,
          ),
          image_size=valid_size,
      )

    # Invalid image_size trailing dimension
    with self.assertRaises(ValueError):
      camera_module.Camera(
          rotation=valid_rotation,
          position=valid_position,
          focal_length=valid_focal,
          principal_point=valid_point,
          image_size=parameter_container.Parameter.create(
              jnp.zeros((3,)),
              sharing=parameter_container.ParameterSharing.GLOBAL,
              semantic_rank=1,
          ),
      )

  def test_post_init_validation_incompatible_batch_shapes(self):
    with self.assertRaises(ValueError):
      camera_module.Camera(
          rotation=parameter_container.Parameter.create(
              jnp.zeros((3, 3)),
              sharing=parameter_container.ParameterSharing.PER_FRAME,
              semantic_rank=1,
          ),
          position=parameter_container.Parameter.create(
              jnp.zeros((5, 3)),
              sharing=parameter_container.ParameterSharing.PER_FRAME,
              semantic_rank=1,
          ),
          focal_length=parameter_container.Parameter.create(
              jnp.array([500.0, 500.0]),
              sharing=parameter_container.ParameterSharing.GLOBAL,
              semantic_rank=1,
          ),
          principal_point=parameter_container.Parameter.create(
              jnp.array([320.0, 240.0]),
              sharing=parameter_container.ParameterSharing.GLOBAL,
              semantic_rank=1,
          ),
          image_size=parameter_container.Parameter.create(
              jnp.array([640.0, 480.0]),
              sharing=parameter_container.ParameterSharing.GLOBAL,
              semantic_rank=1,
          ),
      )

  def test_camera_broadcast_and_getitem_slicing(self):
    # Broadcast from unbatched GLOBAL camera to (2, 3, 4)
    broadcasted = self.camera_instance.broadcast_to((2, 3, 4))
    self.assertEqual(broadcasted.position.value.shape, (2, 3, 4, 3))
    self.assertEqual(broadcasted.rotation.value.shape, (2, 3, 4, 3))
    self.assertEqual(broadcasted.focal_length.value.shape, (2, 3, 4, 2))

    # Unbatched camera slicing
    sliced_unbatched = self.camera_instance[0]
    self.assertEqual(sliced_unbatched.rotation.value.shape, (3,))

    # 1D-batched (8, 3) camera slicing
    cam_1d = camera_module.Camera.create(
        rotation=jnp.zeros((8, 3)),
        position=jnp.zeros((8, 3)),
        focal_length=jnp.full((8, 2), 500.0),
        principal_point=jnp.full((8, 2), 320.0),
        image_size=jnp.tile(jnp.array([640, 480], dtype=jnp.int32), (8, 1)),
        sharing=parameter_container.ParameterSharing.PER_FRAME,
    )
    sliced_1d = cam_1d[:, 2:6]
    self.assertEqual(sliced_1d.rotation.value.shape, (4, 3))
    self.assertEqual(sliced_1d.position.value.shape, (4, 3))
    self.assertEqual(sliced_1d.focal_length.value.shape, (4, 2))

    # 2D-batched (1, 4, 3) camera slicing
    cam_2d = camera_module.Camera.create(
        rotation=jnp.zeros((1, 4, 3)),
        position=jnp.zeros((1, 4, 3)),
        focal_length=jnp.full((1, 4, 2), 500.0),
        principal_point=jnp.full((1, 4, 2), 320.0),
        image_size=jnp.tile(jnp.array([640, 480], dtype=jnp.int32), (1, 4, 1)),
        sharing=parameter_container.ParameterSharing.PER_FRAME,
    )
    sliced_2d = cam_2d[0, 1:3]
    self.assertEqual(sliced_2d.rotation.value.shape, (1, 2, 3))
    self.assertEqual(sliced_2d.position.value.shape, (1, 2, 3))
    self.assertEqual(sliced_2d.focal_length.value.shape, (1, 2, 2))

    # 3D-batched (1, 4, 2, 3) camera slicing
    cam_3d = camera_module.Camera.create(
        rotation=jnp.zeros((1, 4, 2, 3)),
        position=jnp.zeros((1, 4, 2, 3)),
        focal_length=jnp.full((1, 4, 2, 2), 500.0),
        principal_point=jnp.full((1, 4, 2, 2), 320.0),
        image_size=jnp.tile(
            jnp.array([640, 480], dtype=jnp.int32), (1, 4, 2, 1)
        ),
        sharing=parameter_container.ParameterSharing.PER_FRAME_VIEW,
    )
    sliced_3d = cam_3d[0, 1:3, 1]
    self.assertEqual(sliced_3d.rotation.value.shape, (1, 2, 1, 3))
    self.assertEqual(sliced_3d.position.value.shape, (1, 2, 1, 3))
    self.assertEqual(sliced_3d.focal_length.value.shape, (1, 2, 1, 2))

  def test_camera_skew_and_silence_nans(self):
    camera_with_skew = camera_module.Camera.create(
        image_size=(640, 480),
        focal_length=(500.0, 500.0),
        principal_point=(320.0, 240.0),
        skew=0.5,
        optimize_skew=True,
        silence_nans=True,
    )
    self.assertIsNotNone(camera_with_skew.skew)
    assert camera_with_skew.skew is not None
    self.assertTrue(camera_with_skew.skew.optimize)
    np.testing.assert_allclose(camera_with_skew.skew.value, 0.5)
    self.assertTrue(camera_with_skew.silence_nans)

    _, intrinsic_mat = camera_with_skew.get_opencv_matrices()
    np.testing.assert_allclose(intrinsic_mat[0, 1], 0.5)

    # Test slicing with skew
    batched_skew_cam = camera_module.Camera.create(
        rotation=jnp.zeros((4, 3)),
        position=jnp.zeros((4, 3)),
        focal_length=jnp.full((4, 2), 500.0),
        principal_point=jnp.full((4, 2), 320.0),
        image_size=jnp.tile(jnp.array([640, 480], dtype=jnp.int32), (4, 1)),
        skew=jnp.array([0.1, 0.2, 0.3, 0.4]),
        sharing=parameter_container.ParameterSharing.PER_FRAME,
    )
    sliced_skew = batched_skew_cam[:, 1:3]
    self.assertIsNotNone(sliced_skew.skew)
    assert sliced_skew.skew is not None
    self.assertEqual(sliced_skew.skew.value.shape, (2,))
    np.testing.assert_allclose(sliced_skew.skew.value, np.array([0.2, 0.3]))

    # Test silence_nans near zero depth
    points_near_zero = jnp.array([[0.0, 0.0, 1e-12]], dtype=jnp.float32)
    projected = camera_with_skew.project(points_near_zero)
    self.assertTrue(jnp.all(jnp.isfinite(projected)))

  def test_unproject_roundtrip(self):
    points_world = jnp.array(
        [[10.0, -15.0, 2.0], [-5.0, 8.0, 2.0]], dtype=jnp.float32
    )
    projected_2d = self.camera_instance.project(points_world)

    # Round-trip with scalar depth
    unprojected_scalar = self.camera_instance.unproject(projected_2d, depth=2.0)
    np.testing.assert_allclose(unprojected_scalar, points_world, atol=1e-4)

    # Round-trip with (N,) depth array
    depth_1d = jnp.array([2.0, 2.0], dtype=jnp.float32)
    unprojected_1d = self.camera_instance.unproject(
        projected_2d, depth=depth_1d
    )
    np.testing.assert_allclose(unprojected_1d, points_world, atol=1e-4)

    # Round-trip with (N, 1) depth array
    depth_2d = jnp.array([[2.0], [2.0]], dtype=jnp.float32)
    unprojected_2d = self.camera_instance.unproject(
        projected_2d, depth=depth_2d
    )
    np.testing.assert_allclose(unprojected_2d, points_world, atol=1e-4)

  def test_unproject_project_roundtrip_with_pose_and_skew(self):
    camera = camera_module.Camera.create(
        rotation=jnp.array([0.2, -0.3, 0.4], dtype=jnp.float32),
        position=jnp.array([1.5, -2.0, 4.0], dtype=jnp.float32),
        focal_length=(650.0, 580.0),
        principal_point=(310.0, 250.0),
        image_size=(640, 480),
        skew=0.75,
    )
    uv = jnp.array(
        [[100.0, 150.0], [320.0, 240.0], [500.0, 400.0]],
        dtype=jnp.float32,
    )
    depth = jnp.array([2.5, 3.0, 1.8], dtype=jnp.float32)
    world_points = camera.unproject(uv, depth=depth)
    reprojected_uv = camera.project(world_points)
    np.testing.assert_allclose(reprojected_uv, uv, atol=1e-4)

    # Batched roundtrip
    batched_cam = camera_module.Camera.create(
        rotation=jnp.broadcast_to(camera.rotation.value, (4, 3)),
        position=jnp.broadcast_to(camera.position.value, (4, 3)),
        focal_length=jnp.broadcast_to(camera.focal_length.value, (4, 2)),
        principal_point=jnp.broadcast_to(camera.principal_point.value, (4, 2)),
        image_size=jnp.broadcast_to(camera.image_size.value, (4, 2)),
        skew=jnp.full((4,), 0.75, dtype=jnp.float32),
        sharing=parameter_container.ParameterSharing.PER_FRAME,
    )
    batched_uv = jnp.broadcast_to(uv, (4, 3, 2))
    batched_depth = jnp.broadcast_to(depth, (4, 3))
    batched_world = batched_cam.unproject(batched_uv, depth=batched_depth)
    batched_reproj = batched_cam.project(batched_world)
    np.testing.assert_allclose(batched_reproj, batched_uv, atol=1e-4)

  def test_rays_from_coordinates(self):
    points_2d = jnp.array([[320.0, 240.0], [100.0, 150.0]], dtype=jnp.float32)
    origins, directions = self.camera_instance.rays_from_coordinates(points_2d)

    # Origins must equal camera position
    self.assertEqual(origins.shape, (2, 3))
    self.assertEqual(directions.shape, (2, 3))
    np.testing.assert_allclose(
        origins, np.broadcast_to(self.camera_instance.position.value, (2, 3))
    )

    # Directions should be unit vectors
    dir_norms = jnp.linalg.norm(directions, axis=-1)
    np.testing.assert_allclose(dir_norms, np.ones(2), atol=1e-5)

    # Principal ray at principal point should point along +Z in camera frame
    np.testing.assert_allclose(
        directions[0], np.array([0.0, 0.0, 1.0]), atol=1e-4
    )

    # Points along ray should match normalized unprojected directions.
    depth = 3.0
    unprojected = self.camera_instance.unproject(points_2d, depth=depth)
    expected_directions = (unprojected - origins) / jnp.linalg.norm(
        unprojected - origins, axis=-1, keepdims=True
    )
    np.testing.assert_allclose(directions, expected_directions, atol=1e-4)
    np.testing.assert_allclose(
        self.camera_instance.project(origins + depth * directions),
        points_2d,
        atol=1e-4,
    )

  def test_get_opencv_matrices_and_from_opencv_roundtrip(self):
    # Unbatched test
    rotation_vec = jnp.array([0.1, -0.2, 0.3], dtype=jnp.float32)
    position_vec = jnp.array([1.0, 2.0, -3.0], dtype=jnp.float32)
    focal_vec = jnp.array([600.0, 580.0], dtype=jnp.float32)
    principal_vec = jnp.array([315.0, 245.0], dtype=jnp.float32)
    skew_val = 0.5

    original_camera = camera_module.Camera.create(
        rotation=rotation_vec,
        position=position_vec,
        focal_length=focal_vec,
        principal_point=principal_vec,
        image_size=(640, 480),
        skew=skew_val,
    )

    world_to_camera, intrinsic_matrix = original_camera.get_opencv_matrices()
    self.assertEqual(world_to_camera.shape, (4, 4))
    self.assertEqual(intrinsic_matrix.shape, (3, 3))

    reconstructed_camera = camera_module.Camera.from_opencv(
        intrinsic_matrix=intrinsic_matrix,
        world_to_camera=world_to_camera,
        image_size=(640, 480),
    )

    np.testing.assert_allclose(
        reconstructed_camera.rotation.value,
        original_camera.rotation.value,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        reconstructed_camera.position.value,
        original_camera.position.value,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        reconstructed_camera.focal_length.value,
        original_camera.focal_length.value,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        reconstructed_camera.principal_point.value,
        original_camera.principal_point.value,
        atol=1e-5,
    )
    assert reconstructed_camera.skew is not None
    assert original_camera.skew is not None
    np.testing.assert_allclose(
        reconstructed_camera.skew.value, original_camera.skew.value, atol=1e-5
    )

    # Batched test
    batched_original = camera_module.Camera.create(
        rotation=jnp.tile(rotation_vec, (2, 1)),
        position=jnp.tile(position_vec, (2, 1)),
        focal_length=jnp.tile(focal_vec, (2, 1)),
        principal_point=jnp.tile(principal_vec, (2, 1)),
        image_size=jnp.tile(jnp.array([640, 480], dtype=jnp.int32), (2, 1)),
        skew=jnp.full((2,), skew_val),
        sharing=parameter_container.ParameterSharing.PER_FRAME,
    )
    w2c_batch, k_batch = batched_original.get_opencv_matrices()
    self.assertEqual(w2c_batch.shape, (2, 4, 4))
    self.assertEqual(k_batch.shape, (2, 3, 3))

    reconstructed_batched = camera_module.Camera.from_opencv(
        intrinsic_matrix=k_batch,
        world_to_camera=w2c_batch,
        image_size=(640, 480),
        sharing=parameter_container.ParameterSharing.PER_FRAME,
    )
    np.testing.assert_allclose(
        reconstructed_batched.rotation.value,
        batched_original.rotation.value,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        reconstructed_batched.position.value,
        batched_original.position.value,
        atol=1e-5,
    )

    # Invalid transform shape raises ValueError
    with self.assertRaises(ValueError):
      camera_module.Camera.from_opencv(
          intrinsic_matrix=intrinsic_matrix,
          world_to_camera=jnp.zeros((3, 3)),
          image_size=(640, 480),
      )
    with self.assertRaises(ValueError):
      camera_module.Camera.from_opencv(
          intrinsic_matrix=jnp.zeros((2, 2)),
          world_to_camera=world_to_camera,
          image_size=(640, 480),
      )

  def test_resolve_image_size_camera_precedence(self):
    resolved = camera_module.resolve_image_size(
        camera=self.camera_instance,
        image_size=(1280, 720),
    )
    self.assertEqual(resolved, (640, 480))

  def test_resolve_image_size_fallback_when_pending_or_none(self):
    self.assertEqual(
        camera_module.resolve_image_size(
            camera=pending.PENDING,
            image_size=(1280, 720),
        ),
        (1280, 720),
    )
    self.assertEqual(
        camera_module.resolve_image_size(
            camera=None,
            image_size=(800, 600),
        ),
        (800, 600),
    )

  def test_resolve_image_size_raises_when_missing(self):
    with self.assertRaises(ValueError):
      camera_module.resolve_image_size()
    with self.assertRaises(ValueError):
      camera_module.resolve_image_size(camera=pending.PENDING, image_size=None)

  def test_camera_create_rejects_both_rotation_and_orientation(self):
    with self.assertRaises(ValueError):
      camera_module.Camera.create(
          image_size=(640, 480),
          rotation=jnp.zeros((3,), dtype=jnp.float32),
          orientation=jnp.eye(3, dtype=jnp.float32),
      )

  def test_unproject_single_point_batched_depth(self):
    batched_cam = camera_module.Camera.create(
        rotation=jnp.zeros((4, 3), dtype=jnp.float32),
        position=jnp.zeros((4, 3), dtype=jnp.float32),
        focal_length=jnp.full((4, 2), 500.0, dtype=jnp.float32),
        principal_point=jnp.full((4, 2), 320.0, dtype=jnp.float32),
        image_size=jnp.tile(jnp.array([640, 480], dtype=jnp.int32), (4, 1)),
        sharing=parameter_container.ParameterSharing.PER_FRAME,
    )
    single_point = jnp.array([[320.0, 240.0]], dtype=jnp.float32)
    depth_unexpanded = jnp.array(
        [[2.0], [3.0], [4.0], [5.0]], dtype=jnp.float32
    )
    world_unexpanded = batched_cam.unproject(
        single_point, depth=depth_unexpanded
    )
    self.assertEqual(world_unexpanded.shape, (4, 1, 3))
    np.testing.assert_allclose(
        world_unexpanded[:, 0, 2], np.array([2.0, 3.0, 4.0, 5.0]), atol=1e-4
    )

    depth_expanded = depth_unexpanded[..., jnp.newaxis]
    world_expanded = batched_cam.unproject(single_point, depth=depth_expanded)
    self.assertEqual(world_expanded.shape, (4, 1, 3))
    np.testing.assert_allclose(world_expanded, world_unexpanded, atol=1e-4)

    # Extra leading batch dimension with num_points == 1 should not be squeezed.
    depth_extra_batch = jnp.full((2, 1, 1), 3.0, dtype=jnp.float32)
    world_extra = batched_cam.unproject(single_point, depth=depth_extra_batch)
    self.assertEqual(world_extra.shape, (2, 4, 1, 3))

  def test_mixed_sharing_and_update_alignment(self):
    mixed_cam = camera_module.Camera.create(
        rotation=jnp.zeros((3, 3), dtype=jnp.float32),
        position=jnp.zeros((3, 3), dtype=jnp.float32),
        focal_length=jnp.full((2, 2), 500.0, dtype=jnp.float32),
        principal_point=jnp.full((2, 2), 320.0, dtype=jnp.float32),
        image_size=jnp.tile(jnp.array([640, 480], dtype=jnp.float32), (2, 1)),
        sharing=parameter_container.ParameterSharing.PER_FRAME,
        intrinsics_sharing=parameter_container.ParameterSharing.PER_VIEW,
    )
    self.assertEqual(mixed_cam.shape, (1, 3, 2))
    projected = mixed_cam.project(
        jnp.array([[[[0.0, 0.0, 2.0]]]], dtype=jnp.float32)
    )
    self.assertEqual(projected.shape, (1, 3, 2, 1, 2))

    # Updating one PER_FRAME parameter canonicalizes it to (1, F, 1, 3);
    # broadcasting with un-updated image_size (F, 2) must stay (1, F, 1).
    frame_cam = camera_module.Camera.create(
        rotation=jnp.zeros((3, 3), dtype=jnp.float32),
        position=jnp.zeros((3, 3), dtype=jnp.float32),
        focal_length=jnp.full((3, 2), 500.0, dtype=jnp.float32),
        principal_point=jnp.full((3, 2), 320.0, dtype=jnp.float32),
        image_size=jnp.tile(jnp.array([640, 480], dtype=jnp.float32), (3, 1)),
        sharing=parameter_container.ParameterSharing.PER_FRAME,
    )
    updated_cam = frame_cam.update(
        position=jnp.ones((1, 3, 1, 3), dtype=jnp.float32)
    )
    self.assertEqual(updated_cam.shape, (1, 3, 1))

  def test_create_mask_validate_succeeds(self):
    mask_cam = self.camera_instance.create_mask()
    mask_cam.validate()

  def test_focal_length_rejects_ambiguous_unpadded_arrays(self):
    with self.assertRaises(ValueError):
      camera_module.Camera.create(
          image_size=(640, 480),
          focal_length=jnp.array([500.0, 600.0, 700.0], dtype=jnp.float32),
          sharing=parameter_container.ParameterSharing.PER_FRAME,
      )
    with self.assertRaises(ValueError):
      camera_module.Camera.create(
          image_size=(640, 480),
          focal_length=jnp.full((4, 3), 500.0, dtype=jnp.float32),
          sharing=parameter_container.ParameterSharing.PER_FRAME_VIEW,
      )
    stereo_cam = camera_module.Camera.create(
        image_size=jnp.tile(jnp.array([640, 480], dtype=jnp.float32), (2, 1)),
        focal_length=jnp.array([[500.0], [600.0]], dtype=jnp.float32),
        sharing=parameter_container.ParameterSharing.PER_VIEW,
    )
    np.testing.assert_allclose(
        stereo_cam.focal_length.value,
        np.array([[500.0, 500.0], [600.0, 600.0]], dtype=np.float32),
    )

  def test_compact_per_frame_camera_aligns_against_canonical_points(self):
    frame_cam = camera_module.Camera.create(
        rotation=jnp.zeros((4, 3), dtype=jnp.float32),
        position=jnp.zeros((4, 3), dtype=jnp.float32),
        focal_length=jnp.full((4, 2), 500.0, dtype=jnp.float32),
        principal_point=jnp.full((4, 2), 320.0, dtype=jnp.float32),
        image_size=jnp.tile(jnp.array([640, 480], dtype=jnp.float32), (4, 1)),
        sharing=parameter_container.ParameterSharing.PER_FRAME,
    )
    # Monocular canonical (P=1, F=4, U=1, N=5, 3) must stay (1, 4, 1, 5, 2).
    mono_points = (
        jnp.zeros((1, 4, 1, 5, 3), dtype=jnp.float32).at[..., 2].set(2.0)
    )
    mono_proj = frame_cam.project(mono_points)
    self.assertEqual(mono_proj.shape, (1, 4, 1, 5, 2))
    mono_origins, mono_dirs = frame_cam.rays_from_coordinates(mono_proj)
    self.assertEqual(mono_origins.shape, (1, 4, 1, 5, 3))
    self.assertEqual(mono_dirs.shape, (1, 4, 1, 5, 3))
    mono_unproj = frame_cam.unproject(mono_proj, depth=2.0)
    self.assertEqual(mono_unproj.shape, (1, 4, 1, 5, 3))

    # Multi-view canonical (P=1, F=4, U=3, N=5, 3) must broadcast cleanly.
    mv_points = (
        jnp.zeros((1, 4, 3, 5, 3), dtype=jnp.float32).at[..., 2].set(2.0)
    )
    mv_proj = frame_cam.project(mv_points)
    self.assertEqual(mv_proj.shape, (1, 4, 3, 5, 2))
    mv_unproj = frame_cam.unproject(mv_proj, depth=2.0)
    self.assertEqual(mv_unproj.shape, (1, 4, 3, 5, 3))

    # Unbatched 2D points paired with 3D canonical depth (P=1, F=4, U=3, N=5)
    # must align the compact PER_FRAME camera identically in unproject and
    # rays_from_coordinates.
    unbatched_pts = jnp.full((5, 2), 320.0, dtype=jnp.float32)
    canonical_depth = jnp.full((1, 4, 3, 5), 2.0, dtype=jnp.float32)
    depth_shifted_unproj = frame_cam.unproject(
        unbatched_pts, depth=canonical_depth
    )
    self.assertEqual(depth_shifted_unproj.shape, (1, 4, 3, 5, 3))
    np.testing.assert_allclose(depth_shifted_unproj[..., 2], 2.0, atol=1e-5)


if __name__ == "__main__":
  absltest.main()
