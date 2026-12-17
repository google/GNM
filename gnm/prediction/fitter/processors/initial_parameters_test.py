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

from absl.testing import absltest
from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import landmarks as landmarks_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter.processors import initial_parameters
from gnm.shape import gnm_numpy
import numpy as np


class SyntheticGNMModel:
  """Synthetic GNM shape model for testing."""

  def __init__(self) -> None:
    self.identity_dim: int = 10
    self.expression_dim: int = 5
    self.num_joints: int = 4


class InitialParametersTest(absltest.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.gnm_np = cast(gnm_numpy.GNM, SyntheticGNMModel())

  def test_gnm_parameters_seed_processor_defaults_with_collection(self) -> None:
    landmarks = landmarks_module.Landmarks.create(
        points=np.zeros((2, 3, 1, 10, 2), dtype=np.float32)
    )
    col = collection_module.Collection.create(landmarks=landmarks)
    params = param_module.FittingParameters.create()

    proc = initial_parameters.GNMParametersSeedProcessor.from_default(
        gnm_np=self.gnm_np,
        sharing=param_module.GNMSharing(
            identity=parameter_container.ParameterSharing.PER_PERSON,
            expression=parameter_container.ParameterSharing.PER_PERSON_FRAME,
            rotations=parameter_container.ParameterSharing.PER_PERSON_FRAME,
            translation=parameter_container.ParameterSharing.PER_PERSON_FRAME,
        ),
    )
    out_col, out_params = proc.process(col, params)

    self.assertIs(out_col, col)
    gnm_p = pending.require(out_params.gnm, "gnm")
    self.assertEqual(gnm_p.identity.value.shape, (2, 1, 1, 10))
    self.assertEqual(gnm_p.expression.value.shape, (2, 3, 1, 5))
    self.assertEqual(gnm_p.rotations.value.shape, (2, 3, 1, 4, 3))
    self.assertEqual(gnm_p.translation.value.shape, (2, 3, 1, 3))
    self.assertTrue(gnm_p.identity.optimize)

  def test_gnm_parameters_seed_processor_empty_collection_raises(
      self,
  ) -> None:
    col = collection_module.Collection.create()
    params = param_module.FittingParameters.create()

    proc = initial_parameters.GNMParametersSeedProcessor.from_default(
        gnm_np=self.gnm_np,
    )
    with self.assertRaises(ValueError):
      proc.process(col, params)

  def test_gnm_parameters_seed_processor_with_known_parameters(self) -> None:
    col = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(
            points=np.zeros((2, 4, 1, 10, 2), dtype=np.float32)
        )
    )
    params = param_module.FittingParameters.create()

    known = param_module.GNMParameters(
        identity=parameter_container.Parameter.create(
            np.ones((2, 1, 1, 10), dtype=np.float32),
            sharing=parameter_container.ParameterSharing.PER_PERSON,
            semantic_rank=1,
        ),
        expression=parameter_container.Parameter.create(
            np.ones((2, 4, 1, 5), dtype=np.float32),
            sharing=parameter_container.ParameterSharing.PER_PERSON_FRAME,
            semantic_rank=1,
        ),
        rotations=parameter_container.Parameter.create(
            np.ones((2, 4, 1, 4, 3), dtype=np.float32),
            sharing=parameter_container.ParameterSharing.PER_PERSON_FRAME,
            semantic_rank=2,
        ),
        translation=parameter_container.Parameter.create(
            np.ones((2, 4, 1, 3), dtype=np.float32),
            sharing=parameter_container.ParameterSharing.PER_PERSON_FRAME,
            semantic_rank=1,
        ),
    )

    proc = initial_parameters.GNMParametersSeedProcessor.from_known(
        known_parameters=known,
    )
    _, out_params = proc.process(col, params)

    gnm_p = pending.require(out_params.gnm, "gnm")
    self.assertEqual(gnm_p.identity.value.shape, (2, 1, 1, 10))
    self.assertEqual(gnm_p.expression.value.shape, (2, 4, 1, 5))
    self.assertTrue(np.allclose(gnm_p.identity.value, 1.0))

  def test_camera_seed_processor_defaults_missing_image_raises(self) -> None:
    col = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(
            points=np.zeros((1, 1, 1, 5, 2), dtype=np.float32)
        )
    )
    params = param_module.FittingParameters.create()

    proc = initial_parameters.CameraSeedProcessor.from_default(
        optimize_position=True,
    )
    with self.assertRaises(ValueError):
      proc.process(col, params)

  def test_camera_seed_processor_with_collection_image(self) -> None:
    image = np.zeros((1, 2, 1, 480, 640, 3), dtype=np.uint8)
    col = collection_module.Collection.create(image=image)
    params = param_module.FittingParameters.create()

    proc = initial_parameters.CameraSeedProcessor.from_default(
        sharing=param_module.CameraSharing(
            intrinsics=parameter_container.ParameterSharing.PER_FRAME,
            extrinsics=parameter_container.ParameterSharing.PER_FRAME,
        )
    )
    _, out_params = proc.process(col, params)

    cam = pending.require(out_params.camera, "camera")
    self.assertEqual(cam.image_size.value.shape, (1, 2, 1, 2))
    self.assertTrue(np.allclose(cam.image_size.value[0, 0, 0], [640.0, 480.0]))
    self.assertTrue(
        np.allclose(cam.focal_length.value[0, 0, 0], [640.0, 640.0])
    )
    self.assertTrue(cam.focal_length.optimize)

  def test_camera_seed_processor_with_known_camera(self) -> None:
    known = camera_module.Camera.create(
        image_size=(500, 400),
        focal_length=600.0,
        principal_point=(250.0, 200.0),
        optimize_rotation=True,
    )
    col = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(
            points=np.zeros((1, 1, 1, 5, 2), dtype=np.float32)
        )
    )
    params = param_module.FittingParameters.create()

    proc = initial_parameters.CameraSeedProcessor.from_known(
        known_camera=known,
    )
    _, out_params = proc.process(col, params)

    cam = pending.require(out_params.camera, "camera")
    self.assertTrue(cam.rotation.optimize)
    self.assertFalse(cam.focal_length.optimize)
    self.assertTrue(
        np.allclose(cam.focal_length.value[0, 0, 0], [600.0, 600.0])
    )

  def test_camera_seed_processor_empty_collection_raises(self) -> None:
    col = collection_module.Collection.create()
    params = param_module.FittingParameters.create()
    proc = initial_parameters.CameraSeedProcessor.from_default()
    with self.assertRaises(ValueError):
      proc.process(col, params)

  def test_camera_seed_processor_optimize_focal_length_defaults_and_overrides(
      self,
  ) -> None:
    col = collection_module.Collection.create(
        image=np.zeros((1, 1, 1, 400, 500, 3), dtype=np.uint8),
        landmarks=landmarks_module.Landmarks.create(
            points=np.zeros((1, 1, 1, 5, 2), dtype=np.float32)
        ),
    )
    params = param_module.FittingParameters.create()

    proc_default = initial_parameters.CameraSeedProcessor.from_default()
    _, out_default = proc_default.process(col, params)
    cam_default = pending.require(out_default.camera, "camera")
    self.assertTrue(cam_default.focal_length.optimize)

    proc_explicit_false = initial_parameters.CameraSeedProcessor.from_default(
        optimize_focal_length=False
    )
    _, out_explicit_false = proc_explicit_false.process(col, params)
    cam_explicit_false = pending.require(out_explicit_false.camera, "camera")
    self.assertFalse(cam_explicit_false.focal_length.optimize)

    known = camera_module.Camera.create(
        image_size=(500, 400),
        focal_length=600.0,
        principal_point=(250.0, 200.0),
    )
    proc_known_default = initial_parameters.CameraSeedProcessor.from_known(
        known_camera=known
    )
    _, out_known_default = proc_known_default.process(col, params)
    cam_known_default = pending.require(out_known_default.camera, "camera")
    self.assertFalse(cam_known_default.focal_length.optimize)

    known_opt = camera_module.Camera.create(
        image_size=(500, 400),
        focal_length=600.0,
        principal_point=(250.0, 200.0),
        optimize_focal_length=True,
    )
    proc_known_true = initial_parameters.CameraSeedProcessor.from_known(
        known_camera=known_opt,
    )
    _, out_known_true = proc_known_true.process(col, params)
    cam_known_true = pending.require(out_known_true.camera, "camera")
    self.assertTrue(cam_known_true.focal_length.optimize)

  def test_camera_seed_processor_independent_images_from_default(
      self,
  ) -> None:
    landmarks = landmarks_module.Landmarks.create(
        points=np.zeros((3, 1, 1, 10, 2), dtype=np.float32)
    )
    image = np.zeros((3, 1, 1, 480, 640, 3), dtype=np.uint8)
    col = collection_module.Collection.create(landmarks=landmarks, image=image)
    params = param_module.FittingParameters.create()

    proc = initial_parameters.CameraSeedProcessor.from_default(
        sharing=param_module.CameraSharing(
            intrinsics=parameter_container.ParameterSharing.PER_PERSON,
            extrinsics=parameter_container.ParameterSharing.PER_VIEW,
        ),
    )
    _, out_params = proc.process(col, params)
    cam = pending.require(out_params.camera, "camera")

    self.assertEqual(cam.image_size.value.shape, (3, 1, 1, 2))
    self.assertEqual(cam.focal_length.value.shape, (3, 1, 1, 2))
    self.assertEqual(cam.rotation.value.shape, (1, 1, 1, 3))
    self.assertEqual(cam.position.value.shape, (1, 1, 1, 3))
    self.assertTrue(np.allclose(cam.image_size.value[0, 0, 0], [640.0, 480.0]))

  def test_camera_seed_processor_independent_images_known_camera_per_person(
      self,
  ) -> None:
    landmarks = landmarks_module.Landmarks.create(
        points=np.zeros((3, 1, 1, 10, 2), dtype=np.float32)
    )
    col = collection_module.Collection.create(landmarks=landmarks)
    params = param_module.FittingParameters.create()
    known = camera_module.Camera.create(
        image_size=(640, 480),
        focal_length=500.0,
    )

    proc = initial_parameters.CameraSeedProcessor.from_known(
        known_camera=known,
        sharing=param_module.CameraSharing(
            intrinsics=parameter_container.ParameterSharing.PER_PERSON,
            extrinsics=parameter_container.ParameterSharing.PER_VIEW,
        ),
    )
    _, out_params = proc.process(col, params)
    cam = pending.require(out_params.camera, "camera")

    self.assertEqual(cam.focal_length.value.shape, (3, 1, 1, 2))
    self.assertEqual(cam.rotation.value.shape, (1, 1, 1, 3))
    self.assertEqual(cam.position.value.shape, (1, 1, 1, 3))
    self.assertTrue(
        np.allclose(cam.focal_length.value[0, 0, 0], [500.0, 500.0])
    )

  def test_camera_seed_processor_from_known_preserves_sharing(self) -> None:
    image = np.zeros((1, 2, 1, 480, 640, 3), dtype=np.uint8)
    col = collection_module.Collection.create(image=image)
    params = param_module.FittingParameters.create()
    known = camera_module.Camera.create(
        image_size=(640, 480),
        sharing=parameter_container.ParameterSharing.PER_FRAME,
        intrinsics_sharing=parameter_container.ParameterSharing.PER_FRAME,
    )
    proc = initial_parameters.CameraSeedProcessor.from_known(known_camera=known)
    _, out_params = proc.process(col, params)
    cam = pending.require(out_params.camera, "camera")
    self.assertEqual(
        cam.rotation.sharing, parameter_container.ParameterSharing.PER_FRAME
    )
    self.assertEqual(
        cam.focal_length.sharing, parameter_container.ParameterSharing.PER_FRAME
    )
    self.assertEqual(cam.rotation.value.shape, (1, 2, 1, 3))


if __name__ == "__main__":
  absltest.main()
