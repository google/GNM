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

import tempfile

from absl.testing import absltest
from absl.testing import parameterized
from gnm import gnm_specs
from gnm.prediction.models import catalog
from gnm.prediction.models import model_loader
from gnm.prediction.models import prediction_test_utils
from gnm.prediction.models import test_versions
from gnm.prediction.predictors.backends import tflite
from gnm.shape import gnm_shape_specs
import numpy as np

remote_loader = model_loader


class PredictionTestUtilsTest(parameterized.TestCase):

  def test_create_fake_landmark_tflite_dir(self) -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
      tflite_dir = prediction_test_utils.create_fake_landmark_tflite_dir(
          temp_dir,
          signature='face_dense_599',
          num_landmarks=16,
          roi_size=(32, 32),
          static_batch_size=1,
      )
      self.assertTrue((tflite_dir / 'model.tflite').is_file())
      self.assertTrue((tflite_dir / 'metadata.json').is_file())
      self.assertFalse((tflite_dir / 'saved_model.pb').exists())
      loaded = model_loader.load_checkpoint_from_directory(tflite_dir)
      inputs = {'image': np.zeros((1, 32, 32, 3), dtype=np.uint8)}
      outputs = loaded.backend(inputs, signature='face_dense_599')
      self.assertIn('landmarks_pixel', outputs)
      self.assertEqual(outputs['landmarks_pixel'].shape, (1, 16, 2))

  def test_create_fake_gmr_tflite_dir(self) -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
      gmr_dir = prediction_test_utils.create_fake_gmr_tflite_dir(
          temp_dir,
          gnm_version=test_versions.GMR_SHAPE_VERSION,
          gnm_variant=gnm_shape_specs.GNMShapeVariant.HEAD,
          roi_size=(64, 64),
          prefixed_output_keys=True,
      )
      self.assertTrue((gmr_dir / 'model.tflite').is_file())
      self.assertTrue((gmr_dir / 'metadata.json').is_file())
      self.assertFalse((gmr_dir / 'saved_model.pb').exists())
      loaded = model_loader.load_checkpoint_from_directory(gmr_dir)
      inputs = {
          'color_image': np.zeros((2, 64, 64, 3), dtype=np.uint8),
          'camera_to_image': (
              np.broadcast_to(np.eye(3, dtype=np.float32), (2, 3, 3)).copy()
          ),
      }
      outputs = loaded.backend(
          inputs, signature='inference_with_camera_to_image'
      )
      self.assertIn('gmr.identity.coefficients', outputs)
      self.assertEqual(outputs['gmr.identity.coefficients'].shape, (2, 325))
      self.assertIn('gmr.expression.coefficients', outputs)
      self.assertEqual(outputs['gmr.expression.coefficients'].shape, (2, 141))
      self.assertIn('gmr.rotations.rotmats', outputs)
      self.assertEqual(outputs['gmr.rotations.rotmats'].shape, (2, 5, 3, 3))
      self.assertIn('gmr.translation.camera', outputs)
      self.assertEqual(outputs['gmr.translation.camera'].shape, (2, 3))

  def test_use_mock_remote_prediction_models_context_manager(self) -> None:
    with prediction_test_utils.UseMockRemotePredictionModels():
      loaded_landmarks = remote_loader.load_landmark_checkpoint_from_remote(
          gnm_specs.GNMMajorVersion.V4,
          gnm_shape_specs.GNMShapeVariant.HEAD,
          catalog.LandmarkModelPreset.VIT_LARGE,
      )
      self.assertEqual(
          loaded_landmarks.metadata.default_signature, 'serving_default'
      )
      loaded_small = remote_loader.load_landmark_checkpoint_from_remote(
          gnm_specs.GNMMajorVersion.V4,
          gnm_shape_specs.GNMShapeVariant.HEAD,
          catalog.LandmarkModelPreset.EDGE_XXS,
      )
      self.assertEqual(
          loaded_small.metadata.default_signature, 'serving_default'
      )
      loaded_gmr = remote_loader.load_gmr_checkpoint_from_remote(
          test_versions.GMR_MAJOR_VERSION,
          gnm_shape_specs.GNMShapeVariant.HEAD,
          catalog.GMRModelPreset.VIT_LARGE,
      )
      self.assertEqual(loaded_gmr.metadata.default_signature, 'inference')

  def test_use_mock_remote_prediction_models_accepts_options(self) -> None:
    with prediction_test_utils.UseMockRemotePredictionModels():
      loaded_landmarks = remote_loader.load_landmark_checkpoint_from_remote(
          gnm_specs.GNMMajorVersion.V4,
          gnm_shape_specs.GNMShapeVariant.HEAD,
          catalog.LandmarkModelPreset.VIT_LARGE,
          accelerator='cpu',
      )
      self.assertEqual(
          loaded_landmarks.metadata.default_signature, 'serving_default'
      )
      loaded_gmr = remote_loader.load_gmr_checkpoint_from_remote(
          test_versions.GMR_MAJOR_VERSION,
          gnm_shape_specs.GNMShapeVariant.HEAD,
          catalog.GMRModelPreset.VIT_LARGE,
          backend_options=tflite.TFLiteOptions(num_threads=4),
      )
      self.assertEqual(loaded_gmr.metadata.default_signature, 'inference')


class MockRemotePredictionModelsTestCaseSubclassTest(
    prediction_test_utils.MockRemotePredictionModelsTestCase
):

  def test_mock_remote_fixtures_available(self) -> None:
    loaded = remote_loader.load_landmark_checkpoint_from_remote(
        gnm_specs.GNMMajorVersion.V4,
        gnm_shape_specs.GNMShapeVariant.HEAD,
        catalog.LandmarkModelPreset.VIT_LARGE,
    )
    self.assertIsNotNone(loaded)
    self.assertEqual(loaded.metadata.default_signature, 'serving_default')


if __name__ == '__main__':
  absltest.main()
