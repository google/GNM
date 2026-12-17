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

from collections.abc import Mapping
import json
import tempfile
from typing import Self, cast
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
from gnm import gnm_specs
from gnm.prediction.models import catalog
from gnm.prediction.models import model_loader
from gnm.prediction.models import oss_model_loaders
from gnm.prediction.models import prediction_test_utils
from gnm.prediction.models import test_versions
from gnm.prediction.predictors.backends import base as backends_base
from gnm.prediction.predictors.backends import tflite
from gnm.shape import gnm_shape_specs
import numpy as np


class _CustomFakeBackend(backends_base.InferenceBackend):
  """Mock backend for custom backend_cls testing."""

  def __init__(
      self,
      path: epath.Path,
      options: backends_base.BackendOptions | None = None,
  ) -> None:
    self.path = path
    self.options = options

  @classmethod
  def from_path(
      cls,
      path: epath.PathLike,
      *,
      options: backends_base.BackendOptions | None = None,
  ) -> Self:
    return cls(epath.Path(path), options=options)

  def __call__(
      self, inputs: Mapping[str, np.ndarray], *, signature: str
  ) -> dict[str, np.ndarray]:
    del inputs, signature
    return {}

  @property
  def signature_names(self) -> tuple[str, ...]:
    return ('custom_signature',)

  def get_input_spec(
      self, *, signature: str
  ) -> Mapping[str, backends_base.ArraySpec]:
    del signature
    return {}

  def get_output_spec(
      self, *, signature: str
  ) -> Mapping[str, backends_base.ArraySpec]:
    del signature
    return {}


class ModelLoaderTest(parameterized.TestCase):

  def test_load_flat_landmark_tflite(self) -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
      checkpoint_path = prediction_test_utils.create_fake_landmark_tflite_dir(
          temp_dir,
          signature='face_dense_599',
          num_landmarks=16,
          roi_size=(32, 32),
      )
      loaded = model_loader.load_checkpoint_from_directory(checkpoint_path)
      self.assertEqual(loaded.checkpoint_dir, checkpoint_path)
      self.assertEqual(loaded.metadata.default_signature, 'face_dense_599')
      self.assertLen(loaded.metadata.signatures, 2)
      sig_names = [group.signature_name for group in loaded.metadata.signatures]
      self.assertIn('face_dense_599', sig_names)
      self.assertIn('serving_default', sig_names)
      primary_sig = next(
          group
          for group in loaded.metadata.signatures
          if group.signature_name == 'face_dense_599'
      )
      self.assertEqual(primary_sig.required_arguments, ('image',))
      self.assertLen(primary_sig.tasks, 1)
      self.assertEqual(primary_sig.tasks[0].name, 'landmarks')
      landmarks_task = primary_sig.tasks[0].landmarks
      self.assertIsNotNone(landmarks_task)
      assert landmarks_task is not None
      self.assertEqual(landmarks_task.coordinates_key, 'landmarks_pixel')
      self.assertEqual(landmarks_task.variances_key, 'landmarks_variances')
      self.assertEqual(
          loaded.backend.get_input_spec(signature='face_dense_599'),
          {
              'image': backends_base.ArraySpec(
                  shape=(1, 32, 32, 3), dtype=np.dtype(np.uint8)
              )
          },
      )
      output_spec = loaded.backend.get_output_spec(signature='face_dense_599')
      self.assertIn('landmarks_pixel', output_spec)
      self.assertEqual(
          output_spec['landmarks_pixel'].dtype, np.dtype(np.float32)
      )

  def test_load_structured_gmr_tflite_with_reconciliation(self) -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
      checkpoint_path = prediction_test_utils.create_fake_gmr_tflite_dir(
          temp_dir,
          gnm_version=test_versions.GMR_SHAPE_VERSION,
          gnm_variant=gnm_shape_specs.GNMShapeVariant.HEAD,
          prefixed_output_keys=True,
      )
      loaded = model_loader.load_checkpoint_from_directory(checkpoint_path)
      self.assertEqual(loaded.metadata.default_signature, 'inference')
      sig_map = {
          group.signature_name: group for group in loaded.metadata.signatures
      }
      self.assertIn('inference', sig_map)
      self.assertIn('inference_with_camera_to_image', sig_map)
      gmr_task = sig_map['inference_with_camera_to_image'].tasks[0].gmr
      self.assertIsNotNone(gmr_task)
      assert gmr_task is not None
      self.assertEqual(gmr_task.identity_key, 'gmr.identity.coefficients')
      self.assertEqual(gmr_task.expression_key, 'gmr.expression.coefficients')
      self.assertEqual(gmr_task.rotations_key, 'gmr.rotations.rotmats')
      self.assertEqual(gmr_task.translation_key, 'gmr.translation.camera')

  def test_load_structured_gmr_tflite_without_prefix_keeps_keys(
      self,
  ) -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
      checkpoint_path = prediction_test_utils.create_fake_gmr_tflite_dir(
          temp_dir,
          gnm_version=test_versions.GMR_SHAPE_VERSION,
          gnm_variant=gnm_shape_specs.GNMShapeVariant.HEAD,
          prefixed_output_keys=False,
      )
      loaded = model_loader.load_checkpoint_from_directory(checkpoint_path)
      sig_map = {
          group.signature_name: group for group in loaded.metadata.signatures
      }
      gmr_task = sig_map['inference_with_camera_to_image'].tasks[0].gmr
      self.assertIsNotNone(gmr_task)
      assert gmr_task is not None
      self.assertEqual(gmr_task.identity_key, 'identity.coefficients')
      self.assertEqual(gmr_task.expression_key, 'expression.coefficients')
      self.assertEqual(gmr_task.rotations_key, 'rotations.rotmats')
      self.assertEqual(gmr_task.translation_key, 'translation.camera')

  def test_load_with_backend_cls_override(self) -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
      checkpoint_dir = epath.Path(temp_dir)
      (checkpoint_dir / 'metadata.json').write_text(
          '{"roi_info": {}, "signatures": [], "default_signature":'
          ' "custom_signature"}',
          encoding='utf-8',
      )
      loaded = model_loader.load_checkpoint_from_directory(
          checkpoint_dir, backend_cls=_CustomFakeBackend
      )
      self.assertIsInstance(loaded.backend, _CustomFakeBackend)
      self.assertEqual(loaded.metadata.default_signature, 'custom_signature')

  def test_file_not_found_on_missing_dir(self) -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
      missing_dir = epath.Path(temp_dir) / 'nonexistent'
      with self.assertRaises(FileNotFoundError):
        model_loader.load_checkpoint_from_directory(missing_dir)

  def test_file_not_found_on_missing_metadata(self) -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
      empty_dir = epath.Path(temp_dir)
      with self.assertRaises(FileNotFoundError):
        model_loader.load_checkpoint_from_directory(empty_dir)

  def test_value_error_on_unknown_model_format(self) -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
      checkpoint_dir = epath.Path(temp_dir)
      (checkpoint_dir / 'metadata.json').write_text(
          '{"roi_info": {}, "signatures": []}', encoding='utf-8'
      )
      with self.assertRaisesRegex(ValueError, r'Expected a single \*\.tflite'):
        model_loader.load_checkpoint_from_directory(checkpoint_dir)

  def test_value_error_on_saved_model_without_backend_override(self) -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
      checkpoint_dir = epath.Path(temp_dir)
      (checkpoint_dir / 'metadata.json').write_text(
          '{"roi_info": {}, "signatures": []}', encoding='utf-8'
      )
      (checkpoint_dir / 'saved_model.pb').write_bytes(b'fake')
      with self.assertRaisesRegex(ValueError, r'Expected a single \*\.tflite'):
        model_loader.load_checkpoint_from_directory(checkpoint_dir)

  def test_malformed_metadata_fails_before_instantiating_backend(self) -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
      checkpoint_dir = epath.Path(temp_dir)
      (checkpoint_dir / 'metadata.json').write_text('{bad', encoding='utf-8')
      mock_backend_cls = mock.MagicMock(spec=backends_base.InferenceBackend)
      with self.assertRaises(json.JSONDecodeError):
        model_loader.load_checkpoint_from_directory(
            checkpoint_dir, backend_cls=mock_backend_cls
        )
      mock_backend_cls.from_path.assert_not_called()

  def test_load_landmark_checkpoint_from_remote_forwards_args(self) -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
      checkpoint_path = prediction_test_utils.create_fake_landmark_tflite_dir(
          epath.Path(temp_dir) / 'ckpt',
          signature='face_dense_599',
          num_landmarks=16,
          roi_size=(32, 32),
      )
      expected_spec = catalog.get_landmark_model_spec(
          gnm_specs.GNMMajorVersion.V4,
          gnm_shape_specs.GNMShapeVariant.HEAD,
          catalog.LandmarkModelPreset.VIT_LARGE,
          source=gnm_shape_specs.GNMRemoteSource.HUGGING_FACE,
      )
      with mock.patch.object(
          oss_model_loaders,
          'resolve_remote_checkpoint_dir',
          return_value=checkpoint_path,
      ) as mock_resolve:
        loaded = model_loader.load_landmark_checkpoint_from_remote(
            gnm_specs.GNMMajorVersion.V4,
            gnm_shape_specs.GNMShapeVariant.HEAD,
            catalog.LandmarkModelPreset.VIT_LARGE,
            source=gnm_shape_specs.GNMRemoteSource.HUGGING_FACE,
            cache_dir=temp_dir,
            force_download=True,
        )
      mock_resolve.assert_called_once_with(
          expected_spec,
          cache_dir=temp_dir,
          force_download=True,
      )
      self.assertEqual(loaded.checkpoint_dir, checkpoint_path)
      self.assertEqual(loaded.metadata.default_signature, 'face_dense_599')

  def test_load_gmr_checkpoint_from_remote_forwards_args(self) -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
      checkpoint_path = prediction_test_utils.create_fake_gmr_tflite_dir(
          epath.Path(temp_dir) / 'ckpt',
          gnm_version=test_versions.GMR_SHAPE_VERSION,
          gnm_variant=gnm_shape_specs.GNMShapeVariant.HEAD,
      )
      expected_spec = catalog.get_gmr_model_spec(
          test_versions.GMR_MAJOR_VERSION,
          gnm_shape_specs.GNMShapeVariant.HEAD,
          catalog.GMRModelPreset.VIT_LARGE,
          source=gnm_shape_specs.GNMRemoteSource.KAGGLE,
      )
      with mock.patch.object(
          oss_model_loaders,
          'resolve_remote_checkpoint_dir',
          return_value=checkpoint_path,
      ) as mock_resolve:
        loaded = model_loader.load_gmr_checkpoint_from_remote(
            test_versions.GMR_MAJOR_VERSION,
            gnm_shape_specs.GNMShapeVariant.HEAD,
            catalog.GMRModelPreset.VIT_LARGE,
            source=gnm_shape_specs.GNMRemoteSource.KAGGLE,
            cache_dir=temp_dir,
            force_download=True,
        )
      mock_resolve.assert_called_once_with(
          expected_spec,
          cache_dir=temp_dir,
          force_download=True,
      )
      self.assertEqual(loaded.checkpoint_dir, checkpoint_path)
      self.assertEqual(loaded.metadata.default_signature, 'inference')

  def test_load_landmark_checkpoint_from_remote_unregistered_raises(
      self,
  ) -> None:
    with self.assertRaisesRegex(ValueError, 'No landmark model found'):
      model_loader.load_landmark_checkpoint_from_remote(
          gnm_specs.GNMMajorVersion.V4,
          cast(gnm_shape_specs.GNMShapeVariant, 'unregistered'),
      )

  def test_load_gmr_checkpoint_from_remote_unregistered_raises(self) -> None:
    with self.assertRaisesRegex(ValueError, 'No GMR model found'):
      model_loader.load_gmr_checkpoint_from_remote(
          test_versions.GMR_MAJOR_VERSION,
          cast(gnm_shape_specs.GNMShapeVariant, 'unregistered'),
      )

  def test_load_tflite_forwards_accelerator(self) -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
      checkpoint_path = prediction_test_utils.create_fake_landmark_tflite_dir(
          temp_dir,
          signature='face_dense_599',
          num_landmarks=16,
          roi_size=(32, 32),
      )
      with mock.patch.object(
          tflite.TFLiteBackend,
          'from_path',
          wraps=tflite.TFLiteBackend.from_path,
      ) as mock_from_path:
        loaded = model_loader.load_checkpoint_from_directory(
            checkpoint_path, accelerator='cpu'
        )
      expected_options = backends_base.BackendOptions(
          accelerator=backends_base.Accelerator.CPU
      )
      mock_from_path.assert_called_once_with(
          checkpoint_path, options=expected_options
      )
      self.assertIsInstance(loaded.backend, tflite.TFLiteBackend)

  def test_load_tflite_forwards_backend_options(self) -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
      checkpoint_path = prediction_test_utils.create_fake_landmark_tflite_dir(
          temp_dir,
          signature='face_dense_599',
          num_landmarks=16,
          roi_size=(32, 32),
      )
      options = tflite.TFLiteOptions(num_threads=4)
      with mock.patch.object(
          tflite.TFLiteBackend,
          'from_path',
          wraps=tflite.TFLiteBackend.from_path,
      ) as mock_from_path:
        loaded = model_loader.load_checkpoint_from_directory(
            checkpoint_path, backend_options=options
        )
      mock_from_path.assert_called_once_with(checkpoint_path, options=options)
      self.assertIsInstance(loaded.backend, tflite.TFLiteBackend)

  def test_load_with_backend_cls_forwards_backend_options(self) -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
      checkpoint_dir = epath.Path(temp_dir)
      (checkpoint_dir / 'metadata.json').write_text(
          '{"roi_info": {}, "signatures": [], "default_signature":'
          ' "custom_signature"}',
          encoding='utf-8',
      )
      options = backends_base.BackendOptions(
          accelerator=backends_base.Accelerator.CPU
      )
      loaded = model_loader.load_checkpoint_from_directory(
          checkpoint_dir,
          backend_cls=_CustomFakeBackend,
          backend_options=options,
      )
      self.assertIsInstance(loaded.backend, _CustomFakeBackend)
      assert isinstance(loaded.backend, _CustomFakeBackend)
      self.assertEqual(loaded.backend.options, options)

  def test_load_remote_forwards_backend_options(self) -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
      checkpoint_path = prediction_test_utils.create_fake_landmark_tflite_dir(
          epath.Path(temp_dir) / 'ckpt',
          signature='face_dense_599',
          num_landmarks=16,
          roi_size=(32, 32),
      )
      gmr_options = tflite.TFLiteOptions(num_threads=6)
      with (
          mock.patch.object(
              oss_model_loaders,
              'resolve_remote_checkpoint_dir',
              return_value=checkpoint_path,
          ),
          mock.patch.object(
              tflite.TFLiteBackend,
              'from_path',
              wraps=tflite.TFLiteBackend.from_path,
          ) as mock_from_path,
      ):
        model_loader.load_landmark_checkpoint_from_remote(
            gnm_specs.GNMMajorVersion.V4,
            gnm_shape_specs.GNMShapeVariant.HEAD,
            accelerator=backends_base.Accelerator.CPU,
        )
        model_loader.load_gmr_checkpoint_from_remote(
            test_versions.GMR_MAJOR_VERSION,
            gnm_shape_specs.GNMShapeVariant.HEAD,
            backend_options=gmr_options,
        )
      self.assertEqual(
          mock_from_path.call_args_list,
          [
              mock.call(
                  checkpoint_path,
                  options=backends_base.BackendOptions(
                      accelerator=backends_base.Accelerator.CPU
                  ),
              ),
              mock.call(checkpoint_path, options=gmr_options),
          ],
      )

  def test_both_accelerator_and_backend_options_raises_eagerly(self) -> None:
    options = tflite.TFLiteOptions(num_threads=2)
    with self.assertRaisesRegex(ValueError, 'not both'):
      model_loader.load_checkpoint_from_directory(
          '/unused', accelerator='cpu', backend_options=options
      )
    with mock.patch.object(
        oss_model_loaders, 'resolve_remote_checkpoint_dir'
    ) as mock_resolve:
      with self.assertRaisesRegex(ValueError, 'not both'):
        model_loader.load_landmark_checkpoint_from_remote(
            gnm_specs.GNMMajorVersion.V4,
            gnm_shape_specs.GNMShapeVariant.HEAD,
            accelerator='cpu',
            backend_options=options,
        )
      with self.assertRaisesRegex(ValueError, 'not both'):
        model_loader.load_gmr_checkpoint_from_remote(
            test_versions.GMR_MAJOR_VERSION,
            gnm_shape_specs.GNMShapeVariant.HEAD,
            accelerator='cpu',
            backend_options=options,
        )
    mock_resolve.assert_not_called()

  def test_invalid_accelerator_raises_eagerly(self) -> None:
    with self.assertRaisesRegex(ValueError, 'Unsupported accelerator'):
      model_loader.load_checkpoint_from_directory('/unused', accelerator='tpu')
    with mock.patch.object(
        oss_model_loaders, 'resolve_remote_checkpoint_dir'
    ) as mock_resolve:
      with self.assertRaisesRegex(ValueError, 'Unsupported accelerator'):
        model_loader.load_landmark_checkpoint_from_remote(
            gnm_specs.GNMMajorVersion.V4,
            gnm_shape_specs.GNMShapeVariant.HEAD,
            accelerator='tpu',
        )
      with self.assertRaisesRegex(ValueError, 'Unsupported accelerator'):
        model_loader.load_gmr_checkpoint_from_remote(
            test_versions.GMR_MAJOR_VERSION,
            gnm_shape_specs.GNMShapeVariant.HEAD,
            accelerator='tpu',
        )
    mock_resolve.assert_not_called()


if __name__ == '__main__':
  absltest.main()
