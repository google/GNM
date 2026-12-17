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
from unittest import mock

from absl.testing import absltest
from etils import epath
from gnm.prediction.models import test_versions
from gnm.prediction.predictors import gmr
from gnm.prediction.predictors import landmarks
from gnm.prediction.predictors.backends import base
from gnm.prediction.predictors.backends import tflite
from gnm.prediction.predictors.core import camera
from gnm.prediction.predictors.core import rectangle
from gnm.prediction.predictors.core import region_of_interest
from gnm.prediction.predictors.metadata import gmr_metadata
from gnm.prediction.predictors.metadata import inference_metadata
from gnm.prediction.predictors.metadata import landmark_metadata
from gnm.prediction.predictors.metadata import roi_info
from gnm.shape import gnm_shape_specs
import numpy as np
import tensorflow as tf


class _FakeSavedModel(tf.Module):

  @tf.function(
      input_signature=[
          tf.TensorSpec(shape=[None, 4, 4, 3], dtype=tf.uint8, name='image')
      ]
  )
  def serving_default(self, image: tf.Tensor) -> dict[str, tf.Tensor]:
    batch_size = tf.shape(image)[0]
    coordinates = tf.ones([batch_size, 5, 2], dtype=tf.float32) * tf.cast(
        image[:, 0, 0, :2][:, tf.newaxis, :], tf.float32
    )
    variances = tf.ones([batch_size, 5, 1], dtype=tf.float32) * 4.0
    return {'landmarks_pixel': coordinates, 'landmarks_variances': variances}

  @tf.function(
      input_signature=[
          tf.TensorSpec(shape=[None, 4, 4, 3], dtype=tf.uint8, name='image'),
          tf.TensorSpec(
              shape=[None, None, 3], dtype=tf.float32, name='queries'
          ),
      ]
  )
  def custom_queries(
      self, image: tf.Tensor, queries: tf.Tensor
  ) -> dict[str, tf.Tensor]:
    del image
    coordinates = queries[..., :2] * 2.0
    variances = tf.ones_like(queries[..., :1])
    return {'landmarks_pixel': coordinates, 'landmarks_variances': variances}

  @tf.function(
      input_signature=[
          tf.TensorSpec(shape=[1, 4, 4, 3], dtype=tf.uint8, name='image')
      ]
  )
  def static_batch_1(self, image: tf.Tensor) -> dict[str, tf.Tensor]:
    coordinates = tf.ones([1, 5, 2], dtype=tf.float32) * tf.cast(
        image[:, 0, 0, :2][:, tf.newaxis, :], tf.float32
    )
    return {'landmarks_pixel': coordinates}

  @tf.function(
      input_signature=[
          tf.TensorSpec(
              shape=[None, 4, 4, 3], dtype=tf.uint8, name='color_image'
          ),
          tf.TensorSpec(
              shape=[None, 3, 3], dtype=tf.float32, name='camera_to_image'
          ),
          tf.TensorSpec(
              shape=[None, 4, 4, 1], dtype=tf.uint8, name='image_padding'
          ),
          tf.TensorSpec(
              shape=[None], dtype=tf.bool, name='is_valid_intrinsics'
          ),
      ]
  )
  def gmr_inference_full(
      self,
      color_image: tf.Tensor,
      camera_to_image: tf.Tensor,
      image_padding: tf.Tensor,
      is_valid_intrinsics: tf.Tensor,
  ) -> dict[str, tf.Tensor]:
    batch_size = tf.shape(color_image)[0]
    padded_mean = tf.reduce_mean(
        tf.cast(color_image, tf.float32) * tf.cast(image_padding, tf.float32),
        axis=[1, 2, 3],
        keepdims=False,
    )[:, tf.newaxis]
    identity = padded_mean * tf.ones([batch_size, 6], tf.float32)
    expression = tf.cast(
        is_valid_intrinsics[:, tf.newaxis], tf.float32
    ) * tf.ones([batch_size, 4], tf.float32)
    eye = tf.eye(3, batch_shape=[batch_size, 4], dtype=tf.float32)
    return {
        'gmr.identity.coefficients': identity,
        'gmr.expression.coefficients': expression,
        'gmr.rotations.rotmats': eye,
        'gmr.translation.camera': camera_to_image[:, 0, :],
    }


class TFLiteBackendTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    saved_model_dir = epath.Path(self.create_tempdir().full_path)
    module = _FakeSavedModel()
    tf.saved_model.save(
        module,
        saved_model_dir,
        signatures={
            'serving_default': module.serving_default,
            'custom_queries': module.custom_queries,
            'static_batch_1': module.static_batch_1,
            'inference_full': module.gmr_inference_full,
        },
    )
    converter = tf.lite.TFLiteConverter.from_saved_model(
        os_path := str(saved_model_dir)
    )
    del os_path
    tflite_bytes = converter.convert()
    self._export_dir = epath.Path(self.create_tempdir().full_path)
    self._tflite_file = self._export_dir / 'model_batchsize1.tflite'
    self._tflite_file.write_bytes(tflite_bytes)

  def test_inspection_methods(self):
    backend = tflite.TFLiteBackend.from_path(self._export_dir)
    self.assertSameElements(
        backend.signature_names,
        (
            'serving_default',
            'custom_queries',
            'static_batch_1',
            'inference_full',
        ),
    )
    self.assertEqual(
        backend.get_input_spec(signature='serving_default'),
        {
            'image': base.ArraySpec(
                shape=(None, 4, 4, 3), dtype=np.dtype(np.uint8)
            ),
        },
    )
    self.assertEqual(
        backend.get_output_spec(signature='serving_default'),
        {
            'landmarks_pixel': base.ArraySpec(
                shape=(None, 5, 2), dtype=np.dtype(np.float32)
            ),
            'landmarks_variances': base.ArraySpec(
                shape=(None, 5, 1), dtype=np.dtype(np.float32)
            ),
        },
    )
    self.assertEqual(
        backend.get_input_spec(signature='custom_queries'),
        {
            'image': base.ArraySpec(
                shape=(None, 4, 4, 3), dtype=np.dtype(np.uint8)
            ),
            'queries': base.ArraySpec(
                shape=(None, None, 3), dtype=np.dtype(np.float32)
            ),
        },
    )
    self.assertEqual(
        backend.get_output_spec(signature='custom_queries'),
        {
            'landmarks_pixel': base.ArraySpec(
                shape=(None, None, 2), dtype=np.dtype(np.float32)
            ),
            'landmarks_variances': base.ArraySpec(
                shape=(None, None, 1), dtype=np.dtype(np.float32)
            ),
        },
    )
    self.assertEqual(
        backend.get_input_spec(signature='static_batch_1'),
        {
            'image': base.ArraySpec(
                shape=(1, 4, 4, 3), dtype=np.dtype(np.uint8)
            ),
        },
    )
    self.assertEqual(
        backend.get_output_spec(signature='static_batch_1'),
        {
            'landmarks_pixel': base.ArraySpec(
                shape=(1, 5, 2), dtype=np.dtype(np.float32)
            ),
        },
    )
    self.assertEqual(
        backend.get_input_spec(signature='inference_full'),
        {
            'color_image': base.ArraySpec(
                shape=(None, 4, 4, 3), dtype=np.dtype(np.uint8)
            ),
            'camera_to_image': base.ArraySpec(
                shape=(None, 3, 3), dtype=np.dtype(np.float32)
            ),
            'image_padding': base.ArraySpec(
                shape=(None, 4, 4, 1), dtype=np.dtype(np.uint8)
            ),
            'is_valid_intrinsics': base.ArraySpec(
                shape=(None,), dtype=np.dtype(np.bool_)
            ),
        },
    )
    self.assertEqual(
        backend.get_output_spec(signature='inference_full'),
        {
            'gmr.identity.coefficients': base.ArraySpec(
                shape=(None, 6), dtype=np.dtype(np.float32)
            ),
            'gmr.expression.coefficients': base.ArraySpec(
                shape=(None, 4), dtype=np.dtype(np.float32)
            ),
            'gmr.rotations.rotmats': base.ArraySpec(
                shape=(None, 4, 3, 3), dtype=np.dtype(np.float32)
            ),
            'gmr.translation.camera': base.ArraySpec(
                shape=(None, 3), dtype=np.dtype(np.float32)
            ),
        },
    )

  def test_inspection_methods_raise_value_error_on_unknown_names(self):
    backend = tflite.TFLiteBackend.from_path(self._export_dir)
    with self.assertRaisesRegex(ValueError, 'not found in TFLite model'):
      backend.get_input_spec(signature='unknown_signature')

    with self.assertRaisesRegex(ValueError, 'not found in TFLite model'):
      backend.get_output_spec(signature='unknown_signature')

  def test_runs_multiple_signatures_from_directory_and_file(self):

    images = np.full((2, 4, 4, 3), 7, dtype=np.uint8)
    queries = np.full((2, 3, 3), 4.0, dtype=np.float32)

    for path in (self._export_dir, self._tflite_file):
      backend = tflite.TFLiteBackend.from_path(path)
      default_outputs = backend({'image': images}, signature='serving_default')
      custom_outputs = backend(
          {'image': images, 'queries': queries}, signature='custom_queries'
      )

      self.assertIsInstance(default_outputs['landmarks_pixel'], np.ndarray)
      self.assertEqual(default_outputs['landmarks_pixel'].shape, (2, 5, 2))
      np.testing.assert_allclose(default_outputs['landmarks_pixel'], 7.0)
      self.assertIsInstance(custom_outputs['landmarks_pixel'], np.ndarray)
      self.assertEqual(custom_outputs['landmarks_pixel'].shape, (2, 3, 2))
      np.testing.assert_allclose(custom_outputs['landmarks_pixel'], 8.0)

  def test_from_path_forwards_interpreter_kwargs(self):
    images = np.full((1, 4, 4, 3), 7, dtype=np.uint8)
    backend = tflite.TFLiteBackend.from_path(
        self._export_dir, options=tflite.TFLiteOptions(num_threads=2)
    )
    outputs = backend({'image': images}, signature='serving_default')
    np.testing.assert_allclose(outputs['landmarks_pixel'], 7.0)

  def test_tflite_options_validation(self):
    for bad_threads in (0, -1, True, False):
      with self.assertRaisesRegex(ValueError, 'num_threads must be >= 1'):
        tflite.TFLiteOptions(num_threads=bad_threads)

  def test_directory_without_single_tflite_file_raises_value_error(self):
    empty_dir = epath.Path(self.create_tempdir().full_path)
    with self.assertRaisesRegex(
        ValueError, 'Expected exactly one .tflite file'
    ):
      tflite.TFLiteBackend.from_path(empty_dir)

    (empty_dir / 'a.tflite').write_bytes(b'1')
    (empty_dir / 'b.tflite').write_bytes(b'2')
    with self.assertRaisesRegex(
        ValueError, 'Expected exactly one .tflite file'
    ):
      tflite.TFLiteBackend.from_path(empty_dir)

  def test_unknown_signature_raises_value_error(self):
    backend = tflite.TFLiteBackend.from_path(self._export_dir)
    images = np.zeros((1, 4, 4, 3), dtype=np.uint8)
    with self.assertRaisesRegex(ValueError, 'not found in TFLite model'):
      backend({'image': images}, signature='nonexistent')

  def test_static_shape_signature_mismatch_raises_value_error_safely(self):
    backend = tflite.TFLiteBackend.from_path(self._export_dir)
    invalid_batch_images = np.full((2, 4, 4, 3), 5, dtype=np.uint8)
    with self.assertRaisesRegex(
        ValueError, 'incompatible with TFLite shape_signature'
    ):
      backend({'image': invalid_batch_images}, signature='static_batch_1')

    valid_batch_images = np.full((1, 4, 4, 3), 5, dtype=np.uint8)
    outputs = backend({'image': valid_batch_images}, signature='static_batch_1')
    self.assertEqual(outputs['landmarks_pixel'].shape, (1, 5, 2))
    np.testing.assert_allclose(outputs['landmarks_pixel'], 5.0)

  def test_end_to_end_landmark_and_gmr_models_with_tflite_backend(self):
    landmark_task = inference_metadata.TaskMetadata(
        name='landmarks',
        landmarks=landmark_metadata.LandmarkMetadata(
            image_key='image',
            coordinates_key='landmarks_pixel',
            variances_key='landmarks_variances',
        ),
    )
    landmark_inference_metadata = inference_metadata.InferenceMetadata(
        roi_info=roi_info.ROIInfo(),
        default_signature='serving_default',
        signatures=(
            inference_metadata.SignatureGroup(
                signature_name='serving_default',
                required_arguments=('image',),
                tasks=(landmark_task,),
            ),
            inference_metadata.SignatureGroup(
                signature_name='custom_queries',
                required_arguments=('image', 'queries'),
                tasks=(landmark_task,),
            ),
        ),
    )
    landmark_model = landmarks.LandmarkModel.from_path_and_metadata(
        self._export_dir,
        backend_cls=tflite.TFLiteBackend,
        metadata=landmark_inference_metadata,
    )
    images = np.full((2, 4, 4, 3), 2, dtype=np.uint8)
    rois = [
        region_of_interest.ROI(
            source_rectangle=rectangle.Rectangle(
                top_left=top_left, size=(8.0, 8.0)
            ),
            destination_rectangle=rectangle.Rectangle(size=(4, 4)),
        )
        for top_left in [(10.0, 20.0), (0.0, 0.0)]
    ]
    landmark_output = dataclasses.replace(
        landmark_model.predict(images), rois=rois
    )
    self.assertEqual(landmark_output.image_coordinates.shape, (2, 5, 2))
    np.testing.assert_allclose(
        landmark_output.image_coordinates[0], [[14.0, 24.0]] * 5
    )
    np.testing.assert_allclose(
        landmark_output.image_coordinates[1], [[4.0, 4.0]] * 5
    )
    self.assertIsNotNone(landmark_output.image_sigmas)
    self.assertEqual(landmark_output.image_sigmas.shape, (2, 5, 1))
    np.testing.assert_allclose(landmark_output.image_sigmas, 4.0)

    custom_landmark_model = landmark_model.with_signature('custom_queries')
    self.assertIs(custom_landmark_model.backend, landmark_model.backend)
    custom_outputs = custom_landmark_model.predict(
        images, queries=np.ones((2, 3, 3), dtype=np.float32)
    )
    self.assertEqual(custom_outputs.coordinates.shape, (2, 3, 2))
    np.testing.assert_allclose(custom_outputs.coordinates, 2.0)

    rotmats = gmr_metadata.RotationRepresentation.ROTMATS
    gmr_inference_metadata = inference_metadata.InferenceMetadata(
        roi_info=roi_info.ROIInfo(),
        default_signature='inference_full',
        signatures=(
            inference_metadata.SignatureGroup(
                signature_name='inference_full',
                required_arguments=(
                    'color_image',
                    'camera_to_image',
                    'image_padding',
                    'is_valid_intrinsics',
                ),
                tasks=(
                    inference_metadata.TaskMetadata(
                        name='gmr',
                        gmr=gmr_metadata.GMRMetadata(
                            image_key='color_image',
                            rotation_representation=rotmats,
                            identity_key='gmr.identity.coefficients',
                            expression_key='gmr.expression.coefficients',
                            rotations_key='gmr.rotations.rotmats',
                            translation_key='gmr.translation.camera',
                            gnm_shape_version=test_versions.GMR_SHAPE_VERSION,
                            gnm_shape_variant=(
                                gnm_shape_specs.GNMShapeVariant.HEAD
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    gmr_model = gmr.GMRModel.from_path_and_metadata(
        self._export_dir,
        backend_cls=tflite.TFLiteBackend,
        metadata=gmr_inference_metadata,
    )
    roi_intrinsics = camera.PinholeIntrinsics.from_image_sizes(
        [(16, 16)] * 2
    ).crop(rois)
    gmr_prediction = gmr_model.predict(images, camera_to_image=roi_intrinsics)
    self.assertEqual(gmr_prediction.identity.shape, (2, 6))
    np.testing.assert_allclose(gmr_prediction.identity, 2.0)
    self.assertEqual(gmr_prediction.expression.shape, (2, 4))
    np.testing.assert_allclose(gmr_prediction.expression, 1.0)
    self.assertEqual(gmr_prediction.rotations.shape, (2, 4, 3))
    np.testing.assert_allclose(gmr_prediction.rotations, 0.0, atol=1e-6)
    self.assertEqual(gmr_prediction.translation.shape, (2, 3))
    np.testing.assert_allclose(
        gmr_prediction.translation, roi_intrinsics.camera_to_image[:, 0, :]
    )
    self.assertEqual(
        gmr_prediction.gnm_major_version, test_versions.GMR_MAJOR_VERSION
    )
    self.assertEqual(
        gmr_prediction.gnm_shape_version, test_versions.GMR_SHAPE_VERSION
    )
    self.assertEqual(
        gmr_prediction.gnm_shape_variant, gnm_shape_specs.GNMShapeVariant.HEAD
    )

  def test_accelerator_validation_and_strict_no_fallback(self):
    with self.assertRaisesRegex(ValueError, 'Unsupported accelerator'):
      base.BackendOptions(accelerator='tpu')

    fake_cm = mock.MagicMock()
    fake_cm.is_non_cpu_fully_accelerated.return_value = False
    fake_cm.get_delegation_metrics.return_value = {'total_node_count': 5}
    with (
        mock.patch.object(
            tflite.litert_compiled_model.CompiledModel,
            'from_buffer',
            return_value=fake_cm,
        ),
        self.assertRaisesRegex(RuntimeError, 'not fully accelerated'),
    ):
      tflite.TFLiteBackend.from_path(
          self._export_dir,
          options=base.BackendOptions(accelerator='gpu'),
      )
    fake_cm.close.assert_called_once()

    # Older OSS ai-edge-litert (2.4.x) lacks is_non_cpu_fully_accelerated().
    legacy_cm = mock.MagicMock(
        spec=[
            'get_signature_list',
            'get_input_tensor_details',
            'get_output_tensor_details',
            'close',
        ]
    )
    legacy_cm.get_signature_list.return_value = {}
    with (
        mock.patch.object(
            tflite.litert_compiled_model.CompiledModel,
            'from_buffer',
            return_value=legacy_cm,
        ),
        self.assertLogs(level='WARNING') as logs,
    ):
      backend = tflite.TFLiteBackend.from_path(
          self._export_dir,
          options=base.BackendOptions(accelerator='gpu'),
      )
      backend.close()
    self.assertTrue(
        any('is_non_cpu_fully_accelerated' in msg for msg in logs.output)
    )
    legacy_cm.close.assert_called_once()

  def test_gpu_options_enforce_f32_default_and_override(self):
    fake_cm = mock.MagicMock()
    fake_cm.is_non_cpu_fully_accelerated.return_value = True
    fake_cm.get_signature_list.return_value = {}
    for options, expected_enforce_f32 in (
        (base.BackendOptions(accelerator='gpu'), True),
        (tflite.TFLiteOptions(accelerator='gpu'), True),
        (tflite.TFLiteOptions(accelerator='gpu', enforce_f32=False), False),
    ):
      with mock.patch.object(
          tflite.litert_compiled_model.CompiledModel,
          'from_buffer',
          return_value=fake_cm,
      ) as mock_from_buffer:
        tflite.TFLiteBackend.from_path(self._export_dir, options=options)
      litert_options = mock_from_buffer.call_args.kwargs['options']
      self.assertIsNotNone(litert_options.gpu_options)
      self.assertEqual(
          litert_options.gpu_options.enforce_f32, expected_enforce_f32
      )

  def test_mismatched_backend_options_subclass_raises_type_error(self):
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _OtherOptions(base.BackendOptions):
      pass

    with self.assertRaisesRegex(
        TypeError, 'TFLiteBackend expects BackendOptions or TFLiteOptions'
    ):
      tflite.TFLiteBackend.from_path(self._export_dir, options=_OtherOptions())

  def test_context_manager_closes_compiled_model(self):
    images = np.full((1, 4, 4, 3), 3, dtype=np.uint8)
    with tflite.TFLiteBackend.from_path(self._export_dir) as backend:
      close_spy = mock.patch.object(
          backend._compiled_model, 'close', wraps=backend._compiled_model.close
      ).start()
      self.addCleanup(mock.patch.stopall)
      outputs = backend({'image': images}, signature='static_batch_1')
      np.testing.assert_allclose(outputs['landmarks_pixel'], 3.0)
      self.assertNotEmpty(backend._buffer_cache)
      self.assertIsNotNone(backend._compiled_model._model)
    close_spy.assert_called_once()
    self.assertEmpty(backend._buffer_cache)
    self.assertIsNone(backend._compiled_model._model)
    # Subsequent close() is a no-op and invocation raises RuntimeError.
    backend.close()
    close_spy.assert_called_once()
    with self.assertRaisesRegex(RuntimeError, 'after close'):
      backend({'image': images}, signature='static_batch_1')

  def test_from_path_closes_model_on_post_load_error(self):
    failing_cm = mock.MagicMock()
    failing_cm.get_signature_list.side_effect = RuntimeError('init failed')
    with (
        mock.patch.object(
            tflite.litert_compiled_model.CompiledModel,
            'from_buffer',
            return_value=failing_cm,
        ),
        self.assertRaisesRegex(RuntimeError, 'init failed'),
    ):
      tflite.TFLiteBackend.from_path(self._export_dir)
    failing_cm.close.assert_called_once()

  def test_buffer_cache_invalidated_before_resize_error(self):
    with tflite.TFLiteBackend.from_path(self._export_dir) as backend:
      images_b1 = np.full((1, 4, 4, 3), 2, dtype=np.uint8)
      backend({'image': images_b1}, signature='serving_default')
      self.assertIn('serving_default', backend._buffer_cache)

      images_b2 = np.full((2, 4, 4, 3), 3, dtype=np.uint8)
      with (
          mock.patch.object(
              backend._compiled_model,
              'create_input_buffer_by_name',
              side_effect=RuntimeError('alloc failed'),
          ),
          self.assertRaisesRegex(RuntimeError, 'alloc failed'),
      ):
        backend({'image': images_b2}, signature='serving_default')
      self.assertNotIn('serving_default', backend._buffer_cache)

      # Subsequent call with original batch=1 must still succeed cleanly.
      outputs = backend({'image': images_b1}, signature='serving_default')
      np.testing.assert_allclose(outputs['landmarks_pixel'], 2.0)

  def test_rejects_unsupported_tensor_buffer_dtype_up_front(self):
    with tflite.TFLiteBackend.from_path(self._export_dir) as backend:
      backend._output_specs['static_batch_1']['landmarks_pixel'] = (
          base.ArraySpec(shape=(1, 1, 2), dtype=np.dtype(np.float64))
      )
      images = np.zeros((1, 4, 4, 3), dtype=np.uint8)
      with self.assertRaisesRegex(
          ValueError, 'not supported by LiteRT TensorBuffer'
      ):
        backend({'image': images}, signature='static_batch_1')

  def test_rejects_conflicting_dynamic_input_batch_sizes(self):
    with tflite.TFLiteBackend.from_path(self._export_dir) as backend:
      valid_images = np.zeros((2, 4, 4, 3), dtype=np.uint8)
      valid_queries = np.ones((2, 2, 3), dtype=np.float32)
      backend(
          {'image': valid_images, 'queries': valid_queries},
          signature='custom_queries',
      )
      cached_before = backend._buffer_cache['custom_queries']

      bad_queries = np.ones((3, 2, 3), dtype=np.float32)
      with self.assertRaisesRegex(
          ValueError, 'dynamic input batch sizes disagree'
      ):
        backend(
            {'image': valid_images, 'queries': bad_queries},
            signature='custom_queries',
        )
      self.assertIs(backend._buffer_cache['custom_queries'], cached_before)

  def test_accelerator_enum_and_fallback_details(self):
    with tflite.TFLiteBackend.from_path(
        self._export_dir,
        options=base.BackendOptions(accelerator=base.Accelerator.CPU),
    ) as backend_enum:
      self.assertIn('static_batch_1', backend_enum.signature_names)

    # Without FlatBuffer `signature_shapes`, specs fall back to LiteRT details.
    cm = tflite.litert_compiled_model.CompiledModel.from_buffer(
        next(self._export_dir.glob('*.tflite')).read_bytes()
    )
    with tflite.TFLiteBackend(cm) as backend_no_overrides:
      spec = backend_no_overrides.get_input_spec(signature='static_batch_1')
      self.assertEqual(spec['image'].shape, (1, 4, 4, 3))

  def test_input_keys_mismatch_raises_value_error(self):
    with tflite.TFLiteBackend.from_path(self._export_dir) as backend:
      valid_image = np.zeros((1, 4, 4, 3), dtype=np.uint8)
      with self.assertRaisesRegex(
          ValueError, r"missing=\['queries'\].*unexpected=\[\]"
      ):
        backend({'image': valid_image}, signature='custom_queries')

      with self.assertRaisesRegex(
          ValueError, r"missing=\[\].*unexpected=\['extra'\]"
      ):
        backend(
            {'image': valid_image, 'extra': valid_image},
            signature='serving_default',
        )

      with self.assertRaisesRegex(
          ValueError, r"missing=\['image'\].*unexpected=\['img'\]"
      ):
        backend({'img': valid_image}, signature='serving_default')

  def test_input_dtype_mismatch_raises_value_error(self):
    with tflite.TFLiteBackend.from_path(self._export_dir) as backend:
      bad_float_image = np.zeros((1, 4, 4, 3), dtype=np.float32)
      with self.assertRaisesRegex(
          ValueError, 'has dtype float32, expected uint8'
      ):
        backend({'image': bad_float_image}, signature='static_batch_1')

      bad_int_image = np.zeros((1, 4, 4, 3), dtype=np.int32)
      with self.assertRaisesRegex(
          ValueError, 'has dtype int32, expected uint8'
      ):
        backend({'image': bad_int_image}, signature='serving_default')

      narrow_queries = np.zeros((1, 3, 3), dtype=np.float16)
      valid_image = np.zeros((1, 4, 4, 3), dtype=np.uint8)
      with self.assertRaisesRegex(
          ValueError, 'has dtype float16, expected float32'
      ):
        backend(
            {'image': valid_image, 'queries': narrow_queries},
            signature='custom_queries',
        )

  def test_dynamic_batch_multiple_resizes_cpu(self):
    with tflite.TFLiteBackend.from_path(self._export_dir) as backend:
      for batch_size in (4, 8, 2, 1):
        images = np.full((batch_size, 4, 4, 3), batch_size, dtype=np.uint8)
        outputs = backend({'image': images}, signature='serving_default')
        self.assertEqual(outputs['landmarks_pixel'].shape, (batch_size, 5, 2))
        self.assertEqual(
            outputs['landmarks_variances'].shape, (batch_size, 5, 1)
        )
        np.testing.assert_allclose(
            outputs['landmarks_pixel'], float(batch_size)
        )
        np.testing.assert_allclose(outputs['landmarks_variances'], 4.0)

  def test_gpu_rejects_dynamic_shape_signature_but_allows_static(self):
    model_bytes = next(self._export_dir.glob('*.tflite')).read_bytes()
    cm = tflite.litert_compiled_model.CompiledModel.from_buffer(model_bytes)
    with tflite.TFLiteBackend(
        cm,
        accelerator=tflite.litert_compiled_model.HardwareAccelerator.GPU,
        signature_shapes=tflite._extract_signature_shapes(model_bytes),
    ) as backend:
      images = np.full((1, 4, 4, 3), 5, dtype=np.uint8)
      with self.assertRaisesRegex(
          ValueError,
          'dynamic tensor dimensions, which are not supported on GPU',
      ):
        backend({'image': images}, signature='serving_default')

      outputs = backend({'image': images}, signature='static_batch_1')
      self.assertEqual(outputs['landmarks_pixel'].shape, (1, 5, 2))
      np.testing.assert_allclose(outputs['landmarks_pixel'], 5.0)


if __name__ == '__main__':
  absltest.main()
