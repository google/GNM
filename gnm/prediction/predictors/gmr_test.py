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
import dataclasses
import re
from typing import Any, Self

from absl.testing import absltest
from absl.testing import parameterized
import cv2
from etils import epath
from gnm.prediction.models import catalog
from gnm.prediction.models import prediction_test_utils
from gnm.prediction.models import test_versions
from gnm.prediction.predictors import gmr
from gnm.prediction.predictors.backends import base as backends_base
from gnm.prediction.predictors.core import camera
from gnm.prediction.predictors.core import rectangle
from gnm.prediction.predictors.core import region_of_interest
from gnm.prediction.predictors.metadata import gmr_metadata
from gnm.prediction.predictors.metadata import inference_metadata
from gnm.prediction.predictors.metadata import roi_info
from gnm.shape import gnm_shape_specs
import jaxtyping as jt
import numpy as np
from scipy.spatial import transform

_BATCH_SIZE = 2
_IMAGE_SIZE = 128
_IMAGES = np.zeros((_BATCH_SIZE, _IMAGE_SIZE, _IMAGE_SIZE, 3), dtype=np.uint8)
_INTRINSICS = camera.PinholeIntrinsics.from_image_sizes(
    [(_IMAGE_SIZE, _IMAGE_SIZE)] * _BATCH_SIZE
)
_CAMERA_TO_IMAGE = _INTRINSICS.camera_to_image
_CUSTOM_PADDING = np.zeros(
    (_BATCH_SIZE, _IMAGE_SIZE, _IMAGE_SIZE, 1), dtype=np.uint8
)
_CUSTOM_VALID = np.array([True, False], dtype=bool)


class _FakeBackend(backends_base.InferenceBackend):
  """In-memory fake backend recording calls and returning canned outputs."""

  def __init__(
      self,
      outputs_by_signature: Mapping[str, dict[str, np.ndarray]] | None = None,
  ):
    self.outputs_by_signature = dict(outputs_by_signature or {})
    self.calls: list[tuple[str, dict[str, np.ndarray]]] = []

  @classmethod
  def from_path(
      cls,
      path: epath.PathLike,
      *,
      options: backends_base.BackendOptions | None = None,
  ) -> Self:
    del path, options
    return cls()

  @property
  def signature_names(self) -> tuple[str, ...]:
    return tuple(self.outputs_by_signature.keys())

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

  def __call__(
      self, inputs: Mapping[str, np.ndarray], *, signature: str
  ) -> dict[str, np.ndarray]:
    self.calls.append((signature, dict(inputs)))
    outputs = self.outputs_by_signature.get(signature, {})
    batch_size = next(iter(inputs.values())).shape[0] if inputs else 1
    result: dict[str, np.ndarray] = {}
    for key, value in outputs.items():
      if value.shape[0] == batch_size:
        result[key] = value
      else:
        repeats = int(np.ceil(batch_size / value.shape[0]))
        repeated = np.tile(value, (repeats, *(1 for _ in value.shape[1:])))
        result[key] = repeated[:batch_size]
    return result


class GMRDecoderTest(parameterized.TestCase):

  def _make_metadata(
      self,
      rotation_representation: (
          gmr_metadata.RotationRepresentation | None
      ) = gmr_metadata.RotationRepresentation.ROTMATS,
  ) -> gmr_metadata.GMRMetadata:
    return gmr_metadata.GMRMetadata(
        image_key='image',
        rotation_representation=rotation_representation,
        identity_key='identity',
        expression_key='expression',
        rotations_key='rotations',
        translation_key='translation',
        gnm_shape_version=test_versions.GMR_SHAPE_VERSION,
        gnm_shape_variant=gnm_shape_specs.GNMShapeVariant.HEAD,
    )

  def test_decodes_rotmats_to_axis_angle(self):
    expected_rotation_vectors = np.array(
        [
            [[0.1, -0.2, 0.3], [0.0, 0.5, -0.1]],
            [[-0.3, 0.4, 0.2], [0.2, -0.1, 0.0]],
        ],
        dtype=np.float32,
    )
    rotation_matrices = (
        transform.Rotation.from_rotvec(expected_rotation_vectors.reshape(-1, 3))
        .as_matrix()
        .astype(np.float32)
        .reshape(2, 2, 3, 3)
    )
    raw_outputs = {
        'identity': np.ones((2, 8), dtype=np.float32),
        'expression': np.ones((2, 4), dtype=np.float32) * 2.0,
        'rotations': rotation_matrices,
        'translation': np.ones((2, 3), dtype=np.float32) * 3.0,
    }

    prediction = gmr.GMRDecoder(metadata=self._make_metadata())(raw_outputs)

    self.assertEqual(prediction.identity.shape, (2, 8))
    self.assertEqual(prediction.expression.shape, (2, 4))
    self.assertEqual(prediction.rotations.shape, (2, 2, 3))
    self.assertEqual(prediction.translation.shape, (2, 3))
    np.testing.assert_allclose(
        prediction.rotations, expected_rotation_vectors, atol=1e-5
    )
    self.assertEqual(
        prediction.gnm_major_version, test_versions.GMR_MAJOR_VERSION
    )
    self.assertEqual(
        prediction.gnm_shape_version, test_versions.GMR_SHAPE_VERSION
    )
    self.assertEqual(
        prediction.gnm_shape_variant, gnm_shape_specs.GNMShapeVariant.HEAD
    )

  def test_decodes_axis_angle_passthrough(self):
    rotation_vectors = np.ones((2, 5, 3), dtype=np.float32) * 0.25
    raw_outputs = {
        'identity': np.zeros((2, 8), dtype=np.float32),
        'expression': np.zeros((2, 4), dtype=np.float32),
        'rotations': rotation_vectors,
        'translation': np.zeros((2, 3), dtype=np.float32),
    }
    metadata = self._make_metadata(
        rotation_representation=gmr_metadata.RotationRepresentation.AXIS_ANGLE
    )

    prediction = gmr.GMRDecoder(metadata=metadata)(raw_outputs)

    np.testing.assert_allclose(prediction.rotations, rotation_vectors)

  def test_decodes_empty_batch_rotmats(self):
    raw_outputs = {
        'identity': np.zeros((0, 8), dtype=np.float32),
        'expression': np.zeros((0, 4), dtype=np.float32),
        'rotations': np.zeros((0, 2, 3, 3), dtype=np.float32),
        'translation': np.zeros((0, 3), dtype=np.float32),
    }
    prediction = gmr.GMRDecoder(metadata=self._make_metadata())(raw_outputs)
    self.assertEqual(prediction.rotations.shape, (0, 2, 3))

  @parameterized.named_parameters(
      (
          'sixd_unsupported',
          gmr_metadata.RotationRepresentation.SIXD,
      ),
      (
          'none_rotation',
          None,
      ),
  )
  def test_invalid_metadata_raises_at_construction(
      self,
      rotation_representation: gmr_metadata.RotationRepresentation | None,
  ):
    metadata = self._make_metadata(
        rotation_representation=rotation_representation,
    )
    with self.assertRaisesRegex(
        ValueError, 'Unsupported rotation_representation'
    ):
      gmr.GMRDecoder(metadata=metadata)

  @parameterized.named_parameters(
      dict(
          testcase_name='empty_identity_key',
          expected_keys=['identity_key'],
          identity_key='',
      ),
      dict(
          testcase_name='empty_expression_key',
          expected_keys=['expression_key'],
          expression_key='',
      ),
      dict(
          testcase_name='empty_rotations_key',
          expected_keys=['rotations_key'],
          rotations_key='',
      ),
      dict(
          testcase_name='empty_translation_key',
          expected_keys=['translation_key'],
          translation_key='',
      ),
      dict(
          testcase_name='multiple_empty_keys',
          expected_keys=['identity_key', 'translation_key'],
          identity_key='',
          translation_key='',
      ),
  )
  def test_empty_output_keys_raise_at_construction(
      self,
      expected_keys: list[str],
      identity_key: str = 'identity',
      expression_key: str = 'expression',
      rotations_key: str = 'rotations',
      translation_key: str = 'translation',
  ):
    metadata = dataclasses.replace(
        self._make_metadata(),
        identity_key=identity_key,
        expression_key=expression_key,
        rotations_key=rotations_key,
        translation_key=translation_key,
    )
    expected_message = (
        f'GMRMetadata output keys must not be empty: {expected_keys}.'
    )
    with self.assertRaisesRegex(ValueError, re.escape(expected_message)):
      gmr.GMRDecoder(metadata=metadata)

  @parameterized.named_parameters(
      (
          'wrong_rotmats_shape',
          gmr_metadata.RotationRepresentation.ROTMATS,
          np.zeros((1, 2, 3), dtype=np.float32),
          np.zeros((1, 3), dtype=np.float32),
          ValueError,
      ),
      (
          'wrong_axis_angle_shape',
          gmr_metadata.RotationRepresentation.AXIS_ANGLE,
          np.zeros((1, 2, 4), dtype=np.float32),
          np.zeros((1, 3), dtype=np.float32),
          jt.TypeCheckError,
      ),
      (
          'inconsistent_batch_size',
          gmr_metadata.RotationRepresentation.AXIS_ANGLE,
          np.zeros((2, 2, 3), dtype=np.float32),
          np.zeros((1, 3), dtype=np.float32),
          jt.TypeCheckError,
      ),
  )
  def test_invalid_output_shapes_raise(
      self,
      rotation_representation: gmr_metadata.RotationRepresentation,
      rotations: np.ndarray,
      translation: np.ndarray,
      expected_error: type[Exception],
  ):
    metadata = self._make_metadata(
        rotation_representation=rotation_representation
    )
    raw_outputs = {
        'identity': np.zeros((1, 8), dtype=np.float32),
        'expression': np.zeros((1, 4), dtype=np.float32),
        'rotations': rotations,
        'translation': translation,
    }
    decoder = gmr.GMRDecoder(metadata=metadata)
    with self.assertRaises(expected_error):
      decoder(raw_outputs)

  def test_missing_output_raises_key_error(self):
    decoder = gmr.GMRDecoder(metadata=self._make_metadata())
    with self.assertRaisesRegex(KeyError, 'identity'):
      decoder({})


class GMRModelTest(parameterized.TestCase):

  def _make_gmr_metadata(self) -> inference_metadata.InferenceMetadata:
    gmr_head_metadata = gmr_metadata.GMRMetadata(
        image_key='color_image',
        rotation_representation=gmr_metadata.RotationRepresentation.AXIS_ANGLE,
        identity_key='identity',
        expression_key='expression',
        rotations_key='rotations',
        translation_key='translation',
        gnm_shape_version=test_versions.GMR_SHAPE_VERSION,
        gnm_shape_variant=gnm_shape_specs.GNMShapeVariant.HEAD,
    )
    return inference_metadata.InferenceMetadata(
        roi_info=roi_info.ROIInfo(
            roi_size=roi_info.ROISize(width=128, height=128),
            expansion_factor=0.25,
            crop_to_image=True,
            padding_mode='replicate',
        ),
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
                        name='gmr', gmr=gmr_head_metadata
                    ),
                ),
            ),
            inference_metadata.SignatureGroup(
                signature_name='inference_with_camera_to_image',
                required_arguments=('color_image', 'camera_to_image'),
                tasks=(
                    inference_metadata.TaskMetadata(
                        name='gmr', gmr=gmr_head_metadata
                    ),
                ),
            ),
            inference_metadata.SignatureGroup(
                signature_name='inference',
                required_arguments=('color_image',),
                tasks=(
                    inference_metadata.TaskMetadata(
                        name='gmr', gmr=gmr_head_metadata
                    ),
                ),
            ),
        ),
    )

  def _make_model(self, signature: str) -> tuple[gmr.GMRModel, _FakeBackend]:
    canned_outputs = {
        'identity': np.zeros((_BATCH_SIZE, 16), dtype=np.float32),
        'expression': np.zeros((_BATCH_SIZE, 8), dtype=np.float32),
        'rotations': np.zeros((_BATCH_SIZE, 5, 3), dtype=np.float32),
        'translation': np.zeros((_BATCH_SIZE, 3), dtype=np.float32),
    }
    backend = _FakeBackend(
        outputs_by_signature={
            group.signature_name: canned_outputs
            for group in self._make_gmr_metadata().signatures
        }
    )
    model = gmr.GMRModel(
        backend=backend,
        metadata=self._make_gmr_metadata(),
        signature=signature,
    )
    return model, backend

  @parameterized.named_parameters(
      dict(
          testcase_name='full_signature_fills_defaults',
          signature='inference_full',
          caller_inputs={'camera_to_image': _CAMERA_TO_IMAGE},
          expected_backend_inputs={
              'camera_to_image': _CAMERA_TO_IMAGE,
              'image_padding': np.ones(
                  (_BATCH_SIZE, _IMAGE_SIZE, _IMAGE_SIZE, 1), dtype=np.uint8
              ),
              'is_valid_intrinsics': np.ones((_BATCH_SIZE,), dtype=bool),
          },
      ),
      dict(
          testcase_name='full_signature_keeps_caller_values',
          signature='inference_full',
          caller_inputs={
              'camera_to_image': _CAMERA_TO_IMAGE,
              'image_padding': _CUSTOM_PADDING,
              'is_valid_intrinsics': _CUSTOM_VALID,
          },
          expected_backend_inputs={
              'camera_to_image': _CAMERA_TO_IMAGE,
              'image_padding': _CUSTOM_PADDING,
              'is_valid_intrinsics': _CUSTOM_VALID,
          },
      ),
      dict(
          testcase_name='camera_signature_skips_defaults',
          signature='inference_with_camera_to_image',
          caller_inputs={'camera_to_image': _CAMERA_TO_IMAGE},
          expected_backend_inputs={'camera_to_image': _CAMERA_TO_IMAGE},
      ),
      dict(
          testcase_name='camera_signature_unwraps_pinhole_intrinsics',
          signature='inference_with_camera_to_image',
          caller_inputs={'camera_to_image': _INTRINSICS},
          expected_backend_inputs={'camera_to_image': _CAMERA_TO_IMAGE},
      ),
      dict(
          testcase_name='image_only_signature',
          signature='inference',
          caller_inputs={},
          expected_backend_inputs={},
      ),
  )
  def test_predict_backend_inputs(
      self,
      signature: str,
      caller_inputs: dict[str, Any],
      expected_backend_inputs: dict[str, np.ndarray],
  ):
    model, backend = self._make_model(signature)

    model.predict(_IMAGES, **caller_inputs)

    _, backend_inputs = backend.calls[-1]
    self.assertCountEqual(
        backend_inputs, ['color_image', *expected_backend_inputs]
    )
    for name, expected_value in expected_backend_inputs.items():
      np.testing.assert_array_equal(backend_inputs[name], expected_value)

  def test_predict_non_array_images_raises_type_check_error(self):
    model, _ = self._make_model('inference_full')
    with self.assertRaises(jt.TypeCheckError):
      model.predict(_IMAGES.tolist(), camera_to_image=_CAMERA_TO_IMAGE)

  def test_with_signature_shares_backend_and_decodes(self):
    model, _ = self._make_model('inference_full')

    switched_model = model.with_signature('inference')
    prediction = switched_model.predict(_IMAGES)

    self.assertIs(switched_model.backend, model.backend)
    self.assertEqual(prediction.rotations.shape, (_BATCH_SIZE, 5, 3))
    self.assertEqual(
        prediction.gnm_major_version, test_versions.GMR_MAJOR_VERSION
    )
    self.assertEqual(
        prediction.gnm_shape_version, test_versions.GMR_SHAPE_VERSION
    )
    self.assertEqual(
        prediction.gnm_shape_variant, gnm_shape_specs.GNMShapeVariant.HEAD
    )

  def test_missing_gmr_task_or_default_image_key_not_required_raises(self):
    empty_signature_metadata = inference_metadata.InferenceMetadata(
        roi_info=roi_info.ROIInfo(),
        signatures=(
            inference_metadata.SignatureGroup(signature_name='serving'),
        ),
    )
    with self.assertRaisesRegex(ValueError, 'Expected exactly 1 gmr'):
      gmr.GMRModel(
          backend=_FakeBackend(),
          metadata=empty_signature_metadata,
          signature='serving',
      )

    gmr_task_metadata = gmr_metadata.GMRMetadata(
        image_key='',
        rotation_representation=gmr_metadata.RotationRepresentation.AXIS_ANGLE,
        gnm_shape_version=test_versions.GMR_SHAPE_VERSION,
        gnm_shape_variant=gnm_shape_specs.GNMShapeVariant.HEAD,
    )
    no_image_key_metadata = inference_metadata.InferenceMetadata(
        roi_info=roi_info.ROIInfo(),
        signatures=(
            inference_metadata.SignatureGroup(
                signature_name='serving',
                tasks=(inference_metadata.TaskMetadata(gmr=gmr_task_metadata),),
            ),
        ),
    )
    with self.assertRaisesRegex(ValueError, 'is not a required argument'):
      gmr.GMRModel(
          backend=_FakeBackend(),
          metadata=no_image_key_metadata,
          signature='serving',
      )

  def test_predict_from_rois_chunks_and_unwraps_intrinsics(self):
    model, backend = self._make_model('inference_full')
    images = [np.zeros((160, 160, 3), dtype=np.uint8) for _ in range(5)]
    rois = [
        region_of_interest.ROI(
            source_rectangle=rectangle.Rectangle(
                top_left=(10.0, 10.0), size=(80.0, 80.0)
            ),
            destination_rectangle=rectangle.Rectangle(size=(128.0, 128.0)),
        )
        for _ in range(5)
    ]
    intrinsics = camera.PinholeIntrinsics.from_image_sizes([
        (128, 128),
        (160, 128),
        (192, 128),
        (224, 128),
        (256, 128),
    ])

    prediction = model.predict_from_rois(
        images,
        rois,
        batch_size=2,
        camera_to_image=intrinsics,
    )

    self.assertLen(backend.calls, 3)
    expected_chunks = [(0, 2), (2, 4), (4, 5)]
    for (_, call_inputs), (start, end) in zip(
        backend.calls, expected_chunks, strict=True
    ):
      chunk_size = end - start
      self.assertEqual(call_inputs['camera_to_image'].shape, (chunk_size, 3, 3))
      np.testing.assert_array_equal(
          call_inputs['camera_to_image'],
          intrinsics.camera_to_image[start:end],
      )
      self.assertEqual(
          call_inputs['image_padding'].shape, (chunk_size, 128, 128, 1)
      )
      self.assertEqual(call_inputs['is_valid_intrinsics'].shape, (chunk_size,))
    self.assertEqual(prediction.identity.shape, (5, 16))
    self.assertEqual(prediction.expression.shape, (5, 8))
    self.assertEqual(prediction.rotations.shape, (5, 5, 3))
    self.assertEqual(prediction.translation.shape, (5, 3))

  def test_from_custom_dir(self):
    ckpt_dir = prediction_test_utils.create_fake_gmr_tflite_dir(
        self.create_tempdir().full_path
    )
    model = gmr.GMRModel.from_custom_dir(ckpt_dir)
    self.assertEqual(model.signature, 'inference')
    self.assertEqual(model.required_arguments, ('color_image',))
    self.assertIsNone(model.batch_size)
    self.assertEqual(model.border_mode, cv2.BORDER_REPLICATE)


class GMRModelRemoteTest(
    prediction_test_utils.MockRemotePredictionModelsTestCase
):

  def test_from_remote_vit_large(self):
    model = gmr.GMRModel.from_remote(
        test_versions.GMR_MAJOR_VERSION,
        gnm_shape_specs.GNMShapeVariant.HEAD,
        preset=catalog.GMRModelPreset.VIT_LARGE,
    )
    self.assertEqual(model.signature, 'inference')
    self.assertEqual(model.required_arguments, ('color_image',))
    self.assertIsNone(model.batch_size)
    self.assertEqual(model.border_mode, cv2.BORDER_REPLICATE)

    images = np.zeros((2, 64, 64, 3), dtype=np.uint8)
    predictions = model.predict(images)
    self.assertEqual(predictions.rotations.shape, (2, 5, 3))
    self.assertEqual(predictions.identity.shape, (2, 325))

  def test_from_remote_vit_large_with_camera_to_image(self):
    model = gmr.GMRModel.from_remote(
        test_versions.GMR_MAJOR_VERSION,
        gnm_shape_specs.GNMShapeVariant.HEAD,
        preset=catalog.GMRModelPreset.VIT_LARGE,
        signature='inference_with_camera_to_image',
    )
    self.assertEqual(model.signature, 'inference_with_camera_to_image')
    self.assertEqual(
        model.required_arguments, ('color_image', 'camera_to_image')
    )
    self.assertIsNone(model.batch_size)
    self.assertEqual(model.border_mode, cv2.BORDER_REPLICATE)

    intrinsics = camera.PinholeIntrinsics.from_image_sizes([(64, 64), (64, 64)])
    images = np.zeros((2, 64, 64, 3), dtype=np.uint8)
    predictions = model.predict(images, camera_to_image=intrinsics)
    self.assertEqual(predictions.rotations.shape, (2, 5, 3))
    self.assertEqual(predictions.identity.shape, (2, 325))


if __name__ == '__main__':
  absltest.main()
