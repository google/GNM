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
from typing import Self

from absl.testing import absltest
from absl.testing import parameterized
import cv2
from etils import epath
from gnm import gnm_specs
from gnm.prediction.models import catalog
from gnm.prediction.models import prediction_test_utils
from gnm.prediction.predictors import landmarks
from gnm.prediction.predictors.backends import base as backends_base
from gnm.prediction.predictors.core import rectangle
from gnm.prediction.predictors.core import region_of_interest
from gnm.prediction.predictors.metadata import inference_metadata
from gnm.prediction.predictors.metadata import landmark_metadata
from gnm.prediction.predictors.metadata import roi_info
from gnm.shape import gnm_shape_specs
import numpy as np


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


class Dense2DLandmarksTest(parameterized.TestCase):

  @parameterized.named_parameters(('isotropic', 1), ('per_axis', 2))
  def test_image_space_matches_roi_landmarks_math(self, sigma_dims: int):
    # Matches roi_landmarks_test.py: 100x100 box at (10, 20) -> 200x200 ROI.
    # roi_scale = 200 / 100 = 2.0; source coordinate and sigma scale = 1 / 2.0.
    roi_coordinates = np.array(
        [[[0.0, 0.0], [100.0, 100.0], [200.0, 200.0], [40.0, 160.0]]],
        dtype=np.float32,
    )
    roi_sigmas = np.repeat(
        np.array([[[20.0], [40.0], [60.0], [80.0]]], dtype=np.float32),
        sigma_dims,
        axis=-1,
    )
    roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(
            top_left=(10.0, 20.0), size=(100.0, 100.0)
        ),
        destination_rectangle=rectangle.Rectangle(size=(200.0, 200.0)),
    )

    mapped = landmarks.Dense2DLandmarks(
        coordinates=roi_coordinates, sigmas=roi_sigmas, rois=[roi]
    )

    np.testing.assert_allclose(
        mapped.roi_to_source_transforms,
        np.asarray([roi.roi_to_source_transform], dtype=np.float32),
    )
    np.testing.assert_allclose(
        mapped.source_to_roi_transforms,
        np.asarray([roi.source_to_roi_transform], dtype=np.float32),
    )
    np.testing.assert_allclose(
        mapped.image_coordinates,
        np.array(
            [[[10.0, 20.0], [60.0, 70.0], [110.0, 120.0], [30.0, 100.0]]],
            dtype=np.float32,
        ),
    )
    self.assertIsNotNone(mapped.image_sigmas)
    np.testing.assert_allclose(mapped.image_sigmas, roi_sigmas / 2.0)
    # ROI-space attributes remain unchanged.
    np.testing.assert_allclose(mapped.coordinates, roi_coordinates)
    self.assertIsNotNone(mapped.sigmas)
    np.testing.assert_allclose(mapped.sigmas, roi_sigmas)

  def test_image_space_with_anisotropic_roi_and_none_sigmas(self):
    roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(
            top_left=(10.0, 30.0), size=(200.0, 100.0)
        ),
        destination_rectangle=rectangle.Rectangle(size=(100.0, 200.0)),
    )

    mapped = landmarks.Dense2DLandmarks(
        coordinates=np.array([[[50.0, 100.0]]], dtype=np.float32), rois=[roi]
    )

    np.testing.assert_allclose(
        mapped.image_coordinates,
        np.array([[[110.0, 80.0]]], dtype=np.float32),
    )
    self.assertIsNone(mapped.image_sigmas)

  @parameterized.parameters(
      'normalized_coordinates',
      'normalized_sigmas',
      'roi_to_source_transforms',
      'source_to_roi_transforms',
      'image_coordinates',
      'image_sigmas',
  )
  def test_image_properties_without_rois_raise(self, property_name: str):
    landmark_output = landmarks.Dense2DLandmarks(
        coordinates=np.zeros((1, 4, 2), dtype=np.float32)
    )
    with self.assertRaisesRegex(ValueError, 'rois must be set'):
      getattr(landmark_output, property_name)

  @parameterized.named_parameters(
      (
          'unbatched_coordinates',
          np.zeros((4, 2), dtype=np.float32),
          None,
          None,
          'coordinates',
      ),
      (
          'empty_batch_coordinates',
          np.zeros((0, 4, 2), dtype=np.float32),
          None,
          None,
          'non-empty coordinates',
      ),
      (
          'mismatched_sigmas_shape',
          np.zeros((1, 4, 2), dtype=np.float32),
          np.zeros((1, 5, 1), dtype=np.float32),
          None,
          'sigmas',
      ),
      (
          'unbatched_sigmas',
          np.zeros((1, 4, 2), dtype=np.float32),
          np.zeros((1, 4), dtype=np.float32),
          None,
          'sigmas',
      ),
      (
          'invalid_sigmas_channel_dim',
          np.zeros((1, 4, 2), dtype=np.float32),
          np.zeros((1, 4, 3), dtype=np.float32),
          None,
          'sigmas',
      ),
      (
          'mismatched_rois_count',
          np.zeros((2, 4, 2), dtype=np.float32),
          None,
          [
              region_of_interest.ROI.from_box(
                  rectangle.Rectangle(size=(10.0, 10.0)), (20, 20)
              )
          ],
          'Expected 2 rois',
      ),
      (
          'empty_roi_source',
          np.zeros((1, 4, 2), dtype=np.float32),
          None,
          [
              region_of_interest.ROI(
                  source_rectangle=rectangle.Rectangle(size=(0.0, 10.0)),
                  destination_rectangle=rectangle.Rectangle(size=(20.0, 20.0)),
              )
          ],
          'non-empty source',
      ),
      (
          'empty_roi_destination',
          np.zeros((1, 4, 2), dtype=np.float32),
          None,
          [
              region_of_interest.ROI(
                  source_rectangle=rectangle.Rectangle(size=(10.0, 10.0)),
                  destination_rectangle=rectangle.Rectangle(size=(0.0, 20.0)),
              )
          ],
          'destination',
      ),
  )
  def test_invalid_inputs_raise_at_construction(
      self,
      coordinates: np.ndarray,
      sigmas: np.ndarray | None,
      rois: list[region_of_interest.ROI] | None,
      expected_regex: str,
  ):
    with self.assertRaisesRegex(ValueError, expected_regex):
      landmarks.Dense2DLandmarks(
          coordinates=coordinates, sigmas=sigmas, rois=rois
      )

  @parameterized.named_parameters(('isotropic', 1), ('per_axis', 2))
  def test_normalized_properties_per_roi(self, sigma_dims: int):
    # Heterogeneous per-item destination sizes: item 0 is (200, 100), item 1 is
    # (128, 64).
    rois = [
        region_of_interest.ROI(
            source_rectangle=rectangle.Rectangle(size=(50.0, 50.0)),
            destination_rectangle=rectangle.Rectangle(size=(200.0, 100.0)),
        ),
        region_of_interest.ROI(
            source_rectangle=rectangle.Rectangle(size=(40.0, 40.0)),
            destination_rectangle=rectangle.Rectangle(size=(128.0, 64.0)),
        ),
    ]
    coordinates = np.array(
        [[[100.0, 50.0], [200.0, 25.0]], [[64.0, 32.0], [32.0, 16.0]]],
        dtype=np.float32,
    )
    sigmas = np.repeat(
        np.array([[[15.0], [30.0]], [[9.6], [19.2]]], dtype=np.float32),
        sigma_dims,
        axis=-1,
    )
    landmark_output = landmarks.Dense2DLandmarks(
        coordinates=coordinates, sigmas=sigmas, rois=rois
    )

    np.testing.assert_allclose(
        landmark_output.normalized_coordinates,
        np.array(
            [[[0.5, 0.5], [1.0, 0.25]], [[0.5, 0.5], [0.25, 0.25]]],
            dtype=np.float32,
        ),
    )
    if sigma_dims == 1:
      expected_sigmas = np.array(
          [[[15.0 / 150.0], [30.0 / 150.0]], [[9.6 / 96.0], [19.2 / 96.0]]],
          dtype=np.float32,
      )
    else:
      expected_sigmas = np.array(
          [
              [[15.0 / 200.0, 15.0 / 100.0], [30.0 / 200.0, 30.0 / 100.0]],
              [[9.6 / 128.0, 9.6 / 64.0], [19.2 / 128.0, 19.2 / 64.0]],
          ],
          dtype=np.float32,
      )
    self.assertIsNotNone(landmark_output.normalized_sigmas)
    np.testing.assert_allclose(
        landmark_output.normalized_sigmas, expected_sigmas
    )

  def test_normalized_sigmas_none_when_sigmas_none(self):
    roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(size=(50.0, 50.0)),
        destination_rectangle=rectangle.Rectangle(size=(200.0, 100.0)),
    )
    landmark_output = landmarks.Dense2DLandmarks(
        coordinates=np.array([[[100.0, 50.0]]], dtype=np.float32),
        rois=[roi],
    )
    self.assertIsNone(landmark_output.normalized_sigmas)


class LandmarkDecoderTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('variances_2d_expanded', (2, 4)),
      ('variances_3d', (2, 4, 1)),
  )
  def test_decodes_coordinates_and_sigmas(
      self,
      raw_variances_shape: tuple[int, ...],
  ):
    batch_size, num_landmarks = raw_variances_shape[:2]
    metadata = landmark_metadata.LandmarkMetadata(
        image_key='image',
        coordinates_key='coordinates',
        variances_key='variances',
    )
    coordinates = np.ones((batch_size, num_landmarks, 2), dtype=np.float32)
    raw_outputs = {
        'coordinates': coordinates,
        'variances': np.full(raw_variances_shape, 9.0, np.float32),
    }

    result = landmarks.LandmarkDecoder(metadata=metadata)(raw_outputs)

    np.testing.assert_allclose(result.coordinates, coordinates)
    self.assertIsNotNone(result.sigmas)
    self.assertEqual(result.sigmas.shape, (batch_size, num_landmarks, 1))
    np.testing.assert_allclose(result.sigmas, 3.0)

  def test_floors_negative_variances_and_propagates_nan_as_float32(self):
    metadata = landmark_metadata.LandmarkMetadata(
        image_key='image',
        coordinates_key='coordinates',
        variances_key='variances',
    )
    coordinates = np.ones((1, 4, 2), dtype=np.float32)
    variances = np.array([[[-1e-7], [0.0], [9.0], [np.nan]]], dtype=np.float32)

    result = landmarks.LandmarkDecoder(metadata=metadata)(
        {'coordinates': coordinates, 'variances': variances}
    )

    self.assertIsNotNone(result.sigmas)
    self.assertEqual(result.sigmas.dtype, np.float32)
    np.testing.assert_allclose(result.sigmas[:, :3, 0], [[0.0, 0.0, 3.0]])
    self.assertTrue(np.isnan(result.sigmas[0, 3, 0]))

  @parameterized.named_parameters(
      (
          'empty_coordinates_key',
          '',
          'variances',
          'LandmarkMetadata.coordinates_key must not be empty',
      ),
      (
          'empty_variances_key',
          'coordinates',
          '',
          'LandmarkMetadata.variances_key must not be empty',
      ),
  )
  def test_empty_required_key_raises_at_construction(
      self,
      coordinates_key: str,
      variances_key: str,
      expected_regex: str,
  ):
    metadata = landmark_metadata.LandmarkMetadata(
        image_key='image',
        coordinates_key=coordinates_key,
        variances_key=variances_key,
    )
    with self.assertRaisesRegex(ValueError, expected_regex):
      landmarks.LandmarkDecoder(metadata=metadata)

  @parameterized.named_parameters(
      (
          'missing_coordinates_tensor',
          landmark_metadata.LandmarkMetadata(
              image_key='image',
              coordinates_key='coordinates',
              variances_key='variances',
          ),
          {},
          KeyError,
          'coordinates',
      ),
      (
          'missing_variances_tensor',
          landmark_metadata.LandmarkMetadata(
              image_key='image',
              coordinates_key='coordinates',
              variances_key='variances',
          ),
          {'coordinates': np.zeros((1, 4, 2), dtype=np.float32)},
          KeyError,
          'variances',
      ),
      (
          'mismatched_sigmas_rejected',
          landmark_metadata.LandmarkMetadata(
              image_key='image',
              coordinates_key='coordinates',
              variances_key='variances',
          ),
          {
              'coordinates': np.zeros((1, 4, 2), dtype=np.float32),
              'variances': np.ones((1, 5), dtype=np.float32),
          },
          ValueError,
          'Expected sigmas of shape',
      ),
  )
  def test_invalid_landmark_outputs_raise(
      self,
      metadata: landmark_metadata.LandmarkMetadata,
      raw_outputs: dict[str, np.ndarray],
      expected_error: type[Exception],
      expected_regex: str,
  ):
    decoder = landmarks.LandmarkDecoder(metadata=metadata)
    with self.assertRaisesRegex(expected_error, expected_regex):
      decoder(raw_outputs)


class LandmarkModelTest(parameterized.TestCase):

  def _make_landmark_metadata(
      self,
      *,
      roi_size: tuple[int, int] = (64, 64),
      expansion_factor: float = 0.25,
      crop_to_image: bool = False,
      use_full_image: bool = False,
      padding_mode: str = 'replicate',
  ) -> inference_metadata.InferenceMetadata:
    return inference_metadata.InferenceMetadata(
        roi_info=roi_info.ROIInfo(
            roi_size=roi_info.ROISize(width=roi_size[0], height=roi_size[1]),
            expansion_factor=expansion_factor,
            crop_to_image=crop_to_image,
            use_full_image=use_full_image,
            padding_mode=padding_mode,
        ),
        default_signature='face_dense_599',
        signatures=(
            inference_metadata.SignatureGroup(
                signature_name='face_dense_599',
                required_arguments=('color_image',),
                tasks=(
                    inference_metadata.TaskMetadata(
                        name='landmarks',
                        landmarks=landmark_metadata.LandmarkMetadata(
                            image_key='color_image',
                            coordinates_key='coordinates_599',
                            variances_key='variances_599',
                        ),
                    ),
                ),
            ),
            inference_metadata.SignatureGroup(
                signature_name='custom_queries',
                required_arguments=('image', 'queries'),
                tasks=(
                    inference_metadata.TaskMetadata(
                        name='landmarks',
                        landmarks=landmark_metadata.LandmarkMetadata(
                            image_key='',
                            coordinates_key='coordinates_custom',
                            variances_key='variances_custom',
                        ),
                    ),
                ),
            ),
        ),
    )

  def test_predict_and_with_signature_refresh_cached_decoder(self):
    backend = _FakeBackend(
        outputs_by_signature={
            'face_dense_599': {
                'coordinates_599': np.ones((2, 599, 2), dtype=np.float32),
                'variances_599': np.full((2, 599), 0.25, dtype=np.float32),
            },
            'custom_queries': {
                'coordinates_custom': (
                    np.ones((2, 10, 2), dtype=np.float32) * 2.0
                ),
                'variances_custom': np.full((2, 10), 2.25, dtype=np.float32),
            },
        }
    )
    model_599 = landmarks.LandmarkModel(
        backend=backend,
        metadata=self._make_landmark_metadata(),
        signature='face_dense_599',
    )
    self.assertEqual(model_599.image_key, 'color_image')
    images = np.zeros((2, 64, 64, 3), dtype=np.uint8)
    landmarks_599 = model_599.predict(images)
    self.assertEqual(landmarks_599.coordinates.shape, (2, 599, 2))
    self.assertIsNotNone(landmarks_599.sigmas)
    self.assertEqual(landmarks_599.sigmas.shape, (2, 599, 1))
    self.assertIn('color_image', backend.calls[0][1])

    # Switching signature must refresh cached_property `decoder` while sharing
    # `backend`.
    model_custom = model_599.with_signature('custom_queries')
    self.assertIs(model_custom.backend, model_599.backend)
    self.assertIsNot(model_custom.decoder, model_599.decoder)
    self.assertEqual(model_custom.image_key, 'image')

    queries = np.zeros((2, 10, 3), dtype=np.float32)
    landmarks_custom = model_custom.predict(images, queries=queries)
    self.assertEqual(landmarks_custom.coordinates.shape, (2, 10, 2))
    self.assertIsNotNone(landmarks_custom.sigmas)
    np.testing.assert_allclose(landmarks_custom.sigmas, 1.5)
    self.assertIn('image', backend.calls[1][1])

  def test_from_path_and_metadata(self):
    checkpoint_dir = self.create_tempdir().full_path
    model = landmarks.LandmarkModel.from_path_and_metadata(
        checkpoint_dir,
        backend_cls=_FakeBackend,
        metadata=self._make_landmark_metadata(),
    )
    self.assertEqual(model.signature, 'face_dense_599')
    self.assertEqual(model.image_key, 'color_image')

  @parameterized.named_parameters(
      (
          'missing_landmark_task',
          inference_metadata.SignatureGroup(signature_name='serving'),
          'Expected exactly 1 landmarks',
      ),
      (
          'default_image_key_not_required',
          inference_metadata.SignatureGroup(
              signature_name='serving',
              tasks=(
                  inference_metadata.TaskMetadata(
                      landmarks=landmark_metadata.LandmarkMetadata(
                          image_key='',
                          coordinates_key='coordinates',
                          variances_key='variances',
                      )
                  ),
              ),
          ),
          'is not a required argument',
      ),
  )
  def test_invalid_signature_metadata_raises_at_construction(
      self,
      signature_group: inference_metadata.SignatureGroup,
      expected_regex: str,
  ):
    metadata = inference_metadata.InferenceMetadata(
        roi_info=roi_info.ROIInfo(),
        signatures=(signature_group,),
    )
    with self.assertRaisesRegex(ValueError, expected_regex):
      landmarks.LandmarkModel(
          backend=_FakeBackend(),
          metadata=metadata,
          signature='serving',
      )

  def test_predict_from_rois_chunking_and_kwargs(self):
    backend = _FakeBackend(
        outputs_by_signature={
            'custom_queries': {
                'coordinates_custom': np.ones((1, 10, 2), dtype=np.float32),
                'variances_custom': np.full((1, 10), 0.8**2, dtype=np.float32),
            },
        }
    )
    model = landmarks.LandmarkModel(
        backend=backend,
        metadata=self._make_landmark_metadata(),
        signature='custom_queries',
    )
    images = [np.zeros((80, 80, 3), dtype=np.uint8) for _ in range(5)]
    rois = [
        region_of_interest.ROI(
            source_rectangle=rectangle.Rectangle(
                top_left=(0.0, 0.0), size=(50.0, 50.0)
            ),
            destination_rectangle=rectangle.Rectangle(size=(64.0, 64.0)),
        )
        for _ in range(5)
    ]
    queries = np.arange(5 * 10 * 3, dtype=np.float32).reshape(5, 10, 3)

    predictions = model.predict_from_rois(
        images, rois, batch_size=2, queries=queries
    )

    self.assertLen(backend.calls, 3)
    expected_chunks = [(0, 2), (2, 4), (4, 5)]
    for (_, call_inputs), (start, end) in zip(
        backend.calls, expected_chunks, strict=True
    ):
      self.assertEqual(call_inputs['queries'].shape, (end - start, 10, 3))
      np.testing.assert_array_equal(call_inputs['queries'], queries[start:end])
    self.assertEqual(predictions.coordinates.shape, (5, 10, 2))
    self.assertIsNotNone(predictions.sigmas)
    self.assertEqual(predictions.sigmas.shape, (5, 10, 1))
    self.assertLen(predictions.rois, 5)
    np.testing.assert_allclose(predictions.normalized_coordinates, 1.0 / 64.0)
    self.assertIsNotNone(predictions.normalized_sigmas)
    np.testing.assert_allclose(predictions.normalized_sigmas, 0.8 / 64.0)

  def test_predict_attaches_identity_rois_and_normalized_properties(self):
    coordinates = np.broadcast_to(
        np.array([[[32.0, 16.0]]], dtype=np.float32), (2, 599, 2)
    ).copy()
    backend = _FakeBackend(
        outputs_by_signature={
            'face_dense_599': {
                'coordinates_599': coordinates,
                'variances_599': np.full((2, 599), 4.8**2, dtype=np.float32),
            },
        }
    )
    model = landmarks.LandmarkModel(
        backend=backend,
        metadata=self._make_landmark_metadata(),
        signature='face_dense_599',
    )
    images = np.zeros((2, 64, 128, 3), dtype=np.uint8)
    predictions = model.predict(images)

    self.assertIsNotNone(predictions.rois)
    self.assertLen(predictions.rois, 2)
    for roi in predictions.rois:
      np.testing.assert_allclose(roi.source_rectangle.size, (128.0, 64.0))
      np.testing.assert_allclose(roi.destination_rectangle.size, (128.0, 64.0))
    np.testing.assert_allclose(predictions.image_coordinates, coordinates)
    np.testing.assert_allclose(
        predictions.normalized_coordinates,
        np.broadcast_to(
            np.array([[[0.25, 0.25]]], dtype=np.float32), (2, 599, 2)
        ),
    )
    self.assertIsNotNone(predictions.normalized_sigmas)
    # Isotropic sigma scale is (128 + 64) * 0.5 = 96.0 -> 4.8 / 96.0 = 0.05.
    np.testing.assert_allclose(predictions.normalized_sigmas, 0.05)

  def test_predict_from_rois_attaches_rois_and_normalized_properties(self):
    coordinates = np.broadcast_to(
        np.array([[[16.0, 32.0]]], dtype=np.float32), (2, 599, 2)
    ).copy()
    backend = _FakeBackend(
        outputs_by_signature={
            'face_dense_599': {
                'coordinates_599': coordinates,
                'variances_599': np.full((2, 599), 3.2**2, dtype=np.float32),
            },
        }
    )
    model = landmarks.LandmarkModel(
        backend=backend,
        metadata=self._make_landmark_metadata(),
        signature='face_dense_599',
    )
    images = [np.zeros((100, 120, 3), dtype=np.uint8) for _ in range(2)]
    rois = [
        region_of_interest.ROI(
            source_rectangle=rectangle.Rectangle(
                top_left=(10.0, 20.0), size=(64.0, 64.0)
            ),
            destination_rectangle=rectangle.Rectangle(size=(64.0, 64.0)),
        )
        for _ in range(2)
    ]

    predictions = model.predict_from_rois(images, rois)

    self.assertEqual(predictions.rois, tuple(rois))
    np.testing.assert_allclose(
        predictions.normalized_coordinates,
        np.broadcast_to(
            np.array([[[0.25, 0.5]]], dtype=np.float32), (2, 599, 2)
        ),
    )
    self.assertIsNotNone(predictions.normalized_sigmas)
    np.testing.assert_allclose(predictions.normalized_sigmas, 0.05)
    np.testing.assert_allclose(
        predictions.image_coordinates,
        np.broadcast_to(
            np.array([[[26.0, 52.0]]], dtype=np.float32), (2, 599, 2)
        ),
    )

  @parameterized.named_parameters(
      ('image_bounds_enabled', 'outside_image', True, (40.0, 40.0)),
      ('image_bounds_disabled', 'outside_image', False, (-15.0, -15.0)),
      ('mixed_visible_and_padded', 'mixed', True, (40.0, 40.0)),
      ('out_of_roi_still_excluded', 'outside_roi', True, (-15.0, -15.0)),
      ('ordinary_visible_landmarks', 'ordinary', True, (40.0, 40.0)),
  )
  def test_find_initial_roi_scores_only_eligible_landmarks(
      self, mode, crop_to_image, expected_top_left
  ):

    class _PaddedCropBackend(_FakeBackend):
      """Local outputs distinguishing padded and unpadded crops."""

      def __call__(self, inputs, *, signature):
        del signature
        crops = inputs['color_image']
        coordinates = np.zeros((len(crops), 2, 2), dtype=np.float32)
        sigmas = np.ones((len(crops), 2, 1), dtype=np.float32)
        for index, crop in enumerate(crops):
          padded = crop[0, 0, 0] == 0
          coordinates[index] = [[1.0, 1.0], [2.0, 2.0]]
          if mode == 'outside_image':
            sigmas[index] = 0.1 if padded else 1.0
          elif mode == 'mixed':
            coordinates[index] = [[1.0, 1.0], [10.0, 10.0]]
            sigmas[index, :, 0] = [0.01, 1.5] if padded else [1.0, 1.0]
          elif mode == 'ordinary':
            coordinates[index] = [[10.0, 10.0], [11.0, 11.0]]
            sigmas[index] = 2.0 if padded else 1.0
          else:
            coordinates[index] = (
                [[10.0, 10.0], [11.0, 11.0]] if padded
                else [[-1.0, -1.0], [-2.0, -2.0]]
            )
            sigmas[index] = 1.0 if padded else 0.01
        return {'coordinates_599': coordinates, 'variances_599': sigmas**2}

    model = landmarks.LandmarkModel(
        backend=_PaddedCropBackend(),
        metadata=self._make_landmark_metadata(
            roi_size=(20, 20), crop_to_image=crop_to_image,
            padding_mode='constant',
        ),
        signature='face_dense_599',
    )
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    initial_roi = model.find_initial_roi(
        image, roi_size_ratios=(0.75,), overlap=0.0, padding=0.2
    )
    np.testing.assert_array_equal(
        initial_roi.source_rectangle.top_left, expected_top_left
    )
    if crop_to_image:
      prediction = model.predict_from_rois([image], [initial_roi])
      self.assertTrue(np.all(prediction.image_coordinates >= 0.0))
      self.assertTrue(np.all(prediction.image_coordinates <= 100.0))

  def test_find_initial_roi_selects_lowest_uncertainty(self):

    class _IntensityBackend(backends_base.InferenceBackend):
      """Scores crops inversely to mean pixel intensity."""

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
        return ()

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
        del signature
        crops = inputs['color_image']
        batch_size = crops.shape[0]
        mean_intensity = (
            np.mean(crops, axis=(1, 2, 3), dtype=np.float32) / 255.0
        )
        sigma_values = 10.0 * (1.0 - mean_intensity) + 0.1
        coordinates = np.full((batch_size, 599, 2), 32.0, dtype=np.float32)
        sigmas = np.repeat(sigma_values[:, np.newaxis, np.newaxis], 599, axis=1)
        sigmas = np.repeat(sigmas, 2, axis=2)
        return {'coordinates_599': coordinates, 'variances_599': sigmas**2}

    model = landmarks.LandmarkModel(
        backend=_IntensityBackend(),
        metadata=self._make_landmark_metadata(
            roi_size=(32, 32), crop_to_image=True
        ),
        signature='face_dense_599',
    )
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[20:60, 20:60, :] = 255
    initial_roi = model.find_initial_roi(
        image, roi_size_ratios=(0.4,), overlap=0.8
    )
    self.assertIsInstance(initial_roi, region_of_interest.ROI)
    np.testing.assert_allclose(
        initial_roi.destination_rectangle.size, (32.0, 32.0)
    )
    target_box = rectangle.Rectangle(top_left=(20.0, 20.0), size=(40.0, 40.0))
    self.assertGreater(initial_roi.source_rectangle.iou(target_box), 0.5)

  def test_find_initial_roi_crop_to_image_masks_out_of_roi_coordinates(self):

    class _OutOfRoiBackend(backends_base.InferenceBackend):
      """Returns low sigmas only on out-of-ROI landmarks for dark crops."""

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
        return ()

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
        del signature
        crops = inputs['color_image']
        batch_size = crops.shape[0]
        mean_intensity = np.mean(crops, axis=(1, 2, 3), dtype=np.float32)
        coordinates = np.full((batch_size, 10, 2), 16.0, dtype=np.float32)
        sigmas = np.full((batch_size, 10, 1), 2.0, dtype=np.float32)
        for i, intensity in enumerate(mean_intensity):
          if intensity < 200.0:
            # Nine out-of-ROI points with near-zero sigma and one in-ROI point
            # with high sigma: unmasked mean ~1.0 < 2.0, masked mean 10.0 > 2.0.
            coordinates[i, :9] = [-5.0, -5.0]
            sigmas[i, :9] = 0.01
            coordinates[i, 9] = [16.0, 16.0]
            sigmas[i, 9] = 10.0
          else:
            # Prefer higher overlap within bright crops.
            sigmas[i] = 2.0 - intensity / 255.0
        return {'coordinates_599': coordinates, 'variances_599': sigmas**2}

    model = landmarks.LandmarkModel(
        backend=_OutOfRoiBackend(),
        metadata=self._make_landmark_metadata(
            roi_size=(32, 32), crop_to_image=True
        ),
        signature='face_dense_599',
    )
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[20:60, 20:60, :] = 255
    initial_roi = model.find_initial_roi(
        image, roi_size_ratios=(0.4,), overlap=0.8
    )
    target_box = rectangle.Rectangle(top_left=(20.0, 20.0), size=(40.0, 40.0))
    self.assertGreater(initial_roi.source_rectangle.iou(target_box), 0.5)

  def test_predict_from_image_default_refinement_without_roi_uses_two_steps(
      self,
  ):
    coordinates = np.linspace(16.0, 48.0, 599 * 2, dtype=np.float32).reshape(
        1, 599, 2
    )
    backend = _FakeBackend(
        outputs_by_signature={
            'face_dense_599': {
                'coordinates_599': coordinates,
                'variances_599': np.full((1, 599), 0.2**2, dtype=np.float32),
            },
        }
    )
    model = landmarks.LandmarkModel(
        backend=backend,
        metadata=self._make_landmark_metadata(
            roi_size=(64, 64), crop_to_image=True, use_full_image=True
        ),
        signature='face_dense_599',
    )
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    predictions = model.predict_from_image(image)

    self.assertEqual(predictions.coordinates.shape, (1, 599, 2))
    self.assertIsNotNone(predictions.sigmas)
    # Default without roi: 1 initial + 2 refinement steps = 3 calls.
    self.assertLen(backend.calls, 3)

  def test_predict_from_image_default_refinement_with_roi_uses_zero_steps(self):
    coordinates = np.linspace(16.0, 48.0, 599 * 2, dtype=np.float32).reshape(
        1, 599, 2
    )
    backend = _FakeBackend(
        outputs_by_signature={
            'face_dense_599': {
                'coordinates_599': coordinates,
                'variances_599': np.full((1, 599), 0.2**2, dtype=np.float32),
            },
        }
    )
    model = landmarks.LandmarkModel(
        backend=backend,
        metadata=self._make_landmark_metadata(
            roi_size=(64, 64), crop_to_image=True, use_full_image=True
        ),
        signature='face_dense_599',
    )
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    initial_roi = model.full_image_roi(image)
    predictions = model.predict_from_image(image, roi=initial_roi)

    self.assertEqual(predictions.coordinates.shape, (1, 599, 2))
    self.assertIsNotNone(predictions.sigmas)
    # Default with roi: 1 initial call + 0 refinement steps = 1 call.
    self.assertLen(backend.calls, 1)

  def test_predict_from_image_with_roi_and_explicit_refinement_steps(self):
    coordinates = np.linspace(16.0, 48.0, 599 * 2, dtype=np.float32).reshape(
        1, 599, 2
    )
    backend = _FakeBackend(
        outputs_by_signature={
            'face_dense_599': {
                'coordinates_599': coordinates,
                'variances_599': np.full((1, 599), 0.2**2, dtype=np.float32),
            },
        }
    )
    model = landmarks.LandmarkModel(
        backend=backend,
        metadata=self._make_landmark_metadata(
            roi_size=(64, 64), crop_to_image=True, use_full_image=True
        ),
        signature='face_dense_599',
    )
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    initial_roi = model.full_image_roi(image)
    predictions = model.predict_from_image(
        image, roi=initial_roi, refinement_steps=2
    )

    self.assertEqual(predictions.coordinates.shape, (1, 599, 2))
    self.assertIsNotNone(predictions.sigmas)
    # Explicit refinement_steps=2 with roi: 1 + 2 = 3 calls.
    self.assertLen(backend.calls, 3)

  def test_predict_from_image_negative_refinement_steps_raises(self):
    model = landmarks.LandmarkModel(
        backend=_FakeBackend(),
        metadata=self._make_landmark_metadata(),
        signature='face_dense_599',
    )
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    with self.assertRaisesRegex(ValueError, 'must be non-negative'):
      model.predict_from_image(image, refinement_steps=-1)

  def test_predict_from_image_forwards_kwargs_to_find_initial_roi(self):
    backend = _FakeBackend(
        outputs_by_signature={
            'custom_queries': {
                'coordinates_custom': np.ones((1, 10, 2), dtype=np.float32),
                'variances_custom': np.full((1, 10), 0.5**2, dtype=np.float32),
            },
        }
    )
    model = landmarks.LandmarkModel(
        backend=backend,
        metadata=self._make_landmark_metadata(
            roi_size=(32, 32), use_full_image=False
        ),
        signature='custom_queries',
    )
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    queries = np.zeros((1, 10, 3), dtype=np.float32)

    predictions = model.predict_from_image(
        image, refinement_steps=0, queries=queries
    )

    self.assertEqual(predictions.coordinates.shape, (1, 10, 2))
    self.assertGreaterEqual(len(backend.calls), 2)
    # Sliding-window calls in find_initial_roi broadcast queries to chunk batch.
    self.assertGreater(backend.calls[0][1]['image'].shape[0], 1)
    for _, inputs in backend.calls:
      self.assertEqual(
          inputs['queries'].shape, (inputs['image'].shape[0], 10, 3)
      )

  def test_predict_from_image_refinement_clips_and_filters_non_finite_points(
      self,
  ):
    raw_coordinates = np.array(
        [[
            [-50.0, 32.0],
            [150.0, 150.0],
            [32.0, 32.0],
            [np.inf, -np.inf],
            [np.nan, 10.0],
        ]],
        dtype=np.float32,
    )
    backend = _FakeBackend(
        outputs_by_signature={
            'face_dense_599': {
                'coordinates_599': raw_coordinates,
                'variances_599': np.full((1, 5), 0.2**2, dtype=np.float32),
            },
        }
    )
    model = landmarks.LandmarkModel(
        backend=backend,
        metadata=self._make_landmark_metadata(
            roi_size=(64, 64), crop_to_image=True, use_full_image=True
        ),
        signature='face_dense_599',
    )
    image = np.zeros((100, 120, 3), dtype=np.uint8)
    initial_roi = model.full_image_roi(image)
    initial_image_coords = landmarks.Dense2DLandmarks(
        coordinates=raw_coordinates, rois=[initial_roi]
    ).image_coordinates[0]
    expected_refined_roi = model.roi_from_points(
        initial_image_coords, image_size=(120, 100), clip_to_image=True
    )

    predictions = model.predict_from_image(image, refinement_steps=1)

    self.assertLen(backend.calls, 2)
    self.assertIsNotNone(predictions.rois)
    self.assertLen(predictions.rois, 1)
    np.testing.assert_allclose(
        predictions.rois[0].source_rectangle.top_left,
        expected_refined_roi.source_rectangle.top_left,
    )
    np.testing.assert_allclose(
        predictions.rois[0].source_rectangle.size,
        expected_refined_roi.source_rectangle.size,
    )

  def test_predict_from_image_works_with_static_batch_size_gt_one(self):
    class _StaticBatchBackend(_FakeBackend):

      def get_input_spec(
          self, *, signature: str
      ) -> Mapping[str, backends_base.ArraySpec]:
        del signature
        return {
            'color_image': backends_base.ArraySpec(
                shape=(2, 64, 64, 3), dtype=np.dtype(np.uint8)
            )
        }

      def __call__(
          self, inputs: Mapping[str, np.ndarray], *, signature: str
      ) -> dict[str, np.ndarray]:
        if inputs['color_image'].shape[0] != 2:
          raise ValueError(
              f"Expected static batch size 2, got {inputs['color_image'].shape}"
          )
        return super().__call__(inputs, signature=signature)

    backend = _StaticBatchBackend(
        outputs_by_signature={
            'face_dense_599': {
                'coordinates_599': np.array(
                    [[[10.0, 10.0], [50.0, 50.0]]], dtype=np.float32
                ),
                'variances_599': np.full((1, 2), 0.2**2, dtype=np.float32),
            },
        }
    )
    model = landmarks.LandmarkModel(
        backend=backend,
        metadata=self._make_landmark_metadata(
            roi_size=(64, 64), use_full_image=True
        ),
        signature='face_dense_599',
    )
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    predictions = model.predict_from_image(image, refinement_steps=1)

    self.assertLen(backend.calls, 2)
    for _, call_inputs in backend.calls:
      self.assertEqual(call_inputs['color_image'].shape, (2, 64, 64, 3))
    self.assertEqual(predictions.coordinates.shape, (1, 2, 2))
    self.assertLen(predictions.rois, 1)

  @parameterized.named_parameters(
      ('identical_points', [[[32.0, 32.0], [32.0, 32.0]]]),
      ('collinear_points', [[[10.0, 32.0], [50.0, 32.0]]]),
      ('all_nan_points', [[[np.nan, np.nan], [np.nan, np.nan]]]),
      ('all_clipped_to_edge', [[[-50.0, 10.0], [-10.0, 50.0]]]),
  )
  def test_predict_from_rois_refinement_falls_back_on_degenerate_points(
      self, raw_coordinates_list: list[list[list[float]]]
  ):
    raw_coordinates = np.array(raw_coordinates_list, dtype=np.float32)
    backend = _FakeBackend(
        outputs_by_signature={
            'face_dense_599': {
                'coordinates_599': raw_coordinates,
                'variances_599': np.full((1, 2), 0.2**2, dtype=np.float32),
            },
        }
    )
    model = landmarks.LandmarkModel(
        backend=backend,
        metadata=self._make_landmark_metadata(
            roi_size=(64, 64), crop_to_image=True, use_full_image=True
        ),
        signature='face_dense_599',
    )
    image = np.zeros((100, 120, 3), dtype=np.uint8)
    initial_roi = model.full_image_roi(image)

    predictions = model.predict_from_rois(
        [image], [initial_roi], refinement_steps=1
    )

    self.assertLen(backend.calls, 2)
    self.assertIsNotNone(predictions.rois)
    self.assertLen(predictions.rois, 1)
    np.testing.assert_allclose(
        predictions.rois[0].source_rectangle.top_left,
        initial_roi.source_rectangle.top_left,
    )
    np.testing.assert_allclose(
        predictions.rois[0].source_rectangle.size,
        initial_roi.source_rectangle.size,
    )

  def test_from_custom_dir_tflite(self):
    ckpt_dir = prediction_test_utils.create_fake_landmark_tflite_dir(
        self.create_tempdir().full_path, roi_size=(32, 32), static_batch_size=1
    )
    model = landmarks.LandmarkModel.from_custom_dir(ckpt_dir)
    self.assertEqual(model.batch_size, 1)
    predictions = model.predict(np.zeros((1, 32, 32, 3), dtype=np.uint8))
    self.assertEqual(predictions.coordinates.shape, (1, 16, 2))

  def test_find_initial_roi_and_predict_from_image_static_batch_tflite(self):
    ckpt_dir = prediction_test_utils.create_fake_landmark_tflite_dir(
        self.create_tempdir().full_path, roi_size=(32, 32), static_batch_size=1
    )
    model = landmarks.LandmarkModel.from_custom_dir(ckpt_dir)
    self.assertEqual(model.batch_size, 1)
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    predictions = model.predict_from_image(image, refinement_steps=1)
    self.assertEqual(predictions.coordinates.shape, (1, 16, 2))

  def test_num_landmarks_from_metadata_indices(self):
    metadata = inference_metadata.InferenceMetadata(
        roi_info=roi_info.ROIInfo(
            roi_size=roi_info.ROISize(width=64, height=64)
        ),
        default_signature='serving_default',
        signatures=(
            inference_metadata.SignatureGroup(
                signature_name='serving_default',
                required_arguments=('image',),
                tasks=(
                    inference_metadata.TaskMetadata(
                        name='landmarks',
                        landmarks=landmark_metadata.LandmarkMetadata(
                            image_key='image',
                            coordinates_key='coordinates',
                            variances_key='variances',
                            landmark_indices=(10, 20, 30, 40),
                        ),
                    ),
                ),
            ),
        ),
    )
    model = landmarks.LandmarkModel(
        backend=_FakeBackend(outputs_by_signature={'serving_default': {}}),
        metadata=metadata,
        signature='serving_default',
    )
    self.assertEqual(model.num_landmarks, 4)

  def test_num_landmarks_falls_back_to_output_spec_or_none(self):
    ckpt_dir = prediction_test_utils.create_fake_landmark_tflite_dir(
        self.create_tempdir().full_path, roi_size=(32, 32), static_batch_size=1
    )
    tflite_model = landmarks.LandmarkModel.from_custom_dir(ckpt_dir)
    self.assertEqual(tflite_model.num_landmarks, 16)

    fake_model = landmarks.LandmarkModel(
        backend=_FakeBackend(outputs_by_signature={'face_dense_599': {}}),
        metadata=self._make_landmark_metadata(),
        signature='face_dense_599',
    )
    self.assertIsNone(fake_model.num_landmarks)


class LandmarkModelRemoteTest(
    prediction_test_utils.MockRemotePredictionModelsTestCase
):

  def test_from_remote_vit_large(self):
    model = landmarks.LandmarkModel.from_remote(
        gnm_specs.GNMMajorVersion.V4,
        gnm_shape_specs.GNMShapeVariant.HEAD,
        preset=catalog.LandmarkModelPreset.VIT_LARGE,
    )
    self.assertEqual(model.signature, 'serving_default')
    self.assertEqual(model.batch_size, 1)
    self.assertEqual(model.border_mode, cv2.BORDER_CONSTANT)

  def test_from_remote_edge_xxs(self):
    model = landmarks.LandmarkModel.from_remote(
        gnm_specs.GNMMajorVersion.V4,
        gnm_shape_specs.GNMShapeVariant.HEAD,
        preset=catalog.LandmarkModelPreset.EDGE_XXS,
        roi_framing_policy=region_of_interest.ROIFramingPolicy.DIRECT_RESIZE,
    )
    self.assertEqual(model.signature, 'serving_default')
    self.assertEqual(model.batch_size, 1)
    self.assertEqual(
        model.roi_framing_policy,
        region_of_interest.ROIFramingPolicy.DIRECT_RESIZE,
    )


if __name__ == '__main__':
  absltest.main()
