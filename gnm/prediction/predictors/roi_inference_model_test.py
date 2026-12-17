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

from collections.abc import Callable, Mapping
import dataclasses
from typing import Any, Self
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import cv2
from etils import epath
from gnm.prediction.predictors import inference_model
from gnm.prediction.predictors import roi_inference_model
from gnm.prediction.predictors.backends import base as backends_base
from gnm.prediction.predictors.core import rectangle
from gnm.prediction.predictors.core import region_of_interest
from gnm.prediction.predictors.metadata import inference_metadata
from gnm.prediction.predictors.metadata import roi_info
import jaxtyping as jt
import numpy as np


class _FakeBackend(backends_base.InferenceBackend):
  """In-memory fake backend recording calls and returning canned outputs."""

  def __init__(
      self,
      outputs_by_signature: Mapping[str, dict[str, np.ndarray]] | None = None,
      path: epath.PathLike | None = None,
      input_specs_by_signature: (
          Mapping[str, Mapping[str, backends_base.ArraySpec]] | None
      ) = None,
      output_specs_by_signature: (
          Mapping[str, Mapping[str, backends_base.ArraySpec]] | None
      ) = None,
      options: backends_base.BackendOptions | None = None,
  ) -> None:
    self.outputs_by_signature = dict(outputs_by_signature or {})
    self.calls: list[tuple[str, dict[str, np.ndarray]]] = []
    self.path = path
    self.input_specs_by_signature = dict(input_specs_by_signature or {})
    self.output_specs_by_signature = dict(output_specs_by_signature or {})
    self.options = options

  @classmethod
  def from_path(
      cls,
      path: epath.PathLike,
      *,
      options: backends_base.BackendOptions | None = None,
  ) -> Self:
    return cls(path=path, options=options)

  def __call__(
      self, inputs: Mapping[str, np.ndarray], *, signature: str
  ) -> dict[str, np.ndarray]:
    self.calls.append((signature, dict(inputs)))
    if signature in self.outputs_by_signature:
      return self.outputs_by_signature[signature]
    return {}

  @property
  def signature_names(self) -> tuple[str, ...]:
    return tuple(self.outputs_by_signature.keys())

  def get_input_spec(
      self, *, signature: str
  ) -> Mapping[str, backends_base.ArraySpec]:
    if signature in self.input_specs_by_signature:
      return self.input_specs_by_signature[signature]
    return {}

  def get_output_spec(
      self, *, signature: str
  ) -> Mapping[str, backends_base.ArraySpec]:
    if signature in self.output_specs_by_signature:
      return self.output_specs_by_signature[signature]
    return {}


@dataclasses.dataclass(frozen=True, kw_only=True)
class _FakeROIInferenceModel(
    roi_inference_model.ROIInferenceModel[dict[str, Any]]
):

  @property
  def decoder(self) -> Callable[[Mapping[str, np.ndarray]], dict[str, Any]]:
    return lambda raw: {'signature': self.signature, **raw}


class ROIInferenceModelTest(parameterized.TestCase):

  def _make_metadata(self) -> inference_metadata.InferenceMetadata:
    return inference_metadata.InferenceMetadata(
        roi_info=roi_info.ROIInfo(),
        default_signature='sig_a',
        signatures=(
            inference_metadata.SignatureGroup(
                signature_name='sig_a',
                required_arguments=('image',),
            ),
            inference_metadata.SignatureGroup(
                signature_name='sig_b',
                required_arguments=('image', 'extra_arg'),
            ),
        ),
    )

  def test_inherits_inference_model_and_with_signature_preserves_policy(self):
    model = _FakeROIInferenceModel(
        backend=_FakeBackend(),
        metadata=self._make_metadata(),
        signature='sig_a',
        roi_framing_policy=region_of_interest.ROIFramingPolicy.DIRECT_RESIZE,
    )
    self.assertIsInstance(model, inference_model.InferenceModel)
    switched = model.with_signature('sig_b')
    self.assertEqual(switched.signature, 'sig_b')
    self.assertEqual(
        switched.roi_framing_policy,
        region_of_interest.ROIFramingPolicy.DIRECT_RESIZE,
    )

  def test_roi_properties_defaults(self):
    model = _FakeROIInferenceModel(
        backend=_FakeBackend(),
        metadata=self._make_metadata(),
        signature='sig_a',
    )
    self.assertEqual(model.roi_expansion_factor, 0.0)
    self.assertFalse(model.crop_to_image)
    self.assertEqual(
        model.padding_mode, region_of_interest.PaddingMode.REPLICATE
    )
    self.assertEqual(model.border_mode, cv2.BORDER_REPLICATE)
    with self.assertRaisesRegex(
        ValueError, 'metadata.roi_info.roi_size is unset'
    ):
      _ = model.roi_size

  def test_roi_properties_populated(self):
    metadata = dataclasses.replace(
        self._make_metadata(),
        roi_info=roi_info.ROIInfo(
            roi_size=roi_info.ROISize(width=128, height=96),
            expansion_factor=0.3,
            crop_to_image=True,
            padding_mode='constant',
        ),
    )
    model = _FakeROIInferenceModel(
        backend=_FakeBackend(),
        metadata=metadata,
        signature='sig_a',
    )
    self.assertEqual(model.roi_size, (128, 96))
    self.assertAlmostEqual(model.roi_expansion_factor, 0.3)
    self.assertTrue(model.crop_to_image)
    self.assertEqual(
        model.padding_mode, region_of_interest.PaddingMode.CONSTANT
    )
    self.assertEqual(model.border_mode, cv2.BORDER_CONSTANT)

  def test_post_init_rejects_invalid_padding_mode(self):
    metadata = dataclasses.replace(
        self._make_metadata(),
        roi_info=roi_info.ROIInfo(padding_mode='invalid_padding_mode'),
    )
    with self.assertRaises(ValueError):
      _FakeROIInferenceModel(
          backend=_FakeBackend(),
          metadata=metadata,
          signature='sig_a',
      )

  def test_from_path_and_metadata_forwards_roi_framing_policy(self):
    checkpoint_dir = self.create_tempdir().full_path
    model = _FakeROIInferenceModel.from_path_and_metadata(
        checkpoint_dir,
        backend_cls=_FakeBackend,
        metadata=self._make_metadata(),
        roi_framing_policy=region_of_interest.ROIFramingPolicy.DIRECT_RESIZE,
    )
    self.assertEqual(
        model.roi_framing_policy,
        region_of_interest.ROIFramingPolicy.DIRECT_RESIZE,
    )

  def test_from_path_and_metadata_forwards_resolved_options(self):
    checkpoint_dir = self.create_tempdir().full_path
    model_with_accelerator = _FakeROIInferenceModel.from_path_and_metadata(
        checkpoint_dir,
        backend_cls=_FakeBackend,
        metadata=self._make_metadata(),
        accelerator='gpu',
    )
    self.assertIsInstance(model_with_accelerator.backend, _FakeBackend)
    self.assertEqual(
        model_with_accelerator.backend.options,
        backends_base.BackendOptions(accelerator=backends_base.Accelerator.GPU),
    )

    explicit_options = backends_base.BackendOptions(accelerator='gpu')
    model_with_options = _FakeROIInferenceModel.from_path_and_metadata(
        checkpoint_dir,
        backend_cls=_FakeBackend,
        metadata=self._make_metadata(),
        backend_options=explicit_options,
    )
    self.assertIsInstance(model_with_options.backend, _FakeBackend)
    self.assertEqual(model_with_options.backend.options, explicit_options)

  def test_from_path_and_metadata_rejects_both_accelerator_and_options(self):
    checkpoint_dir = self.create_tempdir().full_path
    with self.assertRaises(ValueError):
      _FakeROIInferenceModel.from_path_and_metadata(
          checkpoint_dir,
          backend_cls=_FakeBackend,
          metadata=self._make_metadata(),
          accelerator='gpu',
          backend_options=backends_base.BackendOptions(),
      )

  def _make_roi_model(
      self,
      *,
      roi_size: tuple[int, int] = (128, 64),
      expansion_factor: float = 0.0,
      crop_to_image: bool = False,
      roi_framing_policy: region_of_interest.ROIFramingPolicy = (
          region_of_interest.ROIFramingPolicy.FIT_ASPECT_RATIO
      ),
  ) -> _FakeROIInferenceModel:
    metadata = dataclasses.replace(
        self._make_metadata(),
        roi_info=roi_info.ROIInfo(
            roi_size=roi_info.ROISize(width=roi_size[0], height=roi_size[1]),
            expansion_factor=expansion_factor,
            crop_to_image=crop_to_image,
        ),
    )
    return _FakeROIInferenceModel(
        backend=_FakeBackend(),
        metadata=metadata,
        signature='sig_a',
        roi_framing_policy=roi_framing_policy,
    )

  def test_roi_from_box_respects_framing_policy(self):
    box = rectangle.Rectangle(top_left=(10.0, 20.0), size=(40.0, 40.0))

    fit_model = self._make_roi_model(
        roi_size=(128, 64),
        expansion_factor=0.5,
        roi_framing_policy=region_of_interest.ROIFramingPolicy.FIT_ASPECT_RATIO,
    )
    fit_roi = fit_model.roi_from_box(box)
    np.testing.assert_allclose(
        fit_roi.source_rectangle.top_left, (-30.0, 10.0), atol=1e-5
    )
    np.testing.assert_allclose(
        fit_roi.source_rectangle.size, (120.0, 60.0), atol=1e-5
    )
    np.testing.assert_allclose(
        fit_roi.destination_rectangle.size, (128.0, 64.0), atol=1e-5
    )

    direct_model = self._make_roi_model(
        roi_size=(128, 64),
        expansion_factor=0.5,
        roi_framing_policy=region_of_interest.ROIFramingPolicy.DIRECT_RESIZE,
    )
    direct_roi = direct_model.roi_from_box(box)
    np.testing.assert_allclose(
        direct_roi.source_rectangle.top_left, (0.0, 10.0), atol=1e-5
    )
    np.testing.assert_allclose(
        direct_roi.source_rectangle.size, (60.0, 60.0), atol=1e-5
    )
    np.testing.assert_allclose(
        direct_roi.destination_rectangle.size, (128.0, 64.0), atol=1e-5
    )

  def test_roi_from_points_clipping_and_filtering(self):
    model = self._make_roi_model(
        roi_size=(128, 64),
        expansion_factor=0.0,
        crop_to_image=False,
        roi_framing_policy=region_of_interest.ROIFramingPolicy.DIRECT_RESIZE,
    )
    points = np.array([[-10.0, 20.0], [110.0, 60.0]], dtype=np.float32)

    # Default clips to image_size even when crop_to_image is False.
    clipped_roi = model.roi_from_points(points, image_size=(100, 80))
    np.testing.assert_allclose(
        clipped_roi.source_rectangle.top_left, (0.0, 20.0), atol=1e-5
    )
    np.testing.assert_allclose(
        clipped_roi.source_rectangle.size, (100.0, 40.0), atol=1e-5
    )

    unclipped_roi = model.roi_from_points(
        points, image_size=(100, 80), clip_to_image=False
    )
    np.testing.assert_allclose(
        unclipped_roi.source_rectangle.top_left, (-10.0, 20.0), atol=1e-5
    )
    np.testing.assert_allclose(
        unclipped_roi.source_rectangle.size, (120.0, 40.0), atol=1e-5
    )

    # Filters out NaN, non-positive weights, and mask=False entries.
    noisy_points = np.array(
        [
            [np.nan, 10.0],
            [0.0, 0.0],
            [200.0, 200.0],
            [10.0, 20.0],
            [50.0, 60.0],
        ],
        dtype=np.float32,
    )
    weights = np.array([1.0, 0.0, 1.0, 0.5, 2.0], dtype=np.float32)
    mask = np.array([True, True, False, True, True], dtype=bool)
    filtered_roi = model.roi_from_points(
        noisy_points, weights=weights, mask=mask
    )
    np.testing.assert_allclose(
        filtered_roi.source_rectangle.top_left, (10.0, 20.0), atol=1e-5
    )
    np.testing.assert_allclose(
        filtered_roi.source_rectangle.size, (40.0, 40.0), atol=1e-5
    )

  def test_roi_from_points_propagates_value_errors(self):
    model = self._make_roi_model(roi_size=(128, 64))
    points = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)

    with self.assertRaisesRegex(ValueError, 'image_size'):
      model.roi_from_points(points, clip_to_image=True)

    with self.assertRaisesRegex(ValueError, 'point'):
      model.roi_from_points(points, mask=np.array([False, False], dtype=bool))

  def test_full_image_roi(self):
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    fit_model = self._make_roi_model(
        roi_size=(128, 64),
        expansion_factor=0.0,
        roi_framing_policy=region_of_interest.ROIFramingPolicy.FIT_ASPECT_RATIO,
    )
    fit_roi = fit_model.full_image_roi(image)
    np.testing.assert_allclose(
        fit_roi.source_rectangle.top_left, (-50.0, 0.0), atol=1e-5
    )
    np.testing.assert_allclose(
        fit_roi.source_rectangle.size, (200.0, 100.0), atol=1e-5
    )
    np.testing.assert_allclose(
        fit_roi.destination_rectangle.size, (128.0, 64.0), atol=1e-5
    )

    direct_model = self._make_roi_model(
        roi_size=(128, 64),
        expansion_factor=0.0,
        roi_framing_policy=region_of_interest.ROIFramingPolicy.DIRECT_RESIZE,
    )
    direct_roi = direct_model.full_image_roi(image)
    np.testing.assert_allclose(
        direct_roi.source_rectangle.top_left, (0.0, 0.0), atol=1e-5
    )
    np.testing.assert_allclose(
        direct_roi.source_rectangle.size, (100.0, 100.0), atol=1e-5
    )

  def test_predict_from_rois_chunked_execution_and_single_decode(self):
    class _ChunkEchoBackend(_FakeBackend):

      def __call__(
          self, inputs: Mapping[str, np.ndarray], *, signature: str
      ) -> dict[str, np.ndarray]:
        self.calls.append((signature, dict(inputs)))
        batch_len = inputs['image'].shape[0]
        return {
            'scores': (
                np.arange(batch_len * 4, dtype=np.float32).reshape(batch_len, 4)
            ),
            'extra_echo': inputs['extra_arg'],
        }

    decoder_calls = 0

    class _CountingDecoderModel(_FakeROIInferenceModel):

      @property
      def decoder(self) -> Callable[[Mapping[str, np.ndarray]], dict[str, Any]]:
        def _decode(raw: Mapping[str, np.ndarray]) -> dict[str, Any]:
          nonlocal decoder_calls
          decoder_calls += 1
          return {'signature': self.signature, **raw}

        return _decode

    backend = _ChunkEchoBackend()
    model = _CountingDecoderModel(
        backend=backend,
        metadata=self._make_metadata(),
        signature='sig_b',
    )
    images = [
        np.full((24, 32, 3), fill_value=i, dtype=np.uint8) for i in range(5)
    ]
    rois = [
        region_of_interest.ROI.from_box(
            rectangle.Rectangle(top_left=(0.0, 0.0), size=(16.0, 16.0)),
            roi_size=(16, 16),
        )
        for _ in range(5)
    ]
    extra_arg = np.arange(10, dtype=np.float32).reshape(5, 2)

    result = model.predict_from_rois(
        images,
        rois,
        batch_size=2,
        extra_arg=extra_arg,
    )

    self.assertEqual(decoder_calls, 1)
    self.assertLen(backend.calls, 3)
    self.assertEqual(backend.calls[0][1]['image'].shape, (2, 16, 16, 3))
    self.assertEqual(backend.calls[1][1]['image'].shape, (2, 16, 16, 3))
    self.assertEqual(backend.calls[2][1]['image'].shape, (1, 16, 16, 3))
    self.assertEqual(backend.calls[0][1]['extra_arg'].shape, (2, 2))
    self.assertEqual(backend.calls[1][1]['extra_arg'].shape, (2, 2))
    self.assertEqual(backend.calls[2][1]['extra_arg'].shape, (1, 2))
    self.assertEqual(result['scores'].shape, (5, 4))
    np.testing.assert_array_equal(result['extra_echo'], extra_arg)

  def test_predict_from_rois_defaults_to_static_model_batch_size(self):
    class _ChunkEchoBackend(_FakeBackend):

      def __call__(
          self, inputs: Mapping[str, np.ndarray], *, signature: str
      ) -> dict[str, np.ndarray]:
        specs = self.input_specs_by_signature[signature]
        for name, spec in specs.items():
          expected_batch_size = spec.shape[0]
          if (
              expected_batch_size is not None
              and inputs[name].shape[0] != expected_batch_size
          ):
            raise ValueError(
                f'Expected {name!r} batch_size={expected_batch_size}, got'
                f' {inputs[name].shape[0]}.'
            )
        self.calls.append((signature, dict(inputs)))
        scores = np.column_stack([
            inputs['image'][:, 0, 0, 0].astype(np.float32),
            inputs['extra_arg'],
        ])
        return {'scores': scores, 'extra_echo': inputs['extra_arg']}

    backend = _ChunkEchoBackend(
        input_specs_by_signature={
            'sig_b': {
                'image': backends_base.ArraySpec(
                    shape=(2, 16, 16, 3), dtype=np.dtype(np.uint8)
                ),
                'extra_arg': backends_base.ArraySpec(
                    shape=(2, 2), dtype=np.dtype(np.float32)
                ),
            }
        }
    )
    model = _FakeROIInferenceModel(
        backend=backend,
        metadata=self._make_metadata(),
        signature='sig_b',
    )
    images = np.stack(
        [np.full((32, 32, 3), fill_value=i, dtype=np.uint8) for i in range(5)],
        axis=0,
    )
    rois = [
        region_of_interest.ROI.from_box(
            rectangle.Rectangle(top_left=(0.0, 0.0), size=(16.0, 16.0)),
            roi_size=(16, 16),
        )
        for _ in range(5)
    ]
    extra_arg = np.arange(10, dtype=np.float32).reshape(5, 2)

    result = model.predict_from_rois(images, rois, extra_arg=extra_arg)
    self.assertLen(backend.calls, 3)
    for _, call_inputs in backend.calls:
      self.assertEqual(call_inputs['image'].shape, (2, 16, 16, 3))
      self.assertEqual(call_inputs['extra_arg'].shape, (2, 2))
    self.assertEqual(backend.calls[2][1]['image'][0, 0, 0, 0], 4)
    self.assertEqual(backend.calls[2][1]['image'][1, 0, 0, 0], 4)
    np.testing.assert_array_equal(
        backend.calls[2][1]['extra_arg'][0], extra_arg[4]
    )
    np.testing.assert_array_equal(
        backend.calls[2][1]['extra_arg'][1], extra_arg[4]
    )
    self.assertEqual(result['scores'].shape, (5, 3))
    expected_scores = np.column_stack(
        [np.arange(5, dtype=np.float32), extra_arg]
    )
    np.testing.assert_array_equal(result['scores'], expected_scores)
    np.testing.assert_array_equal(result['extra_echo'], extra_arg)

  @parameterized.named_parameters(('smaller', 1), ('larger', 4))
  def test_predict_from_rois_static_batch_size_mismatch_raises(
      self, bad_batch_size: int
  ):
    backend = _FakeBackend(
        input_specs_by_signature={
            'sig_a': {
                'image': backends_base.ArraySpec(
                    shape=(2, 16, 16, 3), dtype=np.dtype(np.uint8)
                )
            }
        }
    )
    model = _FakeROIInferenceModel(
        backend=backend,
        metadata=self._make_metadata(),
        signature='sig_a',
    )
    images = np.zeros((3, 32, 32, 3), dtype=np.uint8)
    rois = [
        region_of_interest.ROI.from_box(
            rectangle.Rectangle(top_left=(0.0, 0.0), size=(16.0, 16.0)),
            roi_size=(16, 16),
        )
        for _ in range(3)
    ]

    with mock.patch.object(
        region_of_interest.ROI,
        'extract_image',
        autospec=True,
        spec_set=True,
    ) as extract_image:
      with self.assertRaisesRegex(ValueError, 'static batch_size=2'):
        model.predict_from_rois(images, rois, batch_size=bad_batch_size)

    extract_image.assert_not_called()
    self.assertEmpty(backend.calls)

  def test_predict_from_rois_validation_errors(self):
    model = _FakeROIInferenceModel(
        backend=_FakeBackend(),
        metadata=self._make_metadata(),
        signature='sig_b',
    )
    images = np.zeros((2, 32, 32, 3), dtype=np.uint8)
    roi = region_of_interest.ROI.from_box(
        rectangle.Rectangle(top_left=(0.0, 0.0), size=(16.0, 16.0)),
        roi_size=(16, 16),
    )

    with self.assertRaisesRegex(ValueError, 'rois must not be empty'):
      model.predict_from_rois(images, [])

    with self.assertRaisesRegex(ValueError, r'len\(rois\) == len\(images\)'):
      model.predict_from_rois(images, [roi])

    with self.assertRaisesRegex(ValueError, 'batch_size must be positive'):
      model.predict_from_rois(
          images,
          [roi, roi],
          batch_size=0,
          extra_arg=np.ones((2, 2), dtype=np.float32),
      )

    with self.assertRaisesRegex(ValueError, 'must not be duplicated'):
      model.predict_from_rois(
          images,
          [roi, roi],
          image=images,
          extra_arg=np.ones((2, 2), dtype=np.float32),
      )

    with self.assertRaisesRegex(ValueError, 'Missing required arguments'):
      model.predict_from_rois(images, [roi, roi])

  @parameterized.named_parameters(
      ('scalar_0d', np.array(1.0, dtype=np.float32)),
      ('shorter_batch', np.ones((1, 2), dtype=np.float32)),
      ('longer_batch', np.ones((3, 2), dtype=np.float32)),
  )
  def test_predict_from_rois_rejects_invalid_kwargs_batch_dim_before_extract(
      self, bad_extra_arg: np.ndarray
  ):
    backend = _FakeBackend()
    model = _FakeROIInferenceModel(
        backend=backend,
        metadata=self._make_metadata(),
        signature='sig_b',
    )
    images = np.zeros((2, 32, 32, 3), dtype=np.uint8)
    roi = region_of_interest.ROI.from_box(
        rectangle.Rectangle(top_left=(0.0, 0.0), size=(16.0, 16.0)),
        roi_size=(16, 16),
    )

    with mock.patch.object(
        region_of_interest.ROI,
        'extract_image',
        autospec=True,
        spec_set=True,
    ) as extract_image:
      with self.assertRaisesRegex(ValueError, 'leading batch dimension'):
        model.predict_from_rois(images, [roi, roi], extra_arg=bad_extra_arg)

    extract_image.assert_not_called()
    self.assertEmpty(backend.calls)

  @parameterized.named_parameters(
      ('3d_gray', np.zeros((2, 32, 32), dtype=np.uint8)),
      ('rgba_4_channels', np.zeros((2, 32, 32, 4), dtype=np.uint8)),
      ('float32_dtype', np.zeros((2, 32, 32, 3), dtype=np.float32)),
      (
          'sequence_with_invalid_image',
          [
              np.zeros((32, 32, 3), dtype=np.uint8),
              np.zeros((32, 32), dtype=np.uint8),
          ],
      ),
  )
  def test_predict_from_rois_rejects_invalid_images_before_extract(
      self, bad_images: np.ndarray | list[np.ndarray]
  ):
    backend = _FakeBackend()
    model = _FakeROIInferenceModel(
        backend=backend,
        metadata=self._make_metadata(),
        signature='sig_a',
    )
    roi = region_of_interest.ROI.from_box(
        rectangle.Rectangle(top_left=(0.0, 0.0), size=(16.0, 16.0)),
        roi_size=(16, 16),
    )

    with mock.patch.object(
        region_of_interest.ROI,
        'extract_image',
        autospec=True,
        spec_set=True,
    ) as extract_image:
      with self.assertRaises(jt.TypeCheckError):
        model.predict_from_rois(bad_images, [roi, roi])

    extract_image.assert_not_called()
    self.assertEmpty(backend.calls)

  @parameterized.named_parameters(
      (
          'empty_source_rectangle',
          [
              region_of_interest.ROI(
                  source_rectangle=rectangle.Rectangle(size=(0.0, 16.0)),
                  destination_rectangle=rectangle.Rectangle(size=(16.0, 16.0)),
              ),
              region_of_interest.ROI(
                  source_rectangle=rectangle.Rectangle(size=(16.0, 16.0)),
                  destination_rectangle=rectangle.Rectangle(size=(16.0, 16.0)),
              ),
          ],
          'empty source rectangle',
      ),
      (
          'empty_destination_rectangle',
          [
              region_of_interest.ROI(
                  source_rectangle=rectangle.Rectangle(size=(16.0, 16.0)),
                  destination_rectangle=rectangle.Rectangle(size=(16.0, 0.0)),
              ),
              region_of_interest.ROI(
                  source_rectangle=rectangle.Rectangle(size=(16.0, 16.0)),
                  destination_rectangle=rectangle.Rectangle(size=(16.0, 16.0)),
              ),
          ],
          'empty destination rectangle',
      ),
      (
          'non_uniform_destination_sizes',
          [
              region_of_interest.ROI(
                  source_rectangle=rectangle.Rectangle(size=(16.0, 16.0)),
                  destination_rectangle=rectangle.Rectangle(size=(16.0, 16.0)),
              ),
              region_of_interest.ROI(
                  source_rectangle=rectangle.Rectangle(size=(16.0, 16.0)),
                  destination_rectangle=rectangle.Rectangle(size=(32.0, 16.0)),
              ),
          ],
          'uniform ROI destination sizes',
      ),
  )
  def test_predict_from_rois_rejects_invalid_rois_before_extract(
      self,
      bad_rois: list[region_of_interest.ROI],
      expected_regex: str,
  ):
    backend = _FakeBackend()
    model = _FakeROIInferenceModel(
        backend=backend,
        metadata=self._make_metadata(),
        signature='sig_a',
    )
    images = np.zeros((2, 32, 32, 3), dtype=np.uint8)

    with mock.patch.object(
        region_of_interest.ROI,
        'extract_image',
        autospec=True,
        spec_set=True,
    ) as extract_image:
      with self.assertRaisesRegex(ValueError, expected_regex):
        model.predict_from_rois(images, bad_rois)

    extract_image.assert_not_called()
    self.assertEmpty(backend.calls)


if __name__ == '__main__':
  absltest.main()
