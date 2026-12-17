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

from collections.abc import Mapping, Sequence
import dataclasses
from typing import Self

from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
from gnm.prediction.predictors import landmarks
from gnm.prediction.predictors.backends import base as backends_base
from gnm.prediction.predictors.core import rectangle
from gnm.prediction.predictors.core import region_of_interest
from gnm.prediction.predictors.detectors import sliding_window_detector
from gnm.prediction.predictors.metadata import inference_metadata
from gnm.prediction.predictors.metadata import landmark_metadata
from gnm.prediction.predictors.metadata import roi_info
import numpy as np


class _FakeBackend(backends_base.InferenceBackend):
  """Deterministic in-memory backend for testing sliding window detection."""

  def __init__(
      self,
      *,
      num_landmarks: int = 10,
      sigma_channels: int = 1,
      use_variances: bool = False,
      nan_sigmas: bool = False,
      landmark_coordinates_offset: float = 32.0,
      fixed_sigmas: float | None = None,
      input_batch_size: int | None = None,
  ):
    self.num_landmarks = num_landmarks
    self.sigma_channels = sigma_channels
    self.use_variances = use_variances
    self.nan_sigmas = nan_sigmas
    self.landmark_coordinates_offset = landmark_coordinates_offset
    self.fixed_sigmas = fixed_sigmas
    self.input_batch_size = input_batch_size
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
    return ()

  def get_input_spec(
      self, *, signature: str
  ) -> Mapping[str, backends_base.ArraySpec]:
    del signature
    if self.input_batch_size is None:
      return {}
    return {
        'color_image': backends_base.ArraySpec(
            shape=(self.input_batch_size, 32, 32, 3),
            dtype=np.dtype(np.uint8),
        )
    }

  def get_output_spec(
      self, *, signature: str
  ) -> Mapping[str, backends_base.ArraySpec]:
    del signature
    return {}

  def __call__(
      self, inputs: Mapping[str, np.ndarray], *, signature: str
  ) -> dict[str, np.ndarray]:
    self.calls.append((signature, dict(inputs)))
    images = inputs.get(
        'color_image', inputs.get('image', next(iter(inputs.values())))
    )
    batch_size = images.shape[0]
    if (
        self.input_batch_size is not None
        and batch_size != self.input_batch_size
    ):
      raise ValueError(
          f'Expected static batch size {self.input_batch_size}, got'
          f' {batch_size}.'
      )

    coordinates = np.full(
        (batch_size, self.num_landmarks, 2),
        self.landmark_coordinates_offset,
        dtype=np.float32,
    )

    if self.nan_sigmas:
      sigmas = np.full(
          (batch_size, self.num_landmarks, self.sigma_channels),
          np.nan,
          dtype=np.float32,
      )
    elif self.fixed_sigmas is not None:
      sigmas = np.full(
          (batch_size, self.num_landmarks, self.sigma_channels),
          self.fixed_sigmas,
          dtype=np.float32,
      )
    else:
      mean_intensity = np.mean(images, axis=(1, 2, 3), dtype=np.float32) / 255.0
      base_sigma = 10.0 * (1.0 - mean_intensity) + 0.1
      sigmas = np.repeat(
          base_sigma[:, np.newaxis, np.newaxis],
          self.num_landmarks,
          axis=1,
      )
      if self.sigma_channels > 1:
        sigmas = np.repeat(sigmas, self.sigma_channels, axis=2)

    return {'coordinates': coordinates, 'variances': sigmas**2}


def _make_model(
    backend: backends_base.InferenceBackend,
    *,
    roi_size: tuple[int, int] = (64, 64),
    crop_to_image: bool = False,
) -> landmarks.LandmarkModel:
  metadata = inference_metadata.InferenceMetadata(
      default_signature='landmarks_sig',
      roi_info=roi_info.ROIInfo(
          roi_size=roi_info.ROISize(width=roi_size[0], height=roi_size[1]),
          crop_to_image=crop_to_image,
      ),
      signatures=(
          inference_metadata.SignatureGroup(
              signature_name='landmarks_sig',
              required_arguments=('color_image',),
              tasks=(
                  inference_metadata.TaskMetadata(
                      name='landmarks',
                      landmarks=landmark_metadata.LandmarkMetadata(
                          image_key='color_image',
                          coordinates_key='coordinates',
                          variances_key='variances',
                      ),
                  ),
              ),
          ),
      ),
  )
  return landmarks.LandmarkModel(
      backend=backend,
      metadata=metadata,
      signature='landmarks_sig',
  )


class _NoSigmasModel(landmarks.LandmarkModel):
  """Model stub returning predictions without sigmas."""

  def predict_from_rois(
      self,
      images: np.ndarray | Sequence[np.ndarray],
      rois: Sequence[region_of_interest.ROI],
      *,
      batch_size: int | None = None,
      refinement_steps: int = 0,
      **kwargs: object,
  ) -> landmarks.Dense2DLandmarks:
    del images, batch_size, refinement_steps, kwargs
    return landmarks.Dense2DLandmarks(
        coordinates=np.ones((len(rois), 10, 2), dtype=np.float32),
        sigmas=None,
        rois=tuple(rois),
    )


class SlidingWindowDetectorTest(parameterized.TestCase):

  def test_post_init_normalizes_roi_size_ratios_to_tuple(self):
    model = _make_model(_FakeBackend())
    detector = sliding_window_detector.SlidingWindowDetector(
        model=model,
        roi_size_ratios=[0.5, 1.0],
    )
    self.assertIsInstance(detector.roi_size_ratios, tuple)
    self.assertEqual(detector.roi_size_ratios, (0.5, 1.0))

  def test_predict_from_image_detects_bright_patch_top_k(self):
    model = _make_model(_FakeBackend(), roi_size=(32, 32))
    detector = sliding_window_detector.SlidingWindowDetector(
        model=model,
        roi_size_ratios=(0.5,),
        overlap=0.5,
        top_k=1,
    )
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[20:60, 20:60, :] = 255

    boxes_top1 = detector.predict_from_image(image)
    self.assertLen(boxes_top1, 1)
    bright_patch = rectangle.Rectangle(top_left=(20.0, 20.0), size=(40.0, 40.0))
    self.assertGreater(bright_patch.iou(boxes_top1[0]), 0.5)

    detector_all = dataclasses.replace(detector, top_k=None)
    boxes_all = detector_all.predict_from_image(image)
    self.assertGreater(len(boxes_all), 1)

    self.assertAlmostEqual(boxes_top1[0].confidence, boxes_all[0].confidence)
    for first, second in zip(boxes_all, boxes_all[1:]):
      self.assertGreaterEqual(first.confidence, second.confidence)

  def test_min_confidence_filters_detections(self):
    model = _make_model(_FakeBackend(), roi_size=(32, 32))
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[20:60, 20:60, :] = 255

    detector_all = sliding_window_detector.SlidingWindowDetector(
        model=model,
        roi_size_ratios=(0.5,),
        overlap=0.5,
        min_confidence=0.0,
        top_k=None,
    )
    boxes_all = detector_all.predict_from_image(image)

    min_confidence = 0.5 * (boxes_all[0].confidence + boxes_all[-1].confidence)
    detector_filtered = dataclasses.replace(
        detector_all, min_confidence=min_confidence
    )
    boxes_filtered = detector_filtered.predict_from_image(image)

    self.assertNotEmpty(boxes_filtered)
    self.assertLess(len(boxes_filtered), len(boxes_all))
    for box in boxes_filtered:
      self.assertGreaterEqual(box.confidence, min_confidence)

  def test_nms_threshold_suppresses_overlapping_boxes(self):
    model = _make_model(_FakeBackend(), roi_size=(32, 32))
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[20:60, 20:60, :] = 255

    detector_loose = sliding_window_detector.SlidingWindowDetector(
        model=model,
        roi_size_ratios=(0.5,),
        overlap=0.8,
        nms_threshold=1.0,
        top_k=None,
    )
    boxes_loose = detector_loose.predict_from_image(image)

    detector_strict = dataclasses.replace(detector_loose, nms_threshold=0.1)
    boxes_strict = detector_strict.predict_from_image(image)

    self.assertLess(len(boxes_strict), len(boxes_loose))

  def test_crop_to_image_in_bounds_and_out_of_bounds(self):
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[30:70, 30:70, :] = 255

    # In-bounds landmarks yield positive confidence.
    backend_in_bounds = _FakeBackend(landmark_coordinates_offset=16.0)
    model_in_bounds = _make_model(
        backend_in_bounds, roi_size=(32, 32), crop_to_image=True
    )
    detector_in_bounds = sliding_window_detector.SlidingWindowDetector(
        model=model_in_bounds,
        roi_size_ratios=(0.5,),
        overlap=0.5,
        top_k=1,
    )
    boxes_in_bounds = detector_in_bounds.predict_from_image(image)
    self.assertLen(boxes_in_bounds, 1)
    self.assertGreater(boxes_in_bounds[0].confidence, 0.0)

    # Out-of-bounds landmarks yield zero confidence.
    backend_out_of_bounds = _FakeBackend(
        landmark_coordinates_offset=-1000.0,
        fixed_sigmas=1.0,
    )
    model_out_of_bounds = _make_model(
        backend_out_of_bounds, roi_size=(32, 32), crop_to_image=True
    )
    detector_out_of_bounds = sliding_window_detector.SlidingWindowDetector(
        model=model_out_of_bounds,
        roi_size_ratios=(0.5,),
        overlap=0.5,
        top_k=1,
    )
    boxes_out_of_bounds = detector_out_of_bounds.predict_from_image(image)
    self.assertLen(boxes_out_of_bounds, 1)
    self.assertEqual(boxes_out_of_bounds[0].confidence, 0.0)

  @parameterized.named_parameters(
      ('1d_sigmas', 1),
      ('2d_sigmas', 2),
  )
  def test_sigmas_dimensionality(
      self,
      sigma_channels: int,
  ):
    backend = _FakeBackend(
        sigma_channels=sigma_channels,
        fixed_sigmas=2.0,
    )
    model = _make_model(
        backend,
        roi_size=(32, 32),
    )
    detector = sliding_window_detector.SlidingWindowDetector(
        model=model,
        roi_size_ratios=(0.5,),
        top_k=1,
    )
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    boxes = detector.predict_from_image(image)
    self.assertLen(boxes, 1)
    # ROI-normalized sigmas are divided by roi_size (32x32), not roi_scale.
    expected_confidence = 1.0 / (1.0 + 2.0 / 32.0)
    self.assertAlmostEqual(boxes[0].confidence, expected_confidence, places=5)

  def test_confidence_is_invariant_to_window_scale(self):
    backend = _FakeBackend(fixed_sigmas=2.0)
    model = _make_model(backend, roi_size=(32, 32))
    detector = sliding_window_detector.SlidingWindowDetector(
        model=model,
        roi_size_ratios=(0.5, 1.0),
        overlap=0.5,
        nms_threshold=1.0,
        top_k=None,
    )
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    boxes = detector.predict_from_image(image)
    self.assertGreater(len(boxes), 1)
    distinct_widths = {round(float(box.width), 3) for box in boxes}
    self.assertLen(distinct_widths, 2)
    expected_confidence = 1.0 / (1.0 + 2.0 / 32.0)
    for box in boxes:
      self.assertAlmostEqual(box.confidence, expected_confidence, places=5)

  def test_nan_sigmas_yields_zero_confidence(self):
    backend = _FakeBackend(nan_sigmas=True)
    model = _make_model(backend, roi_size=(32, 32))
    detector = sliding_window_detector.SlidingWindowDetector(
        model=model,
        roi_size_ratios=(0.5,),
        top_k=1,
    )
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    boxes = detector.predict_from_image(image)
    self.assertLen(boxes, 1)
    self.assertEqual(boxes[0].confidence, 0.0)

  def test_predict_from_images_and_video(self):
    backend = _FakeBackend(fixed_sigmas=1.0)
    model = _make_model(backend, roi_size=(32, 32))
    detector = sliding_window_detector.SlidingWindowDetector(
        model=model,
        roi_size_ratios=(0.5,),
        top_k=1,
    )
    images = np.zeros((2, 64, 64, 3), dtype=np.uint8)
    results = detector.predict_from_images(images)
    self.assertLen(results, 2)
    self.assertLen(results[0], 1)
    self.assertLen(results[1], 1)

    video = np.zeros((3, 64, 64, 3), dtype=np.uint8)
    video_results = detector.predict_from_video(video)
    self.assertLen(video_results, 3)
    self.assertLen(video_results[0], 1)

  def test_predict_from_image_returns_empty_when_no_valid_rois(self):
    backend = _FakeBackend()
    model = _make_model(backend, roi_size=(2, 2))
    detector = sliding_window_detector.SlidingWindowDetector(
        model=model,
        roi_size_ratios=(1000.0,),
    )
    # Image where scaled size triggers OpenCV error (< 1 px scale).
    image = np.zeros((1, 1, 3), dtype=np.uint8)
    boxes = detector.predict_from_image(image)
    self.assertEqual(boxes, [])

  def test_predict_from_image_missing_sigmas_raises(self):
    metadata = inference_metadata.InferenceMetadata(
        default_signature='landmarks_sig',
        roi_info=roi_info.ROIInfo(
            roi_size=roi_info.ROISize(width=32, height=32),
        ),
        signatures=(
            inference_metadata.SignatureGroup(
                signature_name='landmarks_sig',
                required_arguments=('color_image',),
                tasks=(
                    inference_metadata.TaskMetadata(
                        name='landmarks',
                        landmarks=landmark_metadata.LandmarkMetadata(
                            image_key='color_image',
                            coordinates_key='coordinates',
                            variances_key='variances',
                        ),
                    ),
                ),
            ),
        ),
    )
    model = _NoSigmasModel(
        backend=_FakeBackend(),
        metadata=metadata,
        signature='landmarks_sig',
    )
    detector = sliding_window_detector.SlidingWindowDetector(
        model=model,
        roi_size_ratios=(0.5,),
    )
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    with self.assertRaisesRegex(
        ValueError, 'Model predictions must include normalized_sigmas'
    ):
      detector.predict_from_image(image)

  @parameterized.named_parameters(('zero', 0), ('negative', -1))
  def test_post_init_non_positive_top_k_raises(self, top_k: int):
    model = _make_model(_FakeBackend())
    with self.assertRaisesRegex(ValueError, 'top_k must be positive'):
      sliding_window_detector.SlidingWindowDetector(model=model, top_k=top_k)

  def test_crop_to_image_non_square_partial_masking(self):
    class _MixedLandmarksBackend(_FakeBackend):

      def __call__(
          self, inputs: Mapping[str, np.ndarray], *, signature: str
      ) -> dict[str, np.ndarray]:
        self.calls.append((signature, dict(inputs)))
        batch_size = inputs['color_image'].shape[0]
        # Image is (H=80, W=120); window is 80x80 at (0, 0) with roi_scale=1.0.
        # Point (100, 10) is in-bounds only along W=120; (10, 90) is out of
        # bounds along H=80.
        coords = np.broadcast_to(
            np.array([[[10.0, 10.0], [100.0, 10.0], [10.0, 90.0]]], np.float32),
            (batch_size, 3, 2),
        ).copy()
        sigmas = np.broadcast_to(
            np.array([[[2.0], [2.0], [100.0]]], np.float32),
            (batch_size, 3, 1),
        ).copy()
        return {'coordinates': coords, 'variances': sigmas**2}

    model = _make_model(
        _MixedLandmarksBackend(), roi_size=(80, 80), crop_to_image=True
    )
    detector = sliding_window_detector.SlidingWindowDetector(
        model=model,
        roi_size_ratios=(1.0,),
        overlap=0.0,
        padding=0.0,
        top_k=1,
    )
    image = np.zeros((80, 120, 3), dtype=np.uint8)
    boxes = detector.predict_from_image(image)
    self.assertLen(boxes, 1)
    self.assertAlmostEqual(
        boxes[0].confidence, 1.0 / (1.0 + 2.0 / 80.0), places=5
    )

  def test_neg_inf_sigmas_yields_zero_confidence(self):
    backend = _FakeBackend(fixed_sigmas=-float('inf'))
    model = _make_model(backend, roi_size=(32, 32))
    detector = sliding_window_detector.SlidingWindowDetector(
        model=model,
        roi_size_ratios=(0.5,),
        top_k=1,
    )
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    boxes = detector.predict_from_image(image)
    self.assertLen(boxes, 1)
    self.assertEqual(boxes[0].confidence, 0.0)

  def test_default_chunk_size_respects_static_batch_size(self):
    backend = _FakeBackend(input_batch_size=1)
    model = _make_model(backend, roi_size=(32, 32))
    detector = sliding_window_detector.SlidingWindowDetector(
        model=model,
        roi_size_ratios=(0.5,),
        overlap=0.5,
        top_k=1,
    )
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[20:60, 20:60, :] = 255

    boxes = detector.predict_from_image(image)
    self.assertLen(boxes, 1)
    self.assertGreater(len(backend.calls), 1)
    for _, inputs in backend.calls:
      self.assertEqual(inputs['color_image'].shape[0], 1)


if __name__ == '__main__':
  absltest.main()
