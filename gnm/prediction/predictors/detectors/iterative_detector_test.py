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

"""Unit tests for IterativeDetector."""

from collections.abc import Sequence
import dataclasses
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from gnm.prediction.predictors import landmarks
from gnm.prediction.predictors.backends import base as backends_base
from gnm.prediction.predictors.core import region_of_interest
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.prediction.predictors.metadata import inference_metadata
from gnm.prediction.predictors.metadata import landmark_metadata
from gnm.prediction.predictors.metadata import roi_info
import numpy as np

_NAN = float('nan')
_INF = float('inf')
_DEFAULT_SIGMAS = object()


class IterativeDetectorTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('zero_steps', {'max_prediction_steps': 0}, 'max_prediction_steps'),
      ('negative_steps', {'max_prediction_steps': -1}, 'max_prediction_steps'),
      ('bool_steps', {'max_prediction_steps': True}, 'max_prediction_steps'),
      ('float_steps', {'max_prediction_steps': 2.5}, 'max_prediction_steps'),
      ('iou_zero', {'convergence_iou': 0.0}, 'convergence_iou'),
      ('iou_gt_one', {'convergence_iou': 1.01}, 'convergence_iou'),
      ('iou_bool', {'convergence_iou': True}, 'convergence_iou'),
      ('iou_nan', {'convergence_iou': _NAN}, 'convergence_iou'),
  )
  def test_invalid_settings_raise(
      self, kwargs: dict[str, Any], error_pattern: str
  ):
    with self.assertRaisesRegex(ValueError, error_pattern):
      iterative_detector.IterativeDetector(model=_make_model(), **kwargs)

  @parameterized.named_parameters(
      ('empty_height', (0, 10, 3), np.uint8, 'non-empty'),
      ('empty_width', (10, 0, 3), np.uint8, 'non-empty'),
      ('grayscale_2d', (10, 10), np.uint8, 'uint8 RGB'),
      ('rgba_4ch', (10, 10, 4), np.uint8, 'uint8 RGB'),
      ('float32_rgb', (10, 10, 3), np.float32, 'uint8 RGB'),
  )
  def test_invalid_image_raises(
      self, shape: tuple[int, ...], dtype: Any, error_pattern: str
  ):
    model = _make_model()
    detector = iterative_detector.IterativeDetector(model=model)
    with self.assertRaisesRegex(ValueError, error_pattern):
      detector.predict_from_image(np.zeros(shape, dtype=dtype))
    self.assertEmpty(model.recorded_rois)

  def test_initial_step_uses_unexpanded_full_image_roi(self):
    # Portrait (H=288, W=192) with expansion=0.2 must frame step 0 as an
    # unexpanded 288x288 square (not 345.6x345.6).
    model = _make_model([_step(_box(50, 80, 130, 180), (1.6,) * 4)])
    detector = iterative_detector.IterativeDetector(
        model=model, max_prediction_steps=1
    )

    boxes = detector.predict_from_image(_blank_image(288, 192))

    self.assertLen(boxes, 1)
    self.assertLen(model.recorded_rois, 1)
    step0_source = model.recorded_rois[0].source_rectangle
    np.testing.assert_allclose(step0_source.size, [288.0, 288.0], atol=1e-4)
    np.testing.assert_allclose(step0_source.top_left, [-48.0, 0.0], atol=1e-4)
    np.testing.assert_allclose(boxes[0].top_left, [50.0, 80.0], atol=1e-3)
    np.testing.assert_allclose(boxes[0].size, [80.0, 100.0], atol=1e-3)
    self.assertAlmostEqual(
        boxes[0].confidence, 1.0 / (1.0 + 1.6 / 64.0), places=5
    )

  def test_refinement_step_uses_model_roi_expansion_factor(self):
    model = _make_model([_step(_box(50, 50, 150, 150))], expansion_factor=0.25)
    detector = iterative_detector.IterativeDetector(
        model=model, max_prediction_steps=2, convergence_iou=None
    )

    detector.predict_from_image(_blank_image())

    # Tight box is 100x100; step 1 expands by 0.25 to 125x125.
    self.assertLen(model.recorded_rois, 2)
    self.assertEqual(model.recorded_refinement_steps, [0, 0])
    np.testing.assert_allclose(
        model.recorded_rois[1].source_rectangle.size, [125.0, 125.0], atol=1e-3
    )

  def test_early_stopping_on_convergence_iou(self):
    model = _make_model([
        _step(_box(40, 40, 140, 140)),
        _step(_box(60, 60, 140, 140)),  # IoU = 0.64 < 0.95
        _step(_box(60.5, 60.5, 140, 140)),  # IoU > 0.98 -> stops here
        _step(_box(10, 10, 190, 190)),  # Should not run
    ])
    detector = iterative_detector.IterativeDetector(
        model=model, max_prediction_steps=5, convergence_iou=0.95
    )

    boxes = detector.predict_from_image(_blank_image())

    self.assertLen(boxes, 1)
    self.assertLen(model.recorded_rois, 3)
    np.testing.assert_allclose(boxes[0].top_left, [60.5, 60.5], atol=1e-3)
    np.testing.assert_allclose(boxes[0].size, [79.5, 79.5], atol=1e-3)

  def test_convergence_iou_none_runs_all_steps(self):
    model = _make_model()
    detector = iterative_detector.IterativeDetector(
        model=model, max_prediction_steps=4, convergence_iou=None
    )

    boxes = detector.predict_from_image(_blank_image())

    self.assertLen(boxes, 1)
    self.assertLen(model.recorded_rois, 4)

  def test_oscillating_boxes_stop_at_max_steps_and_return_final_box(self):
    # Consecutive boxes have intersection 75x80=6000 and union 10000 (IoU=0.6).
    box_a = _box(20, 20, 120, 100)
    box_b = _box(45, 20, 145, 100)
    model = _make_model([
        _step(box_a, (1.6,) * 4),
        _step(box_b, (3.2,) * 4),
        _step(box_a, (6.4,) * 4),
    ])
    detector = iterative_detector.IterativeDetector(
        model=model, max_prediction_steps=3, convergence_iou=0.95
    )

    boxes = detector.predict_from_image(_blank_image())

    self.assertLen(boxes, 1)
    self.assertLen(model.recorded_rois, 3)
    np.testing.assert_allclose(boxes[0].top_left, [20.0, 20.0], atol=1e-3)
    np.testing.assert_allclose(boxes[0].size, [100.0, 80.0], atol=1e-3)
    self.assertAlmostEqual(
        boxes[0].confidence, 1.0 / (1.0 + 6.4 / 64.0), places=5
    )

  def test_direct_resize_framing_policy_preserved(self):
    model = _make_model(
        [_step(_box(40, 80, 140, 200))],
        framing_policy=region_of_interest.ROIFramingPolicy.DIRECT_RESIZE,
    )
    detector = iterative_detector.IterativeDetector(
        model=model, max_prediction_steps=2, convergence_iou=None
    )

    boxes = detector.predict_from_image(_blank_image(288, 192))

    self.assertLen(boxes, 1)
    np.testing.assert_allclose(
        model.recorded_rois[0].source_rectangle.size, [192.0, 288.0], atol=1e-4
    )
    np.testing.assert_allclose(
        model.recorded_rois[1].source_rectangle.size, [120.0, 144.0], atol=1e-3
    )

  def test_crop_to_image_false_keeps_unclipped_border_box(self):
    detector = _make_single_step_detector(
        _step(_box(-20, 40, 60, 120), (16.0, 4.0, 16.0, 4.0))
    )

    boxes = detector.predict_from_image(_blank_image())

    self.assertLen(boxes, 1)
    np.testing.assert_allclose(boxes[0].top_left, [-20.0, 40.0], atol=1e-3)
    np.testing.assert_allclose(boxes[0].size, [80.0, 80.0], atol=1e-3)
    self.assertAlmostEqual(
        boxes[0].confidence, 1.0 / (1.0 + 10.0 / 64.0), places=5
    )

  def test_crop_to_image_true_clips_box_and_uses_in_frame_sigmas(self):
    detector = _make_single_step_detector(
        _step(_box(-20, 40, 60, 120), (_NAN, 4.0, 100.0, 4.0)),
        crop_to_image=True,
    )

    boxes = detector.predict_from_image(_blank_image())

    self.assertLen(boxes, 1)
    np.testing.assert_allclose(boxes[0].top_left, [0.0, 40.0], atol=1e-3)
    np.testing.assert_allclose(boxes[0].size, [60.0, 80.0], atol=1e-3)
    self.assertAlmostEqual(
        boxes[0].confidence, 1.0 / (1.0 + 4.0 / 64.0), places=5
    )

  def test_crop_to_image_true_clips_non_square_all_edges(self):
    points = (
        (-15.0, 60.0),
        (250.0, 60.0),
        (100.0, -25.0),
        (100.0, 150.0),
        (80.0, 50.0),
        (160.0, 90.0),
    )
    sigmas = (_NAN, 100.0, 200.0, _NAN, 3.2, 6.4)
    detector = _make_single_step_detector(
        _step(points, sigmas), crop_to_image=True
    )

    boxes = detector.predict_from_image(_blank_image(120, 200))

    self.assertLen(boxes, 1)
    np.testing.assert_allclose(boxes[0].top_left, [0.0, 0.0], atol=1e-3)
    np.testing.assert_allclose(boxes[0].size, [200.0, 120.0], atol=1e-3)
    self.assertAlmostEqual(
        boxes[0].confidence, 1.0 / (1.0 + 4.8 / 64.0), places=5
    )

  def test_crop_to_image_true_drops_all_out_of_frame_landmarks(self):
    # Landmarks sit outside opposite edges; clipping must not fabricate a box.
    model = _make_model([_step(_box(-50, -50, 150, 150))], crop_to_image=True)
    detector = iterative_detector.IterativeDetector(model=model)

    self.assertEmpty(detector.predict_from_image(_blank_image(100, 100)))
    self.assertLen(model.recorded_rois, 1)

  @parameterized.named_parameters(('1d_sigmas', 1), ('2d_sigmas', 2))
  def test_sigmas_dimensionality(self, sigma_channels: int):
    sigmas = np.full((4, sigma_channels), 3.2, dtype=np.float32)
    detector = _make_single_step_detector(_step(sigmas=sigmas))

    boxes = detector.predict_from_image(_blank_image())

    self.assertLen(boxes, 1)
    self.assertAlmostEqual(
        boxes[0].confidence, 1.0 / (1.0 + 3.2 / 64.0), places=5
    )

  def test_missing_normalized_sigmas_raises(self):
    detector = _make_single_step_detector(_step(sigmas=None))
    with self.assertRaisesRegex(
        ValueError, 'Model predictions must include normalized_sigmas'
    ):
      detector.predict_from_image(_blank_image())

  @parameterized.named_parameters(
      ('negative', (20, 20, 80, 80), (-0.5, 1.0, 1.0, 1.0), False),
      ('neg_inf', (20, 20, 80, 80), (-_INF, 1.0, 1.0, 1.0), False),
      ('out_of_frame', (-20, 40, 60, 120), (-1.0, 4.0, 4.0, 4.0), True),
  )
  def test_negative_sigmas_raise(
      self,
      bounds: tuple[float, float, float, float],
      sigmas: tuple[float, ...],
      crop_to_image: bool,
  ):
    detector = _make_single_step_detector(
        _step(_box(*bounds), sigmas), crop_to_image=crop_to_image
    )
    with self.assertRaisesRegex(
        ValueError, 'normalized_sigmas must be non-negative'
    ):
      detector.predict_from_image(_blank_image())

  def test_nan_sigmas_return_empty(self):
    detector = _make_single_step_detector(_step(sigmas=(1.0, _NAN, 1.0, 1.0)))
    self.assertEmpty(detector.predict_from_image(_blank_image()))

  def test_pos_inf_sigmas_yield_zero_confidence(self):
    detector = _make_single_step_detector(_step(sigmas=(1.0, _INF, 1.0, 1.0)))

    boxes = detector.predict_from_image(_blank_image())

    self.assertLen(boxes, 1)
    self.assertEqual(boxes[0].confidence, 0.0)

  def test_large_float32_sigmas_avoid_mean_overflow(self):
    # Four 1e38 values exceed float32 max (~3.4e38) when summed in float32,
    # which would overflow to inf (confidence 0.0) without float64 reduction.
    detector = _make_single_step_detector(_step(sigmas=(1e38,) * 4))

    boxes = detector.predict_from_image(_blank_image())

    self.assertLen(boxes, 1)
    self.assertGreater(boxes[0].confidence, 0.0)

  @parameterized.named_parameters(
      ('all_nan', ((_NAN, _NAN), (_NAN, _NAN))),
      ('single_finite', ((50.0, 50.0), (_NAN, 10.0), (10.0, _NAN))),
      ('collinear', ((10.0, 50.0), (90.0, 50.0))),
      ('subpixel', ((50.0, 50.0), (50.5, 50.5))),
      ('off_image', ((250.0, 250.0), (300.0, 300.0))),
  )
  def test_degenerate_or_off_image_predictions_return_empty(
      self, points: tuple[tuple[float, float], ...]
  ):
    detector = _make_single_step_detector(_step(points))
    self.assertEmpty(detector.predict_from_image(_blank_image()))

  def test_partial_non_finite_landmarks_are_filtered(self):
    points = ((20.0, 30.0), (80.0, 110.0), (_NAN, 50.0), (50.0, _NAN))
    sigmas = (2.0, 6.0, _NAN, _NAN)
    detector = _make_single_step_detector(_step(points, sigmas))

    boxes = detector.predict_from_image(_blank_image())

    self.assertLen(boxes, 1)
    np.testing.assert_allclose(boxes[0].top_left, [20.0, 30.0], atol=1e-3)
    np.testing.assert_allclose(boxes[0].size, [60.0, 80.0], atol=1e-3)
    self.assertAlmostEqual(
        boxes[0].confidence, 1.0 / (1.0 + 4.0 / 64.0), places=5
    )

  def test_later_step_collapse_returns_empty(self):
    model = _make_model([
        _step(_box(40, 40, 140, 140)),
        _step(((90.0, 90.0), (90.0, 90.0))),
    ])
    detector = iterative_detector.IterativeDetector(model=model)

    self.assertEmpty(detector.predict_from_image(_blank_image()))
    self.assertLen(model.recorded_rois, 2)

  def test_initial_roi_opencv_overflow_raises(self):
    # A 1x1000 image framed as 1000x1000 into a 2x2 ROI rounds scaled H to 0.
    model = _make_model(roi_size=(2, 2))
    detector = iterative_detector.IterativeDetector(model=model)
    with self.assertRaisesRegex(
        region_of_interest.OpenCVImageSizeTooLargeError,
        'Initial ROI exceeds OpenCV size limits',
    ):
      detector.predict_from_image(_blank_image(1, 1000))
    self.assertEmpty(model.recorded_rois)

  @parameterized.named_parameters(
      ('prescale_overflow', 50000.0),
      ('float32_overflow', 3e38),
  )
  def test_later_step_unextractable_roi_returns_empty(self, box_size: float):
    model = _make_model([_step(_box(0, 0, box_size, box_size))])
    detector = iterative_detector.IterativeDetector(
        model=model, max_prediction_steps=2
    )

    with np.errstate(over='raise', invalid='raise'):
      caller_policy = np.geterr()
      self.assertEmpty(detector.predict_from_image(_blank_image()))
      self.assertEqual(np.geterr(), caller_policy)
    self.assertLen(model.recorded_rois, 1)

  def test_later_step_oversized_image_raises(self):
    # Step 0 prescales below SHRT_MAX; step 1 zooms to 60x60 (scale > 1),
    # exposing the oversized input image to OpenCV limits.
    oversized_image = np.broadcast_to(_blank_image(1, 1), (32767, 500, 3))
    model = _make_model([_step(_box(0, 0, 50, 50))])
    detector = iterative_detector.IterativeDetector(
        model=model, max_prediction_steps=2
    )

    with self.assertRaisesRegex(
        region_of_interest.OpenCVImageSizeTooLargeError,
        'Refinement ROI exceeds OpenCV size limits',
    ):
      detector.predict_from_image(oversized_image)
    self.assertLen(model.recorded_rois, 1)

  @parameterized.named_parameters(
      (
          'single_step_prescale_collapse',
          1,
          (50000.0,),
      ),
      (
          'final_step_prescale_collapse',
          2,
          (100.0, 50000.0),
      ),
      (
          'final_step_float32_overflow',
          2,
          (100.0, 3e38),
      ),
  )
  def test_final_step_unextractable_roi_returns_empty(
      self, max_prediction_steps: int, box_sizes: tuple[float, ...]
  ):
    # Step-0 box >= 60x60 keeps step-1 ROI scale < 1 so 3e38 stays finite in
    # _FakeLandmarkModel before roi_from_box expands it past float32 max.
    steps = [_step(_box(0, 0, size, size)) for size in box_sizes]
    model = _make_model(steps)
    detector = iterative_detector.IterativeDetector(
        model=model,
        max_prediction_steps=max_prediction_steps,
        convergence_iou=None,
    )

    with (
        np.errstate(over='raise', invalid='raise'),
        self.assertLogs(level='WARNING') as captured_logs,
    ):
      self.assertEmpty(detector.predict_from_image(_blank_image()))
    self.assertLen(captured_logs.output, 1)
    self.assertRegex(
        captured_logs.output[0],
        f'stopping at step {max_prediction_steps - 1}: invalid or oversized'
        ' ROI',
    )
    self.assertLen(model.recorded_rois, max_prediction_steps)

  def test_single_step_oversized_image_raises(self):
    oversized_image = np.broadcast_to(_blank_image(1, 1), (32767, 500, 3))
    model = _make_model([_step(_box(0, 0, 50, 50))])
    detector = iterative_detector.IterativeDetector(
        model=model, max_prediction_steps=1
    )

    with self.assertRaisesRegex(
        region_of_interest.OpenCVImageSizeTooLargeError,
        'Refinement ROI exceeds OpenCV size limits',
    ):
      detector.predict_from_image(oversized_image)
    self.assertLen(model.recorded_rois, 1)

  def test_early_stop_prescale_collapse_returns_empty(self):
    # Step 0 scales 200 px to ~0.502 (rounds to 1); step 1 scales to ~0.496
    # (rounds to 0) with IoU = (42500 / 43000)^2 ~= 0.977 >= 0.95.
    model = _make_model([
        _step(_box(0, 0, 42500.0, 42500.0)),
        _step(_box(0, 0, 43000.0, 43000.0)),
    ])
    detector = iterative_detector.IterativeDetector(
        model=model, max_prediction_steps=3, convergence_iou=0.95
    )

    with self.assertLogs(level='WARNING') as captured_logs:
      self.assertEmpty(detector.predict_from_image(_blank_image()))
    self.assertLen(captured_logs.output, 1)
    self.assertRegex(
        captured_logs.output[0],
        'stopping at step 1: invalid or oversized ROI',
    )
    self.assertLen(model.recorded_rois, 2)

  def test_prescaled_oversized_refinement_roi_raises(self):
    # With 240x240 expanded ROI -> 64x64, scale is 128/240 < 1.0, giving
    # prescaled dimensions (53333, 1067) which are non-zero yet >= SHRT_MAX.
    oversized_image = np.broadcast_to(_blank_image(1, 1), (100000, 2000, 3))
    model = _make_model([_step(_box(0, 0, 200, 200))])
    detector = iterative_detector.IterativeDetector(
        model=model, max_prediction_steps=2
    )

    with self.assertRaisesRegex(
        region_of_interest.OpenCVImageSizeTooLargeError,
        'Refinement ROI exceeds OpenCV size limits',
    ):
      detector.predict_from_image(oversized_image)
    self.assertLen(model.recorded_rois, 1)

  def test_predict_from_images_and_video(self):
    detector = iterative_detector.IterativeDetector(
        model=_make_model(), max_prediction_steps=2
    )
    image_results = detector.predict_from_images(
        np.zeros((2, 100, 100, 3), dtype=np.uint8)
    )
    video_results = detector.predict_from_video(
        np.zeros((3, 100, 100, 3), dtype=np.uint8)
    )
    self.assertEqual([len(boxes) for boxes in image_results], [1, 1])
    self.assertEqual([len(boxes) for boxes in video_results], [1, 1, 1])

  def test_runs_end_to_end_with_real_landmark_model(self):
    backend = mock.create_autospec(
        backends_base.InferenceBackend, instance=True
    )
    backend.get_input_spec.return_value = {}
    backend.return_value = {
        'coordinates': _box(16, 16, 48, 48)[np.newaxis],
        'variances': np.full((1, 4, 1), 1.6**2, dtype=np.float32),
    }
    model = landmarks.LandmarkModel(
        backend=backend,
        metadata=_make_metadata(),
        signature='landmarks_sig',
    )
    detector = iterative_detector.IterativeDetector(
        model=model, max_prediction_steps=2, convergence_iou=None
    )

    boxes = detector.predict_from_image(_blank_image())

    self.assertLen(boxes, 1)
    # One backend call per step confirms refinement_steps=0.
    self.assertEqual(backend.call_count, 2)
    # Step 0 ROI (200x200) -> box [50, 50, 150, 150]; step 1 expands by 0.2
    # to 120x120 centered at (100, 100) -> inner half-box [70, 70, 130, 130].
    np.testing.assert_allclose(boxes[0].top_left, [70.0, 70.0], atol=1e-3)
    np.testing.assert_allclose(boxes[0].size, [60.0, 60.0], atol=1e-3)
    self.assertAlmostEqual(
        boxes[0].confidence, 1.0 / (1.0 + 1.6 / 64.0), places=5
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _FakeLandmarkModel(landmarks.LandmarkModel):
  """Stub `LandmarkModel` that returns scripted image-space steps."""

  steps: Sequence[tuple[np.ndarray, np.ndarray | None]]
  recorded_rois: list[region_of_interest.ROI] = dataclasses.field(
      default_factory=list
  )
  recorded_refinement_steps: list[int] = dataclasses.field(default_factory=list)

  def predict_from_rois(
      self,
      images: np.ndarray | Sequence[np.ndarray],
      rois: Sequence[region_of_interest.ROI],
      *,
      batch_size: int | None = None,
      refinement_steps: int = 0,
      **kwargs: object,
  ) -> landmarks.Dense2DLandmarks:
    del images, batch_size, kwargs
    step_index = min(len(self.recorded_rois), len(self.steps) - 1)
    self.recorded_rois.extend(rois)
    self.recorded_refinement_steps.append(refinement_steps)
    image_coordinates, roi_sigmas = self.steps[step_index]

    finite_rows = np.all(np.isfinite(image_coordinates), axis=-1)
    roi_coordinates = np.full_like(image_coordinates, np.nan, dtype=np.float32)
    if np.any(finite_rows):
      roi_coordinates[finite_rows] = rois[0].map_source_points_to_roi(
          image_coordinates[finite_rows]
      )
    sigmas = None if roi_sigmas is None else roi_sigmas[np.newaxis]
    return landmarks.Dense2DLandmarks(
        coordinates=roi_coordinates[np.newaxis],
        sigmas=sigmas,
        rois=tuple(rois),
    )


def _blank_image(height: int = 200, width: int = 200) -> np.ndarray:
  return np.zeros((height, width, 3), dtype=np.uint8)


def _box(left: float, top: float, right: float, bottom: float) -> np.ndarray:
  return np.array(
      [[left, top], [right, top], [left, bottom], [right, bottom]],
      dtype=np.float32,
  )


def _step(
    points: np.ndarray | Sequence[tuple[float, float]] | None = None,
    sigmas: Any = _DEFAULT_SIGMAS,
) -> tuple[np.ndarray, np.ndarray | None]:
  coordinates = (
      _box(20, 20, 80, 80)
      if points is None
      else np.asarray(points, dtype=np.float32)
  )
  if sigmas is None:
    return coordinates, None
  if sigmas is _DEFAULT_SIGMAS:
    return coordinates, np.ones((len(coordinates), 1), dtype=np.float32)
  sigmas_array = np.asarray(sigmas, dtype=np.float32)
  if sigmas_array.ndim == 1:
    sigmas_array = sigmas_array[:, np.newaxis]
  return coordinates, sigmas_array


def _make_metadata(
    *,
    roi_size: tuple[int, int] = (64, 64),
    expansion_factor: float = 0.2,
    crop_to_image: bool = False,
) -> inference_metadata.InferenceMetadata:
  return inference_metadata.InferenceMetadata(
      default_signature='landmarks_sig',
      roi_info=roi_info.ROIInfo(
          roi_size=roi_info.ROISize(width=roi_size[0], height=roi_size[1]),
          expansion_factor=expansion_factor,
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


def _make_model(
    steps: Sequence[tuple[np.ndarray, np.ndarray | None]] | None = None,
    *,
    roi_size: tuple[int, int] = (64, 64),
    expansion_factor: float = 0.2,
    crop_to_image: bool = False,
    framing_policy: region_of_interest.ROIFramingPolicy = (
        region_of_interest.ROIFramingPolicy.FIT_ASPECT_RATIO
    ),
) -> _FakeLandmarkModel:
  return _FakeLandmarkModel(
      backend=mock.create_autospec(
          backends_base.InferenceBackend, instance=True
      ),
      metadata=_make_metadata(
          roi_size=roi_size,
          expansion_factor=expansion_factor,
          crop_to_image=crop_to_image,
      ),
      signature='landmarks_sig',
      roi_framing_policy=framing_policy,
      steps=[_step()] if steps is None else steps,
  )


def _make_single_step_detector(
    step: tuple[np.ndarray, np.ndarray | None],
    *,
    crop_to_image: bool = False,
) -> iterative_detector.IterativeDetector:
  return iterative_detector.IterativeDetector(
      model=_make_model([step], crop_to_image=crop_to_image),
      max_prediction_steps=1,
  )


if __name__ == '__main__':
  absltest.main()
