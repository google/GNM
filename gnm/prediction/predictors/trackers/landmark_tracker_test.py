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
from gnm.prediction.predictors.detectors import detector as detector_module
from gnm.prediction.predictors.metadata import inference_metadata
from gnm.prediction.predictors.metadata import landmark_metadata
from gnm.prediction.predictors.metadata import roi_info
from gnm.prediction.predictors.trackers import landmark_tracker
import jaxtyping as jt
import numpy as np


class _FakeBackend(backends_base.InferenceBackend):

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
    del inputs, signature
    return {}


def _make_metadata(
    variances_key: str = 'variances',
    *,
    expansion_factor: float = 1.0,
    crop_to_image: bool = False,
) -> inference_metadata.InferenceMetadata:
  return inference_metadata.InferenceMetadata(
      default_signature='landmarks',
      signatures=(
          inference_metadata.SignatureGroup(
              signature_name='landmarks',
              required_arguments=('image',),
              tasks=(
                  inference_metadata.TaskMetadata(
                      name='landmarks',
                      landmarks=landmark_metadata.LandmarkMetadata(
                          image_key='',
                          coordinates_key='coordinates',
                          variances_key=variances_key,
                      ),
                  ),
              ),
          ),
      ),
      roi_info=roi_info.ROIInfo(
          roi_size=roi_info.ROISize(width=64, height=64),
          expansion_factor=expansion_factor,
          crop_to_image=crop_to_image,
      ),
  )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _ScriptedLandmarkModel(landmarks.LandmarkModel):
  predictions_per_call: Sequence[landmarks.Dense2DLandmarks] = ()
  call_count: list[int] = dataclasses.field(default_factory=lambda: [0])
  recorded_calls: list[tuple[region_of_interest.ROI | None, int | None]] = (
      dataclasses.field(default_factory=list)
  )

  def predict_from_image(
      self,
      image: jt.UInt8[np.ndarray, 'H W 3'],
      *,
      roi: region_of_interest.ROI | None = None,
      refinement_steps: int | None = None,
      **kwargs: jt.Shaped[np.ndarray, '1 ...'],
  ) -> landmarks.Dense2DLandmarks:
    del image, kwargs
    self.recorded_calls.append((roi, refinement_steps))
    call_index = self.call_count[0]
    self.call_count[0] += 1
    if call_index < len(self.predictions_per_call):
      return self.predictions_per_call[call_index]
    raise IndexError(
        f'Call index {call_index} out of range of scripted predictions.'
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _ScriptedDetector(detector_module.Detector):
  detections_per_image: Sequence[Sequence[detector_module.BoundingBox]] = ()
  call_count: list[int] = dataclasses.field(default_factory=lambda: [0])

  def predict_from_image(
      self, image: detector_module.RGBImage
  ) -> Sequence[detector_module.BoundingBox]:
    del image
    call_index = self.call_count[0]
    self.call_count[0] += 1
    if call_index < len(self.detections_per_image):
      return self.detections_per_image[call_index]
    return []


class LandmarkTrackerTest(parameterized.TestCase):

  def test_empty_video(self) -> None:
    model = landmarks.LandmarkModel(
        backend=_FakeBackend(),
        metadata=_make_metadata(),
        signature='landmarks',
    )
    tracker_instance = landmark_tracker.LandmarkTracker(
        model=model, detector=_ScriptedDetector()
    )
    video = np.zeros((0, 64, 64, 3), dtype=np.uint8)
    tubes = tracker_instance.track_in_video(video)
    self.assertEqual(tubes, [])

  def test_mismatched_boxes_per_frame_raises(self) -> None:
    model = landmarks.LandmarkModel(
        backend=_FakeBackend(),
        metadata=_make_metadata(),
        signature='landmarks',
    )
    tracker_instance = landmark_tracker.LandmarkTracker(
        model=model, detector=_ScriptedDetector()
    )
    video = np.zeros((2, 64, 64, 3), dtype=np.uint8)
    with self.assertRaisesRegex(ValueError, 'Length of boxes_per_frame'):
      tracker_instance.track_in_video(video, boxes_per_frame=[[]])

  def test_missing_normalized_sigmas_raises(self) -> None:
    roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(
            top_left=(0.0, 0.0), size=(64.0, 64.0)
        ),
        destination_rectangle=rectangle.Rectangle(size=(64.0, 64.0)),
    )
    prediction_no_sigmas = landmarks.Dense2DLandmarks(
        coordinates=np.array([[[10.0, 10.0]]], dtype=np.float32),
        sigmas=None,
        rois=[roi],
    )
    model = _ScriptedLandmarkModel(
        backend=_FakeBackend(),
        metadata=_make_metadata(),
        signature='landmarks',
        predictions_per_call=[prediction_no_sigmas],
    )
    detector_instance = _ScriptedDetector(
        detections_per_image=[[
            detector_module.BoundingBox(
                top_left=(0.0, 0.0), size=(20.0, 20.0), confidence=1.0
            )
        ]]
    )
    tracker_instance = landmark_tracker.LandmarkTracker(
        model=model, detector=detector_instance
    )
    video = np.zeros((1, 64, 64, 3), dtype=np.uint8)
    with self.assertRaisesRegex(ValueError, 'must include normalized_sigmas'):
      tracker_instance.track_in_video(video)

  def test_forward_tracking_propagation(self) -> None:
    roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(
            top_left=(0.0, 0.0), size=(64.0, 64.0)
        ),
        destination_rectangle=rectangle.Rectangle(size=(64.0, 64.0)),
    )
    prediction_0 = landmarks.Dense2DLandmarks(
        coordinates=np.array(
            [[[10.0, 10.0], [20.0, 10.0], [10.0, 20.0], [20.0, 20.0]]],
            dtype=np.float32,
        ),
        sigmas=np.full((1, 4, 1), 1.0, dtype=np.float32),
        rois=[roi],
    )
    prediction_1 = landmarks.Dense2DLandmarks(
        coordinates=np.array(
            [[[12.0, 12.0], [22.0, 12.0], [12.0, 22.0], [22.0, 22.0]]],
            dtype=np.float32,
        ),
        sigmas=np.full((1, 4, 1), 1.1, dtype=np.float32),
        rois=[roi],
    )
    model = _ScriptedLandmarkModel(
        backend=_FakeBackend(),
        metadata=_make_metadata(),
        signature='landmarks',
        predictions_per_call=[prediction_0, prediction_1],
    )
    detector_instance = _ScriptedDetector(
        detections_per_image=[[
            detector_module.BoundingBox(
                top_left=(5.0, 5.0), size=(25.0, 25.0), confidence=0.9
            )
        ]]
    )
    tracker_instance = landmark_tracker.LandmarkTracker(
        model=model, detector=detector_instance, tracking=True
    )
    video = np.zeros((2, 64, 64, 3), dtype=np.uint8)
    tubes = tracker_instance.track_in_video(video)

    self.assertLen(tubes, 1)
    tube = tubes[0]
    self.assertLen(tube, 2)
    self.assertIsNotNone(tube.boxes[0])
    self.assertIsNotNone(tube.boxes[1])
    self.assertEqual(detector_instance.call_count[0], 1)

  def test_forward_sigma_spike_resets_and_redetects(self) -> None:
    roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(
            top_left=(0.0, 0.0), size=(64.0, 64.0)
        ),
        destination_rectangle=rectangle.Rectangle(size=(64.0, 64.0)),
    )
    prediction_0 = landmarks.Dense2DLandmarks(
        coordinates=np.array(
            [[[10.0, 10.0], [20.0, 10.0], [10.0, 20.0], [20.0, 20.0]]],
            dtype=np.float32,
        ),
        sigmas=np.full((1, 4, 1), 1.0, dtype=np.float32),
        rois=[roi],
    )
    # Frame 1 has a large sigma jump (10.0 vs 1.0, 900% above 100% threshold).
    prediction_1 = landmarks.Dense2DLandmarks(
        coordinates=np.array(
            [[[10.0, 10.0], [20.0, 10.0], [10.0, 20.0], [20.0, 20.0]]],
            dtype=np.float32,
        ),
        sigmas=np.full((1, 4, 1), 10.0, dtype=np.float32),
        rois=[roi],
    )
    prediction_2 = landmarks.Dense2DLandmarks(
        coordinates=np.array(
            [[[15.0, 15.0], [25.0, 15.0], [15.0, 25.0], [25.0, 25.0]]],
            dtype=np.float32,
        ),
        sigmas=np.full((1, 4, 1), 1.0, dtype=np.float32),
        rois=[roi],
    )
    model = _ScriptedLandmarkModel(
        backend=_FakeBackend(),
        metadata=_make_metadata(),
        signature='landmarks',
        predictions_per_call=[prediction_0, prediction_1, prediction_2],
    )
    initial_box = detector_module.BoundingBox(
        top_left=(5.0, 5.0), size=(25.0, 25.0), confidence=0.9
    )
    redetected_box = detector_module.BoundingBox(
        top_left=(10.0, 10.0), size=(25.0, 25.0), confidence=0.9
    )
    detector_instance = _ScriptedDetector(
        detections_per_image=[[initial_box], [redetected_box]]
    )
    tracker_instance = landmark_tracker.LandmarkTracker(
        model=model,
        detector=detector_instance,
        percentile_change_threshold=100.0,
        tracking=True,
    )
    video = np.zeros((3, 64, 64, 3), dtype=np.uint8)
    tubes = tracker_instance.track_in_video(video)

    self.assertLen(tubes, 1)
    tube = tubes[0]
    self.assertLen(tube, 3)
    self.assertIsNotNone(tube.boxes[0])
    self.assertIsNone(tube.boxes[1])
    self.assertIsNotNone(tube.boxes[2])
    self.assertEqual(detector_instance.call_count[0], 2)

  def test_backward_pass_filters_early_unconfident_frames(self) -> None:
    roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(
            top_left=(0.0, 0.0), size=(64.0, 64.0)
        ),
        destination_rectangle=rectangle.Rectangle(size=(64.0, 64.0)),
    )
    prediction_0 = landmarks.Dense2DLandmarks(
        coordinates=np.array(
            [[[10.0, 10.0], [20.0, 10.0], [10.0, 20.0], [20.0, 20.0]]],
            dtype=np.float32,
        ),
        sigmas=np.full((1, 4, 1), 5.0, dtype=np.float32),
        rois=[roi],
    )
    # Frame 1 settles to 1.0, giving a 400% backward jump on frame 0.
    prediction_1 = landmarks.Dense2DLandmarks(
        coordinates=np.array(
            [[[10.0, 10.0], [20.0, 10.0], [10.0, 20.0], [20.0, 20.0]]],
            dtype=np.float32,
        ),
        sigmas=np.full((1, 4, 1), 1.0, dtype=np.float32),
        rois=[roi],
    )
    model = _ScriptedLandmarkModel(
        backend=_FakeBackend(),
        metadata=_make_metadata(),
        signature='landmarks',
        predictions_per_call=[prediction_0, prediction_1],
    )
    box = detector_module.BoundingBox(
        top_left=(5.0, 5.0), size=(25.0, 25.0), confidence=0.9
    )
    detector_instance = _ScriptedDetector(detections_per_image=[[box]])
    tracker_instance = landmark_tracker.LandmarkTracker(
        model=model,
        detector=detector_instance,
        percentile_change_threshold=100.0,
        tracking=True,
    )
    video = np.zeros((2, 64, 64, 3), dtype=np.uint8)
    tubes = tracker_instance.track_in_video(video)

    self.assertLen(tubes, 1)
    tube = tubes[0]
    self.assertIsNone(tube.boxes[0])
    self.assertIsNotNone(tube.boxes[1])

  def test_tracking_disabled_redetects_each_frame(self) -> None:
    roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(
            top_left=(0.0, 0.0), size=(64.0, 64.0)
        ),
        destination_rectangle=rectangle.Rectangle(size=(64.0, 64.0)),
    )
    prediction = landmarks.Dense2DLandmarks(
        coordinates=np.array(
            [[[10.0, 10.0], [20.0, 10.0], [10.0, 20.0], [20.0, 20.0]]],
            dtype=np.float32,
        ),
        sigmas=np.full((1, 4, 1), 1.0, dtype=np.float32),
        rois=[roi],
    )
    model = _ScriptedLandmarkModel(
        backend=_FakeBackend(),
        metadata=_make_metadata(),
        signature='landmarks',
        predictions_per_call=[prediction, prediction],
    )
    box = detector_module.BoundingBox(
        top_left=(5.0, 5.0), size=(25.0, 25.0), confidence=0.9
    )
    detector_instance = _ScriptedDetector(detections_per_image=[[box], [box]])
    tracker_instance = landmark_tracker.LandmarkTracker(
        model=model, detector=detector_instance, tracking=False
    )
    video = np.zeros((2, 64, 64, 3), dtype=np.uint8)
    tubes = tracker_instance.track_in_video(video)

    self.assertLen(tubes, 1)
    tube = tubes[0]
    self.assertIsNotNone(tube.boxes[0])
    self.assertIsNotNone(tube.boxes[1])
    self.assertEqual(detector_instance.call_count[0], 2)

  def test_all_missing_detections_returns_none_boxes(self) -> None:
    model = landmarks.LandmarkModel(
        backend=_FakeBackend(),
        metadata=_make_metadata(),
        signature='landmarks',
    )
    detector_instance = _ScriptedDetector(detections_per_image=[[], []])
    tracker_instance = landmark_tracker.LandmarkTracker(
        model=model, detector=detector_instance
    )
    video = np.zeros((2, 64, 64, 3), dtype=np.uint8)
    tubes = tracker_instance.track_in_video(video)

    self.assertLen(tubes, 1)
    tube = tubes[0]
    self.assertEqual(tube.boxes, [None, None])

  def test_empty_precomputed_boxes_do_not_run_detector(self) -> None:
    model = landmarks.LandmarkModel(
        backend=_FakeBackend(),
        metadata=_make_metadata(),
        signature='landmarks',
    )
    # The detector would find a box, but the caller supplied none for the
    # frame, e.g. because its only detection was below a confidence threshold.
    detector_instance = _ScriptedDetector(
        detections_per_image=[[
            detector_module.BoundingBox(
                top_left=(0.0, 0.0), size=(20.0, 20.0), confidence=0.3
            )
        ]]
    )
    tracker_instance = landmark_tracker.LandmarkTracker(
        model=model, detector=detector_instance
    )
    video = np.zeros((1, 64, 64, 3), dtype=np.uint8)
    tubes = tracker_instance.track_in_video(video, boxes_per_frame=[[]])

    self.assertLen(tubes, 1)
    self.assertEqual(tubes[0].boxes, [None])
    self.assertEqual(detector_instance.call_count[0], 0)

  def test_two_dimensional_sigmas(self) -> None:
    roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(
            top_left=(0.0, 0.0), size=(64.0, 64.0)
        ),
        destination_rectangle=rectangle.Rectangle(size=(64.0, 64.0)),
    )
    prediction_0 = landmarks.Dense2DLandmarks(
        coordinates=np.array(
            [[[10.0, 10.0], [20.0, 10.0], [10.0, 20.0], [20.0, 20.0]]],
            dtype=np.float32,
        ),
        sigmas=np.full((1, 4, 2), 1.0, dtype=np.float32),
        rois=[roi],
    )
    prediction_1 = landmarks.Dense2DLandmarks(
        coordinates=np.array(
            [[[10.0, 10.0], [20.0, 10.0], [10.0, 20.0], [20.0, 20.0]]],
            dtype=np.float32,
        ),
        sigmas=np.full((1, 4, 2), 1.1, dtype=np.float32),
        rois=[roi],
    )
    model = _ScriptedLandmarkModel(
        backend=_FakeBackend(),
        metadata=_make_metadata(),
        signature='landmarks',
        predictions_per_call=[prediction_0, prediction_1],
    )
    box = detector_module.BoundingBox(
        top_left=(5.0, 5.0), size=(25.0, 25.0), confidence=0.9
    )
    detector_instance = _ScriptedDetector(detections_per_image=[[box]])
    tracker_instance = landmark_tracker.LandmarkTracker(
        model=model, detector=detector_instance
    )
    video = np.zeros((2, 64, 64, 3), dtype=np.uint8)
    tubes = tracker_instance.track_in_video(video)

    self.assertLen(tubes, 1)
    self.assertIsNotNone(tubes[0].boxes[0])
    self.assertIsNotNone(tubes[0].boxes[1])

  def test_sliding_window_past_and_future_percentiles(self) -> None:
    roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(
            top_left=(0.0, 0.0), size=(64.0, 64.0)
        ),
        destination_rectangle=rectangle.Rectangle(size=(64.0, 64.0)),
    )
    coords = np.array(
        [[[10.0, 10.0], [20.0, 10.0], [10.0, 20.0], [20.0, 20.0]]],
        dtype=np.float32,
    )
    sigma_schedule = [1.0, 1.4, 2.0, 2.0]
    predictions = [
        landmarks.Dense2DLandmarks(
            coordinates=coords,
            sigmas=np.full((1, 4, 1), sigma_value, dtype=np.float32),
            rois=[roi],
        )
        for sigma_value in sigma_schedule
    ]
    box = detector_module.BoundingBox(
        top_left=(5.0, 5.0), size=(25.0, 25.0), confidence=0.9
    )
    video = np.zeros((4, 64, 64, 3), dtype=np.uint8)

    windowed_model = _ScriptedLandmarkModel(
        backend=_FakeBackend(),
        metadata=_make_metadata(),
        signature='landmarks',
        predictions_per_call=list(predictions),
    )
    windowed_tracker = landmark_tracker.LandmarkTracker(
        model=windowed_model,
        detector=_ScriptedDetector(detections_per_image=[[box]]),
        percentile_change_threshold=50.0,
        num_frames_for_past_percentile=1,
        num_frames_for_future_percentile=1,
    )
    windowed_tubes = windowed_tracker.track_in_video(video)
    self.assertLen(windowed_tubes, 1)
    self.assertTrue(all(b is not None for b in windowed_tubes[0].boxes))

    unbounded_model = _ScriptedLandmarkModel(
        backend=_FakeBackend(),
        metadata=_make_metadata(),
        signature='landmarks',
        predictions_per_call=list(predictions),
    )
    unbounded_tracker = landmark_tracker.LandmarkTracker(
        model=unbounded_model,
        detector=_ScriptedDetector(detections_per_image=[[box]]),
        percentile_change_threshold=50.0,
        num_frames_for_past_percentile=None,
        num_frames_for_future_percentile=None,
    )
    unbounded_tubes = unbounded_tracker.track_in_video(video)
    self.assertLen(unbounded_tubes, 1)
    self.assertIsNotNone(unbounded_tubes[0].boxes[0])
    self.assertIsNotNone(unbounded_tubes[0].boxes[1])
    self.assertIsNone(unbounded_tubes[0].boxes[2])
    self.assertIsNone(unbounded_tubes[0].boxes[3])

  def test_nan_sigmas_dropped_without_poisoning_window(self) -> None:
    roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(
            top_left=(0.0, 0.0), size=(64.0, 64.0)
        ),
        destination_rectangle=rectangle.Rectangle(size=(64.0, 64.0)),
    )
    coords = np.array(
        [[[10.0, 10.0], [20.0, 10.0], [10.0, 20.0], [20.0, 20.0]]],
        dtype=np.float32,
    )
    predictions = [
        landmarks.Dense2DLandmarks(
            coordinates=coords,
            sigmas=np.full((1, 4, 1), 1.0, dtype=np.float32),
            rois=[roi],
        ),
        landmarks.Dense2DLandmarks(
            coordinates=coords,
            sigmas=np.full((1, 4, 1), np.nan, dtype=np.float32),
            rois=[roi],
        ),
        landmarks.Dense2DLandmarks(
            coordinates=coords,
            sigmas=np.full((1, 4, 1), 5.0, dtype=np.float32),
            rois=[roi],
        ),
    ]
    model = _ScriptedLandmarkModel(
        backend=_FakeBackend(),
        metadata=_make_metadata(),
        signature='landmarks',
        predictions_per_call=predictions,
    )
    box = detector_module.BoundingBox(
        top_left=(5.0, 5.0), size=(25.0, 25.0), confidence=0.9
    )
    tracker_instance = landmark_tracker.LandmarkTracker(
        model=model,
        detector=_ScriptedDetector(detections_per_image=[[box], [box], [box]]),
        percentile_change_threshold=100.0,
    )
    video = np.zeros((3, 64, 64, 3), dtype=np.uint8)
    tubes = tracker_instance.track_in_video(video)
    self.assertLen(tubes, 1)
    self.assertIsNotNone(tubes[0].boxes[0])
    self.assertIsNone(tubes[0].boxes[1])
    self.assertIsNone(tubes[0].boxes[2])

  def test_non_finite_coordinates_reset_roi_and_continue_tracking(self) -> None:
    roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(
            top_left=(0.0, 0.0), size=(64.0, 64.0)
        ),
        destination_rectangle=rectangle.Rectangle(size=(64.0, 64.0)),
    )
    nan_coords = np.full((1, 4, 2), np.nan, dtype=np.float32)
    valid_coords = np.array(
        [[[10.0, 10.0], [20.0, 10.0], [10.0, 20.0], [20.0, 20.0]]],
        dtype=np.float32,
    )
    predictions = [
        landmarks.Dense2DLandmarks(
            coordinates=nan_coords,
            sigmas=np.full((1, 4, 1), 1.0, dtype=np.float32),
            rois=[roi],
        ),
        landmarks.Dense2DLandmarks(
            coordinates=valid_coords,
            sigmas=np.full((1, 4, 1), 1.0, dtype=np.float32),
            rois=[roi],
        ),
    ]
    model = _ScriptedLandmarkModel(
        backend=_FakeBackend(),
        metadata=_make_metadata(),
        signature='landmarks',
        predictions_per_call=predictions,
    )
    box = detector_module.BoundingBox(
        top_left=(5.0, 5.0), size=(25.0, 25.0), confidence=0.9
    )
    detector_instance = _ScriptedDetector(detections_per_image=[[box], [box]])
    tracker_instance = landmark_tracker.LandmarkTracker(
        model=model,
        detector=detector_instance,
    )
    video = np.zeros((2, 64, 64, 3), dtype=np.uint8)
    tubes = tracker_instance.track_in_video(video)
    self.assertLen(tubes, 1)
    self.assertIsNone(tubes[0].boxes[0])
    self.assertIsNotNone(tubes[0].boxes[1])

  def test_bounding_box_from_rectangle_and_sigmas(self) -> None:
    source_rectangle = rectangle.Rectangle(
        top_left=(1.0, 2.0), size=(10.0, 20.0)
    )
    sigmas = np.array([1.0, 3.0], dtype=np.float32)
    box = landmark_tracker.bounding_box_from_rectangle_and_sigmas(
        source_rectangle, sigmas
    )

    np.testing.assert_allclose(box.top_left, [1.0, 2.0])
    np.testing.assert_allclose(box.size, [10.0, 20.0])
    # Mean sigma is 2.0, yielding confidence 1 / (1 + 2) = 1/3.
    self.assertAlmostEqual(box.confidence, 1.0 / 3.0)

    roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(
            top_left=(4.0, 5.0), size=(12.0, 14.0)
        ),
        destination_rectangle=rectangle.Rectangle(size=(64.0, 64.0)),
    )
    box_roi = landmark_tracker.bounding_box_from_rectangle_and_sigmas(
        roi, sigmas
    )
    np.testing.assert_allclose(box_roi.top_left, [4.0, 5.0])
    np.testing.assert_allclose(box_roi.size, [12.0, 14.0])
    self.assertAlmostEqual(box_roi.confidence, 1.0 / 3.0)

    empty_box = landmark_tracker.bounding_box_from_rectangle_and_sigmas(
        source_rectangle, np.zeros((0,), dtype=np.float32)
    )
    self.assertEqual(empty_box.confidence, 0.0)

    nan_box = landmark_tracker.bounding_box_from_rectangle_and_sigmas(
        source_rectangle, np.array([np.nan], dtype=np.float32)
    )
    self.assertEqual(nan_box.confidence, 0.0)

    negative_box = landmark_tracker.bounding_box_from_rectangle_and_sigmas(
        source_rectangle, np.array([-2.0], dtype=np.float32)
    )
    self.assertEqual(negative_box.confidence, 1.0)

  def test_sigma_increase_percent(self) -> None:
    self.assertEqual(landmark_tracker._sigma_increase_percent(0.0, 0.0), 0.0)
    self.assertEqual(
        landmark_tracker._sigma_increase_percent(5.0, 0.0), float('inf')
    )
    self.assertAlmostEqual(
        landmark_tracker._sigma_increase_percent(150.0, 100.0), 50.0
    )
    self.assertEqual(landmark_tracker._sigma_increase_percent(50.0, 100.0), 0.0)

  def test_selects_highest_confidence_box_propagates_roi_and_masks_out_of_frame(
      self,
  ) -> None:
    roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(
            top_left=(0.0, 0.0), size=(64.0, 64.0)
        ),
        destination_rectangle=rectangle.Rectangle(size=(64.0, 64.0)),
    )
    # Non-square video (H=80, W=120): (100, 10) is in-frame along W=120 while
    # (10, 90) is out-of-frame along H=80 with huge sigma that must be masked
    # from video_sigmas before frame 1's forward percentile check.
    frame0_coords = np.array(
        [[[10.0, 10.0], [100.0, 10.0], [10.0, 90.0], [40.0, 40.0]]],
        dtype=np.float32,
    )
    frame0_sigmas = np.array([[[1.0], [1.0], [500.0], [1.0]]], dtype=np.float32)
    frame1_coords = np.array(
        [[[12.0, 12.0], [98.0, 12.0], [38.0, 38.0], [42.0, 42.0]]],
        dtype=np.float32,
    )
    frame1_sigmas = np.full((1, 4, 1), 1.0, dtype=np.float32)
    model = _ScriptedLandmarkModel(
        backend=_FakeBackend(),
        metadata=_make_metadata(),
        signature='landmarks',
        predictions_per_call=[
            landmarks.Dense2DLandmarks(
                coordinates=frame0_coords, sigmas=frame0_sigmas, rois=[roi]
            ),
            landmarks.Dense2DLandmarks(
                coordinates=frame1_coords, sigmas=frame1_sigmas, rois=[roi]
            ),
        ],
    )
    low_box = detector_module.BoundingBox(
        top_left=(0.0, 0.0), size=(20.0, 20.0), confidence=0.3
    )
    high_box = detector_module.BoundingBox(
        top_left=(10.0, 10.0), size=(30.0, 30.0), confidence=0.95
    )
    tracker_instance = landmark_tracker.LandmarkTracker(
        model=model,
        detector=_ScriptedDetector(),
        refinement_steps=3,
        percentile_change_threshold=50.0,
    )
    video = np.zeros((2, 80, 120, 3), dtype=np.uint8)
    tubes = tracker_instance.track_in_video(
        video, boxes_per_frame=[[None, low_box, high_box], []]
    )

    self.assertLen(tubes, 1)
    self.assertIsNotNone(tubes[0].boxes[0])
    self.assertIsNotNone(tubes[0].boxes[1])
    self.assertLen(model.recorded_calls, 2)
    expected_roi0 = model.roi_from_box(high_box)
    expected_roi1 = model.roi_from_points(
        frame0_coords[0],
        image_size=(120, 80),
        clip_to_image=model.crop_to_image,
    )
    self.assertEqual(model.recorded_calls[0][1], 3)
    self.assertEqual(model.recorded_calls[1][1], 3)
    assert model.recorded_calls[0][0] is not None
    assert model.recorded_calls[1][0] is not None
    np.testing.assert_allclose(
        model.recorded_calls[0][0].source_rectangle.top_left,
        expected_roi0.source_rectangle.top_left,
    )
    np.testing.assert_allclose(
        model.recorded_calls[1][0].source_rectangle.top_left,
        expected_roi1.source_rectangle.top_left,
    )

  def test_collapsed_landmarks_reset_roi_and_redetect_next_frame(self) -> None:
    roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(
            top_left=(0.0, 0.0), size=(64.0, 64.0)
        ),
        destination_rectangle=rectangle.Rectangle(size=(64.0, 64.0)),
    )
    collapsed_coords = np.full((1, 4, 2), 20.0, dtype=np.float32)
    valid_coords = np.array(
        [[[10.0, 10.0], [30.0, 10.0], [10.0, 30.0], [30.0, 30.0]]],
        dtype=np.float32,
    )
    model = _ScriptedLandmarkModel(
        backend=_FakeBackend(),
        metadata=_make_metadata(),
        signature='landmarks',
        predictions_per_call=[
            landmarks.Dense2DLandmarks(
                coordinates=collapsed_coords,
                sigmas=np.full((1, 4, 1), 1.0, dtype=np.float32),
                rois=[roi],
            ),
            landmarks.Dense2DLandmarks(
                coordinates=valid_coords,
                sigmas=np.full((1, 4, 1), 1.0, dtype=np.float32),
                rois=[roi],
            ),
        ],
    )
    box0 = detector_module.BoundingBox(
        top_left=(5.0, 5.0), size=(25.0, 25.0), confidence=0.9
    )
    box1 = detector_module.BoundingBox(
        top_left=(15.0, 15.0), size=(30.0, 30.0), confidence=0.85
    )
    detector_instance = _ScriptedDetector(detections_per_image=[[box0], [box1]])
    tracker_instance = landmark_tracker.LandmarkTracker(
        model=model,
        detector=detector_instance,
    )
    video = np.zeros((2, 64, 64, 3), dtype=np.uint8)
    tubes = tracker_instance.track_in_video(video)

    self.assertLen(tubes, 1)
    self.assertIsNone(tubes[0].boxes[0])
    self.assertIsNotNone(tubes[0].boxes[1])
    self.assertEqual(detector_instance.call_count[0], 2)
    assert model.recorded_calls[1][0] is not None
    expected_roi1 = model.roi_from_box(box1)
    np.testing.assert_allclose(
        model.recorded_calls[1][0].source_rectangle.top_left,
        expected_roi1.source_rectangle.top_left,
    )

  def test_zero_area_box_short_circuits_without_division_by_zero(self) -> None:
    roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(
            top_left=(0.0, 0.0), size=(64.0, 64.0)
        ),
        destination_rectangle=rectangle.Rectangle(size=(64.0, 64.0)),
    )
    valid_coords = np.array(
        [[[10.0, 10.0], [30.0, 10.0], [10.0, 30.0], [30.0, 30.0]]],
        dtype=np.float32,
    )
    model = _ScriptedLandmarkModel(
        backend=_FakeBackend(),
        metadata=_make_metadata(),
        signature='landmarks',
        predictions_per_call=[
            landmarks.Dense2DLandmarks(
                coordinates=valid_coords,
                sigmas=np.full((1, 4, 1), 1.0, dtype=np.float32),
                rois=[roi],
            )
        ],
    )
    zero_box = detector_module.BoundingBox(
        top_left=(10.0, 10.0), size=(0.0, 0.0), confidence=0.9
    )
    tracker_instance = landmark_tracker.LandmarkTracker(
        model=model,
        detector=_ScriptedDetector(),
    )
    video = np.zeros((1, 64, 64, 3), dtype=np.uint8)
    tubes = tracker_instance.track_in_video(video, boxes_per_frame=[[zero_box]])
    self.assertLen(tubes, 1)
    self.assertIsNotNone(tubes[0].boxes[0])
    self.assertIsNone(model.recorded_calls[0][0])

  def test_confidence_and_spike_check_use_normalized_sigmas(self) -> None:
    small_roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(
            top_left=(16.0, 16.0), size=(32.0, 32.0)
        ),
        destination_rectangle=rectangle.Rectangle(size=(64.0, 64.0)),
    )
    large_roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(
            top_left=(0.0, 0.0), size=(128.0, 128.0)
        ),
        destination_rectangle=rectangle.Rectangle(size=(64.0, 64.0)),
    )
    coords = np.array(
        [[[10.0, 10.0], [30.0, 10.0], [10.0, 30.0], [30.0, 30.0]]],
        dtype=np.float32,
    )
    model = _ScriptedLandmarkModel(
        backend=_FakeBackend(),
        metadata=_make_metadata(),
        signature='landmarks',
        predictions_per_call=[
            landmarks.Dense2DLandmarks(
                coordinates=coords,
                sigmas=np.full((1, 4, 1), 2.0, dtype=np.float32),
                rois=[small_roi],
            ),
            landmarks.Dense2DLandmarks(
                coordinates=coords,
                sigmas=np.full((1, 4, 1), 2.0, dtype=np.float32),
                rois=[large_roi],
            ),
        ],
    )
    box = detector_module.BoundingBox(
        top_left=(16.0, 16.0), size=(32.0, 32.0), confidence=0.9
    )
    tracker_instance = landmark_tracker.LandmarkTracker(
        model=model,
        detector=_ScriptedDetector(detections_per_image=[[box]]),
        percentile_change_threshold=100.0,
    )
    video = np.zeros((2, 128, 128, 3), dtype=np.uint8)
    tubes = tracker_instance.track_in_video(video)

    self.assertLen(tubes, 1)
    box0, box1 = tubes[0].boxes
    self.assertIsNotNone(box0)
    self.assertIsNotNone(box1)
    assert box0 is not None and box1 is not None
    expected_confidence = 1.0 / (1.0 + 2.0 / 64.0)
    self.assertAlmostEqual(box0.confidence, expected_confidence, places=5)
    self.assertAlmostEqual(box1.confidence, expected_confidence, places=5)

  def test_forward_sigma_drop_does_not_reset_tracking(self) -> None:
    roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(
            top_left=(0.0, 0.0), size=(64.0, 64.0)
        ),
        destination_rectangle=rectangle.Rectangle(size=(64.0, 64.0)),
    )
    coords = np.array(
        [[[10.0, 10.0], [20.0, 10.0], [10.0, 20.0], [20.0, 20.0]]],
        dtype=np.float32,
    )
    prediction_0 = landmarks.Dense2DLandmarks(
        coordinates=coords,
        sigmas=np.full((1, 4, 1), 5.0, dtype=np.float32),
        rois=[roi],
    )
    prediction_1 = landmarks.Dense2DLandmarks(
        coordinates=coords,
        sigmas=np.full((1, 4, 1), 1.0, dtype=np.float32),
        rois=[roi],
    )
    prediction_2 = landmarks.Dense2DLandmarks(
        coordinates=coords,
        sigmas=np.full((1, 4, 1), 1.0, dtype=np.float32),
        rois=[roi],
    )
    model = _ScriptedLandmarkModel(
        backend=_FakeBackend(),
        metadata=_make_metadata(),
        signature='landmarks',
        predictions_per_call=[prediction_0, prediction_1, prediction_2],
    )
    box = detector_module.BoundingBox(
        top_left=(5.0, 5.0), size=(25.0, 25.0), confidence=0.9
    )
    detector_instance = _ScriptedDetector(detections_per_image=[[box], [box]])
    tracker_instance = landmark_tracker.LandmarkTracker(
        model=model,
        detector=detector_instance,
        percentile_change_threshold=50.0,
        tracking=True,
    )
    video = np.zeros((3, 64, 64, 3), dtype=np.uint8)
    tubes = tracker_instance.track_in_video(video)

    self.assertLen(tubes, 1)
    self.assertIsNone(tubes[0].boxes[0])
    self.assertIsNotNone(tubes[0].boxes[1])
    self.assertIsNotNone(tubes[0].boxes[2])
    self.assertEqual(detector_instance.call_count[0], 1)
    self.assertEqual(model.call_count[0], 3)

  def test_roi_from_points_clips_to_image_when_crop_to_image_enabled(
      self,
  ) -> None:
    roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(
            top_left=(0.0, 0.0), size=(64.0, 64.0)
        ),
        destination_rectangle=rectangle.Rectangle(size=(64.0, 64.0)),
    )
    frame0_coords = np.array(
        [[[-10.0, -5.0], [50.0, 10.0], [20.0, 95.0], [40.0, 40.0]]],
        dtype=np.float32,
    )
    frame1_coords = np.array(
        [[[10.0, 10.0], [40.0, 10.0], [10.0, 40.0], [40.0, 40.0]]],
        dtype=np.float32,
    )
    model = _ScriptedLandmarkModel(
        backend=_FakeBackend(),
        metadata=_make_metadata(expansion_factor=0.0, crop_to_image=True),
        signature='landmarks',
        predictions_per_call=[
            landmarks.Dense2DLandmarks(
                coordinates=frame0_coords,
                sigmas=np.full((1, 4, 1), 1.0, dtype=np.float32),
                rois=[roi],
            ),
            landmarks.Dense2DLandmarks(
                coordinates=frame1_coords,
                sigmas=np.full((1, 4, 1), 1.0, dtype=np.float32),
                rois=[roi],
            ),
        ],
    )
    box = detector_module.BoundingBox(
        top_left=(5.0, 5.0), size=(30.0, 30.0), confidence=0.9
    )
    tracker_instance = landmark_tracker.LandmarkTracker(
        model=model,
        detector=_ScriptedDetector(detections_per_image=[[box]]),
        tracking=True,
    )
    video = np.zeros((2, 80, 100, 3), dtype=np.uint8)
    tracker_instance.track_in_video(video)

    expected_roi1 = model.roi_from_points(
        frame0_coords[0],
        image_size=(100, 80),
        clip_to_image=True,
    )
    recorded_roi1 = model.recorded_calls[1][0]
    self.assertIsNotNone(recorded_roi1)
    assert recorded_roi1 is not None
    np.testing.assert_allclose(
        recorded_roi1.source_rectangle.top_left,
        expected_roi1.source_rectangle.top_left,
    )
    np.testing.assert_allclose(
        recorded_roi1.source_rectangle.size,
        expected_roi1.source_rectangle.size,
    )
    unclipped_roi1 = model.roi_from_points(
        frame0_coords[0],
        image_size=(100, 80),
        clip_to_image=False,
    )
    self.assertLess(
        recorded_roi1.source_rectangle.size[1],
        unclipped_roi1.source_rectangle.size[1],
    )

  def test_tracked_box_uses_tight_landmarks_while_next_roi_expands(
      self,
  ) -> None:
    roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(
            top_left=(0.0, 0.0), size=(64.0, 64.0)
        ),
        destination_rectangle=rectangle.Rectangle(size=(64.0, 64.0)),
    )
    frame0_coords = np.array(
        [[[20.0, 30.0], [40.0, 30.0], [20.0, 50.0], [40.0, 50.0]]],
        dtype=np.float32,
    )
    frame1_coords = np.array(
        [[[22.0, 32.0], [42.0, 32.0], [22.0, 52.0], [42.0, 52.0]]],
        dtype=np.float32,
    )
    model = _ScriptedLandmarkModel(
        backend=_FakeBackend(),
        metadata=_make_metadata(expansion_factor=2.0),
        signature='landmarks',
        predictions_per_call=[
            landmarks.Dense2DLandmarks(
                coordinates=frame0_coords,
                sigmas=np.full((1, 4, 1), 1.0, dtype=np.float32),
                rois=[roi],
            ),
            landmarks.Dense2DLandmarks(
                coordinates=frame1_coords,
                sigmas=np.full((1, 4, 1), 1.0, dtype=np.float32),
                rois=[roi],
            ),
        ],
    )
    box = detector_module.BoundingBox(
        top_left=(15.0, 25.0), size=(30.0, 30.0), confidence=0.9
    )
    tracker_instance = landmark_tracker.LandmarkTracker(
        model=model,
        detector=_ScriptedDetector(detections_per_image=[[box]]),
        tracking=True,
    )
    video = np.zeros((2, 128, 128, 3), dtype=np.uint8)
    tubes = tracker_instance.track_in_video(video)

    self.assertLen(tubes, 1)
    tracked_box0 = tubes[0].boxes[0]
    self.assertIsNotNone(tracked_box0)
    assert tracked_box0 is not None
    tight_rectangle0 = rectangle.Rectangle.from_points(frame0_coords[0])
    np.testing.assert_allclose(tracked_box0.top_left, tight_rectangle0.top_left)
    np.testing.assert_allclose(tracked_box0.size, tight_rectangle0.size)

    expected_next_roi = model.roi_from_points(
        frame0_coords[0],
        image_size=(128, 128),
        clip_to_image=model.crop_to_image,
    )
    recorded_roi1 = model.recorded_calls[1][0]
    self.assertIsNotNone(recorded_roi1)
    assert recorded_roi1 is not None
    np.testing.assert_allclose(
        recorded_roi1.source_rectangle.top_left,
        expected_next_roi.source_rectangle.top_left,
    )
    np.testing.assert_allclose(
        recorded_roi1.source_rectangle.size,
        expected_next_roi.source_rectangle.size,
    )
    self.assertGreater(recorded_roi1.source_rectangle.size[0], 20.0)


if __name__ == '__main__':
  absltest.main()
