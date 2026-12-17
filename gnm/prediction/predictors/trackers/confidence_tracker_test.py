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

from collections.abc import Sequence
import dataclasses

from absl.testing import absltest
from absl.testing import parameterized
from gnm.prediction.predictors.detectors import detector as detector_module
from gnm.prediction.predictors.trackers import confidence_tracker
from gnm.prediction.predictors.trackers import tracker
import numpy as np


@dataclasses.dataclass(frozen=True, kw_only=True)
class _FakeDetector(detector_module.Detector):
  predictions: Sequence[Sequence[detector_module.BoundingBox]] = ()

  def predict_from_image(
      self, image: detector_module.RGBImage
  ) -> Sequence[detector_module.BoundingBox]:
    del image
    return []

  def predict_from_video(
      self, video: detector_module.RGBVideo
  ) -> list[Sequence[detector_module.BoundingBox]]:
    del video
    return list(self.predictions)


class ConfidenceTrackerTest(parameterized.TestCase):

  def test_track_with_precomputed_boxes(self) -> None:
    box0 = detector_module.BoundingBox(
        top_left=(0.0, 0.0), size=(10.0, 10.0), confidence=0.8
    )
    box1_first = detector_module.BoundingBox(
        top_left=(1.0, 1.0), size=(10.0, 10.0), confidence=0.9
    )
    box1_second = detector_module.BoundingBox(
        top_left=(2.0, 2.0), size=(10.0, 10.0), confidence=0.7
    )
    boxes_per_frame = [[box0], [box1_first, box1_second], []]
    video = np.zeros((3, 20, 20, 3), dtype=np.uint8)

    tracker_instance = confidence_tracker.ConfidenceTracker()
    tubes = tracker_instance.track_in_video(
        video, boxes_per_frame=boxes_per_frame
    )

    self.assertLen(tubes, 1)
    tube = tubes[0]
    self.assertEqual(tube.id, 0)
    self.assertLen(tube, 3)
    self.assertEqual(tube.boxes[0], box0)
    self.assertEqual(tube.boxes[1], box1_first)
    self.assertIsNone(tube.boxes[2])

  def test_track_with_detector_fallback(self) -> None:
    box = detector_module.BoundingBox(
        top_left=(5.0, 5.0), size=(15.0, 15.0), confidence=0.95
    )
    detector_instance = _FakeDetector(predictions=[[box], [box]])
    tracker_instance = confidence_tracker.ConfidenceTracker(
        detector=detector_instance
    )
    video = np.zeros((2, 30, 30, 3), dtype=np.uint8)

    tubes = tracker_instance.track_in_video(video)
    self.assertLen(tubes, 1)
    tube = tubes[0]
    self.assertLen(tube, 2)
    self.assertEqual(tube.boxes[0], box)
    self.assertEqual(tube.boxes[1], box)

  def test_empty_video_returns_empty_list(self) -> None:
    video = np.zeros((0, 20, 20, 3), dtype=np.uint8)
    tracker_instance = confidence_tracker.ConfidenceTracker(
        detector=_FakeDetector()
    )
    tubes = tracker_instance.track_in_video(video)
    self.assertEqual(tubes, [])

    tubes_with_boxes = tracker_instance.track_in_video(
        video, boxes_per_frame=[]
    )
    self.assertEqual(tubes_with_boxes, [])

  def test_missing_detector_and_boxes_raises(self) -> None:
    video = np.zeros((2, 20, 20, 3), dtype=np.uint8)
    tracker_instance = confidence_tracker.ConfidenceTracker(detector=None)
    with self.assertRaisesRegex(
        ValueError, "Either boxes_per_frame or detector must be provided."
    ):
      tracker_instance.track_in_video(video)

  def test_mismatched_boxes_per_frame_length_raises(self) -> None:
    video = np.zeros((3, 20, 20, 3), dtype=np.uint8)
    tracker_instance = confidence_tracker.ConfidenceTracker()
    with self.assertRaisesRegex(ValueError, "Length of boxes_per_frame"):
      tracker_instance.track_in_video(video, boxes_per_frame=[[]])

  def test_tube_ordering_applied(self) -> None:
    box = detector_module.BoundingBox(
        top_left=(0.0, 0.0), size=(10.0, 10.0), confidence=0.5
    )
    tracker_instance = confidence_tracker.ConfidenceTracker(
        tracking_tube_order=tracker.TrackingTubeOrder.LENGTH
    )
    video = np.zeros((1, 20, 20, 3), dtype=np.uint8)
    tubes = tracker_instance.track_in_video(video, boxes_per_frame=[[box]])
    self.assertLen(tubes, 1)

  def test_track_selects_highest_confidence_from_unsorted_boxes(self) -> None:
    low_box = detector_module.BoundingBox(
        top_left=(0.0, 0.0), size=(10.0, 10.0), confidence=0.2
    )
    high_box = detector_module.BoundingBox(
        top_left=(1.0, 1.0), size=(10.0, 10.0), confidence=0.95
    )
    mid_box = detector_module.BoundingBox(
        top_left=(2.0, 2.0), size=(10.0, 10.0), confidence=0.6
    )
    video = np.zeros((1, 20, 20, 3), dtype=np.uint8)
    tracker_instance = confidence_tracker.ConfidenceTracker()
    tubes = tracker_instance.track_in_video(
        video, boxes_per_frame=[[low_box, high_box, mid_box]]
    )
    self.assertLen(tubes, 1)
    self.assertEqual(tubes[0].boxes, [high_box])


if __name__ == "__main__":
  absltest.main()
