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

import io
from typing import cast

from absl.testing import absltest
from absl.testing import parameterized
from gnm.prediction.predictors.detectors import detector as detector_module
from gnm.prediction.predictors.trackers import tracker
import numpy as np


class TrackerTest(parameterized.TestCase):

  def test_track_tube_properties(self) -> None:
    box0 = detector_module.BoundingBox(
        top_left=(10.0, 20.0), size=(30.0, 40.0), confidence=0.8
    )
    box2 = detector_module.BoundingBox(
        top_left=(5.0, 15.0), size=(25.0, 35.0), confidence=0.6
    )
    tube = tracker.TrackTube(id=42, boxes=[box0, None, box2])

    self.assertEqual(tube.id, 42)
    self.assertLen(tube, 3)
    self.assertAlmostEqual(tube.confidence, 0.7)

    expected_boxes_xyxy = np.array(
        [
            [10.0, 20.0, 40.0, 60.0],
            [0.0, 0.0, 0.0, 0.0],
            [5.0, 15.0, 30.0, 50.0],
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(tube.boxes_xyxy, expected_boxes_xyxy)

    expected_per_box_confidence = np.array([0.8, 0.0, 0.6], dtype=np.float32)
    np.testing.assert_allclose(
        tube.per_box_confidence, expected_per_box_confidence
    )

  def test_track_tube_empty_or_all_none_confidence(self) -> None:
    tube_empty = tracker.TrackTube(id=1, boxes=[])
    self.assertEqual(tube_empty.confidence, 0.0)
    self.assertEmpty(tube_empty)
    np.testing.assert_allclose(
        tube_empty.boxes_xyxy, np.zeros((0, 4), dtype=np.float32)
    )
    np.testing.assert_allclose(
        tube_empty.per_box_confidence, np.zeros((0,), dtype=np.float32)
    )

    tube_all_none = tracker.TrackTube(id=2, boxes=[None, None])
    self.assertEqual(tube_all_none.confidence, 0.0)
    self.assertLen(tube_all_none, 2)
    np.testing.assert_allclose(
        tube_all_none.boxes_xyxy, np.zeros((2, 4), dtype=np.float32)
    )
    np.testing.assert_allclose(
        tube_all_none.per_box_confidence, np.zeros((2,), dtype=np.float32)
    )

  def test_track_tube_npz_roundtrip(self) -> None:
    box0 = detector_module.BoundingBox(
        top_left=(1.0, 2.0), size=(3.0, 4.0), confidence=0.5
    )
    box1 = detector_module.BoundingBox(
        top_left=(5.0, 6.0), size=(7.0, 8.0), confidence=0.0
    )
    tube = tracker.TrackTube(id=7, boxes=[box0, None, box1])

    buffer = io.BytesIO()
    tube.to_npz(buffer)
    loaded_tube = tracker.TrackTube.from_npz(buffer.getvalue())

    self.assertEqual(loaded_tube.id, 7)
    self.assertLen(loaded_tube, 3)
    self.assertIsNotNone(loaded_tube.boxes[0])
    self.assertIsNone(loaded_tube.boxes[1])
    self.assertIsNotNone(loaded_tube.boxes[2])

    loaded_box0 = loaded_tube.boxes[0]
    self.assertIsNotNone(loaded_box0)
    np.testing.assert_allclose(loaded_box0.top_left, [1.0, 2.0])
    np.testing.assert_allclose(loaded_box0.size, [3.0, 4.0])
    self.assertEqual(loaded_box0.confidence, 0.5)

    # Verifies zero-confidence box preservation via is_valid flag.
    loaded_box1 = loaded_tube.boxes[2]
    self.assertIsNotNone(loaded_box1)
    np.testing.assert_allclose(loaded_box1.top_left, [5.0, 6.0])
    np.testing.assert_allclose(loaded_box1.size, [7.0, 8.0])
    self.assertEqual(loaded_box1.confidence, 0.0)

  def test_track_tube_from_legacy_npz_without_is_valid(self) -> None:
    legacy_data = {
        "boxes_xyxy": np.array(
            [[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32
        ),
        "per_box_confidence": np.array([0.9, 0.0], dtype=np.float32),
    }
    tube = tracker.TrackTube.from_npz(legacy_data)
    self.assertEqual(tube.id, 0)
    self.assertLen(tube, 2)
    self.assertIsNotNone(tube.boxes[0])
    self.assertIsNone(tube.boxes[1])

  def test_sort_track_tubes(self) -> None:
    box_low = detector_module.BoundingBox(
        top_left=(0.0, 0.0), size=(10.0, 10.0), confidence=0.2
    )
    box_high = detector_module.BoundingBox(
        top_left=(0.0, 0.0), size=(10.0, 10.0), confidence=0.9
    )
    tube_short_high = tracker.TrackTube(id=1, boxes=[box_high, None])
    tube_long_low = tracker.TrackTube(id=2, boxes=[box_low, box_low])

    tubes = [tube_short_high, tube_long_low]

    sorted_none = tracker.sort_track_tubes(
        tubes, tracker.TrackingTubeOrder.NONE
    )
    self.assertEqual([tube.id for tube in sorted_none], [1, 2])

    sorted_length = tracker.sort_track_tubes(
        tubes, tracker.TrackingTubeOrder.LENGTH
    )
    self.assertEqual([tube.id for tube in sorted_length], [2, 1])

    sorted_confidence = tracker.sort_track_tubes(
        tubes, tracker.TrackingTubeOrder.CONFIDENCE
    )
    self.assertEqual([tube.id for tube in sorted_confidence], [1, 2])

  def test_sort_track_tubes_unsupported_order_raises(self) -> None:
    with self.assertRaisesRegex(ValueError, "Unsupported TrackingTubeOrder"):
      invalid_order = cast(tracker.TrackingTubeOrder, "INVALID_ORDER")
      tracker.sort_track_tubes([], invalid_order)


if __name__ == "__main__":
  absltest.main()
