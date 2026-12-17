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

from typing import cast

from absl.testing import absltest
from absl.testing import parameterized
from gnm.prediction.predictors.detectors import detector
from gnm.prediction.predictors.detectors import nms


class NmsTest(parameterized.TestCase):

  def test_empty_list(self) -> None:
    self.assertEqual(nms.nms([]), [])

  def test_disjoint_boxes(self) -> None:
    box1 = detector.BoundingBox(
        top_left=(0.0, 0.0), size=(10.0, 10.0), confidence=0.4
    )
    box2 = detector.BoundingBox(
        top_left=(50.0, 50.0), size=(10.0, 10.0), confidence=0.9
    )
    survivors = nms.nms([box1, box2], threshold=0.1)
    self.assertLen(survivors, 2)
    self.assertEqual(survivors[0], box2)
    self.assertEqual(survivors[1], box1)

  def test_heavily_overlapping_iou(self) -> None:
    high_confidence_box = detector.BoundingBox(
        top_left=(0.0, 0.0), size=(10.0, 10.0), confidence=0.95
    )
    low_confidence_box = detector.BoundingBox(
        top_left=(1.0, 1.0), size=(10.0, 10.0), confidence=0.5
    )
    survivors = nms.nms(
        [low_confidence_box, high_confidence_box], threshold=0.5
    )
    self.assertLen(survivors, 1)
    self.assertEqual(survivors[0], high_confidence_box)

  def test_contained_boxes_ios_small_low_confidence_suppressed(self) -> None:
    # Under IOS, a small low-confidence box inside a large high-confidence box
    # has box.ios(selected_box) == 1.0 >= threshold, so it gets suppressed.
    large_high_confidence_box = detector.BoundingBox(
        top_left=(0.0, 0.0), size=(50.0, 50.0), confidence=0.9
    )
    small_low_confidence_box = detector.BoundingBox(
        top_left=(10.0, 10.0), size=(10.0, 10.0), confidence=0.3
    )
    survivors = nms.nms(
        [small_low_confidence_box, large_high_confidence_box],
        threshold=0.1,
        metric=nms.NMSMetric.IOS,
    )
    self.assertLen(survivors, 1)
    self.assertEqual(survivors[0], large_high_confidence_box)

  def test_contained_boxes_ios_large_low_confidence_survives(self) -> None:
    # Under IOS, a large low-confidence box enclosing a small high-confidence
    # box has box.ios(selected_box) == 100 / 2500 = 0.04 < threshold (0.1), so
    # large_low_confidence_box survives.
    small_high_confidence_box = detector.BoundingBox(
        top_left=(10.0, 10.0), size=(10.0, 10.0), confidence=0.9
    )
    large_low_confidence_box = detector.BoundingBox(
        top_left=(0.0, 0.0), size=(50.0, 50.0), confidence=0.3
    )
    survivors = nms.nms(
        [large_low_confidence_box, small_high_confidence_box],
        threshold=0.1,
        metric=nms.NMSMetric.IOS,
    )
    self.assertLen(survivors, 2)
    self.assertEqual(survivors[0], small_high_confidence_box)
    self.assertEqual(survivors[1], large_low_confidence_box)

  def test_confidence_descending_ordering(self) -> None:
    boxes = [
        detector.BoundingBox(
            top_left=(0.0, 0.0), size=(5.0, 5.0), confidence=0.2
        ),
        detector.BoundingBox(
            top_left=(20.0, 20.0), size=(5.0, 5.0), confidence=0.8
        ),
        detector.BoundingBox(
            top_left=(40.0, 40.0), size=(5.0, 5.0), confidence=0.5
        ),
    ]
    survivors = nms.nms(boxes, threshold=0.5)
    self.assertLen(survivors, 3)
    self.assertEqual(
        [box.confidence for box in survivors],
        [0.8, 0.5, 0.2],
    )

  def test_invalid_metric_raises(self) -> None:
    box = detector.BoundingBox(
        top_left=(0.0, 0.0), size=(10.0, 10.0), confidence=0.5
    )
    with self.assertRaises(ValueError):
      nms.nms([box], metric=cast(nms.NMSMetric, "invalid"))


if __name__ == "__main__":
  absltest.main()
