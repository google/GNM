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
import io

from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
from gnm.prediction.predictors.detectors import detector
import numpy as np


@dataclasses.dataclass(frozen=True, kw_only=True)
class _FakeDetector(detector.Detector):

  def predict_from_image(
      self, image: detector.RGBImage
  ) -> list[detector.BoundingBox]:
    return [
        detector.BoundingBox(
            top_left=(0.0, 0.0),
            size=(float(image.shape[1]), float(image.shape[0])),
            confidence=1.0,
        )
    ]


class DetectorTest(parameterized.TestCase):

  def test_bounding_box_construction(self) -> None:
    box = detector.BoundingBox(
        top_left=(1.0, 2.0),
        size=(3.0, 4.0),
        confidence=0.75,
    )
    self.assertEqual(box.confidence, 0.75)
    np.testing.assert_allclose(box.top_left, [1.0, 2.0])
    np.testing.assert_allclose(box.size, [3.0, 4.0])
    self.assertEqual(box.left, 1.0)
    self.assertEqual(box.top, 2.0)
    self.assertEqual(box.right, 4.0)
    self.assertEqual(box.bottom, 6.0)

  def test_bounding_box_default_confidence(self) -> None:
    box = detector.BoundingBox(top_left=(0.0, 0.0), size=(10.0, 10.0))
    self.assertEqual(box.confidence, 0.0)

  def test_expand_preserves_confidence(self) -> None:
    box = detector.BoundingBox(
        top_left=(10.0, 20.0),
        size=(30.0, 40.0),
        confidence=0.85,
    )
    expanded = box.expand(0.1)
    self.assertIsInstance(expanded, detector.BoundingBox)
    self.assertEqual(expanded.confidence, 0.85)

  def test_set_aspect_ratio_preserves_confidence(self) -> None:
    box = detector.BoundingBox(
        top_left=(10.0, 20.0),
        size=(30.0, 40.0),
        confidence=0.85,
    )
    aspect_box = box.set_aspect_ratio(1.0)
    self.assertIsInstance(aspect_box, detector.BoundingBox)
    self.assertEqual(aspect_box.confidence, 0.85)

  def test_from_points(self) -> None:
    points = np.array([[1.0, 2.0], [5.0, 8.0], [3.0, 4.0]], dtype=np.float32)
    box = detector.BoundingBox.from_points(points, confidence=0.9)
    self.assertIsInstance(box, detector.BoundingBox)
    self.assertEqual(box.confidence, 0.9)
    np.testing.assert_allclose(box.top_left, [1.0, 2.0])
    np.testing.assert_allclose(box.size, [4.0, 6.0])

  def test_to_npz_and_from_npz_epath(self) -> None:
    box = detector.BoundingBox(
        top_left=(5.0, 10.0),
        size=(20.0, 30.0),
        confidence=0.95,
    )
    path = epath.Path(self.create_tempdir().full_path) / "box.npz"
    box.to_npz(path)
    loaded = detector.BoundingBox.from_npz(path)
    self.assertIsInstance(loaded, detector.BoundingBox)
    self.assertAlmostEqual(loaded.confidence, 0.95, places=6)
    np.testing.assert_allclose(loaded.top_left, [5.0, 10.0])
    np.testing.assert_allclose(loaded.size, [20.0, 30.0])

  def test_to_npz_and_from_npz_bytes_io(self) -> None:
    box = detector.BoundingBox(
        top_left=(2.0, 4.0),
        size=(10.0, 12.0),
        confidence=0.5,
    )
    stream = io.BytesIO()
    box.to_npz(stream)
    stream.seek(0)
    loaded = detector.BoundingBox.from_npz(stream)
    self.assertIsInstance(loaded, detector.BoundingBox)
    self.assertEqual(loaded.confidence, 0.5)
    np.testing.assert_allclose(loaded.top_left, [2.0, 4.0])
    np.testing.assert_allclose(loaded.size, [10.0, 12.0])

  def test_predict_from_image(self) -> None:
    fake_detector = _FakeDetector()
    image = np.zeros((10, 20, 3), dtype=np.uint8)
    boxes = fake_detector.predict_from_image(image)
    self.assertLen(boxes, 1)
    self.assertEqual(boxes[0].confidence, 1.0)
    np.testing.assert_allclose(boxes[0].size, [20.0, 10.0])

  def test_predict_from_images(self) -> None:
    for verbose in (False, True):
      with self.subTest(verbose=verbose):
        fake_detector = _FakeDetector(verbose=verbose)
        images = [
            np.zeros((10, 20, 3), dtype=np.uint8),
            np.zeros((15, 25, 3), dtype=np.uint8),
        ]
        results = fake_detector.predict_from_images(images)
        self.assertLen(results, 2)
        self.assertLen(results[0], 1)
        self.assertLen(results[1], 1)

  def test_predict_from_video(self) -> None:
    fake_detector = _FakeDetector()
    video = np.zeros((4, 12, 16, 3), dtype=np.uint8)
    results = fake_detector.predict_from_video(video)
    self.assertLen(results, 4)
    for frame_boxes in results:
      self.assertLen(frame_boxes, 1)


if __name__ == "__main__":
  absltest.main()
