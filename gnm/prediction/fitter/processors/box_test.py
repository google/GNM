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
from gnm.prediction.fitter import bounding_box
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter.processors import box as box_proc
from gnm.prediction.predictors.detectors import detector as detector_module
from gnm.prediction.predictors.trackers import tracker as tracker_module
import numpy as np


class BoxProcessorsTest(absltest.TestCase):

  def test_detector_tracker_without_detector_passes_none_boxes(self) -> None:
    box_f0 = _make_det_box(10.0, 20.0, 30.0, 40.0, 0.9)
    box_f1 = _make_det_box(12.0, 22.0, 30.0, 40.0, 0.8)
    tube = tracker_module.TrackTube(id=0, boxes=[box_f0, box_f1])
    fake_tracker = _FakeTracker(tubes=[tube])
    proc = box_proc.DetectorTrackerBoxProcessor(tracker=fake_tracker)

    images = np.zeros((1, 2, 1, 64, 64, 3), dtype=np.uint8)
    col = collection_module.Collection.create(image=images)
    params = param_module.FittingParameters.create()

    out_col, out_params = proc.process(col, params)

    self.assertIs(out_params, params)
    self.assertEqual(fake_tracker.recorded_boxes_per_frame, [None])
    assert isinstance(out_col.boxes, bounding_box.BoundingBox)
    self.assertEqual(out_col.boxes.batch_shape, (1, 2, 1))
    np.testing.assert_allclose(
        out_col.boxes.xyxy[0, 0, 0], [10.0, 20.0, 40.0, 60.0]
    )
    np.testing.assert_allclose(
        out_col.boxes.xyxy[0, 1, 0], [12.0, 22.0, 42.0, 62.0]
    )
    np.testing.assert_allclose(out_col.boxes.confidence[:, :, 0], [[0.9, 0.8]])
    np.testing.assert_array_equal(out_col.boxes.mask[:, :, 0], [[True, True]])

  def test_detector_tracker_filters_by_confidence_and_missing_frames(
      self,
  ) -> None:
    high_box = _make_det_box(5.0, 5.0, 20.0, 20.0, 0.85)
    low_box = _make_det_box(1.0, 1.0, 10.0, 10.0, 0.25)
    fake_detector = _FakeDetector(
        detections_by_frame=[[high_box, low_box], [high_box]]
    )
    tube_0 = tracker_module.TrackTube(id=0, boxes=[high_box, None])
    tube_1 = tracker_module.TrackTube(id=1, boxes=[low_box, high_box])
    fake_tracker = _FakeTracker(tubes=[tube_0, tube_1])
    proc = box_proc.DetectorTrackerBoxProcessor(
        tracker=fake_tracker,
        detector=fake_detector,
        confidence_threshold=0.5,
    )

    images = np.zeros((1, 2, 1, 32, 32, 3), dtype=np.uint8)
    col = collection_module.Collection.create(image=images)
    params = param_module.FittingParameters.create()

    out_col, _ = proc.process(col, params)

    recorded_boxes = fake_tracker.recorded_boxes_per_frame[0]
    self.assertIsNotNone(recorded_boxes)
    self.assertEqual(recorded_boxes, [[high_box], [high_box]])
    assert isinstance(out_col.boxes, bounding_box.BoundingBox)
    self.assertEqual(out_col.boxes.batch_shape, (1, 2, 1))
    np.testing.assert_array_equal(out_col.boxes.mask[:, :, 0], [[True, False]])
    np.testing.assert_allclose(out_col.boxes.confidence[:, :, 0], [[0.85, 0.0]])
    self.assertTrue(np.all(np.isnan(np.asarray(out_col.boxes.xyxy[0, 1, 0]))))

  def test_detector_tracker_multi_person_and_multi_view(self) -> None:
    box_p0 = _make_det_box(2.0, 4.0, 10.0, 12.0, 0.95)
    tube = tracker_module.TrackTube(id=0, boxes=[box_p0, box_p0])
    fake_detector = _FakeDetector(detections_by_frame=[[box_p0]])
    fake_tracker = _FakeTracker(tubes=[tube])
    proc = box_proc.DetectorTrackerBoxProcessor(
        tracker=fake_tracker, detector=fake_detector
    )

    uint8_images = np.full((2, 2, 2, 16, 16, 3), 128, dtype=np.uint8)
    col = collection_module.Collection.create(image=uint8_images)
    params = param_module.FittingParameters.create()

    out_col, _ = proc.process(col, params)

    self.assertLen(fake_detector.recorded_max_pixel, 8)
    self.assertLen(fake_tracker.recorded_boxes_per_frame, 4)
    assert isinstance(out_col.boxes, bounding_box.BoundingBox)
    self.assertEqual(out_col.boxes.batch_shape, (2, 2, 2))
    np.testing.assert_array_equal(
        out_col.boxes.mask, np.ones((2, 2, 2), dtype=bool)
    )

  def test_detector_tracker_missing_image_raises(self) -> None:
    fake_tracker = _FakeTracker(tubes=[])
    proc = box_proc.DetectorTrackerBoxProcessor(tracker=fake_tracker)
    params = param_module.FittingParameters.create()

    with self.assertRaises(ValueError):
      proc.process(collection_module.Collection.create(), params)

  def test_independent_image_box_processor_selects_top_detection(
      self,
  ) -> None:
    low_box = _make_det_box(1.0, 1.0, 5.0, 5.0, 0.2)
    mid_box = _make_det_box(10.0, 10.0, 10.0, 10.0, 0.6)
    high_box = _make_det_box(20.0, 20.0, 15.0, 15.0, 0.95)
    fake_detector = _FakeDetector(
        detections_by_frame=[[low_box, mid_box, high_box]]
    )
    proc = box_proc.IndependentImageBoxProcessor(
        detector=fake_detector,
        confidence_threshold=0.5,
    )

    col = collection_module.Collection.create(
        image=np.zeros((1, 1, 1, 32, 32, 3), dtype=np.uint8)
    )
    params = param_module.FittingParameters.create()
    out_col, _ = proc.process(col, params)

    assert isinstance(out_col.boxes, bounding_box.BoundingBox)
    self.assertEqual(out_col.boxes.batch_shape, (1, 1, 1))
    np.testing.assert_allclose(out_col.boxes.confidence[:, 0, 0], [0.95])
    np.testing.assert_allclose(
        out_col.boxes.xyxy[0, 0, 0], [20.0, 20.0, 35.0, 35.0]
    )

  def test_independent_image_box_processor_empty_and_multi_person(
      self,
  ) -> None:
    empty_detector = _FakeDetector(detections_by_frame=[[]])
    proc_empty = box_proc.IndependentImageBoxProcessor(detector=empty_detector)
    col_single = collection_module.Collection.create(
        image=np.zeros((1, 1, 1, 32, 32, 3), dtype=np.uint8)
    )
    params = param_module.FittingParameters.create()
    out_empty, _ = proc_empty.process(col_single, params)
    assert isinstance(out_empty.boxes, bounding_box.BoundingBox)
    self.assertEqual(out_empty.boxes.batch_shape, (1, 1, 1))
    np.testing.assert_array_equal(out_empty.boxes.mask, [[[False]]])
    self.assertTrue(np.all(np.isnan(np.asarray(out_empty.boxes.xyxy[0, 0, 0]))))

    box_a = _make_det_box(0.0, 0.0, 10.0, 10.0, 0.9)
    box_b = _make_det_box(10.0, 10.0, 10.0, 10.0, 0.4)
    multi_detector = _FakeDetector(detections_by_frame=[[box_a], [box_b]])
    proc_multi = box_proc.IndependentImageBoxProcessor(
        detector=multi_detector,
        confidence_threshold=0.5,
    )
    col_multi = collection_module.Collection.create(
        image=np.zeros((2, 2, 1, 32, 32, 3), dtype=np.uint8)
    )
    out_multi, _ = proc_multi.process(col_multi, params)
    assert isinstance(out_multi.boxes, bounding_box.BoundingBox)
    self.assertEqual(out_multi.boxes.batch_shape, (2, 2, 1))
    np.testing.assert_array_equal(
        out_multi.boxes.mask[:, :, 0], [[True, False], [False, False]]
    )
    np.testing.assert_allclose(
        out_multi.boxes.confidence[:, :, 0], [[0.9, 0.0], [0.0, 0.0]]
    )

  def test_constant_box_processor_create_and_validation(self) -> None:
    col = collection_module.Collection.create(
        image=np.zeros((1, 1, 1, 32, 32, 3), dtype=np.uint8)
    )
    params = param_module.FittingParameters.create()

    proc_1d = box_proc.ConstantBoxProcessor.create(
        np.array([1.0, 2.0, 11.0, 12.0], dtype=np.float32)
    )
    out_1d, out_params = proc_1d.process(col, params)
    self.assertIs(out_params, params)
    assert isinstance(out_1d.boxes, bounding_box.BoundingBox)
    self.assertEqual(out_1d.boxes.batch_shape, (1, 1, 1))
    np.testing.assert_allclose(
        out_1d.boxes.xyxy[0, 0, 0], [1.0, 2.0, 11.0, 12.0]
    )

    bb = bounding_box.BoundingBox.create(
        np.zeros((2, 3, 1, 4), dtype=np.float32)
    )
    proc_bb = box_proc.ConstantBoxProcessor.create(bb)
    out_bb, _ = proc_bb.process(col, params)
    self.assertIs(out_bb.boxes, bb)

    with self.assertRaises(ValueError):
      box_proc.ConstantBoxProcessor.create(np.zeros((1, 3), dtype=np.float32))
    with self.assertRaises(ValueError):
      box_proc.ConstantBoxProcessor.create(
          np.zeros((1, 1, 1, 1, 4), dtype=np.float32)
      )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _FakeDetector(detector_module.Detector):
  """Deterministic detector returning preconfigured per-frame boxes.

  Attributes:
    detections_by_frame: Per-frame sequence of detected bounding boxes.
    recorded_max_pixel: Recorded maximum pixel value for each evaluated image.
  """

  detections_by_frame: Sequence[Sequence[detector_module.BoundingBox]]
  recorded_max_pixel: list[int] = dataclasses.field(default_factory=list)

  def predict_from_image(
      self, image: detector_module.RGBImage
  ) -> Sequence[detector_module.BoundingBox]:
    self.recorded_max_pixel.append(int(np.max(image)))
    if not self.detections_by_frame:
      return ()
    index = min(
        len(self.recorded_max_pixel) - 1, len(self.detections_by_frame) - 1
    )
    return self.detections_by_frame[index]


@dataclasses.dataclass(frozen=True, kw_only=True)
class _FakeTracker(tracker_module.Tracker):
  """Deterministic tracker recording `boxes_per_frame` arguments.

  Attributes:
    tubes: Preconfigured tracked tubes returned by `track_in_video`.
    recorded_boxes_per_frame: Captured `boxes_per_frame` arguments per call.
  """

  tubes: Sequence[tracker_module.TrackTube]
  recorded_boxes_per_frame: list[
      Sequence[tracker_module.BoxSequence] | None
  ] = dataclasses.field(default_factory=list)

  def track_in_video(
      self,
      video: detector_module.RGBVideo,
      boxes_per_frame: Sequence[tracker_module.BoxSequence] | None = None,
  ) -> list[tracker_module.TrackTube]:
    del video
    self.recorded_boxes_per_frame.append(boxes_per_frame)
    return list(self.tubes)


def _make_det_box(
    left: float,
    top: float,
    width: float,
    height: float,
    confidence: float,
) -> detector_module.BoundingBox:
  return detector_module.BoundingBox(
      top_left=(left, top),
      size=(width, height),
      confidence=confidence,
  )


if __name__ == "__main__":
  absltest.main()
