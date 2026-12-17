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

from absl.testing import absltest
from gnm.prediction.fitter import bounding_box
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter.visualization import bounding_box as bbox_vis
import numpy as np


class BoundingBoxVisualizationTest(absltest.TestCase):

  def test_draw_single_box_basic(self) -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    box = np.array([10.0, 10.0, 50.0, 50.0], dtype=np.float32)
    result = bbox_vis.draw_single_box(image, box, color=(255, 0, 0), copy=True)
    self.assertEqual(result.shape, image.shape)
    self.assertEqual(result.dtype, np.uint8)
    self.assertGreater(np.sum(result), 0)
    self.assertEqual(np.sum(image), 0)

  def test_draw_single_box_nan_noop(self) -> None:
    image = np.zeros((50, 50, 3), dtype=np.uint8)
    box = np.array([10.0, np.nan, 30.0, 30.0], dtype=np.float32)
    result = bbox_vis.draw_single_box(image, box, color=(0, 255, 0))
    self.assertEqual(np.sum(result), 0)

  def test_draw_boxes_on_image_basic(self) -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    boxes = np.array([[10.0, 10.0, 50.0, 50.0]], dtype=np.float32)
    result = bbox_vis.draw_boxes_on_image(image, boxes)
    self.assertEqual(result.shape, image.shape)
    self.assertEqual(result.dtype, np.uint8)
    self.assertGreater(np.sum(result), 0)

  def test_draw_boxes_on_image_rounded_corners(self) -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    boxes = np.array([[10.0, 10.0, 60.0, 60.0]], dtype=np.float32)
    style = bbox_vis.BoxStyle(corner_radius=5)
    result = bbox_vis.draw_boxes_on_image(image, boxes, style=style)
    self.assertEqual(result.shape, image.shape)
    self.assertGreater(np.sum(result), 0)

  def test_draw_boxes_on_image_show_score(self) -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    boxes = np.array([[10.0, 10.0, 50.0, 50.0]], dtype=np.float32)
    conf = np.array([0.95], dtype=np.float32)
    style = bbox_vis.BoxStyle(show_score=True)
    result = bbox_vis.draw_boxes_on_image(
        image, boxes, confidences=conf, style=style
    )
    self.assertEqual(result.shape, image.shape)
    self.assertGreater(np.sum(result), 0)

  def test_bounding_box_visualizer_single_person(self) -> None:
    points = np.zeros((5, 2), dtype=np.float32)
    boxes = bounding_box.BoundingBox.create(
        np.array([10.0, 10.0, 50.0, 50.0], dtype=np.float32)
    )
    image = np.zeros((1, 1, 1, 80, 80, 3), dtype=np.uint8)
    collection = collection_module.Collection.from_single_image(
        points=points, boxes=boxes, image=image
    )
    visualizer = bbox_vis.BoundingBoxVisualizer()
    canvas = visualizer.visualize(collection)
    self.assertEqual(canvas.shape, (1, 1, 1, 80, 80, 3))
    self.assertGreater(np.sum(canvas), 0)

  def test_bounding_box_visualizer_multi_person(self) -> None:
    points = np.zeros((2, 5, 2), dtype=np.float32)
    boxes_raw = np.array(
        [[[10.0, 10.0, 40.0, 40.0]], [[40.0, 40.0, 70.0, 70.0]]],
        dtype=np.float32,
    )
    boxes = bounding_box.BoundingBox.create(boxes_raw)
    image = np.zeros((2, 1, 1, 80, 80, 3), dtype=np.uint8)
    collection = collection_module.Collection.from_multi_person_images(
        points=points, boxes=boxes, image=image
    )
    visualizer = bbox_vis.BoundingBoxVisualizer()
    canvas = visualizer.visualize(collection)
    self.assertEqual(canvas.shape, (2, 1, 1, 80, 80, 3))
    self.assertGreater(np.sum(canvas[0]), 0)
    self.assertGreater(np.sum(canvas[1]), 0)

  def test_bounding_box_visualizer_mask_filtering(self) -> None:
    points = np.zeros((2, 5, 2), dtype=np.float32)
    boxes_raw = np.array(
        [[[10.0, 10.0, 40.0, 40.0]], [[40.0, 40.0, 70.0, 70.0]]],
        dtype=np.float32,
    )
    boxes = bounding_box.BoundingBox.create(boxes_raw)
    image = np.zeros((2, 1, 1, 80, 80, 3), dtype=np.uint8)
    mask = np.array([[[True]], [[False]]], dtype=bool)
    collection = collection_module.Collection.from_multi_person_images(
        points=points, boxes=boxes, image=image, mask=mask
    )
    visualizer = bbox_vis.BoundingBoxVisualizer()
    canvas = visualizer.visualize(collection)
    self.assertEqual(canvas.shape, (2, 1, 1, 80, 80, 3))
    self.assertGreater(np.sum(canvas[0]), 0)
    self.assertEqual(np.sum(canvas[1]), 0)


if __name__ == "__main__":
  absltest.main()
