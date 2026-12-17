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
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter.visualization import canvas as canvas_module
import numpy as np


class CanvasTest(absltest.TestCase):

  def test_image_canvas_initializer_uint8(self) -> None:
    image = np.full((1, 1, 1, 32, 32, 3), 128, dtype=np.uint8)
    points = np.zeros((5, 2), dtype=np.float32)
    collection = collection_module.Collection.from_single_image(
        points=points, image=image
    )
    initializer = canvas_module.ImageCanvasInitializer()
    canvas = initializer.visualize(collection)
    self.assertEqual(canvas.shape, (1, 1, 1, 32, 32, 3))
    self.assertEqual(canvas.dtype, np.uint8)
    self.assertEqual(canvas[0, 0, 0, 0, 0, 0], 128)

  def test_image_canvas_initializer_non_uint8_raises(self) -> None:
    points = np.zeros((5, 2), dtype=np.float32)
    collection = collection_module.Collection.from_single_image(points=points)
    collection = collection.replace(
        image=np.full((1, 1, 1, 16, 16, 3), 0.5, dtype=np.float32)
    )
    initializer = canvas_module.ImageCanvasInitializer()
    with self.assertRaises(ValueError):
      initializer.visualize(collection)

  def test_image_canvas_initializer_per_person_broadcast(self) -> None:
    image = np.full((1, 1, 1, 16, 16, 3), 200, dtype=np.uint8)
    points = np.zeros((2, 5, 2), dtype=np.float32)
    collection = collection_module.Collection.from_multi_person_images(
        points=points, image=image
    )
    initializer = canvas_module.ImageCanvasInitializer(per_person=True)
    canvas = initializer.visualize(collection)
    self.assertEqual(canvas.shape, (2, 1, 1, 16, 16, 3))

  def test_constant_background_initializer_with_image_size(self) -> None:
    points = np.zeros((5, 2), dtype=np.float32)
    collection = collection_module.Collection.from_single_image(points=points)
    initializer = canvas_module.ConstantBackgroundInitializer(
        color=(255, 0, 0), image_size=(32, 24)
    )
    canvas = initializer.visualize(collection)
    self.assertEqual(canvas.shape, (1, 1, 1, 24, 32, 3))
    self.assertEqual(tuple(canvas[0, 0, 0, 0, 0]), (255, 0, 0))

  def test_constant_background_initializer_with_supplied_canvas(self) -> None:
    points = np.zeros((5, 2), dtype=np.float32)
    collection = collection_module.Collection.from_single_image(points=points)
    supplied = np.full((1, 1, 1, 10, 10, 3), 77, dtype=np.uint8)
    initializer = canvas_module.ConstantBackgroundInitializer(
        image_size=(20, 20)
    )
    canvas = initializer.visualize(collection, canvas=supplied)
    self.assertEqual(canvas.shape, (1, 1, 1, 10, 10, 3))
    self.assertEqual(canvas[0, 0, 0, 0, 0, 0], 77)

  def test_adjust_background_rescaling(self) -> None:
    image = np.full((1, 1, 1, 16, 16, 3), 0, dtype=np.uint8)
    image[:, :, :, :, :, :] = 0
    points = np.zeros((5, 2), dtype=np.float32)
    collection = collection_module.Collection.from_single_image(
        points=points, image=image
    )
    adjuster = canvas_module.AdjustBackground(
        min_intensity=0.2, max_intensity=0.8
    )
    canvas = adjuster.visualize(collection)
    expected_min = int(round(0.2 * 255.0))
    self.assertEqual(canvas[0, 0, 0, 0, 0, 0], expected_min)

  def test_adjust_background_supplied_canvas_rescaled(self) -> None:
    points = np.zeros((5, 2), dtype=np.float32)
    collection = collection_module.Collection.from_single_image(points=points)
    supplied = np.full((1, 1, 1, 10, 10, 3), 0, dtype=np.uint8)
    adjuster = canvas_module.AdjustBackground(
        min_intensity=0.2, max_intensity=0.8
    )
    canvas = adjuster.visualize(collection, canvas=supplied)
    self.assertEqual(canvas.shape, (1, 1, 1, 10, 10, 3))
    expected_min = int(round(0.2 * 255.0))
    self.assertEqual(canvas[0, 0, 0, 0, 0, 0], expected_min)

  def test_adjust_background_invalid_intensity_raises(self) -> None:
    with self.assertRaises(ValueError):
      canvas_module.AdjustBackground(min_intensity=0.9, max_intensity=0.5)


if __name__ == "__main__":
  absltest.main()
