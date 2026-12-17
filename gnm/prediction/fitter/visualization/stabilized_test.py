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
from absl.testing import parameterized
from gnm.prediction.fitter import bounding_box
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter.visualization import stabilized
import jax.numpy as jnp
import numpy as np


class StabilizedVisualizerTest(parameterized.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.num_people = 1
    self.num_frames = 5
    self.num_views = 1
    self.src_height = 100
    self.src_width = 100
    # Image with a white square at [20:40, 20:40]
    image = np.zeros(
        (
            self.num_people,
            self.num_frames,
            self.num_views,
            self.src_height,
            self.src_width,
            3,
        ),
        dtype=np.uint8,
    )
    image[:, :, :, 20:40, 20:40, :] = 255
    self.collection_image = jnp.asarray(image)

    # Box around [20, 20, 40, 40]
    boxes_data = np.zeros(
        (self.num_people, self.num_frames, self.num_views, 4),
        dtype=np.float32,
    )
    boxes_data[:, :, :, :] = [20.0, 20.0, 40.0, 40.0]
    self.boxes = bounding_box.BoundingBox.create(boxes_data)

    self.collection = collection_module.Collection.create(
        image=self.collection_image,
        boxes=self.boxes,
    )

  def test_invalid_parameters_raise(self) -> None:
    with self.assertRaises(ValueError):
      stabilized.StabilizedVisualizer(roi_size=(0, 100))
    with self.assertRaises(ValueError):
      stabilized.StabilizedVisualizer(smoothing_factor=1.0)
    with self.assertRaises(ValueError):
      stabilized.StabilizedVisualizer(smoothing_factor=-0.1)
    with self.assertRaises(ValueError):
      stabilized.StabilizedVisualizer(min_width_ratio=-0.5)
    with self.assertRaises(ValueError):
      stabilized.StabilizedVisualizer(expansion_factor=-0.2)

  def test_stabilized_visualizer_output_shape(self) -> None:
    vis = stabilized.StabilizedVisualizer(
        roi_size=(64, 64),
        smoothing_factor=0.5,
    )
    output = vis.visualize(self.collection)
    self.assertEqual(
        output.shape,
        (self.num_people, self.num_frames, self.num_views, 64, 64, 3),
    )
    self.assertEqual(output.dtype, np.uint8)
    self.assertTrue(np.any(output > 0))

  def test_stabilized_visualizer_with_provided_canvas(self) -> None:
    vis = stabilized.StabilizedVisualizer(roi_size=(32, 32))
    canvas = np.full(
        (
            self.num_people,
            self.num_frames,
            self.num_views,
            self.src_height,
            self.src_width,
            3,
        ),
        128,
        dtype=np.uint8,
    )
    output = vis.visualize(self.collection, canvas=canvas)
    self.assertEqual(
        output.shape,
        (self.num_people, self.num_frames, self.num_views, 32, 32, 3),
    )
    self.assertTrue(np.all(output > 0))

  def test_stabilized_visualizer_invalid_track_leaves_zeros(self) -> None:
    boxes_data = np.zeros(
        (self.num_people, self.num_frames, self.num_views, 4),
        dtype=np.float32,
    )
    mask_data = np.zeros(
        (self.num_people, self.num_frames, self.num_views),
        dtype=bool,
    )
    empty_boxes = bounding_box.BoundingBox.create(boxes_data, mask=mask_data)
    coll = collection_module.Collection.create(
        image=self.collection_image,
        boxes=empty_boxes,
    )
    vis = stabilized.StabilizedVisualizer(roi_size=(32, 32))
    output = vis.visualize(coll)
    self.assertEqual(
        output.shape,
        (self.num_people, self.num_frames, self.num_views, 32, 32, 3),
    )
    np.testing.assert_array_equal(output, 0)

  def test_stabilized_visualizer_interpolation_over_missing_frames(
      self,
  ) -> None:
    boxes_data = np.zeros(
        (self.num_people, self.num_frames, self.num_views, 4),
        dtype=np.float32,
    )
    boxes_data[:, :, :, :] = [20.0, 20.0, 40.0, 40.0]
    mask_data = np.array([[[True], [False], [False], [True], [False]]])
    masked_boxes = bounding_box.BoundingBox.create(boxes_data, mask=mask_data)
    coll = collection_module.Collection.create(
        image=self.collection_image,
        boxes=masked_boxes,
    )
    vis = stabilized.StabilizedVisualizer(
        roi_size=(32, 32),
        smoothing_factor=0.0,
    )
    output = vis.visualize(coll)
    self.assertEqual(
        output.shape,
        (self.num_people, self.num_frames, self.num_views, 32, 32, 3),
    )
    for frame_index in range(self.num_frames):
      self.assertTrue(np.any(output[0, frame_index, 0] > 0))

  def test_stabilized_visualizer_without_mask(self) -> None:
    coll = collection_module.Collection.create(
        image=self.collection_image,
        boxes=self.boxes,
        mask=None,
    )
    vis = stabilized.StabilizedVisualizer(roi_size=(32, 32))
    output = vis.visualize(coll)
    self.assertEqual(
        output.shape,
        (self.num_people, self.num_frames, self.num_views, 32, 32, 3),
    )
    self.assertTrue(np.any(output > 0))


if __name__ == "__main__":
  absltest.main()
