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
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter.visualization import base
from gnm.prediction.fitter.visualization import composite
from gnm.prediction.fitter.visualization import stabilized
import immutabledict
import jax.numpy as jnp
import numpy as np


@pytree.pytree_dataclass
class FakeVisualizer(base.Visualizer):

  fill_value: int = pytree.field(default=0, pytree_node=False)

  def visualize(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters | None = None,
      *,
      canvas: base.CanvasArray | None = None,
  ) -> base.CanvasArray:
    del collection, parameters
    if canvas is not None:
      return np.full_like(canvas, self.fill_value)
    return np.full((1, 2, 1, 32, 32, 3), self.fill_value, dtype=np.uint8)


@pytree.pytree_dataclass
class SizedFakeVisualizer(base.Visualizer):

  height: int = pytree.field(default=32, pytree_node=False)
  width: int = pytree.field(default=32, pytree_node=False)
  fill_value: int = pytree.field(default=0, pytree_node=False)

  def visualize(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters | None = None,
      *,
      canvas: base.CanvasArray | None = None,
  ) -> base.CanvasArray:
    del collection, parameters, canvas
    return np.full(
        (1, 2, 1, self.height, self.width, 3),
        self.fill_value,
        dtype=np.uint8,
    )


class CompositeVisualizerTest(parameterized.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.collection = collection_module.Collection.create(
        image=jnp.zeros((1, 2, 1, 32, 32, 3), dtype=jnp.uint8)
    )

  def test_overlay_visualizer_empty_raises(self) -> None:
    with self.assertRaises(ValueError):
      composite.OverlayVisualizer(visualizers=())

  def test_overlay_visualizer_sequential_chain(self) -> None:
    vis1 = FakeVisualizer(fill_value=10)
    vis2 = FakeVisualizer(fill_value=20)
    overlay = composite.OverlayVisualizer(visualizers=(vis1, vis2))
    result = overlay.visualize(self.collection)
    self.assertEqual(result.shape, (1, 2, 1, 32, 32, 3))
    np.testing.assert_array_equal(result, 20)

  def test_overlay_visualizer_with_initial_canvas(self) -> None:
    vis1 = FakeVisualizer(fill_value=42)
    overlay = composite.OverlayVisualizer(visualizers=(vis1,))
    initial_canvas = np.zeros((1, 2, 1, 32, 32, 3), dtype=np.uint8)
    result = overlay.visualize(self.collection, canvas=initial_canvas)
    self.assertEqual(result.shape, (1, 2, 1, 32, 32, 3))
    np.testing.assert_array_equal(result, 42)

  def test_concat_visualizer_empty_raises(self) -> None:
    with self.assertRaises(ValueError):
      composite.ConcatVisualizer(visualizers=())

  def test_concat_visualizer_horizontal(self) -> None:
    vis1 = SizedFakeVisualizer(height=32, width=20, fill_value=1)
    vis2 = SizedFakeVisualizer(height=32, width=30, fill_value=2)
    concat = composite.ConcatVisualizer(
        visualizers=(vis1, vis2),
        direction=composite.ConcatDirection.HORIZONTAL,
    )
    result = concat.visualize(self.collection)
    self.assertEqual(result.shape, (1, 2, 1, 32, 50, 3))
    np.testing.assert_array_equal(result[..., :20, :], 1)
    np.testing.assert_array_equal(result[..., 20:, :], 2)

  def test_concat_visualizer_vertical(self) -> None:
    vis1 = SizedFakeVisualizer(height=16, width=32, fill_value=1)
    vis2 = SizedFakeVisualizer(height=24, width=32, fill_value=2)
    concat = composite.ConcatVisualizer(
        visualizers=(vis1, vis2),
        direction=composite.ConcatDirection.VERTICAL,
    )
    result = concat.visualize(self.collection)
    self.assertEqual(result.shape, (1, 2, 1, 40, 32, 3))
    np.testing.assert_array_equal(result[:, :, :, :16, :, :], 1)
    np.testing.assert_array_equal(result[:, :, :, 16:, :, :], 2)

  def test_concat_visualizer_incompatible_shapes_raises(self) -> None:
    vis1 = SizedFakeVisualizer(height=32, width=20)
    vis2 = SizedFakeVisualizer(height=40, width=30)
    concat = composite.ConcatVisualizer(
        visualizers=(vis1, vis2),
        direction=composite.ConcatDirection.HORIZONTAL,
    )
    with self.assertRaises(ValueError):
      concat.visualize(self.collection)

  def test_multi_visualizer_create_and_visualize(self) -> None:
    vis1 = FakeVisualizer(fill_value=1)
    vis2 = FakeVisualizer(fill_value=2)
    multi = composite.MultiVisualizer.create({
        "branch_a": vis1,
        "branch_b": vis2,
    })
    self.assertIsInstance(multi.visualizers, immutabledict.immutabledict)
    results = multi.visualize(self.collection)
    self.assertIn("branch_a", results)
    self.assertIn("branch_b", results)
    np.testing.assert_array_equal(results["branch_a"], 1)
    np.testing.assert_array_equal(results["branch_b"], 2)

  def test_multi_visualizer_empty_raises(self) -> None:
    with self.assertRaises(ValueError):
      composite.MultiVisualizer.create({})

  def test_multi_visualizer_nested_with_overrides(self) -> None:
    first_vis = FakeVisualizer(fill_value=10)
    second_vis = FakeVisualizer(fill_value=20)
    stabilized_child = FakeVisualizer(fill_value=30)
    multi = composite.MultiVisualizer.create({
        "strip": composite.ConcatVisualizer(
            visualizers=(first_vis, second_vis)
        ),
        "stabilized": stabilized.StabilizedVisualizer(
            visualizer=stabilized_child,
            roi_size=(16, 16),
        ),
    })
    overridden = multi.with_overrides({
        "visualizers.strip.visualizers.1.fill_value": 77,
        "visualizers.stabilized.visualizer.fill_value": 88,
    })

    boxes = bounding_box.BoundingBox.create(
        jnp.array([[[[4.0, 4.0, 20.0, 20.0]], [[6.0, 6.0, 22.0, 22.0]]]])
    )
    collection_with_boxes = self.collection.replace(boxes=boxes)
    results = overridden.visualize(collection_with_boxes)

    self.assertEqual(results["strip"].shape, (1, 2, 1, 32, 64, 3))
    np.testing.assert_array_equal(results["strip"][..., :32, :], 10)
    np.testing.assert_array_equal(results["strip"][..., 32:, :], 77)
    self.assertEqual(results["stabilized"].shape, (1, 2, 1, 16, 16, 3))
    np.testing.assert_array_equal(results["stabilized"], 88)


if __name__ == "__main__":
  absltest.main()
