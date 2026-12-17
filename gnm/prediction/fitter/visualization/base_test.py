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
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.visualization import base
import numpy as np


@pytree.pytree_dataclass
class _FakeVisualizer(base.Visualizer):
  test_key: routing.Key[object] = routing.key("collection.image")

  def visualize(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters | None = None,
      *,
      canvas: base.CanvasArray | None = None,
  ) -> base.CanvasArray:
    if canvas is not None:
      return base.validate_canvas(canvas, collection)
    return np.zeros(
        (1, collection.num_frames, collection.num_views, 16, 16, 3),
        dtype=np.uint8,
    )


class BaseVisualizationTest(absltest.TestCase):

  def setUp(self) -> None:
    super().setUp()
    points = np.zeros((5, 2), dtype=np.float32)
    self.collection = collection_module.Collection.from_single_image(
        points=points
    )

  def test_validate_canvas_valid_shared(self) -> None:
    canvas = np.zeros((1, 1, 1, 32, 32, 3), dtype=np.uint8)
    validated = base.validate_canvas(canvas, self.collection)
    self.assertEqual(validated.shape, canvas.shape)
    self.assertEqual(validated.dtype, np.uint8)
    self.assertIsNot(validated, canvas)

  def test_validate_canvas_valid_per_person(self) -> None:
    multi_person_points = np.zeros((3, 5, 2), dtype=np.float32)
    col = collection_module.Collection.from_multi_person_images(
        points=multi_person_points
    )
    canvas = np.zeros((3, 1, 1, 32, 32, 3), dtype=np.uint8)
    validated = base.validate_canvas(canvas, col)
    self.assertEqual(validated.shape, (3, 1, 1, 32, 32, 3))

  def test_validate_canvas_invalid_dimensions(self) -> None:
    with self.assertRaises(ValueError):
      base.validate_canvas(
          np.zeros((1, 1, 32, 32, 3), dtype=np.uint8), self.collection
      )

    with self.assertRaises(ValueError):
      base.validate_canvas(
          np.zeros((1, 1, 1, 32, 32, 4), dtype=np.uint8), self.collection
      )

  def test_validate_canvas_invalid_dtype(self) -> None:
    with self.assertRaises(ValueError):
      base.validate_canvas(
          np.zeros((1, 1, 1, 32, 32, 3), dtype=np.float32), self.collection
      )

  def test_validate_canvas_mismatched_batch_dimensions(self) -> None:
    with self.assertRaises(ValueError):
      base.validate_canvas(
          np.zeros((2, 1, 1, 32, 32, 3), dtype=np.uint8), self.collection
      )

    with self.assertRaises(ValueError):
      base.validate_canvas(
          np.zeros((1, 2, 1, 32, 32, 3), dtype=np.uint8), self.collection
      )

    with self.assertRaises(ValueError):
      base.validate_canvas(
          np.zeros((1, 1, 2, 32, 32, 3), dtype=np.uint8), self.collection
      )

  def test_validate_key_root_valid(self) -> None:
    subpath = base.validate_key_root("collection.landmarks", "collection")
    self.assertEqual(subpath, "landmarks")

  def test_validate_key_root_invalid(self) -> None:
    with self.assertRaises(ValueError):
      base.validate_key_root("parameters.camera", "collection")

    with self.assertRaises(ValueError):
      base.validate_key_root("collection.", "collection")

  def test_validate_positive_size_valid_and_invalid(self) -> None:
    base.validate_positive_size((1, 2), "image_size")
    with self.assertRaises(ValueError):
      base.validate_positive_size((0, 2), "image_size")
    with self.assertRaises(ValueError):
      base.validate_positive_size((2, -1), "image_size")

  def test_validate_min_value_inclusive_and_exclusive(self) -> None:
    base.validate_min_value(0, 0, "radius", inclusive=True)
    with self.assertRaises(ValueError):
      base.validate_min_value(-1, 0, "radius", inclusive=True)
    with self.assertRaises(ValueError):
      base.validate_min_value(0, 0, "radius", inclusive=False)
    base.validate_min_value(0.1, 0.0, "radius", inclusive=False)

  def test_validate_range_bounds(self) -> None:
    base.validate_range(
        0.0, 0.0, 1.0, "alpha", include_min=True, include_max=True
    )
    base.validate_range(
        1.0, 0.0, 1.0, "alpha", include_min=True, include_max=True
    )
    with self.assertRaises(ValueError):
      base.validate_range(-0.1, 0.0, 1.0, "alpha")
    with self.assertRaises(ValueError):
      base.validate_range(0.0, 0.0, 1.0, "alpha", include_min=False)
    with self.assertRaises(ValueError):
      base.validate_range(1.0, 0.0, 1.0, "alpha", include_max=False)

  def test_resolve_key_from_collection_and_parameters(self) -> None:
    visualizer = _FakeVisualizer()
    resolved_lmk = visualizer.resolve("collection.landmarks", self.collection)
    self.assertIsNotNone(resolved_lmk)

    with self.assertRaises(ValueError):
      visualizer.resolve("landmarks", self.collection)

    resolved_missing = visualizer.resolve(
        "collection.nonexistent", self.collection, default="fallback"
    )
    self.assertEqual(resolved_missing, "fallback")

    resolved_missing_params = visualizer.resolve(
        "parameters.camera",
        self.collection,
        parameters=None,
        default="no_params",
    )
    self.assertEqual(resolved_missing_params, "no_params")

    resolved_missing_forward = visualizer.resolve(
        "forward_output.vertices",
        self.collection,
        forward_output=None,
        default="no_forward",
    )
    self.assertEqual(resolved_missing_forward, "no_forward")

  def test_resolve_canvas(self) -> None:
    visualizer = _FakeVisualizer()
    initialized = visualizer.resolve_canvas(
        self.collection, None, None, canvas_initializer=visualizer
    )
    self.assertEqual(initialized.shape, (1, 1, 1, 16, 16, 3))

    supplied = np.full((1, 1, 1, 8, 8, 3), 42, dtype=np.uint8)
    resolved = visualizer.resolve_canvas(
        self.collection, None, supplied, canvas_initializer=visualizer
    )
    self.assertEqual(resolved.shape, (1, 1, 1, 8, 8, 3))
    self.assertEqual(resolved[0, 0, 0, 0, 0, 0], 42)
    self.assertIsNot(resolved, supplied)

  def test_visualizer_subclass_visualize(self) -> None:
    visualizer = _FakeVisualizer()
    canvas = visualizer.visualize(self.collection)
    self.assertEqual(canvas.shape, (1, 1, 1, 16, 16, 3))


if __name__ == "__main__":
  absltest.main()
