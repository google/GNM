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

from absl.testing import absltest
from absl.testing import parameterized
import cv2
from gnm.prediction.predictors.core import rectangle
import numpy as np


@dataclasses.dataclass(frozen=True, kw_only=True)
class _SubRectangle(rectangle.Rectangle):
  confidence: float = 0.9


class RectangleTest(parameterized.TestCase):

  def test_create_rectangle(self):
    """Check we can create Rectangles with different types of input."""
    rectangle.Rectangle(top_left=(0, 1), size=(2, 3))
    rectangle.Rectangle(top_left=[0, 1], size=[2, 3])
    rectangle.Rectangle(top_left=np.zeros(2), size=np.ones(2))

  def test_bad_input(self):
    """Check we raise an error for some bad input."""
    with self.assertRaises(ValueError):
      rectangle.Rectangle(top_left=(1, 2, 3), size=(4,))

  def test_basic(self):
    """Tests some basic properties of the rectangle work as expected."""
    rect = rectangle.Rectangle(top_left=(0, 1), size=(2, 3))
    self.assertEqual(rect.top, 1)
    self.assertEqual(rect.left, 0)
    self.assertEqual(rect.bottom, 4)
    self.assertEqual(rect.right, 2)
    np.testing.assert_array_equal(rect.top_right, [2, 1])
    np.testing.assert_array_equal(rect.bottom_right, [2, 4])
    np.testing.assert_array_equal(rect.center, [1, 2.5])

  def test_from_points(self):
    """Tests we can create a rectangle that bounds some points."""
    top_left = np.array([1, 2])
    size = np.array([3, 4])
    points = top_left + np.random.uniform(0, 1, size=(100_000, 2)) * size
    rect = rectangle.Rectangle.from_points(points)
    np.testing.assert_almost_equal(rect.top_left, top_left, decimal=3)
    np.testing.assert_almost_equal(rect.size, size, decimal=3)

  def test_from_image(self):
    """Tests we can create a rectangle that bounds an image."""
    height, width = 1920, 1080
    image = np.zeros((height, width, 3), dtype=np.uint8)
    rect = rectangle.Rectangle.from_image(image)
    np.testing.assert_array_equal(rect.top_left, [0, 0])
    np.testing.assert_array_equal(rect.size, [width, height])

  def test_expand(self):
    """Tests we can expand a rectangle, and its center doesn't move."""
    rect = rectangle.Rectangle(top_left=(0.0, 0.0), size=[1.0, 2.0])
    original_center = rect.center.copy()
    rect = rect.expand(1.0)  # Double the Rectangle's size.
    np.testing.assert_array_equal(rect.size, [2, 4])
    np.testing.assert_array_equal(rect.center, original_center)

  def test_add(self):
    """Tests we can add two rectangles."""
    rect_1 = rectangle.Rectangle(top_left=(1.0, 2.0), size=[3.0, 4.0])
    rect_2 = rectangle.Rectangle(top_left=(5.0, 6.0), size=[7.0, 8.0])
    rect_sum = rect_1 + rect_2
    np.testing.assert_array_equal(rect_sum.top_left, [6.0, 8.0])
    np.testing.assert_array_equal(rect_sum.size, [10.0, 12.0])

  def test_mul(self):
    """Tests we can multiply a rectangle by a scalar."""
    rect = rectangle.Rectangle(top_left=(1.0, 2.0), size=[3.0, 4.0])
    rect_scaled = rect * 2.0
    np.testing.assert_array_equal(rect_scaled.top_left, [2.0, 4.0])
    np.testing.assert_array_equal(rect_scaled.size, [6.0, 8.0])

  @parameterized.parameters(
      (0.5, [0, -0.5], [1.0, 2.0]),
      (2.0, [-0.5, 0], [2.0, 1.0]),
  )
  def test_set_aspect_ratio(
      self, ratio: float, top_left: list[float], size: list[float]
  ):
    """Tests changing the aspect ratio of the default 1x1 Rectangle."""
    rect = rectangle.Rectangle().set_aspect_ratio(ratio)
    np.testing.assert_array_equal(rect.top_left, top_left)
    np.testing.assert_array_equal(rect.size, size)
    self.assertEqual(rect.width / rect.height, ratio)

  @parameterized.parameters(
      (2.0, [0, -0.5], [1.0, 2.0]),
      (2.0, [-0.5, 0], [2.0, 1.0]),
  )
  def test_area(self, area: float, top_left: list[float], size: list[float]):
    """Tests changing the aspect ratio of the default 1x1 Rectangle."""
    rect = rectangle.Rectangle(
        top_left=top_left,
        size=size,
    )
    np.testing.assert_array_equal(rect.top_left, top_left)
    np.testing.assert_array_equal(rect.size, size)
    self.assertEqual(rect.area, area)

  @parameterized.named_parameters(
      (
          "identical_rectangles",
          rectangle.Rectangle(top_left=(0, 0), size=(1, 1)),
          rectangle.Rectangle(top_left=(0, 0), size=(1, 1)),
          rectangle.Rectangle(top_left=(0, 0), size=(1, 1)),
      ),
      (
          "non_overlapping_rectangles",
          rectangle.Rectangle(top_left=(0, 0), size=(1, 1)),
          rectangle.Rectangle(top_left=(2, 2), size=(1, 1)),
          rectangle.Rectangle(top_left=(2, 2), size=(0, 0)),
      ),
      (
          "partially_overlapping_rectangles",
          rectangle.Rectangle(top_left=(0, 0), size=(2, 2)),
          rectangle.Rectangle(top_left=(1, 1), size=(2, 2)),
          rectangle.Rectangle(top_left=(1, 1), size=(1, 1)),
      ),
      (
          "one_rectangle_fully_contained_in_another",
          rectangle.Rectangle(top_left=(0, 0), size=(3, 3)),
          rectangle.Rectangle(top_left=(1, 1), size=(1, 1)),
          rectangle.Rectangle(top_left=(1, 1), size=(1, 1)),
      ),
  )
  def test_intersection(
      self,
      rect_1: rectangle.Rectangle,
      rect_2: rectangle.Rectangle,
      expected_intersection: rectangle.Rectangle,
  ):
    """Tests the intersection calculation between two rectangles."""
    intersection_rect1_rect2 = rect_1.intersection(rect_2)
    intersection_rect2_rect1 = rect_2.intersection(rect_1)

    with self.subTest("Intersection is correct"):
      np.testing.assert_array_equal(
          intersection_rect1_rect2.top_left, expected_intersection.top_left
      )
      np.testing.assert_array_equal(
          intersection_rect1_rect2.size, expected_intersection.size
      )

    with self.subTest("Intersection is symmetric"):
      np.testing.assert_array_equal(
          intersection_rect2_rect1.top_left, expected_intersection.top_left
      )
      np.testing.assert_array_equal(
          intersection_rect2_rect1.size, expected_intersection.size
      )

  @parameterized.named_parameters(
      (
          "identical_rectangles",
          rectangle.Rectangle(top_left=(0, 0), size=(1, 1)),
          rectangle.Rectangle(top_left=(0, 0), size=(1, 1)),
          1.0,
      ),
      (
          "non_overlapping_rectangles",
          rectangle.Rectangle(top_left=(0, 0), size=(1, 1)),
          rectangle.Rectangle(top_left=(2, 2), size=(1, 1)),
          0.0,
      ),
      (
          "partially_overlapping_rectangles",
          rectangle.Rectangle(top_left=(0, 0), size=(2, 2)),
          rectangle.Rectangle(top_left=(1, 1), size=(2, 2)),
          1.0 / 7.0,
      ),
      (
          "one_rectangle_fully_contained_in_another",
          rectangle.Rectangle(top_left=(0, 0), size=(3, 3)),
          rectangle.Rectangle(top_left=(1, 1), size=(1, 1)),
          1.0 / 9.0,
      ),
      (
          "both_empty_zero_area_rectangles",
          rectangle.Rectangle(top_left=(0, 0), size=(0, 0)),
          rectangle.Rectangle(top_left=(0, 0), size=(0, 0)),
          0.0,
      ),
      (
          "one_empty_rectangle",
          rectangle.Rectangle(top_left=(0, 0), size=(0, 2)),
          rectangle.Rectangle(top_left=(0, 0), size=(2, 2)),
          0.0,
      ),
      (
          "negative_size_empty_rectangle",
          rectangle.Rectangle(top_left=(0, 0), size=(-1, -2)),
          rectangle.Rectangle(top_left=(0, 0), size=(2, 2)),
          0.0,
      ),
  )
  def test_iou(
      self,
      rect_1: rectangle.Rectangle,
      rect_2: rectangle.Rectangle,
      expected_iou: float,
  ):
    """Tests the intersection-over-union calculation between two rectangles."""
    iou_rect1_rect2 = rect_1.iou(rect_2)
    iou_rect2_rect1 = rect_2.iou(rect_1)
    self.assertAlmostEqual(iou_rect1_rect2, expected_iou, places=5)
    # Test that the IoU calculation is symmetric.
    self.assertAlmostEqual(iou_rect1_rect2, iou_rect2_rect1, places=5)

  def test_contains(self):
    """Tests the contains method."""
    rect = rectangle.Rectangle(size=(2, 2))
    points = np.array([
        [0, 0],  # Top-left corner
        [2, 2],  # Bottom-right corner
        [1, 1],  # Inside
        [-1, 1],  # Outside
        [1, -1],  # Outside
        [3, 1],  # Outside
        [1, 3],  # Outside
    ])
    expected = np.array([True, True, True, False, False, False, False])
    actual = rect.contains(points)
    np.testing.assert_array_equal(actual, expected)

  def test_affine_transform(self):
    """Tests our implementation of get_affine_transform matches OpenCV."""

    np.random.seed(0)

    def random_2d():
      return np.random.uniform(-100, 100, size=2)

    rect_1 = rectangle.Rectangle(top_left=random_2d(), size=random_2d())
    rect_2 = rectangle.Rectangle(top_left=random_2d(), size=random_2d())

    source_points = np.array(
        [rect_1.top_left, rect_1.top_right, rect_1.bottom_right],
        dtype=np.float32,
    )
    destination_points = np.array(
        [rect_2.top_left, rect_2.top_right, rect_2.bottom_right],
        dtype=np.float32,
    )
    expected = cv2.getAffineTransform(source_points, destination_points)

    actual = rect_1.get_affine_transform_to(rect_2)

    np.testing.assert_allclose(actual, expected, atol=1e-4)

  def test_clip_to_image(self) -> None:
    rect_in = rectangle.Rectangle(top_left=(10.0, 10.0), size=(20.0, 20.0))
    clipped_in = rect_in.clip_to_image(100.0, 100.0)
    np.testing.assert_array_equal(clipped_in.top_left, [10.0, 10.0])
    np.testing.assert_array_equal(clipped_in.size, [20.0, 20.0])

    rect_partial = rectangle.Rectangle(
        top_left=(-10.0, -5.0), size=(50.0, 40.0)
    )
    clipped_partial = rect_partial.clip_to_image(30.0, 20.0)
    np.testing.assert_array_equal(clipped_partial.top_left, [0.0, 0.0])
    np.testing.assert_array_equal(clipped_partial.size, [30.0, 20.0])

    rect_out_right = rectangle.Rectangle(
        top_left=(150.0, 150.0), size=(20.0, 20.0)
    )
    clipped_out = rect_out_right.clip_to_image(100.0, 100.0)
    self.assertTrue(clipped_out.is_empty)

    rect_out_left = rectangle.Rectangle(
        top_left=(-50.0, -50.0), size=(20.0, 20.0)
    )
    clipped_out_left = rect_out_left.clip_to_image(100.0, 100.0)
    self.assertTrue(clipped_out_left.is_empty)

  def test_xyxy(self) -> None:
    source_rectangle = rectangle.Rectangle(top_left=(1.0, 2.0), size=(3.0, 4.0))
    np.testing.assert_array_equal(source_rectangle.xyxy, [1.0, 2.0, 4.0, 6.0])
    self.assertEqual(source_rectangle.xyxy.dtype, np.float32)

  @parameterized.named_parameters(
      (
          "identical_rectangles",
          rectangle.Rectangle(top_left=(0, 0), size=(2, 2)),
          rectangle.Rectangle(top_left=(0, 0), size=(2, 2)),
          1.0,
      ),
      (
          "non_overlapping_rectangles",
          rectangle.Rectangle(top_left=(0, 0), size=(2, 2)),
          rectangle.Rectangle(top_left=(5, 5), size=(2, 2)),
          0.0,
      ),
      (
          "empty_self_rectangle",
          rectangle.Rectangle(top_left=(0, 0), size=(0, 2)),
          rectangle.Rectangle(top_left=(0, 0), size=(2, 2)),
          0.0,
      ),
      (
          "negative_width_empty_self_rectangle",
          rectangle.Rectangle(top_left=(0, 0), size=(-1, 2)),
          rectangle.Rectangle(top_left=(0, 0), size=(2, 2)),
          0.0,
      ),
      (
          "negative_width_and_height_empty_self_rectangle",
          rectangle.Rectangle(top_left=(0, 0), size=(-1, -2)),
          rectangle.Rectangle(top_left=(0, 0), size=(2, 2)),
          0.0,
      ),
      (
          "asymmetric_contained_small_in_large",
          rectangle.Rectangle(top_left=(0, 0), size=(1, 1)),
          rectangle.Rectangle(top_left=(0, 0), size=(2, 2)),
          1.0,
      ),
      (
          "asymmetric_contained_large_in_small",
          rectangle.Rectangle(top_left=(0, 0), size=(2, 2)),
          rectangle.Rectangle(top_left=(0, 0), size=(1, 1)),
          0.25,
      ),
  )
  def test_ios(
      self,
      rectangle_1: rectangle.Rectangle,
      rectangle_2: rectangle.Rectangle,
      expected_ios: float,
  ) -> None:
    self.assertAlmostEqual(rectangle_1.ios(rectangle_2), expected_ios, places=5)

  def test_subclass_attribute_preservation(self) -> None:
    sub_rectangle = _SubRectangle(
        top_left=(2.0, 4.0), size=(10.0, 20.0), confidence=0.85
    )
    other_rectangle = _SubRectangle(
        top_left=(5.0, 10.0), size=(10.0, 20.0), confidence=0.5
    )

    expanded = sub_rectangle.expand(0.5)
    self.assertIsInstance(expanded, _SubRectangle)
    self.assertEqual(expanded.confidence, 0.85)

    aspect = sub_rectangle.set_aspect_ratio(2.0)
    self.assertIsInstance(aspect, _SubRectangle)
    self.assertEqual(aspect.confidence, 0.85)

    intersected = sub_rectangle.intersection(other_rectangle)
    self.assertIsInstance(intersected, _SubRectangle)
    self.assertEqual(intersected.confidence, 0.85)

    clipped = sub_rectangle.clip_to_image(50.0, 50.0)
    self.assertIsInstance(clipped, _SubRectangle)
    self.assertEqual(clipped.confidence, 0.85)

    added = sub_rectangle + other_rectangle
    self.assertIsInstance(added, _SubRectangle)
    self.assertEqual(added.confidence, 0.85)

    multiplied = sub_rectangle * 2.0
    self.assertIsInstance(multiplied, _SubRectangle)
    self.assertEqual(multiplied.confidence, 0.85)


if __name__ == "__main__":
  absltest.main()
