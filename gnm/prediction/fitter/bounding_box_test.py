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
from gnm.prediction.fitter import bounding_box as bounding_box_module
import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np


class BoundingBoxTest(parameterized.TestCase):

  @parameterized.parameters("confidence", "mask")
  def test_create_broadcasts_frame_scalars_across_people(self, field) -> None:
    raw_boxes = jnp.broadcast_to(
        jnp.array([0.0, 0.0, 10.0, 10.0]), (2, 3, 1, 4)
    )
    values = jnp.array([[0.2], [0.0], [0.8]])
    if field == "mask":
      values = values > 0.0

    @jax.jit
    def create(boxes, scalars):
      return bounding_box_module.BoundingBox.create(boxes, **{field: scalars})

    box = create(raw_boxes, values)
    expected = jnp.broadcast_to(values, (2, 3, 1))
    np.testing.assert_array_equal(getattr(box, field), expected)
    np.testing.assert_array_equal(box.mask, expected > 0)
    np.testing.assert_array_equal(box.xyxy, raw_boxes)

  def test_from_points_broadcasts_frame_validity_across_people(self) -> None:
    points = jnp.broadcast_to(
        jnp.array([[1.0, 2.0], [3.0, 4.0]]), (2, 3, 1, 2, 2)
    )
    point_mask = jnp.array([[[True, True]], [[False, False]], [[True, False]]])

    @jax.jit
    def from_points(coordinates, valid):
      return bounding_box_module.BoundingBox.from_points(
          coordinates, mask=valid
      )

    box = from_points(points, point_mask)
    expected_boxes = jnp.array([
        [[1.0, 2.0, 3.0, 4.0]],
        [[0.0, 0.0, 0.0, 0.0]],
        [[1.0, 2.0, 1.0, 2.0]],
    ])
    np.testing.assert_array_equal(
        box.xyxy, jnp.broadcast_to(expected_boxes, (2, 3, 1, 4))
    )
    np.testing.assert_array_equal(
        box.mask,
        jnp.broadcast_to(jnp.array([[True], [False], [True]]), (2, 3, 1)),
    )

  def test_compact_scalar_layout_keeps_precedence_when_ambiguous(self) -> None:
    # Both (P, F) expansion and NumPy broadcasting fit here. Preserve the
    # existing interpretation as per-person values shared across frames.
    values = jnp.array([[0.2], [0.0], [0.8]])
    box = bounding_box_module.BoundingBox.create(
        jnp.zeros((3, 3, 1, 4)), confidence=values, mask=values > 0.0
    )
    expected = jnp.broadcast_to(values[..., jnp.newaxis], (3, 3, 1))
    np.testing.assert_array_equal(box.confidence, expected)
    np.testing.assert_array_equal(box.mask, expected > 0.0)

  @parameterized.parameters("confidence", "mask")
  def test_invalid_scalar_shape_is_still_rejected(self, field) -> None:
    values = jnp.ones(
        (4, 2), dtype=jnp.float32 if field == "confidence" else bool
    )
    with self.assertRaisesRegex(ValueError, f"BoundingBox {field} shape"):
      bounding_box_module.BoundingBox.create(
          jnp.zeros((2, 3, 1, 4)), **{field: values}
      )

  def test_create_from_1d(self) -> None:
    raw_box = jnp.array([10.0, 20.0, 110.0, 220.0], dtype=jnp.float32)
    box = bounding_box_module.BoundingBox.create(raw_box)

    self.assertEqual(box.xyxy.shape, (1, 1, 1, 4))
    self.assertEqual(box.boxes.shape, (1, 1, 1, 4))
    self.assertEqual(box.confidence.shape, (1, 1, 1))
    self.assertEqual(box.mask.shape, (1, 1, 1))
    self.assertEqual(box.num_people, 1)
    self.assertEqual(box.num_frames, 1)
    self.assertEqual(box.num_views, 1)
    self.assertEqual(box.batch_shape, (1, 1, 1))
    np.testing.assert_allclose(box.top_left, [[[[10.0, 20.0]]]])
    np.testing.assert_allclose(box.bottom_right, [[[[110.0, 220.0]]]])
    np.testing.assert_allclose(box.width, [[[100.0]]])
    np.testing.assert_allclose(box.height, [[[200.0]]])
    np.testing.assert_allclose(box.size, [[[[100.0, 200.0]]]])
    np.testing.assert_allclose(box.center, [[[[60.0, 120.0]]]])
    np.testing.assert_allclose(box.cx, [[[60.0]]])
    np.testing.assert_allclose(box.cy, [[[120.0]]])
    np.testing.assert_allclose(box.cxcywh, [[[[60.0, 120.0, 100.0, 200.0]]]])
    np.testing.assert_allclose(box.area, [[[20000.0]]])
    np.testing.assert_allclose(box.confidence, [[[1.0]]])
    self.assertTrue(bool(box.mask[0, 0, 0]))

  def test_create_with_confidence_and_mask(self) -> None:
    raw_boxes = jnp.zeros((2, 3, 4), dtype=jnp.float32)
    custom_confidence = jnp.full((2, 3), 0.8, dtype=jnp.float32)
    custom_mask = jnp.array([[True, False, True], [False, True, True]])

    box = bounding_box_module.BoundingBox.create(
        raw_boxes,
        confidence=custom_confidence,
        mask=custom_mask,
    )
    self.assertEqual(box.xyxy.shape, (2, 3, 1, 4))
    self.assertEqual(box.confidence.shape, (2, 3, 1))
    self.assertEqual(box.mask.shape, (2, 3, 1))
    np.testing.assert_allclose(box.confidence[..., 0], custom_confidence)
    np.testing.assert_array_equal(box.mask[..., 0], custom_mask)

  def test_default_mask_handles_nan_and_zero_confidence(self) -> None:
    boxes_data = jnp.array(
        [
            [10.0, 20.0, 30.0, 40.0],
            [jnp.nan, 20.0, 30.0, 40.0],
            [10.0, 20.0, 30.0, 40.0],
        ],
        dtype=jnp.float32,
    )
    conf = jnp.array([1.0, 1.0, 0.0], dtype=jnp.float32)
    box = bounding_box_module.BoundingBox.create(boxes_data, confidence=conf)

    self.assertTrue(bool(box.mask[0, 0, 0]))
    self.assertFalse(bool(box.mask[0, 1, 0]))
    self.assertFalse(bool(box.mask[0, 2, 0]))

  def test_create_from_2d_3d_and_4d(self) -> None:
    boxes_2d = jnp.zeros((5, 4), dtype=jnp.float32)
    box_2d = bounding_box_module.BoundingBox.create(boxes_2d)
    self.assertEqual(box_2d.xyxy.shape, (1, 5, 1, 4))
    self.assertEqual(box_2d.num_people, 1)
    self.assertEqual(box_2d.num_frames, 5)
    self.assertEqual(box_2d.num_views, 1)
    self.assertEqual(box_2d.batch_shape, (1, 5, 1))

    boxes_3d = jnp.zeros((3, 4, 4), dtype=jnp.float32)
    box_3d = bounding_box_module.BoundingBox.create(boxes_3d)
    self.assertEqual(box_3d.xyxy.shape, (3, 4, 1, 4))
    self.assertEqual(box_3d.num_people, 3)
    self.assertEqual(box_3d.num_frames, 4)
    self.assertEqual(box_3d.num_views, 1)
    self.assertEqual(box_3d.batch_shape, (3, 4, 1))

    boxes_4d = jnp.zeros((2, 3, 4, 4), dtype=jnp.float32)
    box_4d = bounding_box_module.BoundingBox.create(boxes_4d)
    self.assertEqual(box_4d.xyxy.shape, (2, 3, 4, 4))
    self.assertEqual(box_4d.num_people, 2)
    self.assertEqual(box_4d.num_frames, 3)
    self.assertEqual(box_4d.num_views, 4)
    self.assertEqual(box_4d.batch_shape, (2, 3, 4))

  def test_from_xywh(self) -> None:
    xywh = jnp.array([10.0, 20.0, 50.0, 80.0], dtype=jnp.float32)
    box = bounding_box_module.BoundingBox.from_xywh(xywh)
    np.testing.assert_allclose(box.top_left, [[[[10.0, 20.0]]]])
    np.testing.assert_allclose(box.bottom_right, [[[[60.0, 100.0]]]])
    np.testing.assert_allclose(box.width, [[[50.0]]])
    np.testing.assert_allclose(box.height, [[[80.0]]])

  def test_from_cxcywh(self) -> None:
    cxcywh = jnp.array([50.0, 50.0, 40.0, 60.0], dtype=jnp.float32)
    box = bounding_box_module.BoundingBox.from_cxcywh(cxcywh)
    np.testing.assert_allclose(box.top_left, [[[[30.0, 20.0]]]])
    np.testing.assert_allclose(box.bottom_right, [[[[70.0, 80.0]]]])
    np.testing.assert_allclose(box.center, [[[[50.0, 50.0]]]])

  def test_from_points(self) -> None:
    points = jnp.array(
        [
            [10.0, 20.0],
            [50.0, 80.0],
            [30.0, 40.0],
        ],
        dtype=jnp.float32,
    )
    box = bounding_box_module.BoundingBox.from_points(points)
    np.testing.assert_allclose(box.top_left, [[[[10.0, 20.0]]]])
    np.testing.assert_allclose(box.bottom_right, [[[[50.0, 80.0]]]])
    self.assertTrue(bool(box.mask[0, 0, 0]))

  def test_from_points_with_expansion(self) -> None:
    points = jnp.array(
        [
            [10.0, 20.0],
            [50.0, 80.0],
        ],
        dtype=jnp.float32,
    )
    box = bounding_box_module.BoundingBox.from_points(
        points, expansion_factor=0.5
    )
    np.testing.assert_allclose(box.top_left, [[[[0.0, 5.0]]]])
    np.testing.assert_allclose(box.bottom_right, [[[[60.0, 95.0]]]])

  def test_from_points_with_mask(self) -> None:
    points = jnp.array(
        [
            [0.0, 0.0],  # masked out
            [10.0, 20.0],
            [50.0, 80.0],
        ],
        dtype=jnp.float32,
    )
    mask = jnp.array([False, True, True], dtype=jnp.bool_)
    box = bounding_box_module.BoundingBox.from_points(points, mask=mask)
    np.testing.assert_allclose(box.top_left, [[[[10.0, 20.0]]]])
    np.testing.assert_allclose(box.bottom_right, [[[[50.0, 80.0]]]])
    self.assertTrue(bool(box.mask[0, 0, 0]))

  def test_from_points_ignore_nans(self) -> None:
    points = jnp.array(
        [
            [jnp.nan, jnp.nan],
            [10.0, 20.0],
            [50.0, 80.0],
        ],
        dtype=jnp.float32,
    )
    box = bounding_box_module.BoundingBox.from_points(points, ignore_nans=True)
    np.testing.assert_allclose(box.top_left, [[[[10.0, 20.0]]]])
    np.testing.assert_allclose(box.bottom_right, [[[[50.0, 80.0]]]])

  def test_pytree_and_jit(self) -> None:
    raw_box = jnp.array([10.0, 20.0, 30.0, 40.0], dtype=jnp.float32)
    box = bounding_box_module.BoundingBox.create(raw_box)

    scaled_box = jax.tree.map(lambda leaf: leaf * 2.0, box)
    np.testing.assert_allclose(
        scaled_box.xyxy,
        np.array([[[[20.0, 40.0, 60.0, 80.0]]]], dtype=np.float32),
    )

    @jax.jit
    def jitted_center(
        box_node: bounding_box_module.BoundingBox,
    ) -> jt.Float[jt.Array, "... 2"]:
      return box_node.center

    center_val = jitted_center(box)
    np.testing.assert_allclose(center_val, box.center)

  def test_rank_preserving_getitem_slicing(self) -> None:
    raw_boxes = jnp.arange(2 * 3 * 4 * 4, dtype=jnp.float32).reshape(
        (2, 3, 4, 4)
    )
    conf = jnp.ones((2, 3, 4), dtype=jnp.float32)
    valid_mask = jnp.ones((2, 3, 4), dtype=jnp.bool_)
    box = bounding_box_module.BoundingBox.create(
        raw_boxes, confidence=conf, mask=valid_mask
    )

    sliced = box[0, 1, 2]
    self.assertEqual(sliced.xyxy.shape, (1, 1, 1, 4))
    self.assertEqual(sliced.confidence.shape, (1, 1, 1))
    self.assertEqual(sliced.mask.shape, (1, 1, 1))
    self.assertEqual(sliced.batch_shape, (1, 1, 1))
    np.testing.assert_allclose(sliced.xyxy[0, 0, 0], raw_boxes[0, 1, 2])

    sliced_range = box[:1, 1:3, :2]
    self.assertEqual(sliced_range.xyxy.shape, (1, 2, 2, 4))
    self.assertEqual(sliced_range.confidence.shape, (1, 2, 2))
    self.assertEqual(sliced_range.mask.shape, (1, 2, 2))
    self.assertEqual(sliced_range.batch_shape, (1, 2, 2))

  def test_invalid_shapes_raise(self) -> None:
    with self.assertRaises(ValueError):
      bounding_box_module.BoundingBox.create(jnp.zeros((3,), dtype=jnp.float32))

    with self.assertRaises(ValueError):
      bounding_box_module.BoundingBox.create(
          jnp.zeros((1, 2, 3, 2, 4), dtype=jnp.float32)
      )

    with self.assertRaises(ValueError):
      bounding_box_module.BoundingBox.from_points(
          jnp.zeros((10, 3), dtype=jnp.float32)
      )

    with self.assertRaises(ValueError):
      bounding_box_module.BoundingBox.create(jnp.array(1.0, dtype=jnp.float32))

    with self.assertRaises(ValueError):
      bounding_box_module.BoundingBox.from_xywh(
          jnp.array(1.0, dtype=jnp.float32)
      )

    with self.assertRaises(ValueError):
      bounding_box_module.BoundingBox.from_cxcywh(
          jnp.array(1.0, dtype=jnp.float32)
      )

    with self.assertRaises(ValueError):
      bounding_box_module.BoundingBox.from_points(
          jnp.zeros((2,), dtype=jnp.float32)
      )

    with self.assertRaises(ValueError):
      bounding_box_module.BoundingBox.from_points(
          jnp.zeros((1, 0, 2), dtype=jnp.float32)
      )

  def test_from_points_nan_without_ignore_and_nonpositive_confidence(
      self,
  ) -> None:
    points_with_nan = jnp.array(
        [[jnp.nan, 0.0], [10.0, 20.0]], dtype=jnp.float32
    )
    box_nan = bounding_box_module.BoundingBox.from_points(
        points_with_nan, ignore_nans=False
    )
    self.assertFalse(bool(box_nan.mask[0, 0, 0]))

    valid_points = jnp.array([[10.0, 20.0], [30.0, 40.0]], dtype=jnp.float32)
    box_zero_conf = bounding_box_module.BoundingBox.from_points(
        valid_points, confidence=0.0
    )
    self.assertFalse(bool(box_zero_conf.mask[0, 0, 0]))

    box_neg_conf = bounding_box_module.BoundingBox.from_points(
        valid_points, confidence=-0.5
    )
    self.assertFalse(bool(box_neg_conf.mask[0, 0, 0]))


if __name__ == "__main__":
  absltest.main()
