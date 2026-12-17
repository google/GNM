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
from gnm.prediction.fitter import bounding_box as bounding_box_module
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import correspondences as correspondences_module
from gnm.prediction.fitter import landmarks as landmarks_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import sampling as sampling_module
import jax
import jax.numpy as jnp
import numpy as np


class CollectionTest(absltest.TestCase):

  def test_from_single_image_from_raw_arrays(self) -> None:
    raw_points = jnp.zeros((68, 2), dtype=jnp.float32)
    raw_weights = jnp.ones((68,), dtype=jnp.float32)

    collection = collection_module.Collection.from_single_image(
        points=raw_points,
        weights=raw_weights,
    )

    self.assertEqual(collection.num_people, 1)
    self.assertEqual(collection.num_frames, 1)
    self.assertEqual(collection.num_views, 1)
    self.assertEqual(collection.num_landmarks, 68)
    self.assertEqual(collection.batch_shape, (1, 1, 1))
    self.assertEqual(collection.points.shape, (1, 1, 1, 68, 2))
    self.assertEqual(collection.weights.shape, (1, 1, 1, 68))
    self.assertIs(collection.image, pending.PENDING)
    self.assertIs(collection.boxes, pending.PENDING)
    self.assertIsNone(collection.mask)
    self.assertIsNone(collection.image_size)

  def test_from_single_image_with_image_boxes_and_mask(self) -> None:
    raw_points = jnp.zeros((68, 2), dtype=jnp.float32)
    raw_image = jnp.zeros((1, 1, 1, 256, 128, 3), dtype=jnp.uint8)
    boxes = bounding_box_module.BoundingBox.create(
        jnp.array([10.0, 20.0, 100.0, 120.0], dtype=jnp.float32)
    )
    raw_mask = jnp.array([[[True]]], dtype=jnp.bool_)
    raw_landmark_mask = jnp.zeros((68,), dtype=jnp.bool_).at[:10].set(True)

    collection = collection_module.Collection.from_single_image(
        points=raw_points,
        landmark_mask=raw_landmark_mask,
        image=raw_image,
        boxes=boxes,
        mask=raw_mask,
    )

    self.assertIsNot(collection.image, pending.PENDING)
    self.assertIsNot(collection.boxes, pending.PENDING)
    self.assertIsInstance(collection.boxes, bounding_box_module.BoundingBox)
    self.assertEqual(collection.boxes.xyxy.shape, (1, 1, 1, 4))
    self.assertEqual(collection.batch_shape, (1, 1, 1))
    np.testing.assert_allclose(collection.boxes.top_left, [[[[10.0, 20.0]]]])
    self.assertIsNotNone(collection.mask)
    self.assertEqual(collection.mask.shape, (1, 1, 1))
    self.assertEqual(collection.landmark_mask.shape, (1, 1, 1, 68))
    np.testing.assert_array_equal(
        collection.landmark_mask[0, 0, 0], raw_landmark_mask
    )
    self.assertEqual(collection.image_size, (128, 256))

  def test_create_from_landmarks_instance(self) -> None:
    landmarks_instance = landmarks_module.Landmarks.create(
        points=jnp.zeros((2, 3, 4, 50, 2), dtype=jnp.float32),
        weights=jnp.ones((2, 3, 4, 50), dtype=jnp.float32),
    )

    collection = collection_module.Collection.create(
        landmarks=landmarks_instance
    )

    self.assertEqual(collection.num_people, 2)
    self.assertEqual(collection.num_frames, 3)
    self.assertEqual(collection.num_views, 4)
    self.assertEqual(collection.num_landmarks, 50)
    self.assertEqual(collection.batch_shape, (2, 3, 4))
    self.assertEqual(collection.points.shape, (2, 3, 4, 50, 2))
    self.assertEqual(collection.weights.shape, (2, 3, 4, 50))
    self.assertIs(collection.image, pending.PENDING)
    self.assertIs(collection.boxes, pending.PENDING)
    self.assertIsNone(collection.mask)

  def test_scenario_constructors(self) -> None:
    corr = correspondences_module.LandmarkCorrespondences.create(
        indices=jnp.arange(68, dtype=jnp.int32)
    )

    single = collection_module.Collection.from_single_image(
        points=jnp.zeros((68, 2)),
        correspondences=corr,
    )
    self.assertEqual(single.points.shape, (1, 1, 1, 68, 2))
    self.assertEqual(single.num_views, 1)
    self.assertEqual(single.batch_shape, (1, 1, 1))
    self.assertIs(single.correspondences, corr)

    same_person = collection_module.Collection.from_same_person_images(
        points=jnp.zeros((5, 68, 2)),
    )
    self.assertEqual(same_person.points.shape, (1, 5, 1, 68, 2))
    self.assertEqual(same_person.batch_shape, (1, 5, 1))

    multi_person = collection_module.Collection.from_multi_person_images(
        points=jnp.zeros((3, 68, 2)),
    )
    self.assertEqual(multi_person.points.shape, (3, 1, 1, 68, 2))
    self.assertEqual(multi_person.batch_shape, (3, 1, 1))

    video = collection_module.Collection.from_video(
        points=jnp.zeros((4, 68, 2)),
    )
    self.assertEqual(video.points.shape, (1, 4, 1, 68, 2))
    self.assertEqual(video.batch_shape, (1, 4, 1))

  def test_validate_success(self) -> None:
    landmarks_instance = landmarks_module.Landmarks.create(
        points=jnp.zeros((2, 3, 4, 50, 2), dtype=jnp.float32),
        weights=jnp.ones((2, 3, 4, 50), dtype=jnp.float32),
    )
    collection = collection_module.Collection.create(
        landmarks=landmarks_instance,
        boxes=bounding_box_module.BoundingBox.create(
            jnp.zeros((2, 3, 4, 4), dtype=jnp.float32)
        ),
        image=jnp.zeros((2, 3, 4, 64, 64, 3), dtype=jnp.uint8),
        mask=jnp.ones((2, 3, 4), dtype=jnp.bool_),
    )
    collection.validate()

  def test_validate_boxes_shape_mismatch(self) -> None:
    landmarks_instance = landmarks_module.Landmarks.create(
        points=jnp.zeros((2, 3, 4, 50, 2), dtype=jnp.float32),
        weights=jnp.ones((2, 3, 4, 50), dtype=jnp.float32),
    )
    collection = collection_module.Collection.create(
        landmarks=landmarks_instance,
        boxes=bounding_box_module.BoundingBox.create(
            jnp.zeros((1, 1, 1, 4), dtype=jnp.float32)
        ),
    )
    with self.assertRaises(ValueError):
      collection.validate()

  def test_validate_mask_shape_mismatch(self) -> None:
    landmarks_instance = landmarks_module.Landmarks.create(
        points=jnp.zeros((2, 3, 4, 50, 2), dtype=jnp.float32),
        weights=jnp.ones((2, 3, 4, 50), dtype=jnp.float32),
    )
    collection = collection_module.Collection(
        landmarks=landmarks_instance,
        mask=jnp.ones((1, 1, 1), dtype=jnp.bool_),
    )
    with self.assertRaises(ValueError):
      collection.validate()

  def test_validate_image_shape_mismatch(self) -> None:
    landmarks_instance = landmarks_module.Landmarks.create(
        points=jnp.zeros((2, 3, 4, 50, 2), dtype=jnp.float32),
        weights=jnp.ones((2, 3, 4, 50), dtype=jnp.float32),
    )
    collection = collection_module.Collection.create(
        landmarks=landmarks_instance,
        image=jnp.zeros((1, 5, 4, 64, 64, 3), dtype=jnp.uint8),
    )
    with self.assertRaises(ValueError):
      collection.validate()

  def test_validate_invalid_landmarks_type(self) -> None:
    collection = collection_module.Collection(
        landmarks=cast(landmarks_module.Landmarks, "invalid_landmarks"),
    )
    with self.assertRaises(TypeError):
      collection.validate()

  def test_pytree_mapping(self) -> None:
    raw_points = jnp.ones((1, 1, 1, 10, 2), dtype=jnp.float32)
    collection = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(points=raw_points),
    )

    leaves = jax.tree.leaves(collection)
    self.assertLen(leaves, 3)  # points, weights, mask in landmarks
    np.testing.assert_allclose(leaves[0], np.ones((1, 1, 1, 10, 2)))

    scaled_collection = jax.tree.map(
        lambda tensor: tensor * 2.0,
        collection,
    )
    np.testing.assert_allclose(
        scaled_collection.points,
        np.ones((1, 1, 1, 10, 2), dtype=np.float32) * 2.0,
    )
    self.assertIs(scaled_collection.image, pending.PENDING)
    self.assertIs(scaled_collection.boxes, pending.PENDING)

  def test_rank_preserving_getitem_slicing_with_pending(self) -> None:
    raw_points = jnp.arange(2 * 3 * 4 * 10 * 2, dtype=jnp.float32).reshape(
        (2, 3, 4, 10, 2)
    )
    collection = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(points=raw_points),
    )

    sliced = collection[0, 1, 2]
    self.assertEqual(sliced.points.shape, (1, 1, 1, 10, 2))
    self.assertEqual(sliced.weights.shape, (1, 1, 1, 10))
    self.assertEqual(sliced.batch_shape, (1, 1, 1))
    self.assertIs(sliced.image, pending.PENDING)
    self.assertIs(sliced.boxes, pending.PENDING)

  def test_rank_preserving_getitem_slicing_with_populated_fields(self) -> None:
    raw_points = jnp.arange(2 * 3 * 4 * 10 * 2, dtype=jnp.float32).reshape(
        (2, 3, 4, 10, 2)
    )
    raw_boxes = jnp.arange(2 * 3 * 4 * 4, dtype=jnp.float32).reshape(
        (2, 3, 4, 4)
    )
    raw_image = jnp.arange(1 * 3 * 4 * 32 * 32 * 3, dtype=jnp.uint8).reshape(
        (1, 3, 4, 32, 32, 3)
    )
    raw_mask = jnp.ones((2, 3, 4), dtype=jnp.bool_)
    collection = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(points=raw_points),
        boxes=bounding_box_module.BoundingBox.create(raw_boxes),
        image=raw_image,
        mask=raw_mask,
    )

    sliced = collection[1, 0, 2]
    sliced_boxes = pending.require(sliced.boxes, "boxes")
    sliced_image = pending.require(sliced.image, "image")
    self.assertEqual(sliced.points.shape, (1, 1, 1, 10, 2))
    self.assertEqual(sliced_boxes.xyxy.shape, (1, 1, 1, 4))
    self.assertEqual(sliced_image.shape, (1, 1, 1, 32, 32, 3))
    self.assertEqual(sliced.batch_shape, (1, 1, 1))
    self.assertIsNotNone(sliced.mask)
    self.assertEqual(sliced.mask.shape, (1, 1, 1))
    np.testing.assert_allclose(sliced.points[0, 0, 0], raw_points[1, 0, 2])
    np.testing.assert_allclose(sliced_boxes.xyxy[0, 0, 0], raw_boxes[1, 0, 2])
    np.testing.assert_allclose(sliced_image[0, 0, 0], raw_image[0, 0, 2])

  def test_slice_methods(self) -> None:
    raw_points = jnp.zeros((2, 3, 4, 10, 2), dtype=jnp.float32)
    collection = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(points=raw_points)
    )

    person_slice = collection.get_person(1)
    self.assertEqual(person_slice.batch_shape, (1, 3, 4))

    frame_slice = collection.get_frame(2)
    self.assertEqual(frame_slice.batch_shape, (2, 1, 4))

    view_slice = collection.get_view(0)
    self.assertEqual(view_slice.batch_shape, (2, 3, 1))

  def test_empty_collection(self) -> None:
    empty_collection = collection_module.Collection()
    empty_collection.validate()
    self.assertIs(empty_collection.landmarks, pending.PENDING)
    self.assertIs(empty_collection.boxes, pending.PENDING)
    self.assertIs(empty_collection.image, pending.PENDING)
    self.assertIsNone(empty_collection.mask)
    with self.assertRaises(ValueError):
      _ = empty_collection.batch_shape
    with self.assertRaises(ValueError):
      _ = empty_collection.num_people
    with self.assertRaises(ValueError):
      _ = empty_collection.num_frames
    with self.assertRaises(ValueError):
      _ = empty_collection.num_views

  def test_partial_batch_shape_inference(self) -> None:
    image_only = collection_module.Collection(
        image=jnp.zeros((2, 3, 4, 16, 16, 3), dtype=jnp.uint8)
    )
    self.assertEqual(image_only.batch_shape, (2, 3, 4))
    self.assertEqual(image_only.num_people, 2)
    self.assertEqual(image_only.num_frames, 3)
    self.assertEqual(image_only.num_views, 4)

    boxes_only = collection_module.Collection(
        boxes=bounding_box_module.BoundingBox.create(
            jnp.zeros((1, 5, 2, 4), dtype=jnp.float32)
        )
    )
    self.assertEqual(boxes_only.batch_shape, (1, 5, 2))
    self.assertEqual(boxes_only.num_people, 1)
    self.assertEqual(boxes_only.num_frames, 5)
    self.assertEqual(boxes_only.num_views, 2)

  def test_getitem_none_returns_self(self) -> None:
    empty_collection = collection_module.Collection()
    self.assertIs(empty_collection[None], empty_collection)

  def test_getitem_sampled_indices_mask_intersection(self) -> None:
    raw_points = jnp.zeros((1, 4, 1, 10, 2), dtype=jnp.float32)
    raw_mask = jnp.array([[[True], [True], [True], [False]]], dtype=jnp.bool_)
    collection = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(points=raw_points),
        mask=raw_mask,
    )
    sampled = sampling_module.SampledIndices.create(
        frames=[0, 1],
        mask=jnp.array([[[True], [False]]], dtype=jnp.bool_),
    )
    sliced = collection[sampled]
    self.assertEqual(sliced.batch_shape, (1, 2, 1))
    self.assertIsNotNone(sliced.mask)
    np.testing.assert_array_equal(
        sliced.mask, jnp.array([[[True], [False]]], dtype=jnp.bool_)
    )

  def test_from_multi_person_images_validation_and_1d_weights_mask(
      self,
  ) -> None:
    with self.assertRaises(ValueError):
      collection_module.Collection.from_multi_person_images(
          points=jnp.zeros((10, 2), dtype=jnp.float32),
      )
    with self.assertRaises(ValueError):
      collection_module.Collection.from_multi_person_images(
          points=jnp.zeros((3, 10, 3), dtype=jnp.float32),
      )

    weights_1d = jnp.full((10,), 0.5, dtype=jnp.float32)
    mask_1d = jnp.ones((10,), dtype=jnp.bool_).at[0].set(False)
    images_4d = jnp.zeros((3, 16, 20, 3), dtype=jnp.uint8)
    obs_mask_1d = jnp.array([True, False, True], dtype=jnp.bool_)
    collection = collection_module.Collection.from_multi_person_images(
        points=jnp.zeros((3, 10, 2), dtype=jnp.float32),
        weights=weights_1d,
        landmark_mask=mask_1d,
        image=images_4d,
        mask=obs_mask_1d,
    )
    self.assertEqual(collection.batch_shape, (3, 1, 1))
    self.assertEqual(collection.weights.shape, (3, 1, 1, 10))
    self.assertEqual(collection.landmark_mask.shape, (3, 1, 1, 10))
    self.assertFalse(bool(collection.landmark_mask[0, 0, 0, 0]))
    self.assertEqual(
        pending.require(collection.image, "image").shape, (3, 1, 1, 16, 20, 3)
    )
    self.assertIsNotNone(collection.mask)
    self.assertEqual(collection.mask.shape, (3, 1, 1))
    np.testing.assert_array_equal(collection.mask[:, 0, 0], obs_mask_1d)
    collection.validate()

  def test_validate_malformed_direct_construction(self) -> None:
    with self.assertRaises(ValueError):
      collection_module.Collection(
          image=cast(
              collection_module.ImageArray,
              jnp.zeros((32, 32, 3), dtype=jnp.uint8),
          )
      ).validate()

    with self.assertRaises(ValueError):
      collection_module.Collection(
          mask=jnp.ones((2, 3), dtype=jnp.bool_),
      ).validate()

    with self.assertRaises(TypeError):
      collection_module.Collection(
          boxes=cast(bounding_box_module.BoundingBox, "invalid_boxes"),
      ).validate()

    mismatched = collection_module.Collection(
        landmarks=landmarks_module.Landmarks.create(
            points=jnp.zeros((1, 1, 1, 5, 2), dtype=jnp.float32)
        ),
        boxes=bounding_box_module.BoundingBox.create(
            jnp.zeros((2, 1, 1, 4), dtype=jnp.float32)
        ),
    )
    with self.assertRaises(ValueError):
      mismatched.validate()

  def test_image_uint8_enforcement_and_rank_normalization(self) -> None:
    with self.assertRaises(ValueError):
      collection_module.Collection.create(
          image=cast(
              collection_module.ImageArrayLike,
              jnp.zeros((32, 32, 3), dtype=jnp.float32),
          )
      )

    with self.assertRaises(ValueError):
      collection_module.Collection(
          image=cast(
              collection_module.ImageArray,
              jnp.zeros((1, 1, 1, 32, 32, 3), dtype=jnp.float32),
          )
      ).validate()

    img_3d = jnp.zeros((16, 24, 3), dtype=jnp.uint8)
    col_3d = collection_module.Collection.create(image=img_3d)
    arr_3d = pending.require(col_3d.image, "image")
    self.assertEqual(arr_3d.shape, (1, 1, 1, 16, 24, 3))
    self.assertEqual(arr_3d.dtype, jnp.uint8)

    img_4d = jnp.zeros((3, 16, 24, 3), dtype=jnp.uint8)
    col_4d = collection_module.Collection.create(image=img_4d)
    arr_4d = pending.require(col_4d.image, "image")
    self.assertEqual(arr_4d.shape, (1, 3, 1, 16, 24, 3))
    self.assertEqual(arr_4d.dtype, jnp.uint8)

    img_5d = jnp.zeros((2, 3, 16, 24, 3), dtype=jnp.uint8)
    col_5d = collection_module.Collection.create(image=img_5d)
    arr_5d = pending.require(col_5d.image, "image")
    self.assertEqual(arr_5d.shape, (2, 3, 1, 16, 24, 3))
    self.assertEqual(arr_5d.dtype, jnp.uint8)


if __name__ == "__main__":
  absltest.main()
