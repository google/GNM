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
from gnm.prediction.fitter import slicing
import jax
import jax.numpy as jnp
import numpy as np


class SlicingTest(absltest.TestCase):

  def test_normalize_key_variants(self):
    self.assertEqual(
        slicing.normalize_key(1),
        (1, slice(None), slice(None)),
    )
    self.assertEqual(
        slicing.normalize_key((0, 2)),
        (0, 2, slice(None)),
    )
    self.assertEqual(
        slicing.normalize_key((0, 1, 2)),
        (0, 1, 2),
    )
    self.assertEqual(
        slicing.normalize_key(Ellipsis),
        (slice(None), slice(None), slice(None)),
    )
    self.assertEqual(
        slicing.normalize_key((Ellipsis, 1)),
        (slice(None), slice(None), 1),
    )
    self.assertEqual(
        slicing.normalize_key((0, Ellipsis, 2)),
        (0, slice(None), 2),
    )

  def test_normalize_key_with_array_indices_and_ellipsis(self):
    for indices in (
        np.array([2, 0]), np.array([True, False, True]),
        np.array([], dtype=np.int32), jnp.array([2, 0]), [2, 0],
    ):
      for axis in (0, 1, 2):
        with self.subTest(indices=indices, axis=axis):
          if axis == 0:
            key = (indices, Ellipsis)
          elif axis == 1:
            key = (slice(None), indices, Ellipsis)
          else:
            key = (Ellipsis, indices)
          normalized = slicing.normalize_key(key)
          self.assertIs(normalized[axis], indices)
          for other_axis in set(range(3)) - {axis}:
            self.assertEqual(normalized[other_axis], slice(None))

  def test_array_indices_do_not_bypass_ellipsis_validation(self):
    indices = np.array([0, 1])
    with self.assertRaisesRegex(IndexError, 'single ellipsis'):
      slicing.normalize_key((indices, Ellipsis, Ellipsis))
    with self.assertRaisesRegex(IndexError, 'Too many indices'):
      slicing.normalize_key((indices, 0, 0, 0, Ellipsis))
    with self.assertRaisesRegex(IndexError, 'Index array must be 1D'):
      slicing.slice_array(np.zeros((3, 3, 2)), (np.array([[0, 1]]), Ellipsis))

  def test_normalize_key_rejects_strings_and_invalid_tuples(self):
    with self.assertRaises(TypeError):
      slicing.normalize_key(cast(slicing.IndexKey, "landmarks"))
    with self.assertRaises(TypeError):
      slicing.normalize_key(cast(slicing.IndexKey, (0, "landmarks")))
    with self.assertRaises(IndexError):
      slicing.normalize_key((0, 1, 2, 3))
    with self.assertRaises(IndexError):
      slicing.normalize_key(cast(slicing.IndexKey, (Ellipsis, 0, Ellipsis)))

  def test_to_dim_slice_singleton_and_integer_rank_preservation(self):
    self.assertEqual(slicing.to_dim_slice(5, dim_size=1), slice(None))
    self.assertEqual(slicing.to_dim_slice(2, dim_size=4), slice(2, 3))
    self.assertEqual(slicing.to_dim_slice(-1, dim_size=4), slice(-1, None))
    self.assertEqual(slicing.to_dim_slice(np.array(1), dim_size=3), slice(1, 2))

    with self.assertRaises(IndexError):
      slicing.to_dim_slice(4, dim_size=4)
    with self.assertRaises(IndexError):
      slicing.to_dim_slice(-5, dim_size=4)
    with self.assertRaises(IndexError):
      slicing.to_dim_slice(jnp.zeros((2, 2), dtype=jnp.int32), dim_size=4)

  def test_to_dim_slice_rejects_bool_and_non_integer_0d_scalars(self):
    with self.assertRaises(TypeError):
      slicing.to_dim_slice(True, dim_size=4)
    with self.assertRaises(TypeError):
      slicing.to_dim_slice(False, dim_size=4)
    with self.assertRaises(TypeError):
      slicing.to_dim_slice(
          cast(slicing.AxisIndexKey, np.array(1.5)), dim_size=4
      )
    with self.assertRaises(TypeError):
      slicing.to_dim_slice(
          cast(slicing.AxisIndexKey, jnp.array(True)), dim_size=4
      )
    with self.assertRaises(TypeError):
      slicing.to_dim_slice(
          cast(slicing.AxisIndexKey, jnp.array(1.5, dtype=jnp.float32)),
          dim_size=4,
      )

  def test_slice_array_preserves_3d_batch_rank_and_broadcast_axes(self):
    arr = jnp.arange(2 * 4 * 1 * 3).reshape(2, 4, 1, 3)
    sliced = slicing.slice_array(arr, (1, 2, 5))
    self.assertEqual(sliced.shape, (1, 1, 1, 3))
    np.testing.assert_array_equal(sliced, arr[1:2, 2:3, :, :])

    with self.assertRaises(ValueError):
      slicing.slice_array(jnp.zeros((2, 3)), 0)

  def test_from_sampled_indices(self):
    self.assertIsNone(slicing.from_sampled_indices(None))

    class FakeSampledIndices:

      @property
      def persons(self):
        return None

      @property
      def frames(self):
        return jnp.array([0, 2], dtype=jnp.int32)

      @property
      def views(self):
        return 1

      @property
      def mask(self):
        return None

      @property
      def trainable_mask(self):
        return None

    fake_indices = FakeSampledIndices()
    self.assertIsInstance(fake_indices, slicing.SampledIndicesProtocol)

    key = slicing.from_sampled_indices(fake_indices)
    self.assertIsNotNone(key)
    self.assertEqual(key[0], slice(None))
    np.testing.assert_array_equal(key[1], jnp.array([0, 2], dtype=jnp.int32))
    self.assertEqual(key[2], 1)

    arr = jnp.arange(1 * 4 * 2 * 3).reshape(1, 4, 2, 3)
    sliced = slicing.slice_array(arr, key)
    self.assertEqual(sliced.shape, (1, 2, 1, 3))

    normalized_fake = slicing.normalize_key(fake_indices)
    self.assertEqual(normalized_fake[0], slice(None))
    np.testing.assert_array_equal(
        normalized_fake[1], jnp.array([0, 2], dtype=jnp.int32)
    )
    self.assertEqual(normalized_fake[2], 1)

    self.assertEqual(
        slicing.normalize_key(None),
        (slice(None), slice(None), slice(None)),
    )

  def test_to_dim_slice_with_0d_tracer(self):
    def fn(index):
      dim_slice = slicing.to_dim_slice(index, dim_size=5)
      return jnp.zeros((5,))[dim_slice]

    res = jax.jit(fn)(jnp.array(2, dtype=jnp.int32))
    self.assertEqual(res.shape, (1,))

  def test_apply_sampled_mask(self):
    class MaskedIndices:

      @property
      def persons(self):
        return None

      @property
      def frames(self):
        return None

      @property
      def views(self):
        return None

      @property
      def mask(self):
        return jnp.array([[[True], [False]]], dtype=jnp.bool_)

      @property
      def trainable_mask(self):
        return None

    key = MaskedIndices()
    # Batch shape (1, 2, 2)
    res_mask = slicing.apply_sampled_mask(
        key, sliced_mask=None, batch_shape=(1, 2, 2)
    )
    self.assertIsNotNone(res_mask)
    expected = jnp.array([[[True, True], [False, False]]], dtype=jnp.bool_)
    np.testing.assert_array_equal(res_mask, expected)

    existing_mask = jnp.array([[[True, False], [True, True]]], dtype=jnp.bool_)
    intersected = slicing.apply_sampled_mask(
        key, sliced_mask=existing_mask, batch_shape=(1, 2, 2)
    )
    expected_intersected = jnp.array(
        [[[True, False], [False, False]]], dtype=jnp.bool_
    )
    np.testing.assert_array_equal(intersected, expected_intersected)

    none_key_res = slicing.apply_sampled_mask(
        None, sliced_mask=existing_mask, batch_shape=(1, 2, 2)
    )
    self.assertIs(none_key_res, existing_mask)

    # Single-frame collection with padded ChunkSampler mask (1, 4, 1).
    class PaddedChunkIndices:

      def __init__(self, chunk_mask):
        self._mask = chunk_mask

      @property
      def persons(self):
        return None

      @property
      def frames(self):
        return jnp.array([0, 0, 0, 0], dtype=jnp.int32)

      @property
      def views(self):
        return None

      @property
      def mask(self):
        return self._mask

      @property
      def trainable_mask(self):
        return None

    partial_chunk = PaddedChunkIndices(
        jnp.array([[[True], [False], [False], [False]]], dtype=jnp.bool_)
    )
    collapsed = slicing.apply_sampled_mask(
        partial_chunk, sliced_mask=None, batch_shape=(1, 1, 1)
    )
    np.testing.assert_array_equal(
        collapsed, jnp.array([[[True]]], dtype=jnp.bool_)
    )

    empty_chunk = PaddedChunkIndices(
        jnp.array([[[False], [False], [False], [False]]], dtype=jnp.bool_)
    )
    collapsed_empty = slicing.apply_sampled_mask(
        empty_chunk, sliced_mask=None, batch_shape=(1, 1, 1)
    )
    np.testing.assert_array_equal(
        collapsed_empty, jnp.array([[[False]]], dtype=jnp.bool_)
    )

  def test_apply_trainable_mask(self):
    class TrainableIndices:

      @property
      def persons(self):
        return None

      @property
      def frames(self):
        return None

      @property
      def views(self):
        return None

      @property
      def mask(self):
        return None

      @property
      def trainable_mask(self):
        return jnp.array([[[True], [False]]], dtype=jnp.bool_)

    key = TrainableIndices()
    val = jnp.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=jnp.float32)

    def loss_fn(values):
      applied = slicing.apply_trainable_mask(key, values, semantic_rank=1)
      return jnp.sum(applied)

    grads = jax.grad(loss_fn)(val)
    # Frame 0 is trainable (grad = 1), frame 1 is frozen (grad = 0)
    expected_grads = jnp.array([[[1.0, 1.0], [0.0, 0.0]]], dtype=jnp.float32)
    np.testing.assert_array_equal(grads, expected_grads)

  def test_apply_trainable_mask_singleton_reduction(self):
    class TrainableIndicesMultiPerson:

      @property
      def persons(self):
        return None

      @property
      def frames(self):
        return None

      @property
      def views(self):
        return None

      @property
      def mask(self):
        return None

      @property
      def trainable_mask(self):
        # Shape (2, 1, 1): person 0 is False, person 1 is True
        return jnp.array([[[[False]]], [[[True]]]], dtype=jnp.bool_).reshape(
            2, 1, 1
        )

    key = TrainableIndicesMultiPerson()
    # Shared across people: shape (1, 1, 1, 3)
    val = jnp.ones((1, 1, 1, 3), dtype=jnp.float32)

    def loss_fn(values):
      applied = slicing.apply_trainable_mask(key, values, semantic_rank=1)
      return jnp.sum(applied)

    # Since person 1 is True, jnp.any over person axis yields True
    grads = jax.grad(loss_fn)(val)
    np.testing.assert_array_equal(grads, jnp.ones((1, 1, 1, 3)))

  def test_apply_trainable_mask_raises_on_invalid_semantic_rank(self):
    val = jnp.ones((2, 3), dtype=jnp.float32)
    with self.assertRaises(ValueError):
      slicing.apply_trainable_mask(None, val, semantic_rank=-1)
    with self.assertRaises(ValueError):
      slicing.apply_trainable_mask(None, val, semantic_rank=3)


if __name__ == "__main__":
  absltest.main()
