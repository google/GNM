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
from gnm.prediction.fitter import sampling
from gnm.prediction.fitter import slicing
import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np


class SamplingTest(absltest.TestCase):

  def test_sampled_indices_create_and_slicing_integration(self) -> None:
    indices = sampling.SampledIndices.create(
        frames=[0, 3, 5],
        views=1,
        persons=None,
        mask=jnp.ones((1, 3, 1), dtype=jnp.bool_),
        trainable_mask=jnp.array([[[True], [False], [True]]], dtype=jnp.bool_),
    )
    self.assertIsNone(indices.persons)
    self.assertIsNotNone(indices.frames)
    self.assertIsNotNone(indices.views)
    self.assertIsNotNone(indices.mask)
    self.assertIsNotNone(indices.trainable_mask)

    np.testing.assert_array_equal(
        indices.frames, jnp.array([0, 3, 5], dtype=jnp.int32)
    )
    np.testing.assert_array_equal(
        indices.views, jnp.array([1], dtype=jnp.int32)
    )
    self.assertEqual(indices.mask.shape, (1, 3, 1))
    self.assertEqual(indices.trainable_mask.shape, (1, 3, 1))

    slice_key = indices.to_slice_key()
    self.assertEqual(slice_key[0], slice(None))
    np.testing.assert_array_equal(slice_key[1], indices.frames)
    np.testing.assert_array_equal(slice_key[2], indices.views)

    key = slicing.from_sampled_indices(indices)
    self.assertIsNotNone(key)
    self.assertEqual(key[0], slice(None))
    np.testing.assert_array_equal(key[1], indices.frames)
    np.testing.assert_array_equal(key[2], indices.views)

    sample_array = jnp.arange(1 * 6 * 2 * 3).reshape(1, 6, 2, 3)
    sliced = slicing.slice_array(sample_array, key)
    self.assertEqual(sliced.shape, (1, 3, 1, 3))

  def test_identity_sampler(self) -> None:
    sampler = sampling.IdentitySampler()
    configured = sampler.setup(num_frames=10, num_views=2, num_people=1)
    self.assertIs(configured, sampler)
    self.assertEqual(sampler.resolve_num_steps(42), 42)
    self.assertFalse(sampler.should_reset_optimizer(0))
    self.assertFalse(sampler.should_reset_optimizer(5))

    sampled = sampler(step=0)
    self.assertIsNone(sampled.persons)
    self.assertIsNone(sampled.frames)
    self.assertIsNone(sampled.views)
    self.assertIsNone(sampled.mask)
    self.assertIsNone(sampled.trainable_mask)

  def test_uniform_frame_sampler_validation(self) -> None:
    with self.assertRaisesRegex(ValueError, "max_frames must be positive"):
      sampling.UniformFrameSampler(max_frames=0)
    with self.assertRaisesRegex(ValueError, "max_frames must be positive"):
      sampling.UniformFrameSampler(max_frames=-3)

    sampler = sampling.UniformFrameSampler(max_frames=5)
    with self.assertRaisesRegex(ValueError, "num_frames must be >= 1"):
      sampler.setup(num_frames=0)
    with self.assertRaisesRegex(ValueError, "Sampler not setup"):
      sampler(step=0)

  def test_uniform_frame_sampler_sampling(self) -> None:
    sampler = sampling.UniformFrameSampler(max_frames=5)
    configured = sampler.setup(num_frames=10)
    sampled = configured(step=0)
    self.assertIsNotNone(sampled.frames)
    self.assertLen(sampled.frames, 5)
    np.testing.assert_array_equal(
        sampled.frames, jnp.array([0, 2, 4, 6, 9], dtype=jnp.int32)
    )

    sampler_small = sampling.UniformFrameSampler(max_frames=10)
    configured_small = sampler_small.setup(num_frames=3)
    sampled_small = configured_small(step=0)
    self.assertIsNotNone(sampled_small.frames)
    np.testing.assert_array_equal(
        sampled_small.frames, jnp.array([0, 1, 2], dtype=jnp.int32)
    )

  def test_chunk_sampler_validation(self) -> None:
    with self.assertRaisesRegex(ValueError, "chunk_size must be positive"):
      sampling.ChunkSampler(chunk_size=0)
    with self.assertRaisesRegex(ValueError, "overlap must satisfy"):
      sampling.ChunkSampler(chunk_size=5, overlap=-1)
    with self.assertRaisesRegex(ValueError, "overlap must satisfy"):
      sampling.ChunkSampler(chunk_size=5, overlap=5)
    with self.assertRaisesRegex(ValueError, "overlap must satisfy"):
      sampling.ChunkSampler(chunk_size=5, overlap=6)
    with self.assertRaisesRegex(ValueError, "steps_per_chunk must be positive"):
      sampling.ChunkSampler(chunk_size=5, steps_per_chunk=0)

    sampler = sampling.ChunkSampler(chunk_size=5)
    with self.assertRaisesRegex(ValueError, "num_frames must be >= 1"):
      sampler.setup(num_frames=0)
    with self.assertRaisesRegex(ValueError, "Sampler not setup"):
      sampler(step=0)
    with self.assertRaisesRegex(ValueError, "Sampler not setup"):
      sampler.resolve_num_steps(10)

  def test_chunk_sampler_non_overlapping(self) -> None:
    sampler = sampling.ChunkSampler(chunk_size=4, overlap=0, steps_per_chunk=1)
    configured = sampler.setup(num_frames=10)
    self.assertLen(configured.chunks, 3)
    self.assertEqual(configured.resolve_num_steps(5), 3 * 5)

    # Chunk 0: [0, 1, 2, 3], mask all True
    chunk_0 = configured(step=0)
    self.assertIsNotNone(chunk_0.frames)
    self.assertIsNotNone(chunk_0.mask)
    self.assertIsNone(chunk_0.trainable_mask)
    np.testing.assert_array_equal(
        chunk_0.frames, jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    )
    np.testing.assert_array_equal(
        chunk_0.mask,
        jnp.array([[[True], [True], [True], [True]]], dtype=jnp.bool_),
    )

    # Chunk 1: [4, 5, 6, 7], mask all True
    chunk_1 = configured(step=1)
    self.assertIsNotNone(chunk_1.frames)
    self.assertIsNotNone(chunk_1.mask)
    np.testing.assert_array_equal(
        chunk_1.frames, jnp.array([4, 5, 6, 7], dtype=jnp.int32)
    )
    np.testing.assert_array_equal(
        chunk_1.mask,
        jnp.array([[[True], [True], [True], [True]]], dtype=jnp.bool_),
    )

    # Chunk 2: shifted back to [6, 7, 8, 9], mask all True
    chunk_2 = configured(step=2)
    self.assertIsNotNone(chunk_2.frames)
    self.assertIsNotNone(chunk_2.mask)
    np.testing.assert_array_equal(
        chunk_2.frames, jnp.array([6, 7, 8, 9], dtype=jnp.int32)
    )
    np.testing.assert_array_equal(
        chunk_2.mask,
        jnp.array([[[True], [True], [True], [True]]], dtype=jnp.bool_),
    )

    # num_frames < chunk_size
    sampler_small = sampling.ChunkSampler(chunk_size=4, overlap=0)
    configured_small = sampler_small.setup(num_frames=3)
    self.assertLen(configured_small.chunks, 1)
    chunk_small = configured_small(step=0)
    self.assertIsNotNone(chunk_small.frames)
    self.assertIsNotNone(chunk_small.mask)
    np.testing.assert_array_equal(
        chunk_small.frames, jnp.array([0, 1, 2, 2], dtype=jnp.int32)
    )
    np.testing.assert_array_equal(
        chunk_small.mask,
        jnp.array([[[True], [True], [True], [False]]], dtype=jnp.bool_),
    )

  def test_chunk_sampler_steps_per_chunk_and_reset(self) -> None:
    sampler = sampling.ChunkSampler(chunk_size=4, overlap=1, steps_per_chunk=3)
    configured = sampler.setup(num_frames=7)
    # Stride is 4 - 1 = 3.
    # Start 0: [0, 4), start 3: [3, 7). 2 chunks.
    self.assertLen(configured.chunks, 2)
    self.assertEqual(configured.resolve_num_steps(100), 2 * 3)

    self.assertFalse(configured.should_reset_optimizer(0))
    self.assertFalse(configured.should_reset_optimizer(1))
    self.assertFalse(configured.should_reset_optimizer(2))
    self.assertTrue(configured.should_reset_optimizer(3))
    self.assertFalse(configured.should_reset_optimizer(4))
    self.assertTrue(configured.should_reset_optimizer(6))

    # Steps 0, 1, 2 map to chunk 0
    np.testing.assert_array_equal(
        configured(0).frames, jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    )
    np.testing.assert_array_equal(
        configured(1).frames, jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    )
    # Step 3 maps to chunk 1
    np.testing.assert_array_equal(
        configured(3).frames, jnp.array([3, 4, 5, 6], dtype=jnp.int32)
    )

  def test_chunk_sampler_freeze_overlap(self) -> None:
    sampler = sampling.ChunkSampler(
        chunk_size=4, overlap=2, freeze_overlap=True
    )
    configured = sampler.setup(num_frames=6)
    # Stride = 2.
    # Chunk 0 (start 0): [0, 1, 2, 3], trainable: [True, True, True, True]
    # Chunk 1 (start 2): [2, 3, 4, 5], trainable: [False, False, True, True]
    self.assertLen(configured.chunks, 2)

    chunk_0 = configured(0)
    self.assertIsNotNone(chunk_0.trainable_mask)
    np.testing.assert_array_equal(
        chunk_0.trainable_mask,
        jnp.array([[[True], [True], [True], [True]]], dtype=jnp.bool_),
    )

    chunk_1 = configured(1)
    self.assertIsNotNone(chunk_1.trainable_mask)
    np.testing.assert_array_equal(
        chunk_1.trainable_mask,
        jnp.array([[[False], [False], [True], [True]]], dtype=jnp.bool_),
    )

    # Shifted tail with freeze_overlap: num_frames=10, chunk_size=4, overlap=1
    sampler_shifted = sampling.ChunkSampler(
        chunk_size=4, overlap=1, freeze_overlap=True
    )
    configured_shifted = sampler_shifted.setup(num_frames=10)
    self.assertLen(configured_shifted.chunks, 3)

    # Chunk 0 [0, 1, 2, 3]: start 0 -> all trainable
    np.testing.assert_array_equal(
        configured_shifted(0).trainable_mask,
        jnp.array([[[True], [True], [True], [True]]], dtype=jnp.bool_),
    )
    # Chunk 1 [3, 4, 5, 6]: start 3 -> indices >= 4 trainable
    np.testing.assert_array_equal(
        configured_shifted(1).trainable_mask,
        jnp.array([[[False], [True], [True], [True]]], dtype=jnp.bool_),
    )
    # Chunk 2 shifted [6, 7, 8, 9]: start 6 -> indices >= 7 trainable
    np.testing.assert_array_equal(
        configured_shifted(2).trainable_mask,
        jnp.array([[[False], [True], [True], [True]]], dtype=jnp.bool_),
    )

  def test_chunk_sampler_freeze_overlap_shifted_tail_without_overlap(
      self,
  ) -> None:
    sampler = sampling.ChunkSampler(
        chunk_size=4, overlap=0, freeze_overlap=True
    )
    configured = sampler.setup(num_frames=10)
    self.assertLen(configured.chunks, 3)

    # Chunk 1 [4, 5, 6, 7] shares no frames with chunk 0 [0, 1, 2, 3].
    np.testing.assert_array_equal(
        configured(1).trainable_mask,
        jnp.array([[[True], [True], [True], [True]]], dtype=jnp.bool_),
    )
    # The tail chunk is shifted back to [6, 7, 8, 9], so frames 6 and 7 were
    # already fitted in chunk 1 and must stay frozen.
    np.testing.assert_array_equal(
        configured(2).frames, jnp.array([6, 7, 8, 9], dtype=jnp.int32)
    )
    np.testing.assert_array_equal(
        configured(2).trainable_mask,
        jnp.array([[[False], [False], [True], [True]]], dtype=jnp.bool_),
    )

  def test_is_convergence_step_chunk_sampler(self) -> None:
    sampler = sampling.ChunkSampler(chunk_size=4, steps_per_chunk=1)
    with self.assertRaisesRegex(ValueError, "Sampler not setup"):
      sampler.is_convergence_step(0)

    configured_1 = sampler.setup(num_frames=10)
    self.assertFalse(configured_1.is_convergence_step(0))
    self.assertFalse(configured_1.is_convergence_step(1))
    self.assertTrue(configured_1.is_convergence_step(2))
    self.assertFalse(configured_1.is_convergence_step(3))
    self.assertTrue(configured_1.is_convergence_step(5))

    sampler_3 = sampling.ChunkSampler(chunk_size=4, steps_per_chunk=3)
    configured_3 = sampler_3.setup(num_frames=10)
    self.assertFalse(configured_3.is_convergence_step(0))
    self.assertTrue(configured_3.is_convergence_step(1))
    self.assertTrue(configured_3.is_convergence_step(2))
    self.assertFalse(configured_3.is_convergence_step(3))
    self.assertTrue(configured_3.is_convergence_step(4))

  def test_next_step_on_convergence(self) -> None:
    identity = sampling.IdentitySampler().setup(num_frames=10)
    self.assertIsNone(identity.next_step_on_convergence(step=0, num_steps=10))

    uniform = sampling.UniformFrameSampler(max_frames=4).setup(num_frames=10)
    self.assertIsNone(uniform.next_step_on_convergence(step=0, num_steps=10))

    chunk_single = sampling.ChunkSampler(chunk_size=4, steps_per_chunk=1).setup(
        num_frames=10
    )
    self.assertIsNone(
        chunk_single.next_step_on_convergence(step=2, num_steps=9)
    )

    chunk_multi = sampling.ChunkSampler(chunk_size=4, steps_per_chunk=3).setup(
        num_frames=10
    )
    self.assertEqual(
        chunk_multi.next_step_on_convergence(step=0, num_steps=9), 3
    )
    self.assertEqual(
        chunk_multi.next_step_on_convergence(step=1, num_steps=9), 3
    )
    self.assertEqual(
        chunk_multi.next_step_on_convergence(step=4, num_steps=9), 6
    )
    self.assertIsNone(chunk_multi.next_step_on_convergence(step=6, num_steps=9))
    self.assertIsNone(chunk_multi.next_step_on_convergence(step=7, num_steps=9))

  def test_jit_samplers_after_setup(self) -> None:
    uniform = sampling.UniformFrameSampler(max_frames=4).setup(num_frames=10)
    chunk = sampling.ChunkSampler(chunk_size=4).setup(num_frames=10)

    @jax.jit
    def jit_uniform_frames(
        sampler_obj: sampling.UniformFrameSampler,
    ) -> jt.Array:
      assert sampler_obj.frames is not None
      return sampler_obj.frames

    @jax.jit
    def jit_chunk_first_chunk(sampler_obj: sampling.ChunkSampler) -> jt.Array:
      return sampler_obj.chunks[0]

    np.testing.assert_array_equal(jit_uniform_frames(uniform), uniform.frames)
    np.testing.assert_array_equal(jit_chunk_first_chunk(chunk), chunk.chunks[0])


if __name__ == "__main__":
  absltest.main()
