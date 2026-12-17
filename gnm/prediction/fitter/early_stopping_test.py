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
from gnm.prediction.fitter import early_stopping
from gnm.prediction.fitter import sampling as sampling_module
import jax.numpy as jnp
import jaxtyping as jt


class _RaisingFloat:
  """Test helper that fails if converted to float."""

  def __float__(self) -> float:
    raise AssertionError("float() must not be called.")


class EarlyStoppingTest(absltest.TestCase):

  def test_disabled_skips_host_conversion_and_never_converges(self):
    stopper = early_stopping.EarlyStopper(enabled=False)
    state = stopper.init()
    loss = cast(jt.Float[jt.Array, ""], _RaisingFloat())

    next_state, status = stopper.update(state, loss, is_convergence_step=True)

    self.assertEqual(status, early_stopping.EarlyStoppingStatus.CONTINUE)
    self.assertEqual(next_state, state)

  def test_non_convergence_step_skips_host_conversion_without_averaging(self):
    stopper = early_stopping.EarlyStopper(
        enabled=True, atol=1e-6, rtol=1e-5, average_over_pass=False
    )
    state = stopper.init()
    loss = cast(jt.Float[jt.Array, ""], _RaisingFloat())

    next_state, status = stopper.update(state, loss, is_convergence_step=False)

    self.assertEqual(status, early_stopping.EarlyStoppingStatus.CONTINUE)
    self.assertEqual(next_state, state)

  def test_atol_convergence_trigger(self):
    stopper = early_stopping.EarlyStopper(
        enabled=True, atol=1e-3, rtol=0.0, average_over_pass=False
    )
    state = stopper.init()

    state, status = stopper.update(
        state, jnp.asarray(1.0), is_convergence_step=True
    )
    self.assertEqual(status, early_stopping.EarlyStoppingStatus.CONTINUE)
    self.assertAlmostEqual(state.prev_loss or 0.0, 1.0)

    state, status = stopper.update(
        state, jnp.asarray(0.5), is_convergence_step=True
    )
    self.assertEqual(status, early_stopping.EarlyStoppingStatus.CONTINUE)
    self.assertAlmostEqual(state.prev_loss or 0.0, 0.5)

    _, status = stopper.update(
        state, jnp.asarray(0.5 - 5e-4), is_convergence_step=True
    )
    self.assertEqual(status, early_stopping.EarlyStoppingStatus.CONVERGED)

  def test_rtol_convergence_trigger(self):
    stopper = early_stopping.EarlyStopper(
        enabled=True, atol=0.0, rtol=1e-2, average_over_pass=False
    )
    state = stopper.init()

    state, status = stopper.update(state, 100.0, is_convergence_step=True)
    self.assertEqual(status, early_stopping.EarlyStoppingStatus.CONTINUE)

    state, status = stopper.update(state, 95.0, is_convergence_step=True)
    self.assertEqual(status, early_stopping.EarlyStoppingStatus.CONTINUE)

    _, status = stopper.update(state, 94.5, is_convergence_step=True)
    self.assertEqual(status, early_stopping.EarlyStoppingStatus.CONVERGED)

  def test_on_optimizer_reset_behavior(self):
    state = early_stopping.EarlyStoppingState(
        prev_loss=2.5, pass_losses=(1.0, 2.0)
    )

    standard_stopper = early_stopping.EarlyStopper(
        enabled=True, average_over_pass=False
    )
    self.assertEqual(
        standard_stopper.on_optimizer_reset(state),
        early_stopping.EarlyStoppingState(
            prev_loss=None, pass_losses=(1.0, 2.0)
        ),
    )

    pass_mean_stopper = early_stopping.EarlyStopper(
        enabled=True, average_over_pass=True
    )
    self.assertEqual(pass_mean_stopper.on_optimizer_reset(state), state)

  def test_from_stage_and_sampler_sets_average_over_pass(self):
    identity_sampler = sampling_module.IdentitySampler().setup(num_frames=10)
    self.assertFalse(
        early_stopping.EarlyStopper.from_stage_and_sampler(
            enabled=True, atol=1e-6, rtol=1e-5, sampler=identity_sampler
        ).average_over_pass
    )

    single_chunk_sampler = sampling_module.ChunkSampler(
        chunk_size=10, steps_per_chunk=1
    ).setup(num_frames=10)
    self.assertFalse(
        early_stopping.EarlyStopper.from_stage_and_sampler(
            enabled=True, atol=1e-6, rtol=1e-5, sampler=single_chunk_sampler
        ).average_over_pass
    )

    sequential_chunk_sampler = sampling_module.ChunkSampler(
        chunk_size=4, steps_per_chunk=2
    ).setup(num_frames=8)
    self.assertFalse(
        early_stopping.EarlyStopper.from_stage_and_sampler(
            enabled=True, atol=1e-6, rtol=1e-5, sampler=sequential_chunk_sampler
        ).average_over_pass
    )

    interleaved_chunk_sampler = sampling_module.ChunkSampler(
        chunk_size=4, steps_per_chunk=1
    ).setup(num_frames=8)
    self.assertTrue(
        early_stopping.EarlyStopper.from_stage_and_sampler(
            enabled=True,
            atol=1e-6,
            rtol=1e-5,
            sampler=interleaved_chunk_sampler,
        ).average_over_pass
    )

  def test_chunk_sampler_multi_chunk_pass_mean_convergence(self):
    sampler = sampling_module.ChunkSampler(
        chunk_size=4, steps_per_chunk=1
    ).setup(num_frames=8)
    stopper = early_stopping.EarlyStopper.from_stage_and_sampler(
        enabled=True, atol=1e-2, rtol=0.0, sampler=sampler
    )
    self.assertTrue(stopper.average_over_pass)
    state = stopper.init()

    # Pass 1: losses [10.0, 20.0] -> mean 15.0
    state, status = stopper.update(
        state, 10.0, is_convergence_step=sampler.is_convergence_step(0)
    )
    self.assertEqual(status, early_stopping.EarlyStoppingStatus.CONTINUE)
    self.assertEqual(state.pass_losses, (10.0,))
    self.assertIsNone(state.prev_loss)

    state, status = stopper.update(
        state, 20.0, is_convergence_step=sampler.is_convergence_step(1)
    )
    self.assertEqual(status, early_stopping.EarlyStoppingStatus.CONTINUE)
    self.assertEqual(state.pass_losses, ())
    self.assertAlmostEqual(state.prev_loss or 0.0, 15.0)

    # Pass 2: losses [10.005, 20.005] -> mean 15.005 (delta 0.005 < atol 0.01)
    state, status = stopper.update(
        state, 10.005, is_convergence_step=sampler.is_convergence_step(2)
    )
    self.assertEqual(status, early_stopping.EarlyStoppingStatus.CONTINUE)
    self.assertEqual(state.pass_losses, (10.005,))

    state, status = stopper.update(
        state, 20.005, is_convergence_step=sampler.is_convergence_step(3)
    )
    self.assertEqual(status, early_stopping.EarlyStoppingStatus.CONVERGED)
    self.assertEqual(state.pass_losses, ())

  def test_non_finite_loss_diverges_immediately_single_step(self):
    stopper = early_stopping.EarlyStopper(
        enabled=True, atol=1e-6, rtol=1e-5, average_over_pass=False
    )
    initial_state = early_stopping.EarlyStoppingState(prev_loss=1.0)

    for bad_loss in (
        float("nan"),
        float("inf"),
        float("-inf"),
        jnp.asarray(float("nan")),
        jnp.asarray(float("inf")),
        jnp.asarray(float("-inf")),
    ):
      with self.subTest(bad_loss=bad_loss):
        next_state, status = stopper.update(
            initial_state, bad_loss, is_convergence_step=True
        )
        self.assertEqual(status, early_stopping.EarlyStoppingStatus.DIVERGED)
        self.assertEqual(next_state, early_stopping.EarlyStoppingState())

  def test_non_finite_loss_diverges_mid_pass_under_averaging(self):
    stopper = early_stopping.EarlyStopper(
        enabled=True, atol=1e-6, rtol=1e-5, average_over_pass=True
    )
    initial_state = early_stopping.EarlyStoppingState(
        prev_loss=5.0, pass_losses=(2.0,)
    )

    for bad_loss in (float("nan"), float("inf"), float("-inf")):
      with self.subTest(bad_loss=bad_loss):
        next_state, status = stopper.update(
            initial_state, bad_loss, is_convergence_step=False
        )
        self.assertEqual(status, early_stopping.EarlyStoppingStatus.DIVERGED)
        self.assertEqual(next_state, early_stopping.EarlyStoppingState())

  def test_non_finite_loss_diverges_end_of_pass_under_averaging(self):
    stopper = early_stopping.EarlyStopper(
        enabled=True, atol=1e-6, rtol=1e-5, average_over_pass=True
    )
    initial_state = early_stopping.EarlyStoppingState(
        prev_loss=5.0, pass_losses=(2.0,)
    )

    for bad_loss in (float("nan"), float("inf"), float("-inf")):
      with self.subTest(bad_loss=bad_loss):
        next_state, status = stopper.update(
            initial_state, bad_loss, is_convergence_step=True
        )
        self.assertEqual(status, early_stopping.EarlyStoppingStatus.DIVERGED)
        self.assertEqual(next_state, early_stopping.EarlyStoppingState())

  def test_non_finite_pass_mean_overflow_diverges(self):
    stopper = early_stopping.EarlyStopper(
        enabled=True, atol=1e-6, rtol=1e-5, average_over_pass=True
    )
    state = early_stopping.EarlyStoppingState(
        prev_loss=5.0, pass_losses=(1e308,)
    )

    next_state, status = stopper.update(state, 1e308, is_convergence_step=True)
    self.assertEqual(status, early_stopping.EarlyStoppingStatus.DIVERGED)
    self.assertEqual(next_state, early_stopping.EarlyStoppingState())


if __name__ == "__main__":
  absltest.main()
