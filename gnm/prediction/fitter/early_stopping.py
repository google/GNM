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

"""Early stopping state and convergence tracking for GNM fitting."""

import dataclasses
import enum
import math
from typing import Self

from gnm.prediction.fitter import sampling as sampling_module
import jaxtyping as jt


class EarlyStoppingStatus(enum.StrEnum):
  """Decision returned by `EarlyStopper.update`."""

  CONTINUE = "continue"
  CONVERGED = "converged"
  DIVERGED = "diverged"


@dataclasses.dataclass(frozen=True, kw_only=True)
class EarlyStoppingState:
  """Immutable state for tracking early stopping convergence across steps.

  Attributes:
    prev_loss: Loss value from the previous convergence evaluation, or None if
      no convergence evaluation has occurred yet.
    pass_losses: Accumulated step losses within the current chunk pass when
      `average_over_pass` is enabled.
  """

  prev_loss: float | None = None
  pass_losses: tuple[float, ...] = ()


@dataclasses.dataclass(frozen=True, kw_only=True)
class EarlyStopper:
  """Evaluates loss convergence criteria for optimization stages.

  Attributes:
    enabled: Whether early stopping checks are active.
    atol: Absolute loss change threshold for convergence.
    rtol: Relative loss change threshold for convergence.
    average_over_pass: Whether to average step losses over a full chunk pass
      before evaluating convergence.
  """

  enabled: bool = False
  atol: float = 1e-6
  rtol: float = 1e-5
  average_over_pass: bool = False

  @classmethod
  def from_stage_and_sampler(
      cls,
      *,
      enabled: bool,
      atol: float,
      rtol: float,
      sampler: sampling_module.Sampler,
  ) -> Self:
    """Constructs an EarlyStopper configured for a stage and sampler."""
    average_over_pass = (
        isinstance(sampler, sampling_module.ChunkSampler)
        and sampler.steps_per_chunk == 1
        and len(sampler.chunks) > 1
    )
    return cls(
        enabled=enabled,
        atol=atol,
        rtol=rtol,
        average_over_pass=average_over_pass,
    )

  def init(self) -> EarlyStoppingState:
    """Returns the initial early stopping state."""
    return EarlyStoppingState()

  def on_optimizer_reset(
      self,
      state: EarlyStoppingState,
  ) -> EarlyStoppingState:
    """Updates early stopping state when the optimizer state is reset."""
    if not self.average_over_pass:
      return dataclasses.replace(state, prev_loss=None)
    return state

  def update(
      self,
      state: EarlyStoppingState,
      loss: float | jt.Float[jt.Array, ""],
      *,
      is_convergence_step: bool,
  ) -> tuple[EarlyStoppingState, EarlyStoppingStatus]:
    """Updates state with `loss` and returns `(new_state, status)`.

    Skips host `float(loss)` conversion when `enabled` is `False` or when
    `not average_over_pass and not is_convergence_step`. Immediately returns
    `(EarlyStoppingState(), EarlyStoppingStatus.DIVERGED)` when `float(loss)`
    or the averaged pass loss is non-finite (`NaN`, `+inf`, `-inf`).

    Args:
      state: Current early stopping state.
      loss: Scalar loss value from the current optimization step.
      is_convergence_step: Whether this step is a convergence evaluation step.

    Returns:
      A tuple `(new_state, status)` with the updated state and decision.
    """
    if not self.enabled or (
        not self.average_over_pass and not is_convergence_step
    ):
      return state, EarlyStoppingStatus.CONTINUE

    loss_value = float(loss)
    if not math.isfinite(loss_value):
      return EarlyStoppingState(), EarlyStoppingStatus.DIVERGED

    if self.average_over_pass:
      updated_losses = state.pass_losses + (loss_value,)
      if not is_convergence_step:
        return (
            dataclasses.replace(state, pass_losses=updated_losses),
            EarlyStoppingStatus.CONTINUE,
        )
      current_loss = sum(updated_losses) / len(updated_losses)
      if not math.isfinite(current_loss):
        return EarlyStoppingState(), EarlyStoppingStatus.DIVERGED
      next_pass_losses: tuple[float, ...] = ()
    else:
      current_loss = loss_value
      next_pass_losses = state.pass_losses

    if state.prev_loss is not None and _is_converged(
        state.prev_loss,
        current_loss,
        atol=self.atol,
        rtol=self.rtol,
    ):
      return (
          EarlyStoppingState(
              prev_loss=state.prev_loss,
              pass_losses=next_pass_losses,
          ),
          EarlyStoppingStatus.CONVERGED,
      )

    return (
        EarlyStoppingState(
            prev_loss=current_loss,
            pass_losses=next_pass_losses,
        ),
        EarlyStoppingStatus.CONTINUE,
    )


def _is_converged(
    prev_loss: float,
    current_loss: float,
    *,
    atol: float,
    rtol: float,
) -> bool:
  """Returns whether the loss change satisfies atol or rtol convergence."""
  delta = abs(prev_loss - current_loss)
  return delta < atol or delta / max(abs(prev_loss), 1e-8) < rtol
