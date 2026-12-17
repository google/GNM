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

"""Fitting result and step output data structures for GNM fitting."""

from collections.abc import Mapping
import dataclasses

from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pytree
import immutabledict
import jaxtyping as jt


@pytree.pytree_dataclass
class StepOutput(pytree.PyTreeNode):
  """Output container for a single optimization step.

  Attributes:
    parameters: Updated fitting parameters after the optimization step.
    losses: Dictionary of individual scalar loss components.
    total_loss: Total combined scalar loss for the step.
    metrics: Dictionary of auxiliary evaluation metrics computed at this step.
    step: Step index.
  """

  parameters: param_module.FittingParameters
  losses: dict[str, jt.Float[jt.Array, ""]]
  total_loss: jt.Float[jt.Array, ""]
  metrics: dict[str, jt.Float[jt.Array, ""]] = dataclasses.field(
      default_factory=dict
  )
  step: int = 0


@pytree.pytree_dataclass
class StageFittingResult(pytree.PyTreeNode):
  """Container for the output of an individual optimization stage.

  Attributes:
    parameters: Optimized fitting parameters at the end of the stage.
    final_losses: Mapping of loss term names to final scalar loss values.
    num_steps_executed: Total number of optimization steps executed.
    converged: Whether optimization terminated early due to convergence.
    final_metrics: Mapping of metric names to final scalar values.
  """

  parameters: param_module.FittingParameters
  final_losses: Mapping[str, float] = pytree.field(
      default_factory=immutabledict.immutabledict, pytree_node=False
  )
  num_steps_executed: int = pytree.field(default=0, pytree_node=False)
  converged: bool = pytree.field(default=False, pytree_node=False)
  final_metrics: Mapping[str, float] = pytree.field(
      default_factory=immutabledict.immutabledict, pytree_node=False
  )

  def __post_init__(self) -> None:
    object.__setattr__(
        self, "final_losses", immutabledict.immutabledict(self.final_losses)
    )
    object.__setattr__(
        self, "final_metrics", immutabledict.immutabledict(self.final_metrics)
    )

  @property
  def final_loss(self) -> float:
    """Returns the total loss or first available loss value."""
    if "total" in self.final_losses:
      return self.final_losses["total"]
    if self.final_losses:
      return next(iter(self.final_losses.values()))
    return 0.0
