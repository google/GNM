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

"""Base interfaces and composite containers for evaluation metrics."""

import abc

from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.losses import base as losses_context
import jax.numpy as jnp
import jaxtyping as jt


@pytree.pytree_dataclass
class Metric(routing.RoutedDataclass, abc.ABC):
  """Abstract base interface for evaluation metrics.

  Attributes:
    name: Human-readable diagnostic identifier for this metric.
    enabled: Static flag indicating whether this metric is active.
  """

  name: str = pytree.field(default="metric", pytree_node=False)
  enabled: bool = pytree.field(default=True, pytree_node=False)

  @abc.abstractmethod
  def evaluate(
      self,
      parameters: param_module.FittingParameters,
      context: losses_context.FittingContext,
  ) -> jt.Float[jt.Array, ""]:
    """Evaluates the scalar metric value on the given parameters and context."""
    ...

  def __call__(
      self,
      parameters: (
          param_module.FittingParameters | losses_context.FittingContext
      ),
      context: losses_context.FittingContext | None = None,
  ) -> jt.Float[jt.Array, ""]:
    """Evaluates the scalar metric value or returns 0 if disabled."""
    if not self.enabled:
      return jnp.zeros((), dtype=jnp.float32)
    if context is None:
      # Backward-compatible call metric(context)
      if isinstance(parameters, losses_context.FittingContext):
        actual_context = parameters
        actual_parameters = actual_context.parameters
      else:
        raise ValueError(
            "When context is None, parameters must be a FittingContext."
        )
      return self.evaluate(parameters=actual_parameters, context=actual_context)
    if isinstance(parameters, losses_context.FittingContext):
      actual_parameters = parameters.parameters
    else:
      actual_parameters = parameters
    return self.evaluate(parameters=actual_parameters, context=context)
