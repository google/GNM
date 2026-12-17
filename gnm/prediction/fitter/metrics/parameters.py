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

"""Parameter norm metrics for monitoring parameter magnitudes during fitting."""

from gnm.prediction.fitter import math as fitting_math
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import reduce as reduce_module
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.losses import context as context_module
from gnm.prediction.fitter.metrics import base as base_module
import jax.numpy as jnp
import jaxtyping as jt


@pytree.pytree_dataclass
class ParameterNorm(base_module.Metric):
  """Computes mean L2 norm of a routed parameter tensor across active slices.

  Attributes:
    name: Metric diagnostic identifier.
    param_key: Routing key targeting the parameter tensor to measure.
    mask_key: Optional routing key targeting observation mask.
    reduction: Reduction mode to apply across active slices.
  """

  name: str = pytree.field(default="parameter_norm", pytree_node=False)
  param_key: routing.Key[object] = routing.key(
      "parameters.gnm.expression.value",
      access=routing.Access.READ,
  )
  mask_key: routing.Key[object] | None = routing.key(
      "collection.mask",
      access=routing.Access.READ,
      optional=True,
  )
  reduction: reduce_module.Reduction = pytree.field(
      default=reduce_module.Reduction.MEAN, pytree_node=False
  )

  def evaluate(
      self,
      parameters: param_module.FittingParameters,
      context: context_module.FittingContext,
  ) -> jt.Float[jt.Array, ""]:
    """Evaluates the parameter norm metric across active observation slices."""
    try:
      param_val = pytree.get_by_path(context, self.param_key.path)
    except KeyError:
      param_val = pytree.get_by_path(parameters, self.param_key.path)

    if isinstance(param_val, parameter_container.Parameter):
      param_val = param_val.value

    param_array = jnp.asarray(param_val)
    norms = jnp.asarray(fitting_math.safe_norm(param_array, axis=-1))

    mask = None
    if self.mask_key is not None:
      try:
        mask = pytree.get_by_path(context, self.mask_key.path)
      except KeyError:
        mask = None

    if mask is not None:
      mask_arr = jnp.asarray(mask, dtype=jnp.bool_)
      collapse_axes = tuple(
          axis
          for axis in range(min(3, mask_arr.ndim, norms.ndim))
          if norms.shape[axis] == 1 and mask_arr.shape[axis] > 1
      )
      if collapse_axes:
        mask_arr = jnp.any(mask_arr, axis=collapse_axes, keepdims=True)
      mask = mask_arr

    return reduce_module.reduce(norms, mask=mask, reduction=self.reduction)


def build_default_parameter_metrics() -> tuple[ParameterNorm, ...]:
  """Builds default L2 norm metrics for identity, expression, and pose."""
  return (
      ParameterNorm(
          name="identity_norm",
          param_key=routing.Key(
              "parameters.gnm.identity.value",
              access=routing.Access.READ,
          ),
      ),
      ParameterNorm(
          name="expression_norm",
          param_key=routing.Key(
              "parameters.gnm.expression.value",
              access=routing.Access.READ,
          ),
      ),
      ParameterNorm(
          name="rotations_norm",
          param_key=routing.Key(
              "parameters.gnm.rotations.value",
              access=routing.Access.READ,
          ),
      ),
      ParameterNorm(
          name="translation_norm",
          param_key=routing.Key(
              "parameters.gnm.translation.value",
              access=routing.Access.READ,
          ),
      ),
  )
