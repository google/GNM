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

"""Reduction operations with mask broadcasting and numerical safeguards."""

import enum
from typing import TypeAlias

import jax.numpy as jnp
import jaxtyping as jt
import typeguard


class Reduction(enum.StrEnum):
  """Reduction strategy for loss and metric arrays."""

  NONE = "none"
  SUM = "sum"
  MEAN = "mean"


AxisSpec: TypeAlias = int | tuple[int, ...] | None


@jt.jaxtyped(typechecker=typeguard.typechecked)
def reduce(
    values: jt.Float[jt.Array, "..."],
    mask: jt.Bool[jt.Array, "..."] | jt.Float[jt.Array, "..."] | None = None,
    reduction: Reduction | str = Reduction.MEAN,
    axis: AxisSpec = None,
    epsilon: float = 1e-12,
) -> jt.Float[jt.Array, "..."]:
  """Reduces `values` with optional trailing-broadcast `mask` weighting.

  Args:
    values: Input array of values to reduce.
    mask: Optional boolean or float mask array broadcastable to `values`.
    reduction: Reduction mode (NONE, SUM, or MEAN).
    axis: Optional axis or axes along which reduction is performed.
    epsilon: Numerical floor for the denominator in MEAN reduction.

  Returns:
    Reduced array according to the specified reduction strategy.

  Raises:
    ValueError: If `mask.ndim > values.ndim`, `mask` cannot broadcast to
      `values.shape`, or `reduction` is unsupported.
  """
  try:
    reduction = Reduction(reduction)
  except ValueError as err:
    raise ValueError(f"Unsupported reduction: {reduction}") from err

  values_dtype = (
      values.dtype
      if jnp.issubdtype(values.dtype, jnp.floating)
      else jnp.result_type(values.dtype, jnp.float32)
  )

  if mask is None:
    if reduction == Reduction.NONE:
      return values
    if reduction == Reduction.SUM:
      return jnp.sum(values, axis=axis)
    return jnp.mean(values, axis=axis)

  if mask.ndim > values.ndim:
    raise ValueError(
        f"mask ndim ({mask.ndim}) cannot exceed values ndim ({values.ndim})."
    )

  if mask.ndim < values.ndim:
    mask = jnp.expand_dims(mask, axis=tuple(range(mask.ndim, values.ndim)))

  for mask_dim, val_dim in zip(mask.shape, values.shape):
    if mask_dim != 1 and mask_dim != val_dim:
      raise ValueError(
          f"Cannot broadcast mask with shape {mask.shape} to values shape"
          f" {values.shape}."
      )

  mask = jnp.broadcast_to(mask, values.shape)
  active_mask = mask if mask.dtype == jnp.bool_ else (mask > 0)
  safe_values = jnp.where(active_mask, values, 0.0)
  mask_float = jnp.where(active_mask, mask.astype(values_dtype), 0.0)
  masked_values = safe_values * mask_float

  if reduction == Reduction.NONE:
    return masked_values
  if reduction == Reduction.SUM:
    return jnp.sum(masked_values, axis=axis)
  numerator = jnp.sum(masked_values, axis=axis)
  denominator = jnp.sum(mask_float, axis=axis)
  denominator = jnp.maximum(denominator, epsilon)
  # The floor can round to zero in low precision (for example float16).
  # A zero total weight has zero numerator, so use a neutral divisor there.
  denominator = jnp.where(
      denominator == 0, jnp.ones_like(denominator), denominator
  )
  return numerator / denominator
