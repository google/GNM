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

"""Temporal smoothness loss terms for video fitting regularization."""

from collections.abc import Sequence

from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import reduce as reduce_module
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.losses import base
import jax
import jax.numpy as jnp
import jaxtyping as jt
import typeguard


@jt.jaxtyped(typechecker=typeguard.typechecked)
def temporal_difference_loss(
    sequence: jt.Float[jt.Array, "..."],
    order: int = 1,
    time_axis: int = 1,
    *,
    fps: float = 1.0,
    window_length: int | None = None,
    mask: jt.Bool[jt.Array, "..."] | jt.Float[jt.Array, "..."] | None = None,
    reduction: reduce_module.Reduction = reduce_module.Reduction.MEAN,
) -> jt.Float[jt.Array, "..."]:
  """Computes order-th temporal finite difference loss with reduction.

  Args:
    sequence: Tensor containing temporal dimension at time_axis.
    order: Order of finite difference (1 = velocity, 2 = acceleration).
    time_axis: Axis index of the temporal dimension.
    fps: Frames per second scaling multiplier.
    window_length: Optional odd window length for boxcar high-pass filtering.
    mask: Optional boolean or float mask array.
    reduction: Reduction mode applied to squared differences.

  Returns:
    Reduced finite difference loss.
  """
  norm_axis = time_axis % sequence.ndim
  num_frames = sequence.shape[norm_axis]
  if num_frames <= order:
    if reduction == reduce_module.Reduction.NONE:
      trailing_axes = tuple(range(norm_axis + 1, sequence.ndim))
      if trailing_axes:
        slice_seq = jnp.mean(sequence, axis=trailing_axes)
      else:
        slice_seq = sequence
      return jnp.zeros_like(jnp.take(slice_seq, jnp.array([0]), axis=norm_axis))
    return jnp.array(0.0, dtype=sequence.dtype)

  diff = jnp.diff(sequence, n=order, axis=norm_axis)

  if mask is not None:
    effective_mask = jnp.asarray(mask, dtype=jnp.bool_)
    if (
        norm_axis < effective_mask.ndim
        and effective_mask.shape[norm_axis] == num_frames
    ):
      effective_mask = _intersect_temporal_mask(
          effective_mask, order=order, axis=norm_axis
      )
    if (
        diff.ndim > 2
        and effective_mask.ndim > 2
        and diff.shape[2] == 1
        and effective_mask.shape[2] > 1
    ):
      effective_mask = jnp.any(effective_mask, axis=2, keepdims=True)
  else:
    effective_mask = None

  if window_length is not None and window_length > 1:
    diff = diff - _sliding_window_average(
        diff, window_length=window_length, axis=norm_axis, mask=effective_mask
    )
  if fps > 0.0:
    diff = diff * (float(fps) ** order)

  squared_diff = jnp.square(diff)

  if reduction == reduce_module.Reduction.NONE:
    masked_sq = reduce_module.reduce(
        squared_diff,
        mask=effective_mask,
        reduction=reduce_module.Reduction.NONE,
    )
    trailing_axes = tuple(range(norm_axis + 1, squared_diff.ndim))
    if trailing_axes:
      return jnp.mean(masked_sq, axis=trailing_axes)
    return masked_sq

  return reduce_module.reduce(
      squared_diff, mask=effective_mask, reduction=reduction
  )


@jt.jaxtyped(typechecker=typeguard.typechecked)
def temporal_rotation_loss(
    joint_transforms: jt.Float[jt.Array, "..."],
    order: int = 1,
    time_axis: int = 1,
    per_joint_weights: Sequence[float] | jt.Float[jt.Array, "J"] | None = None,
    *,
    mask: jt.Bool[jt.Array, "..."] | jt.Float[jt.Array, "..."] | None = None,
    reduction: reduce_module.Reduction = reduce_module.Reduction.MEAN,
) -> jt.Float[jt.Array, "..."]:
  """Computes order-th temporal finite difference loss on rotation matrices.

  Args:
    joint_transforms: Joint transform or rotation matrices of shape `(..., J, 3,
      3)` or `(..., J, 4, 4)`.
    order: Order of finite difference (`1` = velocity, `2` = acceleration).
    time_axis: Axis index corresponding to time.
    per_joint_weights: Optional per-joint scaling weights of length `J`.
    mask: Optional boolean or float validity mask broadcastable to the batch
      dimensions.
    reduction: Reduction mode applied across batch and joint dimensions.

  Returns:
    Reduced temporal rotation loss tensor.

  Raises:
    ValueError: If `joint_transforms` has `ndim < 3` or trailing dimensions
      are not `(3, 3)` or `(4, 4)`.
  """
  if joint_transforms.ndim < 3:
    raise ValueError(
        "joint_transforms must have ndim >= 3, but got ndim="
        f"{joint_transforms.ndim} with shape {joint_transforms.shape}."
    )
  trailing_matrix_shape = joint_transforms.shape[-2:]
  if trailing_matrix_shape not in ((3, 3), (4, 4)):
    raise ValueError(
        "joint_transforms trailing matrix dimensions must be (3, 3) or (4, 4),"
        f" but got {trailing_matrix_shape}."
    )
  rotation_matrices = joint_transforms[..., :3, :3]
  norm_axis = time_axis % rotation_matrices.ndim
  num_frames = rotation_matrices.shape[norm_axis]
  if num_frames <= order:
    if reduction == reduce_module.Reduction.NONE:
      placeholder_error = jnp.zeros(
          rotation_matrices.shape[:-2], dtype=rotation_matrices.dtype
      )
      if placeholder_error.ndim > norm_axis + 1:
        placeholder_error = jnp.mean(placeholder_error, axis=-1)
      return jnp.take(placeholder_error, jnp.array([0]), axis=norm_axis)
    return jnp.array(0.0, dtype=rotation_matrices.dtype)

  difference_tensor = jnp.diff(rotation_matrices, n=order, axis=norm_axis)
  per_joint_error = jnp.mean(jnp.square(difference_tensor), axis=(-2, -1))
  if per_joint_weights is not None:
    weights_tensor = jnp.asarray(
        per_joint_weights, dtype=rotation_matrices.dtype
    )
    per_joint_error = per_joint_error * weights_tensor

  if mask is not None:
    effective_mask = jnp.asarray(mask, dtype=jnp.bool_)
    if (
        norm_axis < effective_mask.ndim
        and effective_mask.shape[norm_axis] == num_frames
    ):
      effective_mask = _intersect_temporal_mask(
          effective_mask, order=order, axis=norm_axis
      )
    if (
        per_joint_error.ndim > 2
        and effective_mask.ndim > 2
        and per_joint_error.shape[2] == 1
        and effective_mask.shape[2] > 1
    ):
      effective_mask = jnp.any(effective_mask, axis=2, keepdims=True)
  else:
    effective_mask = None

  if reduction == reduce_module.Reduction.NONE:
    masked_error = reduce_module.reduce(
        per_joint_error,
        mask=effective_mask,
        reduction=reduce_module.Reduction.NONE,
    )
    if masked_error.ndim > norm_axis + 1:
      return jnp.mean(masked_error, axis=-1)
    return masked_error

  return reduce_module.reduce(
      per_joint_error, mask=effective_mask, reduction=reduction
  )


@pytree.pytree_dataclass
class TemporalLoss(base.LossTerm):
  """Order-th temporal finite-difference smoothness loss on a sequence.

  Attributes:
    weight: Loss term scale multiplier.
    name: Identifier name for loss tracking.
    sequence: Routing key for parameter sequence tensor.
    mask: Optional routing key for validity mask.
    order: Order of finite difference (1 = velocity, 2 = acceleration).
    time_axis: Axis index for the time dimension (default 1 for (P, F, ...)).
    window_length: Optional sliding window length for boxcar high-pass filter.
    fps: Frames per second scaling factor.
    reduction: Reduction mode applied to computed residuals.
  """

  weight: float = 1.0
  name: str = pytree.field(default="temporal_loss", pytree_node=False)
  sequence: routing.Key[jt.Float[jt.Array, "..."]] = routing.key(
      "parameters.gnm.expression.value"
  )
  mask: routing.Key[jt.Bool[jt.Array, "..."]] | None = routing.key(
      "collection.mask", optional=True
  )
  order: int = pytree.field(default=1, pytree_node=False)
  time_axis: int = pytree.field(default=1, pytree_node=False)
  window_length: int | None = pytree.field(default=None, pytree_node=False)
  fps: float = pytree.field(default=1.0, pytree_node=False)
  reduction: reduce_module.Reduction = pytree.field(
      default=reduce_module.Reduction.MEAN, pytree_node=False
  )

  def __call__(
      self,
      *,
      sequence: jt.Float[jt.Array, "..."],
      mask: jt.Bool[jt.Array, "..."] | None = None,
  ) -> jt.Float[jt.Array, ""]:
    """Evaluates the temporal smoothness loss."""
    loss_value = temporal_difference_loss(
        sequence,
        order=self.order,
        time_axis=self.time_axis,
        fps=self.fps,
        window_length=self.window_length,
        mask=mask,
        reduction=self.reduction,
    )
    return jnp.where(
        self.weight > 0.0,
        self.weight * loss_value,
        jnp.zeros_like(loss_value),
    )


@pytree.pytree_dataclass
class TemporalVertexVelocityLoss(base.LossTerm):
  """Velocity smoothness loss evaluated on reconstructed expression vertices.

  Attributes:
    weight: Loss term scale multiplier.
    name: Identifier name for loss tracking.
    weight_name: Name of the weight key for configuration overrides.
    vertices: Routing key for reconstructed vertices.
    mask: Optional routing key for validity mask.
    order: Order of finite difference (default 1 for velocity).
    time_axis: Axis index for the time dimension.
    window_length: Optional sliding window length for boxcar high-pass filter.
    fps: Frames per second scaling factor.
    reduction: Reduction mode applied to computed residuals.
  """

  weight: float = 5e4
  name: str = pytree.field(
      default="temporal_vertex_velocity", pytree_node=False
  )
  weight_name: str | None = pytree.field(
      default="temporal_vertices", pytree_node=False
  )
  vertices: routing.Key[jt.Float[jt.Array, "... V 3"]] = routing.key(
      "forward_output.gnm_output.just_expression_vertices"
  )
  mask: routing.Key[jt.Bool[jt.Array, "..."]] | None = routing.key(
      "collection.mask", optional=True
  )
  order: int = pytree.field(default=1, pytree_node=False)
  time_axis: int = pytree.field(default=1, pytree_node=False)
  window_length: int | None = pytree.field(default=None, pytree_node=False)
  fps: float = pytree.field(default=1.0, pytree_node=False)
  reduction: reduce_module.Reduction = pytree.field(
      default=reduce_module.Reduction.MEAN, pytree_node=False
  )

  def __call__(
      self,
      *,
      vertices: jt.Float[jt.Array, "... V 3"],
      mask: jt.Bool[jt.Array, "..."] | None = None,
  ) -> jt.Float[jt.Array, ""]:
    """Evaluates the vertex velocity loss."""
    loss_val = temporal_difference_loss(
        jnp.asarray(vertices),
        order=self.order,
        time_axis=self.time_axis,
        fps=self.fps,
        window_length=self.window_length,
        mask=mask,
        reduction=self.reduction,
    )
    return jnp.where(
        self.weight > 0.0,
        self.weight * loss_val,
        jnp.zeros_like(loss_val),
    )


@pytree.pytree_dataclass
class TemporalVertexAccelerationLoss(TemporalVertexVelocityLoss):
  """Second-order acceleration loss on reconstructed expression vertices.

  Attributes:
    weight: Loss term scale multiplier.
    name: Identifier name for loss tracking.
    weight_name: Name of the weight key for configuration overrides.
    vertices: Routing key for reconstructed vertices.
    mask: Optional routing key for validity mask.
    order: Order of finite difference (default 2 for acceleration).
    time_axis: Axis index for the time dimension.
    window_length: Optional sliding window length for high-pass filtering.
    fps: Frames per second scaling factor.
    reduction: Reduction mode applied to computed residuals.
  """

  weight: float = 5e4
  name: str = pytree.field(
      default="temporal_vertex_acceleration", pytree_node=False
  )
  weight_name: str | None = pytree.field(
      default="temporal_vertices", pytree_node=False
  )
  order: int = pytree.field(default=2, pytree_node=False)


@pytree.pytree_dataclass
class TemporalRotationLoss(base.LossTerm):
  """Order-th temporal finite-difference loss on joint rotation matrices.

  Attributes:
    weight: Loss term scale multiplier.
    name: Identifier name for loss tracking.
    joint_transforms: Routing key for joint transform matrices.
    mask: Optional routing key for validity mask.
    order: Order of finite difference (1 = velocity, 2 = acceleration).
    time_axis: Axis index for the time dimension (default 1 for (P, F, ...)).
    per_joint_weights: Optional tuple of weights per joint.
    reduction: Reduction mode applied to computed residuals.
  """

  weight: float = 1.0
  name: str = pytree.field(default="pose_temporal", pytree_node=False)
  joint_transforms: routing.Key[jt.Float[jt.Array, "... J 4 4"]] = routing.key(
      "forward_output.gnm_output.joint_transforms"
  )
  mask: routing.Key[jt.Bool[jt.Array, "..."]] | None = routing.key(
      "collection.mask", optional=True
  )
  order: int = pytree.field(default=1, pytree_node=False)
  time_axis: int = pytree.field(default=1, pytree_node=False)
  per_joint_weights: tuple[float, ...] | None = pytree.field(
      default=None, pytree_node=False
  )
  reduction: reduce_module.Reduction = pytree.field(
      default=reduce_module.Reduction.MEAN, pytree_node=False
  )

  def __post_init__(self) -> None:
    super().__post_init__()
    if self.per_joint_weights is not None:
      object.__setattr__(
          self,
          "per_joint_weights",
          tuple(float(weight_val) for weight_val in self.per_joint_weights),
      )

  def __call__(
      self,
      *,
      joint_transforms: jt.Float[jt.Array, "... J 4 4"],
      mask: jt.Bool[jt.Array, "..."] | None = None,
  ) -> jt.Float[jt.Array, ""]:
    """Evaluates the temporal rotation loss."""
    loss_value = temporal_rotation_loss(
        jnp.asarray(joint_transforms),
        order=self.order,
        time_axis=self.time_axis,
        per_joint_weights=self.per_joint_weights,
        mask=mask,
        reduction=self.reduction,
    )
    return jnp.where(
        self.weight > 0.0,
        self.weight * loss_value,
        jnp.zeros_like(loss_value),
    )


def _sliding_window_average(
    values: jt.Float[jt.Array, "*batch"],
    *,
    window_length: int,
    axis: int = 1,
    mask: jt.Bool[jt.Array, "..."] | None = None,
) -> jt.Float[jt.Array, "*batch"]:
  """Applies a reflect-padded 1D boxcar filter along `axis`.

  With a `mask`, every run of consecutive valid entries along `axis` is
  filtered as a sequence of its own, so valid entries do not depend on masked
  ones.
  """
  if window_length < 1:
    raise ValueError(f"window_length must be >= 1, got {window_length}.")
  if window_length > 1 and window_length % 2 == 0:
    raise ValueError(
        f"window_length must be odd when > 1, got {window_length}."
    )
  normalized_axis = axis % values.ndim
  num_frames = values.shape[normalized_axis]
  if window_length == 1 or num_frames <= 1:
    return values

  half_window = min(window_length // 2, num_frames - 1)
  if mask is not None:
    return _masked_sliding_window_average(
        values, mask, half_window=half_window, axis=normalized_axis
    )
  effective_window_length = 2 * half_window + 1

  pad_widths = [(0, 0)] * values.ndim
  pad_widths[normalized_axis] = (half_window, half_window)
  padded = jnp.pad(values, pad_widths, mode="reflect")
  window_offsets = jnp.arange(effective_window_length)

  def _slice_at_offset(offset: jt.Array) -> jt.Array:
    return jax.lax.dynamic_slice_in_dim(
        padded,
        start_index=offset,
        slice_size=num_frames,
        axis=normalized_axis,
    )

  stacked_windows = jax.vmap(_slice_at_offset)(window_offsets)
  return jnp.mean(stacked_windows, axis=0)


def _masked_sliding_window_average(
    values: jt.Float[jt.Array, "*batch"],
    mask: jt.Bool[jt.Array, "..."],
    *,
    half_window: int,
    axis: int,
) -> jt.Float[jt.Array, "*batch"]:
  """Applies the boxcar filter to each run of valid entries along `axis`."""
  num_frames = values.shape[axis]
  frame_shape = [1] * values.ndim
  frame_shape[axis] = num_frames
  frames = jnp.arange(num_frames).reshape(frame_shape)
  valid = jnp.expand_dims(mask, axis=tuple(range(mask.ndim, values.ndim)))
  # First and last frame of the run of valid entries containing each frame.
  run_start = jax.lax.cummax(jnp.where(valid, -1, frames), axis=axis) + 1
  run_end = (
      jax.lax.cummin(
          jnp.where(valid, num_frames, frames), axis=axis, reverse=True
      )
      - 1
  )
  run_half_window = jnp.clip(run_end - run_start, 0, half_window)

  window_sum = jnp.zeros_like(values)
  for offset in range(-half_window, half_window + 1):
    position = frames + offset
    reflected = jnp.where(
        position < run_start,
        2 * run_start - position,
        jnp.where(position > run_end, 2 * run_end - position, position),
    )
    window_values = jnp.take_along_axis(
        values, jnp.clip(reflected, 0, num_frames - 1), axis=axis
    )
    window_sum = window_sum + jnp.where(
        abs(offset) <= run_half_window, window_values, 0.0
    )
  return window_sum / (2 * run_half_window + 1)


def _intersect_temporal_mask(
    mask: jt.Bool[jt.Array, "..."],
    order: int,
    axis: int,
) -> jt.Bool[jt.Array, "..."]:
  """Intersects boolean validity mask over consecutive temporal steps."""
  norm_axis = axis % mask.ndim
  for _ in range(order):
    mask = jnp.take(
        mask, jnp.arange(1, mask.shape[norm_axis]), axis=norm_axis
    ) & jnp.take(mask, jnp.arange(0, mask.shape[norm_axis] - 1), axis=norm_axis)
  return mask
