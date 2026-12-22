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

"""JIT-compiled Optax optimizer engine and stage configuration."""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import functools
from typing import Final, ParamSpec, TypeAlias, TypeVar, cast

from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import forward as forward_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import results as results_module
from gnm.prediction.fitter import sampling as sampling_module
from gnm.prediction.fitter.losses import base as base_losses
from gnm.prediction.fitter.losses import composite
from gnm.prediction.fitter.losses import context as context_module
from gnm.prediction.fitter.losses import kernels
from gnm.prediction.fitter.metrics import base as metrics_module
import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np
import optax

OptimizerFactory: TypeAlias = Callable[
    [optax.ScalarOrSchedule], optax.GradientTransformation
]
OptimizerSpec: TypeAlias = optax.GradientTransformation | OptimizerFactory
StageOverrideLeaf: TypeAlias = float | int | bool | str | kernels.Robustifier
StageOverrideValue: TypeAlias = (
    StageOverrideLeaf | Mapping[str, StageOverrideLeaf]
)

CompiledStepFn: TypeAlias = Callable[
    [
        tuple[object, ...],
        param_module.FittingParameters,
        optax.OptState,
        int,
        sampling_module.SampledIndices | None,
    ],
    tuple[results_module.StepOutput, optax.OptState],
]

_P = ParamSpec("_P")
_R = TypeVar("_R")
_MAX_BATCH_AXES: Final[int] = 3


@dataclasses.dataclass(frozen=True, kw_only=True)
class StageConfig:
  """Configuration for a single optimization stage.

  Attributes:
    name: Human-readable identifier name for the stage.
    num_steps: Number of optimization steps to execute in this stage.
    learning_rate: Base learning rate or schedule for stage gradient descent.
    optimizer: Optax gradient transformation or factory callable.
    sampler: Frame/view/person sampling strategy for the stage.
    early_stopping: Whether to enable convergence-based early stopping.
    convergence_atol: Absolute loss tolerance threshold for early stopping.
    convergence_rtol: Relative loss tolerance threshold for early stopping.
    overrides: Dot-path overrides for stage loss and parameter configuration.
    disabled_terms: Sequence of loss term names to disable during this stage.
    trainable_keys: Optional sequence of parameter path patterns to train.
  """

  name: str = "stage"
  num_steps: int = 100
  learning_rate: optax.ScalarOrSchedule = 2e-3
  optimizer: OptimizerSpec = optax.amsgrad
  sampler: sampling_module.Sampler = dataclasses.field(
      default_factory=sampling_module.IdentitySampler
  )
  early_stopping: bool = False
  convergence_atol: float = 1e-6
  convergence_rtol: float = 1e-5
  overrides: Mapping[str, StageOverrideValue] = dataclasses.field(
      default_factory=dict
  )
  disabled_terms: Sequence[str] = ()
  trainable_keys: Sequence[str] | None = None

  def get_optimizer(self) -> optax.GradientTransformation:
    """Returns the configured Optax gradient transformation."""
    if isinstance(self.optimizer, optax.GradientTransformation):
      return self.optimizer
    return self.optimizer(self.learning_rate)


def freeze_zero_grads(
    inner_optimizer: optax.GradientTransformation,
) -> optax.GradientTransformation:
  """Wraps an Optax transformation to freeze zero-gradient parameter slices.

  Applies `inner_optimizer` independently to each parameter leaf across its
  leading batch slice axes using `jax.vmap`. Zero-gradient slices neither drift
  nor advance their per-slice optimizer state (including step counters `count`
  and moment estimates `mu`, `nu`, `nu_max`).

  Args:
    inner_optimizer: Optax transformation to wrap.

  Returns:
    Wrapped transformation that preserves zero-gradient slices and tracks
    optimizer state per parameter slice.
  """

  def init_fn(params: optax.Params) -> optax.OptState:
    param_leaves = jax.tree.leaves(params, is_leaf=_is_param_or_masked_leaf)
    return tuple(
        _init_parameter_leaf(inner_optimizer, leaf) for leaf in param_leaves
    )

  def update_fn(
      updates: optax.Updates,
      state: optax.OptState,
      params: optax.Params | None = None,
  ) -> tuple[optax.Updates, optax.OptState]:
    treedef = jax.tree.structure(updates, is_leaf=_is_param_or_masked_leaf)
    update_leaves = treedef.flatten_up_to(updates)
    state_leaves = cast(tuple[optax.OptState, ...], state)
    if params is not None:
      parameter_leaves = treedef.flatten_up_to(params)
    else:
      parameter_leaves = [None] * len(update_leaves)

    masked_update_leaves = []
    frozen_state_leaves = []
    for gradient_leaf, leaf_state, parameter_leaf in zip(
        update_leaves, state_leaves, parameter_leaves, strict=True
    ):
      masked_update, frozen_leaf_state = _update_parameter_leaf(
          inner_optimizer, gradient_leaf, leaf_state, parameter_leaf
      )
      masked_update_leaves.append(masked_update)
      frozen_state_leaves.append(frozen_leaf_state)
    return (
        jax.tree.unflatten(treedef, masked_update_leaves),
        tuple(frozen_state_leaves),
    )

  return optax.GradientTransformation(init_fn, update_fn)


def validate_stage_config(
    stage_config: StageConfig,
    *,
    losses: Sequence[base_losses.LossTerm],
    params: param_module.FittingParameters,
    strict_disabled_terms: bool = True,
) -> None:
  """Validates `stage_config.overrides` and `stage_config.disabled_terms`.

  Args:
    stage_config: Configuration for the optimization stage.
    losses: Sequence of loss terms available to the fitter.
    params: Fitting parameters container for validating parameter paths.
    strict_disabled_terms: If `True`, require every entry in
      `stage_config.disabled_terms` to match a loss term `name` or
      `weight_name`.

  Raises:
    ValueError: If `strict_disabled_terms` is `True` and any entry in
      `disabled_terms` matches no loss term `name` or `weight_name`; if any key
      in `overrides` matches neither a loss term nor a parameter path on
      `params`; or if a parameter override path does not end with `.optimize`.
  """
  if strict_disabled_terms and stage_config.disabled_terms:
    unknown_disabled = composite.find_unknown_disabled_terms(
        losses, stage_config.disabled_terms
    )
    if unknown_disabled:
      formatted_unknown = ", ".join(repr(name) for name in unknown_disabled)
      raise ValueError(
          f"Stage {stage_config.name!r} has unknown disabled_terms:"
          f" {formatted_unknown}."
      )

  if stage_config.overrides:
    matched_loss_keys = composite.matched_loss_override_keys(
        losses, stage_config.overrides
    )
    unknown_override_keys: list[str] = []
    non_optimize_param_keys: list[str] = []
    for key in stage_config.overrides:
      if key in matched_loss_keys:
        continue
      if not pytree.has_path(params, key):
        unknown_override_keys.append(key)
      else:
        parts = pytree.parse_path(key)
        if not parts or parts[-1] != "optimize":
          non_optimize_param_keys.append(key)

    if non_optimize_param_keys:
      formatted_non_opt = ", ".join(
          repr(key) for key in sorted(non_optimize_param_keys)
      )
      raise ValueError(
          f"Stage {stage_config.name!r} overrides parameter paths that do not"
          " end with '.optimize' (only `.optimize` flags can be overridden in"
          f" StageConfig.overrides): {formatted_non_opt}."
      )
    if unknown_override_keys:
      formatted_unknown = ", ".join(
          repr(key) for key in sorted(unknown_override_keys)
      )
      raise ValueError(
          f"Stage {stage_config.name!r} has unknown override keys:"
          f" {formatted_unknown}."
      )


def apply_stage_parameter_overrides(
    params: param_module.FittingParameters,
    stage_config: StageConfig,
) -> param_module.FittingParameters:
  """Applies stage parameter `.optimize` overrides to `params`.

  Args:
    params: Current fitting parameters.
    stage_config: Configuration for the optimization stage containing overrides.

  Returns:
    Updated FittingParameters with `.optimize` flags applied.

  Raises:
    ValueError: If an override key resolves on `params` to a field other than
      `.optimize`.
  """
  if not stage_config.overrides:
    return params

  param_overrides: dict[str, StageOverrideValue] = {}
  for key, value in stage_config.overrides.items():
    try:
      pytree.get_by_path(params, key)
    except (KeyError, AttributeError, TypeError):
      continue
    parts = pytree.parse_path(key)
    if not parts or parts[-1] != "optimize":
      raise ValueError(
          f"Stage {stage_config.name!r} parameter override {key!r} must end"
          " with '.optimize'; only `.optimize` flags can be overridden in"
          " StageConfig.overrides."
      )
    param_overrides[key] = value

  if not param_overrides:
    return params
  return pytree.replace_by_path(params, param_overrides)


def create_param_labels(
    *,
    stage_config: StageConfig,
    params: param_module.FittingParameters,
) -> optax.Params:
  """Builds the `"train"` / `"freeze"` Optax parameter label tree."""
  configured_params = apply_stage_parameter_overrides(params, stage_config)
  if isinstance(configured_params, parameter_container.ParameterContainer):
    optimize_mask = configured_params.create_mask(
        trainable_keys=stage_config.trainable_keys
    )
  else:
    optimize_mask = param_module.optimize_mask_from_parameter_tree(
        configured_params
    )
  return jax.tree.unflatten(
      jax.tree.structure(params),
      [
          "train" if is_active else "freeze"
          for is_active in jax.tree.leaves(optimize_mask)
      ],
  )


def create_stage_optimizer(
    *,
    stage_config: StageConfig,
    params: param_module.FittingParameters,
) -> optax.GradientTransformation:
  """Builds a masked Optax gradient transformation with zero-gradient freezing.

  Args:
    stage_config: Configuration for the optimization stage.
    params: Current fitting parameters to determine the freeze mask.

  Returns:
    An Optax GradientTransformation masked by parameter active flags and
    `trainable_keys`, wrapped with `freeze_zero_grads`.
  """
  inner_optimizer = freeze_zero_grads(stage_config.get_optimizer())
  param_labels = create_param_labels(stage_config=stage_config, params=params)
  return optax.multi_transform(
      {"train": inner_optimizer, "freeze": optax.set_to_zero()},
      param_labels=param_labels,
  )


def split_collection_arrays(
    collection: collection_module.Collection,
) -> tuple[
    jax.tree_util.PyTreeDef,
    tuple[bool, ...],
    tuple[object, ...],
    tuple[object, ...],
]:
  """Splits a collection PyTree into static structure/leaves and array leaves.

  Args:
    collection: Observation collection to partition.

  Returns:
    A tuple `(treedef, is_array_flags, static_leaves, array_leaves)` where
    `array_leaves` contains all JAX/NumPy array leaves in traversal order and
    `static_leaves` contains all non-array leaves in traversal order.
  """
  leaves, treedef = jax.tree_util.tree_flatten(collection)
  is_array_flags: list[bool] = []
  static_leaves: list[object] = []
  array_leaves: list[object] = []
  for leaf in leaves:
    if isinstance(leaf, (jax.Array, np.ndarray)):
      is_array_flags.append(True)
      array_leaves.append(leaf)
    else:
      is_array_flags.append(False)
      static_leaves.append(leaf)
  return (
      treedef,
      tuple(is_array_flags),
      tuple(static_leaves),
      tuple(array_leaves),
  )


def _unflatten_collection(
    treedef: jax.tree_util.PyTreeDef,
    is_array_flags: tuple[bool, ...],
    static_leaves: tuple[object, ...],
    array_leaves: tuple[object, ...],
) -> collection_module.Collection:
  """Rebuilds a collection PyTree from partitioned static and array leaves."""
  static_iter = iter(static_leaves)
  array_iter = iter(array_leaves)
  rebuilt_leaves = [
      next(array_iter) if is_array else next(static_iter)
      for is_array in is_array_flags
  ]
  return jax.tree_util.tree_unflatten(treedef, rebuilt_leaves)


def _evaluate_loss_for_collection(
    *,
    forward_fn: forward_module.ForwardFn,
    losses: tuple[base_losses.LossTerm, ...],
    collection: collection_module.Collection,
    eval_params: param_module.FittingParameters,
    sampled_indices: sampling_module.SampledIndices | None = None,
    step_index: int = 0,
) -> tuple[
    jt.Float[jt.Array, ""],
    tuple[
        dict[str, jt.Float[jt.Array, ""]],
        forward_module.ForwardOutput,
        context_module.FittingContext,
    ],
]:
  """Evaluates forward pass, context, and losses on an optional slice."""
  sampled_params = eval_params[sampled_indices]
  sampled_collection = collection[sampled_indices]
  broadcast_params = sampled_params.broadcast_to(
      sampled_collection.batch_shape
  )

  forward_out = forward_fn(broadcast_params, sampled_collection)

  fitting_context = context_module.FittingContext(
      collection=sampled_collection,
      parameters=broadcast_params,
      forward_output=forward_out,
      step=step_index,
  )
  loss_output = composite.compute_total_loss(losses, fitting_context)
  return loss_output.total_loss, (
      dict(loss_output.loss_terms),
      forward_out,
      fitting_context,
  )


def _step_for_collection(
    *,
    forward_fn: forward_module.ForwardFn,
    losses: tuple[base_losses.LossTerm, ...],
    optimizer_transform: optax.GradientTransformation,
    metrics: tuple[metrics_module.Metric, ...],
    collection: collection_module.Collection,
    params: param_module.FittingParameters,
    opt_state: optax.OptState,
    step_index: int = 0,
    sampled_indices: sampling_module.SampledIndices | None = None,
) -> tuple[results_module.StepOutput, optax.OptState]:
  """Computes loss, gradients, metrics, and updates for one step."""

  def loss_eval_fn(step_params: param_module.FittingParameters):
    total_loss, (loss_dict, forward_out, _) = _evaluate_loss_for_collection(
        forward_fn=forward_fn,
        losses=losses,
        collection=collection,
        eval_params=step_params,
        sampled_indices=sampled_indices,
        step_index=step_index,
    )
    return total_loss, (loss_dict, forward_out)

  (total_loss, (loss_dict, forward_out)), grads = jax.value_and_grad(
      loss_eval_fn, has_aux=True
  )(params)

  metrics_dict: dict[str, jt.Float[jt.Array, ""]] = {}
  if metrics:
    sampled_params = params[sampled_indices]
    sampled_collection = collection[sampled_indices]
    broadcast_params = sampled_params.broadcast_to(
        sampled_collection.batch_shape
    )
    eval_context = context_module.FittingContext(
        collection=sampled_collection,
        parameters=broadcast_params,
        forward_output=forward_out,
        step=step_index,
    )
    for metric_item in metrics:
      metrics_dict[metric_item.name] = metric_item(
          broadcast_params, eval_context
      )

  optax_params = cast(optax.Params, params)
  updates, new_opt_state = optimizer_transform.update(
      cast(optax.Updates, grads), opt_state, optax_params
  )
  new_params = optax.apply_updates(optax_params, updates)

  output_container = results_module.StepOutput(
      parameters=cast(param_module.FittingParameters, new_params),
      losses=loss_dict,
      total_loss=total_loss,
      metrics=metrics_dict,
      step=step_index,
  )
  return output_container, new_opt_state


def compile_step_fn(
    *,
    forward_fn: forward_module.ForwardFn,
    losses: tuple[base_losses.LossTerm, ...],
    optimizer_transform: optax.GradientTransformation,
    metrics: Sequence[metrics_module.Metric],
    collection_treedef: jax.tree_util.PyTreeDef,
    collection_is_array: tuple[bool, ...],
    collection_static_leaves: tuple[object, ...],
) -> CompiledStepFn:
  """Returns a JIT-compiled step function taking collection arrays as input.

  Unlike `StepFn`, the returned callable does not close over any observation
  array values, so repeated fits with updated observations (and identical
  static structure and array shapes/dtypes) reuse the compiled XLA executable.
  """
  normalized_losses = tuple(losses)
  normalized_metrics = tuple(metrics)

  def _step_with_arrays(
      collection_arrays: tuple[object, ...],
      params: param_module.FittingParameters,
      opt_state: optax.OptState,
      step_index: int = 0,
      sampled_indices: sampling_module.SampledIndices | None = None,
  ) -> tuple[results_module.StepOutput, optax.OptState]:
    rebuilt_collection = _unflatten_collection(
        collection_treedef,
        collection_is_array,
        collection_static_leaves,
        collection_arrays,
    )
    return _step_for_collection(
        forward_fn=forward_fn,
        losses=normalized_losses,
        optimizer_transform=optimizer_transform,
        metrics=normalized_metrics,
        collection=rebuilt_collection,
        params=params,
        opt_state=opt_state,
        step_index=step_index,
        sampled_indices=sampled_indices,
    )

  return jax.jit(_step_with_arrays)


@dataclasses.dataclass(frozen=True, kw_only=True)
class StepFn:
  """Callable class executing a single optimization iteration.

  Attributes:
    forward_fn: Forward evaluation callable mapping parameters and collection to
      forward output.
    losses: Tuple of loss terms evaluated on the fitting context.
    optimizer_transform: Masked Optax gradient transformation.
    collection: Observation collection for context construction.
    metrics: Sequence of evaluation metrics.
    jit_compile: Whether to JIT-compile the step function with jax.jit.
  """

  forward_fn: forward_module.ForwardFn
  losses: tuple[base_losses.LossTerm, ...]
  optimizer_transform: optax.GradientTransformation
  collection: collection_module.Collection
  metrics: Sequence[metrics_module.Metric] = ()
  jit_compile: bool = True
  _compiled_step: Callable[
      [
          param_module.FittingParameters,
          optax.OptState,
          int,
          sampling_module.SampledIndices | None,
      ],
      tuple[results_module.StepOutput, optax.OptState],
  ] = dataclasses.field(init=False, repr=False, compare=False)

  def __post_init__(self) -> None:
    object.__setattr__(self, "losses", tuple(self.losses))
    object.__setattr__(self, "metrics", tuple(self.metrics))
    step_callable = jax.jit(self._step) if self.jit_compile else self._step
    object.__setattr__(self, "_compiled_step", step_callable)

  def evaluate_loss(
      self,
      eval_params: param_module.FittingParameters,
      *,
      sampled_indices: sampling_module.SampledIndices | None = None,
      step_index: int = 0,
  ) -> tuple[
      jt.Float[jt.Array, ""],
      tuple[
          dict[str, jt.Float[jt.Array, ""]],
          forward_module.ForwardOutput,
          context_module.FittingContext,
      ],
  ]:
    """Evaluates forward pass, context, and losses on an optional slice."""
    return _evaluate_loss_for_collection(
        forward_fn=self.forward_fn,
        losses=self.losses,
        collection=self.collection,
        eval_params=eval_params,
        sampled_indices=sampled_indices,
        step_index=step_index,
    )

  def __call__(
      self,
      params: param_module.FittingParameters,
      opt_state: optax.OptState,
      step_index: int = 0,
      sampled_indices: sampling_module.SampledIndices | None = None,
  ) -> tuple[results_module.StepOutput, optax.OptState]:
    """Executes a single optimization step over optional `sampled_indices`."""
    return self._compiled_step(params, opt_state, step_index, sampled_indices)

  def _step(
      self,
      params: param_module.FittingParameters,
      opt_state: optax.OptState,
      step_index: int = 0,
      sampled_indices: sampling_module.SampledIndices | None = None,
  ) -> tuple[results_module.StepOutput, optax.OptState]:
    """Computes loss, gradients, metrics, and updates for one step."""
    return _step_for_collection(
        forward_fn=self.forward_fn,
        losses=self.losses,
        optimizer_transform=self.optimizer_transform,
        metrics=tuple(self.metrics),
        collection=self.collection,
        params=params,
        opt_state=opt_state,
        step_index=step_index,
        sampled_indices=sampled_indices,
    )


def _is_param_or_masked_leaf(node: object) -> bool:
  """Returns True for `Parameter` containers and `optax.MaskedNode` leaves."""
  return isinstance(node, (parameter_container.Parameter, optax.MaskedNode))


def _num_batch_axes(
    array: jt.Shaped[jt.Array, "*S"],
    semantic_rank: int | None = None,
) -> int:
  """Returns the number of leading batch axes for per-slice state tracking."""
  if semantic_rank is not None and semantic_rank > 0:
    return max(0, array.ndim - semantic_rank)
  return min(array.ndim, _MAX_BATCH_AXES)


def _vmap_leading_axes(fn: Callable[_P, _R], num_axes: int) -> Callable[_P, _R]:
  """Wraps `fn` in `num_axes` nested `jax.vmap` calls over axis 0."""
  vmapped_fn = fn
  for _ in range(num_axes):
    vmapped_fn = jax.vmap(vmapped_fn)
  return vmapped_fn


def _init_parameter_leaf(
    inner_optimizer: optax.GradientTransformation,
    parameter_leaf: (
        jt.Shaped[jt.ArrayLike, "*S"]
        | optax.MaskedNode
        | parameter_container.Parameter
    ),
) -> optax.OptState:
  """Initializes per-slice optimizer state for a single parameter leaf."""
  if isinstance(parameter_leaf, optax.MaskedNode):
    return parameter_leaf
  if isinstance(parameter_leaf, parameter_container.Parameter):
    if isinstance(parameter_leaf.value, optax.MaskedNode):
      return parameter_leaf.value
    array_leaf = jnp.asarray(parameter_leaf.value)
    num_axes = _num_batch_axes(array_leaf, parameter_leaf.semantic_rank)
  else:
    array_leaf = jnp.asarray(parameter_leaf)
    num_axes = _num_batch_axes(array_leaf)
  vmap_init = _vmap_leading_axes(inner_optimizer.init, num_axes)
  return vmap_init(array_leaf)


def _update_single_slice(
    inner_optimizer: optax.GradientTransformation,
    slice_gradient: jt.Shaped[jt.Array, "*F"],
    slice_state: optax.OptState,
    slice_parameter: jt.Shaped[jt.Array, "*F"] | None,
) -> tuple[jt.Shaped[jt.Array, "*F"], optax.OptState]:
  """Applies `inner_optimizer.update` to a single unbatched parameter slice."""
  slice_update, new_slice_state = inner_optimizer.update(
      slice_gradient, slice_state, slice_parameter
  )
  return jnp.asarray(slice_update), new_slice_state


def _update_parameter_leaf(
    inner_optimizer: optax.GradientTransformation,
    gradient_leaf: (
        jt.Shaped[jt.ArrayLike, "*S"]
        | optax.MaskedNode
        | parameter_container.Parameter
    ),
    leaf_state: optax.OptState,
    parameter_leaf: (
        jt.Shaped[jt.ArrayLike, "*S"]
        | optax.MaskedNode
        | parameter_container.Parameter
        | None
    ),
) -> tuple[
    jt.Shaped[jt.Array, "*S"]
    | optax.MaskedNode
    | parameter_container.Parameter,
    optax.OptState,
]:
  """Updates and masks a single parameter leaf across its batch slices."""
  if isinstance(gradient_leaf, optax.MaskedNode):
    return gradient_leaf, leaf_state
  if isinstance(gradient_leaf, parameter_container.Parameter):
    if isinstance(gradient_leaf.value, optax.MaskedNode):
      return gradient_leaf, leaf_state
    gradient_array = jnp.asarray(gradient_leaf.value)
    parameter_array = (
        jnp.asarray(parameter_leaf.value)
        if isinstance(parameter_leaf, parameter_container.Parameter)
        else None
    )
    num_axes = _num_batch_axes(gradient_array, gradient_leaf.semantic_rank)
    masked_array, frozen_state = _update_array_leaf(
        inner_optimizer, gradient_array, leaf_state, parameter_array, num_axes
    )
    return gradient_leaf.replace(value=masked_array), frozen_state

  gradient_array = jnp.asarray(gradient_leaf)
  if parameter_leaf is not None and not isinstance(
      parameter_leaf, optax.MaskedNode
  ):
    parameter_array = jnp.asarray(parameter_leaf)
  else:
    parameter_array = None
  num_axes = _num_batch_axes(gradient_array)
  return _update_array_leaf(
      inner_optimizer, gradient_array, leaf_state, parameter_array, num_axes
  )


def _update_array_leaf(
    inner_optimizer: optax.GradientTransformation,
    gradient_array: jt.Shaped[jt.Array, "*S"],
    leaf_state: optax.OptState,
    parameter_array: jt.Shaped[jt.Array, "*S"] | None,
    num_batch_axes: int,
) -> tuple[jt.Shaped[jt.Array, "*S"], optax.OptState]:
  """Updates and masks a single array leaf across `num_batch_axes`."""
  if num_batch_axes == 0:
    active_mask = jnp.any(gradient_array != 0.0)
  elif gradient_array.ndim > num_batch_axes:
    semantic_axes = tuple(range(num_batch_axes, gradient_array.ndim))
    active_mask = jnp.any(gradient_array != 0.0, axis=semantic_axes)
  else:
    active_mask = gradient_array != 0.0

  single_slice_fn = functools.partial(_update_single_slice, inner_optimizer)
  vmap_update = _vmap_leading_axes(single_slice_fn, num_batch_axes)
  raw_update, candidate_state = vmap_update(
      gradient_array, leaf_state, parameter_array
  )
  masked_update = _select_slice_leaf(
      active_mask, raw_update, jnp.zeros_like(raw_update)
  )
  frozen_state = jax.tree.map(
      functools.partial(_select_slice_leaf, active_mask),
      candidate_state,
      leaf_state,
  )
  return masked_update, frozen_state


def _select_slice_leaf(
    active_mask: jt.Bool[jt.Array, "*B"],
    new_leaf: jt.Shaped[jt.Array, "*shape"],
    old_leaf: jt.Shaped[jt.Array, "*shape"],
) -> jt.Shaped[jt.Array, "*shape"]:
  """Selects `new_leaf` on active slices and `old_leaf` on frozen slices."""
  ndim_diff = new_leaf.ndim - active_mask.ndim
  broadcast_mask = jnp.reshape(
      active_mask, active_mask.shape + (1,) * ndim_diff
  )
  return jnp.where(broadcast_mask, new_leaf, old_leaf)
