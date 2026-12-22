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

"""First-order multi-stage optimization fitter for GNM fitting."""

import collections
from collections.abc import Mapping
import dataclasses
import logging
from typing import Final, cast

from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import early_stopping
from gnm.prediction.fitter import forward as forward_module
from gnm.prediction.fitter import loggers as loggers_module
from gnm.prediction.fitter import optimizer as opt_module
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import results as results_module
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.losses import base as base_losses
from gnm.prediction.fitter.losses import composite
from gnm.prediction.fitter.metrics import base as metrics_module
from gnm.prediction.fitter.processors import base as base_module
import jax
import jaxtyping as jt
import numpy as np
import optax


_MAX_COMPILED_STEP_CACHE_SIZE: Final[int] = 32


@pytree.pytree_dataclass
class FirstOrderFitter(base_module.Processor):
  """First-order multi-stage optimizer for GNM fitting.

  Attributes:
    stages: Tuple of stage configurations to execute sequentially.
    forward_fn: Forward evaluation callable mapping parameters and collection to
      `ForwardOutput`.
    losses: Tuple of loss terms evaluated during optimization.
    metrics: Tuple of evaluation metrics.
    logger: Logger instance for monitoring optimization progress.
    verbose: Whether to display progress bar and verbose logging.
  """

  stages: tuple[opt_module.StageConfig, ...] = pytree.field(pytree_node=False)
  forward_fn: forward_module.ForwardFn = pytree.field(pytree_node=False)
  losses: tuple[base_losses.LossTerm, ...] = pytree.field()
  metrics: tuple[metrics_module.Metric, ...] = pytree.field(default=())
  logger: loggers_module.Logger = pytree.field(
      default_factory=loggers_module.NoOpLogger, pytree_node=False
  )
  verbose: bool = pytree.field(default=False, pytree_node=False)
  _compiled_step_cache: collections.OrderedDict[
      tuple[object, ...], opt_module.CompiledStepFn
  ] = pytree.field(
      default_factory=collections.OrderedDict,
      init=False,
      repr=False,
      compare=False,
      pytree_node=False,
  )

  def __post_init__(self) -> None:
    """Normalizes stage/loss/metric tuples and resolves the active logger."""
    super().__post_init__()
    object.__setattr__(self, "stages", tuple(self.stages))
    object.__setattr__(self, "losses", tuple(self.losses))
    object.__setattr__(self, "metrics", tuple(self.metrics))
    object.__setattr__(
        self,
        "logger",
        loggers_module.resolve_logger(self.logger, verbose=self.verbose),
    )

  @property
  def routing_keys(self) -> routing.RoutingKeyTree:
    return routing.collect_routing_keys(self, skip_fields=("losses", "metrics"))

  def process(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters,
  ) -> tuple[collection_module.Collection, param_module.FittingParameters]:
    """Processes observations and parameters through multi-stage fitting.

    Args:
      collection: Collection of fitting observations.
      parameters: Current fitting parameters container.

    Returns:
      A tuple of (collection, updated_parameters).
    """
    result = self.fit(
        collection=collection,
        parameters=parameters,
    )
    return collection, result.parameters

  def fit(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters,
  ) -> results_module.StageFittingResult:
    """Executes multi-stage fitting and returns a StageFittingResult.

    Args:
      collection: Collection of fitting observations.
      parameters: Initial fitting parameters container.

    Returns:
      StageFittingResult containing optimized parameters and convergence stats.

    Raises:
      ValueError: If `stages` is empty or `collection.image_size` disagrees with
        `parameters.camera.image_size`.
    """
    if not self.stages:
      raise ValueError("`stages` must be non-empty in FirstOrderFitter.fit.")

    col_image_size = collection.image_size
    if (
        col_image_size is not None
        and parameters.camera is not pending.PENDING
        and parameters.camera.image_size.value is not pending.PENDING
    ):
      cam_size = np.asarray(
          parameters.camera.image_size.value, dtype=np.float32
      )
      if not (
          np.allclose(cam_size[..., 0], float(col_image_size[0]))
          and np.allclose(cam_size[..., 1], float(col_image_size[1]))
      ):
        raise ValueError(
            f"Collection image_size {col_image_size} does not match"
            f" parameters.camera.image_size {cam_size.tolist()}."
        )

    self.logger.on_optimization_start(parameters, self.stages)
    self.logger.on_initialization_end(parameters)

    current_parameters = parameters
    total_steps_executed = 0
    stage_result: results_module.StageFittingResult | None = None

    for stage_index, current_stage_config in enumerate(self.stages):
      stage_result = self.fit_stage(
          parameters=current_parameters,
          stage_config=current_stage_config,
          collection=collection,
          stage_index=stage_index,
      )
      current_parameters = stage_result.parameters
      total_steps_executed += stage_result.num_steps_executed

    assert stage_result is not None
    final_result = dataclasses.replace(
        stage_result, num_steps_executed=total_steps_executed
    )

    self.logger.on_optimization_end(final_result)

    return final_result

  def fit_stage(
      self,
      *,
      parameters: param_module.FittingParameters,
      stage_config: opt_module.StageConfig,
      collection: collection_module.Collection,
      stage_index: int = 0,
  ) -> results_module.StageFittingResult:
    """Executes optimization iterations for a single stage.

    Args:
      parameters: Current fitting parameters.
      stage_config: Configuration for the optimization stage.
      collection: Collection of target observations.
      stage_index: Index of this stage in the optimization schedule.

    Returns:
      StageFittingResult containing optimized parameters and convergence stats.

    Raises:
      ValueError: If `collection` is not provided, or if `stage_config`
        contains invalid `overrides` or `disabled_terms`.
    """
    if collection is None:
      raise ValueError(
          "`collection` must be provided to FirstOrderFitter.fit_stage."
      )
    opt_module.validate_stage_config(
        stage_config,
        losses=self.losses,
        params=parameters,
    )

    active_losses = composite.configure_loss_terms(
        self.losses,
        disabled_terms=stage_config.disabled_terms,
        term_overrides=stage_config.overrides,
    )

    opt_transform = opt_module.create_stage_optimizer(
        stage_config=stage_config,
        params=parameters,
    )
    optimizer_state = opt_transform.init(cast(optax.Params, parameters))

    (
        collection_treedef,
        collection_is_array,
        collection_static_leaves,
        collection_arrays,
    ) = opt_module.split_collection_arrays(collection)
    param_labels = opt_module.create_param_labels(
        stage_config=stage_config,
        params=parameters,
    )
    compiled_step = self._get_or_compile_step_fn(
        stage_config=stage_config,
        active_losses=active_losses,
        opt_transform=opt_transform,
        param_labels=param_labels,
        params=parameters,
        collection_treedef=collection_treedef,
        collection_is_array=collection_is_array,
        collection_static_leaves=collection_static_leaves,
        collection_arrays=collection_arrays,
    )

    sampler = stage_config.sampler.setup(
        collection.num_frames,
        num_views=collection.num_views,
        num_people=collection.num_people,
    )
    num_steps = sampler.resolve_num_steps(stage_config.num_steps)

    self.logger.on_stage_start(
        stage_index, stage_config, parameters, num_steps=num_steps
    )

    current_params = parameters
    last_step_output: results_module.StepOutput | None = None
    all_chunks_converged = True
    chunk_converged = False
    stopper = early_stopping.EarlyStopper.from_stage_and_sampler(
        enabled=stage_config.early_stopping,
        atol=stage_config.convergence_atol,
        rtol=stage_config.convergence_rtol,
        sampler=sampler,
    )
    early_stopping_state = stopper.init()
    steps_executed: int = 0
    raw_loss_history: dict[str, list[jt.Float[jt.Array, ""]]] = {}
    raw_metric_history: dict[str, list[jt.Float[jt.Array, ""]]] = {}

    step_index = 0
    while step_index < num_steps:
      if sampler.should_reset_optimizer(step_index):
        if steps_executed > 0 and not chunk_converged:
          all_chunks_converged = False
        chunk_converged = False
        optimizer_state = opt_transform.init(cast(optax.Params, current_params))
        early_stopping_state = stopper.on_optimizer_reset(early_stopping_state)
      executed_step = steps_executed
      steps_executed += 1
      self.logger.on_step_start(stage_index, executed_step, current_params)

      sampled_indices = sampler(step_index)
      step_output_result, optimizer_state = compiled_step(
          collection_arrays,
          current_params,
          optimizer_state,
          step_index,
          sampled_indices,
      )
      current_params = step_output_result.parameters
      last_step_output = step_output_result

      raw_loss_history.setdefault("total", []).append(
          step_output_result.total_loss
      )
      for term_name, term_val in step_output_result.losses.items():
        raw_loss_history.setdefault(term_name, []).append(term_val)
      for metric_name, metric_val in step_output_result.metrics.items():
        raw_metric_history.setdefault(metric_name, []).append(metric_val)

      self.logger.on_step_end(
          stage_index,
          executed_step,
          current_params,
          step_output_result.total_loss,
          step_output_result.losses,
          metrics=step_output_result.metrics,
      )

      early_stopping_state, stop_status = stopper.update(
          early_stopping_state,
          step_output_result.total_loss,
          is_convergence_step=sampler.is_convergence_step(step_index),
      )
      if stop_status == early_stopping.EarlyStoppingStatus.DIVERGED:
        logging.warning(
            "Stage %d (%s) stopped at step %d due to non-finite loss.",
            stage_index,
            stage_config.name,
            executed_step,
        )
        all_chunks_converged = False
        chunk_converged = False
        break
      if stop_status == early_stopping.EarlyStoppingStatus.CONVERGED:
        chunk_converged = True
        next_step = sampler.next_step_on_convergence(step_index, num_steps)
        if next_step is not None:
          step_index = next_step
          continue
        break
      chunk_converged = False
      step_index += 1

    converged = all_chunks_converged and chunk_converged
    loss_history = {
        term_name: [float(value) for value in jax.device_get(term_values)]
        for term_name, term_values in raw_loss_history.items()
    }
    metric_history = {
        metric_name: [float(value) for value in jax.device_get(metric_values)]
        for metric_name, metric_values in raw_metric_history.items()
    }

    final_loss: float = 0.0
    final_losses: dict[str, float] = {}
    final_metrics: dict[str, float] = {}
    if last_step_output is not None:
      final_loss = loss_history["total"][-1]
      final_losses = {
          term_name: term_values[-1]
          for term_name, term_values in loss_history.items()
      }
      final_metrics = {
          metric_name: metric_values[-1]
          for metric_name, metric_values in metric_history.items()
      }

    self.logger.on_stage_end(
        stage_index,
        stage_config,
        current_params,
        final_loss,
        loss_history,
        stage_metric_history=metric_history,
    )

    return results_module.StageFittingResult(
        parameters=current_params,
        final_losses=final_losses,
        num_steps_executed=steps_executed,
        converged=converged,
        final_metrics=final_metrics,
    )

  def _get_or_compile_step_fn(
      self,
      *,
      stage_config: opt_module.StageConfig,
      active_losses: tuple[base_losses.LossTerm, ...],
      opt_transform: optax.GradientTransformation,
      param_labels: optax.Params,
      params: param_module.FittingParameters,
      collection_treedef: jax.tree_util.PyTreeDef,
      collection_is_array: tuple[bool, ...],
      collection_static_leaves: tuple[object, ...],
      collection_arrays: tuple[object, ...],
  ) -> opt_module.CompiledStepFn:
    """Returns a cached JIT-compiled step function keyed on static config."""
    cache_key = _build_step_cache_key(
        stage_config=stage_config,
        active_losses=active_losses,
        param_labels=param_labels,
        params=params,
        collection_treedef=collection_treedef,
        collection_is_array=collection_is_array,
        collection_static_leaves=collection_static_leaves,
        collection_arrays=collection_arrays,
    )
    if cache_key is not None:
      cached = self._compiled_step_cache.get(cache_key)
      if cached is not None:
        self._compiled_step_cache.move_to_end(cache_key)
        return cached

    compiled = opt_module.compile_step_fn(
        forward_fn=self.forward_fn,
        losses=active_losses,
        optimizer_transform=opt_transform,
        metrics=self.metrics,
        collection_treedef=collection_treedef,
        collection_is_array=collection_is_array,
        collection_static_leaves=collection_static_leaves,
    )
    if cache_key is not None:
      self._compiled_step_cache[cache_key] = compiled
      while len(self._compiled_step_cache) > _MAX_COMPILED_STEP_CACHE_SIZE:
        self._compiled_step_cache.popitem(last=False)
    return compiled


def _canonicalize_value(value: object) -> object:
  """Converts nested mappings/sequences into hashable, type-tagged tuples."""
  if isinstance(value, Mapping):
    items = [
        (_canonicalize_value(k), _canonicalize_value(v))
        for k, v in value.items()
    ]
    return ("mapping", tuple(sorted(items, key=repr)))
  if isinstance(value, (list, tuple)):
    return (type(value), tuple(_canonicalize_value(item) for item in value))
  return (type(value), value)


def _array_specs(leaves: tuple[object, ...] | list[object]) -> tuple[
    tuple[tuple[int, ...], str], ...
]:
  """Returns `(shape, dtype_str)` tuples for array leaves."""
  return tuple(
      (tuple(int(dim) for dim in np.shape(leaf)), str(leaf.dtype))
      for leaf in leaves
      if isinstance(leaf, (jax.Array, np.ndarray))
  )


def _build_step_cache_key(
    *,
    stage_config: opt_module.StageConfig,
    active_losses: tuple[base_losses.LossTerm, ...],
    param_labels: optax.Params,
    params: param_module.FittingParameters,
    collection_treedef: jax.tree_util.PyTreeDef,
    collection_is_array: tuple[bool, ...],
    collection_static_leaves: tuple[object, ...],
    collection_arrays: tuple[object, ...],
) -> tuple[object, ...] | None:
  """Builds a hashable cache key for a compiled step function, or `None`."""
  if any(type(x).__hash__ is object.__hash__ for x in collection_static_leaves):
    return None
  loss_leaves, loss_treedef = jax.tree_util.tree_flatten(active_losses)
  loss_signature = tuple(
      (
          "array",
          id(leaf),
          tuple(int(dim) for dim in leaf.shape),
          str(leaf.dtype),
      )
      if isinstance(leaf, (jax.Array, np.ndarray))
      else _canonicalize_value(leaf)
      for leaf in loss_leaves
  )
  param_leaves, params_treedef = jax.tree_util.tree_flatten(params)
  params_array_specs = _array_specs(param_leaves)
  label_leaves, labels_treedef = jax.tree_util.tree_flatten(param_labels)

  key = (
      (type(stage_config.optimizer), stage_config.optimizer),
      _canonicalize_value(stage_config.learning_rate),
      _canonicalize_value(stage_config.overrides),
      tuple(stage_config.disabled_terms),
      (
          None
          if stage_config.trainable_keys is None
          else tuple(stage_config.trainable_keys)
      ),
      labels_treedef,
      tuple(label_leaves),
      params_treedef,
      params_array_specs,
      loss_treedef,
      loss_signature,
      collection_treedef,
      collection_is_array,
      tuple(_canonicalize_value(leaf) for leaf in collection_static_leaves),
      _array_specs(collection_arrays),
  )
  try:
    hash(key)
  except TypeError:
    return None
  return key
