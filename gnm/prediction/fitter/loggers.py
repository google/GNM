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

"""Extensible optimization logging interface and built-in loggers."""

import abc
import collections
from collections.abc import Iterator, Mapping, Sequence
import dataclasses

from gnm.prediction.fitter import optimizer as optimizer_module
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import results as results_module
import jaxtyping as jt
import tqdm.auto


@dataclasses.dataclass(frozen=True, kw_only=True)
class History:
  """Container holding cumulative optimization loss and parameter histories.

  Attributes:
    loss_history: Mapping from loss term name to list of scalar loss values
      recorded across all optimization steps.
    stage_loss_histories: Per-stage list of mappings from loss term name to
      recorded scalar loss values within each stage.
    metric_history: Mapping from metric name to list of scalar metric values
      recorded across all optimization steps.
    stage_metric_histories: Per-stage list of mappings from metric name to
      recorded scalar metric values within each stage.
    parameter_history: Sequence of (step_index, FittingParameters) snapshots
      recorded across the optimization trajectory.
    stage_parameter_histories: Per-stage list of (step_index, FittingParameters)
      snapshot sequences recorded within each stage.
    initialization_history: Sequence of FittingParameters snapshots captured
      after pre-optimization initialization steps (e.g. PnP).
  """

  loss_history: dict[str, list[float]] = dataclasses.field(default_factory=dict)
  stage_loss_histories: list[dict[str, list[float]]] = dataclasses.field(
      default_factory=list
  )
  metric_history: dict[str, list[float]] = dataclasses.field(
      default_factory=dict
  )
  stage_metric_histories: list[dict[str, list[float]]] = dataclasses.field(
      default_factory=list
  )
  parameter_history: list[tuple[int, param_module.FittingParameters]] = (
      dataclasses.field(default_factory=list)
  )
  stage_parameter_histories: list[
      list[tuple[int, param_module.FittingParameters]]
  ] = dataclasses.field(default_factory=list)
  initialization_history: list[param_module.FittingParameters] = (
      dataclasses.field(default_factory=list)
  )


class Logger(abc.ABC):
  """Abstract base class for optimization logging lifecycle callbacks."""

  def on_optimization_start(
      self,
      initial_params: param_module.FittingParameters,
      stages: Sequence[optimizer_module.StageConfig],
  ) -> None:
    """Called at the very beginning of the multi-stage fitting pipeline."""

  def on_initialization_end(
      self, params: param_module.FittingParameters
  ) -> None:
    """Called after pre-optimization parameter initialization (e.g. PnP)."""

  def on_stage_start(
      self,
      stage_index: int,
      stage_config: optimizer_module.StageConfig,
      params: param_module.FittingParameters,
      num_steps: int | None = None,
  ) -> None:
    """Called before starting optimization iterations for a stage."""

  def on_step_start(
      self,
      stage_index: int,
      step_index: int,
      params: param_module.FittingParameters,
  ) -> None:
    """Called before executing a single gradient update step."""

  def on_step_end(
      self,
      stage_index: int,
      step_index: int,
      params: param_module.FittingParameters,
      loss: float | jt.Float[jt.Array, ""],
      loss_dict: Mapping[str, float | jt.Float[jt.Array, ""]],
      metrics: Mapping[str, float | jt.Float[jt.Array, ""]] | None = None,
  ) -> None:
    """Called after completing a single gradient update step."""

  def on_stage_end(
      self,
      stage_index: int,
      stage_config: optimizer_module.StageConfig,
      params: param_module.FittingParameters,
      final_stage_loss: float,
      stage_loss_history: Mapping[str, Sequence[float]],
      stage_metric_history: Mapping[str, Sequence[float]] | None = None,
  ) -> None:
    """Called after all iterations in a stage have concluded."""

  def on_optimization_end(
      self, final_result: results_module.StageFittingResult
  ) -> None:
    """Called at the conclusion of the entire multi-stage fitting pipeline."""

  @property
  def history(self) -> History:
    """Cumulative optimization history recorded by this logger."""
    return History()

  def __eq__(self, other: object) -> bool:
    """Determines equality based on logger type and internal attributes."""
    if type(self) is not type(other):
      return False
    return self.__dict__ == other.__dict__

  def __add__(self, other: "Logger") -> "CompositeLogger":
    """Combines two loggers into a CompositeLogger."""
    if not isinstance(other, Logger):
      return NotImplemented
    if isinstance(other, CompositeLogger):
      return CompositeLogger((self, *other.loggers))
    return CompositeLogger((self, other))


@dataclasses.dataclass(frozen=True, kw_only=True)
class NoOpLogger(Logger):
  """Logger implementation that performs no operations."""


@dataclasses.dataclass
class HistoryLogger(Logger):
  """Records step, stage loss, and parameter histories across optimization.

  Attributes:
    frequency: Frequency (in steps) with which to record history.
  """

  frequency: int = 500
  _history: dict[str, list[float]] = dataclasses.field(
      default_factory=lambda: collections.defaultdict(list),
      init=False,
      compare=False,
  )
  _stage_histories: list[dict[str, list[float]]] = dataclasses.field(
      default_factory=list, init=False, compare=False
  )
  _current_stage_history: dict[str, list[float]] | None = dataclasses.field(
      default=None, init=False, compare=False
  )
  _metric_history: dict[str, list[float]] = dataclasses.field(
      default_factory=lambda: collections.defaultdict(list),
      init=False,
      compare=False,
  )
  _stage_metric_histories: list[dict[str, list[float]]] = dataclasses.field(
      default_factory=list, init=False, compare=False
  )
  _current_stage_metric_history: dict[str, list[float]] | None = (
      dataclasses.field(default=None, init=False, compare=False)
  )
  _parameter_history: list[tuple[int, param_module.FittingParameters]] = (
      dataclasses.field(default_factory=list, init=False, compare=False)
  )
  _stage_parameter_histories: list[
      list[tuple[int, param_module.FittingParameters]]
  ] = dataclasses.field(default_factory=list, init=False, compare=False)
  _current_stage_parameter_history: (
      list[tuple[int, param_module.FittingParameters]] | None
  ) = dataclasses.field(default=None, init=False, compare=False)
  _initialization_history: list[param_module.FittingParameters] = (
      dataclasses.field(default_factory=list, init=False, compare=False)
  )
  _global_step: int = dataclasses.field(default=0, init=False, compare=False)
  _last_recorded_global_step: int | None = dataclasses.field(
      default=None, init=False, compare=False
  )

  @property
  def history(self) -> History:
    """Optimization history recorded by this logger."""
    return History(
        loss_history={
            loss_key: list(loss_values)
            for loss_key, loss_values in self._history.items()
        },
        stage_loss_histories=[
            {
                loss_key: list(loss_values)
                for loss_key, loss_values in stage_hist.items()
            }
            for stage_hist in self._stage_histories
        ],
        metric_history={
            metric_key: list(metric_values)
            for metric_key, metric_values in self._metric_history.items()
        },
        stage_metric_histories=[
            {
                metric_key: list(metric_values)
                for metric_key, metric_values in stage_metrics.items()
            }
            for stage_metrics in self._stage_metric_histories
        ],
        parameter_history=list(self._parameter_history),
        stage_parameter_histories=[
            list(stage_params)
            for stage_params in self._stage_parameter_histories
        ],
        initialization_history=list(self._initialization_history),
    )

  def on_optimization_start(
      self,
      initial_params: param_module.FittingParameters,
      stages: Sequence[optimizer_module.StageConfig],
  ) -> None:
    del stages
    self._history = collections.defaultdict(list)
    self._stage_histories = []
    self._current_stage_history = None
    self._metric_history = collections.defaultdict(list)
    self._stage_metric_histories = []
    self._current_stage_metric_history = None
    self._parameter_history = []
    self._stage_parameter_histories = []
    self._current_stage_parameter_history = None
    self._initialization_history = []
    self._global_step = 0
    self._last_recorded_global_step = None
    self._initialization_history.append(initial_params)
    self._parameter_history.append((0, initial_params))
    self._last_recorded_global_step = 0

  def on_initialization_end(
      self, params: param_module.FittingParameters
  ) -> None:
    """Records post-initialization (e.g. post-PnP) parameters."""
    self._initialization_history.append(params)
    if self._parameter_history and self._parameter_history[-1][0] == 0:
      self._parameter_history[-1] = (0, params)
    else:
      self._parameter_history.append((0, params))
    self._last_recorded_global_step = 0

  def on_stage_start(
      self,
      stage_index: int,
      stage_config: optimizer_module.StageConfig,
      params: param_module.FittingParameters,
      num_steps: int | None = None,
  ) -> None:
    del stage_index, stage_config, num_steps
    self._current_stage_history = collections.defaultdict(list)
    self._stage_histories.append(self._current_stage_history)

    self._current_stage_metric_history = collections.defaultdict(list)
    self._stage_metric_histories.append(self._current_stage_metric_history)

    self._current_stage_parameter_history = [(0, params)]
    self._stage_parameter_histories.append(
        self._current_stage_parameter_history
    )
    if not self._parameter_history:
      self._parameter_history.append((0, params))
      self._last_recorded_global_step = 0

  def on_step_end(
      self,
      stage_index: int,
      step_index: int,
      params: param_module.FittingParameters,
      loss: float | jt.Float[jt.Array, ""],
      loss_dict: Mapping[str, float | jt.Float[jt.Array, ""]],
      metrics: Mapping[str, float | jt.Float[jt.Array, ""]] | None = None,
  ) -> None:
    del stage_index
    self._global_step += 1
    should_record = (
        self.frequency <= 0 or (step_index + 1) % self.frequency == 0
    )
    if should_record:
      if self._current_stage_parameter_history is not None:
        self._current_stage_parameter_history.append((step_index + 1, params))
      self._parameter_history.append((self._global_step, params))
      self._last_recorded_global_step = self._global_step

      for loss_key, loss_val in loss_dict.items():
        scalar_value = float(loss_val)
        self._history[loss_key].append(scalar_value)
        if self._current_stage_history is not None:
          self._current_stage_history[loss_key].append(scalar_value)
      if "total" not in loss_dict:
        total_loss_value = float(loss)
        self._history["total"].append(total_loss_value)
        if self._current_stage_history is not None:
          self._current_stage_history["total"].append(total_loss_value)

      if metrics is not None:
        for metric_key, metric_val in metrics.items():
          metric_scalar = float(metric_val)
          self._metric_history[metric_key].append(metric_scalar)
          if self._current_stage_metric_history is not None:
            self._current_stage_metric_history[metric_key].append(metric_scalar)

  def on_stage_end(
      self,
      stage_index: int,
      stage_config: optimizer_module.StageConfig,
      params: param_module.FittingParameters,
      final_stage_loss: float,
      stage_loss_history: Mapping[str, Sequence[float]],
      stage_metric_history: Mapping[str, Sequence[float]] | None = None,
  ) -> None:
    del stage_index, final_stage_loss
    if (
        self._last_recorded_global_step != self._global_step
        and self._global_step > 0
    ):
      steps_in_stage = max(
          (len(seq) for seq in stage_loss_history.values()),
          default=stage_config.num_steps,
      )
      if self._current_stage_parameter_history is not None:
        self._current_stage_parameter_history.append((steps_in_stage, params))
      self._parameter_history.append((self._global_step, params))
      if stage_loss_history:
        for loss_key, loss_seq in stage_loss_history.items():
          if loss_seq:
            scalar_value = float(loss_seq[-1])
            self._history[loss_key].append(scalar_value)
            if self._current_stage_history is not None:
              self._current_stage_history[loss_key].append(scalar_value)
      if stage_metric_history:
        for metric_key, metric_seq in stage_metric_history.items():
          if metric_seq:
            metric_scalar = float(metric_seq[-1])
            self._metric_history[metric_key].append(metric_scalar)
            if self._current_stage_metric_history is not None:
              self._current_stage_metric_history[metric_key].append(
                  metric_scalar
              )
      self._last_recorded_global_step = self._global_step


@dataclasses.dataclass(frozen=True, kw_only=True)
class ConsoleLogger(Logger):
  """Logs optimization progress, per-term losses, and metrics.

  Messages are emitted via `tqdm.auto.tqdm.write`.

  Attributes:
    log_frequency: Number of iterations between progress log outputs.
  """

  log_frequency: int = 500

  def __post_init__(self) -> None:
    """Validates logger configuration.

    Raises:
      ValueError: If `self.log_frequency < 1`.
    """
    if self.log_frequency < 1:
      raise ValueError(f"log_frequency must be >= 1, got {self.log_frequency}.")

  def on_optimization_start(
      self,
      initial_params: param_module.FittingParameters,
      stages: Sequence[optimizer_module.StageConfig],
  ) -> None:
    del initial_params
    tqdm.auto.tqdm.write(
        f"[Optimization] Starting pipeline with {len(stages)} stages."
    )

  def on_stage_start(
      self,
      stage_index: int,
      stage_config: optimizer_module.StageConfig,
      params: param_module.FittingParameters,
      num_steps: int | None = None,
  ) -> None:
    del params
    steps = stage_config.num_steps if num_steps is None else num_steps
    tqdm.auto.tqdm.write(
        f"[Stage {stage_index}: {stage_config.name}] Starting ({steps} steps)."
    )

  def on_step_end(
      self,
      stage_index: int,
      step_index: int,
      params: param_module.FittingParameters,
      loss: float | jt.Float[jt.Array, ""],
      loss_dict: Mapping[str, float | jt.Float[jt.Array, ""]],
      metrics: Mapping[str, float | jt.Float[jt.Array, ""]] | None = None,
  ) -> None:
    del params
    if step_index % self.log_frequency == 0 or step_index == 0:
      loss_summary = _format_scalar_mapping(
          loss_dict, exclude_keys=frozenset(("total",))
      )
      metric_summary = _format_scalar_mapping(metrics) if metrics else ""
      parts = [
          f"[Stage {stage_index}][Step {step_index:4d}] Loss: {float(loss):.6f}"
      ]
      if loss_summary:
        parts.append(loss_summary)
      if metric_summary:
        parts.append(f"Metrics: {metric_summary}")
      tqdm.auto.tqdm.write(" | ".join(parts))

  def on_stage_end(
      self,
      stage_index: int,
      stage_config: optimizer_module.StageConfig,
      params: param_module.FittingParameters,
      final_stage_loss: float,
      stage_loss_history: Mapping[str, Sequence[float]],
      stage_metric_history: Mapping[str, Sequence[float]] | None = None,
  ) -> None:
    del params
    final_stage_losses: dict[str, float] = {}
    for loss_name, loss_seq in stage_loss_history.items():
      if loss_seq:
        final_stage_losses[loss_name] = float(loss_seq[-1])
    loss_summary = _format_scalar_mapping(
        final_stage_losses, exclude_keys=frozenset(("total",))
    )
    metric_summary = ""
    if stage_metric_history:
      final_stage_metrics: dict[str, float] = {}
      for metric_name, metric_seq in stage_metric_history.items():
        if metric_seq:
          final_stage_metrics[metric_name] = float(metric_seq[-1])
      metric_summary = _format_scalar_mapping(final_stage_metrics)
    parts = [
        f"[Stage {stage_index}: {stage_config.name}] Finished."
        f" Final Loss: {final_stage_loss:.6f}"
    ]
    if loss_summary:
      parts.append(loss_summary)
    if metric_summary:
      parts.append(f"Metrics: {metric_summary}")
    tqdm.auto.tqdm.write(" | ".join(parts))

  def on_optimization_end(
      self, final_result: results_module.StageFittingResult
  ) -> None:
    loss_summary = _format_scalar_mapping(
        final_result.final_losses, exclude_keys=frozenset(("total",))
    )
    metric_summary = (
        _format_scalar_mapping(final_result.final_metrics)
        if final_result.final_metrics
        else ""
    )
    parts = [
        "[Optimization Complete] Final Loss:"
        f" {float(final_result.final_loss):.6f}"
    ]
    if loss_summary:
      parts.append(loss_summary)
    if metric_summary:
      parts.append(f"Metrics: {metric_summary}")
    tqdm.auto.tqdm.write(" | ".join(parts))


@dataclasses.dataclass
class TQDMLogger(Logger):
  """Logs optimization progress using a tqdm progress bar.

  Attributes:
    log_frequency: Number of iterations between updating progress bar postfix.
  """

  log_frequency: int = 500
  _progress_bar: tqdm.auto.tqdm | None = dataclasses.field(
      default=None, init=False, repr=False, compare=False
  )

  def on_stage_start(
      self,
      stage_index: int,
      stage_config: optimizer_module.StageConfig,
      params: param_module.FittingParameters,
      num_steps: int | None = None,
  ) -> None:
    del params
    if self._progress_bar is not None:
      self._progress_bar.close()
    steps = stage_config.num_steps if num_steps is None else num_steps
    self._progress_bar = tqdm.auto.tqdm(
        total=steps,
        desc=f"Stage {stage_index} ({stage_config.name})",
    )

  def on_step_end(
      self,
      stage_index: int,
      step_index: int,
      params: param_module.FittingParameters,
      loss: float | jt.Float[jt.Array, ""],
      loss_dict: Mapping[str, float | jt.Float[jt.Array, ""]],
      metrics: Mapping[str, float | jt.Float[jt.Array, ""]] | None = None,
  ) -> None:
    del stage_index, params, loss_dict
    if self._progress_bar is not None:
      self._progress_bar.update(1)
      if self.log_frequency > 0 and (
          (step_index + 1) % self.log_frequency == 0 or step_index == 0
      ):
        postfix: dict[str, str] = {"loss": f"{float(loss):.4f}"}
        if metrics:
          for metric_name, metric_value in metrics.items():
            postfix[metric_name] = f"{float(metric_value):.4f}"
        self._progress_bar.set_postfix(**postfix)

  def on_stage_end(
      self,
      stage_index: int,
      stage_config: optimizer_module.StageConfig,
      params: param_module.FittingParameters,
      final_stage_loss: float,
      stage_loss_history: Mapping[str, Sequence[float]],
      stage_metric_history: Mapping[str, Sequence[float]] | None = None,
  ) -> None:
    del stage_index, stage_config, params
    del final_stage_loss, stage_loss_history, stage_metric_history
    if self._progress_bar is not None:
      self._progress_bar.close()
      self._progress_bar = None

  def on_optimization_end(
      self, final_result: results_module.StageFittingResult
  ) -> None:
    del final_result
    if self._progress_bar is not None:
      self._progress_bar.close()
      self._progress_bar = None


@dataclasses.dataclass(frozen=True, kw_only=True)
class CompositeLogger(Logger):
  """Aggregates and dispatches lifecycle events to multiple loggers."""

  loggers: tuple[Logger, ...] = dataclasses.field(default_factory=tuple)

  def __init__(self, loggers: Sequence[Logger] = ()) -> None:
    flattened: list[Logger] = []
    for child_logger in loggers:
      if isinstance(child_logger, CompositeLogger):
        for nested_logger in child_logger.loggers:
          if nested_logger not in flattened:
            flattened.append(nested_logger)
      else:
        if child_logger not in flattened:
          flattened.append(child_logger)
    object.__setattr__(self, "loggers", tuple(flattened))

  @property
  def history(self) -> History:
    """Returns optimization history from the first HistoryLogger, if present."""
    for child_logger in self.loggers:
      if isinstance(child_logger, HistoryLogger):
        return child_logger.history
    return History()

  def on_optimization_start(
      self,
      initial_params: param_module.FittingParameters,
      stages: Sequence[optimizer_module.StageConfig],
  ) -> None:
    for child_logger in self.loggers:
      child_logger.on_optimization_start(initial_params, stages)

  def on_initialization_end(
      self, params: param_module.FittingParameters
  ) -> None:
    for child_logger in self.loggers:
      child_logger.on_initialization_end(params)

  def on_stage_start(
      self,
      stage_index: int,
      stage_config: optimizer_module.StageConfig,
      params: param_module.FittingParameters,
      num_steps: int | None = None,
  ) -> None:
    for child_logger in self.loggers:
      child_logger.on_stage_start(
          stage_index, stage_config, params, num_steps=num_steps
      )

  def on_step_start(
      self,
      stage_index: int,
      step_index: int,
      params: param_module.FittingParameters,
  ) -> None:
    for child_logger in self.loggers:
      child_logger.on_step_start(stage_index, step_index, params)

  def on_step_end(
      self,
      stage_index: int,
      step_index: int,
      params: param_module.FittingParameters,
      loss: float | jt.Float[jt.Array, ""],
      loss_dict: Mapping[str, float | jt.Float[jt.Array, ""]],
      metrics: Mapping[str, float | jt.Float[jt.Array, ""]] | None = None,
  ) -> None:
    for child_logger in self.loggers:
      child_logger.on_step_end(
          stage_index,
          step_index,
          params,
          loss,
          loss_dict,
          metrics=metrics,
      )

  def on_stage_end(
      self,
      stage_index: int,
      stage_config: optimizer_module.StageConfig,
      params: param_module.FittingParameters,
      final_stage_loss: float,
      stage_loss_history: Mapping[str, Sequence[float]],
      stage_metric_history: Mapping[str, Sequence[float]] | None = None,
  ) -> None:
    for child_logger in self.loggers:
      child_logger.on_stage_end(
          stage_index,
          stage_config,
          params,
          final_stage_loss,
          stage_loss_history,
          stage_metric_history=stage_metric_history,
      )

  def on_optimization_end(
      self, final_result: results_module.StageFittingResult
  ) -> None:
    for child_logger in self.loggers:
      child_logger.on_optimization_end(final_result)

  def __add__(self, other: Logger) -> "CompositeLogger":
    if not isinstance(other, Logger):
      return NotImplemented
    if isinstance(other, CompositeLogger):
      return CompositeLogger((*self.loggers, *other.loggers))
    return CompositeLogger((*self.loggers, other))

  def __iter__(self) -> Iterator[Logger]:
    return iter(self.loggers)

  def __len__(self) -> int:
    return len(self.loggers)

  def __getitem__(self, index: int) -> Logger:
    return self.loggers[index]


def resolve_logger(
    logger: Logger | Sequence[Logger] | None = None,
    *,
    verbose: bool = False,
    log_interval: int = 500,
) -> Logger:
  """Resolves a logger or sequence of loggers into a single non-None Logger.

  Args:
    logger: Optional Logger instance, sequence of loggers, or None.
    verbose: Whether to append TQDMLogger and ConsoleLogger.
    log_interval: Logging frequency interval for verbose loggers.

  Returns:
    A resolved non-None Logger instance.
  """
  extra_loggers: list[Logger] = []
  if logger is not None:
    raw_loggers: Sequence[Logger] = (
        (logger,) if isinstance(logger, Logger) else logger
    )
    for item in raw_loggers:
      if isinstance(item, CompositeLogger):
        for child_logger in item.loggers:
          if not isinstance(child_logger, NoOpLogger):
            extra_loggers.append(child_logger)
      elif not isinstance(item, NoOpLogger):
        extra_loggers.append(item)
  if verbose:
    if not any(isinstance(item, TQDMLogger) for item in extra_loggers):
      extra_loggers.append(TQDMLogger(log_frequency=log_interval))
    if not any(isinstance(item, ConsoleLogger) for item in extra_loggers):
      extra_loggers.append(ConsoleLogger(log_frequency=log_interval))
  if not extra_loggers:
    return NoOpLogger()
  if len(extra_loggers) == 1:
    return extra_loggers[0]
  return CompositeLogger(extra_loggers)


def _format_scalar_mapping(
    values: Mapping[str, float | jt.Float[jt.Array, ""]],
    *,
    exclude_keys: frozenset[str] = frozenset(),
) -> str:
  """Formats scalar mapping entries as `'name: 0.123456 | ...'`."""
  formatted_parts: list[str] = []
  for item_name, item_value in values.items():
    if item_name in exclude_keys:
      continue
    formatted_parts.append(f"{item_name}: {float(item_value):.6f}")
  return " | ".join(formatted_parts)
