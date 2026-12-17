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

"""Shared test doubles for `gnm.prediction.fitter` unit tests."""

from collections.abc import Mapping, Sequence
import dataclasses

from gnm.prediction.fitter import loggers
from gnm.prediction.fitter import optimizer as optimizer_module
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import results as results_module
import jax.numpy as jnp
import jaxtyping as jt


@dataclasses.dataclass(frozen=True, kw_only=True)
class MockCorrespondences:
  """Mock landmark correspondences extractor for unit tests.

  Attributes:
    num_landmarks: Number of leading mesh vertices to extract as landmarks. When
      `None`, returns all input vertices unchanged.
    reported_num_points: Explicit `num_points` value returned when
      `num_landmarks` is `None`.
  """

  num_landmarks: int | None = 10
  reported_num_points: int | None = None

  def apply(
      self,
      vertices: jt.Float[jt.ArrayLike, "... V 3"],
      batch_dims: int = 0,
  ) -> jt.Float[jt.Array, "... N 3"]:
    """Extracts leading landmark vertices or returns all vertices as JAX."""
    del batch_dims
    vertices_array = jnp.asarray(vertices)
    if self.num_landmarks is None:
      return vertices_array
    return vertices_array[..., : self.num_landmarks, :]

  @property
  def num_points(self) -> int:
    """Returns the number of landmarks represented by this mock."""
    if self.num_landmarks is not None:
      return self.num_landmarks
    assert self.reported_num_points is not None
    return self.reported_num_points


class MockLogger(loggers.Logger):
  """Mock logger recording callback invocations for unit tests.

  Attributes:
    events: Ordered list of lifecycle callback event names recorded so far.
  """

  def __init__(self) -> None:
    self.events: list[str] = []

  @property
  def started(self) -> bool:
    """Whether `on_optimization_start` has been called."""
    return "on_optimization_start" in self.events

  @property
  def initialization_ended(self) -> bool:
    """Whether `on_initialization_end` has been called."""
    return "on_initialization_end" in self.events

  @property
  def ended(self) -> bool:
    """Whether `on_optimization_end` has been called."""
    return "on_optimization_end" in self.events

  def on_optimization_start(
      self,
      initial_params: param_module.FittingParameters,
      stages: Sequence[optimizer_module.StageConfig],
  ) -> None:
    del initial_params, stages
    self.events.append("on_optimization_start")

  def on_initialization_end(
      self, params: param_module.FittingParameters
  ) -> None:
    del params
    self.events.append("on_initialization_end")

  def on_stage_start(
      self,
      stage_index: int,
      stage_config: optimizer_module.StageConfig,
      params: param_module.FittingParameters,
      num_steps: int | None = None,
  ) -> None:
    del stage_config, params, num_steps
    self.events.append(f"on_stage_start_{stage_index}")

  def on_step_start(
      self,
      stage_index: int,
      step_index: int,
      params: param_module.FittingParameters,
  ) -> None:
    del params
    self.events.append(f"on_step_start_{stage_index}_{step_index}")

  def on_step_end(
      self,
      stage_index: int,
      step_index: int,
      params: param_module.FittingParameters,
      loss: float | jnp.ndarray,
      loss_dict: Mapping[str, float | jnp.ndarray],
      metrics: Mapping[str, float | jnp.ndarray] | None = None,
  ) -> None:
    del params, loss, loss_dict, metrics
    self.events.append(f"on_step_end_{stage_index}_{step_index}")

  def on_stage_end(
      self,
      stage_index: int,
      stage_config: optimizer_module.StageConfig,
      params: param_module.FittingParameters,
      final_stage_loss: float,
      stage_loss_history: Mapping[str, Sequence[float]],
      stage_metric_history: Mapping[str, Sequence[float]] | None = None,
  ) -> None:
    del stage_config, params, final_stage_loss
    del stage_loss_history, stage_metric_history
    self.events.append(f"on_stage_end_{stage_index}")

  def on_optimization_end(
      self, final_result: results_module.StageFittingResult
  ) -> None:
    del final_result
    self.events.append("on_optimization_end")
