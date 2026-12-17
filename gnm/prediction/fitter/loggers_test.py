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

from unittest import mock

from absl.testing import absltest
from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import loggers
from gnm.prediction.fitter import optimizer as optimizer_module
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import results as results_module
from gnm.prediction.fitter import test_fixtures
import jax.numpy as jnp
import tqdm.auto


class LoggersTest(absltest.TestCase):

  def test_history_dataclass_defaults(self) -> None:
    empty_history = loggers.History()
    self.assertEqual(empty_history.loss_history, {})
    self.assertEqual(empty_history.stage_loss_histories, [])
    self.assertEqual(empty_history.metric_history, {})
    self.assertEqual(empty_history.stage_metric_histories, [])
    self.assertEqual(empty_history.parameter_history, [])
    self.assertEqual(empty_history.stage_parameter_histories, [])
    self.assertEqual(empty_history.initialization_history, [])

  def test_base_logger_history_and_equality(self) -> None:
    mock_first = test_fixtures.MockLogger()
    mock_second = test_fixtures.MockLogger()
    self.assertEqual(mock_first.history, loggers.History())
    self.assertEqual(mock_first, mock_second)
    mock_first.events.append("event")
    self.assertNotEqual(mock_first, mock_second)

  def test_history_logger_accumulates_metrics(self) -> None:
    history_logger = loggers.HistoryLogger(frequency=1)
    stage_config_zero = optimizer_module.StageConfig(
        name="stage0", num_steps=10
    )
    stage_config_one = optimizer_module.StageConfig(name="stage1", num_steps=10)
    sample_params = _make_sample_params()

    history_logger.on_stage_start(0, stage_config_zero, sample_params)
    history_logger.on_step_end(
        0, 0, sample_params, loss=1.5, loss_dict={"landmark": 1.0, "prior": 0.5}
    )
    history_logger.on_step_end(
        0, 1, sample_params, loss=1.2, loss_dict={"landmark": 0.8, "prior": 0.4}
    )
    history_logger.on_stage_end(
        0,
        stage_config_zero,
        sample_params,
        final_stage_loss=1.2,
        stage_loss_history={},
    )

    history_logger.on_stage_start(1, stage_config_one, sample_params)
    history_logger.on_step_end(
        1, 0, sample_params, loss=0.9, loss_dict={"landmark": 0.6, "prior": 0.3}
    )
    history_logger.on_stage_end(
        1,
        stage_config_one,
        sample_params,
        final_stage_loss=0.9,
        stage_loss_history={},
    )

    history_obj = history_logger.history
    self.assertIsInstance(history_obj, loggers.History)
    self.assertEqual(history_obj.loss_history["landmark"], [1.0, 0.8, 0.6])
    self.assertEqual(history_obj.loss_history["prior"], [0.5, 0.4, 0.3])
    self.assertLen(history_obj.stage_loss_histories, 2)
    self.assertEqual(
        history_obj.stage_loss_histories[0]["landmark"], [1.0, 0.8]
    )
    self.assertEqual(history_obj.stage_loss_histories[1]["landmark"], [0.6])

  def test_history_logger_frequency(self) -> None:
    history_logger = loggers.HistoryLogger(frequency=2)
    stage_config = optimizer_module.StageConfig(name="stage0", num_steps=10)
    sample_params = _make_sample_params()
    history_logger.on_stage_start(0, stage_config, sample_params)
    history_logger.on_step_end(
        0, 0, sample_params, loss=1.0, loss_dict={"term": 1.0}
    )
    history_logger.on_step_end(
        0, 1, sample_params, loss=0.9, loss_dict={"term": 0.9}
    )
    history_logger.on_step_end(
        0, 2, sample_params, loss=0.8, loss_dict={"term": 0.8}
    )
    history_logger.on_step_end(
        0, 3, sample_params, loss=0.7, loss_dict={"term": 0.7}
    )
    self.assertEqual(history_logger.history.loss_history["term"], [0.9, 0.7])

  def test_history_logger_equality_with_different_internal_state(self) -> None:
    logger_one = loggers.HistoryLogger(frequency=1)
    logger_two = loggers.HistoryLogger(frequency=1)
    logger_three = loggers.HistoryLogger(frequency=2)

    self.assertEqual(logger_one, logger_two)
    self.assertNotEqual(logger_one, logger_three)

    sample_params = _make_sample_params(0.0)
    stage_config = optimizer_module.StageConfig(name="stage0", num_steps=10)
    logger_one.on_optimization_start(sample_params, [stage_config])
    logger_one.on_stage_start(0, stage_config, sample_params)
    step_params = _make_sample_params(1.0)
    logger_one.on_step_end(0, 0, step_params, 1.0, {"loss": 1.0})

    # compare=False on internal state ensures equality remains True based
    # on configuration.
    self.assertEqual(logger_one, logger_two)

  def test_history_logger_parameter_history(self) -> None:
    history_logger = loggers.HistoryLogger(frequency=2)
    stage_config_first = optimizer_module.StageConfig(
        name="stage0", num_steps=3
    )
    stage_config_second = optimizer_module.StageConfig(
        name="stage1", num_steps=2
    )

    params_stage0_init = _make_sample_params(0.0)
    params_step0 = _make_sample_params(1.0)
    params_step1 = _make_sample_params(2.0)
    params_step2 = _make_sample_params(3.0)
    params_stage0_final = _make_sample_params(4.0)

    history_logger.on_stage_start(0, stage_config_first, params_stage0_init)
    history_logger.on_step_end(0, 0, params_step0, 1.0, {"loss": 1.0})
    history_logger.on_step_end(0, 1, params_step1, 0.9, {"loss": 0.9})
    history_logger.on_step_end(0, 2, params_step2, 0.8, {"loss": 0.8})
    history_logger.on_stage_end(
        0, stage_config_first, params_stage0_final, 0.8, {}
    )

    self.assertEqual(
        history_logger.history.stage_parameter_histories[0],
        [
            (0, params_stage0_init),
            (2, params_step1),
            (3, params_stage0_final),
        ],
    )

    params_stage1_init = _make_sample_params(5.0)
    params_step3 = _make_sample_params(6.0)
    params_step4 = _make_sample_params(7.0)

    history_logger.on_stage_start(1, stage_config_second, params_stage1_init)
    history_logger.on_step_end(1, 0, params_step3, 0.7, {"loss": 0.7})
    history_logger.on_step_end(1, 1, params_step4, 0.6, {"loss": 0.6})
    history_logger.on_stage_end(1, stage_config_second, params_step4, 0.6, {})

    self.assertEqual(
        history_logger.history.stage_parameter_histories[1],
        [
            (0, params_stage1_init),
            (2, params_step4),
        ],
    )
    self.assertEqual(
        history_logger.history.parameter_history,
        [
            (0, params_stage0_init),
            (2, params_step1),
            (3, params_stage0_final),
            (5, params_step4),
        ],
    )

  def test_history_logger_frequency_subsampling_ten_steps(self) -> None:
    history_logger = loggers.HistoryLogger(frequency=5)
    stage_config = optimizer_module.StageConfig(name="stage0", num_steps=10)
    init_params = _make_sample_params(0.0)
    history_logger.on_optimization_start(init_params, [stage_config])
    history_logger.on_stage_start(0, stage_config, init_params)
    for step_index in range(10):
      step_params = _make_sample_params(float(step_index + 1))
      history_logger.on_step_end(0, step_index, step_params, 1.0, {"loss": 1.0})
    final_params = _make_sample_params(10.0)
    history_logger.on_stage_end(
        0, stage_config, final_params, 1.0, {"loss": [1.0] * 10}
    )
    recorded_steps = [
        step_number
        for step_number, _ in history_logger.history.parameter_history
    ]
    self.assertEqual(recorded_steps, [0, 5, 10])

  def test_history_logger_frequency_subsampling_twelve_steps(self) -> None:
    history_logger = loggers.HistoryLogger(frequency=5)
    stage_config = optimizer_module.StageConfig(name="stage0", num_steps=12)
    init_params = _make_sample_params(0.0)
    history_logger.on_optimization_start(init_params, [stage_config])
    history_logger.on_stage_start(0, stage_config, init_params)
    for step_index in range(12):
      step_params = _make_sample_params(float(step_index + 1))
      history_logger.on_step_end(0, step_index, step_params, 1.0, {"loss": 1.0})
    final_params = _make_sample_params(12.0)
    history_logger.on_stage_end(
        0, stage_config, final_params, 1.0, {"loss": [1.0] * 12}
    )
    recorded_steps = [
        step_number
        for step_number, _ in history_logger.history.parameter_history
    ]
    self.assertEqual(recorded_steps, [0, 5, 10, 12])

  def test_history_logger_loss_and_parameter_cadence_aligned(self) -> None:
    history_logger = loggers.HistoryLogger(frequency=3)
    stage_config = optimizer_module.StageConfig(name="stage0", num_steps=6)
    init_params = _make_sample_params(0.0)
    history_logger.on_stage_start(0, stage_config, init_params)

    for step_index in range(6):
      loss_value = float(step_index + 1)
      step_params = _make_sample_params(float(step_index + 1))
      history_logger.on_step_end(
          0,
          step_index,
          step_params,
          loss_value,
          {"loss": loss_value},
      )

    expected_steps = [3, 6]
    recorded_steps = [
        step_number
        for step_number, _ in history_logger.history.stage_parameter_histories[
            0
        ][1:]
    ]
    self.assertEqual(recorded_steps, expected_steps)
    self.assertEqual(history_logger.history.loss_history["loss"], [3.0, 6.0])

  def test_history_logger_initialization_end_records_pnp_params(self) -> None:
    history_logger = loggers.HistoryLogger(frequency=2)
    stage_config = optimizer_module.StageConfig(name="stage0", num_steps=3)

    pre_pnp_params = _make_sample_params(0.0)
    post_pnp_params = _make_sample_params(1.0)
    history_logger.on_optimization_start(pre_pnp_params, [stage_config])
    history_logger.on_initialization_end(post_pnp_params)
    self.assertEqual(
        history_logger.history.parameter_history[0], (0, post_pnp_params)
    )
    step_zero_entries = [
        recorded_step
        for recorded_step, _ in history_logger.history.parameter_history
        if recorded_step == 0
    ]
    self.assertLen(step_zero_entries, 1)

    step1_params = _make_sample_params(2.0)
    step2_params = _make_sample_params(3.0)
    step3_params = _make_sample_params(4.0)

    history_logger.on_stage_start(0, stage_config, post_pnp_params)
    history_logger.on_step_end(0, 0, step1_params, 1.0, {"loss": 1.0})
    history_logger.on_step_end(0, 1, step2_params, 0.9, {"loss": 0.9})
    history_logger.on_step_end(0, 2, step3_params, 0.8, {"loss": 0.8})
    history_logger.on_stage_end(0, stage_config, step3_params, 0.8, {})

    self.assertEqual(
        history_logger.history.parameter_history,
        [
            (0, post_pnp_params),
            (2, step2_params),
            (3, step3_params),
        ],
    )
    self.assertEqual(
        history_logger.history.stage_parameter_histories[0],
        [
            (0, post_pnp_params),
            (2, step2_params),
            (3, step3_params),
        ],
    )

  def test_history_logger_initialization_end_without_prior_step_zero(
      self,
  ) -> None:
    history_logger = loggers.HistoryLogger()
    initial_pnp_params = _make_sample_params(0.0)
    history_logger.on_initialization_end(initial_pnp_params)
    self.assertEqual(
        history_logger.history.parameter_history,
        [(0, initial_pnp_params)],
    )

  def test_tqdm_logger_lifecycle(self) -> None:
    mock_pbar = mock.create_autospec(tqdm.auto.tqdm, instance=True)
    with mock.patch("tqdm.auto.tqdm", return_value=mock_pbar) as mock_tqdm:
      tqdm_logger = loggers.TQDMLogger(log_frequency=2)
      stage_config = optimizer_module.StageConfig(
          name="alignment", num_steps=10
      )
      sample_params = _make_sample_params()

      tqdm_logger.on_stage_start(0, stage_config, sample_params)
      mock_tqdm.assert_called_once_with(total=10, desc="Stage 0 (alignment)")

      # Step 0: should update and set postfix (step_index == 0)
      tqdm_logger.on_step_end(0, 0, sample_params, loss=1.23456, loss_dict={})
      mock_pbar.update.assert_called_with(1)
      mock_pbar.set_postfix.assert_called_with(loss="1.2346")

      mock_pbar.set_postfix.reset_mock()
      # Step 1: should update and set postfix since frequency == 2 and
      # (1 + 1) % 2 == 0.
      tqdm_logger.on_step_end(0, 1, sample_params, loss=0.98765, loss_dict={})
      mock_pbar.set_postfix.assert_called_with(loss="0.9877")

      mock_pbar.set_postfix.reset_mock()
      # Step 2: (2 + 1) % 2 == 1, should NOT set postfix
      tqdm_logger.on_step_end(0, 2, sample_params, loss=0.5, loss_dict={})
      mock_pbar.set_postfix.assert_not_called()

      tqdm_logger.on_stage_end(0, stage_config, sample_params, 0.5, {})
      mock_pbar.close.assert_called_once()
      self.assertIsNone(tqdm_logger._progress_bar)

      # on_optimization_end when progress bar is None does nothing
      result = results_module.StageFittingResult(
          parameters=sample_params, final_losses={"total": 0.5}
      )
      tqdm_logger.on_optimization_end(result)

  def test_tqdm_logger_equality(self) -> None:
    logger_one = loggers.TQDMLogger(log_frequency=1)
    logger_two = loggers.TQDMLogger(log_frequency=1)
    logger_three = loggers.TQDMLogger(log_frequency=2)
    self.assertEqual(logger_one, logger_two)
    self.assertNotEqual(logger_one, logger_three)

  def test_composite_logger_deduplication(self) -> None:
    logger_one = loggers.HistoryLogger(frequency=1)
    logger_two = loggers.HistoryLogger(frequency=1)
    mock_one = test_fixtures.MockLogger()
    console_one = loggers.ConsoleLogger(log_frequency=5)

    composite = loggers.CompositeLogger(
        [logger_one, logger_two, mock_one, console_one]
    )
    self.assertLen(composite.loggers, 3)
    self.assertEqual(composite.loggers, (logger_one, mock_one, console_one))

    nested = loggers.CompositeLogger([logger_one, mock_one])
    outer = loggers.CompositeLogger([nested, console_one, logger_one])
    self.assertLen(outer.loggers, 3)
    self.assertEqual(outer.loggers, (logger_one, mock_one, console_one))

  def test_composite_logger_history_property(self) -> None:
    history_logger = loggers.HistoryLogger(frequency=1)
    mock_logger = test_fixtures.MockLogger()
    composite_with_history = loggers.CompositeLogger(
        [mock_logger, history_logger]
    )

    stage_config = optimizer_module.StageConfig(name="test_stage", num_steps=10)
    params0 = _make_sample_params(0.0)
    params1 = _make_sample_params(1.0)
    composite_with_history.on_stage_start(0, stage_config, params0)
    composite_with_history.on_step_end(0, 0, params1, 0.5, {"term": 0.5})

    self.assertEqual(composite_with_history.history, history_logger.history)
    self.assertEqual(
        composite_with_history.history.loss_history,
        {"term": [0.5], "total": [0.5]},
    )
    self.assertEqual(
        composite_with_history.history.parameter_history,
        [(0, params0), (1, params1)],
    )

    composite_without_history = loggers.CompositeLogger([mock_logger])
    self.assertEqual(composite_without_history.history, loggers.History())
    self.assertEqual(composite_without_history.history.loss_history, {})
    self.assertEqual(composite_without_history.history.parameter_history, [])

  def test_composite_logger_dispatches_to_all_loggers(self) -> None:
    mock_logger_first = test_fixtures.MockLogger()
    mock_logger_second = test_fixtures.MockLogger()
    mock_logger_first.events.append("init1")
    mock_logger_second.events.append("init2")
    composite = loggers.CompositeLogger([mock_logger_first, mock_logger_second])

    sample_params = _make_sample_params()
    stage_config = optimizer_module.StageConfig(name="stage0", num_steps=10)
    stages = [stage_config]
    result = results_module.StageFittingResult(
        parameters=sample_params, final_losses={"total": 1.0}
    )

    composite.on_optimization_start(sample_params, stages)
    composite.on_initialization_end(sample_params)
    composite.on_stage_start(0, stage_config, sample_params)
    composite.on_step_start(0, 0, sample_params)
    composite.on_step_end(0, 0, sample_params, 1.0, {})
    composite.on_stage_end(0, stage_config, sample_params, 1.0, {})
    composite.on_optimization_end(result)

    expected_events = [
        "on_optimization_start",
        "on_initialization_end",
        "on_stage_start_0",
        "on_step_start_0_0",
        "on_step_end_0_0",
        "on_stage_end_0",
        "on_optimization_end",
    ]
    self.assertEqual(mock_logger_first.events[1:], expected_events)
    self.assertEqual(mock_logger_second.events[1:], expected_events)

  def test_logger_addition_operator(self) -> None:
    logger_one = test_fixtures.MockLogger()
    logger_two = test_fixtures.MockLogger()
    logger_three = test_fixtures.MockLogger()
    logger_one.events.append("1")
    logger_two.events.append("2")
    logger_three.events.append("3")

    composite_one = logger_one + logger_two
    self.assertIsInstance(composite_one, loggers.CompositeLogger)
    self.assertLen(composite_one, 2)

    composite_two = composite_one + logger_three
    self.assertIsInstance(composite_two, loggers.CompositeLogger)
    self.assertLen(composite_two, 3)
    self.assertEqual(
        list(composite_two), [logger_one, logger_two, logger_three]
    )

  def test_console_logger_emits_formatted_progress(self) -> None:
    console = loggers.ConsoleLogger(log_frequency=2)
    sample_params = _make_sample_params()
    stages = [
        optimizer_module.StageConfig(name="stage0", num_steps=10),
        optimizer_module.StageConfig(name="stage1", num_steps=10),
    ]
    stage_config = stages[0]
    result = results_module.StageFittingResult(
        parameters=sample_params,
        final_losses={"total": 0.8, "loss_a": 0.4},
        final_metrics={"landmark_err": 0.05},
    )

    with mock.patch.object(tqdm.auto.tqdm, "write") as mock_write:
      console.on_optimization_start(sample_params, stages)
      mock_write.assert_called_with(
          "[Optimization] Starting pipeline with 2 stages."
      )

      console.on_stage_start(0, stage_config, sample_params)
      mock_write.assert_called_with("[Stage 0: stage0] Starting (10 steps).")

      console.on_stage_start(0, stage_config, sample_params, num_steps=25)
      mock_write.assert_called_with("[Stage 0: stage0] Starting (25 steps).")

      console.on_step_start(0, 0, sample_params)
      console.on_step_end(
          0,
          0,
          sample_params,
          1.0,
          {"total": 1.0, "loss_a": 0.5, "loss_b": 0.5},
          metrics={"landmark_err": 0.12},
      )
      mock_write.assert_called_with(
          "[Stage 0][Step    0] Loss: 1.000000 | loss_a: 0.500000 |"
          " loss_b: 0.500000 | Metrics: landmark_err: 0.120000"
      )

      mock_write.reset_mock()
      console.on_step_end(
          0, 1, sample_params, 0.9, {"loss_a": 0.45, "loss_b": 0.45}
      )
      mock_write.assert_not_called()

      console.on_step_end(0, 2, sample_params, 0.8, {"total": 0.8})
      mock_write.assert_called_with("[Stage 0][Step    2] Loss: 0.800000")

      console.on_stage_end(
          0,
          stage_config,
          sample_params,
          0.8,
          {"total": [1.0, 0.8], "loss_a": [0.5, 0.4], "loss_b": [0.5, 0.4]},
          stage_metric_history={"landmark_err": [0.12, 0.08]},
      )
      mock_write.assert_called_with(
          "[Stage 0: stage0] Finished. Final Loss: 0.800000 |"
          " loss_a: 0.400000 | loss_b: 0.400000 |"
          " Metrics: landmark_err: 0.080000"
      )

      console.on_optimization_end(result)
      mock_write.assert_called_with(
          "[Optimization Complete] Final Loss: 0.800000 |"
          " loss_a: 0.400000 | Metrics: landmark_err: 0.050000"
      )

  def test_history_logger_accumulates_user_metrics(self) -> None:
    history_logger = loggers.HistoryLogger(frequency=1)
    stage_config = optimizer_module.StageConfig(name="stage0", num_steps=3)
    sample_params = _make_sample_params()

    history_logger.on_stage_start(0, stage_config, sample_params)
    history_logger.on_step_end(
        0,
        0,
        sample_params,
        loss=1.0,
        loss_dict={"total": 1.0},
        metrics={"landmark_rmse": 0.15, "regularizer": 0.02},
    )
    history_logger.on_step_end(
        0,
        1,
        sample_params,
        loss=0.8,
        loss_dict={"total": 0.8},
        metrics={"landmark_rmse": 0.10, "regularizer": 0.01},
    )
    history_logger.on_stage_end(
        0,
        stage_config,
        sample_params,
        final_stage_loss=0.8,
        stage_loss_history={"total": [1.0, 0.8]},
        stage_metric_history={
            "landmark_rmse": [0.15, 0.10],
            "regularizer": [0.02, 0.01],
        },
    )

    history_obj = history_logger.history
    self.assertEqual(history_obj.metric_history["landmark_rmse"], [0.15, 0.10])
    self.assertEqual(history_obj.metric_history["regularizer"], [0.02, 0.01])
    self.assertLen(history_obj.stage_metric_histories, 1)
    self.assertEqual(
        history_obj.stage_metric_histories[0]["landmark_rmse"], [0.15, 0.10]
    )
    self.assertEqual(
        history_obj.stage_metric_histories[0]["regularizer"], [0.02, 0.01]
    )

  def test_tqdm_logger_metric_postfix(self) -> None:
    mock_pbar = mock.create_autospec(tqdm.auto.tqdm, instance=True)
    with mock.patch("tqdm.auto.tqdm", return_value=mock_pbar):
      tqdm_logger = loggers.TQDMLogger(log_frequency=1)
      stage_config = optimizer_module.StageConfig(name="stage0", num_steps=2)
      sample_params = _make_sample_params()

      tqdm_logger.on_stage_start(0, stage_config, sample_params)
      tqdm_logger.on_step_end(
          0,
          0,
          sample_params,
          loss=1.2345,
          loss_dict={},
          metrics={"rmse": 0.04567},
      )
      mock_pbar.set_postfix.assert_called_with(loss="1.2345", rmse="0.0457")

      tqdm_logger.on_stage_end(
          0,
          stage_config,
          sample_params,
          1.2345,
          {},
          stage_metric_history={"rmse": [0.04567]},
      )
      mock_pbar.close.assert_called_once()

  def test_composite_logger_forwards_metrics(self) -> None:
    history_logger = loggers.HistoryLogger(frequency=1)
    mock_logger = test_fixtures.MockLogger()
    composite = loggers.CompositeLogger([history_logger, mock_logger])

    sample_params = _make_sample_params()
    stage_config = optimizer_module.StageConfig(name="stage0", num_steps=1)
    composite.on_stage_start(0, stage_config, sample_params)
    composite.on_step_end(
        0,
        0,
        sample_params,
        loss=0.5,
        loss_dict={"total": 0.5},
        metrics={"error": 0.01},
    )
    composite.on_stage_end(
        0,
        stage_config,
        sample_params,
        0.5,
        stage_loss_history={"total": [0.5]},
        stage_metric_history={"error": [0.01]},
    )

    self.assertEqual(history_logger.history.metric_history["error"], [0.01])
    self.assertEqual(
        history_logger.history.stage_metric_histories[0]["error"], [0.01]
    )
    self.assertIn("on_step_end_0_0", mock_logger.events)
    self.assertIn("on_stage_end_0", mock_logger.events)

  def test_history_logger_initialization_history(self) -> None:
    history_logger = loggers.HistoryLogger()
    init_params = _make_sample_params(0.0)
    pnp_params = _make_sample_params(1.0)
    stage_config = optimizer_module.StageConfig(name="stage0", num_steps=5)
    history_logger.on_optimization_start(init_params, [stage_config])
    history_logger.on_initialization_end(pnp_params)
    self.assertEqual(
        history_logger.history.initialization_history,
        [init_params, pnp_params],
    )

  def test_noop_logger_callbacks_and_history(self) -> None:
    no_op_logger = loggers.NoOpLogger()
    sample_params = _make_sample_params()
    stage_config = optimizer_module.StageConfig(name="stage0", num_steps=5)
    result = results_module.StageFittingResult(parameters=sample_params)

    # Verify callbacks execute without raising errors.
    no_op_logger.on_optimization_start(sample_params, [stage_config])
    no_op_logger.on_initialization_end(sample_params)
    no_op_logger.on_stage_start(0, stage_config, sample_params)
    no_op_logger.on_step_start(0, 0, sample_params)
    no_op_logger.on_step_end(0, 0, sample_params, 1.0, {"loss": 1.0})
    no_op_logger.on_stage_end(0, stage_config, sample_params, 1.0, {})
    no_op_logger.on_optimization_end(result)

    self.assertEqual(no_op_logger.history, loggers.History())
    self.assertEqual(no_op_logger, loggers.NoOpLogger())

  def test_resolve_logger_none_returns_noop_logger(self) -> None:
    resolved = loggers.resolve_logger(None)
    self.assertIsInstance(resolved, loggers.NoOpLogger)

  def test_resolve_logger_noop_returns_noop_logger(self) -> None:
    resolved = loggers.resolve_logger(loggers.NoOpLogger())
    self.assertIsInstance(resolved, loggers.NoOpLogger)

  def test_resolve_logger_single_logger_returns_same_instance(self) -> None:
    mock_logger = test_fixtures.MockLogger()
    resolved = loggers.resolve_logger(mock_logger)
    self.assertIs(resolved, mock_logger)

  def test_resolve_logger_sequence_filters_noops_and_combines(self) -> None:
    mock_first = test_fixtures.MockLogger()
    mock_second = test_fixtures.MockLogger()
    mock_first.events.append("1")
    mock_second.events.append("2")
    resolved = loggers.resolve_logger(
        [mock_first, loggers.NoOpLogger(), mock_second]
    )
    self.assertIsInstance(resolved, loggers.CompositeLogger)
    self.assertEqual(resolved.loggers, (mock_first, mock_second))

  def test_resolve_logger_sequence_all_noops_returns_noop(self) -> None:
    resolved = loggers.resolve_logger(
        [loggers.NoOpLogger(), loggers.NoOpLogger()]
    )
    self.assertIsInstance(resolved, loggers.NoOpLogger)

  def test_resolve_logger_verbose_without_logger(self) -> None:
    resolved = loggers.resolve_logger(None, verbose=True, log_interval=5)
    self.assertIsInstance(resolved, loggers.CompositeLogger)
    self.assertLen(resolved.loggers, 2)
    self.assertIsInstance(resolved.loggers[0], loggers.TQDMLogger)
    self.assertIsInstance(resolved.loggers[1], loggers.ConsoleLogger)
    self.assertEqual(resolved.loggers[0].log_frequency, 5)
    self.assertEqual(resolved.loggers[1].log_frequency, 5)

  def test_resolve_logger_verbose_with_logger(self) -> None:
    mock_logger = test_fixtures.MockLogger()
    resolved = loggers.resolve_logger(
        mock_logger, verbose=True, log_interval=10
    )
    self.assertIsInstance(resolved, loggers.CompositeLogger)
    self.assertLen(resolved.loggers, 3)
    self.assertIs(resolved.loggers[0], mock_logger)
    self.assertIsInstance(resolved.loggers[1], loggers.TQDMLogger)
    self.assertIsInstance(resolved.loggers[2], loggers.ConsoleLogger)

  def test_resolve_logger_verbose_deduplicates_console_logger(self) -> None:
    custom_console = loggers.ConsoleLogger(log_frequency=25)
    resolved = loggers.resolve_logger(
        custom_console, verbose=True, log_interval=10
    )
    self.assertIsInstance(resolved, loggers.CompositeLogger)
    self.assertLen(resolved.loggers, 2)
    self.assertIs(resolved.loggers[0], custom_console)
    self.assertIsInstance(resolved.loggers[1], loggers.TQDMLogger)
    self.assertEqual(resolved.loggers[0].log_frequency, 25)
    self.assertEqual(resolved.loggers[1].log_frequency, 10)

  def test_resolve_logger_verbose_flattens_composite_and_deduplicates(
      self,
  ) -> None:
    mock_logger = test_fixtures.MockLogger()
    custom_console = loggers.ConsoleLogger(log_frequency=25)
    custom_tqdm = loggers.TQDMLogger(log_frequency=15)
    composite_input = loggers.CompositeLogger(
        [mock_logger, custom_console, loggers.NoOpLogger()]
    )
    resolved = loggers.resolve_logger(
        [composite_input, loggers.CompositeLogger([custom_tqdm])],
        verbose=True,
        log_interval=10,
    )
    self.assertIsInstance(resolved, loggers.CompositeLogger)
    self.assertEqual(
        resolved.loggers, (mock_logger, custom_console, custom_tqdm)
    )
    self.assertEqual(custom_console.log_frequency, 25)
    self.assertEqual(custom_tqdm.log_frequency, 15)

  def test_history_logger_reuse_resets_history(self) -> None:
    history_logger = loggers.HistoryLogger(frequency=1)
    stage_config = optimizer_module.StageConfig(name="stage0", num_steps=5)
    sample_params1 = _make_sample_params(1.0)
    history_logger.on_optimization_start(sample_params1, [stage_config])
    history_logger.on_stage_start(0, stage_config, sample_params1)
    history_logger.on_step_end(0, 0, sample_params1, 1.0, {"loss": 1.0})
    history_logger.on_stage_end(
        0, stage_config, sample_params1, 1.0, {"loss": [1.0]}
    )
    self.assertNotEmpty(history_logger.history.loss_history)

    sample_params2 = _make_sample_params(2.0)
    history_logger.on_optimization_start(sample_params2, [stage_config])
    self.assertEqual(
        history_logger.history.parameter_history, [(0, sample_params2)]
    )
    self.assertEqual(history_logger.history.loss_history, {})
    self.assertEqual(history_logger.history.stage_loss_histories, [])

  def test_history_logger_dynamic_steps_in_stage(self) -> None:
    history_logger = loggers.HistoryLogger(frequency=10)
    stage_config = optimizer_module.StageConfig(name="stage0", num_steps=100)
    sample_params = _make_sample_params()
    history_logger.on_optimization_start(sample_params, [stage_config])
    history_logger.on_stage_start(0, stage_config, sample_params)
    for step_index in range(5):
      history_logger.on_step_end(
          0, step_index, sample_params, 1.0, {"loss": 1.0}
      )
    history_logger.on_stage_end(
        0, stage_config, sample_params, 1.0, {"loss": [1.0] * 5}
    )
    self.assertEqual(
        history_logger.history.stage_parameter_histories[0],
        [(0, sample_params), (5, sample_params)],
    )

  def test_console_logger_log_frequency_validation(self) -> None:
    with self.assertRaisesRegex(ValueError, "log_frequency must be >= 1"):
      loggers.ConsoleLogger(log_frequency=0)
    with self.assertRaisesRegex(ValueError, "log_frequency must be >= 1"):
      loggers.ConsoleLogger(log_frequency=-1)

  def test_logger_on_stage_start_custom_num_steps(self) -> None:
    console = loggers.ConsoleLogger(log_frequency=1)
    stage_config = optimizer_module.StageConfig(name="stage0", num_steps=10)
    sample_params = _make_sample_params()
    console.on_stage_start(0, stage_config, sample_params, num_steps=25)

    mock_pbar = mock.create_autospec(tqdm.auto.tqdm, instance=True)
    with mock.patch("tqdm.auto.tqdm", return_value=mock_pbar) as mock_tqdm:
      tqdm_logger = loggers.TQDMLogger()
      tqdm_logger.on_stage_start(0, stage_config, sample_params, num_steps=30)
      mock_tqdm.assert_called_once_with(total=30, desc="Stage 0 (stage0)")

    composite = loggers.CompositeLogger([console, tqdm_logger])
    composite.on_stage_start(0, stage_config, sample_params, num_steps=40)


def _make_sample_params(tag: float = 0.0) -> param_module.FittingParameters:
  """Constructs a minimal valid FittingParameters instance for testing."""
  gnm_params = param_module.GNMParameters.create(
      identity=jnp.zeros((1, 10), dtype=jnp.float32),
      expression=jnp.zeros((1, 10), dtype=jnp.float32),
      rotations=jnp.zeros((1, 1, 1, 3), dtype=jnp.float32),
      translation=jnp.full((1, 1, 3), tag, dtype=jnp.float32),
  )
  camera = camera_module.Camera.create(image_size=(512, 512))
  return param_module.FittingParameters(gnm=gnm_params, camera=camera)


if __name__ == "__main__":
  absltest.main()
