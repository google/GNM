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

from collections.abc import Callable, Mapping, Sequence
import dataclasses
from typing import cast

from absl.testing import absltest
from gnm.prediction import gnm_loader
from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import first_order_fitter
from gnm.prediction.fitter import forward as forward_module
from gnm.prediction.fitter import loggers
from gnm.prediction.fitter import optimizer as opt_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import results as results_module
from gnm.prediction.fitter import sampling as sampling_module
from gnm.prediction.fitter import test_fixtures
from gnm.prediction.fitter.losses import face_losses
from gnm.prediction.fitter.metrics import pixel_reprojection
from gnm.prediction.fitter.processors import pipeline as pipeline_module
from gnm.shape import gnm_jax
from gnm.shape import gnm_numpy
from gnm.shape import gnm_test_utils
import jax.numpy as jnp
import numpy as np


class FirstOrderFitterTest(absltest.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.gnm_jnp = gnm_test_utils.load_gnm(gnm_jax.GNM, "v3", "head")
    self.gnm_np = gnm_test_utils.load_gnm(gnm_numpy.GNM, "v3", "head")
    gnm_loader.register_fitter_vertex_groups(self.gnm_np)
    self.fast_losses = tuple(
        face_losses.build_face_loss(
            gnm_np=self.gnm_np, include_anatomical_terms=False
        )
    )
    self.camera = camera_module.Camera.create(
        position=jnp.array([0.0, 0.0, -1.0]),
        focal_length=500.0,
        principal_point=(256.0, 256.0),
        image_size=(512, 512),
    )
    self.correspondences = test_fixtures.MockCorrespondences()

    self.fast_stages = (
        opt_module.StageConfig(
            name="fast_test_stage",
            num_steps=20,
            learning_rate=0.03,
            overrides={
                "gnm.identity.optimize": True,
                "gnm.expression.optimize": True,
                "gnm.rotations.optimize": True,
                "gnm.translation.optimize": True,
            },
        ),
    )

    def forward_fn(
        parameters: param_module.FittingParameters,
        collection: collection_module.Collection,
    ) -> forward_module.ForwardOutput:
      return forward_module.landmark_fitting_forward(
          gnm_jnp=self.gnm_jnp,
          parameters=parameters,
          collection=collection,
      )

    self.forward_fn = forward_fn

  def test_first_order_fitter_defaults_and_immutability(self) -> None:
    opt_fitter = first_order_fitter.FirstOrderFitter(
        stages=self.fast_stages,
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
    )
    self.assertIsInstance(opt_fitter.stages, tuple)
    self.assertIsInstance(opt_fitter.losses, tuple)
    self.assertEqual(opt_fitter.losses, self.fast_losses)
    self.assertIs(opt_fitter.forward_fn, self.forward_fn)
    self.assertEqual(opt_fitter.metrics, ())
    self.assertIsInstance(opt_fitter.logger, loggers.NoOpLogger)
    self.assertFalse(opt_fitter.verbose)
    with self.assertRaises(dataclasses.FrozenInstanceError):
      setattr(opt_fitter, "verbose", True)

  def test_first_order_fitter_multi_stage_fit_and_logger_lifecycle(
      self,
  ) -> None:
    mock_logger = test_fixtures.MockLogger()
    opt_fitter = first_order_fitter.FirstOrderFitter(
        stages=self.fast_stages,
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
        logger=mock_logger,
    )
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    obs = collection_module.Collection.from_single_image(
        jnp.zeros((10, 2)),
        correspondences=self.correspondences,
    )
    result = opt_fitter.fit(collection=obs, parameters=initial_params)
    self.assertTrue(mock_logger.started)
    self.assertTrue(mock_logger.initialization_ended)
    self.assertTrue(mock_logger.ended)
    self.assertIsInstance(result, results_module.StageFittingResult)

  def test_first_order_fitter_resolve_logger_verbose(self) -> None:
    custom_logger = test_fixtures.MockLogger()
    fitter_non_verbose = first_order_fitter.FirstOrderFitter(
        stages=self.fast_stages,
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
        logger=custom_logger,
        verbose=False,
    )
    self.assertIs(fitter_non_verbose.logger, custom_logger)

    fitter_verbose = first_order_fitter.FirstOrderFitter(
        stages=self.fast_stages,
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
        logger=custom_logger,
        verbose=True,
    )
    self.assertIsInstance(fitter_verbose.logger, loggers.CompositeLogger)
    self.assertIn(custom_logger, fitter_verbose.logger)

  def test_fit_stage_keyword_only_signature(self) -> None:
    opt_fitter = first_order_fitter.FirstOrderFitter(
        stages=self.fast_stages,
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
    )
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
    )
    obs = collection_module.Collection.from_single_image(
        jnp.zeros((10, 2)),
        correspondences=self.correspondences,
    )
    with self.assertRaises(TypeError):
      cast(Callable[..., object], opt_fitter.fit_stage)(
          initial_params, self.fast_stages[0], obs
      )

  def test_fit_stage_missing_collection_raises(self) -> None:
    opt_fitter = first_order_fitter.FirstOrderFitter(
        stages=self.fast_stages,
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
    )
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
    )
    with self.assertRaisesRegex(ValueError, "`collection` must be provided"):
      opt_fitter.fit_stage(
          parameters=initial_params,
          stage_config=self.fast_stages[0],
          collection=cast(collection_module.Collection, None),
      )

  def test_fit_stage_executes_steps(self) -> None:
    opt_fitter = first_order_fitter.FirstOrderFitter(
        stages=self.fast_stages,
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
    )
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
    )
    obs = collection_module.Collection.from_single_image(
        jnp.zeros((10, 2)),
        correspondences=self.correspondences,
    )
    result = opt_fitter.fit_stage(
        parameters=initial_params,
        stage_config=self.fast_stages[0],
        collection=obs,
    )
    self.assertIsInstance(result, results_module.StageFittingResult)
    self.assertEqual(result.num_steps_executed, self.fast_stages[0].num_steps)

  def test_fit_stage_with_custom_forward_fn(self) -> None:
    custom_forward_called = False

    def custom_forward(
        parameters: param_module.FittingParameters,
        collection: collection_module.Collection,
    ) -> forward_module.ForwardOutput:
      nonlocal custom_forward_called
      custom_forward_called = True
      return forward_module.landmark_fitting_forward(
          gnm_jnp=self.gnm_jnp,
          parameters=parameters,
          collection=collection,
      )

    opt_fitter = first_order_fitter.FirstOrderFitter(
        forward_fn=custom_forward,
        stages=self.fast_stages,
        losses=self.fast_losses,
    )
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
    )
    obs = collection_module.Collection.from_single_image(
        jnp.zeros((10, 2)),
        correspondences=self.correspondences,
    )
    result = opt_fitter.fit_stage(
        parameters=initial_params,
        stage_config=self.fast_stages[0],
        collection=obs,
    )
    self.assertTrue(custom_forward_called)
    self.assertIsInstance(result, results_module.StageFittingResult)

  def test_fit_stage_early_stopping_flag(self) -> None:
    opt_fitter = first_order_fitter.FirstOrderFitter(
        stages=self.fast_stages,
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
    )
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
    )
    observations = collection_module.Collection.from_single_image(
        jnp.zeros((10, 2)),
        correspondences=self.correspondences,
    )

    stage_early_stopping = opt_module.StageConfig(
        name="early_stop_test",
        num_steps=10,
        learning_rate=0.0,
        early_stopping=True,
    )
    result_early = opt_fitter.fit_stage(
        parameters=initial_params,
        stage_config=stage_early_stopping,
        collection=observations,
    )
    self.assertTrue(result_early.converged)
    self.assertEqual(result_early.num_steps_executed, 2)

    stage_no_early_stopping = opt_module.StageConfig(
        name="no_early_stop_test",
        num_steps=10,
        learning_rate=0.0,
        early_stopping=False,
    )
    result_full = opt_fitter.fit_stage(
        parameters=initial_params,
        stage_config=stage_no_early_stopping,
        collection=observations,
    )
    self.assertFalse(result_full.converged)
    self.assertEqual(result_full.num_steps_executed, 10)

  def test_fit_detects_per_frame_camera_image_size_mismatch(self) -> None:
    opt_fitter = first_order_fitter.FirstOrderFitter(
        stages=self.fast_stages,
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
    )
    per_frame_camera = camera_module.Camera.create(
        image_size=jnp.array([[16.0, 16.0], [32.0, 32.0]], dtype=jnp.float32),
        intrinsics_sharing=parameter_container.ParameterSharing.PER_FRAME,
    )
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=per_frame_camera,
        num_frames=2,
    )
    obs = collection_module.Collection.create(
        image=np.zeros((1, 2, 1, 16, 16, 3), dtype=np.uint8),
    )
    with self.assertRaisesRegex(ValueError, "does not match"):
      opt_fitter.fit(obs, initial_params)

  def test_fit_single_image(self) -> None:
    target_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    target_gnm = pending.require(target_params.gnm, "target_params.gnm")
    target_params = target_params.replace(
        gnm=target_gnm.replace(
            translation=target_gnm.translation.replace(
                value=jnp.array([[[[0.01, 0.01, 0.0]]]])
            )
        )
    )
    forward_output = forward_module.landmark_fitting_forward(
        gnm_jnp=self.gnm_jnp,
        parameters=target_params,
        collection=collection_module.Collection.from_single_image(
            points=jnp.zeros((10, 2)),
            correspondences=self.correspondences,
        ),
    )
    target_landmarks = forward_output.landmarks_2d
    assert target_landmarks is not None

    mock_logger = test_fixtures.MockLogger()
    obs = collection_module.Collection.from_single_image(
        points=target_landmarks[0, 0, 0],
        correspondences=self.correspondences,
    )
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    opt_fitter = first_order_fitter.FirstOrderFitter(
        stages=self.fast_stages,
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
        logger=mock_logger,
    )
    result = opt_fitter.fit(collection=obs, parameters=initial_params)

    self.assertTrue(mock_logger.started)
    self.assertTrue(mock_logger.ended)
    self.assertIsInstance(result, results_module.StageFittingResult)
    self.assertIsInstance(result.parameters, param_module.FittingParameters)
    self.assertIn("landmark_reprojection", result.final_losses)

  def test_fit_single_image_records_parameter_history_steps(self) -> None:
    target_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    target_gnm = pending.require(target_params.gnm, "target_params.gnm")
    target_params = target_params.replace(
        gnm=target_gnm.replace(
            translation=target_gnm.translation.replace(
                value=jnp.array([[[[0.01, 0.01, 0.0]]]])
            )
        )
    )
    forward_output = forward_module.landmark_fitting_forward(
        gnm_jnp=self.gnm_jnp,
        parameters=target_params,
        collection=collection_module.Collection.from_single_image(
            points=jnp.zeros((10, 2)),
            correspondences=self.correspondences,
        ),
    )
    target_landmarks = forward_output.landmarks_2d
    assert target_landmarks is not None

    history_logger = loggers.HistoryLogger(frequency=5)
    stages = (
        opt_module.StageConfig(
            name="step_verify_stage",
            num_steps=7,
            learning_rate=0.03,
            overrides={"gnm.translation.optimize": True},
        ),
    )

    obs = collection_module.Collection.from_single_image(
        points=target_landmarks[0, 0, 0],
        correspondences=self.correspondences,
    )
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    opt_fitter = first_order_fitter.FirstOrderFitter(
        stages=stages,
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
        logger=history_logger,
    )
    result = opt_fitter.fit(collection=obs, parameters=initial_params)
    self.assertIsInstance(result, results_module.StageFittingResult)

    recorded_steps = [
        step_number
        for step_number, _ in history_logger.history.parameter_history
    ]
    self.assertEqual(recorded_steps, [0, 5, 7])
    stage_recorded_steps = [
        step_number
        for step_number, _ in history_logger.history.stage_parameter_histories[
            0
        ]
    ]
    self.assertEqual(stage_recorded_steps, [0, 5, 7])
    for _, parameters in history_logger.history.parameter_history:
      self.assertIsInstance(parameters, param_module.FittingParameters)

  def test_fit_stage_passes_full_loss_and_metric_history_to_logger(
      self,
  ) -> None:
    recorded_stage_losses: list[dict[str, list[float]]] = []
    recorded_stage_metrics: list[dict[str, list[float]]] = []

    class StageHistoryCaptureLogger(loggers.Logger):

      def on_stage_end(
          self,
          stage_index: int,
          stage_config: opt_module.StageConfig,
          params: param_module.FittingParameters,
          final_stage_loss: float,
          stage_loss_history: Mapping[str, Sequence[float]],
          stage_metric_history: Mapping[str, Sequence[float]] | None = None,
      ) -> None:
        del stage_index, stage_config, params, final_stage_loss
        recorded_stage_losses.append(
            {k: list(v) for k, v in stage_loss_history.items()}
        )
        if stage_metric_history is not None:
          recorded_stage_metrics.append(
              {k: list(v) for k, v in stage_metric_history.items()}
          )

    opt_fitter = first_order_fitter.FirstOrderFitter(
        stages=(
            opt_module.StageConfig(
                name="capture_stage",
                num_steps=7,
                learning_rate=0.01,
            ),
        ),
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
        metrics=(pixel_reprojection.PixelReprojectionMetric(),),
        logger=StageHistoryCaptureLogger(),
    )
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
    )
    obs = collection_module.Collection.from_single_image(
        jnp.zeros((10, 2)),
        correspondences=self.correspondences,
    )
    opt_fitter.fit(collection=obs, parameters=initial_params)
    self.assertLen(recorded_stage_losses, 1)
    self.assertLen(recorded_stage_losses[0]["total"], 7)
    self.assertLen(recorded_stage_metrics, 1)
    self.assertLen(recorded_stage_metrics[0]["pixel_reprojection_error"], 7)

  def test_fit_same_person_images(self) -> None:
    num_frames = 3
    target_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=num_frames,
    )
    target_gnm = pending.require(target_params.gnm, "target_params.gnm")
    target_params = target_params.replace(
        gnm=target_gnm.replace(
            translation=target_gnm.translation.replace(
                value=jnp.array([[
                    [[0.01, 0.0, 0.0]],
                    [[-0.01, 0.0, 0.0]],
                    [[0.0, 0.01, 0.0]],
                ]])
            )
        )
    )
    forward_output = forward_module.landmark_fitting_forward(
        gnm_jnp=self.gnm_jnp,
        parameters=target_params,
        collection=collection_module.Collection.from_same_person_images(
            points=jnp.zeros((num_frames, 10, 2)),
            correspondences=self.correspondences,
        ),
    )
    target_landmarks = forward_output.landmarks_2d
    assert target_landmarks is not None

    obs = collection_module.Collection.from_same_person_images(
        points=target_landmarks[0, :, 0],
        correspondences=self.correspondences,
    )
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=num_frames,
    )
    opt_fitter = first_order_fitter.FirstOrderFitter(
        stages=self.fast_stages,
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
    )
    result = opt_fitter.fit(collection=obs, parameters=initial_params)

    self.assertIsInstance(result, results_module.StageFittingResult)
    result_gnm = pending.require(result.parameters.gnm, "result.parameters.gnm")
    self.assertEqual(
        result_gnm.identity.value.shape,
        (1, 1, 1, self.gnm_jnp.identity_dim),
    )
    evaluated = forward_module.landmark_fitting_forward(
        gnm_jnp=self.gnm_jnp,
        parameters=result.parameters,
        collection=obs,
    )
    self.assertEqual(
        evaluated.vertices.shape,
        (1, num_frames, 1, self.gnm_jnp.num_vertices, 3),
    )
    self.assertIn("landmark_reprojection", result.final_losses)

  def test_fit_multi_person_images(self) -> None:
    num_people = 2
    target_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=num_people,
        num_frames=1,
    )
    target_gnm = pending.require(target_params.gnm, "target_params.gnm")
    target_params = target_params.replace(
        gnm=target_gnm.replace(
            translation=target_gnm.translation.replace(
                value=jnp.array([[[[0.01, 0.0, 0.0]]], [[[-0.01, 0.0, 0.0]]]])
            )
        )
    )
    forward_output = forward_module.landmark_fitting_forward(
        gnm_jnp=self.gnm_jnp,
        parameters=target_params,
        collection=collection_module.Collection.from_multi_person_images(
            points=jnp.zeros((num_people, 10, 2)),
            correspondences=self.correspondences,
        ),
    )
    target_landmarks = forward_output.landmarks_2d
    assert target_landmarks is not None

    obs = collection_module.Collection.from_multi_person_images(
        points=target_landmarks[:, 0, 0],
        correspondences=self.correspondences,
    )
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=num_people,
        num_frames=1,
    )
    opt_fitter = first_order_fitter.FirstOrderFitter(
        stages=self.fast_stages,
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
    )
    result = opt_fitter.fit(collection=obs, parameters=initial_params)

    self.assertIsInstance(result, results_module.StageFittingResult)
    result_gnm = pending.require(result.parameters.gnm, "result.parameters.gnm")
    self.assertEqual(
        result_gnm.identity.value.shape,
        (num_people, 1, 1, self.gnm_jnp.identity_dim),
    )
    evaluated = forward_module.landmark_fitting_forward(
        gnm_jnp=self.gnm_jnp,
        parameters=result.parameters,
        collection=obs,
    )
    self.assertEqual(
        evaluated.vertices.shape,
        (num_people, 1, 1, self.gnm_jnp.num_vertices, 3),
    )
    self.assertIn("landmark_reprojection", result.final_losses)

  def test_fit_video_with_temporal_loss(self) -> None:
    num_frames = 4
    target_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=num_frames,
    )
    target_gnm = pending.require(target_params.gnm, "target_params.gnm")
    target_params = target_params.replace(
        gnm=target_gnm.replace(
            translation=target_gnm.translation.replace(
                value=jnp.array([[
                    [[0.0, 0.0, 0.0]],
                    [[0.01, 0.0, 0.0]],
                    [[0.02, 0.0, 0.0]],
                    [[0.03, 0.0, 0.0]],
                ]])
            )
        )
    )
    forward_output = forward_module.landmark_fitting_forward(
        gnm_jnp=self.gnm_jnp,
        parameters=target_params,
        collection=collection_module.Collection.from_video(
            points=jnp.zeros((num_frames, 10, 2)),
            correspondences=self.correspondences,
        ),
    )
    target_landmarks = forward_output.landmarks_2d
    assert target_landmarks is not None

    video_stages = (
        opt_module.StageConfig(
            name="video_stage",
            num_steps=25,
            learning_rate=0.03,
            overrides={
                "gnm.identity.optimize": True,
                "gnm.expression.optimize": True,
                "gnm.rotations.optimize": True,
                "gnm.translation.optimize": True,
                "expression_temporal.weight": 1.0,
            },
        ),
    )

    obs = collection_module.Collection.from_video(
        points=target_landmarks[0, :, 0],
        correspondences=self.correspondences,
    )
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=num_frames,
    )
    opt_fitter = first_order_fitter.FirstOrderFitter(
        stages=video_stages,
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
    )
    result = opt_fitter.fit(collection=obs, parameters=initial_params)

    self.assertIsInstance(result, results_module.StageFittingResult)
    evaluated = forward_module.landmark_fitting_forward(
        gnm_jnp=self.gnm_jnp,
        parameters=result.parameters,
        collection=obs,
    )
    self.assertEqual(
        evaluated.vertices.shape,
        (1, num_frames, 1, self.gnm_jnp.num_vertices, 3),
    )
    self.assertIn("landmark_reprojection", result.final_losses)

  def test_fit_collection_with_explicit_stages(self) -> None:
    target_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    target_gnm = pending.require(target_params.gnm, "target_params.gnm")
    target_params = target_params.replace(
        gnm=target_gnm.replace(
            translation=target_gnm.translation.replace(
                value=jnp.array([[[[0.01, 0.01, 0.0]]]])
            )
        )
    )
    forward_output = forward_module.landmark_fitting_forward(
        gnm_jnp=self.gnm_jnp,
        parameters=target_params,
        collection=collection_module.Collection.from_single_image(
            points=jnp.zeros((10, 2)),
            correspondences=self.correspondences,
        ),
    )
    target_landmarks = forward_output.landmarks_2d
    assert target_landmarks is not None

    stages = [
        opt_module.StageConfig(
            name="stage1",
            num_steps=10,
            learning_rate=0.03,
            overrides={"gnm.translation.optimize": True},
        ),
        opt_module.StageConfig(
            name="stage2",
            num_steps=10,
            learning_rate=0.01,
            overrides={"gnm.translation.optimize": True},
        ),
    ]

    history_logger = loggers.HistoryLogger(frequency=1)
    obs = collection_module.Collection.from_single_image(
        points=target_landmarks[0, 0, 0],
        correspondences=self.correspondences,
    )
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    opt_fitter = first_order_fitter.FirstOrderFitter(
        stages=tuple(stages),
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
        logger=history_logger,
    )
    result = opt_fitter.fit(collection=obs, parameters=initial_params)
    self.assertIsInstance(result, results_module.StageFittingResult)
    self.assertEqual(result.num_steps_executed, 20)
    self.assertNotEmpty(history_logger.history.parameter_history)
    first_step_index, first_parameters = (
        history_logger.history.parameter_history[0]
    )
    self.assertEqual(first_step_index, 0)
    self.assertIsInstance(first_parameters, param_module.FittingParameters)

  def test_fit_records_pixel_reprojection_metric(self) -> None:
    history_logger = loggers.HistoryLogger(frequency=1)
    opt_fitter = first_order_fitter.FirstOrderFitter(
        stages=self.fast_stages,
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
        metrics=(pixel_reprojection.PixelReprojectionMetric(),),
        logger=history_logger,
    )
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    obs = collection_module.Collection.from_single_image(
        points=jnp.zeros((10, 2)),
        correspondences=self.correspondences,
    )
    result = opt_fitter.fit(collection=obs, parameters=initial_params)
    self.assertIn("pixel_reprojection_error", result.final_metrics)
    self.assertIn(
        "pixel_reprojection_error",
        history_logger.history.metric_history,
    )
    self.assertLen(
        history_logger.history.metric_history["pixel_reprojection_error"],
        self.fast_stages[0].num_steps,
    )

  def test_fit_stage_with_disabled_terms(self) -> None:
    opt_fitter = first_order_fitter.FirstOrderFitter(
        stages=(
            opt_module.StageConfig(
                name="stage_disable_terms",
                num_steps=2,
                disabled_terms=("expression_prior", "pose_prior"),
                learning_rate=0.01,
            ),
        ),
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
    )
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    obs = collection_module.Collection.from_single_image(
        points=jnp.zeros((10, 2)),
        correspondences=self.correspondences,
    )
    result = opt_fitter.fit(collection=obs, parameters=initial_params)
    self.assertNotIn("expression_prior", result.final_losses)
    self.assertNotIn("pose_prior", result.final_losses)
    self.assertIn("landmark_reprojection", result.final_losses)

  def test_fit_stage_with_uniform_frame_sampler(self) -> None:
    num_frames = 4
    opt_fitter = first_order_fitter.FirstOrderFitter(
        stages=(
            opt_module.StageConfig(
                name="uniform_sample_stage",
                num_steps=3,
                sampler=sampling_module.UniformFrameSampler(max_frames=2),
                trainable_keys=("gnm.translation",),
                learning_rate=0.1,
            ),
        ),
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
    )
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=num_frames,
    )
    obs = collection_module.Collection.from_video(
        points=jnp.zeros((num_frames, 10, 2)),
        correspondences=self.correspondences,
    )
    result = opt_fitter.fit(collection=obs, parameters=initial_params)
    self.assertEqual(result.num_steps_executed, 3)
    result_gnm = pending.require(result.parameters.gnm, "result.parameters.gnm")
    init_gnm = pending.require(initial_params.gnm, "initial_params.gnm")
    # UniformFrameSampler on 4 frames with max_frames=2 samples frames (0, 3).
    # Frames 0 and 3 were sampled and trainable -> updated!
    self.assertFalse(
        np.allclose(
            result_gnm.translation.value[:, 0, :, :],
            init_gnm.translation.value[:, 0, :, :],
        )
    )
    self.assertFalse(
        np.allclose(
            result_gnm.translation.value[:, 3, :, :],
            init_gnm.translation.value[:, 3, :, :],
        )
    )
    # Frames 1 and 2 were not sampled -> remained initial!
    np.testing.assert_allclose(
        result_gnm.translation.value[:, 1, :, :],
        init_gnm.translation.value[:, 1, :, :],
    )
    np.testing.assert_allclose(
        result_gnm.translation.value[:, 2, :, :],
        init_gnm.translation.value[:, 2, :, :],
    )

  def test_fit_stage_with_chunk_sampler_freeze_overlap(self) -> None:
    num_frames = 4
    opt_fitter = first_order_fitter.FirstOrderFitter(
        stages=(
            opt_module.StageConfig(
                name="chunk_stage",
                num_steps=2,
                sampler=sampling_module.ChunkSampler(
                    chunk_size=2,
                    overlap=1,
                    steps_per_chunk=2,
                    freeze_overlap=True,
                ),
                trainable_keys=("gnm.translation",),
                learning_rate=0.1,
            ),
        ),
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
    )
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=num_frames,
    )
    obs = collection_module.Collection.from_video(
        points=jnp.zeros((num_frames, 10, 2)),
        correspondences=self.correspondences,
    )
    result = opt_fitter.fit(collection=obs, parameters=initial_params)
    # 4 frames with chunk_size=2, overlap=1 gives 3 chunks:
    # [0, 1], [1, 2], [2, 3]. 3 chunks * 2 steps per chunk = 6 steps executed.
    self.assertEqual(result.num_steps_executed, 6)

  def test_first_order_fitter_as_processor_in_pipeline(self) -> None:
    opt_fitter = first_order_fitter.FirstOrderFitter(
        stages=self.fast_stages,
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
    )
    pipeline = pipeline_module.ProcessorPipeline(processors=[opt_fitter])
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    obs = collection_module.Collection.from_single_image(
        jnp.zeros((10, 2)),
        correspondences=self.correspondences,
    )
    out_collection, out_parameters = pipeline.process(obs, initial_params)
    self.assertIs(out_collection, obs)
    self.assertIsInstance(out_parameters, param_module.FittingParameters)

  def test_first_order_fitter_routing_keys_skips_losses_and_metrics(
      self,
  ) -> None:
    opt_fitter = first_order_fitter.FirstOrderFitter(
        stages=self.fast_stages,
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
    )
    routing_keys = opt_fitter.routing_keys
    self.assertNotIn("losses", routing_keys)
    self.assertNotIn("metrics", routing_keys)

  def test_first_order_fitter_pipeline_overrides_by_name(self) -> None:
    opt_fitter = first_order_fitter.FirstOrderFitter(
        stages=self.fast_stages,
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
    )
    pipeline = pipeline_module.ProcessorPipeline(processors=[opt_fitter])
    updated_pipeline = pipeline.replace_by_path(
        {"FirstOrderFitter.stages.0.num_steps": 2}
    )
    updated_fitter = updated_pipeline.processors[0]
    self.assertIsInstance(updated_fitter, first_order_fitter.FirstOrderFitter)
    self.assertEqual(updated_fitter.stages[0].num_steps, 2)

  def test_chunk_sampler_early_stopping_steps_per_chunk_one(self) -> None:
    num_frames = 4
    sampler = sampling_module.ChunkSampler(
        chunk_size=2,
        overlap=1,
        steps_per_chunk=1,
        freeze_overlap=False,
    )
    stage = opt_module.StageConfig(
        name="chunk_early_stop",
        num_steps=10,
        sampler=sampler,
        early_stopping=True,
        convergence_atol=1e-5,
        convergence_rtol=1e-5,
        learning_rate=0.0,
    )
    opt_fitter = first_order_fitter.FirstOrderFitter(
        stages=(stage,),
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
    )
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=num_frames,
    )
    obs = collection_module.Collection.from_video(
        points=jnp.zeros((num_frames, 10, 2)),
        correspondences=self.correspondences,
    )
    result = opt_fitter.fit(collection=obs, parameters=initial_params)
    num_chunks = len(sampler.setup(num_frames).chunks)
    # Early stopping should run at least 2 full passes (2 * num_chunks).
    self.assertTrue(result.converged)
    self.assertGreaterEqual(result.num_steps_executed, 2 * num_chunks)

  def test_chunk_sampler_early_stop_multi_step_visits_all_chunks(
      self,
  ) -> None:
    num_frames = 4
    sampler = sampling_module.ChunkSampler(
        chunk_size=2,
        overlap=1,
        steps_per_chunk=5,
        freeze_overlap=False,
    )
    stage = opt_module.StageConfig(
        name="chunk_early_stop_multi",
        num_steps=15,
        sampler=sampler,
        early_stopping=True,
        convergence_atol=1e-5,
        convergence_rtol=1e-5,
        learning_rate=0.0,
    )
    visited_steps: list[int] = []
    history_logger = loggers.HistoryLogger(frequency=3)

    class StepCaptureLogger(loggers.Logger):

      def on_step_start(
          self,
          stage_index: int,
          step_index: int,
          params: param_module.FittingParameters,
      ) -> None:
        del stage_index, params
        visited_steps.append(step_index)

    opt_fitter = first_order_fitter.FirstOrderFitter(
        stages=(stage,),
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
        logger=loggers.CompositeLogger(
            loggers=(StepCaptureLogger(), history_logger)
        ),
    )
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=num_frames,
    )
    obs = collection_module.Collection.from_video(
        points=jnp.zeros((num_frames, 10, 2)),
        correspondences=self.correspondences,
    )
    result = opt_fitter.fit(collection=obs, parameters=initial_params)
    num_chunks = len(sampler.setup(num_frames).chunks)
    self.assertEqual(visited_steps, list(range(result.num_steps_executed)))
    self.assertTrue(result.converged)
    # Each chunk converges early before consuming all 5 steps.
    self.assertGreaterEqual(result.num_steps_executed, 2 * num_chunks)
    self.assertLess(
        result.num_steps_executed, num_chunks * sampler.steps_per_chunk
    )
    stage_steps = [
        step_num
        for step_num, _ in history_logger.history.stage_parameter_histories[0]
    ]
    self.assertEqual(stage_steps, sorted(stage_steps))
    self.assertEqual(stage_steps[-1], result.num_steps_executed)

  def test_stage_parameter_overrides_stay_scoped_to_stage(self) -> None:
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    obs = collection_module.Collection.from_video(
        points=jnp.zeros((1, 10, 2)),
        correspondences=self.correspondences,
    )
    stage_frozen = opt_module.StageConfig(
        name="freeze_translation",
        num_steps=2,
        learning_rate=0.05,
        overrides={"gnm.translation.optimize": False},
    )
    stage_unfrozen = opt_module.StageConfig(
        name="resume_translation",
        num_steps=2,
        learning_rate=0.05,
    )
    opt_fitter = first_order_fitter.FirstOrderFitter(
        stages=(stage_frozen, stage_unfrozen),
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
    )
    result = opt_fitter.fit(collection=obs, parameters=initial_params)
    gnm_result = pending.require(result.parameters.gnm, "gnm")
    self.assertTrue(gnm_result.translation.optimize)
    self.assertFalse(
        np.allclose(
            np.asarray(gnm_result.translation.value),
            np.asarray(
                pending.require(initial_params.gnm, "gnm").translation.value
            ),
        )
    )

  def test_fit_raises_on_empty_stages(self) -> None:
    empty_fitter = first_order_fitter.FirstOrderFitter(
        stages=(),
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
    )
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    obs = collection_module.Collection.from_video(
        points=jnp.zeros((1, 10, 2)),
        correspondences=self.correspondences,
    )
    with self.assertRaisesRegex(ValueError, "non-empty"):
      empty_fitter.fit(collection=obs, parameters=initial_params)

  def test_fit_raises_on_mismatched_image_size(self) -> None:
    opt_fitter = first_order_fitter.FirstOrderFitter(
        stages=self.fast_stages,
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
    )
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    obs = collection_module.Collection.from_single_image(
        points=jnp.zeros((10, 2)),
        correspondences=self.correspondences,
        image=jnp.zeros((64, 64, 3), dtype=jnp.uint8),
    )
    with self.assertRaisesRegex(ValueError, "image_size"):
      opt_fitter.fit(collection=obs, parameters=initial_params)

  def test_fit_stage_raises_on_invalid_stage_config(self) -> None:
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    obs = collection_module.Collection.from_single_image(
        points=jnp.zeros((10, 2)),
        correspondences=self.correspondences,
    )
    opt_fitter = first_order_fitter.FirstOrderFitter(
        stages=self.fast_stages,
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
    )

    unknown_override_stage = opt_module.StageConfig(
        name="unknown_override",
        num_steps=2,
        overrides={"nonexistent_term.weight": 1.0},
    )
    with self.assertRaisesRegex(ValueError, "unknown override keys"):
      opt_fitter.fit_stage(
          parameters=initial_params,
          stage_config=unknown_override_stage,
          collection=obs,
      )

    non_optimize_stage = opt_module.StageConfig(
        name="non_optimize_override",
        num_steps=2,
        overrides={"gnm.translation.value": 1.0},
    )
    with self.assertRaisesRegex(ValueError, r"\.optimize"):
      opt_fitter.fit_stage(
          parameters=initial_params,
          stage_config=non_optimize_stage,
          collection=obs,
      )

    unknown_disabled_stage = opt_module.StageConfig(
        name="unknown_disabled",
        num_steps=2,
        disabled_terms=("nonexistent_term",),
    )
    with self.assertRaisesRegex(ValueError, "unknown disabled_terms"):
      opt_fitter.fit_stage(
          parameters=initial_params,
          stage_config=unknown_disabled_stage,
          collection=obs,
      )

  def test_fit_stage_early_stopping_exits_on_non_finite_loss(self) -> None:
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    gnm_params = pending.require(initial_params.gnm, "gnm")
    nan_params = initial_params.with_overrides({
        "gnm.identity.value": jnp.full_like(gnm_params.identity.value, jnp.nan),
    })
    obs = collection_module.Collection.from_single_image(
        points=jnp.zeros((10, 2)),
        correspondences=self.correspondences,
    )
    nan_stage = opt_module.StageConfig(
        name="nan_early_stop",
        num_steps=10,
        early_stopping=True,
    )
    opt_fitter = first_order_fitter.FirstOrderFitter(
        stages=(nan_stage,),
        forward_fn=self.forward_fn,
        losses=self.fast_losses,
    )
    with self.assertLogs(level="WARNING") as log_capture:
      result = opt_fitter.fit_stage(
          parameters=nan_params,
          stage_config=nan_stage,
          collection=obs,
      )
    self.assertEqual(result.num_steps_executed, 1)
    self.assertFalse(result.converged)
    self.assertTrue(
        any("non-finite loss" in message for message in log_capture.output)
    )


if __name__ == "__main__":
  absltest.main()
