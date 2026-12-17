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

import functools
from typing import cast

from absl.testing import absltest
from gnm.prediction import gnm_loader
from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import forward as forward_module
from gnm.prediction.fitter import landmarks as landmarks_module
from gnm.prediction.fitter import optimizer as opt_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import results
from gnm.prediction.fitter import sampling as sampling_module
from gnm.prediction.fitter import test_fixtures
from gnm.prediction.fitter.losses import composite
from gnm.prediction.fitter.losses import face_losses
from gnm.prediction.fitter.metrics import pixel_reprojection
from gnm.shape import gnm_jax
from gnm.shape import gnm_numpy
from gnm.shape import gnm_test_utils
import jax
import jax.numpy as jnp
import numpy as np
import optax


class OptimizerTest(absltest.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.gnm_jnp = gnm_test_utils.load_gnm(gnm_jax.GNM, "v3", "head")
    self.gnm_np = gnm_test_utils.load_gnm(gnm_numpy.GNM, "v3", "head")
    gnm_loader.register_fitter_vertex_groups(self.gnm_np)
    self.camera = camera_module.Camera.create(
        orientation=jnp.eye(3),
        position=jnp.array([0.0, 0.0, -1.0]),
        focal_length=jnp.array(500.0),
        principal_point=jnp.array([256.0, 256.0]),
        image_size=(512, 512),
    )
    self.correspondences = test_fixtures.MockCorrespondences()

  def test_stage_config_get_optimizer(self) -> None:
    default_stage = opt_module.StageConfig(
        name="default_stage", learning_rate=0.05
    )
    default_optimizer = default_stage.get_optimizer()
    self.assertIsInstance(default_optimizer, optax.GradientTransformation)

    custom_tx = optax.sgd(0.01)
    custom_stage = opt_module.StageConfig(
        name="custom_stage", optimizer=custom_tx
    )
    self.assertIs(custom_stage.get_optimizer(), custom_tx)

    callable_stage = opt_module.StageConfig(
        name="callable_stage",
        optimizer=optax.sgd,
        learning_rate=0.02,
    )
    self.assertIsInstance(
        callable_stage.get_optimizer(), optax.GradientTransformation
    )

    adamw_stage = opt_module.StageConfig(
        name="adamw_stage",
        optimizer=functools.partial(optax.adamw, weight_decay=1e-4),
        learning_rate=0.01,
    )
    self.assertIsInstance(
        adamw_stage.get_optimizer(), optax.GradientTransformation
    )

    schedule_stage = opt_module.StageConfig(
        name="schedule_stage",
        learning_rate=optax.cosine_decay_schedule(0.01, 50),
    )
    self.assertIsInstance(
        schedule_stage.get_optimizer(), optax.GradientTransformation
    )

  def test_stage_config_attributes(self) -> None:
    stage = opt_module.StageConfig(
        name="config_stage",
        num_steps=50,
        learning_rate=0.005,
        overrides={"gnm.translation.optimize": True},
    )
    self.assertEqual(stage.name, "config_stage")
    self.assertEqual(stage.num_steps, 50)
    self.assertEqual(stage.learning_rate, 0.005)
    self.assertFalse(stage.early_stopping)
    self.assertIn("gnm.translation.optimize", stage.overrides)

    early_stop_stage = opt_module.StageConfig(
        name="early_stop",
        early_stopping=True,
    )
    self.assertTrue(early_stop_stage.early_stopping)

  def test_apply_stage_parameter_overrides(self) -> None:
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    stage = opt_module.StageConfig(
        name="override_stage",
        overrides={
            "gnm.identity.optimize": False,
            "gnm.expression.optimize": True,
            "gnm.rotations.optimize": False,
            "gnm.translation.optimize": True,
            "camera.position.optimize": False,
            "camera.rotation.optimize": False,
            "camera.focal_length.optimize": False,
            "camera.principal_point.optimize": False,
            "pose_prior.weight": 0.1,
        },
    )
    updated_params = opt_module.apply_stage_parameter_overrides(
        params=initial_params,
        stage_config=stage,
    )
    updated_gnm = pending.require(updated_params.gnm, "updated_params.gnm")
    updated_cam = pending.require(
        updated_params.camera, "updated_params.camera"
    )
    self.assertFalse(updated_gnm.identity.optimize)
    self.assertTrue(updated_gnm.expression.optimize)
    self.assertFalse(updated_gnm.rotations.optimize)
    self.assertTrue(updated_gnm.translation.optimize)
    self.assertFalse(updated_cam.position.optimize)
    self.assertFalse(updated_cam.rotation.optimize)
    self.assertFalse(updated_cam.focal_length.optimize)
    self.assertFalse(updated_cam.principal_point.optimize)

    cam_stage = opt_module.StageConfig(
        name="cam_stage",
        overrides={
            "camera.position.optimize": True,
        },
    )
    cam_updated = opt_module.apply_stage_parameter_overrides(
        params=updated_params,
        stage_config=cam_stage,
    )
    cam_updated_cam = pending.require(cam_updated.camera, "cam_updated.camera")
    self.assertTrue(cam_updated_cam.position.optimize)

    non_param_stage = opt_module.StageConfig(
        name="non_param_stage",
        overrides={"pose_prior.weight": 0.1},
    )
    ignored_params = opt_module.apply_stage_parameter_overrides(
        params=initial_params,
        stage_config=non_param_stage,
    )
    self.assertIs(ignored_params, initial_params)

  def test_configure_loss_terms_video_and_overrides(self) -> None:
    stage = opt_module.StageConfig(
        name="video_stage",
        overrides={
            "expression_temporal.weight": 5.0,
            "pose_temporal.weight": 2.0,
        },
    )
    loss_terms = composite.configure_loss_terms(
        face_losses.build_face_loss(
            gnm_np=self.gnm_np, include_anatomical_terms=False
        ),
        term_overrides=stage.overrides,
    )
    terms_by_name = {term.name: term for term in loss_terms}

    self.assertIn("expression_temporal", terms_by_name)
    self.assertIn("pose_temporal", terms_by_name)
    self.assertIn("translation_temporal", terms_by_name)
    self.assertEqual(terms_by_name["expression_temporal"].weight, 5.0)
    self.assertEqual(terms_by_name["pose_temporal"].weight, 2.0)

  def test_step_fn(self) -> None:
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    collection = collection_module.Collection.from_single_image(
        points=jnp.zeros((10, 2)),
        weights=jnp.ones(10),
        correspondences=self.correspondences,
    )
    stage = opt_module.StageConfig(
        name="step_test_stage",
        learning_rate=0.01,
        overrides={"gnm.translation.optimize": True},
    )
    active_losses = tuple(
        face_losses.build_face_loss(
            gnm_np=self.gnm_np, include_anatomical_terms=False
        )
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

    stage_optimizer = opt_module.create_stage_optimizer(
        stage_config=stage, params=initial_params
    )
    opt_state = stage_optimizer.init(cast(optax.Params, initial_params))

    reprojection_metric = pixel_reprojection.PixelReprojectionMetric()
    step_fn = opt_module.StepFn(
        forward_fn=forward_fn,
        losses=active_losses,
        optimizer_transform=stage_optimizer,
        collection=collection,
        metrics=[reprojection_metric],
        jit_compile=True,
    )

    total_loss, (loss_dict, forward_out, fitting_context) = (
        step_fn.evaluate_loss(initial_params)
    )
    self.assertGreaterEqual(float(total_loss), 0.0)
    self.assertIsInstance(loss_dict, dict)
    self.assertIsNotNone(forward_out)
    self.assertIsNotNone(fitting_context)

    step_out, new_opt_state = step_fn(initial_params, opt_state, 0)
    self.assertIsInstance(step_out, results.StepOutput)
    self.assertIsInstance(step_out.parameters, param_module.FittingParameters)
    self.assertIn("pixel_reprojection_error", step_out.metrics)
    self.assertIsNotNone(new_opt_state)

    uncompiled_step_fn = opt_module.StepFn(
        forward_fn=forward_fn,
        losses=active_losses,
        optimizer_transform=stage_optimizer,
        collection=collection,
        metrics=[reprojection_metric],
        jit_compile=False,
    )
    uncompiled_out, uncompiled_state = uncompiled_step_fn(
        initial_params, opt_state, 0
    )
    self.assertIsInstance(uncompiled_out, results.StepOutput)
    self.assertIsNotNone(uncompiled_state)

  def test_optimization_convergence_single_image(self) -> None:
    target_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    target_gnm = pending.require(target_params.gnm, "target_params.gnm")
    target_gnm = target_gnm.replace(
        translation=target_gnm.translation.replace(
            value=jnp.array([[[[0.02, -0.01, 0.0]]]])
        )
    )
    target_params = target_params.replace(gnm=target_gnm)

    sample_collection = collection_module.Collection.from_single_image(
        points=jnp.zeros((10, 2)),
        correspondences=self.correspondences,
    )
    forward_output = forward_module.landmark_fitting_forward(
        gnm_jnp=self.gnm_jnp,
        parameters=target_params,
        collection=sample_collection,
    )
    target_landmarks = forward_output.landmarks_2d
    assert target_landmarks is not None
    target_weights = jnp.ones(10)
    target_observations = collection_module.Collection.from_single_image(
        points=target_landmarks[0, 0, 0],
        weights=target_weights,
        correspondences=self.correspondences,
    )

    initial_parameters = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )

    stage = opt_module.StageConfig(
        name="test_stage",
        num_steps=150,
        learning_rate=2e-3,
        overrides={"gnm.translation.optimize": True},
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

    stage_optimizer = opt_module.create_stage_optimizer(
        stage_config=stage, params=initial_parameters
    )
    opt_state = stage_optimizer.init(cast(optax.Params, initial_parameters))

    reprojection_metric = pixel_reprojection.PixelReprojectionMetric()
    step_fn = opt_module.StepFn(
        forward_fn=forward_fn,
        losses=tuple(
            face_losses.build_face_loss(
                gnm_np=self.gnm_np, include_anatomical_terms=False
            )
        ),
        optimizer_transform=stage_optimizer,
        collection=target_observations,
        metrics=[reprojection_metric],
        jit_compile=True,
    )

    current_params = initial_parameters
    step_out = None
    for step_index in range(150):
      step_out, opt_state = step_fn(current_params, opt_state, step_index)
      current_params = step_out.parameters

    assert step_out is not None
    self.assertLess(float(step_out.total_loss), 0.05)
    current_gnm = pending.require(current_params.gnm, "current_params.gnm")
    np.testing.assert_allclose(
        current_gnm.translation.value,
        target_gnm.translation.value,
        atol=0.04,
    )
    self.assertIn("pixel_reprojection_error", step_out.metrics)
    self.assertLess(float(step_out.metrics["pixel_reprojection_error"]), 1.0)

  def test_stage_optimizer_stateful_execution(self) -> None:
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

    sample_collection = collection_module.Collection.from_single_image(
        points=jnp.zeros((10, 2)),
        correspondences=self.correspondences,
    )
    forward_output = forward_module.landmark_fitting_forward(
        gnm_jnp=self.gnm_jnp,
        parameters=target_params,
        collection=sample_collection,
    )
    target_landmarks = forward_output.landmarks_2d
    assert target_landmarks is not None
    target_weights = jnp.ones(10)
    target_observations = collection_module.Collection.from_single_image(
        points=target_landmarks[0, 0, 0],
        weights=target_weights,
        correspondences=self.correspondences,
    )

    initial_parameters = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )

    stage = opt_module.StageConfig(
        name="stateful_stage",
        num_steps=100,
        learning_rate=2e-3,
        overrides={"gnm.translation.optimize": True},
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

    stage_optimizer = opt_module.create_stage_optimizer(
        stage_config=stage, params=initial_parameters
    )
    opt_state = stage_optimizer.init(cast(optax.Params, initial_parameters))
    step_fn = opt_module.StepFn(
        forward_fn=forward_fn,
        losses=tuple(
            face_losses.build_face_loss(
                gnm_np=self.gnm_np, include_anatomical_terms=False
            )
        ),
        optimizer_transform=stage_optimizer,
        collection=target_observations,
        jit_compile=True,
    )
    current_params = initial_parameters
    step_out = None
    for step_index in range(100):
      step_out, opt_state = step_fn(current_params, opt_state, step_index)
      current_params = step_out.parameters
    assert step_out is not None
    self.assertLess(float(step_out.total_loss), 1.0)

  def test_stage_optimizer_records_loss_history(self) -> None:
    initial_parameters = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    target_landmarks = jnp.zeros((10, 2))
    target_weights = jnp.ones(10)
    target_observations = collection_module.Collection.from_single_image(
        points=target_landmarks,
        weights=target_weights,
        correspondences=self.correspondences,
    )

    stage = opt_module.StageConfig(
        name="history_stage",
        num_steps=4,
        overrides={"gnm.translation.optimize": True},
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

    stage_optimizer = opt_module.create_stage_optimizer(
        stage_config=stage, params=initial_parameters
    )
    opt_state = stage_optimizer.init(cast(optax.Params, initial_parameters))
    step_fn = opt_module.StepFn(
        forward_fn=forward_fn,
        losses=tuple(
            face_losses.build_face_loss(
                gnm_np=self.gnm_np, include_anatomical_terms=False
            )
        ),
        optimizer_transform=stage_optimizer,
        collection=target_observations,
        jit_compile=True,
    )
    loss_history: list[float] = []
    current_params = initial_parameters
    for step_index in range(4):
      step_out, opt_state = step_fn(current_params, opt_state, step_index)
      current_params = step_out.parameters
      loss_history.append(float(step_out.total_loss))

    self.assertLen(loss_history, 4)

  def test_multi_stage_optimizer_execution(self) -> None:
    initial_parameters = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    target_landmarks = jnp.zeros((10, 2))
    target_weights = jnp.ones(10)
    target_observations = collection_module.Collection.from_single_image(
        points=target_landmarks,
        weights=target_weights,
        correspondences=self.correspondences,
    )

    stages = (
        opt_module.StageConfig(name="stage_one", num_steps=2),
        opt_module.StageConfig(name="stage_two", num_steps=3),
    )
    total_steps = 0
    current_params = initial_parameters
    for stage in stages:

      def forward_fn(
          parameters: param_module.FittingParameters,
          collection: collection_module.Collection,
      ) -> forward_module.ForwardOutput:
        return forward_module.landmark_fitting_forward(
            gnm_jnp=self.gnm_jnp,
            parameters=parameters,
            collection=collection,
        )

      stage_optimizer = opt_module.create_stage_optimizer(
          stage_config=stage, params=current_params
      )
      opt_state = stage_optimizer.init(cast(optax.Params, current_params))
      step_fn = opt_module.StepFn(
          forward_fn=forward_fn,
          losses=tuple(
              face_losses.build_face_loss(
                  gnm_np=self.gnm_np, include_anatomical_terms=False
              )
          ),
          optimizer_transform=stage_optimizer,
          collection=target_observations,
      )
      for step_index in range(stage.num_steps):
        step_out, opt_state = step_fn(current_params, opt_state, step_index)
        current_params = step_out.parameters
        total_steps += 1

    self.assertEqual(total_steps, 5)

  def test_stage_optimizer_weight_decay(self) -> None:
    initial_parameters = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    stage_without_decay = opt_module.StageConfig(
        name="no_decay",
        learning_rate=0.1,
        optimizer=optax.sgd(0.1),
        overrides={"gnm.translation.optimize": True},
    )
    stage_with_decay = opt_module.StageConfig(
        name="with_decay",
        learning_rate=0.1,
        optimizer=optax.chain(
            optax.add_decayed_weights(0.5),
            optax.sgd(0.1),
        ),
        overrides={"gnm.translation.optimize": True},
    )
    optimizer_no_decay = opt_module.create_stage_optimizer(
        stage_config=stage_without_decay,
        params=initial_parameters,
    )
    optimizer_with_decay = opt_module.create_stage_optimizer(
        stage_config=stage_with_decay,
        params=initial_parameters,
    )

    state_no_decay = optimizer_no_decay.init(
        cast(optax.Params, initial_parameters)
    )
    state_with_decay = optimizer_with_decay.init(
        cast(optax.Params, initial_parameters)
    )

    zero_gradients = cast(
        param_module.FittingParameters,
        jax.tree.map(jnp.zeros_like, initial_parameters),
    )
    zero_gnm = pending.require(zero_gradients.gnm, "zero_gradients.gnm")
    init_gnm = pending.require(initial_parameters.gnm, "initial_parameters.gnm")
    small_gradients = zero_gradients.replace(
        gnm=zero_gnm.replace(
            translation=init_gnm.translation.replace(
                value=jnp.full((1, 1, 1, 3), 1e-7)
            )
        )
    )
    translation_value = jnp.array([[[[1.0, 2.0, 3.0]]]])
    test_params = initial_parameters.replace(
        gnm=init_gnm.replace(
            translation=init_gnm.translation.replace(value=translation_value)
        )
    )

    updates_no_decay, _ = optimizer_no_decay.update(
        cast(optax.Updates, small_gradients),
        state_no_decay,
        cast(optax.Params, test_params),
    )
    updates_with_decay, _ = optimizer_with_decay.update(
        cast(optax.Updates, small_gradients),
        state_with_decay,
        cast(optax.Params, test_params),
    )
    typed_updates_no_decay = cast(
        param_module.FittingParameters, updates_no_decay
    )
    typed_updates_with_decay = cast(
        param_module.FittingParameters, updates_with_decay
    )
    no_decay_gnm = pending.require(
        typed_updates_no_decay.gnm, "typed_updates_no_decay.gnm"
    )
    with_decay_gnm = pending.require(
        typed_updates_with_decay.gnm, "typed_updates_with_decay.gnm"
    )

    np.testing.assert_allclose(
        no_decay_gnm.translation.value,
        jnp.zeros_like(translation_value),
        atol=1e-5,
    )
    self.assertLess(
        float(with_decay_gnm.translation.value[0, 0, 0, 0]),
        -0.01,
    )

  def test_camera_parameter_active_masking(self) -> None:
    initial_parameters = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    stage = opt_module.StageConfig(
        name="camera_masking_stage",
        learning_rate=1.0,
        optimizer=optax.sgd(1.0),
        overrides={
            "camera.position.optimize": True,
            "camera.focal_length.optimize": False,
        },
    )
    optimizer_transform = opt_module.create_stage_optimizer(
        stage_config=stage,
        params=initial_parameters,
    )

    optimizer_state = optimizer_transform.init(
        cast(optax.Params, initial_parameters)
    )

    init_cam = pending.require(
        initial_parameters.camera, "initial_parameters.camera"
    )
    gradients = cast(
        param_module.FittingParameters,
        jax.tree.map(jnp.zeros_like, initial_parameters),
    )
    grad_cam = pending.require(gradients.camera, "gradients.camera")
    gradients = gradients.replace(
        camera=grad_cam.replace(
            position=init_cam.position.replace(
                value=jnp.ones_like(init_cam.position.value)
            ),
            focal_length=init_cam.focal_length.replace(
                value=jnp.ones_like(init_cam.focal_length.value)
            ),
        )
    )

    updates, _ = optimizer_transform.update(
        cast(optax.Updates, gradients),
        optimizer_state,
        cast(optax.Params, initial_parameters),
    )
    typed_updates = cast(param_module.FittingParameters, updates)
    updates_cam = pending.require(typed_updates.camera, "typed_updates.camera")

    np.testing.assert_allclose(
        updates_cam.position.value,
        -1.0 * jnp.ones_like(init_cam.position.value),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        updates_cam.focal_length.value,
        jnp.zeros_like(init_cam.focal_length.value),
        atol=1e-6,
    )

  def test_create_stage_optimizer_configurations(self) -> None:
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    stage = opt_module.StageConfig(name="config_test", learning_rate=0.01)
    tx = opt_module.create_stage_optimizer(
        stage_config=stage, params=initial_params
    )
    self.assertIsInstance(tx, optax.GradientTransformation)

    custom_stage = opt_module.StageConfig(
        name="custom_stage", optimizer=optax.sgd(0.01)
    )
    custom_tx = opt_module.create_stage_optimizer(
        stage_config=custom_stage, params=initial_params
    )
    self.assertIsInstance(custom_tx, optax.GradientTransformation)

    callable_stage = opt_module.StageConfig(
        name="callable_stage",
        optimizer=optax.sgd,
        learning_rate=0.02,
    )
    callable_tx = opt_module.create_stage_optimizer(
        stage_config=callable_stage, params=initial_params
    )
    self.assertIsInstance(callable_tx, optax.GradientTransformation)

  def test_freeze_zero_grads_preserves_inactive_frame_slices_under_adam(
      self,
  ) -> None:
    initial_parameters = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=3,
    )
    tx = opt_module.freeze_zero_grads(optax.adam(0.1))
    opt_state = tx.init(cast(optax.Params, initial_parameters))
    init_gnm = pending.require(initial_parameters.gnm, "initial_parameters.gnm")

    # Step 1: non-zero gradients on all 3 frames.
    step1_grads = cast(
        param_module.FittingParameters,
        jax.tree.map(jnp.zeros_like, initial_parameters),
    )
    step1_gnm = pending.require(step1_grads.gnm, "step1_grads.gnm")
    step1_gnm = step1_gnm.replace(
        translation=init_gnm.translation.replace(
            value=jnp.ones((1, 3, 1, 3), dtype=jnp.float32)
        )
    )
    step1_grads = step1_grads.replace(gnm=step1_gnm)
    updates_step1, state_step1 = tx.update(
        cast(optax.Updates, step1_grads),
        opt_state,
        cast(optax.Params, initial_parameters),
    )
    del updates_step1

    # Step 2: zero gradient on frame 1, non-zero gradient on frames 0 and 2.
    grad_frame_mask = jnp.array([[[[1.0]], [[0.0]], [[1.0]]]])
    step2_grads = step1_grads.replace(
        gnm=step1_gnm.replace(
            translation=init_gnm.translation.replace(
                value=jnp.ones((1, 3, 1, 3), dtype=jnp.float32)
                * grad_frame_mask
            )
        )
    )
    updates_step2, state_step2 = tx.update(
        cast(optax.Updates, step2_grads),
        state_step1,
        cast(optax.Params, initial_parameters),
    )
    typed_updates_step2 = cast(param_module.FittingParameters, updates_step2)
    updates2_gnm = pending.require(
        typed_updates_step2.gnm, "typed_updates_step2.gnm"
    )

    # Frame 1 update must be exact 0.0 despite Adam momentum from step 1.
    np.testing.assert_allclose(
        updates2_gnm.translation.value[:, 1, :, :],
        jnp.zeros((1, 1, 3)),
        atol=1e-7,
    )
    self.assertNotEqual(float(updates2_gnm.translation.value[0, 0, 0, 0]), 0.0)
    self.assertNotEqual(float(updates2_gnm.translation.value[0, 2, 0, 0]), 0.0)

    # Verify per-slice Adam count, mu, and nu advance only on active frames.
    param_leaves = jax.tree.leaves(
        initial_parameters,
        is_leaf=lambda node: isinstance(node, parameter_container.Parameter),
    )
    trans_leaf_index = next(
        i for i, leaf in enumerate(param_leaves) if leaf is init_gnm.translation
    )
    adam_state1 = cast(
        tuple[optax.ScaleByAdamState, object],
        cast(tuple[optax.OptState, ...], state_step1)[trans_leaf_index],
    )[0]
    adam_state2 = cast(
        tuple[optax.ScaleByAdamState, object],
        cast(tuple[optax.OptState, ...], state_step2)[trans_leaf_index],
    )[0]
    np.testing.assert_array_equal(
        jnp.asarray(adam_state1.count), jnp.array([[[1], [1], [1]]])
    )
    np.testing.assert_array_equal(
        jnp.asarray(adam_state2.count), jnp.array([[[2], [1], [2]]])
    )

    # Frame 1 mu and nu are unchanged from step 1, while active frames advance
    np.testing.assert_allclose(
        jnp.asarray(adam_state2.mu)[:, 1, :, :],
        jnp.asarray(adam_state1.mu)[:, 1, :, :],
        atol=1e-7,
    )
    np.testing.assert_allclose(
        jnp.asarray(adam_state2.nu)[:, 1, :, :],
        jnp.asarray(adam_state1.nu)[:, 1, :, :],
        atol=1e-7,
    )

    # Verify fresh optimizer step where frame 1 receives zero grad from start.
    fresh_state = tx.init(cast(optax.Params, initial_parameters))
    grad_only_frame0 = step1_grads.replace(
        gnm=step1_gnm.replace(
            translation=init_gnm.translation.replace(
                value=jnp.array(
                    [[[[1.0, 1.0, 1.0]], [[0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]]]]
                )
            )
        )
    )
    _, state_only0 = tx.update(
        cast(optax.Updates, grad_only_frame0),
        fresh_state,
        cast(optax.Params, initial_parameters),
    )
    adam_only0 = cast(
        tuple[optax.ScaleByAdamState, object],
        cast(tuple[optax.OptState, ...], state_only0)[trans_leaf_index],
    )[0]
    np.testing.assert_array_equal(
        jnp.asarray(adam_only0.count), jnp.array([[[1], [0], [0]]])
    )
    np.testing.assert_allclose(
        jnp.asarray(adam_only0.mu)[:, 1, :, :], jnp.zeros((1, 1, 3))
    )
    np.testing.assert_allclose(
        jnp.asarray(adam_only0.nu)[:, 1, :, :], jnp.zeros((1, 1, 3))
    )

  def test_freeze_zero_grads_camera_parameters_skew_and_position(self) -> None:
    initial_parameters = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    init_cam = pending.require(
        initial_parameters.camera, "initial_parameters.camera"
    )
    # Ensure position is 1D (3,) with semantic_rank 1.
    pos_param = init_cam.position.replace(value=jnp.zeros(3, dtype=jnp.float32))
    skew_param = parameter_container.Parameter.create(
        value=jnp.zeros((1, 2, 2), dtype=jnp.float32),
        semantic_rank=0,
    )
    if init_cam.skew is not None:
      cam_params = init_cam.replace(
          position=pos_param,
          skew=init_cam.skew.replace(
              value=jnp.zeros((1, 2, 2), dtype=jnp.float32)
          ),
      )
    else:
      cam_params = init_cam.replace(position=pos_param, skew=skew_param)
    test_params = initial_parameters.replace(camera=cam_params)

    tx = opt_module.freeze_zero_grads(optax.adam(0.1))
    opt_state = tx.init(cast(optax.Params, test_params))

    # Step 1: non-zero gradient on only coordinate 2 (z) of position (3,),
    # and only view 0 of frame 0 in skew (1, 2, 2).
    zero_grads = cast(
        param_module.FittingParameters,
        jax.tree.map(jnp.zeros_like, test_params),
    )
    zero_cam = pending.require(zero_grads.camera, "zero_grads.camera")
    step1_pos = zero_cam.position.replace(
        value=jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)
    )
    if zero_cam.skew is not None:
      step1_skew = zero_cam.skew.replace(
          value=jnp.array([[[1.0, 0.0], [0.0, 0.0]]], dtype=jnp.float32)
      )
      step1_cam = zero_cam.replace(position=step1_pos, skew=step1_skew)
    else:
      step1_cam = zero_cam.replace(position=step1_pos)
    step1_grads = zero_grads.replace(camera=step1_cam)

    updates1, state1 = tx.update(
        cast(optax.Updates, step1_grads),
        opt_state,
        cast(optax.Params, test_params),
    )
    typed_updates1 = cast(param_module.FittingParameters, updates1)
    updates1_cam = pending.require(
        typed_updates1.camera, "typed_updates1.camera"
    )

    # Position: all 3 coordinates should update because semantic_rank is 1
    self.assertNotEqual(float(updates1_cam.position.value[2]), 0.0)

    # Step 2: zero gradient on position, non-zero gradient on view 1 skew.
    step2_pos = zero_cam.position.replace(value=jnp.zeros(3, dtype=jnp.float32))
    if zero_cam.skew is not None:
      step2_skew = zero_cam.skew.replace(
          value=jnp.array([[[0.0, 1.0], [0.0, 0.0]]], dtype=jnp.float32)
      )
      step2_cam = zero_cam.replace(position=step2_pos, skew=step2_skew)
    else:
      step2_cam = zero_cam.replace(position=step2_pos)
    step2_grads = zero_grads.replace(camera=step2_cam)

    updates2, state2 = tx.update(
        cast(optax.Updates, step2_grads),
        state1,
        cast(optax.Params, test_params),
    )
    typed_updates2 = cast(param_module.FittingParameters, updates2)
    updates2_cam = pending.require(
        typed_updates2.camera, "typed_updates2.camera"
    )

    # In step 2, position received zero gradient, so it stays frozen (0.0).
    np.testing.assert_allclose(
        updates2_cam.position.value,
        jnp.zeros(3, dtype=jnp.float32),
        atol=1e-7,
    )
    updates2_skew = pending.require(updates2_cam.skew, "updates2_cam.skew")
    # View 0 was zero in step 2: must be frozen (0.0).
    self.assertEqual(float(updates2_skew.value[0, 0, 0]), 0.0)
    # View 1 was non-zero in step 2: must be active (non-zero).
    self.assertNotEqual(float(updates2_skew.value[0, 0, 1]), 0.0)

    # Verify Adam momentum and count persist across the whole 3-vector slice.
    cam_leaves = jax.tree.leaves(
        test_params,
        is_leaf=lambda node: isinstance(node, parameter_container.Parameter),
    )
    pos_leaf_index = next(
        i for i, leaf in enumerate(cam_leaves) if leaf is pos_param
    )
    pos_adam1 = cast(
        tuple[optax.ScaleByAdamState, object],
        cast(tuple[optax.OptState, ...], state1)[pos_leaf_index],
    )[0]
    pos_adam2 = cast(
        tuple[optax.ScaleByAdamState, object],
        cast(tuple[optax.OptState, ...], state2)[pos_leaf_index],
    )[0]
    self.assertEqual(int(jnp.asarray(pos_adam1.count)), 1)
    self.assertEqual(int(jnp.asarray(pos_adam2.count)), 1)
    np.testing.assert_allclose(
        jnp.asarray(pos_adam2.mu),
        jnp.asarray(pos_adam1.mu),
        atol=1e-7,
    )

  def test_chunk_sampler_freeze_overlap_step_fn_integration(self) -> None:
    num_frames = 6
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=num_frames,
    )
    collection = collection_module.Collection.from_same_person_images(
        points=jnp.zeros((num_frames, 10, 2)),
        correspondences=self.correspondences,
    )
    sampler = sampling_module.ChunkSampler(
        chunk_size=4, overlap=2, freeze_overlap=True
    ).setup(num_frames=num_frames)

    def forward_fn(
        parameters: param_module.FittingParameters,
        collection: collection_module.Collection,
    ) -> forward_module.ForwardOutput:
      return forward_module.landmark_fitting_forward(
          gnm_jnp=self.gnm_jnp,
          parameters=parameters,
          collection=collection,
      )

    tx = opt_module.freeze_zero_grads(optax.adam(0.1))
    opt_state = tx.init(cast(optax.Params, initial_params))
    step_fn = opt_module.StepFn(
        forward_fn=forward_fn,
        losses=tuple(
            face_losses.build_face_loss(
                gnm_np=self.gnm_np, include_anatomical_terms=False
            )
        ),
        optimizer_transform=tx,
        collection=collection,
        jit_compile=False,
    )

    # Step with chunk 0: all 4 frames are trainable
    chunk0_indices = sampler(0)
    step_out0, opt_state = step_fn(
        initial_params, opt_state, step_index=0, sampled_indices=chunk0_indices
    )
    self.assertIsInstance(step_out0, results.StepOutput)

    # Step with chunk 1: leading 2 frames are frozen overlap
    chunk1_indices = sampler(1)
    step_out1, opt_state = step_fn(
        step_out0.parameters,
        opt_state,
        step_index=1,
        sampled_indices=chunk1_indices,
    )
    self.assertIsInstance(step_out1, results.StepOutput)

  def test_create_stage_optimizer_trainable_keys(self) -> None:
    initial_parameters = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    stage_config = opt_module.StageConfig(
        name="trainable_keys_test",
        trainable_keys=("gnm.translation",),
        learning_rate=0.1,
    )
    tx = opt_module.create_stage_optimizer(
        stage_config=stage_config,
        params=initial_parameters,
    )
    state = tx.init(cast(optax.Params, initial_parameters))

    all_ones_grads = jax.tree.map(
        lambda leaf: jnp.ones_like(leaf)
        if isinstance(leaf, jax.Array)
        else leaf,
        initial_parameters,
    )
    updates, _ = tx.update(
        cast(optax.Updates, all_ones_grads),
        state,
        cast(optax.Params, initial_parameters),
    )
    typed_updates = cast(param_module.FittingParameters, updates)
    updates_gnm = pending.require(typed_updates.gnm, "typed_updates.gnm")
    updates_cam = pending.require(typed_updates.camera, "typed_updates.camera")

    self.assertNotEqual(float(updates_gnm.translation.value[0, 0, 0, 0]), 0.0)
    np.testing.assert_allclose(
        updates_gnm.identity.value,
        jnp.zeros_like(updates_gnm.identity.value),
    )
    np.testing.assert_allclose(
        updates_gnm.expression.value,
        jnp.zeros_like(updates_gnm.expression.value),
    )
    np.testing.assert_allclose(
        updates_gnm.rotations.value,
        jnp.zeros_like(updates_gnm.rotations.value),
    )
    np.testing.assert_allclose(
        updates_cam.position.value,
        jnp.zeros_like(updates_cam.position.value),
    )

  def test_step_fn_with_sampled_indices_and_trainable_mask(self) -> None:
    num_frames = 4
    initial_parameters = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=num_frames,
    )
    collection = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(
            points=jnp.zeros((1, num_frames, 1, 10, 2)),
            weights=jnp.ones((1, num_frames, 1, 10)),
            correspondences=self.correspondences,
        ),
    )

    stage_config = opt_module.StageConfig(
        name="sampled_step_test",
        learning_rate=0.1,
        trainable_keys=("gnm.translation",),
    )
    tx = opt_module.create_stage_optimizer(
        stage_config=stage_config,
        params=initial_parameters,
    )
    opt_state = tx.init(cast(optax.Params, initial_parameters))

    active_losses = tuple(
        face_losses.build_face_loss(
            gnm_np=self.gnm_np,
            include_anatomical_terms=False,
            overrides={"landmark_reprojection.weight": 1.0},
        )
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

    step_fn = opt_module.StepFn(
        forward_fn=forward_fn,
        losses=active_losses,
        optimizer_transform=tx,
        collection=collection,
        jit_compile=False,
    )

    sampled_indices = sampling_module.SampledIndices.create(
        frames=[1, 2],
        trainable_mask=jnp.array([[[False], [True]]]),
    )
    step_output, _ = step_fn(
        initial_parameters,
        opt_state,
        step_index=0,
        sampled_indices=sampled_indices,
    )
    step_gnm = pending.require(
        step_output.parameters.gnm, "step_output.parameters.gnm"
    )
    init_gnm = pending.require(initial_parameters.gnm, "initial_parameters.gnm")

    # Frame 0 and 3 were not sampled -> unchanged.
    np.testing.assert_allclose(
        step_gnm.translation.value[:, 0, :, :],
        init_gnm.translation.value[:, 0, :, :],
    )
    np.testing.assert_allclose(
        step_gnm.translation.value[:, 3, :, :],
        init_gnm.translation.value[:, 3, :, :],
    )
    # Frame 1 was sampled but marked non-trainable -> unchanged.
    np.testing.assert_allclose(
        step_gnm.translation.value[:, 1, :, :],
        init_gnm.translation.value[:, 1, :, :],
    )
    # Frame 2 was sampled and trainable -> updated!
    self.assertFalse(
        np.allclose(
            step_gnm.translation.value[:, 2, :, :],
            init_gnm.translation.value[:, 2, :, :],
        )
    )

  def test_create_stage_optimizer_overrides_flip_optimize_flag(self) -> None:
    initial_parameters = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    stage_config = opt_module.StageConfig(
        name="flip_optimize_override",
        learning_rate=0.1,
        overrides={
            "gnm.identity.optimize": False,
            "gnm.translation.optimize": True,
        },
    )
    tx = opt_module.create_stage_optimizer(
        stage_config=stage_config,
        params=initial_parameters,
    )
    state = tx.init(cast(optax.Params, initial_parameters))
    all_ones_grads = jax.tree.map(
        lambda leaf: jnp.ones_like(leaf)
        if isinstance(leaf, jax.Array)
        else leaf,
        initial_parameters,
    )
    updates, _ = tx.update(
        cast(optax.Updates, all_ones_grads),
        state,
        cast(optax.Params, initial_parameters),
    )
    typed_updates = cast(param_module.FittingParameters, updates)
    updates_gnm = pending.require(typed_updates.gnm, "typed_updates.gnm")
    np.testing.assert_allclose(
        updates_gnm.identity.value,
        jnp.zeros_like(updates_gnm.identity.value),
    )
    self.assertNotEqual(float(updates_gnm.translation.value[0, 0, 0, 0]), 0.0)

  def test_apply_stage_parameter_overrides_rejects_non_optimize_path(
      self,
  ) -> None:
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    for bad_path in (
        "gnm.translation.value",
        "camera.focal_length.sharing",
    ):
      stage = opt_module.StageConfig(
          name="bad_param_override",
          overrides={bad_path: 0.5},
      )
      with self.assertRaisesRegex(ValueError, r"\.optimize"):
        opt_module.apply_stage_parameter_overrides(
            params=initial_params,
            stage_config=stage,
        )

  def test_validate_stage_config_valid_mixed_overrides_and_disabled(
      self,
  ) -> None:
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    losses = face_losses.build_face_loss(
        gnm_np=self.gnm_np, include_anatomical_terms=False
    )
    stage = opt_module.StageConfig(
        name="valid_stage",
        overrides={
            "gnm.translation.optimize": True,
            "landmark_reprojection.weight": 2.0,
        },
        disabled_terms=("pose_prior",),
    )
    opt_module.validate_stage_config(
        stage,
        losses=losses,
        params=initial_params,
    )

  def test_validate_stage_config_unknown_override_raises(self) -> None:
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    losses = face_losses.build_face_loss(
        gnm_np=self.gnm_np, include_anatomical_terms=False
    )
    for invalid_key in (
        "nonexistent_term.weight",
        "landmark_reprojection.",
        "landmark_reprojection.weigth",
    ):
      stage = opt_module.StageConfig(
          name="unknown_override_stage",
          overrides={invalid_key: 1.0},
      )
      with self.assertRaisesRegex(ValueError, "unknown override keys"):
        opt_module.validate_stage_config(
            stage,
            losses=losses,
            params=initial_params,
        )

  def test_validate_stage_config_non_optimize_param_override_raises(
      self,
  ) -> None:
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    losses = face_losses.build_face_loss(
        gnm_np=self.gnm_np, include_anatomical_terms=False
    )
    stage = opt_module.StageConfig(
        name="non_optimize_stage",
        overrides={"gnm.translation.value": 1.0},
    )
    with self.assertRaisesRegex(ValueError, r"\.optimize"):
      opt_module.validate_stage_config(
          stage,
          losses=losses,
          params=initial_params,
      )

  def test_validate_stage_config_disabled_terms_strictness(self) -> None:
    initial_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
        num_people=1,
        num_frames=1,
    )
    losses = face_losses.build_face_loss(
        gnm_np=self.gnm_np, include_anatomical_terms=False
    )
    stage = opt_module.StageConfig(
        name="unknown_disabled_stage",
        disabled_terms=("nonexistent_loss",),
    )
    with self.assertRaisesRegex(ValueError, "unknown disabled_terms"):
      opt_module.validate_stage_config(
          stage,
          losses=losses,
          params=initial_params,
          strict_disabled_terms=True,
      )
    opt_module.validate_stage_config(
        stage,
        losses=losses,
        params=initial_params,
        strict_disabled_terms=False,
    )


if __name__ == "__main__":
  absltest.main()
