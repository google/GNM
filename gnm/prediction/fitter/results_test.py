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

from absl.testing import absltest
from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import results
import jax
import jax.numpy as jnp
import numpy as np


class ResultsTest(absltest.TestCase):

  def setUp(self) -> None:
    super().setUp()
    sample_identity = parameter_container.Parameter.create(
        jnp.zeros((1, 1, 10)),
        sharing=parameter_container.ParameterSharing.PER_PERSON,
        semantic_rank=1,
        canonicalize=True,
    )
    sample_expression = parameter_container.Parameter.create(
        jnp.zeros((1, 1, 10)),
        sharing=parameter_container.ParameterSharing.PER_PERSON_FRAME,
        semantic_rank=1,
        canonicalize=True,
    )
    sample_rotations = parameter_container.Parameter.create(
        jnp.zeros((1, 1, 1, 3)),
        sharing=parameter_container.ParameterSharing.PER_PERSON_FRAME,
        semantic_rank=2,
        canonicalize=True,
    )
    sample_translation = parameter_container.Parameter.create(
        jnp.zeros((1, 1, 3)),
        sharing=parameter_container.ParameterSharing.PER_PERSON_FRAME,
        semantic_rank=1,
        canonicalize=True,
    )
    sample_gnm = param_module.GNMParameters(
        identity=sample_identity,
        expression=sample_expression,
        rotations=sample_rotations,
        translation=sample_translation,
    )
    sample_camera = camera_module.Camera.create(image_size=(512, 512))
    self.sample_params = param_module.FittingParameters(
        gnm=sample_gnm, camera=sample_camera
    )

  def test_stage_fitting_result_defaults(self) -> None:
    stage_result = results.StageFittingResult(parameters=self.sample_params)
    self.assertEqual(stage_result.parameters, self.sample_params)
    self.assertEqual(stage_result.final_losses, {})
    self.assertEqual(stage_result.num_steps_executed, 0)
    self.assertFalse(stage_result.converged)
    self.assertEqual(stage_result.final_metrics, {})
    self.assertEqual(stage_result.final_loss, 0.0)

  def test_stage_fitting_result_final_loss_prefers_total(self) -> None:
    stage_result = results.StageFittingResult(
        parameters=self.sample_params,
        final_losses={"landmark": 0.5, "total": 1.25, "prior": 0.75},
        num_steps_executed=10,
        converged=True,
        final_metrics={"error_px": 2.1},
    )
    self.assertEqual(stage_result.final_loss, 1.25)
    self.assertEqual(stage_result.num_steps_executed, 10)
    self.assertTrue(stage_result.converged)

  def test_stage_fitting_result_final_loss_fallback_first(self) -> None:
    stage_result = results.StageFittingResult(
        parameters=self.sample_params,
        final_losses={"landmark": 0.42},
    )
    self.assertEqual(stage_result.final_loss, 0.42)

  def test_stage_fitting_result_pytree_roundtrip(self) -> None:
    stage_result = results.StageFittingResult(
        parameters=self.sample_params,
        final_losses={"total": 0.1},
        num_steps_executed=5,
        converged=True,
        final_metrics={"nme": 0.03},
    )
    leaves, treedef = jax.tree.flatten(stage_result)
    restored_result = jax.tree.unflatten(treedef, leaves)
    self.assertEqual(restored_result.final_losses, {"total": 0.1})
    self.assertEqual(restored_result.num_steps_executed, 5)
    self.assertTrue(restored_result.converged)
    self.assertEqual(restored_result.final_metrics, {"nme": 0.03})
    self.assertEqual(restored_result.final_loss, 0.1)

  def test_step_output_defaults_and_pytree_roundtrip(self) -> None:
    landmark_loss = jnp.array(0.5)
    total_loss = jnp.array(0.5)
    step_output = results.StepOutput(
        parameters=self.sample_params,
        losses={"landmark": landmark_loss},
        total_loss=total_loss,
    )
    self.assertEqual(step_output.parameters, self.sample_params)
    self.assertEqual(step_output.losses, {"landmark": landmark_loss})
    self.assertEqual(step_output.total_loss, total_loss)
    self.assertEqual(step_output.metrics, {})
    self.assertEqual(step_output.step, 0)

    leaves, treedef = jax.tree.flatten(step_output)
    restored_output = jax.tree.unflatten(treedef, leaves)
    jax.tree.map(
        np.testing.assert_allclose,
        restored_output.parameters,
        self.sample_params,
    )
    self.assertEqual(restored_output.losses, {"landmark": landmark_loss})
    self.assertEqual(restored_output.total_loss, total_loss)
    self.assertEqual(restored_output.metrics, {})
    self.assertEqual(restored_output.step, 0)


if __name__ == "__main__":
  absltest.main()
