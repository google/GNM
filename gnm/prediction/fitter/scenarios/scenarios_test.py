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
from absl.testing import absltest
from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import sampling as sampling_module
from gnm.prediction.fitter.processors import image_io
from gnm.prediction.fitter.scenarios import presets
from gnm.prediction.fitter.scenarios import scenario as scenario_module
import numpy as np
import optax


class PresetsTest(absltest.TestCase):

  def test_single_image_preset(self) -> None:
    preset_stages = presets.single_image_preset()
    self.assertLen(preset_stages, 1)
    self.assertEqual(preset_stages[0].name, "full_fine_tuning")
    self.assertEqual(preset_stages[0].num_steps, 2_000)
    self._assert_warmup_cosine_schedule(
        preset_stages[0].learning_rate, 100, 2_000
    )
    self._assert_adam_optimizer(preset_stages[0].optimizer)
    self.assertFalse(preset_stages[0].early_stopping)
    self.assertEqual(
        preset_stages[0].disabled_terms, presets.TEMPORAL_TERM_NAMES
    )

  def test_same_person_preset(self) -> None:
    preset_stages = presets.same_person_preset()
    self.assertLen(preset_stages, 1)
    self.assertEqual(preset_stages[0].name, "full")
    self.assertEqual(preset_stages[0].num_steps, 2_000)
    self._assert_warmup_cosine_schedule(
        preset_stages[0].learning_rate, 100, 2_000
    )
    self._assert_adam_optimizer(preset_stages[0].optimizer)
    self.assertFalse(preset_stages[0].early_stopping)
    self.assertEqual(
        preset_stages[0].disabled_terms, presets.TEMPORAL_TERM_NAMES
    )

  def test_independent_images_preset(self) -> None:
    preset_stages = presets.independent_images_preset()
    self.assertLen(preset_stages, 2)
    self.assertEqual(preset_stages[0].name, "rigid_alignment")
    self.assertEqual(preset_stages[0].num_steps, 200)
    self.assertEqual(preset_stages[0].learning_rate, 1e-2)
    self._assert_adam_optimizer(preset_stages[0].optimizer)
    self.assertFalse(preset_stages[0].early_stopping)
    self.assertEqual(
        preset_stages[0].disabled_terms, presets.TEMPORAL_TERM_NAMES
    )
    self.assertEqual(
        preset_stages[0].trainable_keys,
        ("gnm.rotations", "gnm.translation"),
    )
    self.assertEmpty(preset_stages[0].overrides)
    self.assertEqual(preset_stages[1].name, "independent_fitting")
    self.assertEqual(preset_stages[1].num_steps, 1_800)
    self._assert_warmup_cosine_schedule(
        preset_stages[1].learning_rate, 90, 1_800
    )
    self._assert_adam_optimizer(preset_stages[1].optimizer)
    self.assertFalse(preset_stages[1].early_stopping)
    self.assertEqual(
        preset_stages[1].disabled_terms, presets.TEMPORAL_TERM_NAMES
    )

  def test_video_preset(self) -> None:
    preset_stages = presets.video_preset()
    self.assertLen(preset_stages, 2)
    self.assertEqual(preset_stages[0].name, "calibration")
    self.assertEqual(preset_stages[0].num_steps, 2_000)
    self._assert_warmup_cosine_schedule(
        preset_stages[0].learning_rate, 100, 2_000
    )
    self._assert_adam_optimizer(preset_stages[0].optimizer)
    self.assertFalse(preset_stages[0].early_stopping)
    self.assertEqual(
        preset_stages[0].disabled_terms, presets.TEMPORAL_TERM_NAMES
    )
    self.assertIsInstance(
        preset_stages[0].sampler, sampling_module.UniformFrameSampler
    )
    self.assertEqual(preset_stages[0].sampler.max_frames, 100)

    self.assertEqual(preset_stages[1].name, "temporal_fitting")
    self.assertEqual(preset_stages[1].num_steps, 2_000)
    self._assert_warmup_cosine_schedule(
        preset_stages[1].learning_rate, 100, 2_000
    )
    self._assert_adam_optimizer(preset_stages[1].optimizer)
    self.assertFalse(preset_stages[1].early_stopping)
    self.assertEmpty(preset_stages[1].disabled_terms)
    self.assertIsInstance(
        preset_stages[1].sampler, sampling_module.ChunkSampler
    )
    self.assertEqual(preset_stages[1].sampler.chunk_size, 65)
    self.assertEqual(preset_stages[1].sampler.overlap, 1)
    self.assertEqual(preset_stages[1].sampler.steps_per_chunk, 2_000)
    self.assertTrue(preset_stages[1].sampler.freeze_overlap)

  def test_presets_for_scenario(self) -> None:
    for scenario_val in scenario_module.Scenario:
      stages = presets.presets_for_scenario(scenario_val)
      self.assertNotEmpty(stages)
    self.assertEqual(
        presets.presets_for_scenario(
            scenario_module.Scenario.SINGLE_PERSON_IMAGE
        ),
        presets.single_image_preset(),
    )
    self.assertEqual(
        presets.presets_for_scenario(
            scenario_module.Scenario.SINGLE_PERSON_IMAGES
        ),
        presets.same_person_preset(),
    )
    self.assertEqual(
        presets.presets_for_scenario(
            scenario_module.Scenario.INDEPENDENT_IMAGES
        ),
        presets.independent_images_preset(),
    )
    self.assertEqual(
        presets.presets_for_scenario(
            scenario_module.Scenario.SINGLE_PERSON_VIDEO
        ),
        presets.video_preset(),
    )

  def test_warmup_cosine_schedule_rescales_and_caches(self) -> None:
    self._assert_warmup_cosine_schedule(
        presets.warmup_cosine_schedule(50), 2, 50
    )
    self._assert_warmup_cosine_schedule(presets.warmup_cosine_schedule(2), 1, 2)
    self.assertIs(
        presets.warmup_cosine_schedule(50), presets.warmup_cosine_schedule(50)
    )

    one_step_schedule = presets.warmup_cosine_schedule(1)
    self.assertAlmostEqual(
        float(np.asarray(one_step_schedule(0)).item()), 1e-3, places=6
    )

  def test_warmup_cosine_schedule_invalid_num_steps_raises(self) -> None:
    with self.assertRaises(ValueError):
      presets.warmup_cosine_schedule(0)
    with self.assertRaises(ValueError):
      presets.warmup_cosine_schedule(-1)
    with self.assertRaises(TypeError):
      presets.warmup_cosine_schedule(True)

  def _assert_adam_optimizer(self, optimizer: object) -> None:
    """Asserts that `optimizer` is the default Adam partial factory."""
    self.assertIsInstance(optimizer, functools.partial)
    assert isinstance(optimizer, functools.partial)
    self.assertIs(optimizer.func, optax.adam)
    self.assertEqual(optimizer.keywords, {"b1": 0.95, "b2": 0.99})

  def _assert_warmup_cosine_schedule(
      self, schedule: object, warmup_steps: int, decay_steps: int
  ) -> None:
    """Asserts warmup and cosine-decay endpoints for `schedule`."""
    self.assertTrue(callable(schedule))
    assert callable(schedule)
    self.assertAlmostEqual(float(schedule(0)), 1e-3, places=6)
    self.assertAlmostEqual(float(schedule(warmup_steps)), 3e-2, places=6)
    self.assertAlmostEqual(float(schedule(decay_steps)), 6e-4, places=6)


class ScenarioTest(absltest.TestCase):

  def test_scenario_enum_values(self) -> None:
    self.assertEqual(
        scenario_module.Scenario.SINGLE_PERSON_IMAGE.value,
        "single_person_image",
    )
    self.assertEqual(
        scenario_module.Scenario.SINGLE_PERSON_IMAGES.value,
        "single_person_images",
    )
    self.assertEqual(
        scenario_module.Scenario.INDEPENDENT_IMAGES.value,
        "independent_images",
    )
    self.assertEqual(
        scenario_module.Scenario.SINGLE_PERSON_VIDEO.value,
        "single_person_video",
    )

  def test_stack_axis(self) -> None:
    for scenario_val in scenario_module.Scenario:
      if scenario_val is scenario_module.Scenario.INDEPENDENT_IMAGES:
        self.assertEqual(scenario_val.stack_axis, image_io.StackAxis.PERSON)
      else:
        self.assertEqual(scenario_val.stack_axis, image_io.StackAxis.FRAME)

  def test_gnm_sharing(self) -> None:
    for scenario_val in scenario_module.Scenario:
      sharing = scenario_val.gnm_sharing
      self.assertEqual(
          sharing.identity, parameter_container.ParameterSharing.PER_PERSON
      )
      self.assertEqual(
          sharing.expression,
          parameter_container.ParameterSharing.PER_PERSON_FRAME,
      )
      self.assertEqual(
          sharing.rotations,
          parameter_container.ParameterSharing.PER_PERSON_FRAME,
      )
      self.assertEqual(
          sharing.translation,
          parameter_container.ParameterSharing.PER_PERSON_FRAME,
      )

  def test_camera_sharing(self) -> None:
    sharing = scenario_module.Scenario.SINGLE_PERSON_IMAGES.camera_sharing
    self.assertEqual(
        sharing.intrinsics,
        parameter_container.ParameterSharing.PER_FRAME_VIEW,
    )
    self.assertEqual(
        sharing.extrinsics, parameter_container.ParameterSharing.PER_VIEW
    )

    independent_sharing = (
        scenario_module.Scenario.INDEPENDENT_IMAGES.camera_sharing
    )
    self.assertEqual(
        independent_sharing.intrinsics,
        parameter_container.ParameterSharing.PER_PERSON,
    )
    self.assertEqual(
        independent_sharing.extrinsics,
        parameter_container.ParameterSharing.PER_VIEW,
    )

    standard_sharing = (
        scenario_module.Scenario.SINGLE_PERSON_IMAGE.camera_sharing
    )
    self.assertEqual(
        standard_sharing.intrinsics,
        parameter_container.ParameterSharing.PER_VIEW,
    )
    self.assertEqual(
        standard_sharing.extrinsics,
        parameter_container.ParameterSharing.PER_VIEW,
    )


class ValidateKnownParametersTest(absltest.TestCase):

  def test_validate_default_sharing(self) -> None:
    scenario_val = scenario_module.Scenario.SINGLE_PERSON_IMAGE
    gnm_sharing, camera_sharing = scenario_module.validate_known_parameters(
        scenario_val
    )
    self.assertEqual(gnm_sharing, scenario_val.gnm_sharing)
    self.assertEqual(camera_sharing, scenario_val.camera_sharing)

  def test_validate_custom_sharing(self) -> None:
    scenario_val = scenario_module.Scenario.SINGLE_PERSON_IMAGE
    custom_gnm = param_module.GNMSharing(
        identity=parameter_container.ParameterSharing.GLOBAL,
        expression=parameter_container.ParameterSharing.PER_FRAME,
        rotations=parameter_container.ParameterSharing.PER_FRAME,
        translation=parameter_container.ParameterSharing.PER_FRAME,
    )
    custom_camera = param_module.CameraSharing(
        intrinsics=parameter_container.ParameterSharing.GLOBAL,
        extrinsics=parameter_container.ParameterSharing.GLOBAL,
    )
    gnm_sharing, camera_sharing = scenario_module.validate_known_parameters(
        scenario_val,
        gnm_sharing=custom_gnm,
        camera_sharing=custom_camera,
    )
    self.assertEqual(gnm_sharing, custom_gnm)
    self.assertEqual(camera_sharing, custom_camera)

  def test_single_person_scenario_rejects_multi_person_gnm(self) -> None:
    multi_gnm = param_module.GNMParameters.create(
        identity=np.zeros((2, 8), dtype=np.float32),
        expression=np.zeros((2, 1, 4), dtype=np.float32),
        rotations=np.zeros((2, 1, 3, 3), dtype=np.float32),
        translation=np.zeros((2, 1, 3), dtype=np.float32),
    )
    with self.assertRaises(ValueError):
      scenario_module.validate_known_parameters(
          scenario_module.Scenario.SINGLE_PERSON_IMAGE,
          gnm_parameters=multi_gnm,
      )

  def test_mismatched_camera_sharing_raises(self) -> None:
    camera = camera_module.Camera.create(
        image_size=(1024, 1024),
        sharing=parameter_container.ParameterSharing.GLOBAL,
    )
    with self.assertRaises(ValueError):
      scenario_module.validate_known_parameters(
          scenario_module.Scenario.SINGLE_PERSON_IMAGE,
          camera=camera,
      )

  def test_validate_pending_parameters_succeeds(self) -> None:
    scenario_val = scenario_module.Scenario.SINGLE_PERSON_IMAGE
    gnm_sharing, camera_sharing = scenario_module.validate_known_parameters(
        scenario_val,
        gnm_parameters=pending.PENDING,
        camera=pending.PENDING,
    )
    self.assertEqual(gnm_sharing, scenario_val.gnm_sharing)
    self.assertEqual(camera_sharing, scenario_val.camera_sharing)


if __name__ == "__main__":
  absltest.main()
