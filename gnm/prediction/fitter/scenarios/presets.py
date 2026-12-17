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

"""Predefined stage schedules and presets for GNM fitting scenarios."""

import functools
import numbers

from gnm.prediction.fitter import optimizer as opt_module
from gnm.prediction.fitter import sampling as sampling_module
from gnm.prediction.fitter.scenarios import scenario as scenario_module
import optax

TEMPORAL_TERM_NAMES: tuple[str, ...] = (
    "expression_temporal",
    "pose_temporal",
    "translation_temporal",
    "temporal_vertex_velocity",
    "temporal_vertex_acceleration",
)


def single_image_preset() -> tuple[opt_module.StageConfig, ...]:
  """Returns the default multi-stage optimization schedule for one image."""
  return (
      # Jointly optimizes identity, expression, rotations, and translation.
      # Disables temporal terms because a single image has no frame sequence.
      opt_module.StageConfig(
          name="full_fine_tuning",
          num_steps=2_000,
          learning_rate=warmup_cosine_schedule(2_000),
          optimizer=_adam_optimizer(),
          early_stopping=False,
          disabled_terms=TEMPORAL_TERM_NAMES,
          overrides={
              "gnm.identity.optimize": True,
              "gnm.expression.optimize": True,
              "gnm.rotations.optimize": True,
              "gnm.translation.optimize": True,
          },
      ),
  )


def same_person_preset() -> tuple[opt_module.StageConfig, ...]:
  """Returns default stages for same-person multi-image fitting."""
  return (
      # Jointly optimizes shared identity and per-image expression, rotations,
      # and translation. Disables temporal terms for unordered image sets.
      opt_module.StageConfig(
          name="full",
          num_steps=2_000,
          learning_rate=warmup_cosine_schedule(2_000),
          optimizer=_adam_optimizer(),
          early_stopping=False,
          disabled_terms=TEMPORAL_TERM_NAMES,
          overrides={
              "gnm.identity.optimize": True,
              "gnm.expression.optimize": True,
              "gnm.rotations.optimize": True,
              "gnm.translation.optimize": True,
          },
      ),
  )


def independent_images_preset() -> tuple[opt_module.StageConfig, ...]:
  """Returns default stages for independent images batch fitting."""
  return (
      # Optimizes only rigid rotations and translation to align coarse pose
      # before deforming shape. Disables temporal terms for independent images.
      opt_module.StageConfig(
          name="rigid_alignment",
          num_steps=200,
          learning_rate=1e-2,
          optimizer=_adam_optimizer(),
          early_stopping=False,
          disabled_terms=TEMPORAL_TERM_NAMES,
          trainable_keys=("gnm.rotations", "gnm.translation"),
      ),
      # Jointly refines per-image identity, expression, rotations, and
      # translation after rigid alignment. Temporal terms remain disabled.
      opt_module.StageConfig(
          name="independent_fitting",
          num_steps=1_800,
          learning_rate=warmup_cosine_schedule(1_800),
          optimizer=_adam_optimizer(),
          early_stopping=False,
          disabled_terms=TEMPORAL_TERM_NAMES,
          overrides={
              "gnm.identity.optimize": True,
              "gnm.expression.optimize": True,
              "gnm.rotations.optimize": True,
              "gnm.translation.optimize": True,
          },
      ),
  )


def video_preset() -> tuple[opt_module.StageConfig, ...]:
  """Returns two-stage keyframe calibration and chunked temporal preset."""
  return (
      # Calibrates shared identity and camera intrinsics on up to 100 uniform
      # keyframes with temporal terms disabled so keyframes cover full motion.
      opt_module.StageConfig(
          name="calibration",
          num_steps=2_000,
          learning_rate=warmup_cosine_schedule(2_000),
          optimizer=_adam_optimizer(),
          sampler=sampling_module.UniformFrameSampler(max_frames=100),
          early_stopping=False,
          disabled_terms=TEMPORAL_TERM_NAMES,
          overrides={
              "gnm.identity.optimize": True,
              "gnm.expression.optimize": True,
              "gnm.rotations.optimize": True,
              "gnm.translation.optimize": True,
              "expression_prior.weight": 1.0,
          },
      ),
      # Optimizes per-frame expression, rotations, and translation sequentially
      # over overlapping chunks with temporal losses enabled. Freezes identity
      # and focal length to keep global shape and intrinsics consistent.
      opt_module.StageConfig(
          name="temporal_fitting",
          num_steps=2_000,
          learning_rate=warmup_cosine_schedule(2_000),
          optimizer=_adam_optimizer(),
          sampler=sampling_module.ChunkSampler(
              chunk_size=65,
              overlap=1,
              steps_per_chunk=2_000,
              freeze_overlap=True,
          ),
          early_stopping=False,
          overrides={
              "gnm.identity.optimize": False,
              "gnm.expression.optimize": True,
              "gnm.rotations.optimize": True,
              "gnm.translation.optimize": True,
              "camera.focal_length.optimize": False,
          },
      ),
  )


def presets_for_scenario(
    scenario: scenario_module.Scenario,
) -> tuple[opt_module.StageConfig, ...]:
  """Returns default optimization stages for a fitting `Scenario`."""
  match scenario:
    case scenario_module.Scenario.SINGLE_PERSON_IMAGE:
      return single_image_preset()
    case scenario_module.Scenario.SINGLE_PERSON_IMAGES:
      return same_person_preset()
    case scenario_module.Scenario.INDEPENDENT_IMAGES:
      return independent_images_preset()
    case scenario_module.Scenario.SINGLE_PERSON_VIDEO:
      return video_preset()


def warmup_cosine_schedule(num_steps: int) -> optax.Schedule:
  """Returns the 5% linear-warmup cosine-decay schedule used by fitting presets.

  Callers shortening or extending a preset stage via
  `dataclasses.replace(stage, num_steps=...)` (and `steps_per_chunk` for chunked
  video fitting) should also replace `learning_rate=warmup_cosine_schedule(...)`
  so warmup and decay fit the new horizon.

  Args:
    num_steps: Total decay horizon in optimization steps, including warmup.

  Returns:
    An `optax.Schedule` warming up from `1e-3` to `3e-2` and cosine-decaying to
    `6e-4`. For `num_steps=1`, decays linearly from `1e-3` to `6e-4` in one
    step since there is no room for a peak plus cosine phase.

  Raises:
    TypeError: If `num_steps` is a `bool` or not an integer.
    ValueError: If `num_steps <= 0`.
  """
  if isinstance(num_steps, bool) or not isinstance(num_steps, numbers.Integral):
    raise TypeError(
        f"num_steps must be an int, got {type(num_steps).__name__}."
    )
  validated_num_steps = int(num_steps)
  if validated_num_steps <= 0:
    raise ValueError(f"num_steps must be positive, got {validated_num_steps}.")
  return _cached_warmup_cosine_schedule(validated_num_steps)


# Cache optimizer/schedule callables so repeated preset calls produce equal
# StageConfig instances under dataclass equality comparisons.
@functools.cache
def _adam_optimizer() -> opt_module.OptimizerFactory:
  """Returns cached Adam optimizer factory with tuned beta moments."""
  return functools.partial(optax.adam, b1=0.95, b2=0.99)


@functools.cache
def _cached_warmup_cosine_schedule(num_steps: int) -> optax.Schedule:
  """Returns cached warmup-cosine schedule for a validated positive `int`."""
  if num_steps == 1:
    return optax.linear_schedule(
        init_value=1e-3, end_value=6e-4, transition_steps=1
    )
  warmup_steps = max(1, round(num_steps * 0.05))
  return optax.warmup_cosine_decay_schedule(
      init_value=1e-3,
      peak_value=3e-2,
      warmup_steps=warmup_steps,
      decay_steps=num_steps,
      end_value=6e-4,
  )
