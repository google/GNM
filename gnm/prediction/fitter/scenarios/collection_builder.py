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

"""CollectionBuilder pipeline for loading media and seeding parameters."""

from typing import Self

from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter.processors import base as base_module
from gnm.prediction.fitter.processors import image_io
from gnm.prediction.fitter.processors import initial_parameters
from gnm.prediction.fitter.processors import pipeline as pipeline_module
from gnm.prediction.fitter.scenarios import scenario as scenario_module
from gnm.shape import gnm_numpy


@pytree.pytree_dataclass
class CollectionBuilder(pipeline_module.ProcessorPipeline):
  """Declarative `ProcessorPipeline` seeding `(Collection, FittingParameters)`.

  Attributes:
    processors: Ordered sequence of processor instances executed sequentially.
  """

  @classmethod
  def from_scenario(
      cls,
      scenario: scenario_module.Scenario,
      *,
      image_processor: image_io.ImageProcessor,
      gnm_np: gnm_numpy.GNM,
      gnm_parameters: pending.Pending[param_module.GNMParameters] | None = None,
      camera: pending.Pending[camera_module.Camera] | None = None,
      gnm_sharing: param_module.GNMSharing | None = None,
      camera_sharing: param_module.CameraSharing | None = None,
  ) -> Self:
    """Configures observation and parameter seeding processors for scenario.

    Orders processors as:
    - `image_processor`
    - `GNMParametersSeedProcessor` (omitted when `gnm_parameters is PENDING`)
    - `CameraSeedProcessor` (omitted when `camera is PENDING`)

    Args:
      scenario: Target input scenario.
      image_processor: Image or video observation processor.
      gnm_np: GNM model providing morphable model dimensions.
      gnm_parameters: Optional known GNM parameters, `None` for defaults, or
        `PENDING` to skip seeding.
      camera: Optional known camera model, `None` for defaults, or `PENDING` to
        skip seeding.
      gnm_sharing: Optional override for GNM parameter sharing.
      camera_sharing: Optional override for camera parameter sharing.

    Returns:
      Constructed `CollectionBuilder` pipeline.

    Raises:
      ValueError: If `image_processor.stack_axis != scenario.stack_axis` or
        known parameter validation fails.
    """
    if image_processor.stack_axis != scenario.stack_axis:
      raise ValueError(
          f"Scenario {scenario.name} requires stack_axis {scenario.stack_axis},"
          f" got {image_processor.stack_axis}."
      )

    resolved_gnm_sharing, resolved_camera_sharing = (
        scenario_module.validate_known_parameters(
            scenario,
            gnm_parameters=gnm_parameters,
            camera=camera,
            gnm_sharing=gnm_sharing,
            camera_sharing=camera_sharing,
        )
    )

    processors: list[base_module.Processor] = [image_processor]

    if gnm_parameters is not pending.PENDING:
      if gnm_parameters is not None:
        processors.append(
            initial_parameters.GNMParametersSeedProcessor.from_known(
                gnm_parameters,
                sharing=resolved_gnm_sharing,
            )
        )
      else:
        processors.append(
            initial_parameters.GNMParametersSeedProcessor.from_default(
                gnm_np,
                sharing=resolved_gnm_sharing,
            )
        )

    if camera is not pending.PENDING:
      if camera is not None:
        processors.append(
            initial_parameters.CameraSeedProcessor.from_known(
                camera,
                sharing=resolved_camera_sharing,
            )
        )
      else:
        processors.append(
            initial_parameters.CameraSeedProcessor.from_default(
                sharing=resolved_camera_sharing,
            )
        )

    return cls(processors=tuple(processors))

  def build(
      self,
  ) -> tuple[collection_module.Collection, param_module.FittingParameters]:
    """Executes builder starting from empty Collection and FittingParameters."""
    return self.process(
        collection_module.Collection(), param_module.FittingParameters()
    )
