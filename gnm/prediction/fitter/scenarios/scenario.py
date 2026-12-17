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

"""Input scenarios and parameter sharing validation for GNM builders."""

import enum

from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter.processors import image_io


class Scenario(enum.StrEnum):
  """Input scenarios supported by the collection builder.

  Attributes:
    SINGLE_PERSON_IMAGE: Single image containing a single person.
    SINGLE_PERSON_IMAGES: Multiple images of the same person across potentially
      different scenes or cameras.
    INDEPENDENT_IMAGES: Unrelated single-person images stacked on people.
    SINGLE_PERSON_VIDEO: Monocular video sequence of a single person.
  """

  SINGLE_PERSON_IMAGE = "single_person_image"
  SINGLE_PERSON_IMAGES = "single_person_images"
  INDEPENDENT_IMAGES = "independent_images"
  SINGLE_PERSON_VIDEO = "single_person_video"

  @property
  def stack_axis(self) -> image_io.StackAxis:
    """Returns StackAxis.PERSON for INDEPENDENT_IMAGES, otherwise FRAME."""
    if self is Scenario.INDEPENDENT_IMAGES:
      return image_io.StackAxis.PERSON
    return image_io.StackAxis.FRAME

  @property
  def gnm_sharing(self) -> param_module.GNMSharing:
    """Returns default GNM parameter sharing for the scenario."""
    return param_module.GNMSharing(
        identity=parameter_container.ParameterSharing.PER_PERSON,
        expression=parameter_container.ParameterSharing.PER_PERSON_FRAME,
        rotations=parameter_container.ParameterSharing.PER_PERSON_FRAME,
        translation=parameter_container.ParameterSharing.PER_PERSON_FRAME,
    )

  @property
  def camera_sharing(self) -> param_module.CameraSharing:
    """Returns default camera parameter sharing for the scenario."""
    match self:
      case Scenario.SINGLE_PERSON_IMAGES:
        return param_module.CameraSharing(
            intrinsics=parameter_container.ParameterSharing.PER_FRAME_VIEW,
            extrinsics=parameter_container.ParameterSharing.PER_VIEW,
        )
      case Scenario.INDEPENDENT_IMAGES:
        return param_module.CameraSharing(
            intrinsics=parameter_container.ParameterSharing.PER_PERSON,
            extrinsics=parameter_container.ParameterSharing.PER_VIEW,
        )
      case Scenario.SINGLE_PERSON_IMAGE | Scenario.SINGLE_PERSON_VIDEO:
        return param_module.CameraSharing(
            intrinsics=parameter_container.ParameterSharing.PER_VIEW,
            extrinsics=parameter_container.ParameterSharing.PER_VIEW,
        )


def validate_known_parameters(
    scenario: Scenario,
    *,
    gnm_parameters: pending.Pending[param_module.GNMParameters] | None = None,
    camera: pending.Pending[camera_module.Camera] | None = None,
    gnm_sharing: param_module.GNMSharing | None = None,
    camera_sharing: param_module.CameraSharing | None = None,
) -> tuple[param_module.GNMSharing, param_module.CameraSharing]:
  """Validates known GNM/camera parameters against `scenario` sharing rules.

  Args:
    scenario: Target fitting scenario.
    gnm_parameters: Optional known GNM parameters, `None`, or `PENDING`.
    camera: Optional known camera model, `None`, or `PENDING`.
    gnm_sharing: Optional override for expected GNM parameter sharing.
    camera_sharing: Optional override for expected camera parameter sharing.

  Returns:
    Tuple of (resolved_gnm_sharing, resolved_camera_sharing).

  Raises:
    ValueError: If `gnm_parameters.num_people > 1` on a single-person scenario
      or parameter sharing violates resolved scenario sharing.
  """
  resolved_gnm_sharing = (
      gnm_sharing if gnm_sharing is not None else scenario.gnm_sharing
  )
  resolved_camera_sharing = (
      camera_sharing if camera_sharing is not None else scenario.camera_sharing
  )

  if gnm_parameters is not None and gnm_parameters is not pending.PENDING:
    try:
      resolved_gnm_sharing.validate(gnm_parameters)
    except (TypeError, ValueError) as validation_error:
      raise ValueError(
          f"Scenario {scenario.name}: {validation_error}"
      ) from validation_error

    if scenario is not Scenario.INDEPENDENT_IMAGES:
      num_people = gnm_parameters.num_people
      if num_people > 1:
        raise ValueError(
            f"Scenario {scenario.name}: Single-person scenario requires"
            f" gnm_parameters with num_people == 1, got {num_people}."
        )

  if camera is not None and camera is not pending.PENDING:
    try:
      resolved_camera_sharing.validate(camera)
    except (TypeError, ValueError) as validation_error:
      raise ValueError(
          f"Scenario {scenario.name}: {validation_error}"
      ) from validation_error

  return resolved_gnm_sharing, resolved_camera_sharing
