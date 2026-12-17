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

"""Converts GNM eye joint rotations to OpenXR eye look parameters."""

from collections.abc import Sequence
import math

import numpy as np
import numpy.typing as npt
from scipy.spatial import transform

# OpenXR expression names read or written by `EyeLookConverter`.
_EYE_EXPRESSION_NAMES = (
    'eyes_closed_l',
    'eyes_closed_r',
    'eyes_look_down_l',
    'eyes_look_down_r',
    'eyes_look_left_l',
    'eyes_look_left_r',
    'eyes_look_right_l',
    'eyes_look_right_r',
    'eyes_look_up_l',
    'eyes_look_up_r',
)


class EyeLookConverter:
  """Maps eye joint rotations to OpenXR eye look and eyes closed parameters.

  The rotations are converted to extrinsic XYZ Euler angles. The x angle drives
  the look down (positive) and look up (negative) parameters, and the y angle
  drives the look left (positive) and look right (negative) parameters. Each
  look parameter is scaled by the inverse of its maximum angle, damped linearly
  once `eyes_closed_*` exceeds `eye_close_cutoff`, and clipped to [0, 1].
  Looking down also lowers `eyes_closed_*` by `eye_close_cutoff` times the look
  down parameter, so the two do not add up to an overly closed lid.
  """

  def __init__(
      self,
      expression_names: Sequence[str],
      *,
      up_angle_max_deg: float = 15.0,
      down_angle_max_deg: float = 30.0,
      in_angle_max_deg: float = 30.0,
      out_angle_max_deg: float = 35.0,
      eye_close_cutoff: float = 0.5,
  ):
    """Initializes the instance.

    Args:
      expression_names: Ordered OpenXR expression names of the parameters passed
        to `__call__`, for example
        `ExpressionMapper.metadata.output_expression_names`. Must contain the
        `eyes_closed_*` and `eyes_look_*` names of both eyes.
      up_angle_max_deg: Upward x angle in degrees at which the look up parameter
        reaches 1.
      down_angle_max_deg: Downward x angle in degrees at which the look down
        parameter reaches 1.
      in_angle_max_deg: Inward y angle in degrees (toward the nose) at which the
        left eye look right or right eye look left parameter reaches 1.
      out_angle_max_deg: Outward y angle in degrees at which the left eye look
        left or right eye look right parameter reaches 1.
      eye_close_cutoff: `eyes_closed_*` value above which the look parameters
        are damped linearly, reaching 0 when `eyes_closed_*` is 1.

    Raises:
      ValueError: If `expression_names` is missing an eye expression name, or
        if `eye_close_cutoff` is not in [0, 1).
    """
    names = list(expression_names)
    missing_names = [
        name for name in _EYE_EXPRESSION_NAMES if name not in names
    ]
    if missing_names:
      raise ValueError(
          'expression_names is missing OpenXR eye expressions:'
          f' {missing_names}.'
      )
    if not 0.0 <= eye_close_cutoff < 1.0:
      raise ValueError(
          f'eye_close_cutoff must be in [0.0, 1.0), got {eye_close_cutoff!r}.'
      )
    self._up_angle_max_deg = up_angle_max_deg
    self._down_angle_max_deg = down_angle_max_deg
    self._in_angle_max_deg = in_angle_max_deg
    self._out_angle_max_deg = out_angle_max_deg
    self._eye_close_cutoff = eye_close_cutoff
    self._num_expressions = len(names)
    self._index_by_expression_name = {
        name: names.index(name) for name in _EYE_EXPRESSION_NAMES
    }

    self._up_scale = 1.0 / math.radians(up_angle_max_deg)
    self._down_scale = 1.0 / math.radians(down_angle_max_deg)
    self._in_scale = 1.0 / math.radians(in_angle_max_deg)
    self._out_scale = 1.0 / math.radians(out_angle_max_deg)

  def __repr__(self) -> str:
    return (
        f'{self.__class__.__name__}('
        f'up_angle_max_deg={self._up_angle_max_deg}, '
        f'down_angle_max_deg={self._down_angle_max_deg}, '
        f'in_angle_max_deg={self._in_angle_max_deg}, '
        f'out_angle_max_deg={self._out_angle_max_deg}, '
        f'eye_close_cutoff={self._eye_close_cutoff})'
    )

  def __call__(
      self,
      openxr_parameters: npt.ArrayLike,
      left_eye_rotation: npt.ArrayLike,
      right_eye_rotation: npt.ArrayLike,
  ) -> npt.NDArray[np.float32]:
    """Fills the OpenXR eye look parameters from eye joint rotations.

    For a GNM model `gnm` and joint rotations `rotations` of shape
    `(*batch_shape, num_joints, 3)`, pass
    `rotations[..., gnm.joint_names.index('left_eye'), :]` and
    `rotations[..., gnm.joint_names.index('right_eye'), :]`.

    Args:
      openxr_parameters: OpenXR parameters of shape `(*batch_shape, D)`, where
        `D` is `len(expression_names)`. The input is not modified.
      left_eye_rotation: Left eye joint rotation in axis-angle format (radians)
        of shape `(*batch_shape, 3)`.
      right_eye_rotation: Right eye joint rotation in axis-angle format
        (radians) of shape `(*batch_shape, 3)`.

    Returns:
      A new `float32` array of shape `(*batch_shape, D)` equal to
      `openxr_parameters` except for the `eyes_look_*` and `eyes_closed_*`
      parameters of both eyes.

    Raises:
      ValueError: If the last dimension of `openxr_parameters` is not
        `len(expression_names)`, or if either rotation does not have shape
        `(*batch_shape, 3)`.
    """
    parameters = np.asarray(openxr_parameters, dtype=np.float64)
    if parameters.ndim < 1 or parameters.shape[-1] != self._num_expressions:
      raise ValueError(
          'openxr_parameters must have shape (*batch_shape,'
          f' {self._num_expressions}) to match expression_names, got shape'
          f' {parameters.shape}.'
      )
    index_by_expression_name = self._index_by_expression_name
    batch_shape = parameters.shape[:-1]
    result = parameters.copy()
    left_eye_euler = _euler_angles(
        left_eye_rotation, batch_shape, argument_name='left_eye_rotation'
    )
    right_eye_euler = _euler_angles(
        right_eye_rotation, batch_shape, argument_name='right_eye_rotation'
    )
    left_eye_euler_x = left_eye_euler[..., 0]
    left_eye_euler_y = left_eye_euler[..., 1]
    right_eye_euler_x = right_eye_euler[..., 0]
    right_eye_euler_y = right_eye_euler[..., 1]

    # Clamped at 0 so `eyes_closed_l` > 1 cannot invert the look direction.
    damp_l = np.maximum(
        1.0
        - np.maximum(
            result[..., index_by_expression_name['eyes_closed_l']]
            - self._eye_close_cutoff,
            0.0,
        )
        / (1.0 - self._eye_close_cutoff),
        0.0,
    )
    result[..., index_by_expression_name['eyes_look_down_l']] = np.clip(
        left_eye_euler_x * self._down_scale * damp_l, 0.0, 1.0
    )
    result[..., index_by_expression_name['eyes_look_up_l']] = np.clip(
        -left_eye_euler_x * self._up_scale * damp_l, 0.0, 1.0
    )
    result[..., index_by_expression_name['eyes_look_left_l']] = np.clip(
        left_eye_euler_y * self._out_scale * damp_l, 0.0, 1.0
    )
    result[..., index_by_expression_name['eyes_look_right_l']] = np.clip(
        -left_eye_euler_y * self._in_scale * damp_l, 0.0, 1.0
    )
    result[..., index_by_expression_name['eyes_closed_l']] = np.maximum(
        result[..., index_by_expression_name['eyes_closed_l']]
        - self._eye_close_cutoff
        * result[..., index_by_expression_name['eyes_look_down_l']],
        0.0,
    )

    # Clamped at 0 so `eyes_closed_r` > 1 cannot invert the look direction.
    damp_r = np.maximum(
        1.0
        - np.maximum(
            result[..., index_by_expression_name['eyes_closed_r']]
            - self._eye_close_cutoff,
            0.0,
        )
        / (1.0 - self._eye_close_cutoff),
        0.0,
    )
    result[..., index_by_expression_name['eyes_look_down_r']] = np.clip(
        right_eye_euler_x * self._down_scale * damp_r, 0.0, 1.0
    )
    result[..., index_by_expression_name['eyes_look_up_r']] = np.clip(
        -right_eye_euler_x * self._up_scale * damp_r, 0.0, 1.0
    )
    result[..., index_by_expression_name['eyes_look_left_r']] = np.clip(
        right_eye_euler_y * self._in_scale * damp_r, 0.0, 1.0
    )
    result[..., index_by_expression_name['eyes_look_right_r']] = np.clip(
        -right_eye_euler_y * self._out_scale * damp_r, 0.0, 1.0
    )
    result[..., index_by_expression_name['eyes_closed_r']] = np.maximum(
        result[..., index_by_expression_name['eyes_closed_r']]
        - self._eye_close_cutoff
        * result[..., index_by_expression_name['eyes_look_down_r']],
        0.0,
    )

    return result.astype(np.float32)


def _euler_angles(
    rotation: npt.ArrayLike,
    batch_shape: tuple[int, ...],
    *,
    argument_name: str,
) -> np.ndarray:
  """Converts axis-angle rotations to extrinsic XYZ Euler angles in radians.

  Args:
    rotation: Axis-angle rotations of shape `(*batch_shape, 3)`.
    batch_shape: Expected batch shape of `rotation`.
    argument_name: Name of the rotation argument, used in the error message.

  Returns:
    Euler angles of shape `(*batch_shape, 3)`.

  Raises:
    ValueError: If `rotation` does not have shape `(*batch_shape, 3)`.
  """
  rotation_array = np.asarray(rotation, dtype=np.float64)
  expected_shape = (*batch_shape, 3)
  if rotation_array.shape != expected_shape:
    raise ValueError(
        f'{argument_name} must have shape {expected_shape} to match'
        f' openxr_parameters, got shape {rotation_array.shape}.'
    )
  flat_rotation = rotation_array.reshape(-1, 3)
  euler_angles = transform.Rotation.from_rotvec(flat_rotation).as_euler('xyz')
  return euler_angles.reshape(expected_shape)
