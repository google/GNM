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

"""Deformation rig for helper joints in GNM.

A deformation rig describes the D skinning joints of a GNM body model and how
they follow the J control joints of its kinematic skeleton. The first J rows
correspond to the control joints in order; any remaining rows (indices J..D-1)
are helper joints that follow one control joint and may carry a fraction of a
control joint's twist.

Shape dimensions are denoted:
* J: Number of control joints.
* D: Number of deformation joints (D >= J).
* V: Number of mesh vertices.
"""

from collections.abc import Sequence
import dataclasses

from gnm.shape import gnm_typing
import numpy as np
import numpy.typing as npt

enpt = gnm_typing.enpt

# Value of `DeformationRig.twist_driver_indices` for joints without twist.
NO_TWIST_DRIVER = -1


def _as_owned_1d_array[ScalarT: np.generic](
    value: npt.ArrayLike,
    *,
    dtype: type[ScalarT],
    length: int,
    field_name: str,
) -> npt.NDArray[ScalarT]:
  """Converts `value` into an owned 1D NumPy array of the expected length.

  For an integer `dtype`, `value` must already hold integers that fit in
  `dtype`. NumPy would otherwise truncate floats and wrap out-of-range integers
  without an error.

  Args:
    value: Values to convert.
    dtype: NumPy scalar type of the returned array.
    length: Required number of entries.
    field_name: Name of the rig field, used in error messages.

  Returns:
    A new array of `dtype` with shape `(length,)`.

  Raises:
    ValueError: If `value` cannot be converted, if `dtype` is an integer type
      and `value` holds anything other than integers that fit in it, or if the
      result is not 1D with `length` entries.
  """
  conversion_error = (
      f'{field_name} could not be converted to a 1D {np.dtype(dtype)} NumPy'
      ' array.'
  )
  try:
    unconverted = np.asarray(value)
  except (OverflowError, TypeError, ValueError) as err:
    raise ValueError(conversion_error) from err
  if unconverted.size > 0 and np.issubdtype(dtype, np.integer):
    if not np.issubdtype(unconverted.dtype, np.integer):
      raise ValueError(
          f'{field_name} must hold integers, got dtype {unconverted.dtype}.'
      )
    if not np.array_equal(unconverted.astype(dtype), unconverted):
      raise ValueError(
          f'{field_name} holds values outside the range of {np.dtype(dtype)}.'
      )
  try:
    array = unconverted.astype(dtype)
  except (OverflowError, TypeError, ValueError) as err:
    raise ValueError(conversion_error) from err
  if array.shape != (length,):
    raise ValueError(
        f'{field_name} must be 1D with {length} entries, got shape'
        f' {array.shape}.'
    )
  return array


def _count_leading_control_joints(
    control_joint_indices: npt.NDArray[np.int32],
) -> int:
  """Counts leading rows where `control_joint_indices[i] == i`."""
  mismatches = np.flatnonzero(
      control_joint_indices != np.arange(
          control_joint_indices.shape[0], dtype=np.int32
      )
  )
  if mismatches.size == 0:
    return int(control_joint_indices.shape[0])
  return int(mismatches[0])


def _validate_helper_weights_rows(
    skinning_weights: enpt.FloatArray['D V'],
    num_deformation_joints: int,
) -> None:
  """Checks that `skinning_weights` has `num_deformation_joints` rows."""
  try:
    shape = skinning_weights.shape
  except AttributeError as err:
    raise ValueError(
        'skinning_weights must have a shape with'
        f' {num_deformation_joints} rows, got'
        f' {type(skinning_weights).__name__}.'
    ) from err
  if shape is None:
    raise ValueError(
        'skinning_weights must have a shape with'
        f' {num_deformation_joints} rows, got shape None.'
    )
  try:
    num_rows = shape[0]
  except IndexError as err:
    raise ValueError(
        f'skinning_weights must have {num_deformation_joints} rows, got empty'
        f' shape {shape}.'
    ) from err
  except TypeError as err:
    raise ValueError(
        'skinning_weights must have an indexable shape with'
        f' {num_deformation_joints} rows, got shape {shape!r}.'
    ) from err
  if num_rows is not None and num_rows != num_deformation_joints:
    raise ValueError(
        f'skinning_weights must have {num_deformation_joints} rows to match'
        f' joint_names, got {num_rows} (shape {shape}).'
    )


@dataclasses.dataclass(frozen=True, eq=False, init=False)
class DeformationRig:
  """Immutable description of the deformation joints of a GNM body model.

  Rows `0..J-1` correspond to the J control joints in order and follow
  themselves (`control_joint_indices[i] == i`). Rows `J..D-1`, when present,
  are helper joints whose `control_joint_indices` entries lie in `[0, J)`.

  `skinning_weights` is stored as the object passed in: it is neither copied
  nor converted, and its values are never read, so it may be a traced array or
  a `tf.Variable`. A rig with helper joints (`D > J`) checks only that
  `skinning_weights.shape[0]`, when known, equals `D`. A rig without helper
  joints (`D == J`) does not access `skinning_weights` at all.

  Attributes:
    joint_names: Tuple of deformation joint names, length D.
    skinning_weights: Float array of skinning weights on any backend, shape (D,
      V). The object passed to the constructor.
    control_joint_indices: Owned NumPy int32 array of shape (D,) giving the
      control joint index in `[0, J)` followed by each deformation joint.
    twist_driver_indices: Owned NumPy int32 array of shape (D,) giving the
      control joint index in `[0, J)` whose twist drives each row, or
      `NO_TWIST_DRIVER` (-1) for no twist.
    twist_fractions: Owned NumPy float32 array of shape (D,) giving the twist
      fraction for each row.
  """

  joint_names: tuple[str, ...]
  skinning_weights: enpt.FloatArray['D V']
  control_joint_indices: npt.NDArray[np.int32]
  twist_driver_indices: npt.NDArray[np.int32]
  twist_fractions: npt.NDArray[np.float32]

  def __init__(
      self,
      *,
      joint_names: Sequence[str],
      skinning_weights: enpt.FloatArray['D V'],
      control_joint_indices: npt.ArrayLike,
      twist_driver_indices: npt.ArrayLike,
      twist_fractions: npt.ArrayLike,
  ):
    """Initializes the rig from copies of its names and static arrays.

    Args:
      joint_names: Deformation joint names, length D. Copied into a tuple.
      skinning_weights: Float array of skinning weights on any backend, shape
        (D, V). Stored as the object passed in.
      control_joint_indices: Control joint index followed by each deformation
        joint, length D. Must start with `0..J-1`, followed by helper entries in
        `[0, J)`. Copied into an int32 NumPy array.
      twist_driver_indices: Control joint index in `[0, J)` whose twist drives
        each deformation joint, or `NO_TWIST_DRIVER`, length D. Copied into an
        int32 NumPy array.
      twist_fractions: Finite twist fraction of each deformation joint, length
        D. Copied into a float32 NumPy array.

    Raises:
      ValueError: If `joint_names` is a single string or holds an entry that is
        not a string, if a static array is not 1D with D entries, if
        `control_joint_indices` or `twist_driver_indices` holds a value that is
        not an integer or an invalid index, if `twist_fractions` contains a
        non-finite value (including values that overflow float32), or if the rig
        has helper joints and `skinning_weights` does not have D rows.
    """
    # A single string is itself a sequence of strings, so reject it here.
    if isinstance(joint_names, (str, bytes)):
      raise ValueError(
          'joint_names must be a sequence of strings, got a single'
          f' {type(joint_names).__name__}.'
      )
    joint_names = tuple(joint_names)
    if not all(isinstance(name, str) for name in joint_names):
      raise ValueError('joint_names entries must be strings.')
    num_deformation_joints = len(joint_names)
    control_joint_indices = _as_owned_1d_array(
        control_joint_indices,
        dtype=np.int32,
        length=num_deformation_joints,
        field_name='control_joint_indices',
    )
    twist_driver_indices = _as_owned_1d_array(
        twist_driver_indices,
        dtype=np.int32,
        length=num_deformation_joints,
        field_name='twist_driver_indices',
    )
    twist_fractions = _as_owned_1d_array(
        twist_fractions,
        dtype=np.float32,
        length=num_deformation_joints,
        field_name='twist_fractions',
    )
    if not np.all(np.isfinite(twist_fractions)):
      raise ValueError(
          'twist_fractions must contain only finite values, got'
          f' {twist_fractions.tolist()}.'
      )

    num_control_joints = _count_leading_control_joints(control_joint_indices)
    helper_indices = control_joint_indices[num_control_joints:]
    if np.any((helper_indices < 0) | (helper_indices >= num_control_joints)):
      raise ValueError(
          'control_joint_indices must start with 0..J-1 followed by helper'
          f' indices in [0, {num_control_joints}), got'
          f' {control_joint_indices.tolist()}.'
      )

    invalid_driver_mask = (twist_driver_indices != NO_TWIST_DRIVER) & (
        (twist_driver_indices < 0)
        | (twist_driver_indices >= num_control_joints)
    )
    if np.any(invalid_driver_mask):
      raise ValueError(
          f'twist_driver_indices must be {NO_TWIST_DRIVER} or in'
          f' [0, {num_control_joints}), got {twist_driver_indices.tolist()}.'
      )

    if num_deformation_joints > num_control_joints:
      _validate_helper_weights_rows(skinning_weights, num_deformation_joints)

    # The dataclass is frozen, so fields are set through `object.__setattr__`.
    object.__setattr__(self, 'joint_names', joint_names)
    object.__setattr__(self, 'skinning_weights', skinning_weights)
    object.__setattr__(self, 'control_joint_indices', control_joint_indices)
    object.__setattr__(self, 'twist_driver_indices', twist_driver_indices)
    object.__setattr__(self, 'twist_fractions', twist_fractions)
