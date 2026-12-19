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

"""Deformation rig, swing-twist, and deformation joint transforms for GNM.

A deformation rig describes the D skinning joints of a GNM body model and how
they follow the J control joints of its kinematic skeleton. The first J rows
correspond to the control joints in order; any remaining rows (indices J..D-1)
are helper joints that follow one control joint and may carry a fraction of a
control joint's twist. Also provides gradient-safe swing-twist angle extraction
and world-space transform computation for deformation joints.

Shape dimensions are denoted:
* J: Number of control joints.
* D: Number of deformation joints (D >= J).
* V: Number of mesh vertices.
"""

from collections.abc import Iterable, Mapping, Sequence
import dataclasses
from typing import Any, Self, cast

from etils import enp
from gnm.shape import gnm_common
from gnm.shape import gnm_typing
import jaxtyping as jt
import numpy as np
import numpy.typing as npt

enpt = gnm_typing.enpt

# Value of `DeformationRig.twist_driver_indices` for joints without twist.
NO_TWIST_DRIVER = -1

# Key prefix for flat dictionary entries representing a `DeformationRig`.
KEY_PREFIX = 'deformation_rig/'

_FLAT_FIELD_NAMES = (
    'joint_names',
    'skinning_weights',
    'control_joint_indices',
    'twist_driver_indices',
    'twist_fractions',
)
_FLAT_KEYS = tuple(
    f'{KEY_PREFIX}{field_name}' for field_name in _FLAT_FIELD_NAMES
)
_FLAT_KEY_SET = frozenset(_FLAT_KEYS)

# Threshold on the squared half-angle `0.25 * ||r||^2` below which `cos(h)`
# and `0.5 * sin(h) / h` are evaluated with degree-2 Taylor polynomials in
# `h^2`. At `1e-5`, truncation error is at most `1e-15 / 720` (~1.4e-18), below
# float64 machine epsilon, while the trigonometric branch above it stays
# well-conditioned for float32 values and reverse-mode gradients.
_SMALL_HALF_ANGLE_SQUARED = 1e-5


def _as_joint_names(value: object) -> tuple[str, ...]:
  """Converts a 1D array or sequence of joint names into a tuple of `str`."""
  if isinstance(value, (str, bytes)):
    raise ValueError(
        'joint_names must be a 1D array or sequence of strings, got'
        f' {type(value).__name__}.'
    )
  if isinstance(value, np.ndarray) and value.ndim != 1:
    raise ValueError(f'joint_names must be 1D, got shape {value.shape}.')
  try:
    # `tuple(...)` validates iterability at runtime, including `__getitem__`
    # sequences and 0-D backend arrays whose `__iter__` raises `TypeError`.
    names = tuple(cast(Iterable[object], value))
  except TypeError as err:
    raise ValueError(
        'joint_names must be a 1D array or sequence of strings, got'
        f' {type(value).__name__}.'
    ) from err
  if not all(isinstance(name, str) for name in names):
    raise ValueError('joint_names entries must be strings.')
  return tuple(str(name) for name in names)


def _as_weights_on_xnp(
    weights: object, xnp: enp.NpModule
) -> enpt.FloatArray['D V']:
  """Converts concrete `weights` to a float32 array of `xnp`.

  Args:
    weights: Values convertible to a float32 NumPy array. `None` is rejected.
    xnp: Target array module.

  Returns:
    The weights as a float32 array of `xnp`.

  Raises:
    ValueError: If `weights` is `None` or cannot be converted to a float32
      NumPy array.
  """
  if weights is None:
    raise ValueError('skinning_weights must not be None.')
  try:
    weights_numpy = np.array(weights, dtype=np.float32, copy=True)
  except (OverflowError, TypeError, ValueError) as err:
    raise ValueError(
        'skinning_weights could not be converted to a float32 NumPy array.'
    ) from err
  return xnp.asarray(weights_numpy, dtype=xnp.float32)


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

  @classmethod
  def identity(
      cls,
      joint_names: Sequence[str],
      skinning_weights: enpt.FloatArray['J V'],
  ) -> Self:
    """Creates a rig without helper joints or twist.

    Every row follows itself, every twist driver is `NO_TWIST_DRIVER`, and
    every twist fraction is 0. `skinning_weights` is stored as the object
    passed in, without being accessed or checked against `joint_names`.

    Args:
      joint_names: Control joint names, length J.
      skinning_weights: Float array of skinning weights over the control joints
        on any backend, shape (J, V).

    Returns:
      An identity `DeformationRig` with D == J and no twist.

    Raises:
      ValueError: If `joint_names` is a single string or holds an entry that is
        not a string.
    """
    num_joints = len(joint_names)
    return cls(
        joint_names=joint_names,
        skinning_weights=skinning_weights,
        control_joint_indices=np.arange(num_joints, dtype=np.int32),
        twist_driver_indices=np.full(
            num_joints, NO_TWIST_DRIVER, dtype=np.int32
        ),
        twist_fractions=np.zeros(num_joints, dtype=np.float32),
    )

  @classmethod
  def from_flat_dict(
      cls, flat: Mapping[str, object], xnp: enp.NpModule = np
  ) -> Self:
    """Builds a rig from a flat mapping containing the prefixed keys.

    Keys that do not start with `KEY_PREFIX` are ignored so that a full GNM
    model data dictionary can be passed directly. Construction runs through the
    `DeformationRig` constructor, so all constructor checks apply.

    Args:
      flat: Mapping containing the five keys under `KEY_PREFIX`.
      xnp: Target array module for `skinning_weights` (for example `numpy`,
        `jax.numpy`, `enp.lazy.tnp`, or `torch`). Defaults to NumPy.

    Returns:
      A `DeformationRig` whose `joint_names` are a tuple of plain `str` and
      whose `skinning_weights` are a float32 array of `xnp`.

    Raises:
      KeyError: If any of the five keys under `KEY_PREFIX` is missing.
      ValueError: If `flat` contains an unknown key starting with `KEY_PREFIX`
        or if the values do not form a valid `DeformationRig`.
    """
    unknown_keys = sorted(
        key
        for key in flat
        if key.startswith(KEY_PREFIX) and key not in _FLAT_KEY_SET
    )
    if unknown_keys:
      raise ValueError(
          f'Unknown deformation rig keys: {", ".join(unknown_keys)}.'
      )

    missing_keys = [key for key in _FLAT_KEYS if key not in flat]
    if missing_keys:
      raise KeyError(
          f'Missing deformation rig keys: {", ".join(missing_keys)}.'
      )

    joint_names = _as_joint_names(flat[f'{KEY_PREFIX}joint_names'])
    skinning_weights = _as_weights_on_xnp(
        flat[f'{KEY_PREFIX}skinning_weights'], xnp
    )
    return cls(
        joint_names=joint_names,
        skinning_weights=skinning_weights,
        # `__init__` validates these fields at runtime via `_as_owned_1d_array`.
        control_joint_indices=cast(
            npt.ArrayLike, flat[f'{KEY_PREFIX}control_joint_indices']
        ),
        twist_driver_indices=cast(
            npt.ArrayLike, flat[f'{KEY_PREFIX}twist_driver_indices']
        ),
        twist_fractions=cast(
            npt.ArrayLike, flat[f'{KEY_PREFIX}twist_fractions']
        ),
    )

  @property
  def num_control_joints(self) -> int:
    """Number of control joints J."""
    return _count_leading_control_joints(self.control_joint_indices)

  @property
  def num_deformation_joints(self) -> int:
    """Number of deformation joints D."""
    return len(self.joint_names)

  @property
  def has_helper_joints(self) -> bool:
    """Whether the rig contains any helper joints (D > J)."""
    return self.num_deformation_joints > self.num_control_joints

  def validate_for_model(
      self,
      *,
      joint_names: Sequence[str],
      num_vertices: int,
      xnp: enp.NpModule,
  ) -> None:
    """Checks that this rig matches a model's joints, backend, and vertices.

    Args:
      joint_names: Control joint names of the model, length J.
      num_vertices: Number of vertices in the model mesh, V.
      xnp: Array module expected for `skinning_weights` (for example `numpy`,
        `jax.numpy`, `enp.lazy.tnp`, or `torch`).

    Raises:
      ValueError: If the control joint names of this rig differ from
        `joint_names`, or `skinning_weights` does not have shape
        `(num_deformation_joints, num_vertices)`.
      TypeError: If `skinning_weights` is not an array on backend `xnp`.
    """
    control_joint_names = self.joint_names[: self.num_control_joints]
    model_joint_names = tuple(joint_names)
    if control_joint_names != model_joint_names:
      raise ValueError(
          'The control joints of deformation_rig must match the model'
          f' joint_names: deformation_rig has {control_joint_names}, the'
          f' model has {model_joint_names}.'
      )
    weights = self.skinning_weights
    # `enp.get_np_module` raises `TypeError` for non-arrays, so `weights.shape`
    # is guaranteed to exist below.
    weights_xnp = enp.get_np_module(weights)
    if weights_xnp is not xnp:
      raise TypeError(
          'deformation_rig.skinning_weights must use the same backend as'
          f' the model ({xnp.__name__}), got {weights_xnp.__name__}.'
      )
    expected_shape = (self.num_deformation_joints, num_vertices)
    if weights.shape != expected_shape:
      raise ValueError(
          'deformation_rig.skinning_weights must have shape'
          f' {expected_shape}, got {weights.shape}.'
      )

  def collapsed_skinning_weights(self) -> enpt.FloatArray['J V']:
    """Computes the (J, V) skinning weights collapsed onto control joints.

    Row `j` is the sum of row `j` and every helper row whose
    `control_joint_indices` entry equals `j`. When the rig has no helper
    joints, returns the stored `skinning_weights` object directly without copy
    or conversion.

    Returns:
      The (J, V) skinning weights on the backend and dtype (and, on PyTorch,
      device) of `skinning_weights`.

    Raises:
      TypeError: If the rig has helper joints and `skinning_weights` is not a
        NumPy, JAX, TensorFlow, or PyTorch array.
    """
    if not self.has_helper_joints:
      return self.skinning_weights

    weights = self.skinning_weights
    num_control_joints = self.num_control_joints
    indices = self.control_joint_indices
    xnp = enp.get_np_module(weights)
    if enp.lazy.is_tf_xnp(xnp):
      tf = enp.lazy.tf
      return tf.math.unsorted_segment_sum(
          weights,
          tf.constant(indices, dtype=tf.int32),
          num_segments=num_control_joints,
      )
    if enp.lazy.is_jax_xnp(xnp):
      return (
          weights[:num_control_joints]
          .at[indices[num_control_joints:]]
          .add(weights[num_control_joints:])
      )
    if enp.lazy.is_np_xnp(xnp):
      collapsed = np.array(weights[:num_control_joints], copy=True)
      np.add.at(
          collapsed,
          indices[num_control_joints:],
          weights[num_control_joints:],
      )
      return collapsed
    if enp.lazy.is_torch_xnp(xnp):
      helper_indices = gnm_common.asarray_like(
          indices[num_control_joints:], weights, dtype=np.int64
      )
      return weights[:num_control_joints].index_add(
          0, helper_indices, weights[num_control_joints:]
      )
    raise TypeError(f'Unsupported array backend for skinning_weights: {xnp!r}.')

  def without_twist(self) -> Self:
    """Returns a rig with the same joints and weights, and all twist removed."""
    num_deformation_joints = self.num_deformation_joints
    return dataclasses.replace(
        self,
        twist_driver_indices=np.full(
            num_deformation_joints, NO_TWIST_DRIVER, dtype=np.int32
        ),
        twist_fractions=np.zeros(num_deformation_joints, dtype=np.float32),
    )

  def to_xnp(self, xnp: enp.NpModule) -> Self:
    """Returns a rig with `skinning_weights` converted to float32 on `xnp`.

    This reads `skinning_weights` and is intended for concrete weights only.
    The returned weights are copied and share no memory with the source rig's
    weights. When `skinning_weights` is a PyTorch tensor, it is detached and
    moved to the CPU before copying, so the returned weights are not part of its
    autograd graph while the source rig and tensor remain unchanged. When `xnp`
    is `torch`, the returned weights are a float32 CPU tensor with
    `requires_grad=False`. The static fields are unchanged.

    Args:
      xnp: Target array module (for example `numpy`, `jax.numpy`,
        `enp.lazy.tnp`, or `torch`).

    Returns:
      A new `DeformationRig` whose `skinning_weights` is a float32 array of
      `xnp` (on the CPU with `requires_grad=False` when `xnp` is `torch`).
    """
    weights_numpy = gnm_common.to_numpy(self.skinning_weights, dtype=np.float32)
    weights = xnp.asarray(weights_numpy, dtype=xnp.float32)
    return dataclasses.replace(self, skinning_weights=weights)

  def to_flat_dict(self) -> dict[str, npt.NDArray[np.generic]]:
    """Returns the rig as a flat dictionary of prefixed NumPy arrays.

    Every value is an owned NumPy copy suitable for `np.savez` and `np.load`
    with `allow_pickle=False`: `joint_names` as a 1D Unicode string array of
    shape (D,), `skinning_weights` as float32, `control_joint_indices` and
    `twist_driver_indices` as int32, and `twist_fractions` as float32.

    This reads `skinning_weights` and is intended for concrete weights only.
    When `skinning_weights` is a PyTorch tensor, it is detached and moved to
    the CPU before copying, leaving the rig and the tensor unchanged.

    Returns:
      A new dictionary with the five entries under `KEY_PREFIX`.
    """
    return {
        f'{KEY_PREFIX}joint_names': np.array(
            self.joint_names, dtype=np.str_, copy=True
        ),
        f'{KEY_PREFIX}skinning_weights': gnm_common.to_numpy(
            self.skinning_weights, dtype=np.float32
        ),
        f'{KEY_PREFIX}control_joint_indices': np.array(
            self.control_joint_indices, dtype=np.int32, copy=True
        ),
        f'{KEY_PREFIX}twist_driver_indices': np.array(
            self.twist_driver_indices, dtype=np.int32, copy=True
        ),
        f'{KEY_PREFIX}twist_fractions': np.array(
            self.twist_fractions, dtype=np.float32, copy=True
        ),
    }


# `axes` may be on the backend of `rotations` or a NumPy array. It is annotated
# with `Any` and not as a union with `ArrayT`: with such a union in the
# annotation, TF AutoGraph logged that it could not transform this function.
def twist_angles[ArrayT: Any](
    rotations: jt.Float[ArrayT, '... 3'],
    axes: jt.Float[Any, '... 3'],
) -> jt.Float[ArrayT, '...']:
  """Returns the twist angles of axis-angle rotations about given unit axes.

  Uses the swing-twist decomposition: each rotation is split into a twist about
  the given axis followed by a swing about an axis orthogonal to it, and the
  angle of the twist is returned. Representing the rotation as the unit
  quaternion `(w, v) = (cos(h), (0.5 * sin(h) / h) * r)` on the double cover
  without flipping `w < 0`, the twist angle is `2 * atan2(v . axis, w)`, lying
  in `[-2 * pi, 2 * pi]`. Unwrapped axis-angle twists pass smoothly through
  `+-pi` and wrap at `+-2 * pi`. In exact arithmetic, canonical rotations with
  `||rotations|| <= pi` have `w >= 0` and produce angles in `[-pi, pi]`,
  except at the pure 180-degree swing singularity (`||rotations|| == pi` and
  `rotations . axis == 0`), where `w = v . axis = 0` and twist is
  geometrically undefined (gradients may be large or non-finite). In
  `float32`, `pi` rounds slightly upward so `cos(h)` can be slightly negative
  at `||rotations|| == pi`, which can yield angles outside `[-pi, pi]` (up to
  `+-2 * pi`) at or near a pure 180-degree swing.

  With `h` the half angle of a rotation, `cos(h)` and `0.5 * sin(h) / h` are
  evaluated with Taylor polynomials in `h^2` and a guarded square root where
  `h^2 = 0.25 * ||rotations||^2` is at most `_SMALL_HALF_ANGLE_SQUARED`, so
  values and gradients stay finite at the zero rotation in JAX, TensorFlow, and
  PyTorch.

  Args:
    rotations: Axis-angle rotation vectors of shape `(..., 3)` as a NumPy array,
      JAX array, TensorFlow tensor (including `tf.Variable`), or PyTorch tensor.
    axes: Unit twist axes broadcastable to `rotations`, in the same frame, as an
      array of the same backend as `rotations` or a NumPy array.

  Returns:
    Twist angles in radians in `[-2 * pi, 2 * pi]`, of shape `(...)`, on the
    backend of `rotations` (and on the device of `rotations` on PyTorch). On
    TensorFlow, `axes` is cast to the dtype of `rotations`; on PyTorch, NumPy
    `axes` are converted to a tensor with the dtype and on the device of
    `rotations` while a tensor `axes` is used as given with PyTorch's dtype
    promotion rules; on NumPy and JAX, the backend's dtype promotion rules
    apply.
  """
  xnp = enp.get_np_module(rotations)
  if enp.lazy.is_tf_xnp(xnp):
    tf = enp.lazy.tf
    rotations = tf.convert_to_tensor(rotations)
    axes = tf.cast(axes, dtype=rotations.dtype)
  elif enp.lazy.is_torch_xnp(xnp) and enp.lazy.is_np(axes):
    axes = gnm_common.asarray_like(axes, rotations)

  half_angle_squared = 0.25 * xnp.sum(xnp.square(rotations), axis=-1)
  is_small = half_angle_squared <= _SMALL_HALF_ANGLE_SQUARED
  one = gnm_common.asarray_like(1.0, half_angle_squared)
  safe_half_angle_squared = xnp.where(is_small, one, half_angle_squared)
  half_angles = xnp.sqrt(safe_half_angle_squared)

  # Unit quaternion (real, imaginary) = (cos(h), (0.5 * sin(h) / h) * r),
  # where h = 0.5 * ||r||. Both scalar factors are smooth even functions of h,
  # so degree-2 Taylor polynomials in h^2 avoid sqrt(0) and 0 / 0 near zero.
  real_small = 1.0 - half_angle_squared * (0.5 - half_angle_squared / 24.0)
  real = xnp.where(is_small, real_small, xnp.cos(half_angles))

  imaginary_scale_small = 0.5 * (
      1.0 - half_angle_squared * (1.0 / 6.0 - half_angle_squared / 120.0)
  )
  imaginary_scale = xnp.where(
      is_small,
      imaginary_scale_small,
      0.5 * xnp.sin(half_angles) / half_angles,
  )

  along_axis = imaginary_scale * xnp.sum(rotations * axes, axis=-1)
  # Keep the signed real part (double cover) so unwrapped twists cross +-pi
  # smoothly and lie in [-2 * pi, 2 * pi].
  return 2.0 * xnp.arctan2(along_axis, real)


def _with_rotation_blocks[ArrayT: Any](
    transforms: jt.Float[ArrayT, '... 4 4'],
    rotation_blocks: jt.Float[ArrayT, '... 3 3'],
    xnp: enp.NpModule,
) -> jt.Float[ArrayT, '... 4 4']:
  """Returns 4x4 transforms with their upper-left 3x3 rotation blocks set."""
  top_rows = xnp.concatenate(
      [rotation_blocks, transforms[..., :3, 3:4]], axis=-1
  )
  return xnp.concatenate([top_rows, transforms[..., 3:4, :]], axis=-2)


# `bone_aligned_template_joint_orientations` is annotated with `Any`, like
# `axes` of `twist_angles`: it may be on the backend of `joint_transforms` or a
# NumPy array.
def deformation_joint_transforms_world[ArrayT: Any](
    joint_transforms: jt.Float[ArrayT, '... J 4 4'],
    rotations: jt.Float[ArrayT, '... J 3'],
    bone_aligned_template_joint_orientations: jt.Float[Any, 'J 3 3'] | None,
    deformation_rig: DeformationRig,
) -> jt.Float[ArrayT, '... D 4 4']:
  """Computes world-space 4x4 transforms of the deformation joints.

  Each deformation joint `d` is attached to a control joint
  `c = control_joint_indices[d]`: each control joint (`0..J-1`) maps to itself
  (`c == d`), while each helper joint (`J..D-1`) maps to its parent (proximal)
  control joint. Deformation joint `d` starts from the world-space transform of
  `c` (keeping its translation column and bottom row) and multiplies its 3x3
  rotation block on the right by a twist rotation about the bone axis of `c`
  (the third column of `bone_aligned_template_joint_orientations[c]`). Rows
  without a twist driver receive no twist and equal the transform of `c`. A row
  with driver `k` twists by `(twist_fractions[d] - 1) * twist_angle` when
  `k == c`, and by `twist_fractions[d] * twist_angle` otherwise, where
  `twist_angle` is the twist of `rotations[..., k, :]` about the bone axis of
  `c`.

  Each returned transform maps the rest frame of control joint `c`
  (world-aligned axes with origin at that joint) to world space, so linear
  blend skinning uses control joint positions gathered by
  `control_joint_indices`.

  Args:
    joint_transforms: Local-to-world 4x4 transforms of the control joints, shape
      `(..., J, 4, 4)`, as a NumPy array, JAX array, TensorFlow tensor, or
      PyTorch tensor.
    rotations: World-aligned axis-angle rotations of the control joints, shape
      `(..., J, 3)`, matching the batch shape and dtype (and, on PyTorch,
      device) of `joint_transforms`. On TensorFlow, `rotations` may be a
      `tf.Variable`.
    bone_aligned_template_joint_orientations: Bone-aligned orientation matrices
      of the control joints, shape `(J, 3, 3)`, whose third columns are the bone
      axes, or `None`. May be an array of the same backend as `joint_transforms`
      or a NumPy array. On NumPy, JAX, and TensorFlow, orientations are cast to
      the dtype of `joint_transforms`; on PyTorch, a NumPy array is converted to
      a tensor with the dtype and on the device of `joint_transforms` while a
      PyTorch tensor is used as given (matching the dtype and device of
      `joint_transforms`). Passing `None` is allowed only when `deformation_rig`
      has no twist drivers.
    deformation_rig: Rig describing how the D deformation joints map to and
      twist with the J control joints. Only its static fields are read; its
      skinning weights are never accessed.

  Returns:
    World-space 4x4 transforms of the deformation joints, shape
    `(..., D, 4, 4)`, on the backend and dtype (and, on PyTorch, device) of
    `joint_transforms`. When the rig has no helper joints and no twist drivers,
    returns `joint_transforms` itself without computing anything.

  Raises:
    ValueError: If `deformation_rig` has any twist driver and
      `bone_aligned_template_joint_orientations` is `None`.
  """
  control_joint_indices = deformation_rig.control_joint_indices
  twist_driver_indices = deformation_rig.twist_driver_indices
  has_driver = twist_driver_indices != NO_TWIST_DRIVER
  has_any_driver = bool(np.any(has_driver))

  if not has_any_driver and not deformation_rig.has_helper_joints:
    return joint_transforms

  xnp = enp.get_np_module(joint_transforms)
  is_tensorflow = enp.lazy.is_tf_xnp(xnp)
  is_torch = enp.lazy.is_torch_xnp(xnp)

  if not has_any_driver:
    return gnm_common.take(
        joint_transforms,
        gnm_common.asarray_like(
            control_joint_indices, joint_transforms, dtype=np.int32
        ),
        axis=-3,
        xnp=xnp,
    )

  if bone_aligned_template_joint_orientations is None:
    raise ValueError(
        'bone_aligned_template_joint_orientations is required when'
        ' deformation_rig has twist drivers.'
    )

  # NumPy dtype of the twist scales before they are converted to the backend:
  # the dtype of `joint_transforms`, except on PyTorch. `etils.enp` has no NumPy
  # dtype for some PyTorch dtypes, such as `torch.bfloat16`, so there the scales
  # are computed in float64, which holds the float32 twist fractions exactly,
  # and `asarray_like` casts them to the dtype of `joint_transforms` below.
  numpy_dtype = (
      np.dtype(np.float64)
      if is_torch
      else enp.lazy.as_np_dtype(joint_transforms.dtype)
  )

  followed_indices = control_joint_indices[has_driver]
  driver_indices = twist_driver_indices[has_driver]
  is_self_driven = driver_indices == followed_indices
  twist_scales_numpy = deformation_rig.twist_fractions[has_driver].astype(
      numpy_dtype
  ) - is_self_driven.astype(numpy_dtype)

  followed_indices_backend = gnm_common.asarray_like(
      followed_indices, joint_transforms, dtype=np.int32
  )
  driver_indices_backend = gnm_common.asarray_like(
      driver_indices, joint_transforms, dtype=np.int32
  )

  bone_axes = bone_aligned_template_joint_orientations[:, :, 2]
  if is_tensorflow:
    tf = enp.lazy.tf
    bone_axes = tf.cast(bone_axes, dtype=joint_transforms.dtype)
    twist_scales = tf.constant(twist_scales_numpy, dtype=joint_transforms.dtype)
  elif is_torch:
    if enp.lazy.is_np(bone_axes):
      bone_axes = gnm_common.asarray_like(bone_axes, joint_transforms)
    twist_scales = gnm_common.asarray_like(twist_scales_numpy, joint_transforms)
  else:
    bone_axes = xnp.asarray(bone_axes, dtype=numpy_dtype)
    twist_scales = xnp.asarray(twist_scales_numpy, dtype=numpy_dtype)

  axes = gnm_common.take(bone_axes, followed_indices_backend, axis=0, xnp=xnp)
  driver_rotations = gnm_common.take(
      rotations, driver_indices_backend, axis=-2, xnp=xnp
  )
  driver_twists = twist_angles(driver_rotations, axes)
  twists = twist_scales * driver_twists
  twist_matrices = gnm_common.axis_angle_to_rotation_matrix(
      axes * twists[..., None]
  )

  followed_transforms = gnm_common.take(
      joint_transforms, followed_indices_backend, axis=-3, xnp=xnp
  )
  twisted_rotations = followed_transforms[..., :3, :3] @ twist_matrices
  twisted_transforms = _with_rotation_blocks(
      followed_transforms, twisted_rotations, xnp
  )

  num_control_joints = deformation_rig.num_control_joints
  output_indices = np.where(
      has_driver,
      num_control_joints + np.cumsum(has_driver, dtype=np.int32) - 1,
      control_joint_indices,
  )
  combined_transforms = xnp.concatenate(
      [joint_transforms, twisted_transforms], axis=-3
  )
  return gnm_common.take(
      combined_transforms,
      gnm_common.asarray_like(output_indices, joint_transforms, dtype=np.int32),
      axis=-3,
      xnp=xnp,
  )
