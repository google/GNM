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

"""Tests for the GNM deformation rig."""

from collections.abc import Callable, Sequence
import copy
import dataclasses
import io
from typing import NoReturn
import warnings

from absl.testing import absltest
from absl.testing import parameterized
from etils import enp
from gnm.shape import gnm_common
from gnm.shape import gnm_deformation_rig
import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import tensorflow as tf
import torch

_XNP_BACKENDS = (
    ('numpy', np),
    ('jax', enp.lazy.jnp),
    ('tensorflow', enp.lazy.tnp),
    ('pytorch', enp.lazy.torch),
)
_XNP_MODULES = tuple(xnp for _, xnp in _XNP_BACKENDS)

# Hand-built helper rig: 3 control joints (0..2) and 3 helpers (3..5).
# Control joint 0 ('root') has 0 helpers; control joint 1 ('spine') has 2
# helpers (rows 3 and 4) and its own twist driver; control joint 2 ('arm') has
# 1 helper (row 5).
_HELPER_JOINT_NAMES = (
    'root',
    'spine',
    'arm',
    'spine_twist_1',
    'spine_twist_2',
    'arm_twist',
)
_HELPER_CONTROL_INDICES = (0, 1, 2, 1, 1, 2)
_HELPER_TWIST_DRIVERS = (
    gnm_deformation_rig.NO_TWIST_DRIVER,
    1,
    gnm_deformation_rig.NO_TWIST_DRIVER,
    1,
    1,
    2,
)
_HELPER_TWIST_FRACTIONS = (0.0, 0.0, 0.0, 0.25, 0.75, 0.5)
_HELPER_WEIGHTS_NUMPY = np.array(
    [
        [0.60, 0.10, 0.00, 0.20],
        [0.10, 0.20, 0.15, 0.05],
        [0.05, 0.10, 0.25, 0.15],
        [0.15, 0.30, 0.20, 0.10],
        [0.05, 0.20, 0.10, 0.25],
        [0.05, 0.10, 0.30, 0.25],
    ],
    dtype=np.float32,
)
_EXPECTED_COLLAPSED_NUMPY = np.array(
    [
        [0.60, 0.10, 0.00, 0.20],
        [0.30, 0.70, 0.45, 0.40],
        [0.10, 0.20, 0.55, 0.40],
    ],
    dtype=np.float32,
)
_LOSS_COEFFICIENTS_NUMPY = np.array(
    [
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
        [9.0, 10.0, 11.0, 12.0],
    ],
    dtype=np.float32,
)
# Gradient of sum(coefficients * collapsed) w.r.t. weights: row d receives
# coefficients[control_joint_indices[d]].
_EXPECTED_GRADIENT_NUMPY = np.array(
    [
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
        [9.0, 10.0, 11.0, 12.0],
        [5.0, 6.0, 7.0, 8.0],
        [5.0, 6.0, 7.0, 8.0],
        [9.0, 10.0, 11.0, 12.0],
    ],
    dtype=np.float32,
)

# Typed as a plain callable so tests can pass arguments the type checker would
# reject, to verify that the constructor rejects them at runtime.
_UNCHECKED_RIG_CONSTRUCTOR: Callable[  # pylint: disable=invalid-name
    ..., gnm_deformation_rig.DeformationRig
] = gnm_deformation_rig.DeformationRig


def _to_backend_array(
    array: np.ndarray,
    xnp: enp.NpModule,
    dtype: npt.DTypeLike | torch.dtype | None = None,
) -> np.ndarray | jax.Array | tf.Tensor | torch.Tensor:
  """Converts a NumPy array to an array on the backend of `xnp`."""
  if enp.lazy.is_torch_xnp(xnp):
    if dtype is None:
      torch_dtype = enp.lazy.as_torch_dtype(array.dtype)
    elif isinstance(dtype, torch.dtype):
      torch_dtype = dtype
    else:
      torch_dtype = enp.lazy.as_torch_dtype(np.dtype(dtype))
    return xnp.tensor(array, dtype=torch_dtype)
  if dtype is None:
    return xnp.asarray(array)
  if enp.lazy.is_tf_xnp(xnp):
    return tf.cast(array, dtype=dtype)
  return xnp.asarray(array, dtype=dtype)


def _make_helper_rig(weights: object) -> gnm_deformation_rig.DeformationRig:
  return gnm_deformation_rig.DeformationRig(
      joint_names=_HELPER_JOINT_NAMES,
      skinning_weights=weights,
      control_joint_indices=_HELPER_CONTROL_INDICES,
      twist_driver_indices=_HELPER_TWIST_DRIVERS,
      twist_fractions=_HELPER_TWIST_FRACTIONS,
  )


def _make_identity_rig(weights: object) -> gnm_deformation_rig.DeformationRig:
  return gnm_deformation_rig.DeformationRig.identity(
      ('root', 'spine', 'arm'), weights
  )


class _ObjectWithShape:
  """Object with a configurable `shape` that fails on any other access."""

  def __init__(self, shape: object):
    self.shape = shape

  def __getattr__(self, name: str) -> NoReturn:
    raise AssertionError(f'Unexpected attribute access: {name}')


class _UntouchedWeights:
  """Sentinel weights object that fails on any attribute access."""

  def __getattr__(self, name: str) -> NoReturn:
    raise AssertionError(f'Unexpected attribute access: {name}')


def _make_leaf_torch_weights() -> torch.Tensor:
  return torch.tensor(
      _HELPER_WEIGHTS_NUMPY, dtype=torch.float32, requires_grad=True
  )


def _make_non_leaf_torch_weights() -> torch.Tensor:
  base = torch.tensor(
      _HELPER_WEIGHTS_NUMPY, dtype=torch.float32, requires_grad=True
  )
  non_leaf = base * 2.0
  non_leaf.retain_grad()
  return non_leaf


_TORCH_GRAD_WEIGHT_CASES = (
    ('leaf', _make_leaf_torch_weights, _HELPER_WEIGHTS_NUMPY, False),
    (
        'non_leaf',
        _make_non_leaf_torch_weights,
        2.0 * _HELPER_WEIGHTS_NUMPY,
        True,
    ),
)


class DeformationRigTest(parameterized.TestCase):
  """Tests for DeformationRig."""

  def test_constructor_exposes_expected_fields_and_rejects_positional_args(
      self,
  ) -> None:
    self.assertEqual(gnm_deformation_rig.NO_TWIST_DRIVER, -1)
    field_names = tuple(
        field.name
        for field in dataclasses.fields(gnm_deformation_rig.DeformationRig)
    )
    self.assertEqual(
        field_names,
        (
            'joint_names',
            'skinning_weights',
            'control_joint_indices',
            'twist_driver_indices',
            'twist_fractions',
        ),
    )
    with self.assertRaisesRegex(TypeError, 'positional'):
      _UNCHECKED_RIG_CONSTRUCTOR(
          ('root',),
          np.ones((1, 2), dtype=np.float32),
          [0],
          [-1],
          [0.0],
      )

  def test_construction_from_lists_and_isolation(self) -> None:
    names_list = ['root', 'spine', 'arm', 'arm_twist_1', 'arm_twist_2']
    control_list = [0, 1, 2, 2, 2]
    driver_list = [-1, 1, 2, 2, 2]
    fractions_list = [0.0, -0.5, 1.5, 0.25, 0.75]
    weights = np.ones((5, 3), dtype=np.float32)

    rig = gnm_deformation_rig.DeformationRig(
        joint_names=names_list,
        skinning_weights=weights,
        control_joint_indices=control_list,
        twist_driver_indices=driver_list,
        twist_fractions=fractions_list,
    )

    self.assertIsInstance(rig.joint_names, tuple)
    self.assertEqual(
        rig.joint_names,
        ('root', 'spine', 'arm', 'arm_twist_1', 'arm_twist_2'),
    )
    self.assertIs(rig.skinning_weights, weights)
    self.assertIsInstance(rig.control_joint_indices, np.ndarray)
    self.assertEqual(rig.control_joint_indices.dtype, np.int32)
    np.testing.assert_array_equal(rig.control_joint_indices, [0, 1, 2, 2, 2])
    self.assertIsInstance(rig.twist_driver_indices, np.ndarray)
    self.assertEqual(rig.twist_driver_indices.dtype, np.int32)
    np.testing.assert_array_equal(rig.twist_driver_indices, [-1, 1, 2, 2, 2])
    self.assertIsInstance(rig.twist_fractions, np.ndarray)
    self.assertEqual(rig.twist_fractions.dtype, np.float32)
    np.testing.assert_array_equal(
        rig.twist_fractions, np.array([0.0, -0.5, 1.5, 0.25, 0.75], np.float32)
    )

    names_list[0] = 'mutated'
    control_list[3] = 0
    driver_list[3] = -1
    fractions_list[3] = 99.0
    self.assertEqual(rig.joint_names[0], 'root')
    self.assertEqual(rig.control_joint_indices[3], 2)
    self.assertEqual(rig.twist_driver_indices[3], 2)
    self.assertEqual(rig.twist_fractions[3], np.float32(0.25))

  @parameterized.named_parameters(
      ('matching_dtypes', np.int32, np.float32),
      ('wider_dtypes', np.int64, np.float64),
  )
  def test_construction_from_arrays_copies_and_casts_static_fields(
      self,
      int_dtype: type[np.integer],
      float_dtype: type[np.floating],
  ) -> None:
    control_array = np.array([0, 1, 2, 2], dtype=int_dtype)
    driver_array = np.array([-1, -1, 2, 2], dtype=int_dtype)
    fractions_array = np.array([0.0, 0.0, 0.0, 0.5], dtype=float_dtype)
    weights = np.ones((4, 2), dtype=np.float32)

    rig = gnm_deformation_rig.DeformationRig(
        joint_names=('root', 'spine', 'arm', 'arm_twist'),
        skinning_weights=weights,
        control_joint_indices=control_array,
        twist_driver_indices=driver_array,
        twist_fractions=fractions_array,
    )

    self.assertEqual(rig.control_joint_indices.dtype, np.int32)
    self.assertEqual(rig.twist_driver_indices.dtype, np.int32)
    self.assertEqual(rig.twist_fractions.dtype, np.float32)
    self.assertIsNot(rig.control_joint_indices, control_array)
    self.assertIsNot(rig.twist_driver_indices, driver_array)
    self.assertIsNot(rig.twist_fractions, fractions_array)

    control_array[:] = 0
    driver_array[:] = 0
    fractions_array[:] = 42.0
    np.testing.assert_array_equal(rig.control_joint_indices, [0, 1, 2, 2])
    np.testing.assert_array_equal(rig.twist_driver_indices, [-1, -1, 2, 2])
    np.testing.assert_array_equal(
        rig.twist_fractions, np.array([0.0, 0.0, 0.0, 0.5], dtype=np.float32)
    )

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_weights_stored_as_given_across_backends(
      self, xnp: enp.NpModule
  ) -> None:
    weights = _to_backend_array(_HELPER_WEIGHTS_NUMPY, xnp)
    rig = _make_helper_rig(weights)
    self.assertIs(rig.skinning_weights, weights)

  def test_weights_without_helpers_not_accessed(self) -> None:
    untouched = _UntouchedWeights()
    rig = gnm_deformation_rig.DeformationRig(
        joint_names=('root', 'spine'),
        skinning_weights=untouched,
        control_joint_indices=[0, 1],
        twist_driver_indices=[-1, 0],
        twist_fractions=[0.0, 0.5],
    )
    self.assertIs(rig.skinning_weights, untouched)

  @parameterized.named_parameters(
      ('matching_rows', (6, 4)),
      ('unknown_leading_dim', (None, 4)),
  )
  def test_weights_with_helpers_checks_only_leading_shape(
      self, shape: tuple[int | None, ...]
  ) -> None:
    shape_only = _ObjectWithShape(shape)
    rig = _make_helper_rig(shape_only)
    self.assertIs(rig.skinning_weights, shape_only)

  def test_empty_lists_build_typed_empty_rig_without_accessing_weights(
      self,
  ) -> None:
    untouched = _UntouchedWeights()
    rig = gnm_deformation_rig.DeformationRig(
        joint_names=(),
        skinning_weights=untouched,
        control_joint_indices=[],
        twist_driver_indices=[],
        twist_fractions=[],
    )
    self.assertEqual(rig.joint_names, ())
    self.assertIs(rig.skinning_weights, untouched)
    self.assertEqual(rig.control_joint_indices.dtype, np.int32)
    self.assertEqual(rig.twist_driver_indices.dtype, np.int32)
    self.assertEqual(rig.twist_fractions.dtype, np.float32)

  @parameterized.named_parameters(
      ('joint_names', 'joint_names', ('other',)),
      ('skinning_weights', 'skinning_weights', _HELPER_WEIGHTS_NUMPY),
      ('control_joint_indices', 'control_joint_indices', np.zeros(6, np.int32)),
      ('twist_driver_indices', 'twist_driver_indices', np.zeros(6, np.int32)),
      ('twist_fractions', 'twist_fractions', np.zeros(6, np.float32)),
      ('extra_attribute', 'extra_attribute', 123),
  )
  def test_frozen_rejects_attribute_mutation(
      self, attribute_name: str, new_value: object
  ) -> None:
    rig = _make_helper_rig(_HELPER_WEIGHTS_NUMPY)
    with self.assertRaisesRegex(
        dataclasses.FrozenInstanceError, attribute_name
    ):
      setattr(rig, attribute_name, new_value)

  def test_identity_equality_and_hashable(self) -> None:
    rig_a = _make_helper_rig(_HELPER_WEIGHTS_NUMPY)
    rig_b = _make_helper_rig(_HELPER_WEIGHTS_NUMPY)

    self.assertEqual(rig_a, rig_a)
    self.assertNotEqual(rig_a, rig_b)
    self.assertEqual(hash(rig_a), hash(rig_a))
    mapping = {rig_a: 'first', rig_b: 'second'}
    self.assertLen(mapping, 2)
    self.assertEqual(mapping[rig_a], 'first')
    self.assertEqual(mapping[rig_b], 'second')
    self.assertLen({rig_a, rig_b, rig_a}, 2)

  @parameterized.named_parameters(
      ('single_str', 'abc'),
      ('single_bytes', b'abc'),
      ('non_string_entries', [1, 2, 3]),
      ('bytes_entries', [b'a', b'b', b'c']),
  )
  def test_invalid_joint_names_raises(self, joint_names: object) -> None:
    with self.assertRaisesRegex(ValueError, 'joint_names'):
      _UNCHECKED_RIG_CONSTRUCTOR(
          joint_names=joint_names,
          skinning_weights=np.ones((3, 2), dtype=np.float32),
          control_joint_indices=[0, 1, 2],
          twist_driver_indices=[-1, -1, -1],
          twist_fractions=[0.0, 0.0, 0.0],
      )

  @parameterized.named_parameters(
      ('control_0d', 'control_joint_indices', 0),
      ('control_wrong_shape', 'control_joint_indices', [[0, 1, 1]]),
      ('control_wrong_length', 'control_joint_indices', [0, 1]),
      ('control_out_of_order', 'control_joint_indices', [0, 2, 1]),
      ('control_non_integer', 'control_joint_indices', [0.0, 1.0, 1.0]),
      (
          'control_fractional_floats',
          'control_joint_indices',
          np.array([0.0, 1.0, 1.9]),
      ),
      ('control_nan', 'control_joint_indices', np.array([0.0, 1.0, np.nan])),
      (
          'control_booleans',
          'control_joint_indices',
          np.array([False, True, True]),
      ),
      (
          'control_numeric_strings',
          'control_joint_indices',
          np.array(['0', '1', '1']),
      ),
      (
          'control_int32_overflow',
          'control_joint_indices',
          np.array([0, 1, 2**32 + 1], dtype=np.int64),
      ),
      (
          'control_uint64_out_of_range',
          'control_joint_indices',
          np.array([0, 1, 2**32 + 1], dtype=np.uint64),
      ),
      (
          'control_python_int_out_of_range',
          'control_joint_indices',
          [0, 1, 2**32 + 1],
      ),
      ('control_bad_prefix', 'control_joint_indices', [1, 0, 0]),
      ('control_negative_helper', 'control_joint_indices', [0, 1, -1]),
      ('control_helper_out_of_range', 'control_joint_indices', [0, 1, 3]),
      ('driver_0d', 'twist_driver_indices', -1),
      ('driver_2d', 'twist_driver_indices', [[-1, -1, -1]]),
      ('driver_wrong_length', 'twist_driver_indices', [-1, -1]),
      ('driver_non_integer', 'twist_driver_indices', [-1.0, -1.0, 0.5]),
      (
          'driver_int64_out_of_range',
          'twist_driver_indices',
          np.array([-1, -1, 2**32 + 1], dtype=np.int64),
      ),
      ('driver_negative_two', 'twist_driver_indices', [-1, -2, -1]),
      ('driver_out_of_range', 'twist_driver_indices', [-1, -1, 2]),
      ('fractions_0d', 'twist_fractions', 0.0),
      ('fractions_2d', 'twist_fractions', [[0.0, 0.0, 0.0]]),
      ('fractions_wrong_length', 'twist_fractions', [0.0, 0.0]),
      ('fractions_overflow', 'twist_fractions', [0.0, 0.0, 10**400]),
      ('fractions_nan', 'twist_fractions', [0.0, 0.0, np.nan]),
      ('fractions_inf', 'twist_fractions', [0.0, 0.0, np.inf]),
      ('fractions_negative_inf', 'twist_fractions', [0.0, 0.0, -np.inf]),
      ('fractions_float32_overflow', 'twist_fractions', [0.0, 0.0, 1e40]),
  )
  def test_invalid_static_fields_raise(
      self, field_name: str, bad_value: npt.ArrayLike
  ) -> None:
    kwargs: dict[str, npt.ArrayLike] = {
        'control_joint_indices': [0, 1, 1],
        'twist_driver_indices': [-1, -1, 1],
        'twist_fractions': [0.0, 0.0, 0.5],
    }
    kwargs[field_name] = bad_value
    with self.assertRaisesRegex(ValueError, field_name):
      gnm_deformation_rig.DeformationRig(
          joint_names=('a', 'b', 'h'),
          skinning_weights=np.ones((3, 2), dtype=np.float32),
          **kwargs,
      )

  @parameterized.named_parameters(
      ('none', None),
      ('wrong_row_count', np.zeros((5, 4), dtype=np.float32)),
      ('plain_object', object()),
      ('shape_none', _ObjectWithShape(None)),
      ('non_indexable_shape', _ObjectWithShape(42)),
      ('empty_tuple_shape', _ObjectWithShape(())),
  )
  def test_invalid_helper_weights_raises(self, bad_weights: object) -> None:
    with self.assertRaisesRegex(ValueError, 'skinning_weights'):
      _make_helper_rig(bad_weights)

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_identity_creates_control_only_rig_without_twist(
      self, xnp: enp.NpModule
  ) -> None:
    weights = _to_backend_array(_EXPECTED_COLLAPSED_NUMPY, xnp)
    rig = gnm_deformation_rig.DeformationRig.identity(
        ['root', 'spine', 'arm'], weights
    )

    self.assertIsInstance(rig.joint_names, tuple)
    self.assertEqual(rig.joint_names, ('root', 'spine', 'arm'))
    self.assertIs(rig.skinning_weights, weights)
    self.assertEqual(rig.control_joint_indices.dtype, np.int32)
    self.assertEqual(rig.twist_driver_indices.dtype, np.int32)
    self.assertEqual(rig.twist_fractions.dtype, np.float32)
    np.testing.assert_array_equal(rig.control_joint_indices, [0, 1, 2])
    np.testing.assert_array_equal(
        rig.twist_driver_indices, [gnm_deformation_rig.NO_TWIST_DRIVER] * 3
    )
    np.testing.assert_array_equal(
        rig.twist_fractions, np.zeros(3, dtype=np.float32)
    )

  def test_identity_with_single_string_raises(self) -> None:
    with self.assertRaisesRegex(ValueError, 'joint_names'):
      gnm_deformation_rig.DeformationRig.identity('root', _UntouchedWeights())

  def test_properties_read_static_fields_only(self) -> None:
    identity = gnm_deformation_rig.DeformationRig.identity(
        joint_names=('root', 'spine', 'arm'),
        skinning_weights=_UntouchedWeights(),
    )
    self.assertEqual(identity.num_control_joints, 3)
    self.assertEqual(identity.num_deformation_joints, 3)
    self.assertFalse(identity.has_helper_joints)

    empty = gnm_deformation_rig.DeformationRig.identity(
        joint_names=(),
        skinning_weights=_UntouchedWeights(),
    )
    self.assertEqual(empty.num_control_joints, 0)
    self.assertEqual(empty.num_deformation_joints, 0)
    self.assertFalse(empty.has_helper_joints)

    helper = _make_helper_rig(_HELPER_WEIGHTS_NUMPY)
    self.assertEqual(helper.num_control_joints, 3)
    self.assertEqual(helper.num_deformation_joints, 6)
    self.assertTrue(helper.has_helper_joints)

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_validate_for_model_accepts_matching_rig_across_backends(
      self, xnp: enp.NpModule
  ) -> None:
    helper_rig = _make_helper_rig(
        _to_backend_array(_HELPER_WEIGHTS_NUMPY, xnp)
    )
    identity_rig = _make_identity_rig(
        _to_backend_array(_EXPECTED_COLLAPSED_NUMPY, xnp)
    )
    helper_rig.validate_for_model(
        joint_names=('root', 'spine', 'arm'), num_vertices=4, xnp=xnp
    )
    identity_rig.validate_for_model(
        joint_names=['root', 'spine', 'arm'], num_vertices=4, xnp=xnp
    )

  @parameterized.named_parameters(
      ('renamed_joint', ('root', 'wrong', 'arm')),
      ('reordered_joints', ('spine', 'root', 'arm')),
      ('fewer_joints', ('root', 'spine')),
      ('extra_joint', ('root', 'spine', 'arm', 'extra')),
  )
  def test_validate_for_model_rejects_mismatched_control_joints(
      self, joint_names: tuple[str, ...]
  ) -> None:
    rig = _make_helper_rig(_HELPER_WEIGHTS_NUMPY)
    with self.assertRaisesRegex(
        ValueError, 'control joints of deformation_rig must match'
    ):
      rig.validate_for_model(joint_names=joint_names, num_vertices=4, xnp=np)

  @parameterized.named_parameters(
      ('jax_for_numpy', enp.lazy.jnp, np),
      ('tf_for_jax', enp.lazy.tnp, enp.lazy.jnp),
      ('torch_for_tf', enp.lazy.torch, enp.lazy.tnp),
      ('numpy_for_torch', np, enp.lazy.torch),
  )
  def test_validate_for_model_rejects_wrong_backend(
      self, weights_xnp: enp.NpModule, expected_xnp: enp.NpModule
  ) -> None:
    rig = _make_helper_rig(
        _to_backend_array(_HELPER_WEIGHTS_NUMPY, weights_xnp)
    )
    with self.assertRaisesRegex(TypeError, 'same backend as the model'):
      rig.validate_for_model(
          joint_names=('root', 'spine', 'arm'),
          num_vertices=4,
          xnp=expected_xnp,
      )

  @parameterized.named_parameters(
      ('identity_plain_object', _make_identity_rig(object())),
      ('helper_shaped_stub', _make_helper_rig(_ObjectWithShape((6, 4)))),
      ('helper_wrong_shape_stub', _make_helper_rig(_ObjectWithShape((6, 9)))),
  )
  def test_validate_for_model_rejects_non_array_weights(
      self, rig: gnm_deformation_rig.DeformationRig
  ) -> None:
    with self.assertRaises(TypeError):
      rig.validate_for_model(
          joint_names=('root', 'spine', 'arm'), num_vertices=4, xnp=np
      )

  @parameterized.named_parameters(
      (
          'helper_wrong_vertices',
          _make_helper_rig(np.zeros((6, 3), dtype=np.float32)),
      ),
      (
          'identity_wrong_rows',
          _make_identity_rig(np.zeros((2, 4), dtype=np.float32)),
      ),
      (
          'identity_1d_weights',
          _make_identity_rig(np.zeros((3,), dtype=np.float32)),
      ),
  )
  def test_validate_for_model_rejects_wrong_shape(
      self, rig: gnm_deformation_rig.DeformationRig
  ) -> None:
    with self.assertRaisesRegex(ValueError, 'must have shape'):
      rig.validate_for_model(
          joint_names=('root', 'spine', 'arm'), num_vertices=4, xnp=np
      )

  @parameterized.named_parameters(
      ('unknown_rank', None),
      ('unknown_vertices', (3, None)),
  )
  def test_validate_for_model_rejects_unknown_tensorflow_shape(
      self, shape: tuple[int | None, ...] | None
  ) -> None:
    rig = _make_identity_rig(tf.TensorSpec(shape=shape, dtype=tf.float32))
    with self.assertRaisesRegex(ValueError, 'must have shape'):
      rig.validate_for_model(
          joint_names=('root', 'spine', 'arm'),
          num_vertices=4,
          xnp=enp.lazy.tnp,
      )

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_collapsed_skinning_weights_with_helpers_sums_onto_control_joints(
      self, xnp: enp.NpModule
  ) -> None:
    weights = _to_backend_array(_HELPER_WEIGHTS_NUMPY, xnp)
    rig = _make_helper_rig(weights)

    collapsed = rig.collapsed_skinning_weights()

    self.assertIsNot(collapsed, weights)
    self.assertIs(enp.get_np_module(collapsed), xnp)
    self.assertEqual(collapsed.dtype, weights.dtype)
    self.assertEqual(tuple(collapsed.shape), (3, 4))
    np.testing.assert_allclose(
        np.asarray(collapsed), _EXPECTED_COLLAPSED_NUMPY, rtol=1e-6, atol=1e-6
    )
    np.testing.assert_array_equal(
        np.asarray(rig.skinning_weights), _HELPER_WEIGHTS_NUMPY
    )

    is_jax = enp.lazy.is_jax_xnp(xnp)
    alternate_dtype = xnp.float16 if is_jax else xnp.float64
    alternate_weights = _to_backend_array(
        _HELPER_WEIGHTS_NUMPY, xnp, dtype=alternate_dtype
    )
    alternate_collapsed = _make_helper_rig(
        alternate_weights
    ).collapsed_skinning_weights()
    self.assertIs(enp.get_np_module(alternate_collapsed), xnp)
    self.assertEqual(alternate_collapsed.dtype, alternate_weights.dtype)
    tolerance = 1e-3 if is_jax else 1e-6
    np.testing.assert_allclose(
        np.asarray(alternate_collapsed),
        _EXPECTED_COLLAPSED_NUMPY,
        rtol=tolerance,
        atol=tolerance,
    )

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_collapsed_skinning_weights_without_helpers_returns_stored_object(
      self, xnp: enp.NpModule
  ) -> None:
    weights = _to_backend_array(_EXPECTED_COLLAPSED_NUMPY, xnp)
    rig = gnm_deformation_rig.DeformationRig.identity(
        ('root', 'spine', 'arm'), weights
    )
    self.assertIs(rig.collapsed_skinning_weights(), weights)

  def test_collapsed_skinning_weights_without_helpers_returns_sentinel(
      self,
  ) -> None:
    untouched = _UntouchedWeights()
    rig = gnm_deformation_rig.DeformationRig.identity(
        ('root', 'spine'), untouched
    )
    self.assertIs(rig.collapsed_skinning_weights(), untouched)

  def test_collapsed_skinning_weights_unsupported_backend_raises(self) -> None:
    rig = _make_helper_rig(_ObjectWithShape((6, 4)))
    with self.assertRaisesRegex(TypeError, 'Cannot infer'):
      rig.collapsed_skinning_weights()

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_without_twist_clears_twist_and_preserves_weights(
      self, xnp: enp.NpModule
  ) -> None:
    weights = _to_backend_array(_HELPER_WEIGHTS_NUMPY, xnp)
    rig = _make_helper_rig(weights)

    no_twist = rig.without_twist()

    self.assertIsNot(no_twist, rig)
    self.assertEqual(no_twist.joint_names, rig.joint_names)
    self.assertIs(no_twist.skinning_weights, rig.skinning_weights)
    np.testing.assert_array_equal(
        no_twist.control_joint_indices, rig.control_joint_indices
    )
    self.assertEqual(no_twist.twist_driver_indices.dtype, np.int32)
    self.assertEqual(no_twist.twist_fractions.dtype, np.float32)
    np.testing.assert_array_equal(
        no_twist.twist_driver_indices,
        [gnm_deformation_rig.NO_TWIST_DRIVER] * rig.num_deformation_joints,
    )
    np.testing.assert_array_equal(
        no_twist.twist_fractions,
        np.zeros(rig.num_deformation_joints, dtype=np.float32),
    )
    np.testing.assert_array_equal(
        rig.twist_driver_indices, _HELPER_TWIST_DRIVERS
    )
    np.testing.assert_array_equal(
        rig.twist_fractions, np.array(_HELPER_TWIST_FRACTIONS, dtype=np.float32)
    )

  @parameterized.product(
      source_xnp=_XNP_MODULES,
      target_xnp=_XNP_MODULES,
  )
  def test_to_xnp_converts_weights_to_target_backend_float32(
      self, source_xnp: enp.NpModule, target_xnp: enp.NpModule
  ) -> None:
    is_source_jax = enp.lazy.is_jax_xnp(source_xnp)
    source_dtype = source_xnp.float16 if is_source_jax else source_xnp.float64
    source_weights = _to_backend_array(
        _HELPER_WEIGHTS_NUMPY, source_xnp, dtype=source_dtype
    )
    rig = _make_helper_rig(source_weights)

    converted = rig.to_xnp(target_xnp)

    self.assertIsNot(converted, rig)
    self.assertIs(enp.get_np_module(converted.skinning_weights), target_xnp)
    self.assertEqual(converted.skinning_weights.dtype, target_xnp.float32)
    tolerance = 1e-3 if is_source_jax else 1e-6
    np.testing.assert_allclose(
        np.asarray(converted.skinning_weights),
        _HELPER_WEIGHTS_NUMPY,
        rtol=tolerance,
        atol=tolerance,
    )
    self.assertEqual(converted.joint_names, rig.joint_names)
    np.testing.assert_array_equal(
        converted.control_joint_indices, rig.control_joint_indices
    )
    np.testing.assert_array_equal(
        converted.twist_driver_indices, rig.twist_driver_indices
    )
    np.testing.assert_array_equal(
        converted.twist_fractions, rig.twist_fractions
    )

  def test_to_xnp_numpy_float32_returns_isolated_copy(self) -> None:
    source_weights = _HELPER_WEIGHTS_NUMPY.copy()
    rig = _make_helper_rig(source_weights)

    converted = rig.to_xnp(np)
    converted_weights = converted.skinning_weights

    self.assertIsInstance(converted_weights, np.ndarray)
    self.assertEqual(converted_weights.dtype, np.float32)
    np.testing.assert_array_equal(converted_weights, _HELPER_WEIGHTS_NUMPY)
    self.assertFalse(np.shares_memory(converted_weights, source_weights))
    converted_weights[0, 0] = 99.0
    np.testing.assert_array_equal(source_weights, _HELPER_WEIGHTS_NUMPY)

  @parameterized.product(
      xnp=_XNP_MODULES,
      with_helpers=(False, True),
  )
  def test_deepcopy_creates_distinct_rig_with_equal_fields(
      self, xnp: enp.NpModule, with_helpers: bool
  ) -> None:
    if with_helpers:
      weights = _to_backend_array(_HELPER_WEIGHTS_NUMPY, xnp)
      rig = _make_helper_rig(weights)
    else:
      weights = _to_backend_array(_EXPECTED_COLLAPSED_NUMPY, xnp)
      rig = gnm_deformation_rig.DeformationRig.identity(
          ('root', 'spine', 'arm'), weights
      )

    restored = copy.deepcopy(rig)

    self.assertIsNot(restored, rig)
    self.assertNotEqual(restored, rig)
    self.assertEqual(restored.joint_names, rig.joint_names)
    self.assertIs(enp.get_np_module(restored.skinning_weights), xnp)
    self.assertEqual(restored.skinning_weights.dtype, weights.dtype)
    np.testing.assert_array_equal(
        np.asarray(restored.skinning_weights), np.asarray(weights)
    )
    np.testing.assert_array_equal(
        restored.control_joint_indices, rig.control_joint_indices
    )
    np.testing.assert_array_equal(
        restored.twist_driver_indices, rig.twist_driver_indices
    )
    np.testing.assert_array_equal(restored.twist_fractions, rig.twist_fractions)
    np.testing.assert_allclose(
        np.asarray(restored.collapsed_skinning_weights()),
        np.asarray(rig.collapsed_skinning_weights()),
        rtol=1e-6,
        atol=1e-6,
    )

  def test_key_prefix_has_expected_value(self) -> None:
    self.assertEqual(gnm_deformation_rig.KEY_PREFIX, 'deformation_rig/')

  @parameterized.product(
      xnp=_XNP_MODULES,
      rig_case=(
          (_EXPECTED_COLLAPSED_NUMPY, _make_identity_rig),
          (_HELPER_WEIGHTS_NUMPY, _make_helper_rig),
      ),
  )
  def test_to_flat_dict_returns_copied_prefixed_numpy_arrays(
      self,
      xnp: enp.NpModule,
      rig_case: tuple[
          np.ndarray, Callable[[object], gnm_deformation_rig.DeformationRig]
      ],
  ) -> None:
    expected_weights, make_rig = rig_case
    rig = make_rig(_to_backend_array(expected_weights.copy(), xnp))

    flat = rig.to_flat_dict()

    prefix = gnm_deformation_rig.KEY_PREFIX
    expected_keys = {
        f'{prefix}joint_names',
        f'{prefix}skinning_weights',
        f'{prefix}control_joint_indices',
        f'{prefix}twist_driver_indices',
        f'{prefix}twist_fractions',
    }
    self.assertIsInstance(flat, dict)
    self.assertEqual(set(flat.keys()), expected_keys)

    num_joints = rig.num_deformation_joints
    names_array = flat[f'{prefix}joint_names']
    self.assertEqual(names_array.dtype.kind, 'U')
    self.assertEqual(names_array.shape, (num_joints,))
    self.assertEqual(tuple(str(name) for name in names_array), rig.joint_names)

    weights_array = flat[f'{prefix}skinning_weights']
    self.assertEqual(weights_array.dtype, np.float32)
    self.assertEqual(weights_array.shape, expected_weights.shape)
    np.testing.assert_array_equal(weights_array, expected_weights)

    self.assertEqual(flat[f'{prefix}control_joint_indices'].dtype, np.int32)
    self.assertEqual(
        flat[f'{prefix}control_joint_indices'].shape, (num_joints,)
    )
    np.testing.assert_array_equal(
        flat[f'{prefix}control_joint_indices'], rig.control_joint_indices
    )
    self.assertEqual(flat[f'{prefix}twist_driver_indices'].dtype, np.int32)
    self.assertEqual(flat[f'{prefix}twist_driver_indices'].shape, (num_joints,))
    np.testing.assert_array_equal(
        flat[f'{prefix}twist_driver_indices'], rig.twist_driver_indices
    )
    self.assertEqual(flat[f'{prefix}twist_fractions'].dtype, np.float32)
    self.assertEqual(flat[f'{prefix}twist_fractions'].shape, (num_joints,))
    np.testing.assert_array_equal(
        flat[f'{prefix}twist_fractions'], rig.twist_fractions
    )

    expected_control_joint_indices = rig.control_joint_indices.copy()
    expected_twist_driver_indices = rig.twist_driver_indices.copy()
    expected_twist_fractions = rig.twist_fractions.copy()

    # Mutating the flat dictionary does not affect the rig.
    flat[f'{prefix}skinning_weights'][:] = 99.0
    flat[f'{prefix}control_joint_indices'][:] = 99
    flat[f'{prefix}twist_driver_indices'][:] = 99
    flat[f'{prefix}twist_fractions'][:] = 99.0
    np.testing.assert_array_equal(
        np.asarray(rig.skinning_weights), expected_weights
    )
    np.testing.assert_array_equal(
        rig.control_joint_indices, expected_control_joint_indices
    )
    np.testing.assert_array_equal(
        rig.twist_driver_indices, expected_twist_driver_indices
    )
    np.testing.assert_array_equal(
        rig.twist_fractions, expected_twist_fractions
    )

  @parameterized.product(
      xnp=_XNP_MODULES,
      rig_case=(
          (_EXPECTED_COLLAPSED_NUMPY, _make_identity_rig),
          (_HELPER_WEIGHTS_NUMPY, _make_helper_rig),
      ),
  )
  def test_flat_dict_npz_round_trip_without_pickle_restores_rig(
      self,
      xnp: enp.NpModule,
      rig_case: tuple[
          np.ndarray, Callable[[object], gnm_deformation_rig.DeformationRig]
      ],
  ) -> None:
    expected_weights, make_rig = rig_case
    rig = make_rig(_to_backend_array(expected_weights, xnp))

    buffer = io.BytesIO()
    np.savez(buffer, allow_pickle=False, **rig.to_flat_dict())
    buffer.seek(0)

    with np.load(buffer, allow_pickle=False) as loaded_npz:
      restored = gnm_deformation_rig.DeformationRig.from_flat_dict(
          loaded_npz, xnp=xnp
      )

    self.assertIsInstance(restored.joint_names, tuple)
    self.assertEqual(restored.joint_names, rig.joint_names)
    self.assertEqual(
        [type(name) for name in restored.joint_names],
        [str] * len(restored.joint_names),
    )
    self.assertIs(enp.get_np_module(restored.skinning_weights), xnp)
    self.assertEqual(restored.skinning_weights.dtype, xnp.float32)
    np.testing.assert_array_equal(
        np.asarray(restored.skinning_weights),
        np.asarray(rig.skinning_weights, dtype=np.float32),
    )
    np.testing.assert_array_equal(
        restored.control_joint_indices, rig.control_joint_indices
    )
    np.testing.assert_array_equal(
        restored.twist_driver_indices, rig.twist_driver_indices
    )
    np.testing.assert_array_equal(restored.twist_fractions, rig.twist_fractions)

  def test_empty_identity_rig_npz_round_trip_restores_empty_rig(
      self,
  ) -> None:
    rig = gnm_deformation_rig.DeformationRig.identity(
        (), np.zeros((0, 4), dtype=np.float32)
    )
    buffer = io.BytesIO()
    np.savez(buffer, allow_pickle=False, **rig.to_flat_dict())
    buffer.seek(0)
    with np.load(buffer, allow_pickle=False) as loaded:
      restored = gnm_deformation_rig.DeformationRig.from_flat_dict(loaded)
    self.assertEqual(restored.joint_names, ())
    self.assertEqual(restored.skinning_weights.shape, (0, 4))

  @parameterized.product(
      source_xnp=_XNP_MODULES,
      target_xnp=_XNP_MODULES,
  )
  def test_flat_dict_round_trip_converts_weights_across_backends(
      self, source_xnp: enp.NpModule, target_xnp: enp.NpModule
  ) -> None:
    is_source_jax = enp.lazy.is_jax_xnp(source_xnp)
    source_dtype = source_xnp.float16 if is_source_jax else source_xnp.float64
    rig = _make_helper_rig(
        _to_backend_array(_HELPER_WEIGHTS_NUMPY, source_xnp, dtype=source_dtype)
    )

    restored = gnm_deformation_rig.DeformationRig.from_flat_dict(
        rig.to_flat_dict(), xnp=target_xnp
    )

    self.assertIsNot(restored, rig)
    self.assertEqual(restored.joint_names, rig.joint_names)
    self.assertIs(enp.get_np_module(restored.skinning_weights), target_xnp)
    self.assertEqual(restored.skinning_weights.dtype, target_xnp.float32)
    tolerance = 1e-3 if is_source_jax else 1e-6
    np.testing.assert_allclose(
        np.asarray(restored.skinning_weights),
        _HELPER_WEIGHTS_NUMPY,
        rtol=tolerance,
        atol=tolerance,
    )
    np.testing.assert_array_equal(
        restored.control_joint_indices, rig.control_joint_indices
    )
    np.testing.assert_array_equal(
        restored.twist_driver_indices, rig.twist_driver_indices
    )
    np.testing.assert_array_equal(restored.twist_fractions, rig.twist_fractions)

  def test_from_flat_dict_ignores_unrelated_keys_and_defaults_to_numpy(
      self,
  ) -> None:
    flat = _make_helper_rig(_HELPER_WEIGHTS_NUMPY).to_flat_dict()
    model_dict: dict[str, object] = {
        'joint_names': ['root', 'spine', 'arm'],
        'deformation_rig_without_slash': np.array([1, 2, 3]),
        **flat,
    }
    restored = gnm_deformation_rig.DeformationRig.from_flat_dict(model_dict)

    self.assertEqual(restored.joint_names, _HELPER_JOINT_NAMES)
    self.assertEqual(
        [type(name) for name in restored.joint_names],
        [str] * len(restored.joint_names),
    )
    self.assertIs(enp.get_np_module(restored.skinning_weights), np)
    self.assertEqual(restored.skinning_weights.dtype, np.float32)
    flat[f'{gnm_deformation_rig.KEY_PREFIX}skinning_weights'][:] = -5.0
    np.testing.assert_array_equal(
        restored.skinning_weights, _HELPER_WEIGHTS_NUMPY
    )

  @parameterized.named_parameters(
      ('missing_joint_names', 'joint_names'),
      ('missing_skinning_weights', 'skinning_weights'),
      ('missing_control_joint_indices', 'control_joint_indices'),
      ('missing_twist_driver_indices', 'twist_driver_indices'),
      ('missing_twist_fractions', 'twist_fractions'),
  )
  def test_from_flat_dict_missing_key_raises(self, missing_field: str) -> None:
    flat = _make_helper_rig(_HELPER_WEIGHTS_NUMPY).to_flat_dict()
    missing_key = f'{gnm_deformation_rig.KEY_PREFIX}{missing_field}'
    del flat[missing_key]

    with self.assertRaisesRegex(KeyError, missing_key):
      gnm_deformation_rig.DeformationRig.from_flat_dict(flat)

  def test_from_flat_dict_empty_mapping_names_all_missing_keys(self) -> None:
    with self.assertRaisesRegex(KeyError, 'Missing') as context:
      gnm_deformation_rig.DeformationRig.from_flat_dict({})
    message = str(context.exception)
    prefix = gnm_deformation_rig.KEY_PREFIX
    for field_name in (
        'joint_names',
        'skinning_weights',
        'control_joint_indices',
        'twist_driver_indices',
        'twist_fractions',
    ):
      self.assertIn(f'{prefix}{field_name}', message)

  def test_from_flat_dict_unknown_prefixed_key_raises(self) -> None:
    extra_key = f'{gnm_deformation_rig.KEY_PREFIX}unexpected_field'
    full_with_extra = _make_helper_rig(_HELPER_WEIGHTS_NUMPY).to_flat_dict()
    full_with_extra[extra_key] = np.array([1], dtype=np.int32)

    with self.assertRaisesRegex(ValueError, extra_key):
      gnm_deformation_rig.DeformationRig.from_flat_dict(full_with_extra)
    with self.assertRaisesRegex(ValueError, extra_key):
      gnm_deformation_rig.DeformationRig.from_flat_dict(
          {extra_key: np.array([1])}
      )

  @parameterized.named_parameters(
      ('joint_names_2d', 'joint_names', np.array([['a', 'b']], dtype=np.str_)),
      ('joint_names_0d', 'joint_names', np.array('a', dtype=np.str_)),
      ('joint_names_bare_str', 'joint_names', 'abcdef'),
      ('joint_names_non_iterable', 'joint_names', 123),
      ('joint_names_0d_tensor', 'joint_names', torch.tensor(0)),
      ('joint_names_non_str', 'joint_names', np.arange(6, dtype=np.int32)),
      ('skinning_weights_none', 'skinning_weights', None),
      ('skinning_weights_overflow', 'skinning_weights', [[10**400, 0.0]]),
      (
          'skinning_weights_wrong_rows',
          'skinning_weights',
          np.ones((5, 4), dtype=np.float32),
      ),
      (
          'control_out_of_order',
          'control_joint_indices',
          np.array([0, 2, 1, 1, 1, 2], dtype=np.int32),
      ),
  )
  def test_from_flat_dict_invalid_field_raises(
      self, override_field: str, override_value: object
  ) -> None:
    flat: dict[str, object] = {
        **_make_helper_rig(_HELPER_WEIGHTS_NUMPY).to_flat_dict()
    }
    flat[f'{gnm_deformation_rig.KEY_PREFIX}{override_field}'] = override_value

    with self.assertRaisesRegex(ValueError, override_field):
      gnm_deformation_rig.DeformationRig.from_flat_dict(flat)

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_weights_without_helpers_accepts_mismatched_rows(
      self, xnp: enp.NpModule
  ) -> None:
    weights = _to_backend_array(np.zeros((5, 1), dtype=np.float32), xnp)
    direct = gnm_deformation_rig.DeformationRig(
        joint_names=('root', 'child'),
        skinning_weights=weights,
        control_joint_indices=[0, 1],
        twist_driver_indices=[-1, -1],
        twist_fractions=[0.0, 0.0],
    )
    identity = gnm_deformation_rig.DeformationRig.identity(
        joint_names=['root', 'child'], skinning_weights=weights
    )
    self.assertIs(direct.skinning_weights, weights)
    self.assertIs(identity.skinning_weights, weights)

  def test_weights_without_helpers_keeps_float64(self) -> None:
    float64_weights = np.ones((7, 2), dtype=np.float64)
    rig_float64 = gnm_deformation_rig.DeformationRig.identity(
        joint_names=('root', 'spine', 'arm'),
        skinning_weights=float64_weights,
    )
    self.assertIs(rig_float64.skinning_weights, float64_weights)
    self.assertEqual(rig_float64.skinning_weights.dtype, np.float64)

  def test_without_twist_without_helpers_preserves_weights_object(self) -> None:
    untouched = _UntouchedWeights()
    rig = gnm_deformation_rig.DeformationRig(
        joint_names=('root', 'spine'),
        skinning_weights=untouched,
        control_joint_indices=[0, 1],
        twist_driver_indices=[-1, 0],
        twist_fractions=[0.0, 0.5],
    )
    self.assertIs(rig.without_twist().skinning_weights, untouched)

  @parameterized.product(
      xnp=_XNP_MODULES,
      shape_and_dtype=(
          ((6, 0), 'float32'),
          ((6, 1), 'float32'),
          ((6, 9), 'float16'),
          ((6,), 'float32'),
          ((6, 2, 3), 'float32'),
      ),
  )
  def test_weights_with_helpers_stored_as_given_for_any_shape_and_dtype(
      self,
      xnp: enp.NpModule,
      shape_and_dtype: tuple[tuple[int, ...], str],
  ) -> None:
    shape, dtype_name = shape_and_dtype
    weights = _to_backend_array(
        np.zeros(shape, dtype=np.dtype(dtype_name)), xnp
    )
    rig = _make_helper_rig(weights)
    self.assertIs(rig.skinning_weights, weights)
    self.assertIs(rig.without_twist().skinning_weights, weights)

  # JAX downcasts float64 arrays to float32 unless x64 mode is enabled.
  @parameterized.named_parameters(
      ('numpy', np),
      ('tensorflow', enp.lazy.tnp),
      ('pytorch', enp.lazy.torch),
  )
  def test_weights_with_helpers_stored_as_given_float64(
      self, xnp: enp.NpModule
  ) -> None:
    weights = _to_backend_array(np.zeros((6, 4), dtype=np.float64), xnp)
    rig = _make_helper_rig(weights)
    self.assertIs(rig.skinning_weights, weights)
    self.assertIs(rig.without_twist().skinning_weights, weights)

  @parameterized.product(
      xnp=_XNP_MODULES,
      bad_shape=((5, 4), (7, 4), (0, 4), ()),
  )
  def test_weights_with_helpers_invalid_shape_raises_across_backends(
      self, xnp: enp.NpModule, bad_shape: tuple[int, ...]
  ) -> None:
    with self.assertRaisesRegex(ValueError, 'skinning_weights'):
      _make_helper_rig(
          _to_backend_array(np.zeros(bad_shape, dtype=np.float32), xnp)
      )

  @parameterized.named_parameters(
      ('control_gap', [0, 1, 3, 2]),
      ('control_joint_after_helper', [0, 1, 0, 3]),
  )
  def test_control_joint_indices_four_joint_invalid_order_raises(
      self, control_joint_indices: Sequence[int]
  ) -> None:
    with self.assertRaisesRegex(ValueError, 'control_joint_indices'):
      gnm_deformation_rig.DeformationRig(
          joint_names=('a', 'b', 'h', 'c'),
          skinning_weights=np.ones((4, 2), dtype=np.float32),
          control_joint_indices=control_joint_indices,
          twist_driver_indices=[-1, -1, -1, -1],
          twist_fractions=[0.0, 0.0, 0.0, 0.0],
      )

  def test_jax_jit_and_grad_match_eager_and_expected_gradient(self) -> None:
    weights = jnp.asarray(_HELPER_WEIGHTS_NUMPY)
    coefficients = jnp.asarray(_LOSS_COEFFICIENTS_NUMPY)
    eager_collapsed = _make_helper_rig(weights).collapsed_skinning_weights()

    jitted_collapsed = jax.jit(
        lambda traced: _make_helper_rig(traced).collapsed_skinning_weights()
    )(weights)
    self.assertIs(enp.get_np_module(jitted_collapsed), jnp)
    self.assertEqual(jitted_collapsed.dtype, weights.dtype)
    np.testing.assert_allclose(
        np.asarray(jitted_collapsed),
        np.asarray(eager_collapsed),
        rtol=1e-6,
        atol=1e-6,
    )

    gradient = jax.jit(
        jax.grad(
            lambda traced: jnp.sum(
                coefficients
                * _make_helper_rig(traced).collapsed_skinning_weights()
            )
        )
    )(weights)
    np.testing.assert_allclose(
        np.asarray(gradient), _EXPECTED_GRADIENT_NUMPY, rtol=1e-6, atol=1e-6
    )

    jitted_identity = jax.jit(
        lambda traced: _make_identity_rig(traced).collapsed_skinning_weights()
    )(jnp.asarray(_EXPECTED_COLLAPSED_NUMPY))
    np.testing.assert_array_equal(
        np.asarray(jitted_identity), _EXPECTED_COLLAPSED_NUMPY
    )

  @parameterized.named_parameters(('graph', False), ('xla_jit_compile', True))
  def test_tensorflow_tf_function_matches_eager_and_gradient_without_warnings(
      self, jit_compile: bool
  ) -> None:
    weights = tf.constant(_HELPER_WEIGHTS_NUMPY, dtype=tf.float32)
    coefficients = tf.constant(_LOSS_COEFFICIENTS_NUMPY, dtype=tf.float32)
    eager_collapsed = _make_helper_rig(weights).collapsed_skinning_weights()

    @tf.function(jit_compile=jit_compile)
    def collapse_and_gradient(traced_weights):
      with tf.GradientTape() as tape:
        tape.watch(traced_weights)
        collapsed = _make_helper_rig(
            traced_weights
        ).collapsed_skinning_weights()
        loss = tf.reduce_sum(coefficients * collapsed)
      return collapsed, tape.gradient(loss, traced_weights)

    @tf.function(jit_compile=jit_compile)
    def collapse_identity(traced_weights):
      return _make_identity_rig(traced_weights).collapsed_skinning_weights()

    with self.assertNoLogs(level='WARNING'):
      graph_collapsed, gradient = collapse_and_gradient(weights)
      identity_output = collapse_identity(
          tf.constant(_EXPECTED_COLLAPSED_NUMPY, dtype=tf.float32)
      )

    self.assertIs(enp.get_np_module(graph_collapsed), enp.lazy.tnp)
    self.assertEqual(graph_collapsed.dtype, weights.dtype)
    np.testing.assert_allclose(
        graph_collapsed.numpy(), eager_collapsed.numpy(), rtol=1e-6, atol=1e-6
    )
    self.assertIsNotNone(gradient)
    np.testing.assert_allclose(
        gradient.numpy(), _EXPECTED_GRADIENT_NUMPY, rtol=1e-6, atol=1e-6
    )
    np.testing.assert_array_equal(
        identity_output.numpy(), _EXPECTED_COLLAPSED_NUMPY
    )

  @parameterized.named_parameters(('graph', False), ('xla_jit_compile', True))
  def test_tensorflow_tf_function_open_row_count_collapses_without_warnings(
      self, jit_compile: bool
  ) -> None:
    weights = tf.constant(_HELPER_WEIGHTS_NUMPY, dtype=tf.float32)

    @tf.function(
        jit_compile=jit_compile,
        input_signature=[tf.TensorSpec([None, 4], tf.float32)],
    )
    def collapse_open_rows(traced_weights):
      return _make_helper_rig(traced_weights).collapsed_skinning_weights()

    with self.assertNoLogs(level='WARNING'):
      collapsed = collapse_open_rows(weights)

    self.assertEqual(collapsed.dtype, tf.float32)
    np.testing.assert_allclose(
        collapsed.numpy(), _EXPECTED_COLLAPSED_NUMPY, rtol=1e-6, atol=1e-6
    )

  def test_tensorflow_tf_function_unknown_rank_collapses_without_warnings(
      self,
  ) -> None:
    weights = tf.constant(_HELPER_WEIGHTS_NUMPY, dtype=tf.float32)

    @tf.function(input_signature=[tf.TensorSpec(None, tf.float32)])
    def collapse_unknown_rank(traced_weights):
      return _make_helper_rig(traced_weights).collapsed_skinning_weights()

    with self.assertNoLogs(level='WARNING'):
      collapsed = collapse_unknown_rank(weights)

    np.testing.assert_allclose(
        collapsed.numpy(), _EXPECTED_COLLAPSED_NUMPY, rtol=1e-6, atol=1e-6
    )

  def test_to_flat_dict_unaffected_when_rig_weights_mutate_later(self) -> None:
    mutable_numpy = _HELPER_WEIGHTS_NUMPY.copy()
    numpy_flat = _make_helper_rig(mutable_numpy).to_flat_dict()
    mutable_numpy[:] = -1.0
    np.testing.assert_array_equal(
        numpy_flat[f'{gnm_deformation_rig.KEY_PREFIX}skinning_weights'],
        _HELPER_WEIGHTS_NUMPY,
    )

    mutable_tf = tf.Variable(_HELPER_WEIGHTS_NUMPY)
    tf_flat = _make_helper_rig(mutable_tf).to_flat_dict()
    mutable_tf.assign(tf.zeros_like(mutable_tf))
    np.testing.assert_array_equal(
        tf_flat[f'{gnm_deformation_rig.KEY_PREFIX}skinning_weights'],
        _HELPER_WEIGHTS_NUMPY,
    )

  @parameterized.named_parameters(
      ('leaf', _make_leaf_torch_weights, 1.0, True),
      ('non_leaf', _make_non_leaf_torch_weights, 2.0, False),
  )
  def test_pytorch_collapsed_skinning_weights_matches_expected_gradients(
      self,
      make_weights: Callable[[], torch.Tensor],
      scale: float,
      expect_is_leaf: bool,
  ) -> None:
    coefficients = torch.tensor(_LOSS_COEFFICIENTS_NUMPY, dtype=torch.float32)
    weights = make_weights()
    self.assertEqual(weights.is_leaf, expect_is_leaf)
    rig = _make_helper_rig(weights)
    collapsed = rig.collapsed_skinning_weights()

    self.assertIsNot(collapsed, weights)
    self.assertIs(enp.get_np_module(collapsed), torch)
    self.assertEqual(collapsed.dtype, torch.float32)
    self.assertEqual(collapsed.device, weights.device)
    self.assertTrue(collapsed.requires_grad)
    np.testing.assert_allclose(
        collapsed.detach().numpy(),
        scale * _EXPECTED_COLLAPSED_NUMPY,
        rtol=1e-6,
        atol=1e-6,
    )

    (coefficients * collapsed).sum().backward()
    self.assertIsNotNone(weights.grad)
    np.testing.assert_allclose(
        weights.grad.detach().numpy(),
        _EXPECTED_GRADIENT_NUMPY,
        rtol=1e-6,
        atol=1e-6,
    )
    self.assertIs(rig.skinning_weights, weights)
    self.assertTrue(weights.requires_grad)
    np.testing.assert_array_equal(
        weights.detach().numpy(), scale * _HELPER_WEIGHTS_NUMPY
    )

  def test_pytorch_collapsed_skinning_weights_non_leaf_propagates_to_base(
      self,
  ) -> None:
    coefficients = torch.tensor(_LOSS_COEFFICIENTS_NUMPY, dtype=torch.float32)
    base_weights = _make_leaf_torch_weights()
    non_leaf_weights = base_weights * 2.0
    collapsed = _make_helper_rig(non_leaf_weights).collapsed_skinning_weights()

    (coefficients * collapsed).sum().backward()
    self.assertIsNotNone(base_weights.grad)
    np.testing.assert_allclose(
        base_weights.grad.detach().numpy(),
        2.0 * _EXPECTED_GRADIENT_NUMPY,
        rtol=1e-6,
        atol=1e-6,
    )

  @parameterized.named_parameters(*_TORCH_GRAD_WEIGHT_CASES)
  def test_pytorch_to_flat_dict_returns_isolated_copy_keeping_requires_grad(
      self,
      make_weights: Callable[[], torch.Tensor],
      expected_numpy: np.ndarray,
      expect_grad_fn: bool,
  ) -> None:
    weights = make_weights()
    rig = _make_helper_rig(weights)
    flat_weights = rig.to_flat_dict()[
        f'{gnm_deformation_rig.KEY_PREFIX}skinning_weights'
    ]
    self.assertIsInstance(flat_weights, np.ndarray)
    self.assertEqual(flat_weights.dtype, np.float32)
    self.assertTrue(flat_weights.flags.owndata)
    self.assertIsNone(flat_weights.base)
    np.testing.assert_array_equal(flat_weights, expected_numpy)

    flat_weights[:] = -99.0
    self.assertIs(rig.skinning_weights, weights)
    self.assertTrue(weights.requires_grad)
    self.assertEqual(weights.grad_fn is not None, expect_grad_fn)
    np.testing.assert_array_equal(weights.detach().numpy(), expected_numpy)

  @parameterized.product(
      target_xnp=_XNP_MODULES,
      weight_case=(
          (_make_leaf_torch_weights, _HELPER_WEIGHTS_NUMPY, False),
          (_make_non_leaf_torch_weights, 2.0 * _HELPER_WEIGHTS_NUMPY, True),
      ),
  )
  def test_pytorch_to_xnp_converts_weights_without_altering_source_grad(
      self,
      target_xnp: enp.NpModule,
      weight_case: tuple[Callable[[], torch.Tensor], np.ndarray, bool],
  ) -> None:
    make_weights, expected_numpy, expect_grad_fn = weight_case
    source_weights = make_weights()
    rig = _make_helper_rig(source_weights)
    converted = rig.to_xnp(target_xnp)

    self.assertIsNot(converted, rig)
    self.assertIs(enp.get_np_module(converted.skinning_weights), target_xnp)
    self.assertEqual(converted.skinning_weights.dtype, target_xnp.float32)
    np.testing.assert_allclose(
        np.asarray(converted.skinning_weights),
        expected_numpy,
        rtol=1e-6,
        atol=1e-6,
    )
    self.assertIs(rig.skinning_weights, source_weights)
    self.assertTrue(source_weights.requires_grad)
    self.assertEqual(source_weights.grad_fn is not None, expect_grad_fn)
    np.testing.assert_array_equal(
        source_weights.detach().numpy(), expected_numpy
    )

  @parameterized.named_parameters(
      ('leaf', _make_leaf_torch_weights, _HELPER_WEIGHTS_NUMPY),
      ('non_leaf', _make_non_leaf_torch_weights, 2.0 * _HELPER_WEIGHTS_NUMPY),
  )
  def test_pytorch_to_xnp_to_pytorch_detaches_on_cpu(
      self,
      make_weights: Callable[[], torch.Tensor],
      expected_numpy: np.ndarray,
  ) -> None:
    source_weights = make_weights()
    converted = _make_helper_rig(source_weights).to_xnp(torch)

    self.assertIsInstance(converted.skinning_weights, torch.Tensor)
    self.assertEqual(converted.skinning_weights.device.type, 'cpu')
    self.assertFalse(converted.skinning_weights.requires_grad)
    self.assertIsNone(converted.skinning_weights.grad_fn)
    np.testing.assert_allclose(
        converted.skinning_weights.numpy(), expected_numpy, rtol=1e-6, atol=1e-6
    )

  @parameterized.named_parameters(
      ('numpy_to_pytorch', np, enp.lazy.torch),
      ('pytorch_to_numpy', enp.lazy.torch, np),
      ('pytorch_to_pytorch', enp.lazy.torch, enp.lazy.torch),
  )
  def test_pytorch_to_xnp_shares_no_memory(
      self, source_xnp: enp.NpModule, target_xnp: enp.NpModule
  ) -> None:
    source = _to_backend_array(_HELPER_WEIGHTS_NUMPY.copy(), source_xnp)
    rig = _make_helper_rig(source)
    converted = rig.to_xnp(target_xnp)

    self.assertIsNot(converted.skinning_weights, source)
    converted.skinning_weights[0, 0] = 99.0
    np.testing.assert_array_equal(
        gnm_common.to_numpy(source), _HELPER_WEIGHTS_NUMPY
    )

    converted_second = rig.to_xnp(target_xnp)
    source[0, 1] = -99.0
    np.testing.assert_array_equal(
        gnm_common.to_numpy(converted_second.skinning_weights),
        _HELPER_WEIGHTS_NUMPY,
    )

  def test_pytorch_to_xnp_from_jax_raises_no_warning(self) -> None:
    rig = _make_helper_rig(jnp.asarray(_HELPER_WEIGHTS_NUMPY))
    with warnings.catch_warnings(record=True) as caught_warnings:
      warnings.simplefilter('always')
      converted = rig.to_xnp(torch)

    self.assertEmpty(caught_warnings)
    self.assertIsInstance(converted.skinning_weights, torch.Tensor)
    self.assertEqual(converted.skinning_weights.dtype, torch.float32)
    self.assertEqual(converted.skinning_weights.device.type, 'cpu')
    self.assertFalse(converted.skinning_weights.requires_grad)
    np.testing.assert_array_equal(
        converted.skinning_weights.numpy(), _HELPER_WEIGHTS_NUMPY
    )

  def test_pytorch_cuda_preserves_device_for_collapse_and_detaches_on_export(
      self,
  ) -> None:
    if not torch.cuda.is_available():
      self.skipTest('CUDA is not available.')

    weights = torch.tensor(
        _HELPER_WEIGHTS_NUMPY,
        dtype=torch.float32,
        device='cuda',
        requires_grad=True,
    )
    rig = _make_helper_rig(weights)

    collapsed = rig.collapsed_skinning_weights()
    self.assertEqual(collapsed.device, weights.device)
    self.assertEqual(collapsed.dtype, torch.float32)
    np.testing.assert_allclose(
        collapsed.detach().cpu().numpy(),
        _EXPECTED_COLLAPSED_NUMPY,
        rtol=1e-6,
        atol=1e-6,
    )

    coefficients = torch.tensor(
        _LOSS_COEFFICIENTS_NUMPY, dtype=torch.float32, device='cuda'
    )
    (coefficients * collapsed).sum().backward()
    self.assertIsNotNone(weights.grad)
    self.assertEqual(weights.grad.device, weights.device)
    np.testing.assert_allclose(
        weights.grad.detach().cpu().numpy(),
        _EXPECTED_GRADIENT_NUMPY,
        rtol=1e-6,
        atol=1e-6,
    )

    flat_weights = rig.to_flat_dict()[
        f'{gnm_deformation_rig.KEY_PREFIX}skinning_weights'
    ]
    np.testing.assert_array_equal(flat_weights, _HELPER_WEIGHTS_NUMPY)

    numpy_rig = rig.to_xnp(np)
    np.testing.assert_array_equal(
        numpy_rig.skinning_weights, _HELPER_WEIGHTS_NUMPY
    )

    cpu_torch_rig = rig.to_xnp(torch)
    self.assertEqual(cpu_torch_rig.skinning_weights.device.type, 'cpu')
    self.assertFalse(cpu_torch_rig.skinning_weights.requires_grad)
    np.testing.assert_array_equal(
        cpu_torch_rig.skinning_weights.numpy(), _HELPER_WEIGHTS_NUMPY
    )
    self.assertEqual(weights.device.type, 'cuda')
    self.assertTrue(weights.requires_grad)


_Z_AXIS = np.array([0.0, 0.0, 1.0], dtype=np.float32)


def _unit_vector(components: Sequence[float]) -> np.ndarray:
  vector = np.array(components, dtype=np.float32)
  return vector / np.linalg.norm(vector)


def _compose_twist_then_swing(
    twist_axis: np.ndarray,
    twist_angle: float,
    swing_vector: np.ndarray,
) -> np.ndarray:
  """Returns the axis-angle vector for `twist` followed by `swing`."""
  twist_matrix = gnm_common.axis_angle_to_rotation_matrix(
      (twist_angle * twist_axis).astype(np.float32)
  )
  swing_matrix = gnm_common.axis_angle_to_rotation_matrix(
      swing_vector.astype(np.float32)
  )
  return gnm_common.rotation_matrix_to_axis_angles(swing_matrix @ twist_matrix)


def _compose_unwrapped_twist_then_swing(
    twist_axis: np.ndarray,
    twist_angle: float,
    swing_vector: np.ndarray,
) -> np.ndarray:
  """Returns an unwrapped axis-angle vector for `twist` followed by `swing`."""
  twist_half_angle = 0.5 * twist_angle
  twist_real = float(np.cos(twist_half_angle))
  twist_imaginary = float(np.sin(twist_half_angle)) * twist_axis.astype(
      np.float64
  )

  swing_float64 = swing_vector.astype(np.float64)
  swing_norm = float(np.linalg.norm(swing_float64))
  if swing_norm > 0.0:
    swing_half_angle = 0.5 * swing_norm
    swing_real = float(np.cos(swing_half_angle))
    swing_imaginary = (
        float(np.sin(swing_half_angle)) / swing_norm
    ) * swing_float64
  else:
    swing_real = 1.0
    swing_imaginary = np.zeros(3, dtype=np.float64)

  real = swing_real * twist_real - float(
      np.dot(swing_imaginary, twist_imaginary)
  )
  imaginary = (
      swing_real * twist_imaginary
      + twist_real * swing_imaginary
      + np.cross(swing_imaginary, twist_imaginary)
  )
  imaginary_norm = float(np.linalg.norm(imaginary))
  if imaginary_norm == 0.0:
    return np.zeros(3, dtype=np.float32)
  angle = 2.0 * float(np.arctan2(imaginary_norm, real))
  return ((angle / imaginary_norm) * imaginary).astype(np.float32)


_TWIST_GRADIENT_DIAGONAL_AXIS = _unit_vector([1.0, 2.0, -2.0])
_TWIST_GRADIENT_AXES_NUMPY = np.stack(
    [
        _Z_AXIS,
        _TWIST_GRADIENT_DIAGONAL_AXIS,
        _unit_vector([-1.0, 1.0, 1.0]),
    ],
    axis=0,
).astype(np.float32)


def _central_finite_difference_twist_gradient(
    rotation: np.ndarray,
    axis: np.ndarray,
    step: float = 1e-5,
) -> np.ndarray:
  """Approximates d(twist_angles)/d(rotation) in float64."""
  rotation_float64 = np.asarray(rotation, dtype=np.float64)
  axis_float64 = np.asarray(axis, dtype=np.float64)
  gradient = np.zeros(3, dtype=np.float64)
  for component in range(3):
    offset = np.zeros(3, dtype=np.float64)
    offset[component] = step
    plus = float(
        gnm_deformation_rig.twist_angles(
            rotation_float64 + offset, axis_float64
        )
    )
    minus = float(
        gnm_deformation_rig.twist_angles(
            rotation_float64 - offset, axis_float64
        )
    )
    gradient[component] = (plus - minus) / (2.0 * step)
  return gradient


class TwistAnglesTest(parameterized.TestCase):
  """Tests for twist_angles."""

  @parameterized.product(
      xnp=_XNP_MODULES,
      case=(
          ([0.0, 0.0, 0.0], 0.0),
          ([0.0, 0.0, 0.4], 0.4),
          ([0.0, 0.0, -0.4], -0.4),
          ([0.7, -0.3, 0.0], 0.0),
          ([0.0, 0.0, np.pi], np.pi),
          ([0.0, 0.0, -np.pi], -np.pi),
          ([0.0, 0.0, 1.5 * np.pi], 1.5 * np.pi),
          ([0.0, 0.0, -1.5 * np.pi], -1.5 * np.pi),
          ([0.0, 0.0, 2.5 * np.pi], -1.5 * np.pi),
          ([0.0, 0.0, -2.5 * np.pi], 1.5 * np.pi),
          ([0.0, 0.0, 1e-4], 1e-4),
          ([0.0, 0.0, -1e-7], -1e-7),
      ),
  )
  def test_extracts_twist_angles_for_z_axis_rotations(
      self,
      xnp: enp.NpModule,
      case: tuple[Sequence[float], float],
  ) -> None:
    rotation, expected = case
    rotations = _to_backend_array(np.array(rotation, dtype=np.float32), xnp)
    axes = _to_backend_array(_Z_AXIS, xnp)

    angle = gnm_deformation_rig.twist_angles(rotations, axes)

    self.assertIs(enp.get_np_module(angle), xnp)
    self.assertEqual(angle.dtype, rotations.dtype)
    self.assertEqual(tuple(angle.shape), ())
    np.testing.assert_allclose(
        np.asarray(angle), expected, rtol=1e-5, atol=1e-12
    )

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_extracts_pure_twists_and_zeros_swings_for_non_z_axes(
      self, xnp: enp.NpModule
  ) -> None:
    axis_x = _unit_vector([1.0, 0.0, 0.0])
    axis_y = _unit_vector([0.0, 1.0, 0.0])
    axis_diagonal = _unit_vector([1.0, 2.0, -2.0])
    orthogonal_to_diagonal = _unit_vector([2.0, -1.0, 0.0])

    rotations_numpy = np.stack(
        [
            0.65 * axis_x,
            -1.2 * axis_y,
            0.85 * axis_diagonal,
            (1.4 * np.pi) * axis_diagonal,
            0.9 * orthogonal_to_diagonal,
            np.zeros(3, dtype=np.float32),
        ],
        axis=0,
    ).astype(np.float32)
    axes_numpy = np.stack(
        [
            axis_x,
            axis_y,
            axis_diagonal,
            axis_diagonal,
            axis_diagonal,
            axis_diagonal,
        ],
        axis=0,
    ).astype(np.float32)
    expected = np.array(
        [0.65, -1.2, 0.85, 1.4 * np.pi, 0.0, 0.0], dtype=np.float32
    )

    angles = gnm_deformation_rig.twist_angles(
        _to_backend_array(rotations_numpy, xnp),
        _to_backend_array(axes_numpy, xnp),
    )

    self.assertIs(enp.get_np_module(angles), xnp)
    self.assertEqual(tuple(angles.shape), (6,))
    np.testing.assert_allclose(np.asarray(angles), expected, atol=1e-5)

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_recovers_twist_from_twist_followed_by_swing(
      self, xnp: enp.NpModule
  ) -> None:
    axis_diagonal = _unit_vector([1.0, 2.0, -2.0])
    orthogonal_swing = 0.8 * _unit_vector([2.0, -1.0, 0.0])
    rotations_numpy = np.stack(
        [
            _compose_twist_then_swing(
                _Z_AXIS, 0.4, np.array([0.7, -0.3, 0.0], dtype=np.float32)
            ),
            _compose_twist_then_swing(axis_diagonal, -0.6, orthogonal_swing),
        ],
        axis=0,
    )
    axes_numpy = np.stack([_Z_AXIS, axis_diagonal], axis=0)

    angles = gnm_deformation_rig.twist_angles(
        _to_backend_array(rotations_numpy, xnp),
        _to_backend_array(axes_numpy, xnp),
    )

    self.assertIs(enp.get_np_module(angles), xnp)
    self.assertEqual(angles.dtype, xnp.float32)
    np.testing.assert_allclose(np.asarray(angles), [0.4, -0.6], atol=1e-5)

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_near_zero_and_taylor_boundary_continuity(
      self, xnp: enp.NpModule
  ) -> None:
    magnitudes = np.array(
        [0.0, 1e-7, 1e-5, 1e-3, 0.006, 0.0063245, 0.0063246, 0.007, 0.02],
        dtype=np.float32,
    )
    axis = _unit_vector([1.0, -2.0, 2.0])
    rotations = _to_backend_array(magnitudes[:, None] * axis[None, :], xnp)

    angles = gnm_deformation_rig.twist_angles(
        rotations, _to_backend_array(axis, xnp)
    )

    self.assertEqual(angles.dtype, rotations.dtype)
    np.testing.assert_allclose(
        np.asarray(angles), magnitudes, rtol=1e-5, atol=1e-12
    )

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_continuity_across_half_turn(self, xnp: enp.NpModule) -> None:
    expected = np.array(
        [
            -1.3 * np.pi,
            -1.05 * np.pi,
            -np.pi,
            -0.95 * np.pi,
            0.95 * np.pi,
            np.pi,
            1.05 * np.pi,
            1.3 * np.pi,
        ],
        dtype=np.float32,
    )
    swing_vector = np.array([0.8, -0.4, 0.0], dtype=np.float32)
    rotations_numpy = np.stack(
        [
            _compose_unwrapped_twist_then_swing(
                _Z_AXIS, float(twist_angle), swing_vector
            )
            for twist_angle in expected
        ],
        axis=0,
    )

    angles = gnm_deformation_rig.twist_angles(
        _to_backend_array(rotations_numpy, xnp),
        _to_backend_array(_Z_AXIS, xnp),
    )

    self.assertEqual(angles.dtype, xnp.float32)
    np.testing.assert_allclose(np.asarray(angles), expected, atol=1e-5)

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_broadcasts_axes_and_rotations(self, xnp: enp.NpModule) -> None:
    axis_a = _unit_vector([0.0, 0.0, 1.0])
    axis_b = _unit_vector([1.0, 0.0, 0.0])
    axis_c = _unit_vector([1.0, 2.0, -2.0])
    axes_per_joint = np.stack([axis_a, axis_b, axis_c], axis=0).astype(
        np.float32
    )
    axes_backend = _to_backend_array(axes_per_joint, xnp)

    rotations_batched = np.array(
        [
            [0.4 * axis_a, 0.2 * axis_b, -0.7 * axis_c],
            [-0.1 * axis_a, 0.5 * axis_b, 1.5 * np.pi * axis_c],
        ],
        dtype=np.float32,
    )
    angles_batched = gnm_deformation_rig.twist_angles(
        _to_backend_array(rotations_batched, xnp), axes_backend
    )
    self.assertEqual(tuple(angles_batched.shape), (2, 3))
    np.testing.assert_allclose(
        np.asarray(angles_batched),
        [[0.4, 0.2, -0.7], [-0.1, 0.5, 1.5 * np.pi]],
        atol=1e-5,
    )

    angles_single_axis = gnm_deformation_rig.twist_angles(
        _to_backend_array(
            np.array(
                [
                    [[0.0, 0.0, 0.3], [0.0, 0.0, -0.5], [0.4, -0.2, 0.0]],
                    [[0.0, 0.0, 0.0], [0.0, 0.0, 1.2], [0.0, 0.0, 1.5 * np.pi]],
                ],
                dtype=np.float32,
            ),
            xnp,
        ),
        _to_backend_array(_Z_AXIS, xnp),
    )
    self.assertEqual(tuple(angles_single_axis.shape), (2, 3))
    np.testing.assert_allclose(
        np.asarray(angles_single_axis),
        [[0.3, -0.5, 0.0], [0.0, 1.2, 1.5 * np.pi]],
        atol=1e-5,
    )

    angles_single_rotation = gnm_deformation_rig.twist_angles(
        _to_backend_array(0.6 * axis_a, xnp), axes_backend
    )
    self.assertEqual(tuple(angles_single_rotation.shape), (3,))
    expected_single = [
        float(gnm_deformation_rig.twist_angles(0.6 * axis_a, axis))
        for axis in (axis_a, axis_b, axis_c)
    ]
    np.testing.assert_allclose(
        np.asarray(angles_single_rotation), expected_single, atol=1e-6
    )

    angles_empty = gnm_deformation_rig.twist_angles(
        _to_backend_array(np.zeros((0, 3, 3), dtype=np.float32), xnp),
        axes_backend,
    )
    self.assertEqual(tuple(angles_empty.shape), (0, 3))

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_recovers_twist_followed_by_swing_across_axes_and_angles(
      self, xnp: enp.NpModule
  ) -> None:
    axis_frames = (
        (
            _unit_vector([1.0, 0.0, 0.0]),
            _unit_vector([0.0, 1.0, 0.0]),
            _unit_vector([0.0, 0.0, 1.0]),
        ),
        (
            _unit_vector([0.0, 1.0, 0.0]),
            _unit_vector([0.0, 0.0, 1.0]),
            _unit_vector([1.0, 0.0, 0.0]),
        ),
        (
            _unit_vector([1.0, 2.0, -2.0]),
            _unit_vector([2.0, -1.0, 0.0]),
            _unit_vector([2.0, 4.0, 5.0]),
        ),
        (
            _unit_vector([-2.0, 1.0, 2.0]),
            _unit_vector([1.0, 2.0, 0.0]),
            _unit_vector([-4.0, 2.0, -5.0]),
        ),
    )
    twist_values = (-2.1, -0.45, 0.0, 0.4, 1.85)
    swing_coefficients = ((0.6, -0.3), (-0.8, 0.5), (0.0, 1.1))

    rotations_list = []
    axes_list = []
    expected_list = []
    for twist_axis, basis_u, basis_v in axis_frames:
      for twist_angle in twist_values:
        for coefficient_u, coefficient_v in swing_coefficients:
          swing_vector = coefficient_u * basis_u + coefficient_v * basis_v
          rotations_list.append(
              _compose_twist_then_swing(twist_axis, twist_angle, swing_vector)
          )
          axes_list.append(twist_axis)
          expected_list.append(twist_angle)

    rotations_numpy = np.stack(rotations_list, axis=0).astype(np.float32)
    axes_numpy = np.stack(axes_list, axis=0).astype(np.float32)
    expected = np.array(expected_list, dtype=np.float32)

    angles = gnm_deformation_rig.twist_angles(
        _to_backend_array(rotations_numpy, xnp),
        _to_backend_array(axes_numpy, xnp),
    )

    self.assertEqual(tuple(angles.shape), expected.shape)
    np.testing.assert_allclose(np.asarray(angles), expected, atol=1e-5)

  @parameterized.named_parameters(
      ('numpy', np, np.float64),
      ('jax', enp.lazy.jnp, jnp.result_type(jnp.float32, np.float64)),
      ('tensorflow', enp.lazy.tnp, tf.float32),
      ('pytorch', enp.lazy.torch, torch.float32),
  )
  def test_preserves_backend_and_expected_dtype_for_mixed_axes(
      self, xnp: enp.NpModule, expected_mixed_dtype: object
  ) -> None:
    rotations_numpy = np.array(
        [
            [[0.0, 0.0, 0.4], [0.2, 0.0, 0.0]],
            [[0.0, 0.0, -0.3], [0.0, 0.0, 0.0]],
        ],
        dtype=np.float32,
    )
    axes_float32_numpy = np.array(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float32
    )
    expected = np.array([[0.4, 0.2], [-0.3, 0.0]], dtype=np.float32)
    rotations = _to_backend_array(rotations_numpy, xnp)

    result_same = gnm_deformation_rig.twist_angles(
        rotations, _to_backend_array(axes_float32_numpy, xnp)
    )
    self.assertIs(enp.get_np_module(result_same), xnp)
    self.assertEqual(result_same.dtype, rotations.dtype)
    np.testing.assert_allclose(np.asarray(result_same), expected, atol=1e-6)

    result_numpy_float32 = gnm_deformation_rig.twist_angles(
        rotations, axes_float32_numpy
    )
    self.assertIs(enp.get_np_module(result_numpy_float32), xnp)
    self.assertEqual(result_numpy_float32.dtype, rotations.dtype)
    np.testing.assert_allclose(
        np.asarray(result_numpy_float32), expected, atol=1e-6
    )

    result_mixed = gnm_deformation_rig.twist_angles(
        rotations, axes_float32_numpy.astype(np.float64)
    )
    self.assertIs(enp.get_np_module(result_mixed), xnp)
    self.assertEqual(result_mixed.dtype, expected_mixed_dtype)
    np.testing.assert_allclose(np.asarray(result_mixed), expected, atol=1e-6)

  def test_tensorflow_casts_axes_dtype_to_rotations_dtype(self) -> None:
    rotations_float32 = tf.constant([[0.0, 0.0, 0.4]], dtype=tf.float32)
    axes_float64_tensorflow = tf.constant([[0.0, 0.0, 1.0]], dtype=tf.float64)
    result_float32 = gnm_deformation_rig.twist_angles(
        rotations_float32, axes_float64_tensorflow
    )
    self.assertEqual(result_float32.dtype, tf.float32)
    np.testing.assert_allclose(result_float32.numpy(), [0.4], atol=1e-6)

    rotations_float64 = tf.constant([[0.0, 0.0, 0.4]], dtype=tf.float64)
    axes_float32_numpy = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    result_float64 = gnm_deformation_rig.twist_angles(
        rotations_float64, axes_float32_numpy
    )
    self.assertEqual(result_float64.dtype, tf.float64)
    np.testing.assert_allclose(result_float64.numpy(), [0.4], atol=1e-12)

  def test_jax_jit_matches_eager_and_zero_gradient_equals_axis(self) -> None:
    axes_jax = jnp.asarray(_TWIST_GRADIENT_AXES_NUMPY)
    rotations = jnp.array(
        [
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.7, -0.3, 0.4], [1e-4, -2e-4, 3e-4], [0.2, -0.1, 1.4 * np.pi]],
        ],
        dtype=jnp.float32,
    )

    eager = gnm_deformation_rig.twist_angles(rotations, axes_jax)
    jitted = jax.jit(gnm_deformation_rig.twist_angles)(rotations, axes_jax)
    jitted_numpy_axes = jax.jit(
        lambda rotation: gnm_deformation_rig.twist_angles(
            rotation, _TWIST_GRADIENT_AXES_NUMPY
        )
    )(rotations)
    self.assertIs(enp.get_np_module(jitted), jnp)
    self.assertEqual(jitted.dtype, jnp.float32)
    np.testing.assert_allclose(
        np.asarray(jitted), np.asarray(eager), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(jitted_numpy_axes), np.asarray(eager), rtol=1e-6, atol=1e-6
    )

    axis_diagonal = axes_jax[1]
    gradient_zero_single = jax.jit(
        jax.grad(
            lambda rotation: gnm_deformation_rig.twist_angles(
                rotation, axis_diagonal
            )
        )
    )(jnp.zeros((3,), dtype=jnp.float32))
    self.assertTrue(np.all(np.isfinite(np.asarray(gradient_zero_single))))
    np.testing.assert_allclose(
        np.asarray(gradient_zero_single), np.asarray(axis_diagonal), atol=1e-6
    )

    gradient_zero_batch = jax.jit(
        jax.grad(
            lambda rotation: jnp.sum(
                gnm_deformation_rig.twist_angles(
                    rotation, _TWIST_GRADIENT_AXES_NUMPY
                )
            )
        )
    )(jnp.zeros((2, 3, 3), dtype=jnp.float32))
    self.assertTrue(np.all(np.isfinite(np.asarray(gradient_zero_batch))))
    np.testing.assert_allclose(
        np.asarray(gradient_zero_batch),
        np.broadcast_to(_TWIST_GRADIENT_AXES_NUMPY, (2, 3, 3)),
        atol=1e-6,
    )

  @parameterized.named_parameters(
      ('taylor_region', np.array([1e-4, -2e-4, 3e-4], dtype=np.float32)),
      ('moderate', np.array([0.7, -0.3, 0.4], dtype=np.float32)),
      (
          'half_turn',
          (np.pi * _TWIST_GRADIENT_DIAGONAL_AXIS).astype(np.float32),
      ),
      (
          'beyond_half_turn',
          np.array([0.2, -0.1, 1.4 * np.pi], dtype=np.float32),
      ),
  )
  def test_jax_jit_nonzero_rotation_gradient_matches_finite_difference(
      self, rotation_numpy: np.ndarray
  ) -> None:
    axis_diagonal = jnp.asarray(_TWIST_GRADIENT_DIAGONAL_AXIS)
    gradient = jax.jit(
        jax.grad(
            lambda rotation: gnm_deformation_rig.twist_angles(
                rotation, axis_diagonal
            )
        )
    )(jnp.asarray(rotation_numpy))
    gradient_numpy = np.asarray(gradient)
    self.assertTrue(np.all(np.isfinite(gradient_numpy)))
    expected_gradient = _central_finite_difference_twist_gradient(
        rotation_numpy, _TWIST_GRADIENT_DIAGONAL_AXIS
    )
    np.testing.assert_allclose(
        gradient_numpy, expected_gradient, rtol=1e-3, atol=1e-4
    )

  @parameterized.named_parameters(('graph', False), ('xla_jit_compile', True))
  def test_tensorflow_tf_function_matches_eager_and_gradients_without_warnings(
      self, jit_compile: bool
  ) -> None:
    axes_tensorflow = tf.constant(_TWIST_GRADIENT_AXES_NUMPY, dtype=tf.float32)
    rotations_zero = tf.zeros((2, 3, 3), dtype=tf.float32)
    rotations_nonzero = tf.constant(
        [
            [[1e-4, -2e-4, 3e-4], [0.7, -0.3, 0.4], [0.2, -0.1, 1.4 * np.pi]],
            [[-0.3, 0.5, -0.2], [0.0, 0.0, 0.8], [0.1, 0.2, -1.3 * np.pi]],
        ],
        dtype=tf.float32,
    )
    eager_nonzero = gnm_deformation_rig.twist_angles(
        rotations_nonzero, axes_tensorflow
    )

    @tf.function(jit_compile=jit_compile)
    def evaluate_and_gradient(input_rotations, input_axes):
      with tf.GradientTape() as tape:
        tape.watch(input_rotations)
        angles = gnm_deformation_rig.twist_angles(input_rotations, input_axes)
        loss = tf.reduce_sum(angles)
      return angles, tape.gradient(loss, input_rotations)

    @tf.function(jit_compile=jit_compile)
    def evaluate_with_numpy_axes(input_rotations):
      with tf.GradientTape() as tape:
        tape.watch(input_rotations)
        angles = gnm_deformation_rig.twist_angles(
            input_rotations, _TWIST_GRADIENT_AXES_NUMPY
        )
        loss = tf.reduce_sum(angles)
      return angles, tape.gradient(loss, input_rotations)

    with self.assertNoLogs(level='WARNING'):
      zero_angles, zero_gradient = evaluate_and_gradient(
          rotations_zero, axes_tensorflow
      )
      zero_angles_numpy_axes, zero_gradient_numpy_axes = (
          evaluate_with_numpy_axes(rotations_zero)
      )
      nonzero_angles, nonzero_gradient = evaluate_and_gradient(
          rotations_nonzero, axes_tensorflow
      )
      nonzero_angles_numpy_axes, _ = evaluate_with_numpy_axes(rotations_nonzero)

    self.assertIs(enp.get_np_module(zero_angles), enp.lazy.tnp)
    self.assertEqual(zero_angles.dtype, tf.float32)
    np.testing.assert_allclose(zero_angles.numpy(), 0.0, atol=1e-6)
    np.testing.assert_allclose(zero_angles_numpy_axes.numpy(), 0.0, atol=1e-6)
    self.assertIsNotNone(zero_gradient)
    self.assertIsNotNone(zero_gradient_numpy_axes)
    self.assertTrue(np.all(np.isfinite(zero_gradient.numpy())))
    expected_zero_gradient = np.broadcast_to(
        _TWIST_GRADIENT_AXES_NUMPY, (2, 3, 3)
    )
    np.testing.assert_allclose(
        zero_gradient.numpy(), expected_zero_gradient, atol=1e-6
    )
    np.testing.assert_allclose(
        zero_gradient_numpy_axes.numpy(), expected_zero_gradient, atol=1e-6
    )

    np.testing.assert_allclose(
        nonzero_angles.numpy(), eager_nonzero.numpy(), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        nonzero_angles_numpy_axes.numpy(),
        eager_nonzero.numpy(),
        rtol=1e-6,
        atol=1e-6,
    )
    self.assertIsNotNone(nonzero_gradient)
    nonzero_gradient_numpy = nonzero_gradient.numpy()
    self.assertTrue(np.all(np.isfinite(nonzero_gradient_numpy)))
    for batch_index in range(2):
      for axis_index in range(3):
        expected_gradient = _central_finite_difference_twist_gradient(
            rotations_nonzero.numpy()[batch_index, axis_index],
            _TWIST_GRADIENT_AXES_NUMPY[axis_index],
        )
        np.testing.assert_allclose(
            nonzero_gradient_numpy[batch_index, axis_index],
            expected_gradient,
            rtol=1e-3,
            atol=1e-4,
        )

  @parameterized.named_parameters(('graph', False), ('xla_jit_compile', True))
  def test_tensorflow_variables_match_eager_with_finite_gradients(
      self, jit_compile: bool
  ) -> None:
    axes_numpy = np.stack(
        [_Z_AXIS, _TWIST_GRADIENT_DIAGONAL_AXIS], axis=0
    ).astype(np.float32)
    axes_tensorflow = tf.constant(axes_numpy, dtype=tf.float32)

    zero_variable = tf.Variable(
        np.zeros((2, 2, 3), dtype=np.float32), dtype=tf.float32
    )
    nonzero_values = np.array(
        [
            [[0.0, 0.0, 0.4], [0.7, -0.3, 0.4]],
            [[0.0, 0.0, 1.5 * np.pi], [0.2, -0.1, 0.5]],
        ],
        dtype=np.float32,
    )
    nonzero_variable = tf.Variable(nonzero_values, dtype=tf.float32)

    self.assertIs(enp.get_np_module(zero_variable), enp.lazy.tnp)

    eager_zero = gnm_deformation_rig.twist_angles(zero_variable, axes_numpy)
    self.assertIs(enp.get_np_module(eager_zero), enp.lazy.tnp)
    self.assertEqual(eager_zero.dtype, tf.float32)
    np.testing.assert_allclose(eager_zero.numpy(), 0.0, atol=1e-6)

    eager_nonzero = gnm_deformation_rig.twist_angles(
        nonzero_variable, axes_tensorflow
    )
    expected_nonzero = gnm_deformation_rig.twist_angles(
        tf.constant(nonzero_values, dtype=tf.float32), axes_tensorflow
    )
    np.testing.assert_allclose(
        eager_nonzero.numpy(), expected_nonzero.numpy(), rtol=1e-6, atol=1e-6
    )

    @tf.function(jit_compile=jit_compile)
    def trace_variables():
      with tf.GradientTape() as tape_zero:
        zero_angles = gnm_deformation_rig.twist_angles(
            zero_variable, axes_numpy
        )
        zero_loss = tf.reduce_sum(zero_angles)
      gradient_zero = tape_zero.gradient(zero_loss, zero_variable)

      with tf.GradientTape() as tape_nonzero:
        nonzero_angles = gnm_deformation_rig.twist_angles(
            nonzero_variable, axes_tensorflow
        )
        nonzero_loss = tf.reduce_sum(nonzero_angles)
      gradient_nonzero = tape_nonzero.gradient(nonzero_loss, nonzero_variable)
      return zero_angles, gradient_zero, nonzero_angles, gradient_nonzero

    with self.assertNoLogs(level='WARNING'):
      zero_angles, gradient_zero, nonzero_angles, gradient_nonzero = (
          trace_variables()
      )

    np.testing.assert_allclose(zero_angles.numpy(), 0.0, atol=1e-6)
    self.assertIsNotNone(gradient_zero)
    self.assertTrue(np.all(np.isfinite(gradient_zero.numpy())))
    np.testing.assert_allclose(
        gradient_zero.numpy(), np.broadcast_to(axes_numpy, (2, 2, 3)), atol=1e-6
    )
    np.testing.assert_allclose(
        nonzero_angles.numpy(), expected_nonzero.numpy(), rtol=1e-6, atol=1e-6
    )
    self.assertIsNotNone(gradient_nonzero)
    gradient_nonzero_numpy = gradient_nonzero.numpy()
    self.assertTrue(np.all(np.isfinite(gradient_nonzero_numpy)))
    for batch_index in range(2):
      for axis_index in range(2):
        expected_gradient = _central_finite_difference_twist_gradient(
            nonzero_values[batch_index, axis_index], axes_numpy[axis_index]
        )
        np.testing.assert_allclose(
            gradient_nonzero_numpy[batch_index, axis_index],
            expected_gradient,
            rtol=1e-3,
            atol=1e-4,
        )
    np.testing.assert_array_equal(
        zero_variable.numpy(), np.zeros((2, 2, 3), dtype=np.float32)
    )
    np.testing.assert_array_equal(nonzero_variable.numpy(), nonzero_values)

  @parameterized.named_parameters(('graph', False), ('xla_jit_compile', True))
  def test_tensorflow_open_batch_dimensions_match_eager_with_finite_gradients(
      self, jit_compile: bool
  ) -> None:
    axes_numpy = np.stack(
        [_Z_AXIS, _TWIST_GRADIENT_DIAGONAL_AXIS], axis=0
    ).astype(np.float32)
    axes_tensorflow = tf.constant(axes_numpy, dtype=tf.float32)

    @tf.function(
        jit_compile=jit_compile,
        input_signature=[tf.TensorSpec([None, 2, 3], tf.float32)],
    )
    def twist_open_1d_batch(input_rotations):
      with tf.GradientTape() as tape:
        tape.watch(input_rotations)
        angles = gnm_deformation_rig.twist_angles(input_rotations, axes_numpy)
        loss = tf.reduce_sum(angles)
      return angles, tape.gradient(loss, input_rotations)

    @tf.function(
        jit_compile=jit_compile,
        input_signature=[tf.TensorSpec([None, None, 2, 3], tf.float32)],
    )
    def twist_open_2d_batch(input_rotations):
      return gnm_deformation_rig.twist_angles(input_rotations, axes_tensorflow)

    rotations_1d = tf.constant(
        [
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.4], [0.2, 0.4, -0.4]],
            [[0.7, -0.3, 0.0], [0.1, -0.2, 1.5 * np.pi]],
        ],
        dtype=tf.float32,
    )
    rotations_2d = tf.reshape(
        tf.concat([rotations_1d, rotations_1d], axis=0), (2, 3, 2, 3)
    )

    with self.assertNoLogs(level='WARNING'):
      angles_1d, gradient_1d = twist_open_1d_batch(rotations_1d)
      angles_2d = twist_open_2d_batch(rotations_2d)

    self.assertEqual(angles_1d.dtype, tf.float32)
    self.assertEqual(tuple(angles_1d.shape), (3, 2))
    np.testing.assert_allclose(
        angles_1d.numpy(),
        gnm_deformation_rig.twist_angles(rotations_1d, axes_tensorflow).numpy(),
        rtol=1e-6,
        atol=1e-6,
    )
    self.assertIsNotNone(gradient_1d)
    gradient_1d_numpy = gradient_1d.numpy()
    self.assertTrue(np.all(np.isfinite(gradient_1d_numpy)))
    np.testing.assert_allclose(gradient_1d_numpy[0], axes_numpy, atol=1e-6)
    rotations_1d_numpy = rotations_1d.numpy()
    for batch_index in range(1, 3):
      for axis_index in range(2):
        expected_gradient = _central_finite_difference_twist_gradient(
            rotations_1d_numpy[batch_index, axis_index], axes_numpy[axis_index]
        )
        np.testing.assert_allclose(
            gradient_1d_numpy[batch_index, axis_index],
            expected_gradient,
            rtol=1e-3,
            atol=1e-4,
        )

    self.assertEqual(angles_2d.dtype, tf.float32)
    self.assertEqual(tuple(angles_2d.shape), (2, 3, 2))
    np.testing.assert_allclose(
        angles_2d.numpy(),
        gnm_deformation_rig.twist_angles(rotations_2d, axes_tensorflow).numpy(),
        rtol=1e-6,
        atol=1e-6,
    )

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_inputs_are_not_modified(self, xnp: enp.NpModule) -> None:
    rotations_original = np.array(
        [
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1.5 * np.pi]],
            [[0.7, -0.3, 0.4], [-0.5, 0.2, -0.8]],
        ],
        dtype=np.float32,
    )
    axes_original = np.stack(
        [_Z_AXIS, _TWIST_GRADIENT_DIAGONAL_AXIS], axis=0
    ).astype(np.float32)

    rotations = _to_backend_array(rotations_original.copy(), xnp)
    axes = _to_backend_array(axes_original.copy(), xnp)

    _ = gnm_deformation_rig.twist_angles(rotations, axes)

    np.testing.assert_array_equal(np.asarray(rotations), rotations_original)
    np.testing.assert_array_equal(np.asarray(axes), axes_original)

  @parameterized.named_parameters(
      (
          'tensor_axes',
          lambda: torch.tensor(_TWIST_GRADIENT_AXES_NUMPY, dtype=torch.float32),
      ),
      ('numpy_axes', lambda: _TWIST_GRADIENT_AXES_NUMPY),
  )
  def test_pytorch_forward_matches_numpy_and_zero_gradient_equals_axis(
      self, make_axes: Callable[[], torch.Tensor | np.ndarray]
  ) -> None:
    axes_input = make_axes()
    rotations_numpy = np.array(
        [
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.7, -0.3, 0.4], [1e-4, -2e-4, 3e-4], [0.2, -0.1, 1.4 * np.pi]],
        ],
        dtype=np.float32,
    )
    rotations_torch = torch.tensor(rotations_numpy, dtype=torch.float32)
    expected_numpy = gnm_deformation_rig.twist_angles(
        rotations_numpy, _TWIST_GRADIENT_AXES_NUMPY
    )

    angles = gnm_deformation_rig.twist_angles(rotations_torch, axes_input)
    self.assertIs(enp.get_np_module(angles), torch)
    self.assertEqual(angles.dtype, torch.float32)
    self.assertEqual(angles.device, rotations_torch.device)
    np.testing.assert_allclose(
        angles.detach().numpy(), expected_numpy, atol=1e-6
    )

    zero_single = torch.zeros((3,), dtype=torch.float32, requires_grad=True)
    single_angle = gnm_deformation_rig.twist_angles(zero_single, axes_input[1])
    single_angle.backward()
    self.assertIsNotNone(zero_single.grad)
    single_gradient = zero_single.grad.detach().numpy()
    self.assertTrue(np.all(np.isfinite(single_gradient)))
    np.testing.assert_allclose(
        single_gradient, _TWIST_GRADIENT_DIAGONAL_AXIS, atol=1e-6
    )

    zero_batch = torch.zeros((2, 3, 3), dtype=torch.float32, requires_grad=True)
    batch_angles = gnm_deformation_rig.twist_angles(zero_batch, axes_input)
    batch_angles.sum().backward()
    self.assertIsNotNone(zero_batch.grad)
    batch_gradient = zero_batch.grad.detach().numpy()
    self.assertTrue(np.all(np.isfinite(batch_gradient)))
    np.testing.assert_allclose(
        batch_gradient,
        np.broadcast_to(_TWIST_GRADIENT_AXES_NUMPY, (2, 3, 3)),
        atol=1e-6,
    )

  @parameterized.product(
      rotation_numpy=(
          np.array([1e-4, -2e-4, 3e-4], dtype=np.float32),
          np.array([0.7, -0.3, 0.4], dtype=np.float32),
          (np.pi * _TWIST_GRADIENT_DIAGONAL_AXIS).astype(np.float32),
          np.array([0.2, -0.1, 1.4 * np.pi], dtype=np.float32),
      ),
      make_axis=(
          lambda: torch.tensor(
              _TWIST_GRADIENT_DIAGONAL_AXIS, dtype=torch.float32
          ),
          lambda: _TWIST_GRADIENT_DIAGONAL_AXIS,
      ),
  )
  def test_pytorch_nonzero_rotation_gradients_match_finite_differences(
      self,
      rotation_numpy: np.ndarray,
      make_axis: Callable[[], torch.Tensor | np.ndarray],
  ) -> None:
    rotation_tensor = torch.tensor(
        rotation_numpy, dtype=torch.float32, requires_grad=True
    )
    angle = gnm_deformation_rig.twist_angles(rotation_tensor, make_axis())
    angle.backward()
    self.assertIsNotNone(rotation_tensor.grad)
    gradient_numpy = rotation_tensor.grad.detach().numpy()
    self.assertTrue(np.all(np.isfinite(gradient_numpy)))
    expected_gradient = _central_finite_difference_twist_gradient(
        rotation_numpy, _TWIST_GRADIENT_DIAGONAL_AXIS
    )
    np.testing.assert_allclose(
        gradient_numpy, expected_gradient, rtol=1e-3, atol=1e-4
    )

  def test_pytorch_tensor_axis_preserves_autograd(self) -> None:
    rotation_fixed = torch.tensor([0.7, -0.3, 0.4], dtype=torch.float32)
    grad_axis = torch.tensor(
        _TWIST_GRADIENT_DIAGONAL_AXIS, dtype=torch.float32, requires_grad=True
    )
    angle = gnm_deformation_rig.twist_angles(rotation_fixed, grad_axis)
    angle.backward()
    self.assertIsNotNone(grad_axis.grad)
    self.assertTrue(np.all(np.isfinite(grad_axis.grad.detach().numpy())))

  @parameterized.named_parameters(
      dict(
          testcase_name='float64_rotations_float64_tensor_axes',
          rotations_dtype=torch.float64,
          axes_xnp=enp.lazy.torch,
          axes_dtype=np.float64,
          expected_dtype=torch.float64,
          atol=1e-12,
      ),
      dict(
          testcase_name='float64_rotations_float32_numpy_axes',
          rotations_dtype=torch.float64,
          axes_xnp=np,
          axes_dtype=np.float32,
          expected_dtype=torch.float64,
          atol=1e-12,
      ),
      dict(
          testcase_name='float64_rotations_float64_numpy_axes',
          rotations_dtype=torch.float64,
          axes_xnp=np,
          axes_dtype=np.float64,
          expected_dtype=torch.float64,
          atol=1e-12,
      ),
      dict(
          testcase_name='float32_rotations_float64_numpy_axes',
          rotations_dtype=torch.float32,
          axes_xnp=np,
          axes_dtype=np.float64,
          expected_dtype=torch.float32,
          atol=1e-6,
      ),
      dict(
          testcase_name='float32_rotations_float64_tensor_axes',
          rotations_dtype=torch.float32,
          axes_xnp=enp.lazy.torch,
          axes_dtype=np.float64,
          expected_dtype=torch.promote_types(torch.float32, torch.float64),
          atol=1e-6,
      ),
      dict(
          testcase_name='float64_rotations_float32_tensor_axes',
          rotations_dtype=torch.float64,
          axes_xnp=enp.lazy.torch,
          axes_dtype=np.float32,
          expected_dtype=torch.promote_types(torch.float64, torch.float32),
          atol=1e-6,
      ),
  )
  def test_pytorch_matches_expected_dtypes_for_numpy_and_tensor_axes(
      self,
      rotations_dtype: torch.dtype,
      axes_xnp: enp.NpModule,
      axes_dtype: type[np.floating],
      expected_dtype: torch.dtype,
      atol: float,
  ) -> None:
    rotations = torch.tensor(
        [[0.0, 0.0, 1e-4], [0.0, 0.0, 0.4], [0.0, 0.0, 1.5 * np.pi]],
        dtype=rotations_dtype,
    )
    axes = _to_backend_array(
        np.array([[0.0, 0.0, 1.0]] * 3, dtype=axes_dtype), axes_xnp
    )

    angles = gnm_deformation_rig.twist_angles(rotations, axes)

    self.assertEqual(angles.dtype, expected_dtype)
    self.assertEqual(angles.device, rotations.device)
    np.testing.assert_allclose(
        angles.numpy(), [1e-4, 0.4, 1.5 * np.pi], atol=atol
    )

  @parameterized.named_parameters(
      ('float32_numpy_axes', np.float32),
      ('float64_numpy_axes', np.float64),
  )
  def test_pytorch_numpy_axes_unchanged_with_requires_grad(
      self, axes_dtype: type[np.floating]
  ) -> None:
    rotations_original = np.array(
        [
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1.5 * np.pi]],
            [[0.7, -0.3, 0.4], [-0.5, 0.2, -0.8]],
        ],
        dtype=np.float32,
    )
    axes_original = np.stack(
        [_Z_AXIS, _TWIST_GRADIENT_DIAGONAL_AXIS], axis=0
    ).astype(axes_dtype)

    rotations = torch.tensor(
        rotations_original.copy(), dtype=torch.float32, requires_grad=True
    )
    axes_numpy = axes_original.copy()
    angles = gnm_deformation_rig.twist_angles(rotations, axes_numpy)
    angles.sum().backward()

    self.assertIsInstance(axes_numpy, np.ndarray)
    self.assertEqual(axes_numpy.dtype, axes_original.dtype)
    self.assertEqual(axes_numpy.shape, axes_original.shape)
    np.testing.assert_array_equal(axes_numpy, axes_original)
    self.assertTrue(rotations.requires_grad)
    self.assertEqual(rotations.dtype, torch.float32)
    np.testing.assert_array_equal(
        rotations.detach().numpy(), rotations_original
    )

  @parameterized.named_parameters(
      ('float32_tensor_axes', torch.float32),
      ('float64_tensor_axes', torch.float64),
  )
  def test_pytorch_tensor_axes_unchanged_with_requires_grad(
      self, torch_dtype: torch.dtype
  ) -> None:
    rotations_original = np.array(
        [
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1.5 * np.pi]],
            [[0.7, -0.3, 0.4], [-0.5, 0.2, -0.8]],
        ],
        dtype=np.float32,
    )
    axes_original = np.stack(
        [_Z_AXIS, _TWIST_GRADIENT_DIAGONAL_AXIS], axis=0
    ).astype(enp.lazy.as_np_dtype(torch_dtype))

    rotations = torch.tensor(
        rotations_original.copy(), dtype=torch.float32, requires_grad=True
    )
    axes_tensor = torch.tensor(axes_original.copy(), dtype=torch_dtype)
    angles = gnm_deformation_rig.twist_angles(rotations, axes_tensor)
    angles.sum().backward()

    self.assertEqual(axes_tensor.dtype, torch_dtype)
    self.assertEqual(axes_tensor.device, rotations.device)
    self.assertFalse(axes_tensor.requires_grad)
    self.assertIsNone(axes_tensor.grad)
    np.testing.assert_array_equal(axes_tensor.numpy(), axes_original)
    self.assertTrue(rotations.requires_grad)
    self.assertEqual(rotations.dtype, torch.float32)
    np.testing.assert_array_equal(
        rotations.detach().numpy(), rotations_original
    )

  @parameterized.named_parameters(
      (
          'cuda_tensor_axes',
          lambda axes: torch.tensor(axes, dtype=torch.float32, device='cuda'),
      ),
      ('numpy_float32_axes', lambda axes: axes),
      ('numpy_float64_axes', lambda axes: axes.astype(np.float64)),
  )
  def test_pytorch_cuda_preserves_device_and_produces_finite_gradients(
      self, make_axes: Callable[[np.ndarray], torch.Tensor | np.ndarray]
  ) -> None:
    if not torch.cuda.is_available():
      self.skipTest('CUDA is not available.')

    rotations_numpy = np.array(
        [
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1.5 * np.pi]],
            [[0.7, -0.3, 0.4], [1e-4, -2e-4, 3e-4]],
        ],
        dtype=np.float32,
    )
    axes_numpy_float32 = np.stack(
        [_Z_AXIS, _TWIST_GRADIENT_DIAGONAL_AXIS], axis=0
    ).astype(np.float32)
    expected = gnm_deformation_rig.twist_angles(
        rotations_numpy, axes_numpy_float32
    )

    rotations_cuda = torch.tensor(
        rotations_numpy, dtype=torch.float32, device='cuda', requires_grad=True
    )
    result = gnm_deformation_rig.twist_angles(
        rotations_cuda, make_axes(axes_numpy_float32)
    )
    self.assertEqual(result.device, rotations_cuda.device)
    self.assertEqual(result.device.type, 'cuda')
    self.assertEqual(result.dtype, torch.float32)
    np.testing.assert_allclose(
        result.detach().cpu().numpy(), expected, atol=1e-6
    )
    result.sum().backward()
    self.assertIsNotNone(rotations_cuda.grad)
    self.assertEqual(rotations_cuda.grad.device, rotations_cuda.device)
    self.assertTrue(
        np.all(np.isfinite(rotations_cuda.grad.detach().cpu().numpy()))
    )


# Hand-built chain of four control joints along the world x-axis:
#   root (x=0) -> upper (x=1) -> lower (x=3) -> end (x=5)
# `upper` and its helper `upper_twist` are driven by `upper` itself; `lower` has
# no driver and its helper `lower_twist` is driven by `end`. Both helpers take
# half the driver's twist.
_CHAIN_CONTROL_NAMES = ('root', 'upper', 'lower', 'end')
_ROOT, _UPPER, _LOWER, _END = range(4)
_CHAIN_PARENT_INDICES = (-1, _ROOT, _UPPER, _LOWER)
_CHAIN_JOINT_POSITIONS = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [5.0, 0.0, 0.0]],
    dtype=np.float32,
)
# Maps bone-aligned axes (x, y, z) to world axes (y, z, x), so the bone axis
# (third column) of every control joint is the world x-axis.
_CHAIN_ORIENTATIONS = np.tile(
    np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], np.float32),
    (len(_CHAIN_CONTROL_NAMES), 1, 1),
)
_CHAIN_DEFORMATION_NAMES = (*_CHAIN_CONTROL_NAMES, 'upper_twist', 'lower_twist')
_CHAIN_CONTROL_INDICES = (_ROOT, _UPPER, _LOWER, _END, _UPPER, _LOWER)
_CHAIN_TWIST_DRIVERS = (
    gnm_deformation_rig.NO_TWIST_DRIVER,
    _UPPER,
    gnm_deformation_rig.NO_TWIST_DRIVER,
    gnm_deformation_rig.NO_TWIST_DRIVER,
    _UPPER,
    _END,
)
_CHAIN_TWIST_FRACTIONS = (0.0, 0.0, 0.0, 0.0, 0.5, 0.5)
_CHAIN_VERTEX_POSITIONS = np.array(
    [
        [0.5, 1.0, 0.0],  # Bound to `root`.
        [1.2, 1.0, 0.0],  # Bound to `upper`.
        [2.0, 1.0, 0.0],  # Bound to `upper_twist`.
        [3.2, 1.0, 0.0],  # Bound to `lower`.
        [4.0, 1.0, 0.0],  # Bound to `lower_twist`.
        [5.5, 1.0, 0.0],  # Bound to `end`.
    ],
    dtype=np.float32,
)
_CHAIN_VERTEX_JOINTS = (0, 1, 4, 2, 5, 3)
_QUARTER_TURN = np.pi / 2.0
_SQRT_HALF = np.sqrt(0.5)


class _ShapeOnlyWeights:
  """Weights placeholder that allows only a single shape check at init."""

  def __init__(self, shape: tuple[int, ...]):
    self._shape = shape
    self._shape_read = False

  @property
  def shape(self) -> tuple[int, ...]:
    if self._shape_read:
      raise AssertionError('skinning_weights.shape read after construction.')
    self._shape_read = True
    return self._shape

  def __getattr__(self, name: str) -> NoReturn:
    raise AssertionError(f'Unexpected attribute access on weights: {name}')


def _make_chain_weights() -> np.ndarray:
  weights = np.zeros(
      (len(_CHAIN_DEFORMATION_NAMES), len(_CHAIN_VERTEX_JOINTS)),
      dtype=np.float32,
  )
  weights[list(_CHAIN_VERTEX_JOINTS), np.arange(len(_CHAIN_VERTEX_JOINTS))] = (
      1.0
  )
  return weights


def _make_chain_rig(
    skinning_weights: object | None = None,
) -> gnm_deformation_rig.DeformationRig:
  if skinning_weights is None:
    skinning_weights = _make_chain_weights()
  return gnm_deformation_rig.DeformationRig(
      joint_names=_CHAIN_DEFORMATION_NAMES,
      skinning_weights=skinning_weights,
      control_joint_indices=_CHAIN_CONTROL_INDICES,
      twist_driver_indices=_CHAIN_TWIST_DRIVERS,
      twist_fractions=_CHAIN_TWIST_FRACTIONS,
  )


def _rotation_matrix_x(angle: float) -> np.ndarray:
  cosine = np.cos(angle)
  sine = np.sin(angle)
  return np.array(
      [[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]],
      dtype=np.float32,
  )


def _rotation_matrix_y(angle: float) -> np.ndarray:
  cosine = np.cos(angle)
  sine = np.sin(angle)
  return np.array(
      [[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]],
      dtype=np.float32,
  )


def _make_transform(
    rotation_matrix: np.ndarray, translation: npt.ArrayLike
) -> np.ndarray:
  transform = np.eye(4, dtype=np.float32)
  transform[:3, :3] = rotation_matrix
  transform[:3, 3] = translation
  return transform


def _single_joint_rotations(
    joint_index: int, rotation_vector: npt.ArrayLike
) -> np.ndarray:
  rotations = np.zeros((len(_CHAIN_CONTROL_NAMES), 3), dtype=np.float32)
  rotations[joint_index] = rotation_vector
  return rotations


def _random_chain_pose(
    seed: int, batch_shape: tuple[int, ...] = ()
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  generator = np.random.default_rng(seed=seed)
  rotations = generator.uniform(
      -1.0, 1.0, size=(*batch_shape, len(_CHAIN_CONTROL_NAMES), 3)
  ).astype(np.float32)
  translation = generator.uniform(-0.5, 0.5, size=(*batch_shape, 3)).astype(
      np.float32
  )
  joints = np.broadcast_to(
      _CHAIN_JOINT_POSITIONS, (*batch_shape, len(_CHAIN_CONTROL_NAMES), 3)
  ).copy()
  joint_transforms = gnm_common.joint_transforms_world(
      joints=joints,
      rotations=rotations,
      translation=translation,
      joint_parent_indices=_CHAIN_PARENT_INDICES,
  )
  return joint_transforms, rotations, translation


def _central_finite_difference_rotations_gradient(
    joint_transforms: np.ndarray,
    rotations: np.ndarray,
    orientations: np.ndarray,
    rig: gnm_deformation_rig.DeformationRig,
    loss_weights: np.ndarray,
    step: float = 1e-5,
) -> np.ndarray:
  """Approximates d(sum(loss_weights * output))/d(rotations) in float64."""
  transforms_float64 = np.asarray(joint_transforms, dtype=np.float64)
  rotations_float64 = np.asarray(rotations, dtype=np.float64)
  orientations_float64 = np.asarray(orientations, dtype=np.float64)
  weights_float64 = np.asarray(loss_weights, dtype=np.float64)
  gradient = np.zeros_like(rotations_float64)
  for index in np.ndindex(rotations_float64.shape):
    plus_rotations = rotations_float64.copy()
    plus_rotations[index] += step
    minus_rotations = rotations_float64.copy()
    minus_rotations[index] -= step
    plus_output = gnm_deformation_rig.deformation_joint_transforms_world(
        transforms_float64, plus_rotations, orientations_float64, rig
    )
    minus_output = gnm_deformation_rig.deformation_joint_transforms_world(
        transforms_float64, minus_rotations, orientations_float64, rig
    )
    plus_loss = float(np.sum(weights_float64 * plus_output))
    minus_loss = float(np.sum(weights_float64 * minus_output))
    gradient[index] = (plus_loss - minus_loss) / (2.0 * step)
  return gradient


class DeformationTransformsTest(parameterized.TestCase):
  """Tests for deformation_joint_transforms_world."""

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_child_driver_quarter_turn_matches_hand_calculated_transforms(
      self, xnp: enp.NpModule
  ) -> None:
    rig = _make_chain_rig(
        skinning_weights=_ShapeOnlyWeights((len(_CHAIN_DEFORMATION_NAMES), 6))
    )
    rotations_numpy = _single_joint_rotations(_END, [_QUARTER_TURN, 0.0, 0.0])
    control_transforms = gnm_common.joint_transforms_world(
        joints=_CHAIN_JOINT_POSITIONS,
        rotations=rotations_numpy,
        translation=np.zeros((3,), dtype=np.float32),
        joint_parent_indices=_CHAIN_PARENT_INDICES,
    )

    result = gnm_deformation_rig.deformation_joint_transforms_world(
        _to_backend_array(control_transforms, xnp),
        _to_backend_array(rotations_numpy, xnp),
        _to_backend_array(_CHAIN_ORIENTATIONS, xnp),
        rig,
    )

    identity_rotation = np.eye(3, dtype=np.float32)
    expected = np.stack(
        [
            _make_transform(identity_rotation, [0.0, 0.0, 0.0]),
            _make_transform(identity_rotation, [1.0, 0.0, 0.0]),
            _make_transform(identity_rotation, [3.0, 0.0, 0.0]),
            _make_transform(_rotation_matrix_x(_QUARTER_TURN), [5.0, 0.0, 0.0]),
            _make_transform(identity_rotation, [1.0, 0.0, 0.0]),
            _make_transform(
                _rotation_matrix_x(0.5 * _QUARTER_TURN), [3.0, 0.0, 0.0]
            ),
        ],
        axis=0,
    )
    self.assertIs(enp.get_np_module(result), xnp)
    self.assertEqual(tuple(result.shape), (6, 4, 4))
    np.testing.assert_allclose(np.asarray(result), expected, atol=1e-6)

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_self_driver_quarter_turn_matches_hand_calculated_transforms(
      self, xnp: enp.NpModule
  ) -> None:
    rig = _make_chain_rig()
    rotations_numpy = _single_joint_rotations(_UPPER, [_QUARTER_TURN, 0.0, 0.0])
    control_transforms = gnm_common.joint_transforms_world(
        joints=_CHAIN_JOINT_POSITIONS,
        rotations=rotations_numpy,
        translation=np.zeros((3,), dtype=np.float32),
        joint_parent_indices=_CHAIN_PARENT_INDICES,
    )

    result = gnm_deformation_rig.deformation_joint_transforms_world(
        _to_backend_array(control_transforms, xnp),
        _to_backend_array(rotations_numpy, xnp),
        _to_backend_array(_CHAIN_ORIENTATIONS, xnp),
        rig,
    )

    identity_rotation = np.eye(3, dtype=np.float32)
    quarter_rotation = _rotation_matrix_x(_QUARTER_TURN)
    eighth_rotation = _rotation_matrix_x(0.5 * _QUARTER_TURN)
    expected = np.stack(
        [
            _make_transform(identity_rotation, [0.0, 0.0, 0.0]),
            _make_transform(identity_rotation, [1.0, 0.0, 0.0]),
            _make_transform(quarter_rotation, [3.0, 0.0, 0.0]),
            _make_transform(quarter_rotation, [5.0, 0.0, 0.0]),
            _make_transform(eighth_rotation, [1.0, 0.0, 0.0]),
            _make_transform(quarter_rotation, [3.0, 0.0, 0.0]),
        ],
        axis=0,
    )
    self.assertEqual(tuple(result.shape), (6, 4, 4))
    np.testing.assert_allclose(np.asarray(result), expected, atol=1e-6)

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_rows_without_driver_equal_control_transform(
      self, xnp: enp.NpModule
  ) -> None:
    rig = gnm_deformation_rig.DeformationRig(
        joint_names=(*_CHAIN_DEFORMATION_NAMES, 'lower_rigid'),
        skinning_weights=np.zeros((7, 2), dtype=np.float32),
        control_joint_indices=(*_CHAIN_CONTROL_INDICES, _LOWER),
        twist_driver_indices=(
            *_CHAIN_TWIST_DRIVERS,
            gnm_deformation_rig.NO_TWIST_DRIVER,
        ),
        twist_fractions=(*_CHAIN_TWIST_FRACTIONS, 0.75),
    )
    _, rotations_numpy, translation_numpy = _random_chain_pose(seed=7)
    rotations_numpy = rotations_numpy.copy()
    rotations_numpy[_UPPER] = [0.8, 0.2, -0.3]
    rotations_numpy[_END] = [-0.9, -0.1, 0.4]
    control_transforms = gnm_common.joint_transforms_world(
        joints=_CHAIN_JOINT_POSITIONS,
        rotations=rotations_numpy,
        translation=translation_numpy,
        joint_parent_indices=_CHAIN_PARENT_INDICES,
    )

    result_numpy = np.asarray(
        gnm_deformation_rig.deformation_joint_transforms_world(
            _to_backend_array(control_transforms, xnp),
            _to_backend_array(rotations_numpy, xnp),
            _to_backend_array(_CHAIN_ORIENTATIONS, xnp),
            rig,
        )
    )

    for row_index in (0, 2, 3, 6):
      followed = rig.control_joint_indices[row_index]
      np.testing.assert_array_equal(
          result_numpy[row_index], control_transforms[followed]
      )
    for row_index in (1, 4, 5):
      followed = rig.control_joint_indices[row_index]
      self.assertGreater(
          float(
              np.max(
                  np.abs(result_numpy[row_index] - control_transforms[followed])
              )
          ),
          0.1,
      )

  @parameterized.product(
      xnp=_XNP_MODULES,
      case=(
          (
              _END,
              [
                  [0.5, 1.0, 0.0],
                  [1.2, 1.0, 0.0],
                  [2.0, 1.0, 0.0],
                  [3.2, 1.0, 0.0],
                  [4.0, _SQRT_HALF, _SQRT_HALF],
                  [5.5, 0.0, 1.0],
              ],
          ),
          (
              _UPPER,
              [
                  [0.5, 1.0, 0.0],
                  [1.2, 1.0, 0.0],
                  [2.0, _SQRT_HALF, _SQRT_HALF],
                  [3.2, 0.0, 1.0],
                  [4.0, 0.0, 1.0],
                  [5.5, 0.0, 1.0],
              ],
          ),
      ),
  )
  def test_skinning_matches_hand_calculated_vertices(
      self,
      xnp: enp.NpModule,
      case: tuple[int, Sequence[Sequence[float]]],
  ) -> None:
    rotated_joint, expected_vertices = case
    rig = _make_chain_rig()
    rotations_numpy = _single_joint_rotations(
        rotated_joint, [_QUARTER_TURN, 0.0, 0.0]
    )
    control_transforms = gnm_common.joint_transforms_world(
        joints=_CHAIN_JOINT_POSITIONS,
        rotations=rotations_numpy,
        translation=np.zeros((3,), dtype=np.float32),
        joint_parent_indices=_CHAIN_PARENT_INDICES,
    )
    deformation_transforms = (
        gnm_deformation_rig.deformation_joint_transforms_world(
            _to_backend_array(control_transforms, xnp),
            _to_backend_array(rotations_numpy, xnp),
            _to_backend_array(_CHAIN_ORIENTATIONS, xnp),
            rig,
        )
    )
    joints_backend = _to_backend_array(_CHAIN_JOINT_POSITIONS, xnp)
    gathered_joints = gnm_common.take(
        joints_backend,
        xnp.asarray(rig.control_joint_indices, dtype=xnp.int32),
        axis=-2,
        xnp=xnp,
    )
    vertices = gnm_common.apply_linear_blend_skinning_with_transforms(
        local_vertices=_to_backend_array(_CHAIN_VERTEX_POSITIONS, xnp),
        joint_positions=gathered_joints,
        joint_transforms_world_local=deformation_transforms,
        skinning_weights=_to_backend_array(rig.skinning_weights, xnp),
    )
    np.testing.assert_allclose(
        np.asarray(vertices), expected_vertices, atol=1e-6
    )

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_identity_rig_returns_input_object(self, xnp: enp.NpModule) -> None:
    rig = gnm_deformation_rig.DeformationRig.identity(
        joint_names=_CHAIN_CONTROL_NAMES,
        skinning_weights=_UntouchedWeights(),
    )
    control_transforms_numpy, rotations_numpy, _ = _random_chain_pose(seed=1)
    control_transforms = _to_backend_array(control_transforms_numpy, xnp)
    rotations = _to_backend_array(rotations_numpy, xnp)

    self.assertIs(
        gnm_deformation_rig.deformation_joint_transforms_world(
            control_transforms,
            rotations,
            _to_backend_array(_CHAIN_ORIENTATIONS, xnp),
            rig,
        ),
        control_transforms,
    )
    self.assertIs(
        gnm_deformation_rig.deformation_joint_transforms_world(
            control_transforms, rotations, None, rig
        ),
        control_transforms,
    )

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_driver_with_none_orientations_raises_value_error(
      self, xnp: enp.NpModule
  ) -> None:
    control_transforms_numpy, rotations_numpy, _ = _random_chain_pose(seed=3)
    control_transforms = _to_backend_array(control_transforms_numpy, xnp)
    rotations = _to_backend_array(rotations_numpy, xnp)

    with self.assertRaisesRegex(
        ValueError, 'bone_aligned_template_joint_orientations'
    ):
      gnm_deformation_rig.deformation_joint_transforms_world(
          control_transforms, rotations, None, _make_chain_rig()
      )

    control_only_driven_rig = gnm_deformation_rig.DeformationRig(
        joint_names=_CHAIN_CONTROL_NAMES,
        skinning_weights=_UntouchedWeights(),
        control_joint_indices=(_ROOT, _UPPER, _LOWER, _END),
        twist_driver_indices=(
            gnm_deformation_rig.NO_TWIST_DRIVER,
            _UPPER,
            gnm_deformation_rig.NO_TWIST_DRIVER,
            gnm_deformation_rig.NO_TWIST_DRIVER,
        ),
        twist_fractions=(0.0, 0.0, 0.0, 0.0),
    )
    with self.assertRaisesRegex(
        ValueError, 'bone_aligned_template_joint_orientations'
    ):
      gnm_deformation_rig.deformation_joint_transforms_world(
          control_transforms, rotations, None, control_only_driven_rig
      )

  @parameterized.product(
      xnp=_XNP_MODULES,
      batch_shape=((), (3,), (2, 3)),
  )
  def test_batch_dimensions_preserve_shape_and_match_single_sample(
      self, xnp: enp.NpModule, batch_shape: tuple[int, ...]
  ) -> None:
    rig = _make_chain_rig()
    orientations = _to_backend_array(_CHAIN_ORIENTATIONS, xnp)
    transforms_numpy, rotations_numpy, _ = _random_chain_pose(
        seed=10 + len(batch_shape), batch_shape=batch_shape
    )

    output = gnm_deformation_rig.deformation_joint_transforms_world(
        _to_backend_array(transforms_numpy, xnp),
        _to_backend_array(rotations_numpy, xnp),
        orientations,
        rig,
    )

    self.assertEqual(tuple(output.shape), (*batch_shape, 6, 4, 4))
    if batch_shape:
      sample_index = tuple(size - 1 for size in batch_shape)
      single = gnm_deformation_rig.deformation_joint_transforms_world(
          _to_backend_array(transforms_numpy[sample_index], xnp),
          _to_backend_array(rotations_numpy[sample_index], xnp),
          orientations,
          rig,
      )
      np.testing.assert_allclose(
          np.asarray(output)[sample_index], np.asarray(single), atol=1e-6
      )

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_twist_right_multiplies_parent_rotation_and_keeps_translation(
      self, xnp: enp.NpModule
  ) -> None:
    rig = _make_chain_rig()
    rotations_numpy = np.zeros((len(_CHAIN_CONTROL_NAMES), 3), dtype=np.float32)
    rotations_numpy[_ROOT] = [0.0, _QUARTER_TURN, 0.0]
    rotations_numpy[_END] = [_QUARTER_TURN, 0.0, 0.0]
    translation_numpy = np.array([1.5, -2.0, 0.5], dtype=np.float32)
    control_transforms_numpy = gnm_common.joint_transforms_world(
        joints=_CHAIN_JOINT_POSITIONS,
        rotations=rotations_numpy,
        translation=translation_numpy,
        joint_parent_indices=_CHAIN_PARENT_INDICES,
    )

    result = gnm_deformation_rig.deformation_joint_transforms_world(
        _to_backend_array(control_transforms_numpy, xnp),
        _to_backend_array(rotations_numpy, xnp),
        _to_backend_array(_CHAIN_ORIENTATIONS, xnp),
        rig,
    )

    expected_lower_twist = _make_transform(
        _rotation_matrix_y(_QUARTER_TURN)
        @ _rotation_matrix_x(0.5 * _QUARTER_TURN),
        [1.5, -2.0, -2.5],
    )
    np.testing.assert_allclose(
        np.asarray(result)[_CHAIN_DEFORMATION_NAMES.index('lower_twist')],
        expected_lower_twist,
        atol=1e-6,
    )

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_non_axis_aligned_bone_orientation_uses_followed_joint_axis(
      self, xnp: enp.NpModule
  ) -> None:
    bone_axis = np.array([1.0, 2.0, -2.0], dtype=np.float32) / 3.0
    orthogonal_x = np.array([2.0, -1.0, 0.0], dtype=np.float32) / np.sqrt(5.0)
    orthogonal_y = np.cross(bone_axis, orthogonal_x)
    tilted_orientation = np.stack(
        [orthogonal_x, orthogonal_y, bone_axis], axis=-1
    ).astype(np.float32)
    orientations = np.tile(
        np.eye(3, dtype=np.float32), (len(_CHAIN_CONTROL_NAMES), 1, 1)
    )
    orientations[_LOWER] = tilted_orientation

    rig = gnm_deformation_rig.DeformationRig(
        joint_names=(*_CHAIN_CONTROL_NAMES, 'lower_twist'),
        skinning_weights=np.zeros((5, 2), dtype=np.float32),
        control_joint_indices=(_ROOT, _UPPER, _LOWER, _END, _LOWER),
        twist_driver_indices=(
            gnm_deformation_rig.NO_TWIST_DRIVER,
            gnm_deformation_rig.NO_TWIST_DRIVER,
            gnm_deformation_rig.NO_TWIST_DRIVER,
            gnm_deformation_rig.NO_TWIST_DRIVER,
            _END,
        ),
        twist_fractions=(0.0, 0.0, 0.0, 0.0, 0.25),
    )
    rotations_numpy = _single_joint_rotations(_END, 0.8 * bone_axis)
    control_transforms_numpy = gnm_common.joint_transforms_world(
        joints=_CHAIN_JOINT_POSITIONS,
        rotations=rotations_numpy,
        translation=np.zeros((3,), dtype=np.float32),
        joint_parent_indices=_CHAIN_PARENT_INDICES,
    )

    result = gnm_deformation_rig.deformation_joint_transforms_world(
        _to_backend_array(control_transforms_numpy, xnp),
        _to_backend_array(rotations_numpy, xnp),
        _to_backend_array(orientations, xnp),
        rig,
    )

    expected_rotation = gnm_common.axis_angle_to_rotation_matrix(
        (0.25 * 0.8 * bone_axis).astype(np.float32)
    )
    expected_lower_twist = _make_transform(expected_rotation, [3.0, 0.0, 0.0])
    np.testing.assert_allclose(
        np.asarray(result)[4], expected_lower_twist, atol=1e-6
    )

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_all_rows_driven_control_rig_matches_hand_calculated_transforms(
      self, xnp: enp.NpModule
  ) -> None:
    rig = gnm_deformation_rig.DeformationRig(
        joint_names=_CHAIN_CONTROL_NAMES,
        skinning_weights=_UntouchedWeights(),
        control_joint_indices=(_ROOT, _UPPER, _LOWER, _END),
        twist_driver_indices=(_ROOT, _UPPER, _END, _END),
        twist_fractions=(1.0, 0.0, 0.5, 1.0),
    )
    rotations_numpy = np.zeros((len(_CHAIN_CONTROL_NAMES), 3), dtype=np.float32)
    rotations_numpy[_UPPER] = [_QUARTER_TURN, 0.0, 0.0]
    rotations_numpy[_END] = [_QUARTER_TURN, 0.0, 0.0]
    control_transforms_numpy = gnm_common.joint_transforms_world(
        joints=_CHAIN_JOINT_POSITIONS,
        rotations=rotations_numpy,
        translation=np.zeros((3,), dtype=np.float32),
        joint_parent_indices=_CHAIN_PARENT_INDICES,
    )

    result = gnm_deformation_rig.deformation_joint_transforms_world(
        _to_backend_array(control_transforms_numpy, xnp),
        _to_backend_array(rotations_numpy, xnp),
        _to_backend_array(_CHAIN_ORIENTATIONS, xnp),
        rig,
    )

    expected = np.stack(
        [
            _make_transform(np.eye(3, dtype=np.float32), [0.0, 0.0, 0.0]),
            _make_transform(np.eye(3, dtype=np.float32), [1.0, 0.0, 0.0]),
            _make_transform(
                _rotation_matrix_x(1.5 * _QUARTER_TURN), [3.0, 0.0, 0.0]
            ),
            _make_transform(
                _rotation_matrix_x(2.0 * _QUARTER_TURN), [5.0, 0.0, 0.0]
            ),
        ],
        axis=0,
    )
    self.assertEqual(tuple(result.shape), (4, 4, 4))
    np.testing.assert_allclose(np.asarray(result), expected, atol=1e-6)

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_helper_rig_without_driver_gathers_and_accepts_none_orientations(
      self, xnp: enp.NpModule
  ) -> None:
    rig = _make_chain_rig().without_twist()
    control_transforms_numpy, rotations_numpy, _ = _random_chain_pose(seed=2)
    control_transforms = _to_backend_array(control_transforms_numpy, xnp)
    rotations = _to_backend_array(rotations_numpy, xnp)
    expected = control_transforms_numpy[rig.control_joint_indices]

    result_with_orientations = (
        gnm_deformation_rig.deformation_joint_transforms_world(
            control_transforms,
            rotations,
            _to_backend_array(_CHAIN_ORIENTATIONS, xnp),
            rig,
        )
    )
    result_none_orientations = (
        gnm_deformation_rig.deformation_joint_transforms_world(
            control_transforms,
            rotations,
            None,
            rig,
        )
    )

    for result in (result_with_orientations, result_none_orientations):
      self.assertIs(enp.get_np_module(result), xnp)
      self.assertEqual(result.dtype, control_transforms.dtype)
      self.assertEqual(tuple(result.shape), expected.shape)
      np.testing.assert_array_equal(np.asarray(result), expected)

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_preserves_backend_and_dtype_with_backend_and_numpy_orientations(
      self, xnp: enp.NpModule
  ) -> None:
    rig = _make_chain_rig()
    transforms_numpy, rotations_numpy, _ = _random_chain_pose(
        seed=4, batch_shape=(2,)
    )
    transforms_float32 = _to_backend_array(transforms_numpy, xnp)
    rotations_float32 = _to_backend_array(rotations_numpy, xnp)

    result_same = gnm_deformation_rig.deformation_joint_transforms_world(
        transforms_float32,
        rotations_float32,
        _to_backend_array(_CHAIN_ORIENTATIONS, xnp),
        rig,
    )
    self.assertIs(enp.get_np_module(result_same), xnp)
    self.assertEqual(result_same.dtype, transforms_float32.dtype)

    result_numpy_float32 = (
        gnm_deformation_rig.deformation_joint_transforms_world(
            transforms_float32,
            rotations_float32,
            _CHAIN_ORIENTATIONS,
            rig,
        )
    )
    self.assertIs(enp.get_np_module(result_numpy_float32), xnp)
    self.assertEqual(result_numpy_float32.dtype, transforms_float32.dtype)
    np.testing.assert_allclose(
        np.asarray(result_numpy_float32), np.asarray(result_same), atol=1e-6
    )

    result_numpy_float64_orientations = (
        gnm_deformation_rig.deformation_joint_transforms_world(
            transforms_float32,
            rotations_float32,
            _CHAIN_ORIENTATIONS.astype(np.float64),
            rig,
        )
    )
    self.assertIs(enp.get_np_module(result_numpy_float64_orientations), xnp)
    self.assertEqual(
        result_numpy_float64_orientations.dtype, transforms_float32.dtype
    )
    np.testing.assert_allclose(
        np.asarray(result_numpy_float64_orientations),
        np.asarray(result_same),
        atol=1e-6,
    )

  @parameterized.named_parameters(
      ('numpy', np, np.float64),
      ('tensorflow', enp.lazy.tnp, tf.float64),
      ('pytorch', enp.lazy.torch, torch.float64),
  )
  def test_float64_inputs_preserve_dtype(
      self, xnp: enp.NpModule, float64_dtype: npt.DTypeLike | torch.dtype
  ) -> None:
    rig = _make_chain_rig()
    transforms_numpy, rotations_numpy, _ = _random_chain_pose(
        seed=4, batch_shape=(2,)
    )
    expected_float32 = gnm_deformation_rig.deformation_joint_transforms_world(
        transforms_numpy, rotations_numpy, _CHAIN_ORIENTATIONS, rig
    )
    transforms_float64 = _to_backend_array(
        transforms_numpy.astype(np.float64), xnp, dtype=float64_dtype
    )
    rotations_float64 = _to_backend_array(
        rotations_numpy.astype(np.float64), xnp, dtype=float64_dtype
    )

    result_float64 = gnm_deformation_rig.deformation_joint_transforms_world(
        transforms_float64,
        rotations_float64,
        _CHAIN_ORIENTATIONS,
        rig,
    )
    self.assertIs(enp.get_np_module(result_float64), xnp)
    self.assertEqual(result_float64.dtype, float64_dtype)
    np.testing.assert_allclose(
        np.asarray(result_float64), expected_float32, atol=1e-6
    )

  @parameterized.named_parameters(*_XNP_BACKENDS)
  def test_inputs_are_not_modified(self, xnp: enp.NpModule) -> None:
    rig = _make_chain_rig()
    transforms_original, rotations_original, _ = _random_chain_pose(
        seed=50, batch_shape=(2,)
    )
    orientations_original = _CHAIN_ORIENTATIONS.copy()
    control_indices_original = rig.control_joint_indices.copy()
    driver_indices_original = rig.twist_driver_indices.copy()
    fractions_original = rig.twist_fractions.copy()

    transforms = _to_backend_array(transforms_original.copy(), xnp)
    rotations = _to_backend_array(rotations_original.copy(), xnp)
    orientations = _to_backend_array(orientations_original.copy(), xnp)

    _ = gnm_deformation_rig.deformation_joint_transforms_world(
        transforms, rotations, orientations, rig
    )
    _ = gnm_deformation_rig.deformation_joint_transforms_world(
        transforms, rotations, None, rig.without_twist()
    )

    np.testing.assert_array_equal(np.asarray(transforms), transforms_original)
    np.testing.assert_array_equal(np.asarray(rotations), rotations_original)
    np.testing.assert_array_equal(
        np.asarray(orientations), orientations_original
    )
    np.testing.assert_array_equal(
        rig.control_joint_indices, control_indices_original
    )
    np.testing.assert_array_equal(
        rig.twist_driver_indices, driver_indices_original
    )
    np.testing.assert_array_equal(rig.twist_fractions, fractions_original)

  def test_jax_jit_matches_eager_and_gradients_match_finite_differences(
      self,
  ) -> None:
    rig = _make_chain_rig()
    orientations_jax = jnp.asarray(_CHAIN_ORIENTATIONS)
    transforms_numpy, rotations_numpy, _ = _random_chain_pose(
        seed=20, batch_shape=(2,)
    )
    transforms_jax = jnp.asarray(transforms_numpy)
    rotations_jax = jnp.asarray(rotations_numpy)

    eager = gnm_deformation_rig.deformation_joint_transforms_world(
        transforms_jax, rotations_jax, orientations_jax, rig
    )
    jitted = jax.jit(
        lambda transforms, rotations: (
            gnm_deformation_rig.deformation_joint_transforms_world(
                transforms, rotations, orientations_jax, rig
            )
        )
    )(transforms_jax, rotations_jax)
    jitted_numpy_orientations = jax.jit(
        lambda transforms, rotations: (
            gnm_deformation_rig.deformation_joint_transforms_world(
                transforms, rotations, _CHAIN_ORIENTATIONS, rig
            )
        )
    )(transforms_jax, rotations_jax)
    self.assertIs(enp.get_np_module(jitted), jnp)
    self.assertEqual(jitted.dtype, jnp.float32)
    np.testing.assert_allclose(
        np.asarray(jitted), np.asarray(eager), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(jitted_numpy_orientations),
        np.asarray(eager),
        rtol=1e-6,
        atol=1e-6,
    )

    loss_weights_numpy = (
        np.random.default_rng(seed=21)
        .normal(size=(2, 6, 4, 4))
        .astype(np.float32)
    )
    loss_weights_jax = jnp.asarray(loss_weights_numpy)
    zero_rotations_numpy = np.zeros((2, 4, 3), dtype=np.float32)
    zero_transforms_numpy = gnm_common.joint_transforms_world(
        joints=np.broadcast_to(_CHAIN_JOINT_POSITIONS, (2, 4, 3)).copy(),
        rotations=zero_rotations_numpy,
        translation=np.zeros((2, 3), dtype=np.float32),
        joint_parent_indices=_CHAIN_PARENT_INDICES,
    )
    zero_transforms_jax = jnp.asarray(zero_transforms_numpy)
    zero_rotations_jax = jnp.asarray(zero_rotations_numpy)

    def weighted_loss(transforms, rotations):
      output = gnm_deformation_rig.deformation_joint_transforms_world(
          transforms, rotations, _CHAIN_ORIENTATIONS, rig
      )
      return jnp.sum(loss_weights_jax * output)

    gradient_transforms_zero, gradient_rotations_zero = jax.jit(
        jax.grad(weighted_loss, argnums=(0, 1))
    )(zero_transforms_jax, zero_rotations_jax)
    self.assertTrue(np.all(np.isfinite(np.asarray(gradient_transforms_zero))))
    self.assertTrue(np.all(np.isfinite(np.asarray(gradient_rotations_zero))))
    expected_zero_rotation_gradient = (
        _central_finite_difference_rotations_gradient(
            zero_transforms_numpy,
            zero_rotations_numpy,
            _CHAIN_ORIENTATIONS,
            rig,
            loss_weights_numpy,
        )
    )
    np.testing.assert_allclose(
        np.asarray(gradient_rotations_zero),
        expected_zero_rotation_gradient,
        rtol=1e-3,
        atol=1e-4,
    )

    gradient_transforms_random, gradient_rotations_random = jax.jit(
        jax.grad(weighted_loss, argnums=(0, 1))
    )(transforms_jax, rotations_jax)
    self.assertTrue(np.all(np.isfinite(np.asarray(gradient_transforms_random))))
    self.assertTrue(np.all(np.isfinite(np.asarray(gradient_rotations_random))))
    expected_random_rotation_gradient = (
        _central_finite_difference_rotations_gradient(
            transforms_numpy,
            rotations_numpy,
            _CHAIN_ORIENTATIONS,
            rig,
            loss_weights_numpy,
        )
    )
    np.testing.assert_allclose(
        np.asarray(gradient_rotations_random),
        expected_random_rotation_gradient,
        rtol=1e-3,
        atol=1e-4,
    )

  @parameterized.named_parameters(('graph', False), ('xla_jit_compile', True))
  def test_tensorflow_tf_function_matches_eager_and_gradients_without_warnings(
      self, jit_compile: bool
  ) -> None:
    rig = _make_chain_rig()
    orientations_tensorflow = tf.constant(_CHAIN_ORIENTATIONS, dtype=tf.float32)
    loss_weights_numpy = (
        np.random.default_rng(seed=30)
        .normal(size=(2, 6, 4, 4))
        .astype(np.float32)
    )
    loss_weights_tensorflow = tf.constant(loss_weights_numpy, dtype=tf.float32)

    zero_rotations_numpy = np.zeros((2, 4, 3), dtype=np.float32)
    zero_transforms_numpy = gnm_common.joint_transforms_world(
        joints=np.broadcast_to(_CHAIN_JOINT_POSITIONS, (2, 4, 3)).copy(),
        rotations=zero_rotations_numpy,
        translation=np.zeros((2, 3), dtype=np.float32),
        joint_parent_indices=_CHAIN_PARENT_INDICES,
    )
    zero_transforms_tensorflow = tf.constant(
        zero_transforms_numpy, dtype=tf.float32
    )
    zero_rotations_tensorflow = tf.constant(
        zero_rotations_numpy, dtype=tf.float32
    )

    random_transforms_numpy, random_rotations_numpy, _ = _random_chain_pose(
        seed=31, batch_shape=(2,)
    )
    random_transforms_tensorflow = tf.constant(
        random_transforms_numpy, dtype=tf.float32
    )
    random_rotations_tensorflow = tf.constant(
        random_rotations_numpy, dtype=tf.float32
    )
    eager_zero = gnm_deformation_rig.deformation_joint_transforms_world(
        zero_transforms_tensorflow,
        zero_rotations_tensorflow,
        orientations_tensorflow,
        rig,
    )
    eager_random = gnm_deformation_rig.deformation_joint_transforms_world(
        random_transforms_tensorflow,
        random_rotations_tensorflow,
        orientations_tensorflow,
        rig,
    )

    @tf.function(jit_compile=jit_compile)
    def evaluate_and_gradients(
        transforms_input, rotations_input, orientations_input
    ):
      with tf.GradientTape() as tape:
        tape.watch([transforms_input, rotations_input])
        output = gnm_deformation_rig.deformation_joint_transforms_world(
            transforms_input, rotations_input, orientations_input, rig
        )
        loss = tf.reduce_sum(loss_weights_tensorflow * output)
      gradient_transforms, gradient_rotations = tape.gradient(
          loss, [transforms_input, rotations_input]
      )
      return output, gradient_transforms, gradient_rotations

    @tf.function(jit_compile=jit_compile)
    def evaluate_with_numpy_orientations(transforms_input, rotations_input):
      with tf.GradientTape() as tape:
        tape.watch([transforms_input, rotations_input])
        output = gnm_deformation_rig.deformation_joint_transforms_world(
            transforms_input, rotations_input, _CHAIN_ORIENTATIONS, rig
        )
        loss = tf.reduce_sum(loss_weights_tensorflow * output)
      gradient_transforms, gradient_rotations = tape.gradient(
          loss, [transforms_input, rotations_input]
      )
      return output, gradient_transforms, gradient_rotations

    with self.assertNoLogs(level='WARNING'):
      zero_output, zero_gradient_transforms, zero_gradient_rotations = (
          evaluate_and_gradients(
              zero_transforms_tensorflow,
              zero_rotations_tensorflow,
              orientations_tensorflow,
          )
      )
      (
          zero_output_numpy_orientations,
          zero_gradient_transforms_numpy_orientations,
          zero_gradient_rotations_numpy_orientations,
      ) = evaluate_with_numpy_orientations(
          zero_transforms_tensorflow, zero_rotations_tensorflow
      )
      random_output, random_gradient_transforms, random_gradient_rotations = (
          evaluate_and_gradients(
              random_transforms_tensorflow,
              random_rotations_tensorflow,
              orientations_tensorflow,
          )
      )
      random_output_numpy_orientations, _, _ = evaluate_with_numpy_orientations(
          random_transforms_tensorflow, random_rotations_tensorflow
      )

    self.assertIs(enp.get_np_module(zero_output), enp.lazy.tnp)
    self.assertEqual(zero_output.dtype, tf.float32)
    np.testing.assert_allclose(
        zero_output.numpy(), eager_zero.numpy(), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        zero_output_numpy_orientations.numpy(),
        eager_zero.numpy(),
        rtol=1e-6,
        atol=1e-6,
    )
    self.assertIsNotNone(zero_gradient_transforms)
    self.assertIsNotNone(zero_gradient_rotations)
    self.assertIsNotNone(zero_gradient_transforms_numpy_orientations)
    self.assertIsNotNone(zero_gradient_rotations_numpy_orientations)
    for gradient in (
        zero_gradient_transforms,
        zero_gradient_rotations,
        zero_gradient_transforms_numpy_orientations,
        zero_gradient_rotations_numpy_orientations,
    ):
      self.assertTrue(np.all(np.isfinite(gradient.numpy())))
    expected_zero_rotation_gradient = (
        _central_finite_difference_rotations_gradient(
            zero_transforms_numpy,
            zero_rotations_numpy,
            _CHAIN_ORIENTATIONS,
            rig,
            loss_weights_numpy,
        )
    )
    np.testing.assert_allclose(
        zero_gradient_rotations.numpy(),
        expected_zero_rotation_gradient,
        rtol=1e-3,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        zero_gradient_rotations_numpy_orientations.numpy(),
        expected_zero_rotation_gradient,
        rtol=1e-3,
        atol=1e-4,
    )

    np.testing.assert_allclose(
        random_output.numpy(), eager_random.numpy(), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        random_output_numpy_orientations.numpy(),
        eager_random.numpy(),
        rtol=1e-6,
        atol=1e-6,
    )
    self.assertIsNotNone(random_gradient_transforms)
    self.assertIsNotNone(random_gradient_rotations)
    self.assertTrue(np.all(np.isfinite(random_gradient_transforms.numpy())))
    self.assertTrue(np.all(np.isfinite(random_gradient_rotations.numpy())))
    expected_random_rotation_gradient = (
        _central_finite_difference_rotations_gradient(
            random_transforms_numpy,
            random_rotations_numpy,
            _CHAIN_ORIENTATIONS,
            rig,
            loss_weights_numpy,
        )
    )
    np.testing.assert_allclose(
        random_gradient_rotations.numpy(),
        expected_random_rotation_gradient,
        rtol=1e-3,
        atol=1e-4,
    )

  @parameterized.named_parameters(('graph', False), ('xla_jit_compile', True))
  def test_tensorflow_variable_rotations_match_eager_with_finite_gradients(
      self, jit_compile: bool
  ) -> None:
    rig = _make_chain_rig()
    orientations_tensorflow = tf.constant(_CHAIN_ORIENTATIONS, dtype=tf.float32)
    loss_weights_numpy = (
        np.random.default_rng(seed=32)
        .normal(size=(2, 6, 4, 4))
        .astype(np.float32)
    )
    loss_weights_tensorflow = tf.constant(loss_weights_numpy, dtype=tf.float32)

    zero_rotations_numpy = np.zeros((2, 4, 3), dtype=np.float32)
    zero_transforms_numpy = gnm_common.joint_transforms_world(
        joints=np.broadcast_to(_CHAIN_JOINT_POSITIONS, (2, 4, 3)).copy(),
        rotations=zero_rotations_numpy,
        translation=np.zeros((2, 3), dtype=np.float32),
        joint_parent_indices=_CHAIN_PARENT_INDICES,
    )
    zero_transforms_tensorflow = tf.constant(
        zero_transforms_numpy, dtype=tf.float32
    )
    zero_rotations_variable = tf.Variable(
        zero_rotations_numpy, dtype=tf.float32
    )
    expected_zero = gnm_deformation_rig.deformation_joint_transforms_world(
        zero_transforms_tensorflow,
        tf.constant(zero_rotations_numpy, dtype=tf.float32),
        orientations_tensorflow,
        rig,
    )

    random_transforms_numpy, random_rotations_numpy, _ = _random_chain_pose(
        seed=33, batch_shape=(2,)
    )
    random_transforms_tensorflow = tf.constant(
        random_transforms_numpy, dtype=tf.float32
    )
    random_rotations_variable = tf.Variable(
        random_rotations_numpy, dtype=tf.float32
    )
    expected_random = gnm_deformation_rig.deformation_joint_transforms_world(
        random_transforms_tensorflow,
        tf.constant(random_rotations_numpy, dtype=tf.float32),
        orientations_tensorflow,
        rig,
    )

    eager_from_variable = (
        gnm_deformation_rig.deformation_joint_transforms_world(
            random_transforms_tensorflow,
            random_rotations_variable,
            _CHAIN_ORIENTATIONS,
            rig,
        )
    )
    self.assertIs(enp.get_np_module(eager_from_variable), enp.lazy.tnp)
    self.assertEqual(eager_from_variable.dtype, tf.float32)
    np.testing.assert_allclose(
        eager_from_variable.numpy(),
        expected_random.numpy(),
        rtol=1e-6,
        atol=1e-6,
    )

    @tf.function(jit_compile=jit_compile)
    def trace_variables():
      with tf.GradientTape() as tape_zero:
        tape_zero.watch(zero_transforms_tensorflow)
        zero_output = gnm_deformation_rig.deformation_joint_transforms_world(
            zero_transforms_tensorflow,
            zero_rotations_variable,
            _CHAIN_ORIENTATIONS,
            rig,
        )
        zero_loss = tf.reduce_sum(loss_weights_tensorflow * zero_output)
      zero_gradient_transforms, zero_gradient_rotations = tape_zero.gradient(
          zero_loss, [zero_transforms_tensorflow, zero_rotations_variable]
      )

      with tf.GradientTape() as tape_random:
        tape_random.watch(random_transforms_tensorflow)
        random_output = gnm_deformation_rig.deformation_joint_transforms_world(
            random_transforms_tensorflow,
            random_rotations_variable,
            orientations_tensorflow,
            rig,
        )
        random_loss = tf.reduce_sum(loss_weights_tensorflow * random_output)
      random_gradient_transforms, random_gradient_rotations = (
          tape_random.gradient(
              random_loss,
              [random_transforms_tensorflow, random_rotations_variable],
          )
      )
      return (
          zero_output,
          zero_gradient_transforms,
          zero_gradient_rotations,
          random_output,
          random_gradient_transforms,
          random_gradient_rotations,
      )

    with self.assertNoLogs(level='WARNING'):
      (
          zero_output,
          zero_gradient_transforms,
          zero_gradient_rotations,
          random_output,
          random_gradient_transforms,
          random_gradient_rotations,
      ) = trace_variables()

    self.assertEqual(zero_output.dtype, tf.float32)
    np.testing.assert_allclose(
        zero_output.numpy(), expected_zero.numpy(), rtol=1e-6, atol=1e-6
    )
    self.assertIsNotNone(zero_gradient_transforms)
    self.assertIsNotNone(zero_gradient_rotations)
    self.assertIsNotNone(random_gradient_transforms)
    self.assertIsNotNone(random_gradient_rotations)
    for gradient in (
        zero_gradient_transforms,
        zero_gradient_rotations,
        random_gradient_transforms,
        random_gradient_rotations,
    ):
      self.assertTrue(np.all(np.isfinite(gradient.numpy())))
    expected_zero_rotation_gradient = (
        _central_finite_difference_rotations_gradient(
            zero_transforms_numpy,
            zero_rotations_numpy,
            _CHAIN_ORIENTATIONS,
            rig,
            loss_weights_numpy,
        )
    )
    np.testing.assert_allclose(
        zero_gradient_rotations.numpy(),
        expected_zero_rotation_gradient,
        rtol=1e-3,
        atol=1e-4,
    )
    expected_random_rotation_gradient = (
        _central_finite_difference_rotations_gradient(
            random_transforms_numpy,
            random_rotations_numpy,
            _CHAIN_ORIENTATIONS,
            rig,
            loss_weights_numpy,
        )
    )
    np.testing.assert_allclose(
        random_gradient_rotations.numpy(),
        expected_random_rotation_gradient,
        rtol=1e-3,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        random_output.numpy(), expected_random.numpy(), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_array_equal(
        zero_rotations_variable.numpy(), zero_rotations_numpy
    )
    np.testing.assert_array_equal(
        random_rotations_variable.numpy(), random_rotations_numpy
    )

  @parameterized.named_parameters(('graph', False), ('xla_jit_compile', True))
  def test_tensorflow_open_batch_dimensions_match_eager_with_finite_gradients(
      self, jit_compile: bool
  ) -> None:
    rig = _make_chain_rig()
    rig_no_twist = rig.without_twist()
    orientations_tensorflow = tf.constant(_CHAIN_ORIENTATIONS, dtype=tf.float32)
    loss_weights_numpy = (
        np.random.default_rng(seed=42).normal(size=(6, 4, 4)).astype(np.float32)
    )
    loss_weights_tensorflow = tf.constant(loss_weights_numpy, dtype=tf.float32)

    @tf.function(
        jit_compile=jit_compile,
        input_signature=[
            tf.TensorSpec([None, 4, 4, 4], tf.float32),
            tf.TensorSpec([None, 4, 3], tf.float32),
        ],
    )
    def open_1d_batch(transforms_input, rotations_input):
      with tf.GradientTape() as tape:
        tape.watch([transforms_input, rotations_input])
        output = gnm_deformation_rig.deformation_joint_transforms_world(
            transforms_input, rotations_input, _CHAIN_ORIENTATIONS, rig
        )
        loss = tf.reduce_sum(loss_weights_tensorflow * output)
      gradient_transforms, gradient_rotations = tape.gradient(
          loss, [transforms_input, rotations_input]
      )
      return output, gradient_transforms, gradient_rotations

    @tf.function(
        jit_compile=jit_compile,
        input_signature=[
            tf.TensorSpec([None, None, 4, 4, 4], tf.float32),
            tf.TensorSpec([None, None, 4, 3], tf.float32),
        ],
    )
    def open_2d_batch(transforms_input, rotations_input):
      return gnm_deformation_rig.deformation_joint_transforms_world(
          transforms_input, rotations_input, orientations_tensorflow, rig
      )

    @tf.function(
        jit_compile=jit_compile,
        input_signature=[
            tf.TensorSpec([None, 4, 4, 4], tf.float32),
            tf.TensorSpec([None, 4, 3], tf.float32),
        ],
    )
    def open_1d_no_twist(transforms_input, rotations_input):
      return gnm_deformation_rig.deformation_joint_transforms_world(
          transforms_input, rotations_input, None, rig_no_twist
      )

    transforms_1d_numpy, rotations_1d_numpy, _ = _random_chain_pose(
        seed=40, batch_shape=(3,)
    )
    rotations_1d_numpy[0] = 0.0
    transforms_1d_numpy[0] = gnm_common.joint_transforms_world(
        joints=_CHAIN_JOINT_POSITIONS,
        rotations=rotations_1d_numpy[0],
        translation=np.zeros((3,), dtype=np.float32),
        joint_parent_indices=_CHAIN_PARENT_INDICES,
    )
    transforms_1d_tensorflow = tf.constant(
        transforms_1d_numpy, dtype=tf.float32
    )
    rotations_1d_tensorflow = tf.constant(rotations_1d_numpy, dtype=tf.float32)

    transforms_2d_numpy, rotations_2d_numpy, _ = _random_chain_pose(
        seed=41, batch_shape=(2, 3)
    )
    transforms_2d_tensorflow = tf.constant(
        transforms_2d_numpy, dtype=tf.float32
    )
    rotations_2d_tensorflow = tf.constant(rotations_2d_numpy, dtype=tf.float32)

    with self.assertNoLogs(level='WARNING'):
      output_1d, gradient_1d_transforms, gradient_1d_rotations = open_1d_batch(
          transforms_1d_tensorflow, rotations_1d_tensorflow
      )
      output_2d = open_2d_batch(
          transforms_2d_tensorflow, rotations_2d_tensorflow
      )
      output_1d_no_twist = open_1d_no_twist(
          transforms_1d_tensorflow, rotations_1d_tensorflow
      )

    self.assertEqual(output_1d.dtype, tf.float32)
    self.assertEqual(tuple(output_1d.shape), (3, 6, 4, 4))
    np.testing.assert_allclose(
        output_1d.numpy(),
        gnm_deformation_rig.deformation_joint_transforms_world(
            transforms_1d_tensorflow,
            rotations_1d_tensorflow,
            orientations_tensorflow,
            rig,
        ).numpy(),
        rtol=1e-6,
        atol=1e-6,
    )
    self.assertIsNotNone(gradient_1d_transforms)
    self.assertIsNotNone(gradient_1d_rotations)
    self.assertTrue(np.all(np.isfinite(gradient_1d_transforms.numpy())))
    self.assertTrue(np.all(np.isfinite(gradient_1d_rotations.numpy())))
    expected_1d_rotation_gradient = (
        _central_finite_difference_rotations_gradient(
            transforms_1d_numpy,
            rotations_1d_numpy,
            _CHAIN_ORIENTATIONS,
            rig,
            loss_weights_numpy,
        )
    )
    np.testing.assert_allclose(
        gradient_1d_rotations.numpy(),
        expected_1d_rotation_gradient,
        rtol=1e-3,
        atol=1e-4,
    )

    self.assertEqual(output_2d.dtype, tf.float32)
    self.assertEqual(tuple(output_2d.shape), (2, 3, 6, 4, 4))
    np.testing.assert_allclose(
        output_2d.numpy(),
        gnm_deformation_rig.deformation_joint_transforms_world(
            transforms_2d_tensorflow,
            rotations_2d_tensorflow,
            orientations_tensorflow,
            rig,
        ).numpy(),
        rtol=1e-6,
        atol=1e-6,
    )

    self.assertEqual(output_1d_no_twist.dtype, tf.float32)
    self.assertEqual(tuple(output_1d_no_twist.shape), (3, 6, 4, 4))
    np.testing.assert_array_equal(
        output_1d_no_twist.numpy(),
        transforms_1d_numpy[:, rig_no_twist.control_joint_indices, :, :],
    )

  @parameterized.named_parameters(
      (
          'tensor_orientations',
          lambda: torch.tensor(_CHAIN_ORIENTATIONS, dtype=torch.float32),
      ),
      ('numpy_orientations', lambda: _CHAIN_ORIENTATIONS),
  )
  def test_pytorch_forward_matches_numpy(
      self, make_orientations: Callable[[], torch.Tensor | np.ndarray]
  ) -> None:
    rig = _make_chain_rig()
    transforms_numpy, rotations_numpy, _ = _random_chain_pose(
        seed=20, batch_shape=(2,)
    )
    transforms_torch = torch.tensor(transforms_numpy, dtype=torch.float32)
    rotations_torch = torch.tensor(rotations_numpy, dtype=torch.float32)
    expected_numpy = gnm_deformation_rig.deformation_joint_transforms_world(
        transforms_numpy, rotations_numpy, _CHAIN_ORIENTATIONS, rig
    )

    output = gnm_deformation_rig.deformation_joint_transforms_world(
        transforms_torch, rotations_torch, make_orientations(), rig
    )
    self.assertIs(enp.get_np_module(output), torch)
    self.assertEqual(output.dtype, torch.float32)
    self.assertEqual(output.device, transforms_torch.device)
    self.assertEqual(tuple(output.shape), (2, 6, 4, 4))
    np.testing.assert_allclose(
        output.detach().numpy(), expected_numpy, atol=1e-6
    )

  @parameterized.product(
      make_pose=(
          lambda: (
              gnm_common.joint_transforms_world(
                  joints=np.broadcast_to(
                      _CHAIN_JOINT_POSITIONS, (2, 4, 3)
                  ).copy(),
                  rotations=np.zeros((2, 4, 3), dtype=np.float32),
                  translation=np.zeros((2, 3), dtype=np.float32),
                  joint_parent_indices=_CHAIN_PARENT_INDICES,
              ),
              np.zeros((2, 4, 3), dtype=np.float32),
          ),
          lambda: _random_chain_pose(seed=20, batch_shape=(2,))[:2],
      ),
      make_orientations=(
          lambda: torch.tensor(_CHAIN_ORIENTATIONS, dtype=torch.float32),
          lambda: _CHAIN_ORIENTATIONS,
      ),
  )
  def test_pytorch_autograd_gradients_match_finite_differences(
      self,
      make_pose: Callable[[], tuple[np.ndarray, np.ndarray]],
      make_orientations: Callable[[], torch.Tensor | np.ndarray],
  ) -> None:
    rig = _make_chain_rig()
    pose_transforms, pose_rotations = make_pose()
    loss_weights_numpy = (
        np.random.default_rng(seed=21)
        .normal(size=(2, 6, 4, 4))
        .astype(np.float32)
    )
    loss_weights_torch = torch.tensor(loss_weights_numpy, dtype=torch.float32)
    expected_rotation_gradient = _central_finite_difference_rotations_gradient(
        pose_transforms,
        pose_rotations,
        _CHAIN_ORIENTATIONS,
        rig,
        loss_weights_numpy,
    )

    transforms_input = torch.tensor(
        pose_transforms, dtype=torch.float32, requires_grad=True
    )
    rotations_input = torch.tensor(
        pose_rotations, dtype=torch.float32, requires_grad=True
    )
    output = gnm_deformation_rig.deformation_joint_transforms_world(
        transforms_input, rotations_input, make_orientations(), rig
    )
    (loss_weights_torch * output).sum().backward()
    self.assertIsNotNone(transforms_input.grad)
    self.assertIsNotNone(rotations_input.grad)
    self.assertEqual(transforms_input.grad.device, transforms_input.device)
    self.assertEqual(rotations_input.grad.device, rotations_input.device)
    transforms_gradient_numpy = transforms_input.grad.detach().numpy()
    rotations_gradient_numpy = rotations_input.grad.detach().numpy()
    self.assertTrue(np.all(np.isfinite(transforms_gradient_numpy)))
    self.assertTrue(np.all(np.isfinite(rotations_gradient_numpy)))
    np.testing.assert_allclose(
        rotations_gradient_numpy,
        expected_rotation_gradient,
        rtol=1e-3,
        atol=1e-4,
    )

  def test_pytorch_tensor_orientations_preserve_autograd(self) -> None:
    rig = _make_chain_rig()
    transforms_numpy, rotations_numpy, _ = _random_chain_pose(
        seed=20, batch_shape=(2,)
    )
    loss_weights_torch = torch.tensor(
        np.random.default_rng(seed=21)
        .normal(size=(2, 6, 4, 4))
        .astype(np.float32),
        dtype=torch.float32,
    )
    orientations_with_grad = torch.tensor(
        _CHAIN_ORIENTATIONS, dtype=torch.float32, requires_grad=True
    )
    output = gnm_deformation_rig.deformation_joint_transforms_world(
        torch.tensor(transforms_numpy, dtype=torch.float32),
        torch.tensor(rotations_numpy, dtype=torch.float32),
        orientations_with_grad,
        rig,
    )
    (loss_weights_torch * output).sum().backward()
    self.assertIsNotNone(orientations_with_grad.grad)
    self.assertTrue(
        np.all(np.isfinite(orientations_with_grad.grad.detach().numpy()))
    )

  @parameterized.named_parameters(
      ('none_orientations', lambda: None),
      ('numpy_orientations', lambda: _CHAIN_ORIENTATIONS),
      (
          'tensor_orientations',
          lambda: torch.tensor(_CHAIN_ORIENTATIONS, dtype=torch.float32),
      ),
  )
  def test_pytorch_helper_rig_without_drivers_matches_gathered_gradients(
      self, make_orientations: Callable[[], torch.Tensor | np.ndarray | None]
  ) -> None:
    rig = _make_chain_rig().without_twist()
    transforms_numpy, rotations_numpy, _ = _random_chain_pose(
        seed=62, batch_shape=(2,)
    )
    loss_weights_numpy = (
        np.random.default_rng(seed=63)
        .normal(size=(2, 6, 4, 4))
        .astype(np.float32)
    )
    loss_weights_torch = torch.tensor(loss_weights_numpy, dtype=torch.float32)
    expected_output = transforms_numpy[:, rig.control_joint_indices, :, :]
    expected_transforms_gradient = np.zeros_like(transforms_numpy)
    for row_index, control_index in enumerate(rig.control_joint_indices):
      expected_transforms_gradient[:, int(control_index)] += loss_weights_numpy[
          :, row_index
      ]

    transforms = torch.tensor(
        transforms_numpy, dtype=torch.float32, requires_grad=True
    )
    rotations = torch.tensor(
        rotations_numpy, dtype=torch.float32, requires_grad=True
    )
    output = gnm_deformation_rig.deformation_joint_transforms_world(
        transforms, rotations, make_orientations(), rig
    )
    self.assertIs(enp.get_np_module(output), torch)
    self.assertEqual(output.dtype, torch.float32)
    self.assertEqual(output.device, transforms.device)
    self.assertEqual(tuple(output.shape), expected_output.shape)
    self.assertTrue(output.requires_grad)
    np.testing.assert_array_equal(output.detach().numpy(), expected_output)

    (loss_weights_torch * output).sum().backward()
    self.assertIsNotNone(transforms.grad)
    self.assertEqual(transforms.grad.device, transforms.device)
    np.testing.assert_allclose(
        transforms.grad.detach().numpy(),
        expected_transforms_gradient,
        atol=1e-6,
    )
    self.assertIsNone(rotations.grad)

  @parameterized.named_parameters(
      dict(
          testcase_name='float64_inputs_float32_numpy_orientations',
          inputs_torch_dtype=torch.float64,
          inputs_numpy_dtype=np.float64,
          orientations_xnp=np,
          orientations_numpy_dtype=np.float32,
          atol=1e-12,
      ),
      dict(
          testcase_name='float64_inputs_float64_tensor_orientations',
          inputs_torch_dtype=torch.float64,
          inputs_numpy_dtype=np.float64,
          orientations_xnp=enp.lazy.torch,
          orientations_numpy_dtype=np.float64,
          atol=1e-12,
      ),
      dict(
          testcase_name='float64_inputs_float64_numpy_orientations',
          inputs_torch_dtype=torch.float64,
          inputs_numpy_dtype=np.float64,
          orientations_xnp=np,
          orientations_numpy_dtype=np.float64,
          atol=1e-12,
      ),
      dict(
          testcase_name='float32_inputs_float64_numpy_orientations',
          inputs_torch_dtype=torch.float32,
          inputs_numpy_dtype=np.float32,
          orientations_xnp=np,
          orientations_numpy_dtype=np.float64,
          atol=1e-6,
      ),
  )
  def test_pytorch_preserves_input_dtype_for_numpy_and_tensor_orientations(
      self,
      inputs_torch_dtype: torch.dtype,
      inputs_numpy_dtype: type[np.floating],
      orientations_xnp: enp.NpModule,
      orientations_numpy_dtype: type[np.floating],
      atol: float,
  ) -> None:
    rig = _make_chain_rig()
    transforms_float32, rotations_float32, _ = _random_chain_pose(
        seed=60, batch_shape=(2,)
    )
    transforms_numpy = transforms_float32.astype(inputs_numpy_dtype)
    rotations_numpy = rotations_float32.astype(inputs_numpy_dtype)
    orientations_numpy = _CHAIN_ORIENTATIONS.astype(orientations_numpy_dtype)
    expected = gnm_deformation_rig.deformation_joint_transforms_world(
        transforms_numpy, rotations_numpy, orientations_numpy, rig
    )

    transforms = torch.tensor(transforms_numpy, dtype=inputs_torch_dtype)
    rotations = torch.tensor(rotations_numpy, dtype=inputs_torch_dtype)
    orientations = _to_backend_array(orientations_numpy, orientations_xnp)

    result = gnm_deformation_rig.deformation_joint_transforms_world(
        transforms, rotations, orientations, rig
    )
    self.assertEqual(result.dtype, inputs_torch_dtype)
    self.assertEqual(result.device, transforms.device)
    np.testing.assert_allclose(result.numpy(), expected, atol=atol)

  @parameterized.named_parameters(
      ('numpy_orientations', lambda: _CHAIN_ORIENTATIONS),
      (
          'tensor_orientations',
          lambda: torch.tensor(_CHAIN_ORIENTATIONS, dtype=torch.bfloat16),
      ),
  )
  def test_pytorch_bfloat16_inputs_preserve_dtype_and_match_float32(
      self, make_orientations: Callable[[], torch.Tensor | np.ndarray]
  ) -> None:
    rig = _make_chain_rig()
    transforms_numpy, rotations_numpy, _ = _random_chain_pose(
        seed=65, batch_shape=(2,)
    )
    transforms = torch.tensor(transforms_numpy, dtype=torch.bfloat16)
    rotations = torch.tensor(rotations_numpy, dtype=torch.bfloat16)

    output = gnm_deformation_rig.deformation_joint_transforms_world(
        transforms, rotations, make_orientations(), rig
    )
    expected = gnm_deformation_rig.deformation_joint_transforms_world(
        transforms.to(torch.float32),
        rotations.to(torch.float32),
        _CHAIN_ORIENTATIONS,
        rig,
    )
    self.assertEqual(output.dtype, torch.bfloat16)
    self.assertEqual(output.device, transforms.device)
    self.assertEqual(tuple(output.shape), (2, 6, 4, 4))
    np.testing.assert_allclose(
        output.to(torch.float32).numpy(), expected.numpy(), atol=2e-2
    )

  @parameterized.named_parameters(
      ('float32_numpy_orientations', np.float32),
      ('float64_numpy_orientations', np.float64),
  )
  def test_pytorch_numpy_orientations_unchanged_with_requires_grad(
      self, orientations_dtype: type[np.floating]
  ) -> None:
    rig = _make_chain_rig()
    transforms_original, rotations_original, _ = _random_chain_pose(
        seed=61, batch_shape=(2,)
    )
    orientations_original = _CHAIN_ORIENTATIONS.astype(orientations_dtype)
    control_indices_original = rig.control_joint_indices.copy()
    driver_indices_original = rig.twist_driver_indices.copy()
    fractions_original = rig.twist_fractions.copy()

    transforms = torch.tensor(
        transforms_original.copy(), dtype=torch.float32, requires_grad=True
    )
    rotations = torch.tensor(
        rotations_original.copy(), dtype=torch.float32, requires_grad=True
    )
    orientations_numpy = orientations_original.copy()
    output = gnm_deformation_rig.deformation_joint_transforms_world(
        transforms, rotations, orientations_numpy, rig
    )
    output.sum().backward()

    self.assertIsInstance(orientations_numpy, np.ndarray)
    self.assertEqual(orientations_numpy.dtype, orientations_original.dtype)
    self.assertEqual(orientations_numpy.shape, orientations_original.shape)
    np.testing.assert_array_equal(orientations_numpy, orientations_original)
    self.assertTrue(transforms.requires_grad)
    self.assertEqual(transforms.dtype, torch.float32)
    np.testing.assert_array_equal(
        transforms.detach().numpy(), transforms_original
    )
    self.assertTrue(rotations.requires_grad)
    self.assertEqual(rotations.dtype, torch.float32)
    np.testing.assert_array_equal(
        rotations.detach().numpy(), rotations_original
    )
    np.testing.assert_array_equal(
        rig.control_joint_indices, control_indices_original
    )
    np.testing.assert_array_equal(
        rig.twist_driver_indices, driver_indices_original
    )
    np.testing.assert_array_equal(rig.twist_fractions, fractions_original)

  def test_pytorch_tensor_orientations_unchanged_with_requires_grad(
      self,
  ) -> None:
    rig = _make_chain_rig()
    transforms_original, rotations_original, _ = _random_chain_pose(
        seed=61, batch_shape=(2,)
    )
    orientations_original = _CHAIN_ORIENTATIONS.copy()
    control_indices_original = rig.control_joint_indices.copy()
    driver_indices_original = rig.twist_driver_indices.copy()
    fractions_original = rig.twist_fractions.copy()

    transforms = torch.tensor(
        transforms_original.copy(), dtype=torch.float32, requires_grad=True
    )
    rotations = torch.tensor(
        rotations_original.copy(), dtype=torch.float32, requires_grad=True
    )
    orientations_tensor = torch.tensor(
        orientations_original.copy(), dtype=torch.float32
    )
    output = gnm_deformation_rig.deformation_joint_transforms_world(
        transforms, rotations, orientations_tensor, rig
    )
    output.sum().backward()

    self.assertEqual(orientations_tensor.dtype, torch.float32)
    self.assertEqual(orientations_tensor.device, transforms.device)
    self.assertFalse(orientations_tensor.requires_grad)
    self.assertIsNone(orientations_tensor.grad)
    np.testing.assert_array_equal(
        orientations_tensor.numpy(), orientations_original
    )
    self.assertTrue(transforms.requires_grad)
    np.testing.assert_array_equal(
        transforms.detach().numpy(), transforms_original
    )
    self.assertTrue(rotations.requires_grad)
    np.testing.assert_array_equal(
        rotations.detach().numpy(), rotations_original
    )
    np.testing.assert_array_equal(
        rig.control_joint_indices, control_indices_original
    )
    np.testing.assert_array_equal(
        rig.twist_driver_indices, driver_indices_original
    )
    np.testing.assert_array_equal(rig.twist_fractions, fractions_original)

  @parameterized.named_parameters(
      (
          'cuda_tensor_orientations',
          lambda: torch.tensor(
              _CHAIN_ORIENTATIONS, dtype=torch.float32, device='cuda'
          ),
      ),
      ('numpy_float32_orientations', lambda: _CHAIN_ORIENTATIONS),
      (
          'numpy_float64_orientations',
          lambda: _CHAIN_ORIENTATIONS.astype(np.float64),
      ),
  )
  def test_pytorch_cuda_with_twist_preserves_device_and_finite_gradients(
      self, make_orientations: Callable[[], torch.Tensor | np.ndarray]
  ) -> None:
    if not torch.cuda.is_available():
      self.skipTest('CUDA is not available.')

    rig = _make_chain_rig()
    transforms_numpy, rotations_numpy, _ = _random_chain_pose(
        seed=64, batch_shape=(2,)
    )
    expected_with_twist = (
        gnm_deformation_rig.deformation_joint_transforms_world(
            transforms_numpy, rotations_numpy, _CHAIN_ORIENTATIONS, rig
        )
    )
    transforms_cuda = torch.tensor(
        transforms_numpy,
        dtype=torch.float32,
        device='cuda',
        requires_grad=True,
    )
    rotations_cuda = torch.tensor(
        rotations_numpy,
        dtype=torch.float32,
        device='cuda',
        requires_grad=True,
    )

    result = gnm_deformation_rig.deformation_joint_transforms_world(
        transforms_cuda, rotations_cuda, make_orientations(), rig
    )
    self.assertEqual(result.device, transforms_cuda.device)
    self.assertEqual(result.device.type, 'cuda')
    self.assertEqual(result.dtype, torch.float32)
    np.testing.assert_allclose(
        result.detach().cpu().numpy(), expected_with_twist, atol=1e-6
    )
    result.sum().backward()
    self.assertIsNotNone(transforms_cuda.grad)
    self.assertEqual(transforms_cuda.grad.device, transforms_cuda.device)
    self.assertTrue(
        np.all(np.isfinite(transforms_cuda.grad.detach().cpu().numpy()))
    )
    self.assertIsNotNone(rotations_cuda.grad)
    self.assertEqual(rotations_cuda.grad.device, rotations_cuda.device)
    self.assertTrue(
        np.all(np.isfinite(rotations_cuda.grad.detach().cpu().numpy()))
    )

  @parameterized.named_parameters(
      ('none_orientations', lambda: None),
      (
          'cuda_tensor_orientations',
          lambda: torch.tensor(
              _CHAIN_ORIENTATIONS, dtype=torch.float32, device='cuda'
          ),
      ),
      ('numpy_float32_orientations', lambda: _CHAIN_ORIENTATIONS),
  )
  def test_pytorch_cuda_without_twist_preserves_device_and_finite_gradients(
      self, make_orientations: Callable[[], torch.Tensor | np.ndarray | None]
  ) -> None:
    if not torch.cuda.is_available():
      self.skipTest('CUDA is not available.')

    rig_no_twist = _make_chain_rig().without_twist()
    transforms_numpy, rotations_numpy, _ = _random_chain_pose(
        seed=64, batch_shape=(2,)
    )
    expected_without_twist = transforms_numpy[
        :, rig_no_twist.control_joint_indices, :, :
    ]
    transforms_cuda = torch.tensor(
        transforms_numpy,
        dtype=torch.float32,
        device='cuda',
        requires_grad=True,
    )
    rotations_cuda = torch.tensor(
        rotations_numpy,
        dtype=torch.float32,
        device='cuda',
        requires_grad=True,
    )

    result = gnm_deformation_rig.deformation_joint_transforms_world(
        transforms_cuda, rotations_cuda, make_orientations(), rig_no_twist
    )
    self.assertEqual(result.device, transforms_cuda.device)
    self.assertEqual(result.device.type, 'cuda')
    self.assertEqual(result.dtype, torch.float32)
    np.testing.assert_array_equal(
        result.detach().cpu().numpy(), expected_without_twist
    )
    result.sum().backward()
    self.assertIsNotNone(transforms_cuda.grad)
    self.assertEqual(transforms_cuda.grad.device, transforms_cuda.device)
    self.assertTrue(
        np.all(np.isfinite(transforms_cuda.grad.detach().cpu().numpy()))
    )
    self.assertIsNone(rotations_cuda.grad)


if __name__ == '__main__':
  absltest.main()
