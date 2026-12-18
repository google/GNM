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

from collections.abc import Callable
import dataclasses
from typing import NoReturn

from absl.testing import absltest
from absl.testing import parameterized
from etils import enp
from gnm.shape import gnm_deformation_rig
import jax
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

# Typed as a plain callable so tests can pass arguments the type checker would
# reject, to verify that the constructor rejects them at runtime.
_UNCHECKED_RIG_CONSTRUCTOR: Callable[  # pylint: disable=invalid-name
    ..., gnm_deformation_rig.DeformationRig
] = gnm_deformation_rig.DeformationRig


def _to_backend_array(
    array: np.ndarray,
    xnp: enp.NpModule,
) -> np.ndarray | jax.Array | tf.Tensor | torch.Tensor:
  """Converts a NumPy array to an array on the backend of `xnp`."""
  if enp.lazy.is_torch_xnp(xnp):
    return xnp.tensor(array, dtype=enp.lazy.as_torch_dtype(array.dtype))
  return xnp.asarray(array)


def _make_helper_rig(weights: object) -> gnm_deformation_rig.DeformationRig:
  return gnm_deformation_rig.DeformationRig(
      joint_names=_HELPER_JOINT_NAMES,
      skinning_weights=weights,
      control_joint_indices=_HELPER_CONTROL_INDICES,
      twist_driver_indices=_HELPER_TWIST_DRIVERS,
      twist_fractions=_HELPER_TWIST_FRACTIONS,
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
      ('control_wrong_shape', 'control_joint_indices', [[0, 1, 1]]),
      ('control_non_integer', 'control_joint_indices', [0.0, 1.0, 1.0]),
      (
          'control_int32_overflow',
          'control_joint_indices',
          np.array([0, 1, 2**32 + 1], dtype=np.int64),
      ),
      ('control_bad_prefix', 'control_joint_indices', [1, 0, 0]),
      ('control_negative_helper', 'control_joint_indices', [0, 1, -1]),
      ('control_helper_out_of_range', 'control_joint_indices', [0, 1, 3]),
      ('driver_wrong_length', 'twist_driver_indices', [-1, -1]),
      ('driver_non_integer', 'twist_driver_indices', [-1.0, -1.0, 0.5]),
      ('driver_negative_two', 'twist_driver_indices', [-1, -2, -1]),
      ('driver_out_of_range', 'twist_driver_indices', [-1, -1, 2]),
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
      ('wrong_row_count', np.zeros((5, 4), dtype=np.float32)),
      ('plain_object', object()),
      ('shape_none', _ObjectWithShape(None)),
      ('non_indexable_shape', _ObjectWithShape(42)),
      ('empty_tuple_shape', _ObjectWithShape(())),
  )
  def test_invalid_helper_weights_raises(self, bad_weights: object) -> None:
    with self.assertRaisesRegex(ValueError, 'skinning_weights'):
      _make_helper_rig(bad_weights)


if __name__ == '__main__':
  absltest.main()
