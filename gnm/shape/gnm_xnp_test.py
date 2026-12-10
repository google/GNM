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

"""Tests for gnm_xnp."""

from __future__ import annotations

import dataclasses
import typing

from absl.testing import absltest
from absl.testing import parameterized
from gnm.shape import gnm_data_schema
from gnm.shape import gnm_jax
from gnm.shape import gnm_numpy
from gnm.shape import gnm_pytorch
from gnm.shape import gnm_tensorflow
from gnm.shape import gnm_testing_factory_mixins
from gnm.shape import gnm_xnp
import numpy as np
import numpy.typing as npt
import tensorflow as tf


class PlaceholderGNM(
    gnm_testing_factory_mixins.GNMTestingFactoryMethodsMixin,
    gnm_numpy.GNM,
):
  """Concrete GNM subclass with testing factory methods."""


class _PlaceholderJaxGNM(
    gnm_testing_factory_mixins.GNMTestingFactoryMethodsMixin,
    gnm_jax.GNM,
):
  """JAX GNM subclass with testing factory methods."""


class _PlaceholderTensorFlowGNM(
    gnm_testing_factory_mixins.GNMTestingFactoryMethodsMixin,
    gnm_tensorflow.GNM,
):
  """TensorFlow GNM subclass with testing factory methods."""


class _PlaceholderPyTorchGNM(
    gnm_testing_factory_mixins.GNMTestingFactoryMethodsMixin,
    gnm_pytorch.GNM,
):
  """PyTorch GNM subclass with testing factory methods."""


_PlaceholderGNMClass = type[
    PlaceholderGNM
    | _PlaceholderJaxGNM
    | _PlaceholderTensorFlowGNM
    | _PlaceholderPyTorchGNM
]

_PLACEHOLDER_BACKENDS: tuple[tuple[str, _PlaceholderGNMClass], ...] = (
    ('numpy', PlaceholderGNM),
    ('jax', _PlaceholderJaxGNM),
    ('tensorflow', _PlaceholderTensorFlowGNM),
    ('pytorch', _PlaceholderPyTorchGNM),
)


def _hand_calculated_orientations() -> npt.NDArray[np.float32]:
  """Returns three 90-degree SO(3) joint orientation matrices (Z, X, Y)."""
  return np.array(
      [
          [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
          [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
          [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
      ],
      dtype=np.float32,
  )


def _make_oriented_placeholder(
    placeholder_class: _PlaceholderGNMClass,
    orientations: npt.NDArray[np.float32] | None,
) -> gnm_xnp.GNM:
  """Builds a three-joint placeholder GNM with the given joint orientations."""
  return placeholder_class.from_placeholder(
      template_joint_positions=np.zeros((3, 3), dtype=np.float32),
      joint_identity_basis=np.zeros((1, 3, 3), dtype=np.float32),
      joint_names=['root', 'spine', 'arm'],
      joint_parent_indices=np.array([0, 0, 1], dtype=np.int32),
      skinning_weights=np.array([[1.0], [0.0], [0.0]], dtype=np.float32),
      joint_regressor=np.zeros((3, 1), dtype=np.float32),
      pose_correctives_regressor=np.zeros((3 * 9, 3), dtype=np.float32),
      bone_aligned_template_joint_orientations=orientations,
  )


class GNMXnpTest(absltest.TestCase):

  def test_annotations_match_schema(self):
    expected_attributes = set(gnm_data_schema.GNM_DATA_ATTRIBUTES)
    actual_attributes = set(gnm_xnp.GNM.__annotations__.keys())
    self.assertEqual(actual_attributes, expected_attributes)

  def test_dataclass_fields_match_schema(self):
    expected_attributes = set(gnm_data_schema.GNM_DATA_ATTRIBUTES)
    actual_fields = {f.name for f in dataclasses.fields(gnm_xnp.GNM)}
    self.assertEqual(actual_fields, expected_attributes)

  def test_cannot_instantiate_abstract_gnm(self):
    with self.assertRaises(TypeError):
      gnm_xnp.GNM()  # pylint: disable=abstract-class-instantiated  # pyrefly: ignore[bad-instantiation]

  def test_cannot_instantiate_concrete_gnm_via_constructor(self):
    with self.assertRaises(TypeError):
      PlaceholderGNM()

  def test_to_numpy_data_dict_does_not_share_memory_with_instance(self):
    gnm = PlaceholderGNM.from_placeholder()
    data_dict = gnm.to_numpy_data_dict()

    data_dict['template_vertex_positions'][0, 0] = 1.0
    data_dict['quads'][0, 0] = 1
    data_dict['joint_parent_indices'][0] = 1
    data_dict['joint_names'].append('joint2')
    data_dict['vertex_group_names'].append('group2')

    np.testing.assert_array_equal(
        gnm.template_vertex_positions, np.zeros((1, 3))
    )
    np.testing.assert_array_equal(gnm.quads, np.zeros((1, 4)))
    np.testing.assert_array_equal(gnm.joint_parent_indices, [0])
    self.assertEqual(gnm.joint_names, ['joint1'])
    self.assertEqual(gnm.vertex_group_names, ['group1'])

  def test_from_gnm_does_not_share_memory_with_source_instance(self):
    source = PlaceholderGNM.from_placeholder()
    gnm = PlaceholderGNM.from_gnm(source)

    gnm.template_vertex_positions[0, 0] = 1.0
    gnm.quads[0, 0] = 1
    typing.cast(list[str], gnm.joint_names).append('joint2')
    source.template_joint_positions[0, 0] = 1.0
    typing.cast(list[str], source.vertex_group_names).append('group2')

    np.testing.assert_array_equal(
        source.template_vertex_positions, np.zeros((1, 3))
    )
    np.testing.assert_array_equal(source.quads, np.zeros((1, 4)))
    self.assertEqual(source.joint_names, ['joint1'])
    np.testing.assert_array_equal(
        gnm.template_joint_positions, np.zeros((1, 3))
    )
    self.assertEqual(gnm.vertex_group_names, ['group1'])

  def test_from_model_data_fails_for_invalid_data(self):
    with self.assertRaisesRegex(
        ValueError, 'Validation failed for GNM model data'
    ):
      PlaceholderGNM.from_placeholder(extra_field='invalid')


class RotationFrameConversionTest(parameterized.TestCase):

  @parameterized.product(
      placeholder_class=(
          PlaceholderGNM,
          _PlaceholderJaxGNM,
          _PlaceholderTensorFlowGNM,
          _PlaceholderPyTorchGNM,
      ),
      shape=((3, 3), (2, 3, 3)),
  )
  def test_conversions_are_inverses(
      self,
      placeholder_class: _PlaceholderGNMClass,
      shape: tuple[int, ...],
  ):
    gnm = _make_oriented_placeholder(
        placeholder_class, _hand_calculated_orientations()
    )
    generator = np.random.default_rng(seed=0)
    bone_aligned_numpy = generator.normal(scale=0.4, size=shape).astype(
        np.float32
    )
    bone_aligned = gnm.xnp.asarray(bone_aligned_numpy, dtype=gnm.xnp.float32)

    world_aligned = gnm.bone_aligned_to_world_aligned_rotations(bone_aligned)
    round_tripped = gnm.world_aligned_to_bone_aligned_rotations(world_aligned)

    self.assertFalse(
        np.allclose(np.asarray(world_aligned), bone_aligned_numpy, atol=1e-3)
    )
    np.testing.assert_allclose(
        np.asarray(round_tripped), bone_aligned_numpy, atol=1e-6
    )

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_identity_orientations_are_noop(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    identity_orientations = np.tile(np.eye(3, dtype=np.float32), (3, 1, 1))
    gnm = _make_oriented_placeholder(placeholder_class, identity_orientations)
    rotations_numpy = np.array(
        [[0.1, -0.2, 0.3], [-0.4, 0.5, -0.6], [0.7, 0.0, -0.1]],
        dtype=np.float32,
    )
    rotations = gnm.xnp.asarray(rotations_numpy, dtype=gnm.xnp.float32)

    world_aligned = gnm.bone_aligned_to_world_aligned_rotations(rotations)
    bone_aligned = gnm.world_aligned_to_bone_aligned_rotations(rotations)

    np.testing.assert_allclose(
        np.asarray(world_aligned), rotations_numpy, atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(bone_aligned), rotations_numpy, atol=1e-6
    )

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_none_orientations_return_input_unchanged(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm = _make_oriented_placeholder(placeholder_class, orientations=None)
    rotations = gnm.xnp.asarray(
        np.array(
            [[0.1, -0.2, 0.3], [0.4, 0.5, 0.6], [-0.7, 0.8, 0.9]],
            dtype=np.float32,
        ),
        dtype=gnm.xnp.float32,
    )

    self.assertIs(
        gnm.bone_aligned_to_world_aligned_rotations(rotations), rotations
    )
    self.assertIs(
        gnm.world_aligned_to_bone_aligned_rotations(rotations), rotations
    )

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_conversions_match_hand_calculated_values(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm = _make_oriented_placeholder(
        placeholder_class, _hand_calculated_orientations()
    )
    bone_aligned_numpy = np.array(
        [[0.3, 0.0, 0.0], [0.0, 0.4, 0.0], [0.0, 0.0, -0.5]],
        dtype=np.float32,
    )
    expected_world_numpy = np.array(
        [[0.0, 0.3, 0.0], [0.0, 0.0, 0.4], [-0.5, 0.0, 0.0]],
        dtype=np.float32,
    )
    bone_aligned = gnm.xnp.asarray(bone_aligned_numpy, dtype=gnm.xnp.float32)

    world_aligned = gnm.bone_aligned_to_world_aligned_rotations(bone_aligned)
    recovered_bone = gnm.world_aligned_to_bone_aligned_rotations(world_aligned)

    np.testing.assert_allclose(
        np.asarray(world_aligned), expected_world_numpy, atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(recovered_bone), bone_aligned_numpy, atol=1e-6
    )

  def test_tensorflow_casts_orientations_to_input_dtype(self):
    gnm = _make_oriented_placeholder(
        _PlaceholderTensorFlowGNM, _hand_calculated_orientations()
    )
    bone_aligned = tf.constant(
        [[0.3, 0.0, 0.0], [0.0, 0.4, 0.0], [0.0, 0.0, -0.5]],
        dtype=tf.float64,
    )
    expected_world = np.array(
        [[0.0, 0.3, 0.0], [0.0, 0.0, 0.4], [-0.5, 0.0, 0.0]],
        dtype=np.float64,
    )

    world_aligned = gnm.bone_aligned_to_world_aligned_rotations(bone_aligned)
    recovered_bone = gnm.world_aligned_to_bone_aligned_rotations(world_aligned)

    self.assertEqual(world_aligned.dtype, tf.float64)
    self.assertEqual(recovered_bone.dtype, tf.float64)
    np.testing.assert_allclose(
        world_aligned.numpy(), expected_world, atol=1e-12
    )
    np.testing.assert_allclose(
        recovered_bone.numpy(), bone_aligned.numpy(), atol=1e-12
    )


if __name__ == '__main__':
  absltest.main()
