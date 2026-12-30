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

from collections.abc import Callable, Mapping, Sequence
import copy
import dataclasses
import enum
import itertools
import types
from typing import Any, Self, cast
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from etils import enp
from etils import epath
from gnm import gnm_specs
from gnm.shape import gnm_common
from gnm.shape import gnm_data_loader
from gnm.shape import gnm_data_schema
from gnm.shape import gnm_deformation_rig
from gnm.shape import gnm_jax
from gnm.shape import gnm_landmarks
from gnm.shape import gnm_numpy
from gnm.shape import gnm_pytorch
from gnm.shape import gnm_tensorflow
from gnm.shape import gnm_testing_factory_mixins
from gnm.shape import gnm_typing
from gnm.shape import gnm_xnp
from gnm.shape.data.versions import gnm_test_catalog
import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import tensorflow as tf
import torch

enpt = gnm_typing.enpt

_TEST_MAJOR_VERSION = gnm_numpy.GNMMajorVersion(
    gnm_test_catalog.MAINTAINED_MAJOR_VERSIONS[-1].removeprefix('v')
)
_PLAIN_TEST_VERSION = gnm_data_loader.major_to_newest_full_version(
    _TEST_MAJOR_VERSION
).value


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


class _BoneAlignedMixin(
    gnm_testing_factory_mixins.GNMTestingFactoryMethodsMixin
):
  """Mixin defaulting placeholder GNM instances to bone-aligned rotations."""

  @classmethod
  def from_placeholder(cls, *args: Any, **kwargs: Any) -> Self:
    kwargs.setdefault('rotation_frame', gnm_xnp.JointRotationFrame.BONE_ALIGNED)
    return super().from_placeholder(*args, **kwargs)


class _WorldAlignedMixin(
    gnm_testing_factory_mixins.GNMTestingFactoryMethodsMixin
):
  """Mixin defaulting placeholder GNM instances to world-aligned rotations."""

  @classmethod
  def from_placeholder(cls, *args: Any, **kwargs: Any) -> Self:
    kwargs.setdefault(
        'rotation_frame', gnm_xnp.JointRotationFrame.WORLD_ALIGNED
    )
    return super().from_placeholder(*args, **kwargs)


class _BoneAlignedNumPyGNM(_BoneAlignedMixin, PlaceholderGNM):
  """Bone-aligned NumPy placeholder GNM."""


class _BoneAlignedJaxGNM(_BoneAlignedMixin, _PlaceholderJaxGNM):
  """Bone-aligned JAX placeholder GNM."""


class _BoneAlignedTensorFlowGNM(_BoneAlignedMixin, _PlaceholderTensorFlowGNM):
  """Bone-aligned TensorFlow placeholder GNM."""


class _BoneAlignedPyTorchGNM(_BoneAlignedMixin, _PlaceholderPyTorchGNM):
  """Bone-aligned PyTorch placeholder GNM."""


class _WorldAlignedNumPyGNM(_WorldAlignedMixin, PlaceholderGNM):
  """World-aligned NumPy placeholder GNM."""


class _WorldAlignedJaxGNM(_WorldAlignedMixin, _PlaceholderJaxGNM):
  """World-aligned JAX placeholder GNM."""


class _WorldAlignedTensorFlowGNM(_WorldAlignedMixin, _PlaceholderTensorFlowGNM):
  """World-aligned TensorFlow placeholder GNM."""


class _WorldAlignedPyTorchGNM(_WorldAlignedMixin, _PlaceholderPyTorchGNM):
  """World-aligned PyTorch placeholder GNM."""


@dataclasses.dataclass(frozen=True)
class _FakeMajorVersion:
  """Minimal stand-in carrying a major-version string value."""

  value: str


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

# Each backend as (name, world-aligned class, bone-aligned class).
_BONE_ALIGNED_BACKEND_PAIRS: tuple[
    tuple[str, _PlaceholderGNMClass, _PlaceholderGNMClass], ...
] = (
    ('numpy', _WorldAlignedNumPyGNM, _BoneAlignedNumPyGNM),
    ('jax', _WorldAlignedJaxGNM, _BoneAlignedJaxGNM),
    ('tensorflow', _WorldAlignedTensorFlowGNM, _BoneAlignedTensorFlowGNM),
    ('pytorch', _WorldAlignedPyTorchGNM, _BoneAlignedPyTorchGNM),
)

_BONE_ALIGNED_BACKENDS: tuple[tuple[str, _PlaceholderGNMClass], ...] = (
    ('numpy', _BoneAlignedNumPyGNM),
    ('jax', _BoneAlignedJaxGNM),
    ('tensorflow', _BoneAlignedTensorFlowGNM),
    ('pytorch', _BoneAlignedPyTorchGNM),
)

_WORLD_ALIGNED_BACKENDS: tuple[tuple[str, _PlaceholderGNMClass], ...] = (
    ('numpy', _WorldAlignedNumPyGNM),
    ('jax', _WorldAlignedJaxGNM),
    ('tensorflow', _WorldAlignedTensorFlowGNM),
    ('pytorch', _WorldAlignedPyTorchGNM),
)

# `rotations` shapes whose last dimensions are not (3, 3), for 3-joint models.
# The size-1 joint axis of (1, 3) would broadcast silently in `einsum`.
_INVALID_ROTATIONS_SHAPES = ((1, 3), (4, 3), (3, 4), (3,))

_SAMPLE_ROTATIONS = (
    (0.25, -0.1, 0.05),
    (0.1, 0.35, -0.2),
    (-0.15, 0.2, 0.4),
)
_SAMPLE_TRANSLATION = (0.1, -0.2, 0.3)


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
    gnm = PlaceholderGNM.from_placeholder(major_version=_TEST_MAJOR_VERSION)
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
    source = PlaceholderGNM.from_placeholder(major_version=_TEST_MAJOR_VERSION)
    gnm = PlaceholderGNM.from_gnm(source)

    gnm.template_vertex_positions[0, 0] = 1.0
    gnm.quads[0, 0] = 1
    cast(list[str], gnm.joint_names).append('joint2')
    source.template_joint_positions[0, 0] = 1.0
    cast(list[str], source.vertex_group_names).append('group2')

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
      PlaceholderGNM.from_placeholder(
          major_version=_TEST_MAJOR_VERSION,
          extra_field='invalid',
      )


class IdentityEqualityTest(parameterized.TestCase):
  """Tests that GNM models are compared and hashed by identity."""

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_models_compare_and_hash_by_identity(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm = placeholder_class.from_placeholder()
    gnm_copy = copy.deepcopy(gnm)

    self.assertEqual(gnm, gnm)
    self.assertNotEqual(gnm, gnm_copy)
    self.assertLen({gnm, gnm, gnm_copy}, 2)

  def test_jax_model_is_jittable_as_callable(self):
    gnm = _PlaceholderJaxGNM.from_placeholder(
        vertex_identity_basis=np.ones((1, 1, 3), dtype=np.float32)
    )
    identity = jnp.array([0.5], dtype=jnp.float32)

    np.testing.assert_allclose(jax.jit(gnm)(identity), gnm(identity))


class NumJointsTest(parameterized.TestCase):

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_num_joints_uses_joint_names_when_weights_have_extra_rows(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm = placeholder_class.from_placeholder(
        major_version=_TEST_MAJOR_VERSION,
        template_joint_positions=np.zeros((2, 3), dtype=np.float32),
        joint_identity_basis=np.zeros((1, 2, 3), dtype=np.float32),
        joint_names=['root', 'child'],
        joint_parent_indices=np.array([0, 0], dtype=np.int32),
        skinning_weights=np.zeros((5, 1), dtype=np.float32),
        joint_regressor=np.zeros((2, 1), dtype=np.float32),
        pose_correctives_regressor=np.zeros((2 * 9, 3), dtype=np.float32),
        bone_aligned_template_joint_orientations=np.tile(
            np.eye(3, dtype=np.float32), (2, 1, 1)
        ),
    )
    xnp = gnm.xnp
    identity = xnp.zeros((1,), dtype=xnp.float32)
    rotations = xnp.zeros((2, 3), dtype=xnp.float32)
    translation = xnp.zeros((3,), dtype=xnp.float32)

    self.assertEqual(gnm.num_joints, 2)
    np.testing.assert_array_equal(
        gnm.joint_connections, np.array([[0, 1]], dtype=np.int32)
    )
    self.assertEqual(
        gnm.get_posed_joint_transforms(identity, rotations, translation).shape,
        (2, 4, 4),
    )
    self.assertEqual(gnm.compute_pose_correctives(rotations).shape, (1, 3))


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

  def test_numpy_model_preserves_jax_backend_and_gradients(self):
    orientations = _hand_calculated_orientations()
    numpy_gnm = _make_oriented_placeholder(PlaceholderGNM, orientations)
    generator = np.random.default_rng(seed=1)
    bone_aligned_numpy = generator.normal(scale=0.4, size=(2, 3, 3)).astype(
        np.float32
    )
    weights_numpy = generator.normal(size=(2, 3, 3)).astype(np.float32)
    expected_world_numpy = numpy_gnm.bone_aligned_to_world_aligned_rotations(
        bone_aligned_numpy
    )
    expected_bone_numpy = numpy_gnm.world_aligned_to_bone_aligned_rotations(
        expected_world_numpy
    )
    bone_aligned_jax = jnp.asarray(bone_aligned_numpy)
    weights_jax = jnp.asarray(weights_numpy)

    world_aligned_jax = numpy_gnm.bone_aligned_to_world_aligned_rotations(
        bone_aligned_jax
    )
    round_tripped_jax = numpy_gnm.world_aligned_to_bone_aligned_rotations(
        world_aligned_jax
    )
    self.assertIsInstance(world_aligned_jax, jax.Array)
    self.assertIsInstance(round_tripped_jax, jax.Array)
    np.testing.assert_allclose(
        np.asarray(world_aligned_jax), expected_world_numpy, atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(round_tripped_jax), expected_bone_numpy, atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(round_tripped_jax), bone_aligned_numpy, atol=1e-6
    )

    jitted_world = jax.jit(numpy_gnm.bone_aligned_to_world_aligned_rotations)(
        bone_aligned_jax
    )
    jitted_bone = jax.jit(numpy_gnm.world_aligned_to_bone_aligned_rotations)(
        jitted_world
    )
    self.assertIsInstance(jitted_world, jax.Array)
    self.assertIsInstance(jitted_bone, jax.Array)
    np.testing.assert_allclose(
        np.asarray(jitted_world), expected_world_numpy, atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(jitted_bone), expected_bone_numpy, atol=1e-6
    )

    bone_gradient = jax.grad(
        lambda rotations: jnp.sum(
            numpy_gnm.bone_aligned_to_world_aligned_rotations(rotations)
            * weights_jax
        )
    )(bone_aligned_jax)
    world_gradient = jax.grad(
        lambda rotations: jnp.sum(
            numpy_gnm.world_aligned_to_bone_aligned_rotations(rotations)
            * weights_jax
        )
    )(world_aligned_jax)
    expected_bone_gradient = np.einsum(
        'jnm,...jn->...jm', orientations, weights_numpy
    )
    expected_world_gradient = np.einsum(
        'jmn,...jn->...jm', orientations, weights_numpy
    )
    self.assertTrue(np.all(np.isfinite(np.asarray(bone_gradient))))
    self.assertTrue(np.all(np.isfinite(np.asarray(world_gradient))))
    np.testing.assert_allclose(
        np.asarray(bone_gradient), expected_bone_gradient, atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(world_gradient), expected_world_gradient, atol=1e-6
    )

    unoriented_gnm = _make_oriented_placeholder(
        PlaceholderGNM, orientations=None
    )
    self.assertIs(
        unoriented_gnm.bone_aligned_to_world_aligned_rotations(
            bone_aligned_jax
        ),
        bone_aligned_jax,
    )
    self.assertIs(
        unoriented_gnm.world_aligned_to_bone_aligned_rotations(
            bone_aligned_jax
        ),
        bone_aligned_jax,
    )

  def test_numpy_model_preserves_tensorflow_backend_and_gradients(self):
    orientations = _hand_calculated_orientations()
    num_joints = orientations.shape[0]
    numpy_gnm = _make_oriented_placeholder(PlaceholderGNM, orientations)
    generator = np.random.default_rng(seed=2)
    bone_aligned_numpy = generator.normal(
        scale=0.4, size=(2, num_joints, 3)
    ).astype(np.float32)
    weights_numpy = generator.normal(size=(2, num_joints, 3)).astype(np.float32)
    expected_world_numpy = numpy_gnm.bone_aligned_to_world_aligned_rotations(
        bone_aligned_numpy
    )
    expected_bone_numpy = numpy_gnm.world_aligned_to_bone_aligned_rotations(
        expected_world_numpy
    )
    bone_aligned_tensorflow = tf.constant(bone_aligned_numpy)
    weights_tensorflow = tf.constant(weights_numpy)

    world_aligned_tensorflow = (
        numpy_gnm.bone_aligned_to_world_aligned_rotations(
            bone_aligned_tensorflow
        )
    )
    round_tripped_tensorflow = (
        numpy_gnm.world_aligned_to_bone_aligned_rotations(
            world_aligned_tensorflow
        )
    )
    self.assertIsInstance(world_aligned_tensorflow, tf.Tensor)
    self.assertIsInstance(round_tripped_tensorflow, tf.Tensor)
    np.testing.assert_allclose(
        world_aligned_tensorflow.numpy(), expected_world_numpy, atol=1e-6
    )
    np.testing.assert_allclose(
        round_tripped_tensorflow.numpy(), expected_bone_numpy, atol=1e-6
    )
    np.testing.assert_allclose(
        round_tripped_tensorflow.numpy(), bone_aligned_numpy, atol=1e-6
    )

    signature = [tf.TensorSpec(shape=(None, num_joints, 3), dtype=tf.float32)]
    traced_to_world = tf.function(
        numpy_gnm.bone_aligned_to_world_aligned_rotations,
        input_signature=signature,
    )
    traced_to_bone = tf.function(
        numpy_gnm.world_aligned_to_bone_aligned_rotations,
        input_signature=signature,
    )
    traced_world = traced_to_world(bone_aligned_tensorflow)
    traced_bone = traced_to_bone(traced_world)
    self.assertIsInstance(traced_world, tf.Tensor)
    self.assertIsInstance(traced_bone, tf.Tensor)
    np.testing.assert_allclose(
        traced_world.numpy(), expected_world_numpy, atol=1e-6
    )
    np.testing.assert_allclose(
        traced_bone.numpy(), expected_bone_numpy, atol=1e-6
    )

    with tf.GradientTape(persistent=True) as tape:
      tape.watch(bone_aligned_tensorflow)
      tape.watch(world_aligned_tensorflow)
      world_loss = tf.reduce_sum(
          numpy_gnm.bone_aligned_to_world_aligned_rotations(
              bone_aligned_tensorflow
          )
          * weights_tensorflow
      )
      bone_loss = tf.reduce_sum(
          numpy_gnm.world_aligned_to_bone_aligned_rotations(
              world_aligned_tensorflow
          )
          * weights_tensorflow
      )
    bone_gradient = tape.gradient(world_loss, bone_aligned_tensorflow)
    world_gradient = tape.gradient(bone_loss, world_aligned_tensorflow)
    del tape
    expected_bone_gradient = np.einsum(
        'jnm,...jn->...jm', orientations, weights_numpy
    )
    expected_world_gradient = np.einsum(
        'jmn,...jn->...jm', orientations, weights_numpy
    )
    self.assertIsNotNone(bone_gradient)
    self.assertIsNotNone(world_gradient)
    np.testing.assert_allclose(
        bone_gradient.numpy(), expected_bone_gradient, atol=1e-6
    )
    np.testing.assert_allclose(
        world_gradient.numpy(), expected_world_gradient, atol=1e-6
    )

    bone_aligned_float64 = tf.constant(bone_aligned_numpy, dtype=tf.float64)
    world_aligned_float64 = numpy_gnm.bone_aligned_to_world_aligned_rotations(
        bone_aligned_float64
    )
    recovered_float64 = numpy_gnm.world_aligned_to_bone_aligned_rotations(
        world_aligned_float64
    )
    self.assertEqual(world_aligned_float64.dtype, tf.float64)
    self.assertEqual(recovered_float64.dtype, tf.float64)
    np.testing.assert_allclose(
        recovered_float64.numpy(), bone_aligned_float64.numpy(), atol=1e-12
    )

    bone_aligned_variable = tf.Variable(bone_aligned_numpy)
    with tf.GradientTape() as variable_tape:
      variable_world = numpy_gnm.bone_aligned_to_world_aligned_rotations(
          bone_aligned_variable
      )
      variable_loss = tf.reduce_sum(variable_world * weights_tensorflow)
    variable_gradient = variable_tape.gradient(
        variable_loss, bone_aligned_variable
    )
    self.assertIsInstance(variable_world, tf.Tensor)
    self.assertIsNotNone(variable_gradient)
    np.testing.assert_allclose(
        variable_world.numpy(), expected_world_numpy, atol=1e-6
    )
    np.testing.assert_allclose(
        variable_gradient.numpy(), expected_bone_gradient, atol=1e-6
    )

    unoriented_gnm = _make_oriented_placeholder(
        PlaceholderGNM, orientations=None
    )
    self.assertIs(
        unoriented_gnm.bone_aligned_to_world_aligned_rotations(
            bone_aligned_tensorflow
        ),
        bone_aligned_tensorflow,
    )
    self.assertIs(
        unoriented_gnm.world_aligned_to_bone_aligned_rotations(
            bone_aligned_tensorflow
        ),
        bone_aligned_tensorflow,
    )

  def test_numpy_model_preserves_numpy_float64_and_list_inputs(self):
    numpy_gnm = _make_oriented_placeholder(
        PlaceholderGNM, _hand_calculated_orientations()
    )
    bone_aligned_float64 = np.array(
        [[0.3, 0.0, 0.0], [0.0, 0.4, 0.0], [0.0, 0.0, -0.5]],
        dtype=np.float64,
    )
    expected_world_float64 = np.array(
        [[0.0, 0.3, 0.0], [0.0, 0.0, 0.4], [-0.5, 0.0, 0.0]],
        dtype=np.float64,
    )

    world_aligned_float64 = numpy_gnm.bone_aligned_to_world_aligned_rotations(
        bone_aligned_float64
    )
    recovered_float64 = numpy_gnm.world_aligned_to_bone_aligned_rotations(
        world_aligned_float64
    )
    self.assertIsInstance(world_aligned_float64, np.ndarray)
    self.assertIsInstance(recovered_float64, np.ndarray)
    self.assertEqual(world_aligned_float64.dtype, np.float64)
    self.assertEqual(recovered_float64.dtype, np.float64)
    np.testing.assert_allclose(
        world_aligned_float64, expected_world_float64, atol=1e-12
    )
    np.testing.assert_allclose(
        recovered_float64, bone_aligned_float64, atol=1e-12
    )

    world_from_list = numpy_gnm.bone_aligned_to_world_aligned_rotations(
        bone_aligned_float64.tolist()
    )
    bone_from_list = numpy_gnm.world_aligned_to_bone_aligned_rotations(
        expected_world_float64.tolist()
    )
    self.assertIsInstance(world_from_list, np.ndarray)
    self.assertIsInstance(bone_from_list, np.ndarray)
    np.testing.assert_allclose(
        world_from_list, world_aligned_float64, atol=1e-12
    )
    np.testing.assert_allclose(bone_from_list, recovered_float64, atol=1e-12)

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

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_default_placeholder_conversions_are_identity(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm = placeholder_class.from_placeholder(major_version=_TEST_MAJOR_VERSION)
    rotations_numpy = np.array([[0.25, -0.35, 0.45]], dtype=np.float32)
    rotations = gnm.xnp.asarray(rotations_numpy, dtype=gnm.xnp.float32)

    world_aligned = gnm.bone_aligned_to_world_aligned_rotations(rotations)
    bone_aligned = gnm.world_aligned_to_bone_aligned_rotations(rotations)

    np.testing.assert_allclose(
        np.asarray(world_aligned), rotations_numpy, atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(bone_aligned), rotations_numpy, atol=1e-6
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


def _make_bone_aligned_model(
    placeholder_class: _PlaceholderGNMClass,
    orientations: npt.NDArray[np.float32] | None = None,
    *,
    with_orientations: bool = True,
    with_pose_correctives: bool = True,
    **kwargs: Any,
) -> gnm_xnp.GNM:
  """Builds a 3-joint, 5-vertex placeholder GNM with non-trivial geometry."""
  generator = np.random.default_rng(seed=7)
  resolved_orientations = (
      _hand_calculated_orientations()
      if with_orientations and orientations is None
      else orientations
  )
  return placeholder_class.from_placeholder(
      template_vertex_positions=np.array(
          [
              [0.0, 0.0, 0.0],
              [1.0, 0.0, 0.0],
              [1.0, 1.0, 0.0],
              [0.0, 1.0, 0.0],
              [2.0, 0.5, 0.5],
          ],
          dtype=np.float32,
      ),
      template_joint_positions=np.array(
          [[0.0, 0.0, 0.0], [0.0, 0.5, 0.0], [1.0, 0.5, 0.0]],
          dtype=np.float32,
      ),
      vertex_identity_basis=generator.normal(scale=0.1, size=(1, 5, 3)).astype(
          np.float32
      ),
      joint_identity_basis=generator.normal(scale=0.1, size=(1, 3, 3)).astype(
          np.float32
      ),
      expression_basis=generator.normal(scale=0.1, size=(1, 5, 3)).astype(
          np.float32
      ),
      joint_names=['root', 'spine', 'arm'],
      joint_parent_indices=np.array([0, 0, 1], dtype=np.int32),
      skinning_weights=np.array(
          [
              [1.0, 0.5, 0.2, 0.8, 0.1],
              [0.0, 0.5, 0.3, 0.2, 0.2],
              [0.0, 0.0, 0.5, 0.0, 0.7],
          ],
          dtype=np.float32,
      ),
      quads=np.array([[0, 1, 2, 3], [1, 4, 2, 0]], dtype=np.int32),
      triangles=np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32),
      quad_uvs=np.full((2, 4, 2), 0.25, dtype=np.float32),
      triangle_uvs=np.full((2, 3, 2), 0.25, dtype=np.float32),
      mirror_indices=np.arange(5, dtype=np.int32),
      joint_regressor=np.zeros((3, 5), dtype=np.float32),
      pose_correctives_regressor=(
          generator.normal(scale=0.2, size=(3 * 9, 5 * 3)).astype(np.float32)
          if with_pose_correctives
          else None
      ),
      bone_aligned_template_joint_orientations=resolved_orientations,
      vertex_groups=np.ones((1, 5), dtype=np.float32),
      **kwargs,
  )


class BoneAlignedRotationsTest(parameterized.TestCase):

  @parameterized.product(version_tag=gnm_test_catalog.MAINTAINED_MAJOR_VERSIONS)
  def test_rotation_frame_defaults_to_world_aligned_for_maintained_versions(
      self, version_tag: str
  ):
    major_version = gnm_specs.GNMMajorVersion(version_tag.removeprefix('v'))
    full_version = gnm_data_loader.major_to_newest_full_version(major_version)
    from_default = PlaceholderGNM.from_placeholder(version=full_version)
    from_none = PlaceholderGNM.from_placeholder(
        version=full_version, rotation_frame=None
    )
    omitted_data = from_default.to_numpy_data_dict()
    del omitted_data['rotation_frame']
    # pylint: disable-next=protected-access
    from_omitted = PlaceholderGNM._from_model_data(omitted_data)
    self.assertIs(
        from_default.rotation_frame, gnm_xnp.JointRotationFrame.WORLD_ALIGNED
    )
    self.assertIs(
        from_none.rotation_frame, gnm_xnp.JointRotationFrame.WORLD_ALIGNED
    )
    self.assertIs(
        from_omitted.rotation_frame, gnm_xnp.JointRotationFrame.WORLD_ALIGNED
    )

  @parameterized.named_parameters(
      ('next_major', 1),
      ('two_majors_ahead', 2),
  )
  def test_rotation_frame_defaults_to_world_aligned_for_higher_major_versions(
      self, offset: int
  ):
    major_version = str(int(_TEST_MAJOR_VERSION.value) + offset)
    omitted_data = PlaceholderGNM.from_placeholder().to_numpy_data_dict()
    del omitted_data['rotation_frame']
    with mock.patch.object(
        PlaceholderGNM,
        'major_version',
        new_callable=mock.PropertyMock,
        return_value=_FakeMajorVersion(major_version),
    ):
      from_default = PlaceholderGNM.from_placeholder()
      from_none = PlaceholderGNM.from_placeholder(rotation_frame=None)
      # pylint: disable-next=protected-access
      from_omitted = PlaceholderGNM._from_model_data(omitted_data)
    self.assertIs(
        from_default.rotation_frame, gnm_xnp.JointRotationFrame.WORLD_ALIGNED
    )
    self.assertIs(
        from_none.rotation_frame, gnm_xnp.JointRotationFrame.WORLD_ALIGNED
    )
    self.assertIs(
        from_omitted.rotation_frame, gnm_xnp.JointRotationFrame.WORLD_ALIGNED
    )

  @parameterized.product(version_tag=gnm_test_catalog.MAINTAINED_MAJOR_VERSIONS)
  def test_explicit_bone_aligned_applies_for_maintained_versions(
      self, version_tag: str
  ):
    major_version = gnm_specs.GNMMajorVersion(version_tag.removeprefix('v'))
    gnm = PlaceholderGNM.from_placeholder(
        major_version=major_version,
        rotation_frame=gnm_xnp.JointRotationFrame.BONE_ALIGNED,
    )
    self.assertIs(gnm.rotation_frame, gnm_xnp.JointRotationFrame.BONE_ALIGNED)

  @parameterized.named_parameters(
      ('gnm_xnp', gnm_xnp),
      ('numpy', gnm_numpy),
      ('jax', gnm_jax),
      ('tensorflow', gnm_tensorflow),
      ('pytorch', gnm_pytorch),
  )
  def test_backend_modules_reexport_joint_rotation_frame(
      self, backend_module: types.ModuleType
  ):
    self.assertIs(
        backend_module.JointRotationFrame, gnm_data_schema.JointRotationFrame
    )

  def test_joint_rotation_frame_members_equal_their_string_values(self):
    self.assertEqual('world_aligned', gnm_xnp.JointRotationFrame.WORLD_ALIGNED)
    self.assertEqual('bone_aligned', gnm_xnp.JointRotationFrame.BONE_ALIGNED)

  @parameterized.named_parameters(*_BONE_ALIGNED_BACKEND_PAIRS)
  def test_call_and_pose_correctives_match_world_path_with_converted_rotations(
      self,
      world_class: _PlaceholderGNMClass,
      bone_class: _PlaceholderGNMClass,
  ):
    gnm_world = _make_bone_aligned_model(world_class)
    gnm_bone = _make_bone_aligned_model(bone_class)
    xnp = gnm_bone.xnp
    identity = xnp.asarray([0.4], dtype=xnp.float32)
    expression = xnp.asarray([-0.3], dtype=xnp.float32)
    bone_rotations = xnp.asarray(_SAMPLE_ROTATIONS, dtype=xnp.float32)
    translation = xnp.asarray(_SAMPLE_TRANSLATION, dtype=xnp.float32)
    world_rotations = gnm_bone.bone_aligned_to_world_aligned_rotations(
        bone_rotations
    )

    bone_correctives = gnm_bone.compute_pose_correctives(bone_rotations)
    expected_correctives = gnm_world.compute_pose_correctives(world_rotations)
    unconverted_correctives = gnm_world.compute_pose_correctives(bone_rotations)
    np.testing.assert_allclose(
        np.asarray(bone_correctives),
        np.asarray(expected_correctives),
        atol=1e-5,
    )
    self.assertFalse(
        np.allclose(
            np.asarray(bone_correctives),
            np.asarray(unconverted_correctives),
            atol=1e-3,
        )
    )

    bone_vertices = gnm_bone(identity, expression, bone_rotations, translation)
    expected_vertices = gnm_world(
        identity, expression, world_rotations, translation
    )
    unconverted_vertices = gnm_world(
        identity, expression, bone_rotations, translation
    )
    np.testing.assert_allclose(
        np.asarray(bone_vertices), np.asarray(expected_vertices), atol=1e-5
    )
    self.assertFalse(
        np.allclose(
            np.asarray(bone_vertices),
            np.asarray(unconverted_vertices),
            atol=1e-3,
        )
    )

  @parameterized.named_parameters(*_BONE_ALIGNED_BACKEND_PAIRS)
  def test_vertices_and_landmarks_match_world_path_with_converted_rotations(
      self,
      world_class: _PlaceholderGNMClass,
      bone_class: _PlaceholderGNMClass,
  ):
    gnm_world = _make_bone_aligned_model(world_class)
    gnm_bone = _make_bone_aligned_model(bone_class)
    xnp = gnm_bone.xnp
    bone_rotations = xnp.asarray(_SAMPLE_ROTATIONS, dtype=xnp.float32)
    world_rotations = gnm_bone.bone_aligned_to_world_aligned_rotations(
        bone_rotations
    )
    landmarks_config = gnm_landmarks.LandmarksConfiguration(
        indices=np.array([[0, 1, 2], [2, 3, 4]], dtype=np.int32),
        weights=np.array(
            [[0.5, 0.3, 0.2], [0.25, 0.5, 0.25]], dtype=np.float32
        ),
    )

    with mock.patch.object(
        gnm_landmarks,
        'load_landmarks',
        autospec=True,
        return_value=landmarks_config,
    ):
      bone_vertices, bone_landmarks = gnm_bone.vertices_and_landmarks(
          gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68,
          rotations=bone_rotations,
      )
      expected_vertices, expected_landmarks = gnm_world.vertices_and_landmarks(
          gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68,
          rotations=world_rotations,
      )

    np.testing.assert_allclose(
        np.asarray(bone_vertices), np.asarray(expected_vertices), atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(bone_landmarks), np.asarray(expected_landmarks), atol=1e-5
    )

  @parameterized.product(
      backend_pair=_BONE_ALIGNED_BACKEND_PAIRS,
      batch_shape=((), (2,)),
  )
  def test_get_posed_joint_transforms_returns_r_times_orientations(
      self,
      backend_pair: tuple[str, _PlaceholderGNMClass, _PlaceholderGNMClass],
      batch_shape: tuple[int, ...],
  ):
    _, world_class, bone_class = backend_pair
    gnm_world = _make_bone_aligned_model(world_class)
    gnm_bone = _make_bone_aligned_model(bone_class)
    xnp = gnm_bone.xnp
    generator = np.random.default_rng(seed=11)
    identity = xnp.asarray(
        generator.normal(scale=0.3, size=(*batch_shape, 1)).astype(np.float32),
        dtype=xnp.float32,
    )
    bone_rotations = xnp.asarray(
        generator.normal(scale=0.3, size=(*batch_shape, 3, 3)).astype(
            np.float32
        ),
        dtype=xnp.float32,
    )
    translation = xnp.asarray(
        generator.normal(scale=0.2, size=(*batch_shape, 3)).astype(np.float32),
        dtype=xnp.float32,
    )
    world_rotations = gnm_bone.bone_aligned_to_world_aligned_rotations(
        bone_rotations
    )

    bone_transforms = np.asarray(
        gnm_bone.get_posed_joint_transforms(
            identity, bone_rotations, translation
        )
    )
    world_transforms = np.asarray(
        gnm_world.get_posed_joint_transforms(
            identity, world_rotations, translation
        )
    )
    orientations = _hand_calculated_orientations()

    expected_rotations = world_transforms[..., :3, :3] @ orientations
    np.testing.assert_allclose(
        bone_transforms[..., :3, :3], expected_rotations, atol=1e-5
    )
    np.testing.assert_allclose(
        bone_transforms[..., :3, 3], world_transforms[..., :3, 3], atol=1e-5
    )
    np.testing.assert_allclose(
        bone_transforms[..., 3, :], world_transforms[..., 3, :], atol=1e-6
    )
    self.assertFalse(
        np.allclose(
            bone_transforms[..., :3, :3],
            world_transforms[..., :3, :3],
            atol=1e-3,
        )
    )

  @parameterized.named_parameters(*_BONE_ALIGNED_BACKEND_PAIRS)
  def test_get_posed_joint_transforms_none_orientations_matches_world_path(
      self,
      world_class: _PlaceholderGNMClass,
      bone_class: _PlaceholderGNMClass,
  ):
    gnm_world = _make_bone_aligned_model(
        world_class, orientations=None, with_orientations=False
    )
    gnm_bone = _make_bone_aligned_model(
        bone_class, orientations=None, with_orientations=False
    )
    xnp = gnm_bone.xnp
    identity = xnp.asarray([0.2], dtype=xnp.float32)
    rotations = xnp.asarray(_SAMPLE_ROTATIONS, dtype=xnp.float32)
    translation = xnp.asarray(_SAMPLE_TRANSLATION, dtype=xnp.float32)

    np.testing.assert_allclose(
        np.asarray(
            gnm_bone.get_posed_joint_transforms(
                identity, rotations, translation
            )
        ),
        np.asarray(
            gnm_world.get_posed_joint_transforms(
                identity, rotations, translation
            )
        ),
        atol=1e-6,
    )

  @parameterized.product(
      backend_pair=_BONE_ALIGNED_BACKEND_PAIRS,
      method_name=('vertex_positions_world', 'apply_linear_blend_skinning'),
  )
  def test_skinning_methods_match_world_path_with_converted_rotations(
      self,
      backend_pair: tuple[str, _PlaceholderGNMClass, _PlaceholderGNMClass],
      method_name: str,
  ):
    _, world_class, bone_class = backend_pair
    gnm_world = _make_bone_aligned_model(world_class)
    gnm_bone = _make_bone_aligned_model(bone_class)
    xnp = gnm_bone.xnp
    bone_rotations = xnp.asarray(_SAMPLE_ROTATIONS, dtype=xnp.float32)
    world_rotations = gnm_bone.bone_aligned_to_world_aligned_rotations(
        bone_rotations
    )
    translation = xnp.asarray(_SAMPLE_TRANSLATION, dtype=xnp.float32)

    bone_vertices = getattr(gnm_bone, method_name)(
        gnm_bone.template_vertex_positions,
        gnm_bone.template_joint_positions,
        bone_rotations,
        translation,
    )
    expected_vertices = getattr(gnm_world, method_name)(
        gnm_world.template_vertex_positions,
        gnm_world.template_joint_positions,
        world_rotations,
        translation,
    )
    unconverted_vertices = getattr(gnm_world, method_name)(
        gnm_world.template_vertex_positions,
        gnm_world.template_joint_positions,
        bone_rotations,
        translation,
    )

    np.testing.assert_allclose(
        np.asarray(bone_vertices), np.asarray(expected_vertices), atol=1e-5
    )
    self.assertFalse(
        np.allclose(
            np.asarray(bone_vertices),
            np.asarray(unconverted_vertices),
            atol=1e-3,
        )
    )

  @parameterized.named_parameters(*_BONE_ALIGNED_BACKEND_PAIRS)
  def test_joint_transforms_world_converts_input_and_keeps_world_output(
      self,
      world_class: _PlaceholderGNMClass,
      bone_class: _PlaceholderGNMClass,
  ):
    gnm_world = _make_bone_aligned_model(world_class)
    gnm_bone = _make_bone_aligned_model(bone_class)
    xnp = gnm_bone.xnp
    bone_rotations = xnp.asarray(_SAMPLE_ROTATIONS, dtype=xnp.float32)
    world_rotations = gnm_bone.bone_aligned_to_world_aligned_rotations(
        bone_rotations
    )
    zero_rotations = xnp.zeros((3, 3), dtype=xnp.float32)
    translation = xnp.asarray(_SAMPLE_TRANSLATION, dtype=xnp.float32)

    bone_transforms = np.asarray(
        gnm_bone.joint_transforms_world(
            gnm_bone.template_joint_positions, bone_rotations, translation
        )
    )
    expected_transforms = np.asarray(
        gnm_world.joint_transforms_world(
            gnm_world.template_joint_positions, world_rotations, translation
        )
    )
    unconverted_transforms = np.asarray(
        gnm_world.joint_transforms_world(
            gnm_world.template_joint_positions, bone_rotations, translation
        )
    )
    rest_transforms = np.asarray(
        gnm_bone.joint_transforms_world(
            gnm_bone.template_joint_positions, zero_rotations, translation
        )
    )

    np.testing.assert_allclose(bone_transforms, expected_transforms, atol=1e-5)
    self.assertFalse(
        np.allclose(
            bone_transforms[..., :3, :3],
            unconverted_transforms[..., :3, :3],
            atol=1e-3,
        )
    )
    np.testing.assert_allclose(
        rest_transforms[..., :3, :3],
        np.tile(np.eye(3, dtype=np.float32), (3, 1, 1)),
        atol=1e-6,
    )

  @parameterized.named_parameters(*_BONE_ALIGNED_BACKENDS)
  def test_get_posed_joint_transforms_right_multiplies_joint_transforms_world(
      self, bone_class: _PlaceholderGNMClass
  ):
    gnm_bone = _make_bone_aligned_model(bone_class)
    xnp = gnm_bone.xnp
    identity = xnp.asarray([0.2], dtype=xnp.float32)
    bone_rotations = xnp.asarray(_SAMPLE_ROTATIONS, dtype=xnp.float32)
    translation = xnp.asarray(_SAMPLE_TRANSLATION, dtype=xnp.float32)

    posed_transforms = np.asarray(
        gnm_bone.get_posed_joint_transforms(
            identity, bone_rotations, translation
        )
    )
    world_transforms = np.asarray(
        gnm_bone.joint_transforms_world(
            gnm_bone.joint_positions_bind_pose(identity),
            bone_rotations,
            translation,
        )
    )

    np.testing.assert_allclose(
        posed_transforms[..., :3, :3],
        world_transforms[..., :3, :3] @ _hand_calculated_orientations(),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        posed_transforms[..., :3, 3], world_transforms[..., :3, 3], atol=1e-6
    )
    np.testing.assert_allclose(
        posed_transforms[..., 3, :], world_transforms[..., 3, :], atol=1e-6
    )

  @parameterized.named_parameters(*_BONE_ALIGNED_BACKENDS)
  def test_staged_forward_pass_matches_call_on_bone_aligned_model(
      self, bone_class: _PlaceholderGNMClass
  ):
    gnm_bone = _make_bone_aligned_model(bone_class)
    xnp = gnm_bone.xnp
    identity = xnp.asarray([0.4], dtype=xnp.float32)
    expression = xnp.asarray([-0.3], dtype=xnp.float32)
    bone_rotations = xnp.asarray(_SAMPLE_ROTATIONS, dtype=xnp.float32)
    translation = xnp.asarray(_SAMPLE_TRANSLATION, dtype=xnp.float32)

    bind_pose_vertices = gnm_bone.vertex_positions_bind_pose(
        identity, expression
    ) + gnm_bone.compute_pose_correctives(bone_rotations)
    staged_vertices = gnm_bone.vertex_positions_world(
        bind_pose_vertices,
        gnm_bone.joint_positions_bind_pose(identity),
        bone_rotations,
        translation,
    )
    expected_vertices = gnm_bone(
        identity, expression, bone_rotations, translation
    )

    np.testing.assert_allclose(
        np.asarray(staged_vertices), np.asarray(expected_vertices), atol=1e-6
    )

  @parameterized.product(
      backend=_BONE_ALIGNED_BACKENDS,
      rotations_shape=_INVALID_ROTATIONS_SHAPES,
  )
  def test_vertex_positions_world_rejects_invalid_bone_aligned_rotations(
      self,
      backend: tuple[str, _PlaceholderGNMClass],
      rotations_shape: tuple[int, ...],
  ):
    _, bone_class = backend
    gnm_bone = _make_bone_aligned_model(bone_class)
    xnp = gnm_bone.xnp
    rotations = xnp.zeros(rotations_shape, dtype=xnp.float32)
    translation = xnp.asarray(_SAMPLE_TRANSLATION, dtype=xnp.float32)

    with self.assertRaisesRegex(
        gnm_bone._shape_error_type, 'rotations shape mismatch'
    ):
      gnm_bone.vertex_positions_world(
          gnm_bone.template_vertex_positions,
          gnm_bone.template_joint_positions,
          rotations,
          translation,
      )

  @parameterized.product(
      backend=_BONE_ALIGNED_BACKENDS,
      rotations_shape=_INVALID_ROTATIONS_SHAPES,
  )
  def test_joint_transforms_world_rejects_invalid_bone_aligned_rotations(
      self,
      backend: tuple[str, _PlaceholderGNMClass],
      rotations_shape: tuple[int, ...],
  ):
    _, bone_class = backend
    gnm_bone = _make_bone_aligned_model(bone_class)
    xnp = gnm_bone.xnp
    rotations = xnp.zeros(rotations_shape, dtype=xnp.float32)
    translation = xnp.asarray(_SAMPLE_TRANSLATION, dtype=xnp.float32)

    with self.assertRaisesRegex(
        gnm_bone._shape_error_type, 'rotations shape mismatch'
    ):
      gnm_bone.joint_transforms_world(
          gnm_bone.template_joint_positions, rotations, translation
      )

  @parameterized.product(
      backend=_BONE_ALIGNED_BACKENDS,
      rotations_shape=_INVALID_ROTATIONS_SHAPES,
  )
  def test_compute_pose_correctives_rejects_invalid_bone_aligned_rotations(
      self,
      backend: tuple[str, _PlaceholderGNMClass],
      rotations_shape: tuple[int, ...],
  ):
    _, bone_class = backend
    gnm_bone = _make_bone_aligned_model(bone_class)
    rotations = gnm_bone.xnp.zeros(rotations_shape, dtype=gnm_bone.xnp.float32)

    with self.assertRaisesRegex(
        gnm_bone._shape_error_type, 'rotations shape mismatch'
    ):
      gnm_bone.compute_pose_correctives(rotations)

  @parameterized.product(
      backend=_BONE_ALIGNED_BACKENDS,
      rotations_shape=_INVALID_ROTATIONS_SHAPES,
  )
  def test_get_posed_joint_transforms_checks_shapes_before_conversion(
      self,
      backend: tuple[str, _PlaceholderGNMClass],
      rotations_shape: tuple[int, ...],
  ):
    _, bone_class = backend
    gnm_bone = _make_bone_aligned_model(bone_class)
    xnp = gnm_bone.xnp
    identity = xnp.zeros((1,), dtype=xnp.float32)
    rotations = xnp.zeros(rotations_shape, dtype=xnp.float32)
    translation = xnp.zeros((3,), dtype=xnp.float32)

    with self.assertRaisesRegex(
        gnm_bone._shape_error_type, 'rotations shape mismatch'
    ):
      gnm_bone.get_posed_joint_transforms(identity, rotations, translation)

  @parameterized.named_parameters(*_BONE_ALIGNED_BACKENDS)
  def test_get_posed_joint_transforms_checks_batch_dims_before_conversion(
      self, bone_class: _PlaceholderGNMClass
  ):
    gnm_bone = _make_bone_aligned_model(bone_class)
    xnp = gnm_bone.xnp
    identity = xnp.zeros((1,), dtype=xnp.float32)
    batched_rotations = xnp.zeros((2, 3, 3), dtype=xnp.float32)
    translation = xnp.zeros((3,), dtype=xnp.float32)

    with mock.patch.object(
        bone_class, 'bone_aligned_to_world_aligned_rotations', autospec=True
    ) as mock_convert:
      with self.assertRaisesRegex(ValueError, 'Mismatched batch dimensions'):
        gnm_bone.get_posed_joint_transforms(
            identity, batched_rotations, translation
        )

    mock_convert.assert_not_called()

  @parameterized.named_parameters(*_BONE_ALIGNED_BACKEND_PAIRS)
  def test_call_without_rotations_matches_world_path_and_zero_rotations(
      self,
      world_class: _PlaceholderGNMClass,
      bone_class: _PlaceholderGNMClass,
  ):
    gnm_world = _make_bone_aligned_model(world_class)
    gnm_bone = _make_bone_aligned_model(bone_class)
    xnp = gnm_bone.xnp
    identity = xnp.asarray([0.4], dtype=xnp.float32)
    expression = xnp.asarray([-0.3], dtype=xnp.float32)
    zero_rotations = xnp.zeros((3, 3), dtype=xnp.float32)
    translation = xnp.asarray(_SAMPLE_TRANSLATION, dtype=xnp.float32)

    bone_vertices = gnm_bone(
        identity=identity, expression=expression, translation=translation
    )
    world_vertices = gnm_world(
        identity=identity, expression=expression, translation=translation
    )
    zero_rotation_vertices = gnm_bone(
        identity=identity,
        expression=expression,
        rotations=zero_rotations,
        translation=translation,
    )

    np.testing.assert_allclose(
        np.asarray(bone_vertices), np.asarray(world_vertices), atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(bone_vertices),
        np.asarray(zero_rotation_vertices),
        atol=1e-6,
    )

  @parameterized.named_parameters(*_BONE_ALIGNED_BACKEND_PAIRS)
  def test_vertices_and_landmarks_without_rotations_match_world_path(
      self,
      world_class: _PlaceholderGNMClass,
      bone_class: _PlaceholderGNMClass,
  ):
    gnm_world = _make_bone_aligned_model(world_class)
    gnm_bone = _make_bone_aligned_model(bone_class)
    zero_rotations = gnm_bone.xnp.zeros((3, 3), dtype=gnm_bone.xnp.float32)
    landmarks_config = gnm_landmarks.LandmarksConfiguration(
        indices=np.array([[0, 1, 2], [2, 3, 4]], dtype=np.int32),
        weights=np.array(
            [[0.5, 0.3, 0.2], [0.25, 0.5, 0.25]], dtype=np.float32
        ),
    )

    with mock.patch.object(
        gnm_landmarks,
        'load_landmarks',
        autospec=True,
        return_value=landmarks_config,
    ):
      bone_vertices, bone_landmarks = gnm_bone.vertices_and_landmarks(
          gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68
      )
      world_vertices, world_landmarks = gnm_world.vertices_and_landmarks(
          gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68
      )
      zero_rotation_vertices, zero_rotation_landmarks = (
          gnm_bone.vertices_and_landmarks(
              gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68,
              rotations=zero_rotations,
          )
      )

    np.testing.assert_allclose(
        np.asarray(bone_vertices), np.asarray(world_vertices), atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(bone_landmarks), np.asarray(world_landmarks), atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(bone_vertices),
        np.asarray(zero_rotation_vertices),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(bone_landmarks),
        np.asarray(zero_rotation_landmarks),
        atol=1e-6,
    )

  @parameterized.named_parameters(*_WORLD_ALIGNED_BACKENDS)
  def test_world_aligned_model_ignores_orientations(
      self, world_class: _PlaceholderGNMClass
  ):
    gnm_oriented = _make_bone_aligned_model(world_class)
    gnm_unoriented = _make_bone_aligned_model(
        world_class,
        orientations=np.tile(np.eye(3, dtype=np.float32), (3, 1, 1)),
    )
    xnp = gnm_oriented.xnp
    identity = xnp.asarray([0.4], dtype=xnp.float32)
    expression = xnp.asarray([-0.3], dtype=xnp.float32)
    rotations = xnp.asarray(_SAMPLE_ROTATIONS, dtype=xnp.float32)
    translation = xnp.asarray(_SAMPLE_TRANSLATION, dtype=xnp.float32)

    with self.subTest('call'):
      np.testing.assert_allclose(
          np.asarray(
              gnm_oriented(identity, expression, rotations, translation)
          ),
          np.asarray(
              gnm_unoriented(identity, expression, rotations, translation)
          ),
          atol=1e-6,
      )
    with self.subTest('compute_pose_correctives'):
      np.testing.assert_allclose(
          np.asarray(gnm_oriented.compute_pose_correctives(rotations)),
          np.asarray(gnm_unoriented.compute_pose_correctives(rotations)),
          atol=1e-6,
      )
    with self.subTest('vertex_positions_world'):
      np.testing.assert_allclose(
          np.asarray(
              gnm_oriented.vertex_positions_world(
                  gnm_oriented.template_vertex_positions,
                  gnm_oriented.template_joint_positions,
                  rotations,
                  translation,
              )
          ),
          np.asarray(
              gnm_unoriented.vertex_positions_world(
                  gnm_unoriented.template_vertex_positions,
                  gnm_unoriented.template_joint_positions,
                  rotations,
                  translation,
              )
          ),
          atol=1e-6,
      )
    with self.subTest('joint_transforms_world'):
      np.testing.assert_allclose(
          np.asarray(
              gnm_oriented.joint_transforms_world(
                  gnm_oriented.template_joint_positions, rotations, translation
              )
          ),
          np.asarray(
              gnm_unoriented.joint_transforms_world(
                  gnm_unoriented.template_joint_positions,
                  rotations,
                  translation,
              )
          ),
          atol=1e-6,
      )
    with self.subTest('get_posed_joint_transforms'):
      np.testing.assert_allclose(
          np.asarray(
              gnm_oriented.get_posed_joint_transforms(
                  identity, rotations, translation
              )
          ),
          np.asarray(
              gnm_unoriented.get_posed_joint_transforms(
                  identity, rotations, translation
              )
          ),
          atol=1e-6,
      )

  def test_numpy_model_get_posed_joint_transforms_keeps_jax_backend(self):
    gnm_bone = _make_bone_aligned_model(_BoneAlignedNumPyGNM)
    identity_numpy = np.array([0.2], dtype=np.float32)
    rotations_numpy = np.array(_SAMPLE_ROTATIONS, dtype=np.float32)
    translation_numpy = np.array(_SAMPLE_TRANSLATION, dtype=np.float32)
    expected_transforms = gnm_bone.get_posed_joint_transforms(
        identity_numpy, rotations_numpy, translation_numpy
    )
    identity = jnp.asarray(identity_numpy)
    rotations = jnp.asarray(rotations_numpy)
    translation = jnp.asarray(translation_numpy)

    transforms = gnm_bone.get_posed_joint_transforms(
        identity, rotations, translation
    )
    jitted_transforms = jax.jit(gnm_bone.get_posed_joint_transforms)(
        identity, rotations, translation
    )
    gradient = jax.grad(
        lambda joint_rotations: jnp.sum(
            gnm_bone.get_posed_joint_transforms(
                identity, joint_rotations, translation
            )[..., :3, :3]
        )
    )(rotations)

    self.assertIsInstance(transforms, jax.Array)
    self.assertIsInstance(jitted_transforms, jax.Array)
    np.testing.assert_allclose(
        np.asarray(transforms), expected_transforms, atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(jitted_transforms), expected_transforms, atol=1e-5
    )
    self.assertTrue(np.all(np.isfinite(np.asarray(gradient))))
    self.assertGreater(float(np.abs(np.asarray(gradient)).sum()), 0.0)

  def test_numpy_model_get_posed_joint_transforms_keeps_tensorflow_backend(
      self,
  ):
    gnm_bone = _make_bone_aligned_model(_BoneAlignedNumPyGNM)
    identity_numpy = np.array([0.2], dtype=np.float32)
    rotations_numpy = np.array(_SAMPLE_ROTATIONS, dtype=np.float32)
    translation_numpy = np.array(_SAMPLE_TRANSLATION, dtype=np.float32)
    expected_transforms = gnm_bone.get_posed_joint_transforms(
        identity_numpy, rotations_numpy, translation_numpy
    )
    identity = tf.constant(identity_numpy)
    rotations = tf.constant(rotations_numpy)
    translation = tf.constant(translation_numpy)

    with tf.GradientTape() as tape:
      tape.watch(rotations)
      transforms = gnm_bone.get_posed_joint_transforms(
          identity, rotations, translation
      )
      loss = tf.reduce_sum(transforms[..., :3, :3])
    gradient = tape.gradient(loss, rotations)

    self.assertIsInstance(transforms, tf.Tensor)
    np.testing.assert_allclose(
        transforms.numpy(), expected_transforms, atol=1e-5
    )
    self.assertIsNotNone(gradient)
    self.assertTrue(np.all(np.isfinite(gradient.numpy())))
    self.assertGreater(float(np.abs(gradient.numpy()).sum()), 0.0)

  def test_tensorflow_get_posed_joint_transforms_casts_orientations_dtype(self):
    gnm_bone = _make_bone_aligned_model(_BoneAlignedTensorFlowGNM)
    gnm_world = _make_bone_aligned_model(_WorldAlignedTensorFlowGNM)
    gnm_bone.bone_aligned_template_joint_orientations = tf.cast(
        gnm_bone.bone_aligned_template_joint_orientations, tf.float64
    )
    identity = tf.constant([0.2], dtype=tf.float32)
    bone_rotations = tf.constant(_SAMPLE_ROTATIONS, dtype=tf.float32)
    translation = tf.constant(_SAMPLE_TRANSLATION, dtype=tf.float32)
    world_rotations = gnm_bone.bone_aligned_to_world_aligned_rotations(
        bone_rotations
    )

    bone_transforms = gnm_bone.get_posed_joint_transforms(
        identity, bone_rotations, translation
    )
    world_transforms = gnm_world.get_posed_joint_transforms(
        identity, world_rotations, translation
    )

    self.assertEqual(bone_transforms.dtype, tf.float32)
    expected_rotations = (
        world_transforms.numpy()[..., :3, :3] @ _hand_calculated_orientations()
    )
    np.testing.assert_allclose(
        bone_transforms.numpy()[..., :3, :3], expected_rotations, atol=1e-5
    )


class RotationFrameFieldTest(parameterized.TestCase):

  def test_rotation_frame_is_dataclass_field_not_property(self):
    field_names = {field.name for field in dataclasses.fields(gnm_xnp.GNM)}
    self.assertIn('rotation_frame', field_names)
    self.assertNotIsInstance(
        getattr(gnm_xnp.GNM, 'rotation_frame', None), property
    )

  @parameterized.named_parameters(
      (
          'world_aligned_enum',
          gnm_xnp.JointRotationFrame.WORLD_ALIGNED,
          gnm_xnp.JointRotationFrame.WORLD_ALIGNED,
      ),
      (
          'bone_aligned_enum',
          gnm_xnp.JointRotationFrame.BONE_ALIGNED,
          gnm_xnp.JointRotationFrame.BONE_ALIGNED,
      ),
      (
          'world_aligned_str',
          'world_aligned',
          gnm_xnp.JointRotationFrame.WORLD_ALIGNED,
      ),
      (
          'bone_aligned_str',
          'bone_aligned',
          gnm_xnp.JointRotationFrame.BONE_ALIGNED,
      ),
      (
          'numpy_str_scalar',
          np.str_('bone_aligned'),
          gnm_xnp.JointRotationFrame.BONE_ALIGNED,
      ),
  )
  def test_from_model_data_and_prepare_init_kwargs_accept_valid_values(
      self,
      raw_value: str,
      expected: gnm_xnp.JointRotationFrame,
  ):
    gnm = PlaceholderGNM.from_placeholder(
        major_version=_TEST_MAJOR_VERSION, rotation_frame=raw_value
    )
    # pylint: disable-next=protected-access
    init_kwargs = PlaceholderGNM._prepare_init_kwargs(
        {'rotation_frame': raw_value}
    )
    self.assertIs(gnm.rotation_frame, expected)
    self.assertIs(init_kwargs['rotation_frame'], expected)

  @parameterized.product(
      version_tag=gnm_test_catalog.MAINTAINED_MAJOR_VERSIONS,
      include_none=(False, True),
  )
  def test_prepare_init_kwargs_defaults_maintained_versions_to_world(
      self, version_tag: str, include_none: bool
  ):
    major_version = gnm_specs.GNMMajorVersion(version_tag.removeprefix('v'))
    full_version = gnm_data_loader.major_to_newest_full_version(major_version)
    model_data: dict[str, object] = {'version': full_version}
    if include_none:
      model_data['rotation_frame'] = None
    # pylint: disable-next=protected-access
    init_kwargs = PlaceholderGNM._prepare_init_kwargs(model_data)
    self.assertIs(
        init_kwargs['rotation_frame'],
        gnm_xnp.JointRotationFrame.WORLD_ALIGNED,
    )

  @parameterized.named_parameters(
      ('missing_version_omitted_key', {}),
      ('missing_version_none', {'rotation_frame': None}),
      ('plain_string_version_omitted_key', {'version': _PLAIN_TEST_VERSION}),
      (
          'plain_string_version_none',
          {'version': _PLAIN_TEST_VERSION, 'rotation_frame': None},
      ),
  )
  def test_prepare_init_kwargs_defaults_missing_or_string_version_to_world(
      self, model_data: Mapping[str, object]
  ):
    # pylint: disable-next=protected-access
    init_kwargs = PlaceholderGNM._prepare_init_kwargs(model_data)
    self.assertIs(
        init_kwargs['rotation_frame'],
        gnm_xnp.JointRotationFrame.WORLD_ALIGNED,
    )

  @parameterized.product(
      version_tag=gnm_test_catalog.MAINTAINED_MAJOR_VERSIONS,
      rotation_frame=(
          gnm_xnp.JointRotationFrame.WORLD_ALIGNED,
          gnm_xnp.JointRotationFrame.BONE_ALIGNED,
      ),
  )
  def test_prepare_init_kwargs_explicit_frame_overrides_version_default(
      self,
      version_tag: str,
      rotation_frame: gnm_xnp.JointRotationFrame,
  ):
    major_version = gnm_specs.GNMMajorVersion(version_tag.removeprefix('v'))
    full_version = gnm_data_loader.major_to_newest_full_version(major_version)
    # pylint: disable-next=protected-access
    init_kwargs = PlaceholderGNM._prepare_init_kwargs(
        {'version': full_version, 'rotation_frame': rotation_frame.value}
    )
    self.assertIs(init_kwargs['rotation_frame'], rotation_frame)

  def test_from_model_data_omitted_key_matches_none_default(self):
    model_data = PlaceholderGNM.from_placeholder(
        major_version=_TEST_MAJOR_VERSION
    ).to_numpy_data_dict()
    del model_data['rotation_frame']
    with mock.patch.object(
        PlaceholderGNM,
        'major_version',
        new_callable=mock.PropertyMock,
        return_value=_FakeMajorVersion(str(int(_TEST_MAJOR_VERSION.value) + 1)),
    ):
      # pylint: disable-next=protected-access
      from_omitted = PlaceholderGNM._from_model_data(model_data)
      from_none = PlaceholderGNM.from_placeholder(
          major_version=_TEST_MAJOR_VERSION, rotation_frame=None
      )
      explicit_bone = PlaceholderGNM.from_placeholder(
          major_version=_TEST_MAJOR_VERSION,
          rotation_frame=gnm_xnp.JointRotationFrame.BONE_ALIGNED,
      )
    self.assertIs(
        from_omitted.rotation_frame, gnm_xnp.JointRotationFrame.WORLD_ALIGNED
    )
    self.assertIs(
        from_none.rotation_frame, gnm_xnp.JointRotationFrame.WORLD_ALIGNED
    )
    self.assertIs(
        explicit_bone.rotation_frame, gnm_xnp.JointRotationFrame.BONE_ALIGNED
    )

  @parameterized.named_parameters(
      ('unknown_string', 'unknown'),
      ('uppercase_string', 'BONE_ALIGNED'),
      ('empty_string', ''),
  )
  def test_rejects_invalid_rotation_frame_string(self, invalid_value: str):
    with self.assertRaisesRegex(ValueError, 'JointRotationFrame'):
      PlaceholderGNM.from_placeholder(
          major_version=_TEST_MAJOR_VERSION, rotation_frame=invalid_value
      )
    with self.assertRaisesRegex(ValueError, 'JointRotationFrame'):
      PlaceholderGNM._prepare_init_kwargs({'rotation_frame': invalid_value})  # pylint: disable=protected-access

  @parameterized.named_parameters(
      ('int', 1),
      ('bool_true', True),
      ('bool_false', False),
      ('bytes', b'world_aligned'),
      ('ndarray', np.array('world_aligned')),
  )
  def test_rejects_non_string_rotation_frame(self, invalid_value: object):
    with self.assertRaisesRegex(
        TypeError, 'rotation_frame must be a JointRotationFrame, str, or None'
    ):
      PlaceholderGNM.from_placeholder(
          major_version=_TEST_MAJOR_VERSION, rotation_frame=invalid_value
      )
    with self.assertRaisesRegex(
        TypeError, 'rotation_frame must be a JointRotationFrame, str, or None'
    ):
      PlaceholderGNM._prepare_init_kwargs({'rotation_frame': invalid_value})  # pylint: disable=protected-access

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_bone_aligned_allows_none_orientations_and_matches_world(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm_bone = _make_bone_aligned_model(
        placeholder_class,
        orientations=None,
        with_orientations=False,
        rotation_frame=gnm_xnp.JointRotationFrame.BONE_ALIGNED,
    )
    gnm_world = _make_bone_aligned_model(
        placeholder_class,
        orientations=None,
        with_orientations=False,
        rotation_frame=gnm_xnp.JointRotationFrame.WORLD_ALIGNED,
    )
    self.assertIs(
        gnm_bone.rotation_frame, gnm_xnp.JointRotationFrame.BONE_ALIGNED
    )
    self.assertIsNone(gnm_bone.bone_aligned_template_joint_orientations)

    xnp = gnm_bone.xnp
    identity = xnp.asarray([0.3], dtype=xnp.float32)
    expression = xnp.asarray([-0.2], dtype=xnp.float32)
    rotations = xnp.asarray(_SAMPLE_ROTATIONS, dtype=xnp.float32)
    translation = xnp.asarray(_SAMPLE_TRANSLATION, dtype=xnp.float32)
    np.testing.assert_allclose(
        np.asarray(gnm_bone(identity, expression, rotations, translation)),
        np.asarray(gnm_world(identity, expression, rotations, translation)),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(gnm_bone.compute_pose_correctives(rotations)),
        np.asarray(gnm_world.compute_pose_correctives(rotations)),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(
            gnm_bone.vertex_positions_world(
                gnm_bone.template_vertex_positions,
                gnm_bone.template_joint_positions,
                rotations,
                translation,
            )
        ),
        np.asarray(
            gnm_world.vertex_positions_world(
                gnm_world.template_vertex_positions,
                gnm_world.template_joint_positions,
                rotations,
                translation,
            )
        ),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(
            gnm_bone.joint_transforms_world(
                gnm_bone.template_joint_positions, rotations, translation
            )
        ),
        np.asarray(
            gnm_world.joint_transforms_world(
                gnm_world.template_joint_positions, rotations, translation
            )
        ),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(
            gnm_bone.get_posed_joint_transforms(
                identity, rotations, translation
            )
        ),
        np.asarray(
            gnm_world.get_posed_joint_transforms(
                identity, rotations, translation
            )
        ),
        atol=1e-6,
    )

  @parameterized.product(
      backend=_PLACEHOLDER_BACKENDS,
      rotation_frame=(
          gnm_xnp.JointRotationFrame.WORLD_ALIGNED,
          gnm_xnp.JointRotationFrame.BONE_ALIGNED,
      ),
  )
  def test_to_numpy_data_dict_and_savez_round_trip_without_pickle(
      self,
      backend: tuple[str, _PlaceholderGNMClass],
      rotation_frame: gnm_xnp.JointRotationFrame,
  ):
    _, placeholder_class = backend
    gnm = placeholder_class.from_placeholder(
        major_version=_TEST_MAJOR_VERSION, rotation_frame=rotation_frame
    )

    data_dict = gnm.to_numpy_data_dict()
    self.assertIn('rotation_frame', data_dict)
    self.assertIs(data_dict['rotation_frame'], rotation_frame)
    self.assertIsInstance(data_dict['rotation_frame'], str)

    output_path = (
        epath.Path(self.create_tempdir().full_path) / 'rotation_frame.npz'
    )
    np.savez(output_path, **data_dict)
    with np.load(output_path, allow_pickle=False) as raw_archive:
      self.assertEqual(str(raw_archive['rotation_frame']), rotation_frame.value)
      self.assertNotEqual(raw_archive['rotation_frame'].dtype, np.dtype('O'))

    with self.assertNoLogs(level='WARNING'):
      reloaded = placeholder_class.from_custom_file(output_path)
    self.assertIs(reloaded.rotation_frame, rotation_frame)

  @parameterized.product(
      backend_pair=(
          ('numpy_to_jax', PlaceholderGNM, gnm_jax.GNM),
          ('jax_to_tensorflow', _PlaceholderJaxGNM, gnm_tensorflow.GNM),
          ('tensorflow_to_pytorch', _PlaceholderTensorFlowGNM, gnm_pytorch.GNM),
          ('pytorch_to_numpy', _PlaceholderPyTorchGNM, gnm_numpy.GNM),
      ),
      rotation_frame=(
          gnm_xnp.JointRotationFrame.WORLD_ALIGNED,
          gnm_xnp.JointRotationFrame.BONE_ALIGNED,
      ),
  )
  def test_from_gnm_preserves_rotation_frame_across_backends(
      self,
      backend_pair: tuple[str, _PlaceholderGNMClass, _ConcreteGNMClass],
      rotation_frame: gnm_xnp.JointRotationFrame,
  ):
    _, source_class, target_class = backend_pair
    source = source_class.from_placeholder(
        major_version=_TEST_MAJOR_VERSION, rotation_frame=rotation_frame
    )

    converted = target_class.from_gnm(source)

    self.assertIs(converted.rotation_frame, rotation_frame)

  @parameterized.product(
      backend=_PLACEHOLDER_BACKENDS,
      rotation_frame=(
          gnm_xnp.JointRotationFrame.WORLD_ALIGNED,
          gnm_xnp.JointRotationFrame.BONE_ALIGNED,
      ),
  )
  def test_copy_and_topology_operations_preserve_rotation_frame(
      self,
      backend: tuple[str, _PlaceholderGNMClass],
      rotation_frame: gnm_xnp.JointRotationFrame,
  ):
    _, placeholder_class = backend
    gnm = _make_bone_aligned_model(
        placeholder_class, rotation_frame=rotation_frame
    )
    gnm.set_deformation_rig(_make_helper_rig(gnm))

    copied = copy.deepcopy(gnm)
    without_helpers = gnm.without_helper_joints()
    gnm.prune_vertices(np.array([0, 1, 2, 3], dtype=np.int32))

    self.assertIs(copied.rotation_frame, rotation_frame)
    self.assertIs(without_helpers.rotation_frame, rotation_frame)
    self.assertIs(gnm.rotation_frame, rotation_frame)

  @parameterized.parameters(
      gnm_xnp.JointRotationFrame.WORLD_ALIGNED,
      gnm_xnp.JointRotationFrame.BONE_ALIGNED,
  )
  def test_pytorch_rotation_frame_excluded_from_buffers_and_state_dict(
      self, rotation_frame: gnm_xnp.JointRotationFrame
  ):
    gnm = _PlaceholderPyTorchGNM.from_placeholder(
        major_version=_TEST_MAJOR_VERSION, rotation_frame=rotation_frame
    )

    buffers = dict(gnm.named_buffers(recurse=False))
    self.assertIn('template_vertex_positions', buffers)
    self.assertNotIn('rotation_frame', buffers)
    self.assertNotIn('rotation_frame', gnm.state_dict())
    self.assertNotIn(
        'rotation_frame', dict(gnm.named_parameters(recurse=False))
    )
    self.assertIs(gnm.double().rotation_frame, rotation_frame)


_CONTROL_WEIGHTS = (
    (1.0, 0.5, 0.2, 0.8, 0.1),
    (0.0, 0.5, 0.3, 0.2, 0.2),
    (0.0, 0.0, 0.5, 0.0, 0.7),
)
_HELPER_WEIGHTS = (
    (1.0, 0.5, 0.2, 0.8, 0.1),
    (0.0, 0.5, 0.3, 0.2, 0.2),
    (0.0, 0.0, 0.2, 0.0, 0.3),
    (0.0, 0.0, 0.3, 0.0, 0.4),
)
_REPLACEMENT_WEIGHTS = (
    (0.2, 0.1, 0.6, 0.3, 0.5),
    (0.3, 0.6, 0.2, 0.5, 0.2),
    (0.5, 0.3, 0.2, 0.2, 0.3),
)
_ConcreteGNMClass = type[
    gnm_numpy.GNM | gnm_jax.GNM | gnm_tensorflow.GNM | gnm_pytorch.GNM
]


@dataclasses.dataclass(frozen=True)
class _ShapedWeightsStub:
  """Minimal non-array stand-in carrying only a `shape` attribute."""

  shape: object


def _make_helper_rig(
    gnm: gnm_xnp.GNM,
) -> gnm_deformation_rig.DeformationRig:
  """Builds a one-helper rig on `gnm`'s backend for the 3-joint test model."""
  return gnm_deformation_rig.DeformationRig(
      joint_names=('root', 'spine', 'arm', 'arm_twist'),
      skinning_weights=gnm.xnp.asarray(_HELPER_WEIGHTS, dtype=gnm.xnp.float32),
      control_joint_indices=[0, 1, 2, 2],
      twist_driver_indices=[
          gnm_deformation_rig.NO_TWIST_DRIVER,
          gnm_deformation_rig.NO_TWIST_DRIVER,
          gnm_deformation_rig.NO_TWIST_DRIVER,
          2,
      ],
      twist_fractions=[0.0, 0.0, 0.0, 0.5],
  )


def _backend_case_product(
    cases: Sequence[tuple[object, ...]],
    backends: Sequence[
        tuple[str, _PlaceholderGNMClass]
    ] = _PLACEHOLDER_BACKENDS,
) -> tuple[tuple[object, ...], ...]:
  """Cross-products `backends` with named test cases."""
  return tuple(
      (f'{backend_name}_{case[0]}', placeholder_class, *case[1:])
      for (backend_name, placeholder_class), case in itertools.product(
          backends, cases
      )
  )


def _make_untwisted_rig(
    joint_names: tuple[str, ...],
    # Deliberately accepts non-array stubs in addition to backend arrays so
    # validation tests can pass unsupported weights objects.
    skinning_weights: object,
    control_joint_indices: tuple[int, ...],
) -> gnm_deformation_rig.DeformationRig:
  """Builds a `DeformationRig` with no twist drivers and zero fractions."""
  num_joints = len(joint_names)
  return gnm_deformation_rig.DeformationRig(
      joint_names=joint_names,
      skinning_weights=skinning_weights,
      control_joint_indices=control_joint_indices,
      twist_driver_indices=(gnm_deformation_rig.NO_TWIST_DRIVER,) * num_joints,
      twist_fractions=(0.0,) * num_joints,
  )


def _mismatched_backend_rig_cases() -> tuple[tuple[object, ...], ...]:
  """Returns mismatched (model_backend, weights_backend, rig_spec) cases."""
  helper_joints = ('root', 'spine', 'arm', 'arm_twist')
  helper_control_indices = (0, 1, 2, 2)
  cases: list[tuple[object, ...]] = []
  for model_name, model_class in _PLACEHOLDER_BACKENDS:
    for weights_name, weights_class in _PLACEHOLDER_BACKENDS:
      if model_class is weights_class:
        continue
      cases.append((
          f'{model_name}_model_{weights_name}_weights_with_helpers',
          model_class,
          weights_class,
          helper_joints,
          helper_control_indices,
      ))
  cases.append((
      'numpy_model_jax_weights_without_helpers',
      PlaceholderGNM,
      _PlaceholderJaxGNM,
      ('root', 'spine', 'arm'),
      (0, 1, 2),
  ))
  return tuple(cases)


class DeformationRigFieldTest(parameterized.TestCase):

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_default_rig_is_none_and_data_dict_omits_only_none_rig(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm = _make_bone_aligned_model(
        placeholder_class, orientations=None, with_orientations=False
    )
    data_dict = gnm.to_numpy_data_dict()
    self.assertIsNone(gnm.deformation_rig)
    self.assertNotIn('deformation_rig', data_dict)
    self.assertIn('bone_aligned_template_joint_orientations', data_dict)
    self.assertIsNone(data_dict['bone_aligned_template_joint_orientations'])
    self.assertIsNone(placeholder_class.from_gnm(gnm).deformation_rig)

    rig = _make_helper_rig(gnm)
    gnm.set_deformation_rig(rig)
    with_rig_dict = gnm.to_numpy_data_dict()
    self.assertIn('deformation_rig', with_rig_dict)
    self.assertIsNot(with_rig_dict['deformation_rig'], rig)

  @parameterized.named_parameters(
      ('ndarray', np.zeros((1,), dtype=np.float32)),
      ('dict', {'joint_names': ('root',)}),
      ('string', 'not_a_rig'),
  )
  def test_from_model_data_rejects_non_deformation_rig(
      self, bad_rig: object
  ):
    with self.assertRaisesRegex(
        TypeError, 'deformation_rig must be a DeformationRig or None'
    ):
      PlaceholderGNM.from_placeholder(deformation_rig=bad_rig)

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_set_replace_and_clear_rig_updates_collapsed_weights(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm = _make_bone_aligned_model(placeholder_class)
    rig = _make_helper_rig(gnm)

    # Set helper rig.
    gnm.skinning_weights = gnm.xnp.zeros((3, 5), dtype=gnm.xnp.float32)
    gnm.set_deformation_rig(rig)
    self.assertIs(gnm.deformation_rig, rig)
    self.assertIs(enp.get_np_module(gnm.skinning_weights), gnm.xnp)
    np.testing.assert_allclose(
        np.asarray(gnm.skinning_weights), _CONTROL_WEIGHTS, atol=1e-6
    )

    # Replace with a rig without helpers: clears rig and stores new weights.
    replacement_weights = gnm.xnp.asarray(
        _REPLACEMENT_WEIGHTS, dtype=gnm.xnp.float32
    )
    identity_rig = gnm_deformation_rig.DeformationRig.identity(
        gnm.joint_names, replacement_weights
    )
    gnm.set_deformation_rig(identity_rig)
    self.assertIsNone(gnm.deformation_rig)
    self.assertIs(gnm.skinning_weights, replacement_weights)
    np.testing.assert_allclose(
        np.asarray(gnm.skinning_weights), _REPLACEMENT_WEIGHTS, atol=1e-6
    )

    # Clearing when already None keeps existing weights untouched.
    gnm.set_deformation_rig(None)
    self.assertIs(gnm.skinning_weights, replacement_weights)
    np.testing.assert_allclose(
        np.asarray(gnm.skinning_weights), _REPLACEMENT_WEIGHTS, atol=1e-6
    )

    # Re-attach helper rig with stale skinning_weights, then clear with None.
    gnm.set_deformation_rig(rig)
    gnm.skinning_weights = gnm.xnp.zeros((3, 5), dtype=gnm.xnp.float32)
    gnm.set_deformation_rig(None)
    self.assertIsNone(gnm.deformation_rig)
    np.testing.assert_allclose(
        np.asarray(gnm.skinning_weights), _CONTROL_WEIGHTS, atol=1e-6
    )

  def test_pytorch_requires_grad_detaches_only_when_collapsing_helpers(self):
    gnm = _make_bone_aligned_model(_PlaceholderPyTorchGNM)
    helper_weights = gnm.xnp.tensor(
        _HELPER_WEIGHTS, dtype=gnm.xnp.float32, requires_grad=True
    )
    helper_rig = dataclasses.replace(
        _make_helper_rig(gnm), skinning_weights=helper_weights
    )
    gnm.set_deformation_rig(helper_rig)
    self.assertIs(gnm.deformation_rig, helper_rig)
    self.assertFalse(gnm.skinning_weights.requires_grad)
    self.assertTrue(helper_weights.requires_grad)

    copied = copy.deepcopy(gnm)
    self.assertIsNotNone(copied.deformation_rig)

    leaf_weights = gnm.xnp.tensor(
        _REPLACEMENT_WEIGHTS, dtype=gnm.xnp.float32, requires_grad=True
    )
    gnm.deformation_rig = gnm_deformation_rig.DeformationRig.identity(
        gnm.joint_names, leaf_weights
    )
    gnm.set_deformation_rig(None)
    self.assertIsNone(gnm.deformation_rig)
    self.assertIs(gnm.skinning_weights, leaf_weights)
    self.assertTrue(gnm.skinning_weights.requires_grad)

  @parameterized.named_parameters(
      *_backend_case_product((
          (
              'mismatched_control_joints',
              ('root', 'wrong', 'arm', 'arm_twist'),
              (0, 1, 2, 2),
              (-1, -1, -1, 2),
              (0.0, 0.0, 0.0, 0.5),
              (4, 5),
              'control joints of deformation_rig must match',
          ),
          (
              'wrong_weights_shape',
              ('root', 'spine', 'arm', 'arm_twist'),
              (0, 1, 2, 2),
              (-1, -1, -1, 2),
              (0.0, 0.0, 0.0, 0.5),
              (4, 4),
              'skinning_weights must have shape',
          ),
          (
              'twist_driver_without_helpers',
              ('root', 'spine', 'arm'),
              (0, 1, 2),
              (-1, -1, 2),
              (0.0, 0.0, 0.5),
              (3, 5),
              'without helper joints must not have twist drivers',
          ),
      )),
      (
          'numpy_fewer_control_joints',
          PlaceholderGNM,
          ('root', 'spine'),
          (0, 1),
          (-1, -1),
          (0.0, 0.0),
          (2, 5),
          'control joints of deformation_rig must match',
      ),
      (
          'numpy_extra_control_joint',
          PlaceholderGNM,
          ('root', 'spine', 'arm', 'extra'),
          (0, 1, 2, 3),
          (-1, -1, -1, -1),
          (0.0, 0.0, 0.0, 0.0),
          (4, 5),
          'control joints of deformation_rig must match',
      ),
      (
          'numpy_wrong_vertices_with_helpers',
          PlaceholderGNM,
          ('root', 'spine', 'arm', 'arm_twist'),
          (0, 1, 2, 2),
          (-1, -1, -1, -1),
          (0.0, 0.0, 0.0, 0.0),
          (4, 6),
          'skinning_weights must have shape',
      ),
      (
          'numpy_rank_one_with_helpers',
          PlaceholderGNM,
          ('root', 'spine', 'arm', 'arm_twist'),
          (0, 1, 2, 2),
          (-1, -1, -1, -1),
          (0.0, 0.0, 0.0, 0.0),
          (4,),
          'skinning_weights must have shape',
      ),
      (
          'numpy_rank_three_with_helpers',
          PlaceholderGNM,
          ('root', 'spine', 'arm', 'arm_twist'),
          (0, 1, 2, 2),
          (-1, -1, -1, -1),
          (0.0, 0.0, 0.0, 0.0),
          (4, 5, 1),
          'skinning_weights must have shape',
      ),
      (
          'numpy_wrong_vertices_without_helpers',
          PlaceholderGNM,
          ('root', 'spine', 'arm'),
          (0, 1, 2),
          (-1, -1, -1),
          (0.0, 0.0, 0.0),
          (3, 6),
          'skinning_weights must have shape',
      ),
      (
          'numpy_wrong_rows_without_helpers',
          PlaceholderGNM,
          ('root', 'spine', 'arm'),
          (0, 1, 2),
          (-1, -1, -1),
          (0.0, 0.0, 0.0),
          (2, 5),
          'skinning_weights must have shape',
      ),
  )
  def test_set_deformation_rig_rejects_invalid_value_leaving_model_unchanged(
      self,
      placeholder_class: _PlaceholderGNMClass,
      joint_names: tuple[str, ...],
      control_joint_indices: tuple[int, ...],
      twist_driver_indices: tuple[int, ...],
      twist_fractions: tuple[float, ...],
      weights_shape: tuple[int, ...],
      error_regex: str,
  ):
    gnm = _make_bone_aligned_model(placeholder_class)
    original_rig = _make_helper_rig(gnm)
    gnm.set_deformation_rig(original_rig)
    original_weights = gnm.skinning_weights
    bad_rig = gnm_deformation_rig.DeformationRig(
        joint_names=joint_names,
        skinning_weights=gnm.xnp.zeros(weights_shape, dtype=gnm.xnp.float32),
        control_joint_indices=control_joint_indices,
        twist_driver_indices=twist_driver_indices,
        twist_fractions=twist_fractions,
    )

    with self.assertRaisesRegex(ValueError, error_regex):
      gnm.set_deformation_rig(bad_rig)
    self.assertIs(gnm.deformation_rig, original_rig)
    self.assertIs(gnm.skinning_weights, original_weights)

  @parameterized.named_parameters(
      *_backend_case_product((
          ('none_shape', lambda: _ShapedWeightsStub(None)),
          (
              'unknown_tensorflow_shape',
              lambda: _ShapedWeightsStub(tf.TensorShape(None)),
          ),
          ('no_shape_attribute', object),
      ))
  )
  def test_set_deformation_rig_rejects_unknown_weights_shape(
      self,
      placeholder_class: _PlaceholderGNMClass,
      # Deliberately constructs non-array stubs without a known shape to verify
      # they are rejected with `TypeError` by the backend check.
      bad_weights_factory: Callable[[], object],
  ):
    gnm = _make_bone_aligned_model(placeholder_class)
    original_rig = _make_helper_rig(gnm)
    gnm.set_deformation_rig(original_rig)
    original_weights = gnm.skinning_weights

    bad_rig = gnm_deformation_rig.DeformationRig.identity(
        gnm.joint_names, bad_weights_factory()
    )

    # Backend validation runs before shape validation, so non-arrays raise
    # `TypeError` even when they lack a known shape.
    with self.assertRaises(TypeError):
      gnm.set_deformation_rig(bad_rig)
    self.assertIs(gnm.deformation_rig, original_rig)
    self.assertIs(gnm.skinning_weights, original_weights)

  @parameterized.named_parameters(
      *_backend_case_product((
          (
              'renamed_control_joint',
              ('root', 'spine', 'other', 'arm_twist'),
              (0, 1, 2, 2),
              (4, 5),
              'control joints of deformation_rig must match',
          ),
          (
              'wrong_vertices_with_helpers',
              ('root', 'spine', 'arm', 'arm_twist'),
              (0, 1, 2, 2),
              (4, 6),
              'skinning_weights must have shape',
          ),
      )),
      (
          'numpy_fewer_control_joints',
          PlaceholderGNM,
          ('root', 'spine'),
          (0, 1),
          (2, 5),
          'control joints of deformation_rig must match',
      ),
      (
          'numpy_extra_control_joint',
          PlaceholderGNM,
          ('root', 'spine', 'arm', 'extra'),
          (0, 1, 2, 3),
          (4, 5),
          'control joints of deformation_rig must match',
      ),
      (
          'numpy_rank_three_with_helpers',
          PlaceholderGNM,
          ('root', 'spine', 'arm', 'arm_twist'),
          (0, 1, 2, 2),
          (4, 5, 1),
          'skinning_weights must have shape',
      ),
      (
          'numpy_wrong_vertices_without_helpers',
          PlaceholderGNM,
          ('root', 'spine', 'arm'),
          (0, 1, 2),
          (3, 6),
          'skinning_weights must have shape',
      ),
      (
          'numpy_wrong_rows_without_helpers',
          PlaceholderGNM,
          ('root', 'spine', 'arm'),
          (0, 1, 2),
          (2, 5),
          'skinning_weights must have shape',
      ),
  )
  def test_set_none_rejects_attached_rig_with_invalid_names_or_shape(
      self,
      placeholder_class: _PlaceholderGNMClass,
      joint_names: tuple[str, ...],
      control_joint_indices: tuple[int, ...],
      weights_shape: tuple[int, ...],
      error_regex: str,
  ):
    gnm = _make_bone_aligned_model(placeholder_class)
    original_weights = gnm.skinning_weights
    attached_rig = _make_untwisted_rig(
        joint_names,
        gnm.xnp.zeros(weights_shape, dtype=gnm.xnp.float32),
        control_joint_indices,
    )
    gnm.deformation_rig = attached_rig

    with self.assertRaisesRegex(ValueError, error_regex):
      gnm.set_deformation_rig(None)
    self.assertIs(gnm.deformation_rig, attached_rig)
    self.assertIs(gnm.skinning_weights, original_weights)

  @parameterized.named_parameters(*_mismatched_backend_rig_cases())
  def test_set_deformation_rig_rejects_mismatched_backend_unchanged(
      self,
      model_class: _PlaceholderGNMClass,
      weights_class: _PlaceholderGNMClass,
      joint_names: tuple[str, ...],
      control_joint_indices: tuple[int, ...],
  ):
    gnm = _make_bone_aligned_model(model_class)
    original_rig = _make_helper_rig(gnm)
    gnm.set_deformation_rig(original_rig)
    original_weights = gnm.skinning_weights
    # pylint: disable-next=protected-access
    other_xnp = weights_class._get_np_module()
    bad_rig = _make_untwisted_rig(
        joint_names,
        other_xnp.zeros((len(joint_names), 5), dtype=other_xnp.float32),
        control_joint_indices,
    )

    with self.assertRaisesRegex(TypeError, 'same backend as the model'):
      gnm.set_deformation_rig(bad_rig)
    self.assertIs(gnm.deformation_rig, original_rig)
    self.assertIs(gnm.skinning_weights, original_weights)

  @parameterized.named_parameters(*_mismatched_backend_rig_cases())
  def test_set_none_rejects_attached_rig_with_mismatched_weight_backend(
      self,
      model_class: _PlaceholderGNMClass,
      weights_class: _PlaceholderGNMClass,
      joint_names: tuple[str, ...],
      control_joint_indices: tuple[int, ...],
  ):
    gnm = _make_bone_aligned_model(model_class)
    original_weights = gnm.skinning_weights
    # pylint: disable-next=protected-access
    other_xnp = weights_class._get_np_module()
    attached_rig = _make_untwisted_rig(
        joint_names,
        other_xnp.zeros((len(joint_names), 5), dtype=other_xnp.float32),
        control_joint_indices,
    )
    gnm.deformation_rig = attached_rig

    with self.assertRaisesRegex(TypeError, 'same backend as the model'):
      gnm.set_deformation_rig(None)
    self.assertIs(gnm.deformation_rig, attached_rig)
    self.assertIs(gnm.skinning_weights, original_weights)

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_set_deformation_rig_rejects_unsupported_weights_and_invalid_clear(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm = _make_bone_aligned_model(placeholder_class)
    original_rig = _make_helper_rig(gnm)
    gnm.set_deformation_rig(original_rig)
    original_weights = gnm.skinning_weights

    # Deliberately unsupported objects to exercise the backend check.
    bad_backend_rig = dataclasses.replace(
        original_rig, skinning_weights=_ShapedWeightsStub((4, 5))
    )
    with self.assertRaises(TypeError):
      gnm.set_deformation_rig(bad_backend_rig)
    self.assertIs(gnm.deformation_rig, original_rig)
    self.assertIs(gnm.skinning_weights, original_weights)

    unshaped_rig = gnm_deformation_rig.DeformationRig.identity(
        gnm.joint_names, object()
    )
    with self.assertRaises(TypeError):
      gnm.set_deformation_rig(unshaped_rig)
    self.assertIs(gnm.deformation_rig, original_rig)
    self.assertIs(gnm.skinning_weights, original_weights)

    # Clearing validates a directly-assigned invalid rig before mutating.
    bad_shape_rig = dataclasses.replace(
        original_rig,
        skinning_weights=gnm.xnp.zeros((4, 4), dtype=gnm.xnp.float32),
    )
    gnm.deformation_rig = bad_shape_rig
    with self.assertRaisesRegex(ValueError, 'skinning_weights must have shape'):
      gnm.set_deformation_rig(None)
    self.assertIs(gnm.deformation_rig, bad_shape_rig)
    self.assertIs(gnm.skinning_weights, original_weights)

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_set_none_rejects_attached_rig_with_unsupported_weight_backend(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm = _make_bone_aligned_model(placeholder_class)
    original_weights = gnm.skinning_weights
    attached_rig = _make_untwisted_rig(
        ('root', 'spine', 'arm', 'arm_twist'),
        _ShapedWeightsStub((4, 5)),
        (0, 1, 2, 2),
    )
    gnm.deformation_rig = attached_rig

    with self.assertRaises(TypeError):
      gnm.set_deformation_rig(None)
    self.assertIs(gnm.deformation_rig, attached_rig)
    self.assertIs(gnm.skinning_weights, original_weights)

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_to_numpy_data_dict_emits_numpy_rig_only_when_helpers_set(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm = _make_bone_aligned_model(placeholder_class)
    rig = _make_helper_rig(gnm)
    gnm.set_deformation_rig(rig)
    gnm.skinning_weights = gnm.xnp.zeros((3, 5), dtype=gnm.xnp.float32)

    data_dict = gnm.to_numpy_data_dict()
    exported_rig = data_dict['deformation_rig']
    self.assertIsInstance(exported_rig, gnm_deformation_rig.DeformationRig)
    self.assertIsInstance(exported_rig.skinning_weights, np.ndarray)
    self.assertEqual(exported_rig.skinning_weights.dtype, np.float32)
    self.assertTrue(exported_rig.skinning_weights.flags.owndata)
    np.testing.assert_array_equal(
        exported_rig.skinning_weights,
        np.array(_HELPER_WEIGHTS, dtype=np.float32),
    )
    np.testing.assert_allclose(
        data_dict['skinning_weights'], _CONTROL_WEIGHTS, atol=1e-6
    )

    # Mutating the exported dict does not affect the model.
    exported_rig.skinning_weights[...] = -9.0
    self.assertIs(gnm.deformation_rig, rig)
    np.testing.assert_array_equal(
        np.asarray(rig.skinning_weights),
        np.array(_HELPER_WEIGHTS, dtype=np.float32),
    )

    # Directly-assigned rig without helpers updates weights and omits the key.
    gnm.deformation_rig = gnm_deformation_rig.DeformationRig.identity(
        gnm.joint_names,
        gnm.xnp.asarray(_REPLACEMENT_WEIGHTS, dtype=gnm.xnp.float32),
    )
    no_helper_dict = gnm.to_numpy_data_dict()
    self.assertNotIn('deformation_rig', no_helper_dict)
    np.testing.assert_array_equal(
        no_helper_dict['skinning_weights'],
        np.array(_REPLACEMENT_WEIGHTS, dtype=np.float32),
    )

  @parameterized.named_parameters(
      ('numpy_to_jax', PlaceholderGNM, gnm_jax.GNM),
      ('jax_to_tensorflow', _PlaceholderJaxGNM, gnm_tensorflow.GNM),
      ('tensorflow_to_pytorch', _PlaceholderTensorFlowGNM, gnm_pytorch.GNM),
      ('pytorch_to_numpy', _PlaceholderPyTorchGNM, gnm_numpy.GNM),
  )
  def test_from_gnm_preserves_rig_across_backends(
      self,
      source_class: _PlaceholderGNMClass,
      target_class: _ConcreteGNMClass,
  ):
    source = _make_bone_aligned_model(source_class)
    source.set_deformation_rig(_make_helper_rig(source))

    converted = target_class.from_gnm(source)

    converted_rig = converted.deformation_rig
    self.assertIsNotNone(converted_rig)
    self.assertIs(
        enp.get_np_module(converted_rig.skinning_weights),
        converted.xnp,
    )
    np.testing.assert_allclose(
        np.asarray(converted_rig.skinning_weights),
        _HELPER_WEIGHTS,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(converted.skinning_weights), _CONTROL_WEIGHTS, atol=1e-6
    )

  def test_from_model_data_converts_helper_rig_and_refreshes_weights(self):
    source = _make_bone_aligned_model(PlaceholderGNM)
    model_data = source.to_numpy_data_dict()
    model_data['skinning_weights'] = np.zeros((3, 5), dtype=np.float32)
    model_data['deformation_rig'] = _make_helper_rig(source)

    jax_gnm = gnm_jax.GNM._from_model_data(  # pylint: disable=protected-access
        model_data
    )

    jax_rig = jax_gnm.deformation_rig
    self.assertIsNotNone(jax_rig)
    self.assertIs(enp.get_np_module(jax_rig.skinning_weights), jax_gnm.xnp)
    self.assertEqual(jax_rig.skinning_weights.dtype, jax_gnm.xnp.float32)
    np.testing.assert_allclose(
        np.asarray(jax_rig.skinning_weights), _HELPER_WEIGHTS, atol=1e-6
    )
    self.assertIs(enp.get_np_module(jax_gnm.skinning_weights), jax_gnm.xnp)
    np.testing.assert_allclose(
        np.asarray(jax_gnm.skinning_weights), _CONTROL_WEIGHTS, atol=1e-6
    )

  def test_from_model_data_normalizes_identity_rig_to_none(self):
    source = _make_bone_aligned_model(PlaceholderGNM)
    model_data = source.to_numpy_data_dict()
    model_data['skinning_weights'] = np.zeros((3, 5), dtype=np.float32)
    model_data['deformation_rig'] = gnm_deformation_rig.DeformationRig.identity(
        source.joint_names,
        np.array(_REPLACEMENT_WEIGHTS, dtype=np.float32),
    )

    jax_gnm = gnm_jax.GNM._from_model_data(  # pylint: disable=protected-access
        model_data
    )

    self.assertIsNone(jax_gnm.deformation_rig)
    self.assertIs(enp.get_np_module(jax_gnm.skinning_weights), jax_gnm.xnp)
    np.testing.assert_allclose(
        np.asarray(jax_gnm.skinning_weights), _REPLACEMENT_WEIGHTS, atol=1e-6
    )

  def test_from_model_data_rejects_invalid_deformation_rig(self):
    source = _make_bone_aligned_model(PlaceholderGNM)
    model_data = source.to_numpy_data_dict()
    model_data['deformation_rig'] = dataclasses.replace(
        _make_helper_rig(source),
        skinning_weights=np.zeros((4, 4), dtype=np.float32),
    )

    with self.assertRaisesRegex(ValueError, 'must have shape'):
      gnm_numpy.GNM._from_model_data(  # pylint: disable=protected-access
          model_data
      )

  def test_pytorch_from_gnm_detaches_requires_grad_helper_rig(self):
    source = _make_bone_aligned_model(_PlaceholderPyTorchGNM)
    rig_weights = source.xnp.tensor(
        _HELPER_WEIGHTS, dtype=source.xnp.float32, requires_grad=True
    )
    source.set_deformation_rig(
        dataclasses.replace(
            _make_helper_rig(source), skinning_weights=rig_weights
        )
    )

    converted = gnm_pytorch.GNM.from_gnm(source)

    converted_rig = converted.deformation_rig
    self.assertIsNotNone(converted_rig)
    self.assertFalse(converted_rig.skinning_weights.requires_grad)
    self.assertFalse(converted.skinning_weights.requires_grad)
    np.testing.assert_allclose(
        np.asarray(converted.skinning_weights), _CONTROL_WEIGHTS, atol=1e-6
    )
    self.assertIs(
        converted.get_buffer('skinning_weights'), converted.skinning_weights
    )
    self.assertTrue(rig_weights.requires_grad)

  def test_from_gnm_numpy_does_not_share_rig_memory(self):
    source = _make_bone_aligned_model(PlaceholderGNM)
    source_rig = _make_helper_rig(source)
    source.set_deformation_rig(source_rig)

    converted = gnm_numpy.GNM.from_gnm(source)

    converted_rig = converted.deformation_rig
    self.assertIsNotNone(converted_rig)
    converted_rig.skinning_weights[...] = -5.0
    np.testing.assert_array_equal(
        source_rig.skinning_weights,
        np.array(_HELPER_WEIGHTS, dtype=np.float32),
    )


_QUARTER_TURN = np.pi / 2.0
_SQRT_HALF = float(np.sqrt(0.5))

# Maps bone-aligned axes (x, y, z) to world axes (y, z, x), so the bone axis
# (third column) of every joint is the world +x axis.
_X_BONE_AXIS_ORIENTATION = (
    (0.0, 0.0, 1.0),
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
)

# 6 deformation joints x 6 vertices: v0->root (0), v1->upper (1),
# v2->upper_twist (4), v3->lower (2), v4->lower_twist (5), v5->end (3).
_HAND_CALCULATED_RIG_WEIGHTS = (
    (1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
    (0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 0.0, 1.0, 0.0),
)
_HAND_CALCULATED_COLLAPSED_WEIGHTS = (
    (1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 1.0, 1.0, 0.0),
    (0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
)


def _world_aligned_case_product(
    cases: Sequence[tuple[object, ...]],
) -> tuple[tuple[object, ...], ...]:
  """Cross-products `_WORLD_ALIGNED_BACKENDS` with named test cases."""
  return _backend_case_product(cases, _WORLD_ALIGNED_BACKENDS)


def _make_hand_calculated_helper_gnm(
    placeholder_class: _PlaceholderGNMClass,
) -> gnm_xnp.GNM:
  """Builds a 4-joint, 6-vertex model with self-driven and child-driven helpers.

  Control joints lie along the world +x axis:
    root (x=0) -> upper (x=1) -> lower (x=3) -> end (x=5).
  Helper `upper_twist` follows `upper` and is driven by `upper` (fraction 0.5).
  Helper `lower_twist` follows `lower` and is driven by `end` (fraction 0.5).
  Each vertex has weight 1.0 on a single deformation joint:
    v0 -> root, v1 -> upper, v2 -> upper_twist,
    v3 -> lower, v4 -> lower_twist, v5 -> end.

  Args:
    placeholder_class: Concrete placeholder GNM subclass to instantiate.

  Returns:
    A synthetic model with the 6-joint deformation rig attached.
  """
  joint_names = ['root', 'upper', 'lower', 'end']
  gnm = placeholder_class.from_placeholder(
      template_vertex_positions=np.array(
          [
              [0.5, 1.0, 0.0],
              [1.2, 1.0, 0.0],
              [2.0, 1.0, 0.0],
              [3.2, 1.0, 0.0],
              [4.0, 1.0, 0.0],
              [5.5, 1.0, 0.0],
          ],
          dtype=np.float32,
      ),
      template_joint_positions=np.array(
          [
              [0.0, 0.0, 0.0],
              [1.0, 0.0, 0.0],
              [3.0, 0.0, 0.0],
              [5.0, 0.0, 0.0],
          ],
          dtype=np.float32,
      ),
      vertex_identity_basis=np.zeros((1, 6, 3), dtype=np.float32),
      joint_identity_basis=np.zeros((1, 4, 3), dtype=np.float32),
      expression_basis=np.zeros((1, 6, 3), dtype=np.float32),
      joint_names=joint_names,
      joint_parent_indices=np.array([0, 0, 1, 2], dtype=np.int32),
      skinning_weights=np.array(
          _HAND_CALCULATED_COLLAPSED_WEIGHTS, dtype=np.float32
      ),
      quads=np.array([[0, 1, 2, 3], [2, 3, 4, 5]], dtype=np.int32),
      triangles=np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32),
      quad_uvs=np.full((2, 4, 2), 0.25, dtype=np.float32),
      triangle_uvs=np.full((2, 3, 2), 0.25, dtype=np.float32),
      mirror_indices=np.arange(6, dtype=np.int32),
      joint_regressor=np.zeros((4, 6), dtype=np.float32),
      pose_correctives_regressor=np.zeros((4 * 9, 6 * 3), dtype=np.float32),
      bone_aligned_template_joint_orientations=np.tile(
          np.array(_X_BONE_AXIS_ORIENTATION, dtype=np.float32), (4, 1, 1)
      ),
      vertex_groups=np.ones((1, 6), dtype=np.float32),
      vertex_group_names=['body'],
  )
  gnm.set_deformation_rig(
      gnm_deformation_rig.DeformationRig(
          joint_names=(*joint_names, 'upper_twist', 'lower_twist'),
          skinning_weights=gnm.xnp.asarray(
              _HAND_CALCULATED_RIG_WEIGHTS, dtype=gnm.xnp.float32
          ),
          control_joint_indices=(0, 1, 2, 3, 1, 2),
          twist_driver_indices=(
              gnm_deformation_rig.NO_TWIST_DRIVER,
              1,
              gnm_deformation_rig.NO_TWIST_DRIVER,
              gnm_deformation_rig.NO_TWIST_DRIVER,
              1,
              3,
          ),
          twist_fractions=(0.0, 0.0, 0.0, 0.0, 0.5, 0.5),
      )
  )
  return gnm


class DeformationRigPosingTest(parameterized.TestCase):

  @parameterized.named_parameters(*_WORLD_ALIGNED_BACKENDS)
  def test_without_rig_matches_linear_blend_skinning(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm = _make_bone_aligned_model(placeholder_class)
    rotations = gnm.xnp.asarray(_SAMPLE_ROTATIONS, dtype=gnm.xnp.float32)
    translation = gnm.xnp.asarray(_SAMPLE_TRANSLATION, dtype=gnm.xnp.float32)

    actual = gnm.vertex_positions_world(
        gnm.template_vertex_positions,
        gnm.template_joint_positions,
        rotations,
        translation,
    )
    expected = gnm_common.linear_blend_skinning(
        local_vertices=gnm.template_vertex_positions,
        joint_positions=gnm.template_joint_positions,
        rotations=rotations,
        translation=translation,
        skinning_weights=gnm.skinning_weights,
        joint_parent_indices=gnm.joint_parent_indices,
    )

    np.testing.assert_allclose(
        np.asarray(actual), np.asarray(expected), rtol=0.0, atol=1e-6
    )

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_helper_rig_without_twist_matches_collapsed_model(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm = _make_bone_aligned_model(placeholder_class)
    gnm.set_deformation_rig(_make_helper_rig(gnm).without_twist())
    collapsed = _make_bone_aligned_model(placeholder_class)
    collapsed.skinning_weights = collapsed.xnp.asarray(
        _CONTROL_WEIGHTS, dtype=collapsed.xnp.float32
    )
    rotations = gnm.xnp.asarray(_SAMPLE_ROTATIONS, dtype=gnm.xnp.float32)
    translation = gnm.xnp.asarray(_SAMPLE_TRANSLATION, dtype=gnm.xnp.float32)

    actual = gnm.vertex_positions_world(
        gnm.template_vertex_positions,
        gnm.template_joint_positions,
        rotations,
        translation,
    )
    expected = collapsed.vertex_positions_world(
        collapsed.template_vertex_positions,
        collapsed.template_joint_positions,
        rotations,
        translation,
    )

    np.testing.assert_allclose(
        np.asarray(actual), np.asarray(expected), rtol=0.0, atol=1e-6
    )

  @parameterized.named_parameters(
      *_world_aligned_case_product((
          (
              # Self-driven helper (`upper_twist` follows `upper`, driven by
              # `upper`, f=0.5). Quarter-turn twist of `upper` about +x:
              # `upper` cancels twist -> 0 deg; `upper_twist` gets +45 deg ->
              # v2=[2.0, sqrt(0.5), sqrt(0.5)]; descendants inherit +90 deg.
              'self_driven_twist',
              1,
              (
                  (0.5, 1.0, 0.0),
                  (1.2, 1.0, 0.0),
                  (2.0, _SQRT_HALF, _SQRT_HALF),
                  (3.2, 0.0, 1.0),
                  (4.0, 0.0, 1.0),
                  (5.5, 0.0, 1.0),
              ),
          ),
          (
              # Child-driven helper (`lower_twist` follows `lower`, driven by
              # `end`, f=0.5). Quarter-turn twist of `end` about +x:
              # `lower` stays at 0 deg; `lower_twist` gets +45 deg ->
              # v4=[4.0, sqrt(0.5), sqrt(0.5)]; `end` gets +90 deg.
              'child_driven_twist',
              3,
              (
                  (0.5, 1.0, 0.0),
                  (1.2, 1.0, 0.0),
                  (2.0, 1.0, 0.0),
                  (3.2, 1.0, 0.0),
                  (4.0, _SQRT_HALF, _SQRT_HALF),
                  (5.5, 0.0, 1.0),
              ),
          ),
      ))
  )
  def test_twist_helper_matches_hand_calculated_vertices(
      self,
      placeholder_class: _PlaceholderGNMClass,
      twisted_joint_index: int,
      expected_local_vertices: tuple[tuple[float, float, float], ...],
  ):
    gnm = _make_hand_calculated_helper_gnm(placeholder_class)
    translation_numpy = np.array([0.25, -0.5, 1.0], dtype=np.float32)
    translation = gnm.xnp.asarray(translation_numpy, dtype=gnm.xnp.float32)
    world_rotations_numpy = np.zeros((4, 3), dtype=np.float32)
    world_rotations_numpy[twisted_joint_index] = [_QUARTER_TURN, 0.0, 0.0]
    world_rotations = gnm.xnp.asarray(
        world_rotations_numpy, dtype=gnm.xnp.float32
    )
    expected = (
        np.array(expected_local_vertices, dtype=np.float32) + translation_numpy
    )

    actual = gnm.vertex_positions_world(
        gnm.template_vertex_positions,
        gnm.template_joint_positions,
        world_rotations,
        translation,
    )

    np.testing.assert_allclose(
        np.asarray(actual), expected, rtol=0.0, atol=1e-6
    )

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_apply_linear_blend_skinning_uses_deformation_rig(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm = _make_bone_aligned_model(placeholder_class)
    gnm.set_deformation_rig(_make_helper_rig(gnm))
    collapsed = _make_bone_aligned_model(placeholder_class)
    collapsed.skinning_weights = collapsed.xnp.asarray(
        _CONTROL_WEIGHTS, dtype=collapsed.xnp.float32
    )
    rotations = gnm.xnp.asarray(_SAMPLE_ROTATIONS, dtype=gnm.xnp.float32)
    translation = gnm.xnp.asarray(_SAMPLE_TRANSLATION, dtype=gnm.xnp.float32)

    alias_vertices = gnm.apply_linear_blend_skinning(
        gnm.template_vertex_positions,
        gnm.template_joint_positions,
        rotations,
        translation,
    )
    direct_vertices = gnm.vertex_positions_world(
        gnm.template_vertex_positions,
        gnm.template_joint_positions,
        rotations,
        translation,
    )
    collapsed_vertices = collapsed.vertex_positions_world(
        collapsed.template_vertex_positions,
        collapsed.template_joint_positions,
        rotations,
        translation,
    )

    np.testing.assert_allclose(
        np.asarray(alias_vertices),
        np.asarray(direct_vertices),
        rtol=0.0,
        atol=1e-6,
    )
    self.assertFalse(
        np.allclose(
            np.asarray(alias_vertices),
            np.asarray(collapsed_vertices),
            atol=1e-2,
        )
    )

  @parameterized.named_parameters(*_BONE_ALIGNED_BACKEND_PAIRS)
  def test_bone_aligned_model_with_rig_converts_rotations_once(
      self,
      world_class: _PlaceholderGNMClass,
      bone_class: _PlaceholderGNMClass,
  ):
    gnm_world = _make_bone_aligned_model(world_class)
    gnm_world.set_deformation_rig(_make_helper_rig(gnm_world))
    gnm_bone = _make_bone_aligned_model(bone_class)
    gnm_bone.set_deformation_rig(_make_helper_rig(gnm_bone))
    xnp = gnm_bone.xnp
    bone_rotations = xnp.asarray(_SAMPLE_ROTATIONS, dtype=xnp.float32)
    world_rotations = gnm_bone.bone_aligned_to_world_aligned_rotations(
        bone_rotations
    )
    translation = xnp.asarray(_SAMPLE_TRANSLATION, dtype=xnp.float32)

    bone_vertices = gnm_bone.vertex_positions_world(
        gnm_bone.template_vertex_positions,
        gnm_bone.template_joint_positions,
        bone_rotations,
        translation,
    )
    expected_vertices = gnm_world.vertex_positions_world(
        gnm_world.template_vertex_positions,
        gnm_world.template_joint_positions,
        world_rotations,
        translation,
    )
    unconverted_vertices = gnm_world.vertex_positions_world(
        gnm_world.template_vertex_positions,
        gnm_world.template_joint_positions,
        bone_rotations,
        translation,
    )
    bone_posed_vertices = gnm_bone(
        rotations=bone_rotations, translation=translation
    )
    expected_posed_vertices = gnm_world(
        rotations=world_rotations, translation=translation
    )

    np.testing.assert_allclose(
        np.asarray(bone_vertices), np.asarray(expected_vertices), atol=1e-5
    )
    self.assertFalse(
        np.allclose(
            np.asarray(bone_vertices),
            np.asarray(unconverted_vertices),
            atol=1e-3,
        )
    )
    np.testing.assert_allclose(
        np.asarray(bone_posed_vertices),
        np.asarray(expected_posed_vertices),
        atol=1e-5,
    )

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_vertex_positions_world_rejects_mismatched_control_joints(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm = _make_bone_aligned_model(placeholder_class)
    gnm.deformation_rig = gnm_deformation_rig.DeformationRig(
        joint_names=('root', 'spine', 'spine_twist'),
        skinning_weights=gnm.xnp.zeros((3, 5), dtype=gnm.xnp.float32),
        control_joint_indices=(0, 1, 1),
        twist_driver_indices=(
            gnm_deformation_rig.NO_TWIST_DRIVER,
            gnm_deformation_rig.NO_TWIST_DRIVER,
            1,
        ),
        twist_fractions=(0.0, 0.0, 0.5),
    )

    with self.assertRaisesRegex(
        ValueError, r'2 control joints.*joint_names has 3 entries'
    ):
      gnm.vertex_positions_world(
          gnm.template_vertex_positions,
          gnm.template_joint_positions,
          gnm.xnp.asarray(_SAMPLE_ROTATIONS, dtype=gnm.xnp.float32),
          gnm.xnp.asarray(_SAMPLE_TRANSLATION, dtype=gnm.xnp.float32),
      )

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_vertex_positions_world_rejects_twist_without_orientations(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm = _make_bone_aligned_model(
        placeholder_class, orientations=None, with_orientations=False
    )
    gnm.set_deformation_rig(_make_helper_rig(gnm))

    with self.assertRaisesRegex(
        ValueError, 'bone_aligned_template_joint_orientations is required'
    ):
      gnm.vertex_positions_world(
          gnm.template_vertex_positions,
          gnm.template_joint_positions,
          gnm.xnp.asarray(_SAMPLE_ROTATIONS, dtype=gnm.xnp.float32),
          gnm.xnp.asarray(_SAMPLE_TRANSLATION, dtype=gnm.xnp.float32),
      )


_CONCRETE_BACKENDS = (
    ('numpy', gnm_numpy.GNM),
    ('jax', gnm_jax.GNM),
    ('tensorflow', gnm_tensorflow.GNM),
    ('pytorch', gnm_pytorch.GNM),
)


def _save_model_dict_to_npz(
    output_path: epath.Path, data_dict: dict[str, Any]
) -> None:
  """Flattens any `deformation_rig` and writes `data_dict` to an `.npz` file."""
  arrays = {
      key: value.value if isinstance(value, enum.Enum) else value
      for key, value in data_dict.items()
      if key != 'deformation_rig'
  }
  rig = data_dict.get('deformation_rig')
  if rig is not None:
    arrays.update(rig.to_flat_dict())
  np.savez(output_path, **arrays)


class DeformationRigFileLoadingTest(parameterized.TestCase):

  @parameterized.named_parameters(*_CONCRETE_BACKENDS)
  def test_from_custom_file_round_trip_with_rig_without_pickle(
      self, gnm_class: _ConcreteGNMClass
  ):
    source = _make_bone_aligned_model(PlaceholderGNM)
    source.set_deformation_rig(_make_helper_rig(source))
    output_path = (
        epath.Path(self.create_tempdir().full_path) / 'model_with_rig.npz'
    )
    _save_model_dict_to_npz(output_path, source.to_numpy_data_dict())

    with np.load(output_path, allow_pickle=False) as archive:
      self.assertIn(f'{gnm_deformation_rig.KEY_PREFIX}joint_names', archive)

    with self.assertNoLogs(level='WARNING'):
      loaded = gnm_class.from_custom_file(output_path)

    loaded_rig = loaded.deformation_rig
    self.assertIsNotNone(loaded_rig)
    self.assertIs(
        enp.get_np_module(loaded_rig.skinning_weights),
        loaded.xnp,
    )
    self.assertEqual(
        loaded_rig.joint_names,
        ('root', 'spine', 'arm', 'arm_twist'),
    )
    np.testing.assert_allclose(
        np.asarray(loaded_rig.skinning_weights),
        _HELPER_WEIGHTS,
        rtol=0.0,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(loaded.skinning_weights),
        _CONTROL_WEIGHTS,
        rtol=0.0,
        atol=1e-6,
    )
    rotations = loaded.xnp.asarray(_SAMPLE_ROTATIONS, dtype=loaded.xnp.float32)
    translation = loaded.xnp.asarray(
        _SAMPLE_TRANSLATION, dtype=loaded.xnp.float32
    )
    loaded_vertices = loaded.vertex_positions_world(
        loaded.template_vertex_positions,
        loaded.template_joint_positions,
        rotations,
        translation,
    )
    source_vertices = source.vertex_positions_world(
        source.template_vertex_positions,
        source.template_joint_positions,
        np.asarray(_SAMPLE_ROTATIONS, dtype=np.float32),
        np.asarray(_SAMPLE_TRANSLATION, dtype=np.float32),
    )
    np.testing.assert_allclose(
        np.asarray(loaded_vertices),
        np.asarray(source_vertices),
        rtol=0.0,
        atol=1e-6,
    )

  @parameterized.named_parameters(*_CONCRETE_BACKENDS)
  def test_from_custom_file_without_rig_keys_leaves_rig_none(
      self, gnm_class: _ConcreteGNMClass
  ):
    source = _make_bone_aligned_model(PlaceholderGNM)
    output_path = (
        epath.Path(self.create_tempdir().full_path) / 'model_without_rig.npz'
    )
    _save_model_dict_to_npz(output_path, source.to_numpy_data_dict())

    with np.load(output_path, allow_pickle=False) as archive:
      self.assertNotIn(f'{gnm_deformation_rig.KEY_PREFIX}joint_names', archive)

    with self.assertNoLogs(level='WARNING'):
      loaded = gnm_class.from_custom_file(output_path)

    self.assertIsNone(loaded.deformation_rig)

  @parameterized.named_parameters(*_CONCRETE_BACKENDS)
  def test_from_custom_file_partial_rig_keys_raises_key_error(
      self, gnm_class: _ConcreteGNMClass
  ):
    source = _make_bone_aligned_model(PlaceholderGNM)
    source.set_deformation_rig(_make_helper_rig(source))
    data_dict = source.to_numpy_data_dict()
    rig = data_dict.pop('deformation_rig')
    flat_rig = rig.to_flat_dict()
    del flat_rig[f'{gnm_deformation_rig.KEY_PREFIX}twist_fractions']
    output_path = (
        epath.Path(self.create_tempdir().full_path) / 'partial_rig.npz'
    )
    _save_model_dict_to_npz(output_path, data_dict | flat_rig)

    with self.assertRaisesRegex(
        KeyError,
        'Missing deformation rig keys: deformation_rig/twist_fractions',
    ):
      gnm_class.from_custom_file(output_path)

  @parameterized.named_parameters(*_CONCRETE_BACKENDS)
  def test_from_custom_file_unknown_rig_key_raises_value_error(
      self, gnm_class: _ConcreteGNMClass
  ):
    source = _make_bone_aligned_model(PlaceholderGNM)
    source.set_deformation_rig(_make_helper_rig(source))
    data_dict = source.to_numpy_data_dict()
    rig = data_dict.pop('deformation_rig')
    flat_rig = rig.to_flat_dict()
    flat_rig[f'{gnm_deformation_rig.KEY_PREFIX}extra_key'] = np.array([1])
    output_path = (
        epath.Path(self.create_tempdir().full_path) / 'unknown_rig_key.npz'
    )
    _save_model_dict_to_npz(output_path, data_dict | flat_rig)

    with self.assertRaisesRegex(
        ValueError,
        'Unknown deformation rig keys: deformation_rig/extra_key',
    ):
      gnm_class.from_custom_file(output_path)


class WithoutHelperJointsTest(parameterized.TestCase):

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_returns_collapsed_copy_leaving_original_unchanged(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm = _make_bone_aligned_model(placeholder_class)
    rig = _make_helper_rig(gnm)
    gnm.set_deformation_rig(rig)
    gnm.skinning_weights = gnm.xnp.zeros((3, 5), dtype=gnm.xnp.float32)

    collapsed = gnm.without_helper_joints()

    self.assertIsNot(collapsed, gnm)
    self.assertIs(type(collapsed), placeholder_class)
    self.assertIsNone(collapsed.deformation_rig)
    self.assertIs(enp.get_np_module(collapsed.skinning_weights), collapsed.xnp)
    np.testing.assert_allclose(
        np.asarray(collapsed.skinning_weights),
        _CONTROL_WEIGHTS,
        rtol=0.0,
        atol=1e-6,
    )
    self.assertIs(gnm.deformation_rig, rig)
    np.testing.assert_array_equal(
        np.asarray(gnm.skinning_weights),
        np.zeros((3, 5), dtype=np.float32),
    )

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_poses_like_rig_without_twist(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm = _make_bone_aligned_model(placeholder_class)
    gnm.set_deformation_rig(_make_helper_rig(gnm))
    untwisted = _make_bone_aligned_model(placeholder_class)
    untwisted.set_deformation_rig(_make_helper_rig(untwisted).without_twist())
    rotations = gnm.xnp.asarray(_SAMPLE_ROTATIONS, dtype=gnm.xnp.float32)
    translation = gnm.xnp.asarray(_SAMPLE_TRANSLATION, dtype=gnm.xnp.float32)

    collapsed = gnm.without_helper_joints()
    collapsed_vertices = collapsed.vertex_positions_world(
        collapsed.template_vertex_positions,
        collapsed.template_joint_positions,
        rotations,
        translation,
    )
    untwisted_vertices = untwisted.vertex_positions_world(
        untwisted.template_vertex_positions,
        untwisted.template_joint_positions,
        rotations,
        translation,
    )

    np.testing.assert_allclose(
        np.asarray(collapsed_vertices),
        np.asarray(untwisted_vertices),
        rtol=0.0,
        atol=1e-6,
    )

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_when_rig_is_none_returns_deep_copy(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm = _make_bone_aligned_model(placeholder_class)

    copied = gnm.without_helper_joints()

    self.assertIsNot(copied, gnm)
    self.assertIs(type(copied), placeholder_class)
    self.assertIsNone(copied.deformation_rig)
    np.testing.assert_array_equal(
        np.asarray(copied.skinning_weights),
        np.asarray(gnm.skinning_weights),
    )
    cast(list[str], copied.joint_names).append('extra')
    self.assertEqual(gnm.joint_names, ['root', 'spine', 'arm'])

  @parameterized.named_parameters(
      ('numpy', PlaceholderGNM),
      ('pytorch', _PlaceholderPyTorchGNM),
  )
  def test_when_rig_is_none_shares_no_array_memory_with_original(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm = _make_bone_aligned_model(placeholder_class)
    expected_weights = np.asarray(gnm.skinning_weights).copy()

    copied = gnm.without_helper_joints()
    copied.skinning_weights[...] = -1.0

    np.testing.assert_array_equal(
        np.asarray(gnm.skinning_weights), expected_weights
    )


def _make_rig_on_other_backend(
    gnm: gnm_xnp.GNM,
) -> gnm_deformation_rig.DeformationRig:
  """Returns a helper rig whose weights live on a different backend."""
  other_weights = (
      jnp.asarray(_HELPER_WEIGHTS, dtype=jnp.float32)
      if gnm.xnp is np
      else np.array(_HELPER_WEIGHTS, dtype=np.float32)
  )
  return dataclasses.replace(
      _make_helper_rig(gnm), skinning_weights=other_weights
  )


class PruneVerticesDeformationRigTest(parameterized.TestCase):

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_prune_vertices_slices_rig_weights_and_resynchronizes_collapsed(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm = _make_bone_aligned_model(placeholder_class)
    rig = _make_helper_rig(gnm)
    gnm.set_deformation_rig(rig)
    gnm.skinning_weights = gnm.xnp.zeros((3, 5), dtype=gnm.xnp.float32)
    keep_vertices = np.array([0, 2, 4], dtype=np.int32)

    gnm.prune_vertices(keep_vertices)

    self.assertEqual(gnm.num_vertices, 3)
    self.assertIsNotNone(gnm.deformation_rig)
    assert gnm.deformation_rig is not None
    self.assertEqual(gnm.deformation_rig.joint_names, rig.joint_names)
    np.testing.assert_array_equal(
        gnm.deformation_rig.control_joint_indices, rig.control_joint_indices
    )
    np.testing.assert_array_equal(
        gnm.deformation_rig.twist_driver_indices, rig.twist_driver_indices
    )
    np.testing.assert_array_equal(
        gnm.deformation_rig.twist_fractions, rig.twist_fractions
    )
    self.assertIs(
        enp.get_np_module(gnm.deformation_rig.skinning_weights), gnm.xnp
    )
    expected_rig_weights = np.array(_HELPER_WEIGHTS, dtype=np.float32)[
        :, keep_vertices
    ]
    expected_collapsed = np.array(_CONTROL_WEIGHTS, dtype=np.float32)[
        :, keep_vertices
    ]
    np.testing.assert_allclose(
        np.asarray(gnm.deformation_rig.skinning_weights),
        expected_rig_weights,
        rtol=0.0,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(gnm.skinning_weights),
        expected_collapsed,
        rtol=0.0,
        atol=1e-6,
    )

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_pruned_model_poses_like_gathered_full_model(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    full_gnm = _make_bone_aligned_model(placeholder_class)
    full_gnm.set_deformation_rig(_make_helper_rig(full_gnm))
    pruned_gnm = _make_bone_aligned_model(placeholder_class)
    pruned_gnm.set_deformation_rig(_make_helper_rig(pruned_gnm))
    keep_vertices = np.array([0, 2, 4], dtype=np.int32)
    rotations = full_gnm.xnp.asarray(
        _SAMPLE_ROTATIONS, dtype=full_gnm.xnp.float32
    )
    translation = full_gnm.xnp.asarray(
        _SAMPLE_TRANSLATION, dtype=full_gnm.xnp.float32
    )

    full_vertices = full_gnm.vertex_positions_world(
        full_gnm.template_vertex_positions,
        full_gnm.template_joint_positions,
        rotations,
        translation,
    )
    pruned_gnm.prune_vertices(keep_vertices)
    pruned_vertices = pruned_gnm.vertex_positions_world(
        pruned_gnm.template_vertex_positions,
        pruned_gnm.template_joint_positions,
        rotations,
        translation,
    )
    collapsed = pruned_gnm.without_helper_joints()
    collapsed_vertices = collapsed.vertex_positions_world(
        collapsed.template_vertex_positions,
        collapsed.template_joint_positions,
        rotations,
        translation,
    )

    np.testing.assert_allclose(
        np.asarray(pruned_vertices),
        np.asarray(full_vertices)[keep_vertices],
        rtol=0.0,
        atol=1e-6,
    )
    self.assertFalse(
        np.allclose(
            np.asarray(pruned_vertices),
            np.asarray(collapsed_vertices),
            atol=1e-2,
        )
    )

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_prune_vertices_without_rig_keeps_rig_none(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm = _make_bone_aligned_model(placeholder_class)
    gnm.prune_vertices(np.array([0, 2, 4], dtype=np.int32))

    self.assertEqual(gnm.num_vertices, 3)
    self.assertIsNone(gnm.deformation_rig)

  @parameterized.named_parameters(
      ('reversed_numpy_view', False),
      ('int64_torch_tensor', True),
  )
  def test_prune_vertices_pytorch_converts_keep_indices(
      self, use_torch_tensor: bool
  ):
    gnm = _make_bone_aligned_model(_PlaceholderPyTorchGNM)
    gnm.set_deformation_rig(_make_helper_rig(gnm))
    expected_indices = [4, 2, 0]
    expected_positions = np.asarray(gnm.template_vertex_positions)[
        expected_indices
    ].copy()
    if use_torch_tensor:
      keep_vertices = gnm.xnp.tensor(expected_indices, dtype=gnm.xnp.int64)
    else:
      keep_vertices = np.array([0, 2, 4], dtype=np.int32)[::-1]

    gnm.prune_vertices(keep_vertices)

    self.assertEqual(gnm.num_vertices, 3)
    self.assertIsNotNone(gnm.deformation_rig)
    assert gnm.deformation_rig is not None
    self.assertIs(
        enp.get_np_module(gnm.deformation_rig.skinning_weights), gnm.xnp
    )
    np.testing.assert_allclose(
        np.asarray(gnm.template_vertex_positions),
        expected_positions,
        rtol=0.0,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(gnm.deformation_rig.skinning_weights),
        np.array(_HELPER_WEIGHTS, dtype=np.float32)[:, expected_indices],
        rtol=0.0,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(gnm.skinning_weights),
        np.array(_CONTROL_WEIGHTS, dtype=np.float32)[:, expected_indices],
        rtol=0.0,
        atol=1e-6,
    )

  @parameterized.named_parameters(
      *_backend_case_product((
          (
              'mismatched_control_joints',
              lambda gnm: dataclasses.replace(
                  _make_helper_rig(gnm),
                  joint_names=('root', 'wrong', 'arm', 'arm_twist'),
              ),
              ValueError,
              'control joints of deformation_rig must match',
          ),
          (
              'wrong_weights_shape',
              lambda gnm: dataclasses.replace(
                  _make_helper_rig(gnm),
                  skinning_weights=gnm.xnp.zeros((4, 4), dtype=gnm.xnp.float32),
              ),
              ValueError,
              'skinning_weights must have shape',
          ),
          (
              'mismatched_backend',
              _make_rig_on_other_backend,
              TypeError,
              'same backend as the model',
          ),
      ))
  )
  def test_prune_vertices_invalid_rig_leaves_model_unchanged(
      self,
      placeholder_class: _PlaceholderGNMClass,
      make_bad_rig: Callable[
          [gnm_xnp.GNM], gnm_deformation_rig.DeformationRig
      ],
      expected_exception: type[Exception],
      expected_regex: str,
  ):
    gnm = _make_bone_aligned_model(placeholder_class)
    bad_rig = make_bad_rig(gnm)
    gnm.deformation_rig = bad_rig
    original_vertices = gnm.template_vertex_positions
    original_weights = gnm.skinning_weights

    with self.assertRaisesRegex(expected_exception, expected_regex):
      gnm.prune_vertices(np.array([0, 2, 4], dtype=np.int32))

    self.assertEqual(gnm.num_vertices, 5)
    self.assertIs(gnm.template_vertex_positions, original_vertices)
    self.assertIs(gnm.skinning_weights, original_weights)
    self.assertIs(gnm.deformation_rig, bad_rig)


def _batched_posing_inputs(
    gnm: gnm_xnp.GNM,
) -> tuple[
    enpt.FloatArray,
    enpt.FloatArray,
    enpt.FloatArray,
    enpt.FloatArray,
]:
  """Returns a batch of 2 `(vertices, joints, rotations, translation)`."""
  xnp = gnm.xnp
  offsets = np.arange(2, dtype=np.float32)[:, None, None] * 0.1
  vertices = (
      np.broadcast_to(np.asarray(gnm.template_vertex_positions), (2, 5, 3))
      + offsets
  )
  joints = (
      np.broadcast_to(np.asarray(gnm.template_joint_positions), (2, 3, 3))
      + offsets * 0.5
  )
  sample_rotations = np.asarray(_SAMPLE_ROTATIONS, dtype=np.float32)
  sample_translation = np.asarray(_SAMPLE_TRANSLATION, dtype=np.float32)
  rotations = np.stack(
      [sample_rotations, -0.8 * sample_rotations + 0.3], axis=0
  ).astype(np.float32)
  translation = np.stack(
      [sample_translation, np.array([-0.3, 0.2, 0.5], dtype=np.float32)],
      axis=0,
  )
  return (
      xnp.asarray(vertices, dtype=xnp.float32),
      xnp.asarray(joints, dtype=xnp.float32),
      xnp.asarray(rotations, dtype=xnp.float32),
      xnp.asarray(translation, dtype=xnp.float32),
  )


def _max_abs_difference(first: npt.ArrayLike, second: npt.ArrayLike) -> float:
  """Returns the largest absolute elementwise difference between two arrays."""
  return float(np.max(np.abs(np.asarray(first) - np.asarray(second))))


class DeformationRigTracingAndPosingTest(parameterized.TestCase):
  """Posing, batching, tracing, and gradient tests for deformation rigs."""

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_helper_rig_with_twist_differs_from_collapsed_and_batches(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm = _make_bone_aligned_model(placeholder_class)
    gnm.set_deformation_rig(_make_helper_rig(gnm))
    collapsed = _make_bone_aligned_model(placeholder_class)
    vertices, joints, rotations, translation = _batched_posing_inputs(gnm)

    batched = gnm.vertex_positions_world(
        vertices, joints, rotations, translation
    )
    collapsed_batched = collapsed.vertex_positions_world(
        vertices, joints, rotations, translation
    )
    first_item = gnm.vertex_positions_world(
        vertices[0], joints[0], rotations[0], translation[0]
    )
    second_item = gnm.vertex_positions_world(
        vertices[1], joints[1], rotations[1], translation[1]
    )
    unbatched_stack = np.stack(
        [np.asarray(first_item), np.asarray(second_item)]
    )

    np.testing.assert_allclose(
        np.asarray(batched), unbatched_stack, rtol=0.0, atol=1e-6
    )
    self.assertGreater(_max_abs_difference(batched, collapsed_batched), 1e-2)

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_directly_assigned_rig_without_helpers_skins_with_rig_weights(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm = _make_bone_aligned_model(placeholder_class)
    replacement_weights = gnm.xnp.asarray(
        _REPLACEMENT_WEIGHTS, dtype=gnm.xnp.float32
    )
    gnm.deformation_rig = gnm_deformation_rig.DeformationRig.identity(
        gnm.joint_names, replacement_weights
    )
    expected_model = _make_bone_aligned_model(placeholder_class)
    expected_model.skinning_weights = replacement_weights
    rotations = gnm.xnp.asarray(_SAMPLE_ROTATIONS, dtype=gnm.xnp.float32)
    translation = gnm.xnp.asarray(_SAMPLE_TRANSLATION, dtype=gnm.xnp.float32)

    actual = gnm.vertex_positions_world(
        gnm.template_vertex_positions,
        gnm.template_joint_positions,
        rotations,
        translation,
    )
    expected = expected_model.vertex_positions_world(
        expected_model.template_vertex_positions,
        expected_model.template_joint_positions,
        rotations,
        translation,
    )

    np.testing.assert_allclose(
        np.asarray(actual), np.asarray(expected), rtol=0.0, atol=1e-6
    )

  @parameterized.named_parameters(
      ('jax_eager', jnp.asarray, lambda pose: pose),
      ('jax_jit', jnp.asarray, jax.jit),
      ('tensorflow_eager', tf.constant, lambda pose: pose),
      ('tensorflow_function', tf.constant, tf.function),
  )
  def test_numpy_model_with_helpers_poses_arrays_of_another_backend(
      self,
      to_backend: Callable[[npt.NDArray[np.float32]], object],
      transform: Callable[[Callable[..., object]], Callable[..., object]],
  ):
    gnm = _make_bone_aligned_model(PlaceholderGNM)
    gnm.set_deformation_rig(_make_helper_rig(gnm))
    numpy_inputs = (
        gnm.template_vertex_positions,
        gnm.template_joint_positions,
        np.asarray(_SAMPLE_ROTATIONS, dtype=np.float32),
        np.asarray(_SAMPLE_TRANSLATION, dtype=np.float32),
    )
    expected = gnm.vertex_positions_world(*numpy_inputs)

    actual = transform(gnm.vertex_positions_world)(
        *(to_backend(value) for value in numpy_inputs)
    )

    np.testing.assert_allclose(
        np.asarray(actual), expected, rtol=0.0, atol=1e-6
    )

  def test_jax_jit_set_deformation_rig_matches_expected_gradients(self):
    gnm = _make_bone_aligned_model(_PlaceholderJaxGNM)
    static_rig = _make_helper_rig(gnm)

    def loss(weights):
      local_gnm = copy.copy(gnm)
      local_gnm.set_deformation_rig(
          dataclasses.replace(static_rig, skinning_weights=weights)
      )
      return jnp.sum(local_gnm.skinning_weights**2)

    helper_weights = jnp.asarray(_HELPER_WEIGHTS, dtype=jnp.float32)
    value, gradient = jax.jit(jax.value_and_grad(loss))(helper_weights)

    np.testing.assert_allclose(
        float(value),
        float(np.sum(np.array(_CONTROL_WEIGHTS, dtype=np.float32) ** 2)),
        atol=1e-6,
    )
    self.assertEqual(gradient.shape, (4, 5))
    self.assertTrue(np.all(np.isfinite(np.asarray(gradient))))
    expected_gradient = (
        2.0
        * np.asarray(_CONTROL_WEIGHTS, dtype=np.float32)[
            static_rig.control_joint_indices
        ]
    )
    np.testing.assert_allclose(
        np.asarray(gradient), expected_gradient, rtol=0.0, atol=1e-6
    )

  def test_jax_jit_with_helpers_matches_eager_and_has_finite_gradients(self):
    gnm = _make_bone_aligned_model(_PlaceholderJaxGNM)
    static_rig = _make_helper_rig(gnm)
    gnm.set_deformation_rig(static_rig)
    rotations = jnp.asarray(_SAMPLE_ROTATIONS, dtype=jnp.float32)
    translation = jnp.asarray(_SAMPLE_TRANSLATION, dtype=jnp.float32)
    helper_weights = jnp.asarray(_HELPER_WEIGHTS, dtype=jnp.float32)
    eager_vertices = gnm.vertex_positions_world(
        gnm.template_vertex_positions,
        gnm.template_joint_positions,
        rotations,
        translation,
    )

    def pose(rotations_input, translation_input, weights_input):
      local_gnm = copy.copy(gnm)
      local_gnm.set_deformation_rig(
          dataclasses.replace(static_rig, skinning_weights=weights_input)
      )
      return local_gnm.vertex_positions_world(
          local_gnm.template_vertex_positions,
          local_gnm.template_joint_positions,
          rotations_input,
          translation_input,
      )

    jitted_vertices = jax.jit(pose)(rotations, translation, helper_weights)
    np.testing.assert_allclose(
        np.asarray(jitted_vertices),
        np.asarray(eager_vertices),
        rtol=0.0,
        atol=1e-6,
    )

    def loss(rotations_input, translation_input, weights_input):
      return jnp.sum(
          pose(rotations_input, translation_input, weights_input) ** 2
      )

    value, (rotations_gradient, translation_gradient, weights_gradient) = (
        jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2)))(
            rotations, translation, helper_weights
        )
    )
    self.assertTrue(np.isfinite(float(value)))
    self.assertEqual(rotations_gradient.shape, (3, 3))
    self.assertEqual(translation_gradient.shape, (3,))
    self.assertEqual(weights_gradient.shape, (4, 5))
    self.assertTrue(np.all(np.isfinite(np.asarray(rotations_gradient))))
    self.assertTrue(np.all(np.isfinite(np.asarray(translation_gradient))))
    self.assertTrue(np.all(np.isfinite(np.asarray(weights_gradient))))
    self.assertGreater(float(jnp.abs(rotations_gradient).sum()), 0.0)
    self.assertGreater(float(jnp.abs(translation_gradient).sum()), 0.0)
    self.assertGreater(float(jnp.abs(weights_gradient).sum()), 0.0)
    self.assertGreater(float(jnp.abs(weights_gradient[3]).sum()), 0.0)

  def test_jax_grad_with_helpers_finite_at_zero_rotations(self):
    gnm = _make_bone_aligned_model(_PlaceholderJaxGNM)
    gnm.set_deformation_rig(_make_helper_rig(gnm))
    translation = jnp.asarray(_SAMPLE_TRANSLATION, dtype=jnp.float32)

    def loss(rotations_input):
      vertices = gnm.vertex_positions_world(
          gnm.template_vertex_positions,
          gnm.template_joint_positions,
          rotations_input,
          translation,
      )
      return jnp.sum(vertices**2)

    zero_rotations = jnp.zeros((3, 3), dtype=jnp.float32)
    gradient = jax.jit(jax.grad(loss))(zero_rotations)
    self.assertEqual(gradient.shape, (3, 3))
    self.assertTrue(np.all(np.isfinite(np.asarray(gradient))))
    self.assertGreater(float(jnp.abs(gradient[2]).sum()), 0.0)
    step = 1e-2
    jitted_loss = jax.jit(loss)
    finite_difference = np.array([
        (
            float(jitted_loss(zero_rotations.at[2, axis].set(step)))
            - float(jitted_loss(zero_rotations.at[2, axis].set(-step)))
        )
        / (2.0 * step)
        for axis in range(3)
    ])
    np.testing.assert_allclose(
        np.asarray(gradient[2]), finite_difference, rtol=0.0, atol=1e-3
    )

  @parameterized.named_parameters(
      ('graph', False),
      ('xla', True),
  )
  def test_tf_function_set_deformation_rig_matches_expected_gradients(
      self, jit_compile: bool
  ):
    gnm = _make_bone_aligned_model(_PlaceholderTensorFlowGNM)
    static_rig = _make_helper_rig(gnm)
    weights_variable = tf.Variable(_HELPER_WEIGHTS, dtype=tf.float32)

    @tf.function(jit_compile=jit_compile)
    def collapse_and_gradient():
      with tf.GradientTape() as tape:
        local_gnm = copy.copy(gnm)
        local_gnm.set_deformation_rig(
            dataclasses.replace(static_rig, skinning_weights=weights_variable)
        )
        collapsed = local_gnm.skinning_weights
        loss = tf.reduce_sum(collapsed**2)
      return collapsed, tape.gradient(loss, weights_variable)

    with self.assertNoLogs(level='WARNING'):
      collapsed, gradient = collapse_and_gradient()

    np.testing.assert_allclose(
        collapsed.numpy(), _CONTROL_WEIGHTS, rtol=0.0, atol=1e-6
    )
    self.assertIsNotNone(gradient)
    self.assertEqual(tuple(gradient.shape), (4, 5))
    self.assertTrue(np.all(np.isfinite(gradient.numpy())))
    expected_gradient = (
        2.0
        * np.asarray(_CONTROL_WEIGHTS, dtype=np.float32)[
            static_rig.control_joint_indices
        ]
    )
    np.testing.assert_allclose(
        gradient.numpy(), expected_gradient, rtol=0.0, atol=1e-6
    )

  @parameterized.named_parameters(
      ('graph', False),
      ('xla', True),
  )
  def test_tf_function_without_helpers_matches_eager_with_finite_gradients(
      self, jit_compile: bool
  ):
    gnm = _make_bone_aligned_model(_PlaceholderTensorFlowGNM)
    rotations_variable = tf.Variable(_SAMPLE_ROTATIONS, dtype=tf.float32)
    translation_variable = tf.Variable(_SAMPLE_TRANSLATION, dtype=tf.float32)
    eager_vertices = gnm.vertex_positions_world(
        gnm.template_vertex_positions,
        gnm.template_joint_positions,
        tf.constant(_SAMPLE_ROTATIONS, dtype=tf.float32),
        tf.constant(_SAMPLE_TRANSLATION, dtype=tf.float32),
    )

    @tf.function(jit_compile=jit_compile)
    def pose():
      with tf.GradientTape() as tape:
        vertices = gnm.vertex_positions_world(
            gnm.template_vertex_positions,
            gnm.template_joint_positions,
            rotations_variable,
            translation_variable,
        )
        loss = tf.reduce_sum(vertices**2)
      return vertices, tape.gradient(loss, rotations_variable)

    with self.assertNoLogs(level='WARNING'):
      vertices, rotations_gradient = pose()

    np.testing.assert_allclose(
        vertices.numpy(), eager_vertices.numpy(), rtol=0.0, atol=1e-6
    )
    self.assertIsNotNone(rotations_gradient)
    self.assertTrue(np.all(np.isfinite(rotations_gradient.numpy())))
    self.assertGreater(float(np.abs(rotations_gradient.numpy()).sum()), 0.0)

  @parameterized.named_parameters(
      ('graph', False),
      ('xla', True),
  )
  def test_tf_function_with_helpers_matches_eager_with_finite_gradients(
      self, jit_compile: bool
  ):
    gnm = _make_bone_aligned_model(_PlaceholderTensorFlowGNM)
    gnm.set_deformation_rig(_make_helper_rig(gnm))
    collapsed = _make_bone_aligned_model(_PlaceholderTensorFlowGNM)
    rotations_variable = tf.Variable(_SAMPLE_ROTATIONS, dtype=tf.float32)
    translation_variable = tf.Variable(_SAMPLE_TRANSLATION, dtype=tf.float32)
    eager_vertices = gnm.vertex_positions_world(
        gnm.template_vertex_positions,
        gnm.template_joint_positions,
        tf.constant(_SAMPLE_ROTATIONS, dtype=tf.float32),
        tf.constant(_SAMPLE_TRANSLATION, dtype=tf.float32),
    )
    collapsed_vertices = collapsed.vertex_positions_world(
        collapsed.template_vertex_positions,
        collapsed.template_joint_positions,
        tf.constant(_SAMPLE_ROTATIONS, dtype=tf.float32),
        tf.constant(_SAMPLE_TRANSLATION, dtype=tf.float32),
    )

    @tf.function(jit_compile=jit_compile)
    def pose_with_helpers():
      with tf.GradientTape() as tape:
        vertices = gnm.vertex_positions_world(
            gnm.template_vertex_positions,
            gnm.template_joint_positions,
            rotations_variable,
            translation_variable,
        )
        loss = tf.reduce_sum(vertices**2)
      rotations_gradient, translation_gradient = tape.gradient(
          loss, [rotations_variable, translation_variable]
      )
      return vertices, rotations_gradient, translation_gradient

    with self.assertNoLogs(level='WARNING'):
      vertices, rotations_gradient, translation_gradient = pose_with_helpers()

    np.testing.assert_allclose(
        vertices.numpy(), eager_vertices.numpy(), rtol=0.0, atol=1e-6
    )
    self.assertGreater(_max_abs_difference(vertices, collapsed_vertices), 1e-2)
    self.assertIsNotNone(rotations_gradient)
    self.assertIsNotNone(translation_gradient)
    self.assertTrue(np.all(np.isfinite(rotations_gradient.numpy())))
    self.assertTrue(np.all(np.isfinite(translation_gradient.numpy())))
    self.assertGreater(float(np.abs(rotations_gradient.numpy()).sum()), 0.0)
    self.assertGreater(float(np.abs(translation_gradient.numpy()).sum()), 0.0)

  def _assert_finite_gradient(
      self, tensor: torch.Tensor, expected_shape: tuple[int, ...]
  ) -> torch.Tensor:
    """Asserts `tensor.grad` is present, finite, and has `expected_shape`."""
    gradient = tensor.grad
    self.assertIsNotNone(gradient)
    self.assertEqual(tuple(gradient.shape), expected_shape)
    self.assertTrue(np.all(np.isfinite(gradient.detach().numpy())))
    return gradient

  def test_pytorch_posing_nonzero_rotations_produces_finite_gradients(self):
    gnm = _make_bone_aligned_model(_PlaceholderPyTorchGNM)
    gnm.set_deformation_rig(_make_helper_rig(gnm))
    rotations = torch.tensor(
        _SAMPLE_ROTATIONS, dtype=torch.float32, requires_grad=True
    )
    translation = torch.tensor(
        _SAMPLE_TRANSLATION, dtype=torch.float32, requires_grad=True
    )

    vertices = gnm.vertex_positions_world(
        gnm.template_vertex_positions,
        gnm.template_joint_positions,
        rotations,
        translation,
    )
    (vertices**2).sum().backward()

    rotations_gradient = self._assert_finite_gradient(rotations, (3, 3))
    translation_gradient = self._assert_finite_gradient(translation, (3,))
    self.assertGreater(float(rotations_gradient.abs().sum()), 0.0)
    self.assertGreater(float(translation_gradient.abs().sum()), 0.0)

  def test_pytorch_posing_zero_rotations_produces_finite_gradients(self):
    gnm = _make_bone_aligned_model(_PlaceholderPyTorchGNM)
    gnm.set_deformation_rig(_make_helper_rig(gnm))
    zero_rotations = torch.zeros(
        (3, 3), dtype=torch.float32, requires_grad=True
    )
    translation = torch.tensor(
        _SAMPLE_TRANSLATION, dtype=torch.float32, requires_grad=True
    )

    vertices = gnm.vertex_positions_world(
        gnm.template_vertex_positions,
        gnm.template_joint_positions,
        zero_rotations,
        translation,
    )
    (vertices**2).sum().backward()

    rotations_gradient = self._assert_finite_gradient(zero_rotations, (3, 3))
    translation_gradient = self._assert_finite_gradient(translation, (3,))
    self.assertGreater(float(rotations_gradient.abs().sum()), 0.0)
    self.assertGreater(float(translation_gradient.abs().sum()), 0.0)

  def test_pytorch_call_nonzero_rotations_produces_finite_gradients(self):
    gnm = _make_bone_aligned_model(_PlaceholderPyTorchGNM)
    gnm.set_deformation_rig(_make_helper_rig(gnm))
    identity = torch.tensor([0.3], dtype=torch.float32, requires_grad=True)
    rotations = torch.tensor(
        _SAMPLE_ROTATIONS, dtype=torch.float32, requires_grad=True
    )
    translation = torch.tensor(
        _SAMPLE_TRANSLATION, dtype=torch.float32, requires_grad=True
    )

    posed_vertices = gnm(
        identity=identity, rotations=rotations, translation=translation
    )
    (posed_vertices**2).sum().backward()

    identity_gradient = self._assert_finite_gradient(identity, (1,))
    rotations_gradient = self._assert_finite_gradient(rotations, (3, 3))
    translation_gradient = self._assert_finite_gradient(translation, (3,))
    self.assertGreater(float(identity_gradient.abs().sum()), 0.0)
    self.assertGreater(float(rotations_gradient.abs().sum()), 0.0)
    self.assertGreater(float(translation_gradient.abs().sum()), 0.0)

  def test_pytorch_call_zero_rotations_produces_finite_gradients(self):
    gnm = _make_bone_aligned_model(_PlaceholderPyTorchGNM)
    gnm.set_deformation_rig(_make_helper_rig(gnm))
    identity = torch.tensor([0.3], dtype=torch.float32, requires_grad=True)
    rotations = torch.zeros((3, 3), dtype=torch.float32, requires_grad=True)
    translation = torch.tensor(
        _SAMPLE_TRANSLATION, dtype=torch.float32, requires_grad=True
    )

    posed_vertices = gnm(
        identity=identity, rotations=rotations, translation=translation
    )
    (posed_vertices**2).sum().backward()

    identity_gradient = self._assert_finite_gradient(identity, (1,))
    rotations_gradient = self._assert_finite_gradient(rotations, (3, 3))
    translation_gradient = self._assert_finite_gradient(translation, (3,))
    self.assertGreater(float(identity_gradient.abs().sum()), 0.0)
    self.assertGreater(float(rotations_gradient.abs().sum()), 0.0)
    self.assertGreater(float(translation_gradient.abs().sum()), 0.0)


_PLACEHOLDER_TO_CONCRETE_BACKENDS: tuple[
    tuple[str, _PlaceholderGNMClass, _ConcreteGNMClass], ...
] = (
    ('numpy', PlaceholderGNM, gnm_numpy.GNM),
    ('jax', _PlaceholderJaxGNM, gnm_jax.GNM),
    ('tensorflow', _PlaceholderTensorFlowGNM, gnm_tensorflow.GNM),
    ('pytorch', _PlaceholderPyTorchGNM, gnm_pytorch.GNM),
)

# Backends that reject out-of-bounds indices while slicing rig weights, before
# mutating the mesh arrays. JAX does not raise on out-of-bounds gather, and
# TensorFlow raises only later while pruning the mesh arrays.
_OUT_OF_BOUNDS_PRUNE_BACKENDS: tuple[
    tuple[
        str,
        _PlaceholderGNMClass,
        type[Exception] | tuple[type[Exception], ...],
        str,
    ],
    ...,
] = (
    ('numpy', PlaceholderGNM, IndexError, 'out of bounds'),
    (
        'pytorch',
        _PlaceholderPyTorchGNM,
        (RuntimeError, IndexError),
        'out of (DATA bounds|range)',
    ),
)


def _from_gnm_backend_pairs() -> (
    tuple[tuple[str, _PlaceholderGNMClass, _ConcreteGNMClass], ...]
):
  """Returns `(case_name, source_placeholder_class, target_concrete_class)`."""
  pairs: list[tuple[str, _PlaceholderGNMClass, _ConcreteGNMClass]] = []
  for source_name, source_class in _PLACEHOLDER_BACKENDS:
    for target_name, target_class in _CONCRETE_BACKENDS:
      pairs.append(
          (f'{source_name}_to_{target_name}', source_class, target_class)
      )
  return tuple(pairs)


def _case_product_for_backends(
    backends: Sequence[tuple[str, object]],
    cases: Sequence[tuple[object, ...]],
) -> tuple[tuple[object, ...], ...]:
  """Cross-products `backends` with named test cases."""
  return tuple(
      (f'{backend_name}_{case[0]}', backend_class, *case[1:])
      for (backend_name, backend_class), case in itertools.product(
          backends, cases
      )
  )


def _assert_rigs_equal(
    test_case: absltest.TestCase,
    actual: gnm_deformation_rig.DeformationRig | None,
    expected: gnm_deformation_rig.DeformationRig,
    *,
    expected_xnp: enp.NpModule,
) -> None:
  """Asserts two `DeformationRig` instances match in metadata, backend, data."""
  if actual is None:
    test_case.fail('Expected a DeformationRig, got None.')
  test_case.assertIs(enp.get_np_module(actual.skinning_weights), expected_xnp)
  test_case.assertEqual(actual.joint_names, expected.joint_names)
  np.testing.assert_array_equal(
      actual.control_joint_indices, expected.control_joint_indices
  )
  np.testing.assert_array_equal(
      actual.twist_driver_indices, expected.twist_driver_indices
  )
  np.testing.assert_array_equal(
      actual.twist_fractions, expected.twist_fractions
  )
  np.testing.assert_allclose(
      np.asarray(actual.skinning_weights),
      np.asarray(expected.skinning_weights),
      rtol=0.0,
      atol=1e-6,
  )


def _assert_data_dicts_equal(
    test_case: absltest.TestCase,
    actual: Mapping[str, object],
    expected: Mapping[str, object],
) -> None:
  """Asserts two `to_numpy_data_dict()` mappings match across all keys."""
  test_case.assertEqual(set(actual), set(expected))
  for key, expected_value in expected.items():
    actual_value = actual[key]
    if isinstance(expected_value, gnm_deformation_rig.DeformationRig):
      if not isinstance(actual_value, gnm_deformation_rig.DeformationRig):
        test_case.fail(f'Expected a DeformationRig for {key!r}.')
      _assert_rigs_equal(
          test_case, actual_value, expected_value, expected_xnp=np
      )
    elif isinstance(expected_value, np.ndarray):
      if not isinstance(actual_value, np.ndarray):
        test_case.fail(f'Expected a NumPy array for {key!r}.')
      if np.issubdtype(expected_value.dtype, np.floating):
        np.testing.assert_allclose(
            actual_value, expected_value, rtol=0.0, atol=1e-6
        )
      else:
        np.testing.assert_array_equal(actual_value, expected_value)
    else:
      test_case.assertEqual(actual_value, expected_value)


def _to_backend_int_indices(
    gnm: gnm_xnp.GNM, indices: Sequence[int]
) -> enpt.IntArray:
  """Converts Python integer indices into a backend-native int32 array."""
  xnp = gnm.xnp
  if xnp is torch:
    return torch.tensor(indices, dtype=torch.int32)
  return xnp.asarray(indices, dtype=xnp.int32)


class DeformationRigSerializationAndPruningTest(parameterized.TestCase):
  """Serialization, collapse, and vertex-pruning tests for deformation rigs."""

  @parameterized.named_parameters(*_from_gnm_backend_pairs())
  def test_from_gnm_preserves_data_dict_without_helpers(
      self,
      source_class: _PlaceholderGNMClass,
      target_class: _ConcreteGNMClass,
  ):
    source = _make_bone_aligned_model(source_class)
    expected_dict = source.to_numpy_data_dict()

    converted = target_class.from_gnm(source)

    self.assertIsNone(converted.deformation_rig)
    _assert_data_dicts_equal(
        self, converted.to_numpy_data_dict(), expected_dict
    )

  @parameterized.named_parameters(*_PLACEHOLDER_TO_CONCRETE_BACKENDS)
  def test_from_gnm_preserves_posing_of_directly_assigned_helperless_rig(
      self,
      source_class: _PlaceholderGNMClass,
      target_class: _ConcreteGNMClass,
  ):
    source = _make_bone_aligned_model(source_class)
    source.deformation_rig = gnm_deformation_rig.DeformationRig.identity(
        source.joint_names,
        source.xnp.asarray(_REPLACEMENT_WEIGHTS, dtype=source.xnp.float32),
    )
    rotations = source.xnp.asarray(_SAMPLE_ROTATIONS, dtype=source.xnp.float32)
    translation = source.xnp.asarray(
        _SAMPLE_TRANSLATION, dtype=source.xnp.float32
    )

    converted = target_class.from_gnm(source)

    self.assertIsNone(converted.deformation_rig)
    np.testing.assert_allclose(
        np.asarray(converted(rotations=rotations, translation=translation)),
        np.asarray(source(rotations=rotations, translation=translation)),
        rtol=0.0,
        atol=1e-6,
    )

  @parameterized.named_parameters(*_from_gnm_backend_pairs())
  def test_from_gnm_preserves_rig_and_posing_across_all_backend_pairs(
      self,
      source_class: _PlaceholderGNMClass,
      target_class: _ConcreteGNMClass,
  ):
    source = _make_bone_aligned_model(source_class)
    rig = _make_helper_rig(source)
    source.set_deformation_rig(rig)

    converted = target_class.from_gnm(source)

    _assert_rigs_equal(
        self, converted.deformation_rig, rig, expected_xnp=converted.xnp
    )
    _assert_data_dicts_equal(
        self, converted.to_numpy_data_dict(), source.to_numpy_data_dict()
    )
    source_vertices = source(
        rotations=source.xnp.asarray(
            _SAMPLE_ROTATIONS, dtype=source.xnp.float32
        ),
        translation=source.xnp.asarray(
            _SAMPLE_TRANSLATION, dtype=source.xnp.float32
        ),
    )
    target_vertices = converted(
        rotations=converted.xnp.asarray(
            _SAMPLE_ROTATIONS, dtype=converted.xnp.float32
        ),
        translation=converted.xnp.asarray(
            _SAMPLE_TRANSLATION, dtype=converted.xnp.float32
        ),
    )
    np.testing.assert_allclose(
        np.asarray(target_vertices),
        np.asarray(source_vertices),
        rtol=0.0,
        atol=1e-6,
    )

  @parameterized.named_parameters(*_CONCRETE_BACKENDS)
  def test_file_with_rig_and_unknown_key_warns_only_about_unknown_key(
      self, gnm_class: _ConcreteGNMClass
  ):
    source = _make_bone_aligned_model(PlaceholderGNM)
    rig = _make_helper_rig(source)
    source.set_deformation_rig(rig)
    output_path = epath.Path(self.create_tempdir().full_path) / 'extra_key.npz'
    _save_model_dict_to_npz(
        output_path,
        source.to_numpy_data_dict()
        | {'unrelated_extra': np.zeros((1,), dtype=np.float32)},
    )

    with self.assertLogs(level='WARNING') as logs:
      reloaded = gnm_class.from_custom_file(output_path)

    joined_warnings = '\n'.join(logs.output)
    self.assertIn('unrelated_extra', joined_warnings)
    self.assertNotIn('deformation_rig', joined_warnings)
    _assert_rigs_equal(
        self, reloaded.deformation_rig, rig, expected_xnp=reloaded.xnp
    )

  @parameterized.named_parameters(
      *_case_product_for_backends(
          _CONCRETE_BACKENDS,
          (
              (
                  'out_of_range_control_index',
                  lambda: {
                      'deformation_rig/control_joint_indices': np.array(
                          [0, 1, 2, 9], dtype=np.int32
                      )
                  },
                  'control_joint_indices',
              ),
              (
                  'wrong_vertex_count',
                  lambda: {
                      'deformation_rig/skinning_weights': np.zeros(
                          (4, 6), dtype=np.float32
                      )
                  },
                  'skinning_weights must have shape',
              ),
              (
                  'mismatched_control_joints',
                  lambda: {
                      'deformation_rig/joint_names': np.array(
                          ['root', 'spine', 'other', 'arm_twist'],
                          dtype=np.str_,
                      )
                  },
                  'control joints of deformation_rig must match',
              ),
          ),
      )
  )
  def test_file_with_invalid_rig_raises_value_error(
      self,
      gnm_class: _ConcreteGNMClass,
      overrides_factory: Callable[[], Mapping[str, npt.NDArray[np.generic]]],
      expected_regex: str,
  ):
    source = _make_bone_aligned_model(PlaceholderGNM)
    source.set_deformation_rig(_make_helper_rig(source))
    data_dict = source.to_numpy_data_dict()
    flat_rig = data_dict.pop('deformation_rig').to_flat_dict()
    output_path = (
        epath.Path(self.create_tempdir().full_path) / 'invalid_rig.npz'
    )
    _save_model_dict_to_npz(
        output_path, data_dict | flat_rig | dict(overrides_factory())
    )

    with self.assertRaisesRegex(ValueError, expected_regex):
      gnm_class.from_custom_file(output_path)

  def test_without_helper_joints_numpy_with_helpers_shares_no_memory(self):
    gnm = _make_bone_aligned_model(PlaceholderGNM)
    rig = _make_helper_rig(gnm)
    gnm.set_deformation_rig(rig)
    expected_weights = np.asarray(gnm.skinning_weights).copy()
    expected_helper_weights = np.asarray(rig.skinning_weights).copy()
    expected_template = np.asarray(gnm.template_vertex_positions).copy()

    collapsed = gnm.without_helper_joints()
    collapsed.skinning_weights[...] = -3.0
    collapsed.template_vertex_positions[...] = 99.0

    np.testing.assert_array_equal(gnm.skinning_weights, expected_weights)
    np.testing.assert_array_equal(
        gnm.template_vertex_positions, expected_template
    )
    deformation_rig = gnm.deformation_rig
    self.assertIsNotNone(deformation_rig)
    np.testing.assert_array_equal(
        deformation_rig.skinning_weights, expected_helper_weights
    )

  def test_without_helper_joints_numpy_without_helpers_shares_no_memory(self):
    gnm = _make_bone_aligned_model(PlaceholderGNM)
    expected_weights = np.asarray(gnm.skinning_weights).copy()
    expected_template = np.asarray(gnm.template_vertex_positions).copy()

    collapsed = gnm.without_helper_joints()
    collapsed.skinning_weights[...] = -3.0
    collapsed.template_vertex_positions[...] = 99.0

    np.testing.assert_array_equal(gnm.skinning_weights, expected_weights)
    np.testing.assert_array_equal(
        gnm.template_vertex_positions, expected_template
    )

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_without_helper_joints_without_helpers_poses_like_original(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm = _make_bone_aligned_model(placeholder_class)
    collapsed = gnm.without_helper_joints()
    rotations = gnm.xnp.asarray(_SAMPLE_ROTATIONS, dtype=gnm.xnp.float32)
    translation = gnm.xnp.asarray(_SAMPLE_TRANSLATION, dtype=gnm.xnp.float32)

    np.testing.assert_allclose(
        np.asarray(collapsed(rotations=rotations, translation=translation)),
        np.asarray(gnm(rotations=rotations, translation=translation)),
        rtol=0.0,
        atol=1e-6,
    )

  @parameterized.named_parameters(*_PLACEHOLDER_TO_CONCRETE_BACKENDS)
  def test_without_helper_joints_result_data_dict_and_file_omit_rig(
      self,
      placeholder_class: _PlaceholderGNMClass,
      concrete_class: _ConcreteGNMClass,
  ):
    gnm = _make_bone_aligned_model(placeholder_class)
    gnm.set_deformation_rig(_make_helper_rig(gnm))
    expected_data_dict = {
        key: value
        for key, value in gnm.to_numpy_data_dict().items()
        if key != 'deformation_rig'
    }

    collapsed = gnm.without_helper_joints()
    collapsed_data_dict = collapsed.to_numpy_data_dict()
    self.assertNotIn('deformation_rig', collapsed_data_dict)
    _assert_data_dicts_equal(self, collapsed_data_dict, expected_data_dict)

    output_path = (
        epath.Path(self.create_tempdir().full_path) / 'without_helpers.npz'
    )
    _save_model_dict_to_npz(output_path, collapsed_data_dict)
    with np.load(output_path, allow_pickle=False) as archive:
      self.assertEmpty([
          key
          for key in archive.files
          if key.startswith(gnm_deformation_rig.KEY_PREFIX)
      ])
    with self.assertNoLogs(level='WARNING'):
      reloaded = concrete_class.from_custom_file(output_path)
    self.assertIsNone(reloaded.deformation_rig)

  @parameterized.named_parameters(
      *_backend_case_product((
          ('python_list', [4, 2, 0]),
          ('int64_numpy_array', np.array([4, 2, 0], dtype=np.int64)),
      ))
  )
  def test_prune_vertices_accepts_array_like_indices(
      self,
      placeholder_class: _PlaceholderGNMClass,
      keep_vertices: npt.ArrayLike,
  ):
    reference = _make_bone_aligned_model(placeholder_class)
    reference.set_deformation_rig(_make_helper_rig(reference))
    candidate = copy.deepcopy(reference)

    reference.prune_vertices(np.array([4, 2, 0], dtype=np.int32))
    candidate.prune_vertices(keep_vertices)

    _assert_data_dicts_equal(
        self, candidate.to_numpy_data_dict(), reference.to_numpy_data_dict()
    )

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_prune_vertices_accepts_backend_native_indices(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    reference = _make_bone_aligned_model(placeholder_class)
    reference.set_deformation_rig(_make_helper_rig(reference))
    candidate = copy.deepcopy(reference)

    reference.prune_vertices(np.array([4, 2, 0], dtype=np.int32))
    candidate.prune_vertices(_to_backend_int_indices(candidate, [4, 2, 0]))

    _assert_data_dicts_equal(
        self, candidate.to_numpy_data_dict(), reference.to_numpy_data_dict()
    )

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_prune_vertices_commutes_with_without_helper_joints(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm_prune_first = _make_bone_aligned_model(placeholder_class)
    gnm_prune_first.set_deformation_rig(_make_helper_rig(gnm_prune_first))
    gnm_collapse_first = copy.deepcopy(gnm_prune_first)
    keep_vertices = np.array([3, 1, 2, 0], dtype=np.int32)

    gnm_prune_first.prune_vertices(keep_vertices)
    pruned_then_collapsed = gnm_prune_first.without_helper_joints()

    collapsed_then_pruned = gnm_collapse_first.without_helper_joints()
    collapsed_then_pruned.prune_vertices(keep_vertices)

    _assert_data_dicts_equal(
        self,
        pruned_then_collapsed.to_numpy_data_dict(),
        collapsed_then_pruned.to_numpy_data_dict(),
    )
    xnp = pruned_then_collapsed.xnp
    rotations = xnp.asarray(_SAMPLE_ROTATIONS, dtype=xnp.float32)
    translation = xnp.asarray(_SAMPLE_TRANSLATION, dtype=xnp.float32)
    np.testing.assert_allclose(
        np.asarray(
            pruned_then_collapsed(rotations=rotations, translation=translation)
        ),
        np.asarray(
            collapsed_then_pruned(rotations=rotations, translation=translation)
        ),
        rtol=0.0,
        atol=1e-6,
    )

  @parameterized.named_parameters(*_PLACEHOLDER_TO_CONCRETE_BACKENDS)
  def test_prune_vertices_result_round_trips_through_file_and_from_gnm(
      self,
      placeholder_class: _PlaceholderGNMClass,
      concrete_class: _ConcreteGNMClass,
  ):
    pruned = _make_bone_aligned_model(placeholder_class)
    pruned.set_deformation_rig(_make_helper_rig(pruned))
    pruned.prune_vertices(np.array([4, 2, 0, 1], dtype=np.int32))
    pruned_rig = pruned.deformation_rig
    self.assertIsNotNone(pruned_rig)

    output_path = (
        epath.Path(self.create_tempdir().full_path) / 'pruned_helpers.npz'
    )
    _save_model_dict_to_npz(output_path, pruned.to_numpy_data_dict())
    with self.assertNoLogs(level='WARNING'):
      reloaded = concrete_class.from_custom_file(output_path)
    via_numpy = concrete_class.from_gnm(gnm_numpy.GNM.from_gnm(pruned))

    _assert_rigs_equal(
        self, reloaded.deformation_rig, pruned_rig, expected_xnp=pruned.xnp
    )
    _assert_rigs_equal(
        self, via_numpy.deformation_rig, pruned_rig, expected_xnp=pruned.xnp
    )
    _assert_data_dicts_equal(
        self, reloaded.to_numpy_data_dict(), pruned.to_numpy_data_dict()
    )
    rotations = pruned.xnp.asarray(_SAMPLE_ROTATIONS, dtype=pruned.xnp.float32)
    translation = pruned.xnp.asarray(
        _SAMPLE_TRANSLATION, dtype=pruned.xnp.float32
    )
    expected_vertices = pruned(rotations=rotations, translation=translation)
    np.testing.assert_allclose(
        np.asarray(reloaded(rotations=rotations, translation=translation)),
        np.asarray(expected_vertices),
        rtol=0.0,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(via_numpy(rotations=rotations, translation=translation)),
        np.asarray(expected_vertices),
        rtol=0.0,
        atol=1e-6,
    )

  @parameterized.named_parameters(
      *_backend_case_product((
          (
              'identity_rig',
              (
                  gnm_deformation_rig.NO_TWIST_DRIVER,
                  gnm_deformation_rig.NO_TWIST_DRIVER,
                  gnm_deformation_rig.NO_TWIST_DRIVER,
              ),
              (0.0, 0.0, 0.0),
          ),
          (
              'self_driven_twist_rig',
              (
                  gnm_deformation_rig.NO_TWIST_DRIVER,
                  gnm_deformation_rig.NO_TWIST_DRIVER,
                  2,
              ),
              (0.0, 0.0, 0.0),
          ),
      ))
  )
  def test_prune_vertices_preserves_directly_assigned_helperless_rig(
      self,
      placeholder_class: _PlaceholderGNMClass,
      twist_driver_indices: tuple[int, ...],
      twist_fractions: tuple[float, ...],
  ):
    gnm = _make_bone_aligned_model(placeholder_class)
    gnm.skinning_weights = gnm.xnp.zeros((3, 5), dtype=gnm.xnp.float32)
    direct_rig = gnm_deformation_rig.DeformationRig(
        joint_names=gnm.joint_names,
        skinning_weights=gnm.xnp.asarray(
            _REPLACEMENT_WEIGHTS, dtype=gnm.xnp.float32
        ),
        control_joint_indices=(0, 1, 2),
        twist_driver_indices=twist_driver_indices,
        twist_fractions=twist_fractions,
    )
    gnm.deformation_rig = direct_rig
    rotations = gnm.xnp.asarray(_SAMPLE_ROTATIONS, dtype=gnm.xnp.float32)
    translation = gnm.xnp.asarray(_SAMPLE_TRANSLATION, dtype=gnm.xnp.float32)
    full_vertices = gnm(rotations=rotations, translation=translation)

    keep_vertices = np.array([4, 2, 0], dtype=np.int32)
    gnm.prune_vertices(keep_vertices)

    pruned_rig = gnm.deformation_rig
    self.assertIsNotNone(pruned_rig)
    self.assertFalse(pruned_rig.has_helper_joints)
    self.assertEqual(pruned_rig.joint_names, direct_rig.joint_names)
    np.testing.assert_array_equal(
        pruned_rig.twist_driver_indices, direct_rig.twist_driver_indices
    )
    np.testing.assert_array_equal(
        pruned_rig.twist_fractions, direct_rig.twist_fractions
    )
    expected_sliced = np.array(_REPLACEMENT_WEIGHTS, dtype=np.float32)[
        :, keep_vertices
    ]
    np.testing.assert_array_equal(
        np.asarray(pruned_rig.skinning_weights), expected_sliced
    )
    np.testing.assert_array_equal(
        np.asarray(gnm.skinning_weights), expected_sliced
    )
    np.testing.assert_allclose(
        np.asarray(gnm(rotations=rotations, translation=translation)),
        np.asarray(full_vertices)[keep_vertices],
        rtol=0.0,
        atol=1e-6,
    )

  @parameterized.named_parameters(*_OUT_OF_BOUNDS_PRUNE_BACKENDS)
  def test_prune_vertices_out_of_bounds_leaves_state_unchanged(
      self,
      placeholder_class: _PlaceholderGNMClass,
      expected_exception: type[Exception] | tuple[type[Exception], ...],
      expected_regex: str,
  ):
    gnm = _make_bone_aligned_model(placeholder_class)
    rig = _make_helper_rig(gnm)
    gnm.set_deformation_rig(rig)
    original_vertices = gnm.template_vertex_positions
    original_weights = gnm.skinning_weights

    with self.assertRaisesRegex(expected_exception, expected_regex):
      gnm.prune_vertices(np.array([0, 99], dtype=np.int32))

    self.assertEqual(gnm.num_vertices, 5)
    self.assertIs(gnm.template_vertex_positions, original_vertices)
    self.assertIs(gnm.skinning_weights, original_weights)
    self.assertIs(gnm.deformation_rig, rig)


def _make_pytorch_placeholder() -> _PlaceholderPyTorchGNM:
  """Returns a 3-joint, 5-vertex PyTorch placeholder GNM."""
  return cast(
      _PlaceholderPyTorchGNM, _make_bone_aligned_model(_PlaceholderPyTorchGNM)
  )


def _make_pytorch_placeholder_with_helper_rig() -> _PlaceholderPyTorchGNM:
  """Returns a PyTorch placeholder GNM with a helper rig attached."""
  gnm = _make_pytorch_placeholder()
  gnm.set_deformation_rig(_make_helper_rig(gnm))
  return gnm


def _make_numpy_helper_rig_for_pytorch(
    gnm: _PlaceholderPyTorchGNM,
) -> gnm_deformation_rig.DeformationRig:
  """Returns a helper rig carrying NumPy weights for a PyTorch model."""
  return dataclasses.replace(
      _make_helper_rig(gnm),
      skinning_weights=np.array(_HELPER_WEIGHTS, dtype=np.float32),
  )


def _make_numpy_identity_rig_for_pytorch(
    gnm: _PlaceholderPyTorchGNM,
) -> gnm_deformation_rig.DeformationRig:
  """Returns an identity rig carrying NumPy weights for a PyTorch model."""
  return gnm_deformation_rig.DeformationRig.identity(
      gnm.joint_names, np.array(_REPLACEMENT_WEIGHTS, dtype=np.float32)
  )


def _make_pytorch_gnm_with_requires_grad_rig() -> (
    tuple[_PlaceholderPyTorchGNM, torch.Tensor]
):
  """Returns a PyTorch model whose helper rig weights are a leaf tensor."""
  gnm = _make_pytorch_placeholder()
  rig_weights = torch.tensor(
      _HELPER_WEIGHTS, dtype=torch.float32, requires_grad=True
  )
  gnm.set_deformation_rig(
      dataclasses.replace(_make_helper_rig(gnm), skinning_weights=rig_weights)
  )
  return gnm, rig_weights


class DeformationRigPyTorchTest(parameterized.TestCase):
  """PyTorch-specific buffer and autograd tests for `deformation_rig`."""

  def test_set_deformation_rig_keeps_buffer_and_stores_tensors_as_given(self):
    gnm = _make_pytorch_placeholder()
    self.assertIsInstance(gnm, torch.nn.Module)
    self.assertIsInstance(gnm, gnm_pytorch.GNM)
    self.assertIs(gnm._get_np_module(), torch)  # pylint: disable=protected-access
    self.assertIs(gnm.get_buffer('skinning_weights'), gnm.skinning_weights)

    # Helper rig with float32 tensor weights.
    helper_weights = torch.tensor(_HELPER_WEIGHTS, dtype=torch.float32)
    helper_rig = dataclasses.replace(
        _make_helper_rig(gnm), skinning_weights=helper_weights
    )
    gnm.set_deformation_rig(helper_rig)
    self.assertIs(gnm.deformation_rig, helper_rig)
    self.assertIs(gnm.deformation_rig.skinning_weights, helper_weights)
    self.assertIs(gnm.get_buffer('skinning_weights'), gnm.skinning_weights)
    self.assertIsInstance(gnm.skinning_weights, torch.Tensor)
    np.testing.assert_allclose(
        gnm.skinning_weights.detach().cpu().numpy(),
        _CONTROL_WEIGHTS,
        rtol=0.0,
        atol=1e-6,
    )

    # Helper rig with float64 tensor weights: stored as given without cast.
    helper_weights_float64 = torch.tensor(_HELPER_WEIGHTS, dtype=torch.float64)
    helper_rig_float64 = dataclasses.replace(
        _make_helper_rig(gnm), skinning_weights=helper_weights_float64
    )
    gnm.set_deformation_rig(helper_rig_float64)
    self.assertIs(gnm.deformation_rig, helper_rig_float64)
    self.assertIs(gnm.deformation_rig.skinning_weights, helper_weights_float64)
    self.assertEqual(gnm.skinning_weights.dtype, torch.float64)
    self.assertIs(gnm.get_buffer('skinning_weights'), gnm.skinning_weights)

    # Rig without helpers: clears rig and stores tensor weights as given.
    replacement_weights = torch.tensor(
        _REPLACEMENT_WEIGHTS, dtype=torch.float32
    )
    identity_rig = gnm_deformation_rig.DeformationRig.identity(
        gnm.joint_names, replacement_weights
    )
    gnm.set_deformation_rig(identity_rig)
    self.assertIsNone(gnm.deformation_rig)
    self.assertIs(gnm.skinning_weights, replacement_weights)
    self.assertIs(gnm.get_buffer('skinning_weights'), replacement_weights)

    # Clearing an attached helper rig with `None` keeps `skinning_weights` as a
    # registered buffer holding the collapsed weights.
    gnm.set_deformation_rig(helper_rig)
    gnm.set_deformation_rig(None)
    self.assertIsNone(gnm.deformation_rig)
    self.assertIs(gnm.get_buffer('skinning_weights'), gnm.skinning_weights)
    np.testing.assert_allclose(
        gnm.skinning_weights.detach().cpu().numpy(),
        _CONTROL_WEIGHTS,
        rtol=0.0,
        atol=1e-6,
    )
    self.assertIsInstance(gnm, torch.nn.Module)
    self.assertIsInstance(gnm, gnm_pytorch.GNM)

  @parameterized.named_parameters(
      (
          'helper_rig_from_none',
          _make_pytorch_placeholder,
          _make_numpy_helper_rig_for_pytorch,
      ),
      (
          'helper_rig_from_existing',
          _make_pytorch_placeholder_with_helper_rig,
          _make_numpy_helper_rig_for_pytorch,
      ),
      (
          'identity_rig_from_none',
          _make_pytorch_placeholder,
          _make_numpy_identity_rig_for_pytorch,
      ),
      (
          'identity_rig_from_existing',
          _make_pytorch_placeholder_with_helper_rig,
          _make_numpy_identity_rig_for_pytorch,
      ),
  )
  def test_set_deformation_rig_rejects_numpy_weights_keeps_buffer(
      self,
      make_gnm: Callable[[], _PlaceholderPyTorchGNM],
      make_numpy_rig: Callable[
          [_PlaceholderPyTorchGNM], gnm_deformation_rig.DeformationRig
      ],
  ):
    gnm = make_gnm()
    initial_rig = gnm.deformation_rig
    initial_weights = gnm.skinning_weights
    numpy_rig = make_numpy_rig(gnm)

    with self.assertRaisesRegex(TypeError, 'same backend as the model'):
      gnm.set_deformation_rig(numpy_rig)

    self.assertIs(gnm.deformation_rig, initial_rig)
    self.assertIs(gnm.skinning_weights, initial_weights)
    self.assertIs(gnm.get_buffer('skinning_weights'), initial_weights)

  @parameterized.named_parameters(
      ('helper_rig', _make_numpy_helper_rig_for_pytorch),
      ('identity_rig', _make_numpy_identity_rig_for_pytorch),
  )
  def test_set_none_rejects_direct_numpy_rig_keeps_buffer(
      self,
      make_numpy_rig: Callable[
          [_PlaceholderPyTorchGNM], gnm_deformation_rig.DeformationRig
      ],
  ):
    gnm = _make_pytorch_placeholder()
    initial_weights = gnm.skinning_weights
    attached_rig = make_numpy_rig(gnm)
    gnm.deformation_rig = attached_rig

    with self.assertRaisesRegex(TypeError, 'same backend as the model'):
      gnm.set_deformation_rig(None)

    self.assertIs(gnm.deformation_rig, attached_rig)
    self.assertIs(gnm.skinning_weights, initial_weights)
    self.assertIs(gnm.get_buffer('skinning_weights'), initial_weights)

  def test_requires_grad_rig_weights_collapse_to_detached_buffer(self):
    gnm, rig_weights = _make_pytorch_gnm_with_requires_grad_rig()

    self.assertIsNotNone(gnm.deformation_rig)
    self.assertIs(gnm.deformation_rig.skinning_weights, rig_weights)
    skinning_buffer = gnm.get_buffer('skinning_weights')
    self.assertIs(skinning_buffer, gnm.skinning_weights)
    self.assertFalse(skinning_buffer.requires_grad)
    np.testing.assert_allclose(
        skinning_buffer.numpy(), _CONTROL_WEIGHTS, rtol=0.0, atol=1e-6
    )

    # Posing reads the rig's weights, so autograd still differentiates them.
    gnm().sum().backward()
    self.assertIsNotNone(rig_weights.grad)
    self.assertGreater(float(rig_weights.grad.abs().sum()), 0.0)

  def test_requires_grad_rig_weights_clear_to_detached_buffer(self):
    gnm, _ = _make_pytorch_gnm_with_requires_grad_rig()

    gnm.set_deformation_rig(None)

    self.assertIsNone(gnm.deformation_rig)
    skinning_buffer = gnm.get_buffer('skinning_weights')
    self.assertIs(skinning_buffer, gnm.skinning_weights)
    self.assertFalse(skinning_buffer.requires_grad)
    np.testing.assert_allclose(
        skinning_buffer.numpy(), _CONTROL_WEIGHTS, rtol=0.0, atol=1e-6
    )

  def test_requires_grad_rig_weights_allow_deepcopy(self):
    gnm, rig_weights = _make_pytorch_gnm_with_requires_grad_rig()

    deep_copied = copy.deepcopy(gnm)

    self.assertIsNotNone(deep_copied.deformation_rig)
    copied_weights = deep_copied.deformation_rig.skinning_weights
    self.assertIsNot(copied_weights, rig_weights)
    self.assertTrue(copied_weights.requires_grad)
    np.testing.assert_array_equal(
        copied_weights.detach().numpy(),
        np.array(_HELPER_WEIGHTS, dtype=np.float32),
    )
    np.testing.assert_allclose(
        deep_copied.get_buffer('skinning_weights').numpy(),
        _CONTROL_WEIGHTS,
        rtol=0.0,
        atol=1e-6,
    )

  def test_to_numpy_data_dict_requires_grad_helper_rig_detaches_copy(self):
    gnm, leaf_weights = _make_pytorch_gnm_with_requires_grad_rig()
    self.assertTrue(leaf_weights.is_leaf)
    rig = gnm.deformation_rig
    self.assertIsNotNone(rig)
    before_skinning_weights = gnm.skinning_weights

    data_dict = gnm.to_numpy_data_dict()

    collapsed_numpy = data_dict['skinning_weights']
    exported_rig = data_dict['deformation_rig']
    self.assertIsInstance(exported_rig, gnm_deformation_rig.DeformationRig)
    rig_weights_numpy = exported_rig.skinning_weights
    self.assertIsInstance(collapsed_numpy, np.ndarray)
    self.assertEqual(collapsed_numpy.dtype, np.float32)
    self.assertTrue(collapsed_numpy.flags.owndata)
    self.assertIsNone(collapsed_numpy.base)
    np.testing.assert_allclose(
        collapsed_numpy, _CONTROL_WEIGHTS, rtol=0.0, atol=1e-6
    )
    self.assertIsInstance(rig_weights_numpy, np.ndarray)
    self.assertEqual(rig_weights_numpy.dtype, np.float32)
    self.assertTrue(rig_weights_numpy.flags.owndata)
    self.assertIsNone(rig_weights_numpy.base)
    np.testing.assert_array_equal(
        rig_weights_numpy, np.array(_HELPER_WEIGHTS, dtype=np.float32)
    )

    collapsed_numpy[...] = -99.0
    rig_weights_numpy[...] = -88.0
    self.assertIs(gnm.deformation_rig, rig)
    self.assertIs(gnm.deformation_rig.skinning_weights, leaf_weights)
    self.assertIs(gnm.skinning_weights, before_skinning_weights)
    self.assertTrue(leaf_weights.requires_grad)
    self.assertTrue(leaf_weights.is_leaf)
    np.testing.assert_array_equal(
        leaf_weights.detach().numpy(),
        np.array(_HELPER_WEIGHTS, dtype=np.float32),
    )
    np.testing.assert_allclose(
        gnm.get_buffer('skinning_weights').detach().numpy(),
        _CONTROL_WEIGHTS,
        rtol=0.0,
        atol=1e-6,
    )

  def test_to_numpy_data_dict_requires_grad_identity_rig_detaches_copy(self):
    gnm = _make_pytorch_placeholder()
    identity_leaf = torch.tensor(
        _REPLACEMENT_WEIGHTS, dtype=torch.float32, requires_grad=True
    )
    self.assertTrue(identity_leaf.is_leaf)
    identity_rig = gnm_deformation_rig.DeformationRig.identity(
        gnm.joint_names, identity_leaf
    )
    gnm.deformation_rig = identity_rig

    identity_data_dict = gnm.to_numpy_data_dict()
    identity_collapsed = identity_data_dict['skinning_weights']
    self.assertNotIn('deformation_rig', identity_data_dict)
    self.assertIsInstance(identity_collapsed, np.ndarray)
    self.assertEqual(identity_collapsed.dtype, np.float32)
    self.assertTrue(identity_collapsed.flags.owndata)
    self.assertIsNone(identity_collapsed.base)
    np.testing.assert_array_equal(
        identity_collapsed, np.array(_REPLACEMENT_WEIGHTS, dtype=np.float32)
    )

    identity_collapsed[...] = -77.0
    self.assertIs(gnm.deformation_rig, identity_rig)
    self.assertTrue(identity_leaf.requires_grad)
    self.assertTrue(identity_leaf.is_leaf)
    np.testing.assert_array_equal(
        identity_leaf.detach().numpy(),
        np.array(_REPLACEMENT_WEIGHTS, dtype=np.float32),
    )

  def test_requires_grad_rig_weights_allow_without_helper_joints(self):
    gnm, rig_weights = _make_pytorch_gnm_with_requires_grad_rig()

    collapsed = gnm.without_helper_joints()
    collapsed_again = collapsed.without_helper_joints()

    self.assertIsNotNone(gnm.deformation_rig)
    self.assertIs(gnm.deformation_rig.skinning_weights, rig_weights)

    self.assertIsNone(collapsed.deformation_rig)
    collapsed_buffer = collapsed.get_buffer('skinning_weights')
    self.assertFalse(collapsed_buffer.requires_grad)
    np.testing.assert_allclose(
        collapsed_buffer.numpy(), _CONTROL_WEIGHTS, rtol=0.0, atol=1e-6
    )

    self.assertIsNone(collapsed_again.deformation_rig)
    collapsed_again_buffer = collapsed_again.get_buffer('skinning_weights')
    self.assertFalse(collapsed_again_buffer.requires_grad)
    np.testing.assert_allclose(
        collapsed_again_buffer.numpy(), _CONTROL_WEIGHTS, rtol=0.0, atol=1e-6
    )

  def test_prune_vertices_with_requires_grad_rig_slices_and_detaches(self):
    gnm, rig_weights = _make_pytorch_gnm_with_requires_grad_rig()
    keep_vertices = np.array([3, 1, 2, 0], dtype=np.int32)
    gnm.prune_vertices(keep_vertices)

    skinning_buffer = gnm.get_buffer('skinning_weights')
    self.assertIs(skinning_buffer, gnm.skinning_weights)
    self.assertEqual(tuple(skinning_buffer.shape), (3, 4))
    self.assertFalse(skinning_buffer.requires_grad)
    self.assertIsNotNone(gnm.deformation_rig)
    self.assertTrue(gnm.deformation_rig.skinning_weights.requires_grad)

    rotations = torch.tensor(_SAMPLE_ROTATIONS, dtype=torch.float32)
    translation = torch.tensor(_SAMPLE_TRANSLATION, dtype=torch.float32)
    vertices = gnm(rotations=rotations, translation=translation)
    torch.sum(vertices**2).backward()
    self.assertIsNotNone(rig_weights.grad)
    self.assertTrue(torch.all(torch.isfinite(rig_weights.grad)))
    self.assertGreater(float(rig_weights.grad.abs().sum()), 0.0)
    # Vertex 4 was pruned, so its column receives zero gradient.
    np.testing.assert_array_equal(
        rig_weights.grad[:, 4].numpy(), np.zeros((4,), dtype=np.float32)
    )


class BoneAlignedRotationsTracingAndPyTorchTest(parameterized.TestCase):
  """Tracing and PyTorch tests for bone-aligned rotations and transforms."""

  def test_pytorch_rotation_conversions_match_numpy(self):
    pytorch_gnm = _make_bone_aligned_model(_BoneAlignedPyTorchGNM)
    numpy_gnm = _make_bone_aligned_model(_BoneAlignedNumPyGNM)
    orientations = pytorch_gnm.bone_aligned_template_joint_orientations
    self.assertIsNotNone(orientations)
    orientations_before = orientations.detach().cpu().numpy().copy()

    sample_rotations = np.asarray(_SAMPLE_ROTATIONS, dtype=np.float32)
    rotations_batch_numpy = np.stack(
        [sample_rotations, -0.7 * sample_rotations + 0.2], axis=0
    ).astype(np.float32)
    rotations_batch_torch = torch.tensor(
        rotations_batch_numpy, dtype=torch.float32
    )

    world_torch = pytorch_gnm.bone_aligned_to_world_aligned_rotations(
        rotations_batch_torch
    )
    world_numpy = numpy_gnm.bone_aligned_to_world_aligned_rotations(
        rotations_batch_numpy
    )
    self.assertIsInstance(world_torch, torch.Tensor)
    np.testing.assert_allclose(
        world_torch.detach().cpu().numpy(), world_numpy, rtol=0.0, atol=1e-5
    )

    bone_torch = pytorch_gnm.world_aligned_to_bone_aligned_rotations(
        world_torch
    )
    bone_numpy = numpy_gnm.world_aligned_to_bone_aligned_rotations(world_numpy)
    self.assertIsInstance(bone_torch, torch.Tensor)
    np.testing.assert_allclose(
        bone_torch.detach().cpu().numpy(), bone_numpy, rtol=0.0, atol=1e-5
    )
    np.testing.assert_array_equal(
        orientations.detach().cpu().numpy(), orientations_before
    )

  @parameterized.named_parameters(
      (
          'unbatched',
          (0.4,),
          _SAMPLE_ROTATIONS,
          _SAMPLE_TRANSLATION,
      ),
      (
          'batched',
          ((0.4,), (-0.2,)),
          (
              _SAMPLE_ROTATIONS,
              (
                  (0.025, 0.27, 0.165),
                  (0.13, -0.045, 0.34),
                  (0.305, 0.06, -0.08),
              ),
          ),
          (_SAMPLE_TRANSLATION, (-0.1, 0.2, 0.3)),
      ),
  )
  def test_pytorch_get_posed_joint_transforms_matches_numpy_and_differentiates(
      self,
      identity_values: Sequence[object],
      rotation_values: Sequence[object],
      translation_values: Sequence[object],
  ):
    pytorch_gnm = _make_bone_aligned_model(_BoneAlignedPyTorchGNM)
    numpy_gnm = _make_bone_aligned_model(_BoneAlignedNumPyGNM)
    orientations = pytorch_gnm.bone_aligned_template_joint_orientations
    self.assertIsNotNone(orientations)
    orientations_before = orientations.detach().cpu().numpy().copy()

    identity_numpy = np.asarray(identity_values, dtype=np.float32)
    rotations_numpy = np.asarray(rotation_values, dtype=np.float32)
    translation_numpy = np.asarray(translation_values, dtype=np.float32)
    expected_transforms = numpy_gnm.get_posed_joint_transforms(
        identity=identity_numpy,
        rotations=rotations_numpy,
        translation=translation_numpy,
    )

    identity_input = torch.tensor(
        identity_numpy, dtype=torch.float32, requires_grad=True
    )
    rotations_input = torch.tensor(
        rotations_numpy, dtype=torch.float32, requires_grad=True
    )
    translation_input = torch.tensor(
        translation_numpy, dtype=torch.float32, requires_grad=True
    )
    transforms = pytorch_gnm.get_posed_joint_transforms(
        identity=identity_input,
        rotations=rotations_input,
        translation=translation_input,
    )

    self.assertIsInstance(transforms, torch.Tensor)
    self.assertEqual(tuple(transforms.shape), expected_transforms.shape)
    np.testing.assert_allclose(
        transforms.detach().cpu().numpy(),
        expected_transforms,
        rtol=0.0,
        atol=1e-5,
    )
    torch.sum(transforms**2).backward()
    self.assertIsNotNone(identity_input.grad)
    self.assertIsNotNone(rotations_input.grad)
    self.assertIsNotNone(translation_input.grad)
    self.assertTrue(np.all(np.isfinite(identity_input.grad.detach().numpy())))
    self.assertTrue(np.all(np.isfinite(rotations_input.grad.detach().numpy())))
    self.assertTrue(
        np.all(np.isfinite(translation_input.grad.detach().numpy()))
    )
    self.assertGreater(float(identity_input.grad.abs().sum()), 0.0)
    self.assertGreater(float(rotations_input.grad.abs().sum()), 0.0)
    self.assertGreater(float(translation_input.grad.abs().sum()), 0.0)
    np.testing.assert_array_equal(
        identity_input.detach().numpy(), identity_numpy
    )
    np.testing.assert_array_equal(
        rotations_input.detach().numpy(), rotations_numpy
    )
    np.testing.assert_array_equal(
        translation_input.detach().numpy(), translation_numpy
    )
    np.testing.assert_array_equal(
        orientations.detach().cpu().numpy(), orientations_before
    )

  def test_pytorch_bone_aligned_call_dtype_mismatch_raises_runtime_error(self):
    pytorch_gnm = _make_bone_aligned_model(_BoneAlignedPyTorchGNM)
    with self.assertRaises(RuntimeError):
      pytorch_gnm(
          rotations=torch.tensor(_SAMPLE_ROTATIONS, dtype=torch.float64),
          translation=torch.tensor(_SAMPLE_TRANSLATION, dtype=torch.float64),
      )

  def test_jax_jit_bone_aligned_rotations_and_transforms_match_eager(self):
    jax_gnm = _make_bone_aligned_model(_BoneAlignedJaxGNM)
    identity = jnp.array([0.4], dtype=jnp.float32)
    rotations = jnp.asarray(_SAMPLE_ROTATIONS, dtype=jnp.float32)
    translation = jnp.asarray(_SAMPLE_TRANSLATION, dtype=jnp.float32)

    eager_world = jax_gnm.bone_aligned_to_world_aligned_rotations(rotations)
    eager_bone = jax_gnm.world_aligned_to_bone_aligned_rotations(eager_world)
    eager_transforms = jax_gnm.get_posed_joint_transforms(
        identity=identity, rotations=rotations, translation=translation
    )
    eager_vertices = jax_gnm(
        identity=identity, rotations=rotations, translation=translation
    )

    @jax.jit
    def traced_forward(identity_input, rotations_input, translation_input):
      world = jax_gnm.bone_aligned_to_world_aligned_rotations(rotations_input)
      bone = jax_gnm.world_aligned_to_bone_aligned_rotations(world)
      transforms = jax_gnm.get_posed_joint_transforms(
          identity=identity_input,
          rotations=rotations_input,
          translation=translation_input,
      )
      vertices = jax_gnm(
          identity=identity_input,
          rotations=rotations_input,
          translation=translation_input,
      )
      return world, bone, transforms, vertices

    jitted_world, jitted_bone, jitted_transforms, jitted_vertices = (
        traced_forward(identity, rotations, translation)
    )
    np.testing.assert_allclose(
        np.asarray(jitted_world), np.asarray(eager_world), rtol=0.0, atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(jitted_bone), np.asarray(eager_bone), rtol=0.0, atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(jitted_transforms),
        np.asarray(eager_transforms),
        rtol=0.0,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(jitted_vertices),
        np.asarray(eager_vertices),
        rtol=0.0,
        atol=1e-5,
    )

    def loss(identity_input, rotations_input, translation_input):
      _, _, transforms, vertices = traced_forward(
          identity_input, rotations_input, translation_input
      )
      return jnp.sum(transforms**2) + jnp.sum(vertices**2)

    value, (identity_gradient, rotations_gradient, translation_gradient) = (
        jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2)))(
            identity, rotations, translation
        )
    )
    self.assertTrue(np.isfinite(float(value)))
    self.assertEqual(identity_gradient.shape, (1,))
    self.assertEqual(rotations_gradient.shape, (3, 3))
    self.assertEqual(translation_gradient.shape, (3,))
    self.assertTrue(np.all(np.isfinite(np.asarray(identity_gradient))))
    self.assertTrue(np.all(np.isfinite(np.asarray(rotations_gradient))))
    self.assertTrue(np.all(np.isfinite(np.asarray(translation_gradient))))
    self.assertGreater(float(jnp.abs(identity_gradient).sum()), 0.0)
    self.assertGreater(float(jnp.abs(rotations_gradient).sum()), 0.0)
    self.assertGreater(float(jnp.abs(translation_gradient).sum()), 0.0)

  @parameterized.named_parameters(
      ('graph', False),
      ('xla', True),
  )
  def test_tf_function_bone_aligned_rotations_and_transforms_match_eager(
      self, jit_compile: bool
  ):
    tensorflow_gnm = _make_bone_aligned_model(_BoneAlignedTensorFlowGNM)
    identity_variable = tf.Variable([0.4], dtype=tf.float32)
    rotations_variable = tf.Variable(_SAMPLE_ROTATIONS, dtype=tf.float32)
    translation_variable = tf.Variable(_SAMPLE_TRANSLATION, dtype=tf.float32)

    eager_world = tensorflow_gnm.bone_aligned_to_world_aligned_rotations(
        tf.constant(_SAMPLE_ROTATIONS, dtype=tf.float32)
    )
    eager_bone = tensorflow_gnm.world_aligned_to_bone_aligned_rotations(
        eager_world
    )
    eager_transforms = tensorflow_gnm.get_posed_joint_transforms(
        identity=tf.constant([0.4], dtype=tf.float32),
        rotations=tf.constant(_SAMPLE_ROTATIONS, dtype=tf.float32),
        translation=tf.constant(_SAMPLE_TRANSLATION, dtype=tf.float32),
    )
    eager_vertices = tensorflow_gnm(
        identity=tf.constant([0.4], dtype=tf.float32),
        rotations=tf.constant(_SAMPLE_ROTATIONS, dtype=tf.float32),
        translation=tf.constant(_SAMPLE_TRANSLATION, dtype=tf.float32),
    )

    @tf.function(jit_compile=jit_compile)
    def traced_forward():
      with tf.GradientTape() as tape:
        world = tensorflow_gnm.bone_aligned_to_world_aligned_rotations(
            rotations_variable
        )
        bone = tensorflow_gnm.world_aligned_to_bone_aligned_rotations(world)
        transforms = tensorflow_gnm.get_posed_joint_transforms(
            identity=identity_variable,
            rotations=rotations_variable,
            translation=translation_variable,
        )
        vertices = tensorflow_gnm(
            identity=identity_variable,
            rotations=rotations_variable,
            translation=translation_variable,
        )
        loss = tf.reduce_sum(transforms**2) + tf.reduce_sum(vertices**2)
      identity_gradient, rotations_gradient, translation_gradient = (
          tape.gradient(
              loss,
              [identity_variable, rotations_variable, translation_variable],
          )
      )
      return (
          world,
          bone,
          transforms,
          vertices,
          identity_gradient,
          rotations_gradient,
          translation_gradient,
      )

    with self.assertNoLogs(level='WARNING'):
      (
          traced_world,
          traced_bone,
          traced_transforms,
          traced_vertices,
          identity_gradient,
          rotations_gradient,
          translation_gradient,
      ) = traced_forward()

    np.testing.assert_allclose(
        traced_world.numpy(), eager_world.numpy(), rtol=0.0, atol=1e-5
    )
    np.testing.assert_allclose(
        traced_bone.numpy(), eager_bone.numpy(), rtol=0.0, atol=1e-5
    )
    np.testing.assert_allclose(
        traced_transforms.numpy(), eager_transforms.numpy(), rtol=0.0, atol=1e-5
    )
    np.testing.assert_allclose(
        traced_vertices.numpy(), eager_vertices.numpy(), rtol=0.0, atol=1e-5
    )
    self.assertIsNotNone(identity_gradient)
    self.assertIsNotNone(rotations_gradient)
    self.assertIsNotNone(translation_gradient)
    self.assertTrue(np.all(np.isfinite(identity_gradient.numpy())))
    self.assertTrue(np.all(np.isfinite(rotations_gradient.numpy())))
    self.assertTrue(np.all(np.isfinite(translation_gradient.numpy())))
    self.assertGreater(float(np.abs(identity_gradient.numpy()).sum()), 0.0)
    self.assertGreater(float(np.abs(rotations_gradient.numpy()).sum()), 0.0)
    self.assertGreater(float(np.abs(translation_gradient.numpy()).sum()), 0.0)


_SAMPLE_SKELETAL_PCA_MAPPING = (
    (1.5, -0.5),
    (0.25, 2.0),
)


def _make_identity_placeholder(
    placeholder_class: _PlaceholderGNMClass,
    identity_dim: int = 3,
    skeletal_pca_mapping: npt.ArrayLike | None = None,
) -> gnm_xnp.GNM:
  """Builds a placeholder GNM with `identity_dim` identity components."""
  return placeholder_class.from_placeholder(
      major_version=_TEST_MAJOR_VERSION,
      vertex_identity_basis=np.zeros((identity_dim, 1, 3), dtype=np.float32),
      joint_identity_basis=np.zeros((identity_dim, 1, 3), dtype=np.float32),
      identity_names=[f'id{index}' for index in range(identity_dim)],
      skeletal_pca_mapping=skeletal_pca_mapping,
  )


class SkeletalPCAMappingTest(parameterized.TestCase):

  def _assert_mapping_matches(
      self, gnm: gnm_xnp.GNM, expected: npt.NDArray[np.float32]
  ) -> None:
    """Asserts `gnm.skeletal_pca_mapping` matches `expected` on `gnm.xnp`."""
    mapping = gnm.skeletal_pca_mapping
    self.assertIsNotNone(mapping)
    self.assertIs(enp.get_np_module(mapping), gnm.xnp)
    self.assertEqual(enp.lazy.as_np_dtype(mapping.dtype), np.float32)
    np.testing.assert_array_equal(np.asarray(mapping), expected)

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_present_entry_casts_to_float32_on_backend(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    input_mapping = np.array(_SAMPLE_SKELETAL_PCA_MAPPING, dtype=np.float64)
    gnm = _make_identity_placeholder(
        placeholder_class,
        identity_dim=3,
        skeletal_pca_mapping=input_mapping,
    )
    self._assert_mapping_matches(
        gnm, np.array(_SAMPLE_SKELETAL_PCA_MAPPING, dtype=np.float32)
    )

  def test_accepts_mapping_equal_to_identity_dim(self):
    expected_mapping = np.array(_SAMPLE_SKELETAL_PCA_MAPPING, dtype=np.float32)
    gnm = _make_identity_placeholder(
        PlaceholderGNM,
        identity_dim=2,
        skeletal_pca_mapping=expected_mapping,
    )
    self._assert_mapping_matches(gnm, expected_mapping)

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_to_numpy_data_dict_omits_when_none_and_copies_when_set(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm_without = placeholder_class.from_placeholder(
        major_version=_TEST_MAJOR_VERSION
    )
    self.assertIsNone(gnm_without.skeletal_pca_mapping)
    self.assertNotIn('skeletal_pca_mapping', gnm_without.to_numpy_data_dict())

    expected_mapping = np.array(_SAMPLE_SKELETAL_PCA_MAPPING, dtype=np.float32)
    gnm_with = _make_identity_placeholder(
        placeholder_class, skeletal_pca_mapping=expected_mapping
    )
    data_dict = gnm_with.to_numpy_data_dict()

    self.assertIn('skeletal_pca_mapping', data_dict)
    exported_mapping = data_dict['skeletal_pca_mapping']
    self.assertIsInstance(exported_mapping, np.ndarray)
    self.assertEqual(exported_mapping.dtype, np.float32)
    np.testing.assert_array_equal(exported_mapping, expected_mapping)

    exported_mapping[0, 0] = -99.0
    self._assert_mapping_matches(gnm_with, expected_mapping)

  @parameterized.named_parameters(
      ('numpy_to_jax', PlaceholderGNM, gnm_jax.GNM),
      ('jax_to_tensorflow', _PlaceholderJaxGNM, gnm_tensorflow.GNM),
      ('tensorflow_to_pytorch', _PlaceholderTensorFlowGNM, gnm_pytorch.GNM),
      ('pytorch_to_numpy', _PlaceholderPyTorchGNM, gnm_numpy.GNM),
  )
  def test_from_gnm_preserves_mapping_across_backends(
      self,
      source_class: _PlaceholderGNMClass,
      target_class: _ConcreteGNMClass,
  ):
    expected_mapping = np.array(_SAMPLE_SKELETAL_PCA_MAPPING, dtype=np.float32)
    source = _make_identity_placeholder(
        source_class, skeletal_pca_mapping=expected_mapping
    )

    converted = target_class.from_gnm(source)
    self._assert_mapping_matches(converted, expected_mapping)

    source_without = source_class.from_placeholder(
        major_version=_TEST_MAJOR_VERSION
    )
    converted_without = target_class.from_gnm(source_without)
    self.assertIsNone(converted_without.skeletal_pca_mapping)

  @parameterized.named_parameters(*_CONCRETE_BACKENDS)
  def test_from_custom_file_round_trip_without_pickle(
      self, gnm_class: _ConcreteGNMClass
  ):
    expected_mapping = np.array(_SAMPLE_SKELETAL_PCA_MAPPING, dtype=np.float32)
    source = _make_identity_placeholder(
        PlaceholderGNM, skeletal_pca_mapping=expected_mapping
    )
    temp_dir = epath.Path(self.create_tempdir().full_path)
    with_mapping_path = temp_dir / 'model_with_mapping.npz'
    np.savez(with_mapping_path, **source.to_numpy_data_dict())

    with np.load(with_mapping_path, allow_pickle=False) as archive:
      self.assertIn('skeletal_pca_mapping', archive)

    with self.assertNoLogs(level='WARNING'):
      loaded = gnm_class.from_custom_file(with_mapping_path)
    self._assert_mapping_matches(loaded, expected_mapping)

    source_without = PlaceholderGNM.from_placeholder(
        major_version=_TEST_MAJOR_VERSION
    )
    without_mapping_path = temp_dir / 'model_without_mapping.npz'
    np.savez(without_mapping_path, **source_without.to_numpy_data_dict())

    with np.load(without_mapping_path, allow_pickle=False) as archive:
      self.assertNotIn('skeletal_pca_mapping', archive)

    with self.assertNoLogs(level='WARNING'):
      loaded_without = gnm_class.from_custom_file(without_mapping_path)
    self.assertIsNone(loaded_without.skeletal_pca_mapping)

  @parameterized.named_parameters(
      ('scalar_0d', (), 'square 2D array'),
      ('vector_1d', (2,), 'square 2D array'),
      ('tensor_3d', (1, 2, 2), 'square 2D array'),
      ('rectangular_wide', (2, 3), 'square 2D array'),
      ('rectangular_tall', (3, 2), 'square 2D array'),
      ('larger_than_identity_dim', (4, 4), 'exceeds identity_dim'),
  )
  def test_rejects_invalid_shape(
      self,
      shape: tuple[int, ...],
      expected_regex: str,
  ):
    bad_mapping = np.zeros(shape, dtype=np.float32)
    with self.assertRaisesRegex(ValueError, expected_regex):
      _make_identity_placeholder(
          PlaceholderGNM, identity_dim=3, skeletal_pca_mapping=bad_mapping
      )


class _CustomCorrectivesGNM(PlaceholderGNM):
  """Placeholder GNM returning custom correctives without a regressor."""

  @property
  def _has_pose_correctives(self) -> bool:
    return True

  def compute_pose_correctives(
      self,
      rotations: enpt.FloatArray['A1 ... An J 3'],
  ) -> enpt.FloatArray['A1 ... An V 3']:
    del rotations
    return np.full((self.num_vertices, 3), 0.25, dtype=np.float32)


class OptionalPoseCorrectivesRegressorTest(parameterized.TestCase):

  @parameterized.named_parameters(*_CONCRETE_BACKENDS)
  def test_from_custom_file_without_regressor_gives_none(
      self, gnm_class: _ConcreteGNMClass
  ):
    source = _make_bone_aligned_model(PlaceholderGNM)
    data_without_regressor = source.to_numpy_data_dict()
    del data_without_regressor['pose_correctives_regressor']
    output_path = (
        epath.Path(self.create_tempdir().full_path)
        / 'model_without_regressor.npz'
    )
    np.savez(output_path, **data_without_regressor)

    with np.load(output_path, allow_pickle=False) as archive:
      self.assertNotIn('pose_correctives_regressor', archive)

    with self.assertNoLogs(level='WARNING'):
      loaded = gnm_class.from_custom_file(output_path)
    self.assertIsNone(loaded.pose_correctives_regressor)

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_call_skips_correctives_and_matches_zero_regressor(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm_none = _make_bone_aligned_model(
        placeholder_class, with_pose_correctives=False
    )
    gnm_zero = _make_bone_aligned_model(placeholder_class)
    gnm_zero.pose_correctives_regressor = gnm_zero.xnp.zeros(
        (gnm_zero.num_joints * 9, gnm_zero.num_vertices * 3),
        dtype=gnm_zero.xnp.float32,
    )
    self.assertIsNone(gnm_none.pose_correctives_regressor)

    xnp = gnm_none.xnp
    identity = xnp.asarray([0.3], dtype=xnp.float32)
    expression = xnp.asarray([0.2], dtype=xnp.float32)
    rotations = xnp.asarray(_SAMPLE_ROTATIONS, dtype=xnp.float32)
    translation = xnp.asarray(_SAMPLE_TRANSLATION, dtype=xnp.float32)

    with mock.patch.object(
        gnm_none, 'compute_pose_correctives', autospec=True
    ) as mock_correctives:
      actual = gnm_none(
          identity=identity,
          expression=expression,
          rotations=rotations,
          translation=translation,
      )
      mock_correctives.assert_not_called()

    expected = gnm_zero(
        identity=identity,
        expression=expression,
        rotations=rotations,
        translation=translation,
    )
    np.testing.assert_allclose(
        np.asarray(actual), np.asarray(expected), rtol=0.0, atol=1e-6
    )

  def test_call_uses_has_pose_correctives_override_when_regressor_is_none(
      self,
  ):
    gnm = _make_bone_aligned_model(
        _CustomCorrectivesGNM,
        with_pose_correctives=False,
        major_version=_TEST_MAJOR_VERSION,
    )
    self.assertIsNone(gnm.pose_correctives_regressor)
    identity = np.asarray([0.3], dtype=np.float32)
    expression = np.asarray([0.2], dtype=np.float32)
    rotations = np.asarray(_SAMPLE_ROTATIONS, dtype=np.float32)
    translation = np.asarray(_SAMPLE_TRANSLATION, dtype=np.float32)

    actual = gnm(
        identity=identity,
        expression=expression,
        rotations=rotations,
        translation=translation,
    )

    bind_vertices = gnm.vertex_positions_bind_pose(identity, expression)
    bind_joints = gnm.joint_positions_bind_pose(identity)
    offset = np.full((gnm.num_vertices, 3), 0.25, dtype=np.float32)
    expected = gnm.vertex_positions_world(
        bind_vertices + offset, bind_joints, rotations, translation
    )
    without_correctives = gnm.vertex_positions_world(
        bind_vertices, bind_joints, rotations, translation
    )
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-6)
    self.assertFalse(np.allclose(actual, without_correctives, atol=1e-3))

  @parameterized.named_parameters(
      *_backend_case_product((
          ('unbatched_float32', (), np.float32),
          ('batched_float32', (2,), np.float32),
          ('batched_float64', (2, 3), np.float64),
      ))
  )
  def test_compute_pose_correctives_returns_zeros(
      self,
      placeholder_class: _PlaceholderGNMClass,
      batch_shape: tuple[int, ...],
      dtype: type[np.floating],
  ):
    gnm = _make_bone_aligned_model(
        placeholder_class, with_pose_correctives=False
    )
    xnp = gnm.xnp
    if enp.lazy.is_jax_xnp(xnp) and dtype is np.float64:
      self.skipTest('JAX defaults to float32 without x64 enabled.')
    rotations_numpy = np.broadcast_to(
        np.array(_SAMPLE_ROTATIONS, dtype=dtype), (*batch_shape, 3, 3)
    ).copy()
    rotations = gnm_common.asarray_like(
        rotations_numpy, gnm.template_vertex_positions, dtype=dtype
    )

    correctives = gnm.compute_pose_correctives(rotations)

    self.assertIs(enp.get_np_module(correctives), xnp)
    self.assertEqual(enp.lazy.as_np_dtype(correctives.dtype), dtype)
    self.assertEqual(
        tuple(correctives.shape), (*batch_shape, gnm.num_vertices, 3)
    )
    np.testing.assert_array_equal(
        np.asarray(correctives),
        np.zeros((*batch_shape, gnm.num_vertices, 3), dtype=dtype),
    )

  def test_pytorch_bone_aligned_model_without_regressor_keeps_input_dtype(self):
    gnm = _make_bone_aligned_model(
        _BoneAlignedPyTorchGNM, with_pose_correctives=False
    )
    # The model is float32, so converting float64 rotations would raise.
    rotations = gnm_common.asarray_like(
        np.array(_SAMPLE_ROTATIONS, dtype=np.float64),
        gnm.template_vertex_positions,
        dtype=np.float64,
    )

    correctives = gnm.compute_pose_correctives(rotations)

    self.assertEqual(enp.lazy.as_np_dtype(correctives.dtype), np.float64)
    np.testing.assert_array_equal(
        np.asarray(correctives),
        np.zeros((gnm.num_vertices, 3), dtype=np.float64),
    )

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_to_numpy_data_dict_omits_none_regressor(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm = _make_bone_aligned_model(
        placeholder_class, with_pose_correctives=False
    )

    data_dict = gnm.to_numpy_data_dict()

    self.assertNotIn('pose_correctives_regressor', data_dict)
    self.assertTrue(gnm_data_schema.is_model_data_valid(data_dict))
    output_path = (
        epath.Path(self.create_tempdir().full_path)
        / 'omitted_regressor.npz'
    )
    np.savez(output_path, **data_dict)
    with np.load(output_path, allow_pickle=False) as archive:
      self.assertNotIn('pose_correctives_regressor', archive)

  @parameterized.named_parameters(
      ('numpy_to_jax', PlaceholderGNM, gnm_jax.GNM),
      ('jax_to_tensorflow', _PlaceholderJaxGNM, gnm_tensorflow.GNM),
      ('tensorflow_to_pytorch', _PlaceholderTensorFlowGNM, gnm_pytorch.GNM),
      ('pytorch_to_numpy', _PlaceholderPyTorchGNM, gnm_numpy.GNM),
  )
  def test_from_gnm_preserves_none_regressor_across_backends(
      self,
      source_class: _PlaceholderGNMClass,
      target_class: _ConcreteGNMClass,
  ):
    source = _make_bone_aligned_model(source_class, with_pose_correctives=False)

    converted = target_class.from_gnm(source)

    self.assertIsNone(converted.pose_correctives_regressor)

  @parameterized.named_parameters(*_PLACEHOLDER_BACKENDS)
  def test_prune_vertices_without_regressor_keeps_none(
      self, placeholder_class: _PlaceholderGNMClass
  ):
    gnm = _make_bone_aligned_model(
        placeholder_class, with_pose_correctives=False
    )
    keep_vertices = np.array([0, 2, 4], dtype=np.int32)
    rotations = gnm.xnp.asarray(_SAMPLE_ROTATIONS, dtype=gnm.xnp.float32)
    translation = gnm.xnp.asarray(_SAMPLE_TRANSLATION, dtype=gnm.xnp.float32)
    full_vertices = gnm(rotations=rotations, translation=translation)

    gnm.prune_vertices(keep_vertices)

    self.assertEqual(gnm.num_vertices, 3)
    self.assertIsNone(gnm.pose_correctives_regressor)
    pruned_vertices = gnm(rotations=rotations, translation=translation)
    np.testing.assert_allclose(
        np.asarray(pruned_vertices),
        np.asarray(full_vertices)[keep_vertices],
        rtol=0.0,
        atol=1e-6,
    )


if __name__ == '__main__':
  absltest.main()
