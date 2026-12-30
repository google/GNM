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

"""Tests for GNM PyTorch implementation."""

from collections.abc import Sequence
import copy
import functools
import itertools
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from gnm.shape import gnm_data_schema
from gnm.shape import gnm_deformation_rig
from gnm.shape import gnm_landmarks
from gnm.shape import gnm_numpy
from gnm.shape import gnm_pytorch
from gnm.shape import gnm_test_utils
from gnm.shape import gnm_testing_factory_mixins
from gnm.shape.data.versions import gnm_test_catalog
import numpy as np
import torch

_SUPPORTED_VARIANTS = frozenset([
    gnm_pytorch.GNMVariant.HEAD,
])

_MAINTAINED_MAJOR_GNM_VERSIONS = gnm_test_catalog.MAINTAINED_MAJOR_VERSIONS
_MAJOR_VERSION_TO_VARIANTS_MAP = gnm_test_catalog.MAJOR_VERSION_TO_VARIANTS_MAP


_VARIANTS_BY_VERSION = {
    version: [
        variant
        for variant in _MAJOR_VERSION_TO_VARIANTS_MAP[version]
        if variant in _SUPPORTED_VARIANTS
    ]
    for version in _MAINTAINED_MAJOR_GNM_VERSIONS
}


def _load_gnm_pytorch(version: str, variant: str) -> gnm_pytorch.GNM:
  gnm = gnm_test_utils.load_gnm(gnm_pytorch.GNM, version, variant)
  if torch.cuda.is_available():
    gnm.cuda()
  return gnm


class GNMPytorchTest(parameterized.TestCase):
  gnms_np: gnm_test_utils.LazyGNMDict[gnm_numpy.GNM]
  gnms_pytorch: gnm_test_utils.LazyGNMDict[gnm_pytorch.GNM]

  @classmethod
  def setUpClass(cls):
    super().setUpClass()

    cls.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    np.random.seed(0)
    torch.random.manual_seed(0)

    # Load the models on demand, keeping one of each in memory at a time.
    cls.gnms_np = gnm_test_utils.LazyGNMDict(
        functools.partial(gnm_test_utils.load_gnm, gnm_numpy.GNM),
        _VARIANTS_BY_VERSION,
    )
    cls.addClassCleanup(cls.gnms_np.clear)
    cls.gnms_pytorch = gnm_test_utils.LazyGNMDict(
        _load_gnm_pytorch, _VARIANTS_BY_VERSION
    )
    cls.addClassCleanup(cls.gnms_pytorch.clear)

  def _get_pytorch_and_numpy_gnms(
      self, version: str, variant: str
  ) -> tuple[gnm_pytorch.GNM, gnm_numpy.GNM]:
    """Returns the PyTorch and NumPy GNMs, or skips the test if unavailable."""
    return (
        self.gnms_pytorch.get_or_skip(version, variant),
        self.gnms_np.get_or_skip(version, variant),
    )

  def _get_default_kwargs(
      self, gnm_np: gnm_numpy.GNM, n_batch: int = 1, device: str = 'cpu'
  ) -> dict[str, torch.Tensor]:
    """Returns default parameter values."""

    return {
        'identity': torch.zeros(
            size=(n_batch, gnm_np.identity_dim), device=device
        ),
        'expression': torch.zeros(
            size=(n_batch, gnm_np.expression_dim), device=device
        ),
        'rotations': torch.zeros(
            size=(n_batch, gnm_np.num_joints, 3), device=device
        ),
        'translation': torch.zeros(size=(n_batch, 3), device=device),
    }

  def _get_random_kwargs(
      self,
      gnm_np: gnm_numpy.GNM,
      batch: Sequence[int] = (1,),
      device: str = 'cpu',
  ) -> dict[str, torch.Tensor]:
    """Returns random parameter values."""

    return {
        'identity': torch.rand(
            size=(*batch, gnm_np.identity_dim), device=device
        ),
        'expression': torch.rand(
            size=(*batch, gnm_np.expression_dim), device=device
        ),
        'rotations': torch.rand(
            size=(*batch, gnm_np.num_joints, 3), device=device
        ),
        'translation': torch.rand(size=(*batch, 3), device=device),
    }

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
  )
  def test_properties_match(self, version: str, variant: Any):
    """Tests that important properties match between implementations."""
    gnm_torch, gnm_np = self._get_pytorch_and_numpy_gnms(version, variant)

    self.assertEqual(gnm_torch.version, gnm_np.version)
    self.assertEqual(gnm_torch.identity_dim, gnm_np.identity_dim)
    self.assertEqual(gnm_torch.expression_dim, gnm_np.expression_dim)
    self.assertEqual(gnm_torch.num_joints, gnm_np.num_joints)
    self.assertEqual(gnm_torch.num_vertices, gnm_np.num_vertices)

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
  )
  def test_parity_with_gnm_numpy(self, version: str, variant: Any):
    """Tests that PyTorch GNM poses vertices the same as NumPy GNM."""
    gnm_torch, gnm_np = self._get_pytorch_and_numpy_gnms(version, variant)

    # Build a batch of random parameters.
    n_batch = 10
    parameters_torch = self._get_random_kwargs(
        gnm_np, [n_batch], device=self.device
    )
    actual = gnm_torch(**parameters_torch)

    parameters_np = {
        k: v.detach().cpu().numpy() for k, v in parameters_torch.items()
    }
    desired = gnm_np(**parameters_np)

    np.testing.assert_almost_equal(
        actual.detach().cpu().numpy(), desired, decimal=4
    )

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=(gnm_pytorch.GNMVariant.HEAD,),
      batch_size=[(), (2,), (2, 3)],
  )
  def test_vertices_and_landmarks(
      self, version: str, variant: Any, batch_size: tuple[int, ...]
  ):
    """Tests extracting vertices and landmarks in PyTorch."""
    gnm_torch, gnm_np = self._get_pytorch_and_numpy_gnms(version, variant)

    parameters_torch = self._get_random_kwargs(
        gnm_np, batch_size, device=self.device
    )
    verts, landmarks = gnm_torch.vertices_and_landmarks(
        gnm_pytorch.GNMLandmarksType.HEAD_SPARSE_68, **parameters_torch
    )
    self.assertEqual(verts.shape, (*batch_size, gnm_torch.num_vertices, 3))
    self.assertEqual(landmarks.shape, (*batch_size, 68, 3))

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
  )
  def test_bad_shape(self, version: str, variant: Any):
    """Badly shaped parameter should throw an error."""
    gnm_torch, gnm_np = self._get_pytorch_and_numpy_gnms(version, variant)

    bad_dimension = (
        gnm_torch.expression_dim + gnm_torch.identity_dim + gnm_np.num_joints
    )
    bad_input = torch.zeros(bad_dimension)
    n_batch = 5
    kwargs = self._get_default_kwargs(gnm_np, n_batch, device=self.device)
    for key in kwargs:
      with self.assertRaises(RuntimeError):
        gnm_torch(**(kwargs | {key: bad_input}))

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
  )
  def test_bad_shape_joint_transforms(self, version: str, variant: Any):
    """Badly shaped parameter should throw an error."""
    gnm_torch, gnm_np = self._get_pytorch_and_numpy_gnms(version, variant)

    bad_dimension = (
        gnm_torch.expression_dim + gnm_torch.identity_dim + gnm_np.num_joints
    )
    n_batch = 5
    bad_inputs = [
        {'identity': torch.zeros(bad_dimension)},
        {'rotations': torch.zeros([n_batch, gnm_np.num_joints + 1, 3])},
        {'rotations': torch.zeros([n_batch, gnm_np.num_joints, 4])},
        {'translation': torch.zeros([n_batch, 4])},
    ]
    joint_transform_kwargs = self._get_default_kwargs(
        gnm_np, device=self.device
    )
    joint_transform_kwargs.pop('expression')

    for bad_input_dict in bad_inputs:
      with self.assertRaises(RuntimeError):
        gnm_torch.get_posed_joint_transforms(
            **(joint_transform_kwargs | bad_input_dict)
        )

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
  )
  def test_joint_transforms_numpy_parity(self, version: str, variant: Any):
    """Test that the joint transformations function matches NumPy."""
    gnm_torch, gnm_np = self._get_pytorch_and_numpy_gnms(version, variant)

    # Build a batch of random parameters.
    n_batch = 10
    gnm_torch_parameters = self._get_random_kwargs(
        gnm_np, [n_batch], device=self.device
    )
    actual = gnm_torch.get_posed_joint_transforms(
        rotations=gnm_torch_parameters['rotations'],
        identity=gnm_torch_parameters['identity'],
        translation=gnm_torch_parameters['translation'],
    )

    for i in range(n_batch):
      desired = gnm_np.get_posed_joint_transforms(
          rotations=gnm_torch_parameters['rotations'][i].detach().cpu().numpy(),
          translation=gnm_torch_parameters['translation'][i]
          .detach()
          .cpu()
          .numpy(),
          identity=gnm_torch_parameters['identity'][i].detach().cpu().numpy(),
      )
      np.testing.assert_almost_equal(
          actual[i].detach().cpu().numpy(), desired, decimal=4
      )

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
  )
  def test_prune_vertices(self, version: str, variant: Any):
    gnm_torch, gnm_np = self._get_pytorch_and_numpy_gnms(version, variant)

    # Prune a copy to avoid modifying the cached model for other tests.
    gnm_pruned = copy.deepcopy(gnm_torch)

    keep_vertices = gnm_np.quads[0]
    gnm_pruned.prune_vertices(keep_vertices)

    # Build a batch of random parameters.
    n_batch = 10
    gnm_torch_parameters = self._get_random_kwargs(
        gnm_np, [n_batch], device=self.device
    )

    vertices_torch = gnm_torch(**gnm_torch_parameters)
    vertices_gathered = vertices_torch[:, keep_vertices]
    vertices_pruned = gnm_pruned(**gnm_torch_parameters)

    self.assertLen(keep_vertices, gnm_pruned.num_vertices)
    self.assertEqual(gnm_pruned.quads.shape, (1, 4))
    self.assertEqual(gnm_pruned.triangles.shape, (2, 3))
    torch.testing.assert_close(vertices_pruned, vertices_gathered)

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
  )
  def test_no_batch(self, version: str, variant: Any):
    """Tests we can use Torch GNM without a leading batch dimension."""
    gnm_torch, gnm_np = self._get_pytorch_and_numpy_gnms(version, variant)
    parameters = {
        k: v[0]
        for k, v in self._get_default_kwargs(gnm_np, device=self.device).items()
    }
    vertices = gnm_torch(**parameters)
    self.assertEqual(vertices.shape, (gnm_torch.num_vertices, 3))

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
  )
  def test_omit_all_parameters(self, version: str, variant: Any):
    """If we omit all parameters, Torch GNM should return the template."""
    gnm_torch, gnm_np = self._get_pytorch_and_numpy_gnms(version, variant)

    expected = gnm_np.template_vertex_positions
    actual = gnm_torch().detach().cpu().numpy()
    np.testing.assert_allclose(expected, actual, atol=1e-5)

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
      batch_dims=[[], [1], [1, 2], [2, 1, 2]],
      parameter_count=[1, 2, 3, 4],
  )
  def test_variable_batch_and_omitted_parameters(
      self,
      version: str,
      variant: Any,
      batch_dims: list[int],
      parameter_count: int,
  ):
    """Exercise GNM with various batch dimensions and omitted parameters."""
    gnm_torch, gnm_np = self._get_pytorch_and_numpy_gnms(version, variant)

    parameters = self._get_random_kwargs(gnm_np, batch_dims, device=self.device)
    # Omit some parameters.
    for keys in itertools.combinations(parameters, parameter_count):
      sub_parameters = {k: parameters[k] for k in keys}
      gnm_torch(**sub_parameters)

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
      n_batch=[1, 4, 8],
  )
  def test_vertex_positions_world(
      self, version: str, variant: Any, n_batch: int
  ):
    gnm_torch, gnm_np = self._get_pytorch_and_numpy_gnms(version, variant)

    parameters = self._get_random_kwargs(gnm_np, [n_batch], device=self.device)

    vertex_positions_bind_pose = gnm_torch.vertex_positions_bind_pose(
        parameters['identity'], parameters['expression']
    )
    pose_correctives = gnm_torch.compute_pose_correctives(
        parameters['rotations']
    )
    vertex_positions_bind_pose += pose_correctives

    joint_positions_bind_pose = gnm_torch.joint_positions_bind_pose(
        parameters['identity']
    )

    actual_vertices = gnm_torch.vertex_positions_world(
        vertex_positions_bind_pose,
        joint_positions_bind_pose,
        parameters['rotations'],
        parameters['translation'],
    )

    expected_vertices = gnm_torch(**parameters)

    np.testing.assert_allclose(
        actual_vertices.detach().cpu().numpy(),
        expected_vertices.detach().cpu().numpy(),
        atol=1e-5,
    )

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
  )
  def test_to_numpy_data_dict(self, version: str, variant: Any):
    """Tests to_numpy_data_dict method."""
    gnm = self.gnms_pytorch.get_or_skip(version, variant)

    data_dict = gnm.to_numpy_data_dict()

    self.assertEmpty(gnm_data_schema.get_missing_fields(data_dict))
    self.assertEmpty(gnm_data_schema.get_extra_fields(data_dict))

    for key, val in data_dict.items():
      if isinstance(val, np.ndarray):
        pass
      elif isinstance(val, (str, list, tuple)):
        pass
      elif val is None:
        pass
      elif key == 'deformation_rig' and isinstance(
          val, gnm_deformation_rig.DeformationRig
      ):
        self.assertIsInstance(val.skinning_weights, np.ndarray)
      else:
        self.fail(f'Unexpected type {type(val)} for key {key}')

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
  )
  def test_from_gnm(self, version: str, variant: Any):
    """Tests from_gnm factory method."""
    gnm, gnm_np = self._get_pytorch_and_numpy_gnms(version, variant)

    new_gnm = gnm_pytorch.GNM.from_gnm(gnm)

    self.assertEqual(new_gnm.version, gnm.version)
    self.assertEqual(new_gnm.variant, gnm.variant)

    parameters = self._get_random_kwargs(gnm_np, batch=[10], device=self.device)

    vertices_orig = gnm(**parameters)
    vertices_new = new_gnm(**parameters)
    torch.testing.assert_close(vertices_orig, vertices_new)


class GNMPytorchFactoryMethodsTest(parameterized.TestCase):
  """Tests for instantiating GNM using factory methods."""

  @parameterized.product(
      variant=tuple(_SUPPORTED_VARIANTS),
      version=gnm_test_catalog.MAINTAINED_MAJOR_VERSIONS,
  )
  def test_from_remote_successful(self, variant, version):
    variants = gnm_test_catalog.MAJOR_VERSION_TO_VARIANTS_MAP[version]
    if variant.value in variants:
      major_version = gnm_pytorch.GNMMajorVersion(version[1:])

      model = gnm_pytorch.GNM.from_remote(major_version, variant)
      self.assertIsInstance(model, gnm_pytorch.GNM)
    else:
      self.skipTest(f'Variant {variant} not available in version {version}')


class _PlaceholderPyTorchGNM(
    gnm_testing_factory_mixins.GNMTestingFactoryMethodsMixin,
    gnm_pytorch.GNM,
):
  """PyTorch GNM subclass with testing factory methods."""


_APPLY_CONTROL_WEIGHTS = (
    (1.0, 0.5, 0.2, 0.8, 0.1),
    (0.0, 0.5, 0.3, 0.2, 0.2),
    (0.0, 0.0, 0.5, 0.0, 0.7),
)
_APPLY_HELPER_WEIGHTS = (
    (1.0, 0.5, 0.2, 0.8, 0.1),
    (0.0, 0.5, 0.3, 0.2, 0.2),
    (0.0, 0.0, 0.2, 0.0, 0.3),
    (0.0, 0.0, 0.3, 0.0, 0.4),
)
_APPLY_ORIENTATIONS = (
    ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
    ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
)


def _make_placeholder_pytorch_gnm(
    *, with_helper_rig: bool = True
) -> _PlaceholderPyTorchGNM:
  """Builds a lightweight 3-joint, 5-vertex PyTorch GNM for `_apply` tests."""
  gnm = _PlaceholderPyTorchGNM.from_placeholder(
      template_vertex_positions=np.array(
          [
              [0.0, 0.0, 0.0],
              [1.0, 0.2, -0.3],
              [0.4, 1.1, 0.5],
              [-0.6, 0.3, 0.9],
              [0.2, -0.8, 0.4],
          ],
          dtype=np.float32,
      ),
      template_joint_positions=np.array(
          [[0.0, 0.0, 0.0], [0.5, 0.1, 0.0], [1.2, 0.3, -0.1]],
          dtype=np.float32,
      ),
      vertex_identity_basis=np.full((1, 5, 3), 0.1, dtype=np.float32),
      joint_identity_basis=np.full((1, 3, 3), 0.05, dtype=np.float32),
      expression_basis=np.zeros((1, 5, 3), dtype=np.float32),
      joint_names=['root', 'spine', 'arm'],
      joint_parent_indices=np.array([0, 0, 1], dtype=np.int32),
      skinning_weights=np.array(_APPLY_CONTROL_WEIGHTS, dtype=np.float32),
      quads=np.array([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=np.int32),
      triangles=np.array([[0, 1, 2], [2, 3, 4]], dtype=np.int32),
      quad_uvs=np.full((2, 4, 2), 0.25, dtype=np.float32),
      triangle_uvs=np.full((2, 3, 2), 0.25, dtype=np.float32),
      mirror_indices=np.arange(5, dtype=np.int32),
      joint_regressor=np.zeros((3, 5), dtype=np.float32),
      pose_correctives_regressor=np.zeros((3 * 9, 5 * 3), dtype=np.float32),
      bone_aligned_template_joint_orientations=np.array(
          _APPLY_ORIENTATIONS, dtype=np.float32
      ),
      vertex_groups=np.ones((1, 5), dtype=np.float32),
  )
  if with_helper_rig:
    gnm.set_deformation_rig(
        gnm_deformation_rig.DeformationRig(
            joint_names=('root', 'spine', 'arm', 'arm_twist'),
            skinning_weights=torch.tensor(
                _APPLY_HELPER_WEIGHTS, dtype=torch.float32
            ),
            control_joint_indices=(0, 1, 2, 2),
            twist_driver_indices=(
                gnm_deformation_rig.NO_TWIST_DRIVER,
                gnm_deformation_rig.NO_TWIST_DRIVER,
                gnm_deformation_rig.NO_TWIST_DRIVER,
                2,
            ),
            twist_fractions=(0.0, 0.0, 0.0, 0.5),
        )
    )
  return gnm


def _sample_pose_inputs(
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Returns non-zero (identity, rotations, translation) tensors in `dtype`."""
  return (
      torch.tensor([0.3], dtype=dtype),
      torch.tensor(
          [[0.1, -0.2, 0.3], [-0.3, 0.4, -0.1], [0.2, 0.1, 0.9]],
          dtype=dtype,
      ),
      torch.tensor([0.25, -0.4, 0.15], dtype=dtype),
  )


class GNMPytorchDeformationRigApplyTest(absltest.TestCase):
  """Tests module conversions (`_apply`) on `deformation_rig` weights."""

  def test_double_and_float_convert_rig_and_posing_dtype(self):
    gnm = _make_placeholder_pytorch_gnm(with_helper_rig=True)
    rig_before = gnm.deformation_rig
    self.assertIsNotNone(rig_before)
    weights_before = rig_before.skinning_weights
    self.assertEqual(weights_before.dtype, torch.float32)

    identity_float32, rotations_float32, translation_float32 = (
        _sample_pose_inputs(torch.float32)
    )
    vertices_float32 = gnm(
        identity=identity_float32,
        rotations=rotations_float32,
        translation=translation_float32,
    )
    self.assertEqual(vertices_float32.dtype, torch.float32)

    self.assertIs(gnm.double(), gnm)
    rig_double = gnm.deformation_rig
    self.assertIsNotNone(rig_double)
    self.assertIsNot(rig_double, rig_before)
    self.assertEqual(rig_double.skinning_weights.dtype, torch.float64)
    self.assertEqual(gnm.get_buffer('skinning_weights').dtype, torch.float64)
    self.assertEqual(rig_double.joint_names, rig_before.joint_names)
    np.testing.assert_array_equal(
        rig_double.control_joint_indices, rig_before.control_joint_indices
    )
    np.testing.assert_array_equal(
        rig_double.twist_driver_indices, rig_before.twist_driver_indices
    )
    np.testing.assert_array_equal(
        rig_double.twist_fractions, rig_before.twist_fractions
    )
    self.assertIs(rig_before.skinning_weights, weights_before)
    self.assertEqual(rig_before.skinning_weights.dtype, torch.float32)

    identity_float64, rotations_float64, translation_float64 = (
        _sample_pose_inputs(torch.float64)
    )
    vertices_float64 = gnm(
        identity=identity_float64,
        rotations=rotations_float64,
        translation=translation_float64,
    )
    self.assertEqual(vertices_float64.dtype, torch.float64)
    np.testing.assert_allclose(
        vertices_float64.detach().cpu().numpy(),
        vertices_float32.detach().cpu().numpy(),
        rtol=0.0,
        atol=1e-5,
    )

    self.assertIs(gnm.float(), gnm)
    rig_float = gnm.deformation_rig
    self.assertIsNotNone(rig_float)
    self.assertIsNot(rig_float, rig_double)
    self.assertEqual(rig_float.skinning_weights.dtype, torch.float32)
    self.assertEqual(gnm.get_buffer('skinning_weights').dtype, torch.float32)
    vertices_back_float32 = gnm(
        identity=identity_float32,
        rotations=rotations_float32,
        translation=translation_float32,
    )
    self.assertEqual(vertices_back_float32.dtype, torch.float32)
    np.testing.assert_allclose(
        vertices_back_float32.detach().cpu().numpy(),
        vertices_float32.detach().cpu().numpy(),
        rtol=0.0,
        atol=1e-5,
    )

  def test_noop_conversion_keeps_rig_object(self):
    gnm = _make_placeholder_pytorch_gnm(with_helper_rig=True)
    rig_before = gnm.deformation_rig
    self.assertIsNotNone(rig_before)
    weights_before = rig_before.skinning_weights

    self.assertIs(gnm.float(), gnm)
    self.assertIs(gnm.deformation_rig, rig_before)
    self.assertIs(gnm.deformation_rig.skinning_weights, weights_before)

    self.assertIs(gnm.cpu(), gnm)
    self.assertIs(gnm.deformation_rig, rig_before)
    self.assertIs(gnm.to('cpu'), gnm)
    self.assertIs(gnm.deformation_rig, rig_before)
    self.assertIs(gnm.to(torch.float32), gnm)
    self.assertIs(gnm.deformation_rig, rig_before)

    gnm.double()
    rig_double = gnm.deformation_rig
    self.assertIsNotNone(rig_double)
    self.assertIsNot(rig_double, rig_before)
    self.assertIs(gnm.double(), gnm)
    self.assertIs(gnm.deformation_rig, rig_double)

  def test_double_without_rig_converts_buffers_and_keeps_rig_none(self):
    gnm = _make_placeholder_pytorch_gnm(with_helper_rig=False)
    self.assertIsNone(gnm.deformation_rig)

    identity_float32, rotations_float32, translation_float32 = (
        _sample_pose_inputs(torch.float32)
    )
    vertices_float32 = gnm(
        identity=identity_float32,
        rotations=rotations_float32,
        translation=translation_float32,
    )

    self.assertIs(gnm.double(), gnm)
    self.assertIsNone(gnm.deformation_rig)
    self.assertEqual(gnm.get_buffer('skinning_weights').dtype, torch.float64)

    identity_float64, rotations_float64, translation_float64 = (
        _sample_pose_inputs(torch.float64)
    )
    vertices_float64 = gnm(
        identity=identity_float64,
        rotations=rotations_float64,
        translation=translation_float64,
    )
    self.assertEqual(vertices_float64.dtype, torch.float64)
    np.testing.assert_allclose(
        vertices_float64.detach().cpu().numpy(),
        vertices_float32.detach().cpu().numpy(),
        rtol=0.0,
        atol=1e-5,
    )

  def _assert_rig_metadata_equal(
      self,
      actual: gnm_deformation_rig.DeformationRig,
      expected: gnm_deformation_rig.DeformationRig,
  ) -> None:
    self.assertEqual(actual.joint_names, expected.joint_names)
    np.testing.assert_array_equal(
        actual.control_joint_indices, expected.control_joint_indices
    )
    np.testing.assert_array_equal(
        actual.twist_driver_indices, expected.twist_driver_indices
    )
    np.testing.assert_array_equal(
        actual.twist_fractions, expected.twist_fractions
    )

  def test_to_float64_matches_double(self):
    gnm_to = _make_placeholder_pytorch_gnm(with_helper_rig=True)
    gnm_double = _make_placeholder_pytorch_gnm(with_helper_rig=True)
    rig_before = gnm_to.deformation_rig
    self.assertIsNotNone(rig_before)

    identity_float32, rotations_float32, translation_float32 = (
        _sample_pose_inputs(torch.float32)
    )
    vertices_float32 = gnm_to(
        identity=identity_float32,
        rotations=rotations_float32,
        translation=translation_float32,
    )

    returned = gnm_to.to(torch.float64)
    gnm_double.double()
    self.assertIs(returned, gnm_to)
    self.assertIsNotNone(gnm_to.deformation_rig)
    self.assertIsNotNone(gnm_double.deformation_rig)
    self.assertEqual(
        gnm_to.deformation_rig.skinning_weights.dtype, torch.float64
    )
    self.assertEqual(gnm_to.get_buffer('skinning_weights').dtype, torch.float64)
    self._assert_rig_metadata_equal(gnm_to.deformation_rig, rig_before)
    np.testing.assert_array_equal(
        gnm_to.deformation_rig.skinning_weights.detach().cpu().numpy(),
        gnm_double.deformation_rig.skinning_weights.detach().cpu().numpy(),
    )

    identity_float64, rotations_float64, translation_float64 = (
        _sample_pose_inputs(torch.float64)
    )
    vertices_to = gnm_to(
        identity=identity_float64,
        rotations=rotations_float64,
        translation=translation_float64,
    )
    vertices_double = gnm_double(
        identity=identity_float64,
        rotations=rotations_float64,
        translation=translation_float64,
    )
    self.assertEqual(vertices_to.dtype, torch.float64)
    np.testing.assert_array_equal(
        vertices_to.detach().cpu().numpy(),
        vertices_double.detach().cpu().numpy(),
    )
    np.testing.assert_allclose(
        vertices_to.detach().cpu().numpy(),
        vertices_float32.detach().cpu().numpy(),
        rtol=0.0,
        atol=1e-5,
    )

  def test_double_converts_directly_assigned_rig_without_helpers(self):
    gnm = _make_placeholder_pytorch_gnm(with_helper_rig=False)
    weights_before = gnm.get_buffer('skinning_weights').clone()
    rig_before = gnm_deformation_rig.DeformationRig.identity(
        gnm.joint_names, weights_before
    )
    self.assertFalse(rig_before.has_helper_joints)
    gnm.deformation_rig = rig_before

    identity_float32, rotations_float32, translation_float32 = (
        _sample_pose_inputs(torch.float32)
    )
    vertices_float32 = gnm(
        identity=identity_float32,
        rotations=rotations_float32,
        translation=translation_float32,
    )

    returned = gnm.double()
    self.assertIs(returned, gnm)
    rig_after = gnm.deformation_rig
    self.assertIsNotNone(rig_after)
    self.assertIsNot(rig_after, rig_before)
    self.assertFalse(rig_after.has_helper_joints)
    self.assertIsInstance(rig_after.skinning_weights, torch.Tensor)
    self.assertEqual(rig_after.skinning_weights.dtype, torch.float64)
    self.assertEqual(gnm.get_buffer('skinning_weights').dtype, torch.float64)
    self._assert_rig_metadata_equal(rig_after, rig_before)
    self.assertIs(rig_before.skinning_weights, weights_before)
    self.assertEqual(rig_before.skinning_weights.dtype, torch.float32)

    identity_float64, rotations_float64, translation_float64 = (
        _sample_pose_inputs(torch.float64)
    )
    vertices_float64 = gnm(
        identity=identity_float64,
        rotations=rotations_float64,
        translation=translation_float64,
    )
    self.assertEqual(vertices_float64.dtype, torch.float64)
    np.testing.assert_allclose(
        vertices_float64.detach().cpu().numpy(),
        vertices_float32.detach().cpu().numpy(),
        rtol=0.0,
        atol=1e-5,
    )

  def test_double_leaves_rig_with_numpy_weights_unchanged(self):
    gnm = _make_placeholder_pytorch_gnm(with_helper_rig=True)
    self.assertIsNotNone(gnm.deformation_rig)
    numpy_rig = gnm.deformation_rig.to_xnp(np)
    weights_before_numpy = np.array(numpy_rig.skinning_weights, copy=True)
    gnm.deformation_rig = numpy_rig

    returned = gnm.double()
    self.assertIs(returned, gnm)
    self.assertIs(gnm.deformation_rig, numpy_rig)
    self.assertIsInstance(gnm.deformation_rig.skinning_weights, np.ndarray)
    self.assertEqual(gnm.deformation_rig.skinning_weights.dtype, np.float32)
    np.testing.assert_array_equal(
        gnm.deformation_rig.skinning_weights, weights_before_numpy
    )
    self.assertEqual(gnm.get_buffer('skinning_weights').dtype, torch.float64)

  def test_post_double_operations_preserve_float64(self):
    gnm = _make_placeholder_pytorch_gnm(with_helper_rig=True)
    gnm.double()
    self.assertIsNotNone(gnm.deformation_rig)

    identity_float64, rotations_float64, translation_float64 = (
        _sample_pose_inputs(torch.float64)
    )
    vertices_with_helpers = gnm(
        identity=identity_float64,
        rotations=rotations_float64,
        translation=translation_float64,
    )

    deep_copied = copy.deepcopy(gnm)
    self.assertIsNotNone(deep_copied.deformation_rig)
    self.assertIsNot(deep_copied.deformation_rig, gnm.deformation_rig)
    self.assertEqual(
        deep_copied.deformation_rig.skinning_weights.dtype, torch.float64
    )
    self.assertEqual(
        deep_copied.get_buffer('skinning_weights').dtype, torch.float64
    )
    vertices_deep_copied = deep_copied(
        identity=identity_float64,
        rotations=rotations_float64,
        translation=translation_float64,
    )
    self.assertEqual(vertices_deep_copied.dtype, torch.float64)
    np.testing.assert_array_equal(
        vertices_deep_copied.detach().cpu().numpy(),
        vertices_with_helpers.detach().cpu().numpy(),
    )

    collapsed = gnm.without_helper_joints()
    self.assertIsNone(collapsed.deformation_rig)
    self.assertEqual(
        collapsed.get_buffer('skinning_weights').dtype, torch.float64
    )
    self.assertIsNotNone(gnm.deformation_rig)
    self.assertEqual(gnm.deformation_rig.skinning_weights.dtype, torch.float64)

    gnm.set_deformation_rig(None)
    self.assertIsNone(gnm.deformation_rig)
    self.assertEqual(gnm.get_buffer('skinning_weights').dtype, torch.float64)

    vertices_collapsed = collapsed(
        identity=identity_float64,
        rotations=rotations_float64,
        translation=translation_float64,
    )
    vertices_cleared = gnm(
        identity=identity_float64,
        rotations=rotations_float64,
        translation=translation_float64,
    )
    self.assertEqual(vertices_collapsed.dtype, torch.float64)
    self.assertEqual(vertices_cleared.dtype, torch.float64)
    np.testing.assert_array_equal(
        vertices_collapsed.detach().cpu().numpy(),
        vertices_cleared.detach().cpu().numpy(),
    )

  def test_cuda_and_cpu_move_rig_weights(self):
    if not torch.cuda.is_available():
      self.skipTest('CUDA is not available.')

    gnm = _make_placeholder_pytorch_gnm(with_helper_rig=True)
    rig_before = gnm.deformation_rig
    self.assertIsNotNone(rig_before)

    returned_cuda = gnm.cuda()
    self.assertIs(returned_cuda, gnm)
    self.assertIsNotNone(gnm.deformation_rig)
    self.assertEqual(gnm.deformation_rig.skinning_weights.device.type, 'cuda')
    self.assertEqual(gnm.get_buffer('skinning_weights').device.type, 'cuda')
    self.assertEqual(
        gnm.deformation_rig.skinning_weights.device,
        gnm.get_buffer('skinning_weights').device,
    )
    self._assert_rig_metadata_equal(gnm.deformation_rig, rig_before)

    returned_cpu = gnm.cpu()
    self.assertIs(returned_cpu, gnm)
    self.assertIsNotNone(gnm.deformation_rig)
    self.assertEqual(gnm.deformation_rig.skinning_weights.device.type, 'cpu')
    self.assertEqual(gnm.get_buffer('skinning_weights').device.type, 'cpu')
    self.assertEqual(
        gnm.deformation_rig.skinning_weights.device,
        gnm.get_buffer('skinning_weights').device,
    )
    self._assert_rig_metadata_equal(gnm.deformation_rig, rig_before)

  def test_to_meta_and_to_empty_move_rig_weights(self):
    gnm = _make_placeholder_pytorch_gnm(with_helper_rig=True)
    rig_before = gnm.deformation_rig
    self.assertIsNotNone(rig_before)

    returned_meta = gnm.to('meta')
    self.assertIs(returned_meta, gnm)
    self.assertIsNotNone(gnm.deformation_rig)
    self.assertEqual(gnm.deformation_rig.skinning_weights.device.type, 'meta')
    self.assertEqual(gnm.get_buffer('skinning_weights').device.type, 'meta')
    self.assertEqual(gnm.deformation_rig.skinning_weights.dtype, torch.float32)
    self._assert_rig_metadata_equal(gnm.deformation_rig, rig_before)

    # `to_empty` allocates uninitialized tensors, so only check metadata.
    returned_cpu = gnm.to_empty(device='cpu')
    self.assertIs(returned_cpu, gnm)
    self.assertIsNotNone(gnm.deformation_rig)
    self.assertEqual(gnm.deformation_rig.skinning_weights.device.type, 'cpu')
    self.assertEqual(gnm.get_buffer('skinning_weights').device.type, 'cpu')
    self.assertEqual(gnm.deformation_rig.skinning_weights.dtype, torch.float32)
    self.assertEqual(
        gnm.deformation_rig.skinning_weights.shape,
        rig_before.skinning_weights.shape,
    )
    self._assert_rig_metadata_equal(gnm.deformation_rig, rig_before)

  def test_prune_vertices_preserves_float64_after_double(self):
    gnm = _make_placeholder_pytorch_gnm(with_helper_rig=True)
    gnm.double()
    rig_before = gnm.deformation_rig
    self.assertIsNotNone(rig_before)

    identity, rotations, translation = _sample_pose_inputs(torch.float64)
    full_vertices = gnm(
        identity=identity, rotations=rotations, translation=translation
    )

    keep_vertices = np.array([4, 2, 0], dtype=np.int32)
    gnm.prune_vertices(keep_vertices)

    self.assertIsNotNone(gnm.deformation_rig)
    self.assertEqual(gnm.deformation_rig.skinning_weights.dtype, torch.float64)
    self.assertEqual(gnm.get_buffer('skinning_weights').dtype, torch.float64)
    self._assert_rig_metadata_equal(gnm.deformation_rig, rig_before)

    pruned_vertices = gnm(
        identity=identity, rotations=rotations, translation=translation
    )
    self.assertEqual(pruned_vertices.dtype, torch.float64)
    np.testing.assert_allclose(
        pruned_vertices.detach().cpu().numpy(),
        full_vertices.detach().cpu().numpy()[keep_vertices],
        rtol=0.0,
        atol=1e-6,
    )

    gnm.float()
    self.assertIsNotNone(gnm.deformation_rig)
    self.assertEqual(gnm.deformation_rig.skinning_weights.dtype, torch.float32)
    self.assertEqual(gnm.get_buffer('skinning_weights').dtype, torch.float32)


class GNMPytorchNestedModuleTest(absltest.TestCase):
  """Tests using a GNM as a submodule of another `torch.nn.Module`."""

  def test_parent_module_traverses_nested_gnm(self):
    gnm = _make_placeholder_pytorch_gnm()
    encoder = torch.nn.Linear(4, gnm.identity_dim)
    network = torch.nn.ModuleDict({'encoder': encoder, 'gnm': gnm})

    self.assertCountEqual(network.children(), [encoder, gnm])
    self.assertLen(list(network.parameters()), 2)

    network.eval()
    self.assertFalse(gnm.training)
    network.train()
    self.assertTrue(gnm.training)

    network.to(torch.float64)
    self.assertEqual(gnm.template_vertex_positions.dtype, torch.float64)
    self.assertEqual(gnm.deformation_rig.skinning_weights.dtype, torch.float64)

  def test_optimizer_trains_network_with_nested_gnm(self):
    gnm = _make_placeholder_pytorch_gnm()
    encoder = torch.nn.Linear(4, gnm.identity_dim)
    torch.nn.init.zeros_(encoder.weight)
    torch.nn.init.zeros_(encoder.bias)
    network = torch.nn.ModuleDict({'encoder': encoder, 'gnm': gnm})
    optimizer = torch.optim.SGD(network.parameters(), lr=1.0)
    inputs = torch.ones((1, 4))
    target_vertices = gnm(identity=torch.tensor([[0.5]]))

    losses = []
    for _ in range(10):
      network.zero_grad()
      vertices = network['gnm'](identity=network['encoder'](inputs))
      loss = torch.nn.functional.mse_loss(vertices, target_vertices)
      loss.backward()
      optimizer.step()
      losses.append(loss.item())

    self.assertLess(losses[-1], 0.5 * losses[0])


class GNMPytorchSkeletalPCAMappingTest(absltest.TestCase):
  """Tests PyTorch buffer handling of optional `skeletal_pca_mapping`."""

  def test_registered_as_non_persistent_buffer_and_converted_by_double(self):
    expected_mapping = np.array([[1.5, -0.5], [0.25, 2.0]], dtype=np.float32)
    gnm = _PlaceholderPyTorchGNM.from_placeholder(
        major_version=gnm_pytorch.GNMMajorVersion(
            _MAINTAINED_MAJOR_GNM_VERSIONS[-1].removeprefix('v')
        ),
        vertex_identity_basis=np.zeros((3, 1, 3), dtype=np.float32),
        joint_identity_basis=np.zeros((3, 1, 3), dtype=np.float32),
        identity_names=['id0', 'id1', 'id2'],
        skeletal_pca_mapping=expected_mapping,
    )

    buffers = dict(gnm.named_buffers(recurse=False))
    self.assertIn('skeletal_pca_mapping', buffers)
    self.assertNotIn('skeletal_pca_mapping', gnm.state_dict())
    mapping = gnm.skeletal_pca_mapping
    self.assertIsNotNone(mapping)
    self.assertIs(gnm.get_buffer('skeletal_pca_mapping'), mapping)
    self.assertEqual(mapping.dtype, torch.float32)

    self.assertIs(gnm.double(), gnm)
    mapping_double = gnm.skeletal_pca_mapping
    self.assertIsNotNone(mapping_double)
    self.assertEqual(mapping_double.dtype, torch.float64)
    self.assertEqual(
        gnm.get_buffer('skeletal_pca_mapping').dtype, torch.float64
    )
    np.testing.assert_allclose(
        mapping_double.detach().cpu().numpy(),
        expected_mapping.astype(np.float64),
        rtol=0.0,
        atol=1e-6,
    )

    self.assertIs(gnm.float(), gnm)
    mapping_float = gnm.skeletal_pca_mapping
    self.assertIsNotNone(mapping_float)
    self.assertEqual(mapping_float.dtype, torch.float32)

  def test_double_without_mapping_omits_buffer_and_converts_model(self):
    gnm = _PlaceholderPyTorchGNM.from_placeholder(
        major_version=gnm_pytorch.GNMMajorVersion(
            _MAINTAINED_MAJOR_GNM_VERSIONS[-1].removeprefix('v')
        )
    )
    self.assertIsNone(gnm.skeletal_pca_mapping)
    self.assertNotIn(
        'skeletal_pca_mapping', dict(gnm.named_buffers(recurse=False))
    )

    self.assertIs(gnm.double(), gnm)
    self.assertIsNone(gnm.skeletal_pca_mapping)
    self.assertEqual(
        gnm.get_buffer('template_vertex_positions').dtype, torch.float64
    )
    self.assertEqual(gnm().dtype, torch.float64)


class GNMPytorchOptionalPoseCorrectivesTest(absltest.TestCase):
  """Tests PyTorch conversions when `pose_correctives_regressor` is `None`."""

  def test_double_and_float_without_regressor_convert_model_and_keep_none(self):
    gnm = _make_placeholder_pytorch_gnm(with_helper_rig=False)
    data_without_regressor = gnm.to_numpy_data_dict()
    del data_without_regressor['pose_correctives_regressor']
    gnm_without = _PlaceholderPyTorchGNM._from_model_data(  # pylint: disable=protected-access
        data_without_regressor
    )

    self.assertIsNone(gnm_without.pose_correctives_regressor)
    self.assertNotIn(
        'pose_correctives_regressor',
        dict(gnm_without.named_buffers(recurse=False)),
    )

    identity_float32, rotations_float32, translation_float32 = (
        _sample_pose_inputs(torch.float32)
    )
    vertices_float32 = gnm_without(
        identity=identity_float32,
        rotations=rotations_float32,
        translation=translation_float32,
    )
    self.assertEqual(vertices_float32.dtype, torch.float32)

    self.assertIs(gnm_without.double(), gnm_without)
    self.assertIsNone(gnm_without.pose_correctives_regressor)
    self.assertEqual(
        gnm_without.get_buffer('template_vertex_positions').dtype,
        torch.float64,
    )

    identity_float64, rotations_float64, translation_float64 = (
        _sample_pose_inputs(torch.float64)
    )
    vertices_float64 = gnm_without(
        identity=identity_float64,
        rotations=rotations_float64,
        translation=translation_float64,
    )
    self.assertEqual(vertices_float64.dtype, torch.float64)
    np.testing.assert_allclose(
        vertices_float64.detach().cpu().numpy(),
        vertices_float32.detach().cpu().numpy(),
        rtol=0.0,
        atol=1e-5,
    )
    correctives_float64 = gnm_without.compute_pose_correctives(
        rotations_float64
    )
    self.assertEqual(correctives_float64.dtype, torch.float64)
    np.testing.assert_array_equal(
        correctives_float64.detach().cpu().numpy(),
        np.zeros((gnm_without.num_vertices, 3), dtype=np.float64),
    )

    self.assertIs(gnm_without.float(), gnm_without)
    self.assertIsNone(gnm_without.pose_correctives_regressor)
    self.assertEqual(
        gnm_without.get_buffer('template_vertex_positions').dtype,
        torch.float32,
    )


class GNMPytorchDevicePlacementTest(parameterized.TestCase):
  """Tests PyTorch non-CPU device placement without requiring a GPU."""

  @parameterized.named_parameters(
      dict(testcase_name='without_rig', with_helper_rig=False),
      dict(testcase_name='with_helper_rig', with_helper_rig=True),
  )
  def test_posing_preserves_meta_device(self, with_helper_rig: bool):
    gnm = _make_placeholder_pytorch_gnm(with_helper_rig=with_helper_rig).to(
        'meta'
    )
    vertices_default = gnm()
    self.assertEqual(vertices_default.device.type, 'meta')
    self.assertEqual(tuple(vertices_default.shape), (5, 3))

    identity = torch.empty((2, 1), dtype=torch.float32, device='meta')
    rotations = torch.empty((2, 3, 3), dtype=torch.float32, device='meta')
    translation = torch.empty((2, 3), dtype=torch.float32, device='meta')
    vertices = gnm(
        identity=identity, rotations=rotations, translation=translation
    )
    self.assertEqual(vertices.device.type, 'meta')
    self.assertEqual(tuple(vertices.shape), (2, 5, 3))

    transforms = gnm.get_posed_joint_transforms(
        identity=identity, rotations=rotations, translation=translation
    )
    self.assertEqual(transforms.device.type, 'meta')
    self.assertEqual(tuple(transforms.shape), (2, 3, 4, 4))

  def test_vertices_and_landmarks_keeps_cache_on_dtype_change(self):
    landmark_config = gnm_landmarks.LandmarksConfiguration(
        indices=np.array([[0, 1, 2], [2, 3, 4]], dtype=np.int32),
        weights=np.array(
            [[0.5, 0.25, 0.25], [0.2, 0.3, 0.5]], dtype=np.float32
        ),
    )
    landmarks_type = gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68
    with mock.patch.object(
        gnm_landmarks,
        'load_landmarks',
        autospec=True,
        return_value=landmark_config,
    ) as mock_load_landmarks:
      gnm = _make_placeholder_pytorch_gnm(with_helper_rig=False)
      vertices_cpu, landmarks_cpu = gnm.vertices_and_landmarks(landmarks_type)
      self.assertEqual(mock_load_landmarks.call_count, 1)
      self.assertEqual(vertices_cpu.device.type, 'cpu')
      self.assertEqual(landmarks_cpu.device.type, 'cpu')
      self.assertEqual(landmarks_cpu.dtype, torch.float32)

      gnm.to(dtype=torch.float64)
      vertices_float64, landmarks_float64 = gnm.vertices_and_landmarks(
          landmarks_type
      )
      self.assertEqual(mock_load_landmarks.call_count, 1)
      self.assertEqual(vertices_float64.dtype, torch.float64)
      self.assertEqual(landmarks_float64.dtype, torch.float64)
      self.assertEqual(landmarks_float64.device.type, 'cpu')
      np.testing.assert_allclose(
          landmarks_float64.detach().cpu().numpy(),
          landmarks_cpu.detach().cpu().numpy(),
          rtol=0.0,
          atol=1e-6,
      )

  def test_vertices_and_landmarks_reloads_cache_on_device_move(self):
    landmark_config = gnm_landmarks.LandmarksConfiguration(
        indices=np.array([[0, 1, 2], [2, 3, 4]], dtype=np.int32),
        weights=np.array(
            [[0.5, 0.25, 0.25], [0.2, 0.3, 0.5]], dtype=np.float32
        ),
    )
    landmarks_type = gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68
    with mock.patch.object(
        gnm_landmarks,
        'load_landmarks',
        autospec=True,
        return_value=landmark_config,
    ) as mock_load_landmarks:
      gnm = _make_placeholder_pytorch_gnm(with_helper_rig=False)
      gnm.vertices_and_landmarks(landmarks_type)
      self.assertEqual(mock_load_landmarks.call_count, 1)

      gnm.to('meta')
      identity = torch.empty((2, 1), dtype=torch.float32, device='meta')
      expression = torch.empty((2, 1), dtype=torch.float32, device='meta')
      rotations = torch.empty((2, 3, 3), dtype=torch.float32, device='meta')
      translation = torch.empty((2, 3), dtype=torch.float32, device='meta')
      vertices_meta, landmarks_meta = gnm.vertices_and_landmarks(
          landmarks_type,
          identity=identity,
          expression=expression,
          rotations=rotations,
          translation=translation,
      )
      self.assertEqual(mock_load_landmarks.call_count, 2)
      self.assertEqual(vertices_meta.device.type, 'meta')
      self.assertEqual(tuple(vertices_meta.shape), (2, 5, 3))
      self.assertEqual(landmarks_meta.device.type, 'meta')
      self.assertEqual(landmarks_meta.dtype, torch.float32)
      self.assertEqual(tuple(landmarks_meta.shape), (2, 2, 3))

      _, landmarks_cached = gnm.vertices_and_landmarks(landmarks_type)
      self.assertEqual(mock_load_landmarks.call_count, 2)
      self.assertEqual(landmarks_cached.device.type, 'meta')
      self.assertEqual(tuple(landmarks_cached.shape), (2, 3))

  @parameterized.product(
      with_helper_rig=(False, True),
      keep_vertices_kind=('list', 'numpy', 'cpu_tensor'),
  )
  def test_prune_vertices_preserves_meta_device(
      self, with_helper_rig: bool, keep_vertices_kind: str
  ):
    gnm = _make_placeholder_pytorch_gnm(with_helper_rig=with_helper_rig).to(
        'meta'
    )
    if keep_vertices_kind == 'list':
      keep_vertices: Any = [0, 2, 4]
    elif keep_vertices_kind == 'numpy':
      keep_vertices = np.array([0, 2, 4], dtype=np.int32)
    else:
      keep_vertices = torch.tensor([0, 2, 4], dtype=torch.int64)

    original_where = torch.where

    def _meta_where(condition: torch.Tensor, *args: Any) -> Any:
      if args:
        return original_where(condition, *args)
      self.assertEqual(condition.device.type, 'meta')
      return (torch.empty((1,), dtype=torch.int64, device=condition.device),)

    # Only 1-arg `torch.where(mask)` has a data-dependent shape unsupported on
    # `meta`; stub it so the rest of `prune_vertices` runs end-to-end.
    with mock.patch.object(
        torch, 'where', autospec=True, side_effect=_meta_where
    ) as mock_where:
      gnm.prune_vertices(keep_vertices)

    self.assertEqual(mock_where.call_count, 2)
    self.assertEqual(gnm.template_vertex_positions.device.type, 'meta')
    self.assertEqual(tuple(gnm.template_vertex_positions.shape), (3, 3))
    self.assertEqual(gnm.skinning_weights.device.type, 'meta')
    self.assertEqual(gnm.quads.device.type, 'meta')
    self.assertEqual(gnm.quads.dtype, torch.int32)
    self.assertEqual(gnm.triangles.device.type, 'meta')
    self.assertEqual(gnm.triangles.dtype, torch.int32)
    regressor = gnm.pose_correctives_regressor
    self.assertIsNotNone(regressor)
    self.assertEqual(regressor.device.type, 'meta')
    if with_helper_rig:
      rig = gnm.deformation_rig
      self.assertIsNotNone(rig)
      self.assertEqual(rig.skinning_weights.device.type, 'meta')
    vertices = gnm()
    self.assertEqual(vertices.device.type, 'meta')
    self.assertEqual(tuple(vertices.shape), (3, 3))


if __name__ == '__main__':
  absltest.main(testLoader=gnm_test_utils.ModelOrderedTestLoader())
