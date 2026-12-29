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

"""Tests for GNM utility functions."""

# pylint: disable=protected-access

from collections.abc import Sequence
import functools
import math
import warnings

from absl.testing import absltest
from absl.testing import parameterized
from gnm.shape import gnm_numpy
from gnm.shape import gnm_test_utils
from gnm.shape import gnm_testing_factory_mixins
from gnm.shape import gnm_utils
from gnm.shape.data.versions import gnm_test_catalog
import numpy as np

_MAINTAINED_MAJOR_GNM_VERSIONS = gnm_test_catalog.MAINTAINED_MAJOR_VERSIONS
_MAJOR_VERSION_TO_VARIANTS_MAP = gnm_test_catalog.MAJOR_VERSION_TO_VARIANTS_MAP

_SUPPORTED_VARIANTS = frozenset([
    gnm_numpy.GNMVariant.HEAD,
])

_HEAD_VARIANTS = gnm_utils._SUPPORTED_HEAD_VARIANTS
_BODY_VARIANTS = frozenset()
_UPPER_BODY_VARIANTS = frozenset()


class BaseGNMUtilsTest(parameterized.TestCase):
  """Base class loading the GNMs on demand.

  Attributes:
    gnms: The GNMs, by version and variant. Loaded models are shared by the
      tests of a class, so tests must not modify them (neither in place nor by
      reassigning attributes). Copy a model with `copy.deepcopy(...)` before
      changing it.
    max_loaded: The maximum number of models kept in memory at once, e.g. 2 for
      tests using two models at once. If None, all the models of a version are
      kept in memory.
  """

  gnms: gnm_test_utils.LazyGNMDict[gnm_numpy.GNM]
  max_loaded: int | None = 1

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    variants_by_version = {
        version: _MAJOR_VERSION_TO_VARIANTS_MAP[version]
        for version in _MAINTAINED_MAJOR_GNM_VERSIONS
    }
    max_loaded = cls.max_loaded
    if max_loaded is None:
      max_loaded = max(len(v) for v in variants_by_version.values())
    cls.gnms = gnm_test_utils.LazyGNMDict(
        functools.partial(gnm_test_utils.load_gnm, gnm_numpy.GNM),
        variants_by_version,
        max_loaded=max_loaded,
    )
    cls.addClassCleanup(cls.gnms.clear)


class GNMUtilsConversionTest(BaseGNMUtilsTest):
  # Tests pair every variant with every other one, so keep all the models of a
  # version rather than reloading them for each pair.
  max_loaded = None

  def _get_conversion_gnms(
      self,
      version: str,
      from_variant: gnm_numpy.GNMVariant,
      to_variant: gnm_numpy.GNMVariant,
      basis_type: gnm_utils.BasisType,
  ) -> tuple[gnm_numpy.GNM, gnm_numpy.GNM]:
    """Returns the GNMs to convert between, or skips unsupported conversions."""
    # For expression, all combinations are allowed, but not for identity.
    if basis_type == gnm_utils.BasisType.IDENTITY:
      from_head = from_variant in _HEAD_VARIANTS
      to_head = to_variant in _HEAD_VARIANTS
      from_body = from_variant in _BODY_VARIANTS
      to_body = to_variant in _BODY_VARIANTS
      from_upper = from_variant in _UPPER_BODY_VARIANTS
      to_upper = to_variant in _UPPER_BODY_VARIANTS

      if (from_head and to_body) or (to_head and from_body):
        self.skipTest('Cannot convert identity between head and body.')
      if (from_upper and to_body) or (to_upper and from_body):
        self.skipTest('Cannot convert identity between upper body and body.')

    return (
        self.gnms.get_or_skip(version, from_variant),
        self.gnms.get_or_skip(version, to_variant),
    )

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      from_variant=tuple(_SUPPORTED_VARIANTS),
      to_variant=tuple(_SUPPORTED_VARIANTS),
      basis_type=(
          gnm_utils.BasisType.IDENTITY,
          gnm_utils.BasisType.EXPRESSION,
      ),
  )
  def test_convert_coefficients(
      self, version, from_variant, to_variant, basis_type
  ):
    from_gnm, to_gnm = self._get_conversion_gnms(
        version, from_variant, to_variant, basis_type
    )

    from_dim = gnm_utils.get_gnm_attribute(
        from_gnm, gnm_utils.BASIS_DIM_ATTRIBUTE_MAP[basis_type]
    )
    from_coeffs = np.random.rand(from_dim).astype(np.float32)

    converted = gnm_utils.convert_coefficients(
        from_coeffs,
        basis_type=basis_type,
        from_gnm=from_gnm,
        to_gnm=to_gnm,
    )

    to_dim = gnm_utils.get_gnm_attribute(
        to_gnm, gnm_utils.BASIS_DIM_ATTRIBUTE_MAP[basis_type]
    )
    self.assertEqual(converted.shape, (to_dim,))

    reconstructed = gnm_utils.convert_coefficients(
        converted,
        basis_type=basis_type,
        from_gnm=to_gnm,
        to_gnm=from_gnm,
    )
    self.assertEqual(reconstructed.shape, (from_dim,))

    # We only expect the elements that exist in both GNM variants to be
    # preserved. If `to_gnm` does not contain some components of `from_gnm`
    # (despite having a larger overall dimension), those components are dropped
    # and their reconstructed value is 0.
    from_indices, _ = gnm_utils._get_corresponding_indices(
        basis_type, from_gnm, to_gnm
    )

    # The values mapped to the target basis should be fully reconstructed
    np.testing.assert_allclose(
        from_coeffs[from_indices], reconstructed[from_indices], atol=1e-5
    )

    # The values not mapped to the target basis are expected to be zeroed out
    unmapped_mask = np.ones(from_dim, dtype=bool)
    if from_indices.size > 0:
      unmapped_mask[from_indices] = False
    np.testing.assert_allclose(reconstructed[unmapped_mask], 0.0, atol=1e-5)

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      from_variant=tuple(_SUPPORTED_VARIANTS),
      to_variant=tuple(_SUPPORTED_VARIANTS),
      basis_type=(
          gnm_utils.BasisType.IDENTITY,
          gnm_utils.BasisType.EXPRESSION,
      ),
  )
  def test_raises_on_dimension_mismatch(
      self, version, from_variant, to_variant, basis_type
  ):
    from_gnm, to_gnm = self._get_conversion_gnms(
        version, from_variant, to_variant, basis_type
    )

    from_dim = gnm_utils.get_gnm_attribute(
        from_gnm, gnm_utils.BASIS_DIM_ATTRIBUTE_MAP[basis_type]
    )

    from_coeffs = np.random.rand(from_dim - 1).astype(np.float32)

    with self.assertRaisesRegex(ValueError, 'Dimension mismatch'):
      gnm_utils.convert_coefficients(
          from_coeffs,
          basis_type=basis_type,
          from_gnm=from_gnm,
          to_gnm=to_gnm,
      )


class GNMUtilsMethodsTest(BaseGNMUtilsTest):

  def _random_identity(self, gnm, batch: tuple[int, ...] = ()) -> np.ndarray:
    shape = batch + (gnm_utils.identity_dim(gnm),)
    return np.random.uniform(-3.0, 3.0, shape).astype(np.float32)

  def _random_expression(self, gnm, batch: tuple[int, ...] = ()) -> np.ndarray:
    shape = batch + (gnm_utils.expression_dim(gnm),)
    return np.random.uniform(-3.0, 3.0, shape).astype(np.float32)

  def _random_rotations(self, gnm, batch: tuple[int, ...] = ()) -> np.ndarray:
    shape = batch + (len(gnm.joint_names), 3)
    return np.random.uniform(-3.0, 3.0, shape).astype(np.float32)

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
      batch_shape=(tuple(), (5,), (5, 4), (5, 4, 3)),
  )
  def test_identity_to_regions_and_back(self, version, variant, batch_shape):
    gnm = self.gnms.get_or_skip(version, variant)
    orig_identity = self._random_identity(gnm, batch_shape)
    regions = gnm_utils.identity_to_regions(orig_identity, gnm)
    identity_again = gnm_utils.regions_to_identity(regions, gnm)
    np.testing.assert_allclose(orig_identity, identity_again, atol=1e-5)

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
      batch_shape=(tuple(), (5,), (5, 4), (5, 4, 3)),
  )
  def test_expression_to_regions_and_back(self, version, variant, batch_shape):
    gnm = self.gnms.get_or_skip(version, variant)
    orig_expression = self._random_expression(gnm, batch_shape)
    regions = gnm_utils.expression_to_regions(orig_expression, gnm)
    expression_again = gnm_utils.regions_to_expression(regions, gnm)
    np.testing.assert_allclose(orig_expression, expression_again, atol=1e-5)

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=(
          gnm_numpy.GNMVariant.HEAD,
      ),
      batch_shape=(tuple(), (5,), (5, 4), (5, 4, 3)),
  )
  def test_normalize_denormalize_expression(
      self, version, variant, batch_shape
  ):
    gnm = self.gnms.get_or_skip(version, variant)
    coeffs = self._random_expression(gnm, batch_shape)
    norm = gnm_utils.normalize_expression(coeffs, gnm)
    denorm = gnm_utils.denormalize_expression(norm, gnm)
    np.testing.assert_allclose(coeffs, denorm, atol=1e-5)

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
      batch_shape=(tuple(), (5,), (5, 4), (5, 4, 3)),
  )
  def test_joint_rotations_cycle(self, version, variant, batch_shape):
    gnm = self.gnms.get_or_skip(version, variant)

    rots = self._random_rotations(gnm, batch_shape)
    regions = gnm_utils.joint_rotations_to_regions(rots, gnm)
    self.assertLen(regions, len(gnm.joint_names))
    reconstructed = gnm_utils.regions_to_joint_rotations(regions, gnm)
    np.testing.assert_allclose(rots, reconstructed, atol=1e-5)

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
      batch_shape=(tuple(), (5,), (5, 4), (5, 4, 3)),
  )
  def test_identity_composed_from_individual_regions(
      self, version, variant, batch_shape
  ):
    gnm = self.gnms.get_or_skip(version, variant)
    orig_identity = self._random_identity(gnm, batch_shape)
    regions = gnm_utils.identity_to_regions(orig_identity, gnm)

    region_identities = []
    for region_name, region_coeffs in regions.items():
      region = {region_name: region_coeffs}
      identity = gnm_utils.regions_to_identity(region, gnm)
      region_identities.append(identity)

    reconstructed_identity = np.sum(region_identities, axis=0)
    np.testing.assert_allclose(orig_identity, reconstructed_identity, atol=1e-5)

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
      batch_shape=(tuple(), (5,), (5, 4), (5, 4, 3)),
  )
  def test_expression_composed_from_individual_regions(
      self, version, variant, batch_shape
  ):
    gnm = self.gnms.get_or_skip(version, variant)
    orig_expression = self._random_expression(gnm, batch_shape)
    regions = gnm_utils.expression_to_regions(orig_expression, gnm)

    region_expressions = []
    for region_name, region_coeffs in regions.items():
      region = {region_name: region_coeffs}
      expression = gnm_utils.regions_to_expression(region, gnm)
      region_expressions.append(expression)

    reconstructed_expression = np.sum(region_expressions, axis=0)
    np.testing.assert_allclose(
        orig_expression, reconstructed_expression, atol=1e-5
    )

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
  )
  def test_raises_on_wrong_coeffs_shape(self, version, variant):
    gnm = self.gnms.get_or_skip(version, variant)
    coeffs = self._random_identity(gnm, (2, 3))
    dim = coeffs.shape[-1]
    with self.assertRaisesRegex(
        ValueError, 'Unexpected coefficients dimension of'
    ):
      gnm_utils.identity_to_regions(coeffs[..., : dim - 1], gnm)

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
  )
  def test_raises_on_wrong_region_name(self, version, variant):
    gnm = self.gnms.get_or_skip(version, variant)
    bad_region_name = 'non-existent'
    bad_regions = {f'{bad_region_name}': np.zeros((10,))}
    with self.assertRaisesRegex(ValueError, f'No region {bad_region_name} in'):
      gnm_utils.regions_to_identity(bad_regions, gnm)

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
  )
  def test_region_identity_components_combine(self, version, variant):
    gnm = self.gnms.get_or_skip(version, variant)
    regions = gnm_utils.region_identity_components(gnm)

    regions = {k: v.transpose(1, 2, 0) for k, v in regions.items()}
    combined = gnm_utils.regions_to_identity(regions, gnm)
    combined = combined.transpose(2, 0, 1)

    np.testing.assert_allclose(combined, gnm.vertex_identity_basis, atol=1e-5)

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
  )
  def test_region_expression_components_combine(self, version, variant):
    gnm = self.gnms.get_or_skip(version, variant)
    regions = gnm_utils.region_expression_components(gnm)

    regions = {k: v.transpose(1, 2, 0) for k, v in regions.items()}
    combined = gnm_utils.regions_to_expression(regions, gnm)
    combined = combined.transpose(2, 0, 1)

    np.testing.assert_allclose(combined, gnm.expression_basis, atol=1e-5)

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
  )
  def test_expression_region_indices_matches_expression_regions(
      self, version, variant
  ):
    gnm = self.gnms.get_or_skip(version, variant)
    expression_vector = self._random_expression(gnm, ())
    expression_regions = gnm_utils.expression_to_regions(expression_vector, gnm)
    expression_region_indices = gnm_utils.expression_regions_indices(gnm)
    for region_name in expression_regions:
      with self.subTest(region_name):
        np.testing.assert_equal(
            expression_regions[region_name],
            expression_vector[expression_region_indices[region_name]],
        )

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
  )
  def test_identity_region_indices_matches_identity_regions(
      self, version, variant
  ):
    gnm = self.gnms.get_or_skip(version, variant)
    identity_vector = self._random_identity(gnm, ())
    identity_regions = gnm_utils.identity_to_regions(identity_vector, gnm)
    identity_region_indices = gnm_utils.identity_regions_indices(gnm)
    for region_name in identity_regions:
      with self.subTest(region_name):
        np.testing.assert_equal(
            identity_regions[region_name],
            identity_vector[identity_region_indices[region_name]],
        )

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
  )
  def test_identity_dim_is_correct(self, version, variant):
    gnm = self.gnms.get_or_skip(version, variant)
    expected_dim = gnm.identity_dim
    self.assertEqual(gnm_utils.identity_dim(gnm), expected_dim)

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
  )
  def test_expression_dim_is_correct(self, version, variant):
    gnm = self.gnms.get_or_skip(version, variant)
    expected_dim = gnm.expression_dim
    self.assertEqual(gnm_utils.expression_dim(gnm), expected_dim)

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
  )
  def test_expression_region_dims_are_correct(self, version, variant):
    gnm = self.gnms.get_or_skip(version, variant)
    expected_dim = gnm.expression_dim
    regions = gnm_utils.expression_to_regions(np.zeros(expected_dim), gnm)

    region_dims = gnm_utils.expression_regions_dims(gnm)

    self.assertEqual(list(regions.keys()), list(region_dims.keys()))
    self.assertEqual(sum(region_dims.values()), expected_dim)
    for k in regions:
      self.assertEqual(regions[k].size, region_dims[k])

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
  )
  def test_identity_region_dims_are_correct(self, version, variant):
    gnm = self.gnms.get_or_skip(version, variant)
    expected_dim = gnm.identity_dim
    regions = gnm_utils.identity_to_regions(np.zeros(expected_dim), gnm)

    region_dims = gnm_utils.identity_regions_dims(gnm)

    self.assertEqual(list(regions.keys()), list(region_dims.keys()))
    self.assertEqual(sum(region_dims.values()), expected_dim)
    for k in regions:
      self.assertEqual(regions[k].size, region_dims[k])

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=(
          gnm_numpy.GNMVariant.HEAD,
      ),
  )
  def test_expression_sigmas(self, version, variant):
    gnm = self.gnms.get_or_skip(version, variant)

    region_name = 'left_eye_region'
    vertex_group_name = 'expression_basis_left_eye'

    # Get the region sigmas.
    sigmas = gnm_utils.expression_sigmas(gnm)
    region_sigmas = gnm_utils.expression_to_regions(sigmas, gnm)[region_name]

    # Manually compute the region sigmas.
    regions = gnm_utils.region_expression_components(gnm)
    components = regions[region_name]
    vertex_indices = gnm.vertex_group_indices(vertex_group_name)
    groups = components[:, vertex_indices]
    expected_region_sigmas = np.sqrt(np.sum(np.square(groups), axis=(1, 2)))

    # Compare.
    np.testing.assert_allclose(expected_region_sigmas, region_sigmas, atol=1e-5)

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
  )
  def test_identity_region_names(self, version, variant):
    gnm = self.gnms.get_or_skip(version, variant)
    identity = self._random_identity(gnm, ())

    region_names = gnm_utils.identity_region_names(gnm)
    regions = gnm_utils.identity_to_regions(identity, gnm)

    recovered = np.concatenate([regions[name] for name in region_names], axis=0)
    np.testing.assert_allclose(identity, recovered)

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
  )
  def test_expression_region_names(self, version, variant):
    gnm = self.gnms.get_or_skip(version, variant)
    expression = self._random_expression(gnm, ())

    region_names = gnm_utils.expression_region_names(gnm)
    regions = gnm_utils.expression_to_regions(expression, gnm)

    recovered = np.concatenate([regions[name] for name in region_names], axis=0)
    np.testing.assert_allclose(expression, recovered)

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=tuple(_SUPPORTED_VARIANTS),
      batch_shape=(tuple(), (5,), (5, 4), (5, 4, 3)),
      missing_joint_index=list(range(4)),
  )
  def test_joint_rotations_to_regions_with_missing_regions(
      self, version, variant, batch_shape, missing_joint_index
  ):
    gnm = self.gnms.get_or_skip(version, variant)
    # if not hasattr(gnm, 'joint_names') or not gnm.joint_names:
    #   self.skipTest(f'variant {variant} does not have joint rotations.')
    if missing_joint_index >= len(gnm.joint_names):
      self.skipTest('missing_joint_index out of bounds.')

    orig_joint_rotations = self._random_rotations(gnm, batch_shape)
    regions = dict(
        gnm_utils.joint_rotations_to_regions(orig_joint_rotations, gnm)
    )
    missing_joint = gnm.joint_names[missing_joint_index]
    regions.pop(missing_joint)

    orig_joint_rotations[..., missing_joint_index, :] = 0.0
    joint_rotations_again = gnm_utils.regions_to_joint_rotations(regions, gnm)
    np.testing.assert_array_equal(orig_joint_rotations, joint_rotations_again)

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=(
          gnm_numpy.GNMVariant.HEAD,
      ),
      batch_shape=(tuple(), (5,), (5, 4), (5, 4, 3)),
  )
  def test_scaling_for_expression_loss(self, version, variant, batch_shape):
    gnm = self.gnms.get_or_skip(version, variant)

    expression1 = self._random_expression(gnm, batch_shape)
    expression2 = self._random_expression(gnm, batch_shape)

    vertices1 = gnm(expression=expression1)
    vertices2 = gnm(expression=expression2)

    scaling = gnm_utils.scaling_for_expression_loss(gnm)

    expression_loss = np.square(
        np.einsum('mk,...k->...m', scaling, expression1 - expression2)
    ).sum(axis=-1)
    vertex_loss = np.square(vertices1 - vertices2).sum(axis=(-1, -2))

    np.testing.assert_allclose(expression_loss, vertex_loss, atol=1e-3)

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      variant=(
          gnm_numpy.GNMVariant.HEAD,
      ),
      batch_shape=(tuple(), (5,), (5, 4), (5, 4, 3)),
  )
  def test_scaling_for_identity_loss(self, version, variant, batch_shape):
    gnm = self.gnms.get_or_skip(version, variant)

    identity1 = self._random_identity(gnm, batch_shape)
    identity2 = self._random_identity(gnm, batch_shape)

    scaling = gnm_utils.scaling_for_identity_loss(gnm)

    identity_loss = np.square(
        np.einsum('mk,...k->...m', scaling, identity1 - identity2)
    ).sum(axis=-1)

    vertices1 = gnm(identity=identity1)
    vertices2 = gnm(identity=identity2)
    vertex_loss = np.square(vertices1 - vertices2).sum(axis=(-1, -2))

    np.testing.assert_allclose(identity_loss, vertex_loss, atol=1e-2)

  def test_compute_scaling_for_basis(self):
    np.random.seed(0)
    # create a random vertex basis (D, V, 3) -> D=4, V=10, 3
    vertex_basis = np.random.randn(4, 10, 3)

    scaling_matrix = gnm_utils.compute_scaling_for_basis(vertex_basis)

    # Calculate losses for random parameter differences.
    delta_params = np.random.randn(4)

    # 1. Vertex space loss.
    delta_vertices = np.einsum('d,dvi->vi', delta_params, vertex_basis)
    vertex_loss = np.sum(delta_vertices**2)

    # 2. Parameter space loss.
    scaled_delta_params = scaling_matrix @ delta_params
    param_loss = np.sum(scaled_delta_params**2)

    np.testing.assert_allclose(param_loss, vertex_loss, atol=1e-5)

    # Also verify the matrix square root directly.
    basis_dot_transpose = (
        vertex_basis.reshape(4, -1) @ vertex_basis.reshape(4, -1).T
    )
    np.testing.assert_allclose(
        scaling_matrix @ scaling_matrix, basis_dot_transpose, atol=1e-5
    )

    self.assertEqual(scaling_matrix.dtype, np.float32)


class ComputeScalingForBasisTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('zero', np.zeros((2, 1, 3))),
      ('dependent', np.ones((2, 1, 3))),
      ('overcomplete', np.array([
          [[1.0, 0.0, 0.0]],
          [[0.0, 1.0, 0.0]],
          [[0.0, 0.0, 1.0]],
          [[1.0, 1.0, 0.0]],
          [[0.0, 0.0, 0.0]],
      ])),
      ('partially_dependent', np.array([
          [[1.0, 2.0, 3.0]],
          [[2.0, 4.0, 6.0]],
          [[1.0, 0.0, 0.0]],
      ])),
  )
  def test_rank_deficient_basis(self, vertex_basis):
    with warnings.catch_warnings():
      warnings.simplefilter('error')
      scaling = gnm_utils.compute_scaling_for_basis(vertex_basis)

    self.assertEqual(scaling.dtype, np.float32)
    self.assertTrue(np.all(np.isfinite(scaling)))
    np.testing.assert_allclose(scaling, scaling.T, atol=1e-6)
    flat_basis = vertex_basis.reshape(vertex_basis.shape[0], -1)
    np.testing.assert_allclose(
        scaling @ scaling, flat_basis @ flat_basis.T, atol=1e-5
    )

    delta = np.arange(1, vertex_basis.shape[0] + 1, dtype=np.float64)
    np.testing.assert_allclose(
        np.sum((scaling @ delta)**2),
        np.sum((delta @ flat_basis)**2),
        atol=1e-5,
    )


class _PlaceholderGNM(
    gnm_testing_factory_mixins.GNMTestingFactoryMethodsMixin,
    gnm_numpy.GNM,
):
  """NumPy GNM subclass with testing factory methods."""


def _make_placeholder_with_names(
    *,
    identity_names: Sequence[str] = ('id_000',),
    expression_names: Sequence[str] = ('exp_000',),
) -> _PlaceholderGNM:
  """Builds a head placeholder GNM with the given basis component names."""
  identity_dimension = len(identity_names)
  expression_dimension = len(expression_names)
  return _PlaceholderGNM.from_placeholder(
      identity_names=list(identity_names),
      expression_names=list(expression_names),
      vertex_identity_basis=np.arange(
          identity_dimension * 3, dtype=np.float32
      ).reshape(identity_dimension, 1, 3),
      joint_identity_basis=np.zeros(
          (identity_dimension, 1, 3), dtype=np.float32
      ),
      expression_basis=np.arange(
          expression_dimension * 3, dtype=np.float32
      ).reshape(expression_dimension, 1, 3),
  )


_SKELETAL_IDENTITY_NAMES = (
    'skel_spine_1',
    'skel_left_arm',
    'skel_right_hand_thumb_1',
    'skel_000',
    'body_000',
    'body_001',
    'body_upper_000',
    'face_000',
    'face_001',
)


class GNMUtilsIdentityRegionsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='skeletal_and_prefix_sharing',
          component_names=(
              'skel_neck',
              'skel_spine_1',
              'skel_left_arm',
              'skel_right_hand_thumb_1',
              'body_000',
              'body_upper_000',
              'face_000',
          ),
          expected_regions=['skel', 'body', 'body_upper', 'face'],
      ),
      dict(
          testcase_name='interleaved_preserves_first_appearance',
          component_names=(
              'body_000',
              'skel_left_arm',
              'face_000',
              'skel_right_leg',
              'body_001',
          ),
          expected_regions=['body', 'skel', 'face'],
      ),
      dict(
          testcase_name='empty',
          component_names=(),
          expected_regions=[],
      ),
  )
  def test_region_names_from_components_names_returns_ordered_unique_regions(
      self,
      component_names: Sequence[str],
      expected_regions: Sequence[str],
  ):
    self.assertEqual(
        gnm_utils.region_names_from_components_names(component_names),
        expected_regions,
    )

  def test_skeletal_identity_regions_have_ordered_disjoint_indices_and_dims(
      self,
  ):
    gnm = _make_placeholder_with_names(identity_names=_SKELETAL_IDENTITY_NAMES)

    expected_order = ['skel', 'body', 'body_upper', 'face']
    self.assertEqual(gnm_utils.identity_region_names(gnm), expected_order)

    region_indices = gnm_utils.identity_regions_indices(gnm)
    self.assertEqual(list(region_indices.keys()), expected_order)
    expected_indices = {
        'skel': np.array([0, 1, 2, 3], dtype=np.int32),
        'body': np.array([4, 5], dtype=np.int32),
        'body_upper': np.array([6], dtype=np.int32),
        'face': np.array([7, 8], dtype=np.int32),
    }
    for region_name, expected in expected_indices.items():
      np.testing.assert_array_equal(region_indices[region_name], expected)
      self.assertEqual(region_indices[region_name].dtype, np.int32)

    all_indices = np.concatenate(list(region_indices.values()))
    self.assertLen(all_indices, gnm.identity_dim)
    np.testing.assert_array_equal(
        np.sort(all_indices), np.arange(gnm.identity_dim, dtype=np.int32)
    )

    region_dims = gnm_utils.identity_regions_dims(gnm)
    self.assertEqual(
        region_dims,
        {'skel': 4, 'body': 2, 'body_upper': 1, 'face': 2},
    )
    self.assertEqual(sum(region_dims.values()), gnm.identity_dim)

  @parameterized.named_parameters(
      dict(testcase_name='unbatched', batch_shape=()),
      dict(testcase_name='batch_1d', batch_shape=(3,)),
      dict(testcase_name='batch_2d', batch_shape=(2, 3)),
  )
  def test_skeletal_identity_split_recombines_to_original_parameters(
      self, batch_shape: tuple[int, ...]
  ):
    gnm = _make_placeholder_with_names(identity_names=_SKELETAL_IDENTITY_NAMES)
    total_elements = math.prod(batch_shape) * gnm.identity_dim
    identity = np.arange(total_elements, dtype=np.float32).reshape(
        *batch_shape, gnm.identity_dim
    )

    regions = gnm_utils.identity_to_regions(identity, gnm)
    self.assertEqual(
        list(regions.keys()), ['skel', 'body', 'body_upper', 'face']
    )
    np.testing.assert_array_equal(regions['skel'], identity[..., :4])
    np.testing.assert_array_equal(regions['body'], identity[..., 4:6])
    np.testing.assert_array_equal(regions['body_upper'], identity[..., 6:7])
    np.testing.assert_array_equal(regions['face'], identity[..., 7:9])

    recombined = gnm_utils.regions_to_identity(regions, gnm)
    np.testing.assert_array_equal(recombined, identity)

  @parameterized.named_parameters(
      dict(testcase_name='unbatched', batch_shape=()),
      dict(testcase_name='batch_1d', batch_shape=(3,)),
      dict(testcase_name='batch_2d', batch_shape=(2, 3)),
  )
  def test_skeletal_identity_sum_of_single_regions_matches_original(
      self, batch_shape: tuple[int, ...]
  ):
    gnm = _make_placeholder_with_names(identity_names=_SKELETAL_IDENTITY_NAMES)
    total_elements = math.prod(batch_shape) * gnm.identity_dim
    identity = np.arange(total_elements, dtype=np.float32).reshape(
        *batch_shape, gnm.identity_dim
    )

    regions = gnm_utils.identity_to_regions(identity, gnm)
    single_region_identities = [
        gnm_utils.regions_to_identity({region_name: region_coefficients}, gnm)
        for region_name, region_coefficients in regions.items()
    ]
    reconstructed = np.sum(single_region_identities, axis=0)
    np.testing.assert_array_equal(reconstructed, identity)

  def test_skeletal_region_identity_components_match_basis_slices(self):
    gnm = _make_placeholder_with_names(identity_names=_SKELETAL_IDENTITY_NAMES)
    components = gnm_utils.region_identity_components(gnm)

    self.assertEqual(
        list(components.keys()), ['skel', 'body', 'body_upper', 'face']
    )
    np.testing.assert_array_equal(
        components['skel'], gnm.vertex_identity_basis[:4]
    )
    np.testing.assert_array_equal(
        components['body'], gnm.vertex_identity_basis[4:6]
    )
    np.testing.assert_array_equal(
        components['body_upper'], gnm.vertex_identity_basis[6:7]
    )
    np.testing.assert_array_equal(
        components['face'], gnm.vertex_identity_basis[7:9]
    )

  def test_expression_regions_do_not_prefix_match(self):
    gnm = _make_placeholder_with_names(
        expression_names=(
            'jaw_drop',
            'jaw_sideways_l',
            'jaw_sideways_r',
            'jaw_thrust',
        )
    )

    self.assertEqual(
        gnm_utils.expression_region_names(gnm), ['jaw', 'jaw_sideways']
    )
    region_indices = gnm_utils.expression_regions_indices(gnm)
    np.testing.assert_array_equal(
        region_indices['jaw'], np.array([0, 3], dtype=np.int32)
    )
    np.testing.assert_array_equal(
        region_indices['jaw_sideways'], np.array([1, 2], dtype=np.int32)
    )

    expression = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    regions = gnm_utils.expression_to_regions(expression, gnm)
    np.testing.assert_array_equal(
        regions['jaw'], np.array([1.0, 4.0], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        regions['jaw_sideways'], np.array([2.0, 3.0], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        gnm_utils.regions_to_expression(regions, gnm), expression
    )


if __name__ == '__main__':
  absltest.main(testLoader=gnm_test_utils.ModelOrderedTestLoader())
