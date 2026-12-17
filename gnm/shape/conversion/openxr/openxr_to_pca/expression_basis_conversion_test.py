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

"""Unit tests for expression_basis_conversion."""

from absl.testing import absltest
from absl.testing import parameterized
from gnm.shape import gnm_numpy
from gnm.shape import gnm_shape_specs
from gnm.shape import gnm_test_utils
from gnm.shape.conversion.openxr.openxr_to_pca import expression_basis_conversion
from gnm.shape.data.versions import gnm_test_catalog
import numpy as np

_MAINTAINED_VERSION_TEST_CASES = [
    (version_key, version_key)
    for version_key in gnm_test_catalog.MAINTAINED_MAJOR_VERSIONS
]


def _default_head_groups(gnm: gnm_numpy.GNM) -> tuple[str, ...]:
  """Returns the expected default head vertex groups for `gnm`."""
  if 'head' in gnm.vertex_group_names:
    return ('head', '-upper_teeth_and_gums')
  return ('skin', 'lower_teeth_and_gums', 'tongue', '-upper_teeth_and_gums')


class ExpressionBasisConversionTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('tall_source_bigger', 100, 30, 20),
      ('tall_target_bigger', 100, 20, 30),
      ('wide_source_bigger', 100, 300, 200),
      ('wide_target_bigger', 100, 200, 300),
  )
  def test_conversion_matrix_has_correct_shape(
      self, dimension: int, n_source_components: int, n_target_components: int
  ):
    """Tests that the conversion matrix has the correct shape."""
    random_generator = np.random.default_rng(0)
    source = random_generator.uniform(
        -1.0, 1.0, (dimension, n_source_components)
    )
    target = random_generator.uniform(
        -1.0, 1.0, (dimension, n_target_components)
    )

    matrix = expression_basis_conversion.conversion_matrix(
        source, target, lambda_=1e-4
    )

    self.assertEqual(matrix.shape, (n_target_components, n_source_components))

  def test_conversion_matrix_recovers_exact_solution(self):
    """Tests that an unregularized conversion recovers a linear mapping."""
    random_generator = np.random.default_rng(1)
    target = random_generator.normal(size=(100, 10))
    expected = random_generator.normal(size=(10, 20))
    source = target @ expected

    matrix = expression_basis_conversion.conversion_matrix(source, target)

    np.testing.assert_allclose(matrix, expected, atol=1e-6)

  @parameterized.named_parameters(_MAINTAINED_VERSION_TEST_CASES)
  def test_get_masked_expression_basis_has_correct_shape(
      self, version_key: str
  ):
    """Tests the masked basis shape for explicit and default vertex groups."""
    gnm = gnm_test_utils.load_gnm(
        gnm_numpy.GNM, version_key, gnm_shape_specs.GNMShapeVariant.HEAD
    )
    expected_n_components = gnm.expression_basis.shape[0]

    skin_basis = expression_basis_conversion.get_masked_expression_basis(
        gnm=gnm, groups=('skin',)
    )
    n_skin_verts = gnm.vertex_group_indices('skin').shape[0]
    self.assertEqual(
        skin_basis.shape, (3 * n_skin_verts, expected_n_components)
    )

    default_basis = expression_basis_conversion.get_masked_expression_basis(
        gnm=gnm
    )
    n_head_verts = gnm.vertex_group_indices(*_default_head_groups(gnm)).shape[0]
    self.assertEqual(
        default_basis.shape, (3 * n_head_verts, expected_n_components)
    )


if __name__ == '__main__':
  absltest.main()
