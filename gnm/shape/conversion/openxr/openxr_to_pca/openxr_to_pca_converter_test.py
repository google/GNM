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

"""Unit tests for openxr_to_pca_converter."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from gnm.shape import gnm_numpy
from gnm.shape import gnm_shape_specs
from gnm.shape import gnm_test_utils
from gnm.shape.conversion.openxr.openxr_to_pca import openxr_to_pca_converter
from gnm.shape.data.versions import gnm_test_catalog
import numpy as np

_MAINTAINED_VERSION_TEST_CASES = [
    (version_key, version_key)
    for version_key in gnm_test_catalog.MAINTAINED_MAJOR_VERSIONS
]


def _random_expressions(
    random_generator: np.random.Generator,
    batch_size: int,
    dimension: int,
    limit: float = 0.1,
) -> np.ndarray:
  """Generates random expression parameters."""
  return random_generator.uniform(
      -limit, limit, (batch_size, dimension)
  ).astype(np.float32)


def _skin_vertices(gnm: gnm_numpy.GNM, expressions: np.ndarray) -> np.ndarray:
  """Returns skin vertices of the template shape posed with `expressions`."""
  skin_indices = gnm.vertex_group_indices('skin')
  return np.array([gnm(expression=e)[skin_indices] for e in expressions])


class OpenXRToPCAConverterTest(parameterized.TestCase):

  @parameterized.named_parameters(_MAINTAINED_VERSION_TEST_CASES)
  def test_same_basis_preserves_mesh(self, version_key: str):
    """Tests that solving into an identical basis preserves the mesh."""
    head_gnm = gnm_test_utils.load_gnm(
        gnm_numpy.GNM, version_key, gnm_shape_specs.GNMShapeVariant.HEAD
    )
    random_generator = np.random.default_rng(0)
    converter = openxr_to_pca_converter.OpenXRToPCAConverter(
        pca_gnm=head_gnm, openxr_gnm=head_gnm
    )
    coeffs = _random_expressions(random_generator, 3, head_gnm.expression_dim)

    converted = converter(coeffs)

    self.assertEqual(converted.shape, coeffs.shape)
    error = np.mean(
        np.linalg.norm(
            _skin_vertices(head_gnm, coeffs)
            - _skin_vertices(head_gnm, converted),
            axis=2,
        )
    )
    self.assertLess(error, 1e-3)

  @parameterized.named_parameters(_MAINTAINED_VERSION_TEST_CASES)
  def test_mismatched_versions_raises_value_error(self, version_key: str):
    head_gnm = gnm_test_utils.load_gnm(
        gnm_numpy.GNM, version_key, gnm_shape_specs.GNMShapeVariant.HEAD
    )
    other_version_gnm = mock.create_autospec(gnm_numpy.GNM, instance=True)
    other_version_gnm.body_part = gnm_shape_specs.GNMBodyPart.HEAD
    other_version_gnm.version = mock.create_autospec(
        gnm_shape_specs.GNMShapeVersion, instance=True
    )

    with self.assertRaisesRegex(ValueError, 'must have the same version'):
      openxr_to_pca_converter.OpenXRToPCAConverter(
          pca_gnm=head_gnm, openxr_gnm=other_version_gnm
      )

  def test_invalid_body_part_raises_value_error(self):
    """Tests that a GNM model with an unsupported body part is rejected."""
    head_gnm = mock.create_autospec(
        gnm_numpy.GNM,
        instance=True,
        body_part=gnm_shape_specs.GNMBodyPart.HEAD,
    )
    hand_gnm = mock.create_autospec(
        gnm_numpy.GNM,
        instance=True,
        body_part='hand',
    )

    with self.assertRaisesRegex(ValueError, 'pca_gnm body_part must be'):
      openxr_to_pca_converter.OpenXRToPCAConverter(
          pca_gnm=hand_gnm, openxr_gnm=head_gnm
      )
    with self.assertRaisesRegex(ValueError, 'openxr_gnm body_part must be'):
      openxr_to_pca_converter.OpenXRToPCAConverter(
          pca_gnm=head_gnm, openxr_gnm=hand_gnm
      )


if __name__ == '__main__':
  absltest.main()
