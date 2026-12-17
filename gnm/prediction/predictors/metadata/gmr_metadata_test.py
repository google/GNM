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

from collections.abc import Mapping
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
from gnm.prediction.models import test_versions
from gnm.prediction.predictors.metadata import gmr_metadata
from gnm.shape import gnm_shape_specs


class GMRMetadataTest(parameterized.TestCase):

  def test_gnm_major_version_maps_shape_version_to_major_version(self) -> None:
    metadata = gmr_metadata.GMRMetadata(
        image_key='color_image',
        rotation_representation=gmr_metadata.RotationRepresentation.ROTMATS,
        gnm_shape_version=test_versions.GMR_SHAPE_VERSION,
        gnm_shape_variant=gnm_shape_specs.GNMShapeVariant.HEAD,
    )

    self.assertEqual(
        metadata.gnm_major_version, test_versions.GMR_MAJOR_VERSION
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='missing_all',
          kwargs={},
          expected_error_regex=(
              'gnm_shape_version.*gnm_shape_variant.*image_key'
          ),
      ),
      dict(
          testcase_name='missing_variant',
          kwargs={
              'image_key': 'color_image',
              'gnm_shape_version': test_versions.GMR_SHAPE_VERSION,
          },
          expected_error_regex='gnm_shape_variant',
      ),
      dict(
          testcase_name='missing_version',
          kwargs={
              'image_key': 'color_image',
              'gnm_shape_variant': gnm_shape_specs.GNMShapeVariant.HEAD,
          },
          expected_error_regex='gnm_shape_version',
      ),
      dict(
          testcase_name='missing_image_key',
          kwargs={
              'gnm_shape_version': test_versions.GMR_SHAPE_VERSION,
              'gnm_shape_variant': gnm_shape_specs.GNMShapeVariant.HEAD,
          },
          expected_error_regex='image_key',
      ),
  )
  def test_init_requires_shape_specs_and_image_key(
      self,
      kwargs: Mapping[str, Any],
      expected_error_regex: str,
  ) -> None:
    with self.assertRaisesRegex(TypeError, expected_error_regex):
      gmr_metadata.GMRMetadata(**kwargs)

  @parameterized.named_parameters(
      dict(
          testcase_name='omitted_keys_use_defaults',
          kwargs={},
          expected_identity_key='identity',
          expected_rotations_key='rotations',
          expected_translation_key='translation',
          expected_expression_key='expression',
      ),
      dict(
          testcase_name='explicit_empty_strings_preserved',
          kwargs={
              'identity_key': '',
              'rotations_key': '',
              'translation_key': '',
              'expression_key': '',
          },
          expected_identity_key='',
          expected_rotations_key='',
          expected_translation_key='',
          expected_expression_key='',
      ),
      dict(
          testcase_name='custom_keys_preserved',
          kwargs={
              'identity_key': 'gmr.identity',
              'rotations_key': 'gmr.rotations',
              'translation_key': 'gmr.translation',
              'expression_key': 'gmr.expression',
          },
          expected_identity_key='gmr.identity',
          expected_rotations_key='gmr.rotations',
          expected_translation_key='gmr.translation',
          expected_expression_key='gmr.expression',
      ),
  )
  def test_tensor_key_fields_default_and_preserve_overrides(
      self,
      kwargs: Mapping[str, str],
      expected_identity_key: str,
      expected_rotations_key: str,
      expected_translation_key: str,
      expected_expression_key: str,
  ) -> None:
    metadata = gmr_metadata.GMRMetadata(
        image_key='color_image',
        rotation_representation=gmr_metadata.RotationRepresentation.ROTMATS,
        gnm_shape_version=test_versions.GMR_SHAPE_VERSION,
        gnm_shape_variant=gnm_shape_specs.GNMShapeVariant.HEAD,
        **kwargs,
    )

    self.assertEqual(metadata.identity_key, expected_identity_key)
    self.assertEqual(metadata.rotations_key, expected_rotations_key)
    self.assertEqual(metadata.translation_key, expected_translation_key)
    self.assertEqual(metadata.expression_key, expected_expression_key)


if __name__ == '__main__':
  absltest.main()
