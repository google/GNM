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

"""Unit tests for expression_mapper_metadata."""

import json
import types
from typing import Any, cast

from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
from gnm import gnm_specs
from gnm.shape import gnm_shape_specs
from gnm.shape.conversion.openxr.pca_to_openxr import expression_mapper_metadata


def _valid_metadata_dict(
    *,
    gnm_shape_version: str = 'V4_0',
    gnm_shape_variant: str = 'HEAD',
    input_dimension: int = 4,
    output_dimension: int = 2,
) -> dict[str, Any]:
  return {
      'gnm_shape_version': gnm_shape_version,
      'gnm_shape_variant': gnm_shape_variant,
      'input_dimension': input_dimension,
      'output_dimension': output_dimension,
      'input_expression_names': [f'in_{i}' for i in range(input_dimension)],
      'output_expression_names': [f'out_{i}' for i in range(output_dimension)],
  }


class ExpressionMapperMetadataTest(parameterized.TestCase):

  def test_from_json_dict_and_validate_against_succeeds(self):
    metadata = (
        expression_mapper_metadata.ExpressionMapperMetadata.from_json_dict(
            _valid_metadata_dict()
        )
    )
    self.assertEqual(
        metadata.gnm_shape_version, gnm_shape_specs.GNMShapeVersion.V4_0
    )
    self.assertEqual(
        metadata.gnm_shape_variant, gnm_shape_specs.GNMShapeVariant.HEAD
    )
    self.assertEqual(metadata.input_dimension, 4)
    self.assertEqual(metadata.output_dimension, 2)
    self.assertEqual(
        metadata.input_expression_names, ('in_0', 'in_1', 'in_2', 'in_3')
    )
    self.assertEqual(metadata.output_expression_names, ('out_0', 'out_1'))

    metadata.validate_against(
        gnm_version=gnm_specs.GNMMajorVersion.V4,
        input_dimension=4,
        output_dimension=2,
    )

  def test_from_json_file_reads_valid_json(self):
    metadata_file = epath.Path(
        self.create_tempfile(
            'metadata.json',
            content=json.dumps(_valid_metadata_dict()),
        ).full_path
    )
    metadata = (
        expression_mapper_metadata.ExpressionMapperMetadata.from_json_file(
            metadata_file
        )
    )
    self.assertEqual(
        metadata.gnm_shape_version, gnm_shape_specs.GNMShapeVersion.V4_0
    )
    self.assertEqual(metadata.input_dimension, 4)

  def test_from_json_file_raises_on_invalid_json(self):
    metadata_file = epath.Path(
        self.create_tempfile('metadata.json', content='{not-json').full_path
    )
    with self.assertRaisesRegex(ValueError, 'Invalid JSON'):
      expression_mapper_metadata.ExpressionMapperMetadata.from_json_file(
          metadata_file
      )

  def test_from_json_dict_rejects_non_mapping(self):
    with self.assertRaisesRegex(ValueError, 'must be a JSON object'):
      expression_mapper_metadata.ExpressionMapperMetadata.from_json_dict(
          cast(Any, ['not', 'a', 'dict'])
      )

  @parameterized.named_parameters(
      dict(testcase_name='missing_version', missing_key='gnm_shape_version'),
      dict(testcase_name='missing_variant', missing_key='gnm_shape_variant'),
      dict(testcase_name='missing_input_dim', missing_key='input_dimension'),
      dict(testcase_name='missing_output_dim', missing_key='output_dimension'),
      dict(
          testcase_name='missing_input_names',
          missing_key='input_expression_names',
      ),
      dict(
          testcase_name='missing_output_names',
          missing_key='output_expression_names',
      ),
  )
  def test_from_json_dict_rejects_missing_required_keys(
      self, missing_key: str
  ):
    payload = _valid_metadata_dict()
    del payload[missing_key]
    with self.assertRaisesRegex(ValueError, missing_key):
      expression_mapper_metadata.ExpressionMapperMetadata.from_json_dict(
          payload
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='unknown_version',
          field='gnm_shape_version',
          value='UNKNOWN_VERSION',
          error_regex='valid GNMShapeVersion name',
      ),
      dict(
          testcase_name='non_string_version',
          field='gnm_shape_version',
          value=3,
          error_regex='valid GNMShapeVersion name',
      ),
      dict(
          testcase_name='empty_variant',
          field='gnm_shape_variant',
          value='',
          error_regex='valid GNMShapeVariant name',
      ),
      dict(
          testcase_name='unknown_variant',
          field='gnm_shape_variant',
          value='UNKNOWN_VARIANT',
          error_regex='valid GNMShapeVariant name',
      ),
      dict(
          testcase_name='zero_input_dimension',
          field='input_dimension',
          value=0,
          error_regex='input_dimension.*positive integer',
      ),
      dict(
          testcase_name='bool_input_dimension',
          field='input_dimension',
          value=True,
          error_regex='input_dimension.*positive integer',
      ),
      dict(
          testcase_name='negative_output_dimension',
          field='output_dimension',
          value=-2,
          error_regex='output_dimension.*positive integer',
      ),
      dict(
          testcase_name='string_input_names',
          field='input_expression_names',
          value='abcd',
          error_regex='input_expression_names.*sequence of strings',
      ),
      dict(
          testcase_name='empty_entry_in_output_names',
          field='output_expression_names',
          value=['out_0', ''],
          error_regex='output_expression_names.*non-empty string',
      ),
      dict(
          testcase_name='input_names_length_mismatch',
          field='input_expression_names',
          value=['in_0', 'in_1'],
          error_regex='input_expression_names.*length 2.*expected dimension 4',
      ),
      dict(
          testcase_name='output_names_length_mismatch',
          field='output_expression_names',
          value=['out_0'],
          error_regex='output_expression_names.*length 1.*expected dimension 2',
      ),
  )
  def test_from_json_dict_rejects_invalid_fields(
      self,
      field: str,
      value: Any,
      error_regex: str,
  ):
    payload = _valid_metadata_dict()
    payload[field] = value
    with self.assertRaisesRegex(ValueError, error_regex):
      expression_mapper_metadata.ExpressionMapperMetadata.from_json_dict(
          payload
      )

  def test_validate_against_rejects_major_version_mismatch(self):
    metadata = (
        expression_mapper_metadata.ExpressionMapperMetadata.from_json_dict(
            _valid_metadata_dict()
        )
    )
    mismatched_version = cast(
        gnm_specs.GNMMajorVersion,
        types.SimpleNamespace(name='V99', value='99'),
    )
    with self.assertRaisesRegex(ValueError, 'incompatible with requested GNM'):
      metadata.validate_against(
          gnm_version=mismatched_version,
          input_dimension=4,
          output_dimension=2,
      )

  def test_validate_against_rejects_non_head_variant(self):
    non_head_variant = cast(
        gnm_shape_specs.GNMShapeVariant,
        types.SimpleNamespace(name='OTHER', value='other'),
    )
    metadata = expression_mapper_metadata.ExpressionMapperMetadata(
        gnm_shape_version=gnm_shape_specs.GNMShapeVersion.V4_0,
        gnm_shape_variant=non_head_variant,
        input_dimension=4,
        output_dimension=2,
        input_expression_names=('in_0', 'in_1', 'in_2', 'in_3'),
        output_expression_names=('out_0', 'out_1'),
    )
    with self.assertRaisesRegex(
        ValueError, "Expected metadata gnm_shape_variant 'HEAD'"
    ):
      metadata.validate_against(
          gnm_version=gnm_specs.GNMMajorVersion.V4,
          input_dimension=4,
          output_dimension=2,
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='input_dimension_mismatch',
          input_dimension=8,
          output_dimension=2,
          error_regex='input_dimension',
      ),
      dict(
          testcase_name='output_dimension_mismatch',
          input_dimension=4,
          output_dimension=5,
          error_regex='output_dimension',
      ),
  )
  def test_validate_against_rejects_dimension_mismatch(
      self,
      input_dimension: int,
      output_dimension: int,
      error_regex: str,
  ):
    metadata = (
        expression_mapper_metadata.ExpressionMapperMetadata.from_json_dict(
            _valid_metadata_dict()
        )
    )
    with self.assertRaisesRegex(ValueError, error_regex):
      metadata.validate_against(
          gnm_version=gnm_specs.GNMMajorVersion.V4,
          input_dimension=input_dimension,
          output_dimension=output_dimension,
      )


if __name__ == '__main__':
  absltest.main()
