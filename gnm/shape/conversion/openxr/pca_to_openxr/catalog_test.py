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

"""Unit tests for OpenXR expression mapper catalog."""

from absl.testing import absltest
from gnm import gnm_specs
from gnm.shape.conversion.openxr.pca_to_openxr import catalog
from gnm.shape.conversion.openxr.pca_to_openxr import expression_mapper_metadata


class CatalogTest(absltest.TestCase):

  def test_get_v4_spec_returns_v4_artifact_paths(self):
    spec = catalog.get_openxr_expression_mapper_spec(
        gnm_specs.GNMMajorVersion.V4
    )
    self.assertEqual(spec.version, gnm_specs.GNMMajorVersion.V4)
    self.assertEqual(spec.hf_repo_id, 'google/gnm-expression-mapper-v4')
    self.assertEqual(spec.remote_subdir, 'v4_0/tflite/gnm_head_pca_to_openxr')
    self.assertEqual(
        spec.kaggle_handle,
        'google/gnm-expression-mapper-v4/tfLite/gnm_head_pca_to_openxr_v4_0',
    )
    self.assertEqual(catalog.MAPPER_TFLITE_FILENAME, 'model.tflite')
    self.assertEqual(
        spec.remote_files,
        (
            expression_mapper_metadata.METADATA_FILENAME,
            catalog.MAPPER_TFLITE_FILENAME,
        ),
    )
    self.assertRegex(spec.hf_revision, r'^[0-9a-f]{40}$')
    self.assertSameElements(spec.sha256_by_file, spec.remote_files)
    for digest in spec.sha256_by_file.values():
      self.assertRegex(digest, r'^[0-9a-f]{64}$')

  def test_list_specs_contains_v4(self):
    specs = catalog.list_openxr_expression_mapper_specs()
    self.assertNotEmpty(specs)
    self.assertIn(
        gnm_specs.GNMMajorVersion.V4,
        [spec.version for spec in specs],
    )

  def test_unconfigured_version_raises_value_error(self):
    configured_versions = {
        spec.version for spec in catalog.list_openxr_expression_mapper_specs()
    }
    unconfigured = [
        version
        for version in gnm_specs.GNMMajorVersion
        if version not in configured_versions
    ]
    if not unconfigured:
      self.skipTest('All GNMMajorVersion values are configured.')
    with self.assertRaisesRegex(
        ValueError,
        'No OpenXR expression mapper release is configured',
    ):
      catalog.get_openxr_expression_mapper_spec(unconfigured[0])


if __name__ == '__main__':
  absltest.main()
