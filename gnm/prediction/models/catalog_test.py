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

import typing

from absl.testing import absltest
from absl.testing import parameterized
from gnm import gnm_specs
from gnm.prediction.models import catalog
from gnm.prediction.models import test_versions
from gnm.shape import gnm_shape_specs

_UNREGISTERED_VARIANT = typing.cast(
    gnm_shape_specs.GNMShapeVariant, 'unregistered'
)


class CatalogTest(parameterized.TestCase):

  @parameterized.named_parameters(
      (
          'vit_large',
          catalog.LandmarkModelPreset.VIT_LARGE,
          catalog.ModelFormat.TFLITE,
          'google/glr-v4',
          'v4_0/tflite/glr_head_large',
          ('metadata.json', 'model.tflite'),
      ),
      (
          'edge_xxs',
          catalog.LandmarkModelPreset.EDGE_XXS,
          catalog.ModelFormat.TFLITE,
          'google/glr-v4',
          'v4_0/tflite/glr_head_small',
          ('metadata.json', 'model.tflite'),
      ),
  )
  def test_get_landmark_model_spec(
      self,
      preset: catalog.LandmarkModelPreset,
      expected_format: catalog.ModelFormat,
      expected_repo_id: str,
      expected_subdir: str,
      expected_files: tuple[str, ...],
  ):
    spec = catalog.get_landmark_model_spec(
        gnm_specs.GNMMajorVersion.V4,
        gnm_shape_specs.GNMShapeVariant.HEAD,
        preset,
    )
    self.assertEqual(spec.task, catalog.PredictionTask.LANDMARKS)
    self.assertEqual(spec.version, gnm_specs.GNMMajorVersion.V4)
    self.assertEqual(spec.minor_version, 0)
    self.assertEqual(spec.variant, gnm_shape_specs.GNMShapeVariant.HEAD)
    self.assertEqual(spec.preset_name, preset.value)
    self.assertEqual(spec.model_format, expected_format)
    self.assertEqual(spec.default_signature, 'serving_default')
    self.assertIsInstance(spec.remote_spec, catalog.HuggingFaceHttpSpec)
    self.assertIsInstance(spec.remote_spec, catalog.HuggingFaceRepoSpec)
    self.assertNotIsInstance(spec.remote_spec, catalog.HuggingFaceSpec)
    assert isinstance(spec.remote_spec, catalog.HuggingFaceHttpSpec)
    self.assertEqual(spec.remote_spec.repo_id, expected_repo_id)
    self.assertEqual(spec.remote_spec.subdir, expected_subdir)
    self.assertEqual(spec.remote_spec.files, expected_files)

  @parameterized.named_parameters(
      (
          'vit_large',
          catalog.LandmarkModelPreset.VIT_LARGE,
          'google/glr-v4/tfLite/glr_head_large_v4_0',
          'v4_0/landmarks/head/vit_large',
      ),
      (
          'edge_xxs',
          catalog.LandmarkModelPreset.EDGE_XXS,
          'google/glr-v4/tfLite/glr_head_small_v4_0',
          'v4_0/landmarks/head/edge_xxs',
      ),
  )
  def test_get_landmark_model_spec_kaggle(
      self,
      preset: catalog.LandmarkModelPreset,
      expected_handle: str,
      expected_cache_subdir: str,
  ):
    spec = catalog.get_landmark_model_spec(
        gnm_specs.GNMMajorVersion.V4,
        gnm_shape_specs.GNMShapeVariant.HEAD,
        preset,
        source=gnm_shape_specs.GNMRemoteSource.KAGGLE,
    )
    self.assertIsInstance(spec.remote_spec, catalog.KaggleSpec)
    assert isinstance(spec.remote_spec, catalog.KaggleSpec)
    self.assertEqual(spec.remote_spec.handle, expected_handle)
    self.assertEqual(spec.remote_spec.files, ('metadata.json', 'model.tflite'))
    self.assertEqual(spec.cache_subdir, expected_cache_subdir)

  @parameterized.named_parameters(
      (
          'vit_large',
          catalog.GMRModelPreset.VIT_LARGE,
          'google/gmr-v4',
          'v4_0/tflite/gmr_head',
      ),
  )
  def test_get_gmr_model_spec(
      self,
      preset: catalog.GMRModelPreset,
      expected_repo_id: str,
      expected_subdir: str,
  ):
    spec = catalog.get_gmr_model_spec(
        test_versions.GMR_MAJOR_VERSION,
        gnm_shape_specs.GNMShapeVariant.HEAD,
        preset,
    )
    self.assertEqual(spec.task, catalog.PredictionTask.GMR)
    self.assertEqual(spec.version, test_versions.GMR_MAJOR_VERSION)
    self.assertEqual(spec.minor_version, 0)
    self.assertEqual(spec.variant, gnm_shape_specs.GNMShapeVariant.HEAD)
    self.assertEqual(spec.preset_name, preset.value)
    self.assertEqual(spec.model_format, catalog.ModelFormat.TFLITE)
    self.assertEqual(spec.default_signature, 'inference')
    self.assertIsInstance(spec.remote_spec, catalog.HuggingFaceHttpSpec)
    assert isinstance(spec.remote_spec, catalog.HuggingFaceHttpSpec)
    self.assertEqual(spec.remote_spec.repo_id, expected_repo_id)
    self.assertEqual(spec.remote_spec.subdir, expected_subdir)
    self.assertEqual(spec.remote_spec.files, ('metadata.json', 'model.tflite'))

  def test_get_gmr_model_spec_kaggle(self):
    spec = catalog.get_gmr_model_spec(
        test_versions.GMR_MAJOR_VERSION,
        gnm_shape_specs.GNMShapeVariant.HEAD,
        catalog.GMRModelPreset.VIT_LARGE,
        source=gnm_shape_specs.GNMRemoteSource.KAGGLE,
    )
    self.assertIsInstance(spec.remote_spec, catalog.KaggleSpec)
    assert isinstance(spec.remote_spec, catalog.KaggleSpec)
    self.assertEqual(
        spec.remote_spec.handle, 'google/gmr-v4/tfLite/gmr_head_v4_0'
    )
    self.assertEqual(spec.remote_spec.files, ('metadata.json', 'model.tflite'))
    self.assertEqual(spec.cache_subdir, 'v4_0/gmr/head/vit_large')

  @parameterized.named_parameters(
      ('http', gnm_shape_specs.GNMRemoteSource.HTTP),
      ('huggingface', gnm_shape_specs.GNMRemoteSource.HUGGING_FACE),
      ('kaggle', gnm_shape_specs.GNMRemoteSource.KAGGLE),
  )
  def test_every_released_file_has_sha256(
      self, source: gnm_shape_specs.GNMRemoteSource
  ):
    for spec in (
        *catalog.list_landmark_model_specs(source=source),
        *catalog.list_gmr_model_specs(source=source),
    ):
      with self.subTest(spec.cache_subdir):
        assert isinstance(spec.remote_spec, catalog.OSSRemoteSpec)
        self.assertSameElements(
            spec.remote_spec.sha256_by_file, spec.remote_spec.files
        )
        for digest in spec.remote_spec.sha256_by_file.values():
          self.assertRegex(digest, r'^[0-9a-f]{64}$')

  @parameterized.named_parameters(
      ('http', gnm_shape_specs.GNMRemoteSource.HTTP),
      ('huggingface', gnm_shape_specs.GNMRemoteSource.HUGGING_FACE),
  )
  def test_huggingface_specs_pin_commit_revision(
      self, source: gnm_shape_specs.GNMRemoteSource
  ):
    for spec in (
        *catalog.list_landmark_model_specs(source=source),
        *catalog.list_gmr_model_specs(source=source),
    ):
      with self.subTest(spec.cache_subdir):
        assert isinstance(spec.remote_spec, catalog.HuggingFaceRepoSpec)
        self.assertRegex(spec.remote_spec.revision, r'^[0-9a-f]{40}$')

  def test_get_landmark_model_spec_unregistered_raises(self):
    with self.assertRaises(ValueError):
      catalog.get_landmark_model_spec(
          gnm_specs.GNMMajorVersion.V4,
          _UNREGISTERED_VARIANT,
      )

  def test_get_gmr_model_spec_unregistered_raises(self):
    with self.assertRaises(ValueError):
      catalog.get_gmr_model_spec(
          test_versions.GMR_MAJOR_VERSION,
          _UNREGISTERED_VARIANT,
      )

  def test_list_landmark_model_specs(self):
    all_specs = catalog.list_landmark_model_specs()
    self.assertLen(all_specs, 2)

    kaggle_specs = catalog.list_landmark_model_specs(
        source=gnm_shape_specs.GNMRemoteSource.KAGGLE
    )
    self.assertLen(kaggle_specs, 2)
    for spec in kaggle_specs:
      self.assertIsInstance(spec.remote_spec, catalog.KaggleSpec)

    filtered_version = catalog.list_landmark_model_specs(
        version=gnm_specs.GNMMajorVersion.V4
    )
    self.assertLen(filtered_version, 2)

    filtered_variant = catalog.list_landmark_model_specs(
        variant=gnm_shape_specs.GNMShapeVariant.HEAD
    )
    self.assertLen(filtered_variant, 2)

    empty_specs = catalog.list_landmark_model_specs(
        variant=_UNREGISTERED_VARIANT
    )
    self.assertEmpty(empty_specs)

  def test_list_gmr_model_specs(self):
    all_specs = catalog.list_gmr_model_specs()
    self.assertLen(all_specs, 1)

    kaggle_specs = catalog.list_gmr_model_specs(
        source=gnm_shape_specs.GNMRemoteSource.KAGGLE
    )
    self.assertLen(kaggle_specs, 1)
    self.assertIsInstance(kaggle_specs[0].remote_spec, catalog.KaggleSpec)

    filtered_version = catalog.list_gmr_model_specs(
        version=test_versions.GMR_MAJOR_VERSION
    )
    self.assertLen(filtered_version, 1)

    filtered_variant = catalog.list_gmr_model_specs(
        variant=gnm_shape_specs.GNMShapeVariant.HEAD
    )
    self.assertLen(filtered_variant, 1)

    empty_specs = catalog.list_gmr_model_specs(variant=_UNREGISTERED_VARIANT)
    self.assertEmpty(empty_specs)

  def test_catalog_entries_remote_paths_match_minor_version(self):
    sources = (
        gnm_shape_specs.GNMRemoteSource.HTTP,
        gnm_shape_specs.GNMRemoteSource.HUGGING_FACE,
        gnm_shape_specs.GNMRemoteSource.KAGGLE,
    )
    for source in sources:
      specs = (
          *catalog.list_landmark_model_specs(source=source),
          *catalog.list_gmr_model_specs(source=source),
      )
      self.assertNotEmpty(specs)
      for spec in specs:
        version_tag = f'v{spec.version}_{spec.minor_version}'
        self.assertTrue(
            spec.cache_subdir.startswith(f'{version_tag}/'),
            msg=f'{spec.cache_subdir!r} must start with {version_tag!r}/',
        )
        if isinstance(spec.remote_spec, catalog.HuggingFaceRepoSpec):
          self.assertTrue(
              spec.remote_spec.subdir.startswith(f'{version_tag}/'),
              msg=(
                  f'{spec.remote_spec.subdir!r} must start with'
                  f' {version_tag!r}/'
              ),
          )
        elif isinstance(spec.remote_spec, catalog.KaggleSpec):
          self.assertTrue(
              spec.remote_spec.handle.endswith(f'_{version_tag}'),
              msg=f'{spec.remote_spec.handle!r} must end with _{version_tag!r}',
          )

  @parameterized.named_parameters(
      ('negative', -1),
      ('boolean_false', False),
      ('boolean_true', True),
  )
  def test_model_artifact_spec_rejects_invalid_minor_version(
      self,
      invalid_minor_version: int,
  ):
    with self.assertRaisesRegex(ValueError, 'minor_version'):
      catalog.ModelArtifactSpec(
          task=catalog.PredictionTask.GMR,
          version=test_versions.GMR_MAJOR_VERSION,
          minor_version=invalid_minor_version,
          variant=gnm_shape_specs.GNMShapeVariant.HEAD,
          preset_name=catalog.GMRModelPreset.VIT_LARGE.value,
          model_format=catalog.ModelFormat.TFLITE,
          default_signature='inference_with_camera_to_image',
          remote_spec=catalog.KaggleSpec(
              handle='google/gmr-v4/tfLite/gmr_head_v4_0',
              files=('metadata.json', 'model.tflite'),
          ),
      )


if __name__ == '__main__':
  absltest.main()
