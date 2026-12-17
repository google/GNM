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

import dataclasses
from unittest import mock

from absl.testing import absltest
from etils import epath
from gnm import gnm_specs
from gnm.prediction.models import catalog
from gnm.prediction.models import model_loader
from gnm.prediction.models import test_versions
from gnm.prediction.predictors import factory_mixins
from gnm.prediction.predictors.backends import base as backends_base
from gnm.prediction.predictors.core import region_of_interest
from gnm.prediction.predictors.metadata import inference_metadata
from gnm.prediction.predictors.metadata import roi_info
from gnm.shape import gnm_shape_specs


@dataclasses.dataclass(frozen=True, kw_only=True)
class _PlaceholderLandmarkModel(factory_mixins.LandmarkModelFactoryMixin):
  """Placeholder model class for testing `LandmarkModelFactoryMixin`."""

  backend: backends_base.InferenceBackend
  metadata: inference_metadata.InferenceMetadata
  signature: str
  roi_framing_policy: region_of_interest.ROIFramingPolicy = (
      region_of_interest.ROIFramingPolicy.FIT_ASPECT_RATIO
  )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _PlaceholderGMRModel(factory_mixins.GMRModelFactoryMixin):
  """Placeholder model class for testing `GMRModelFactoryMixin`."""

  backend: backends_base.InferenceBackend
  metadata: inference_metadata.InferenceMetadata
  signature: str
  roi_framing_policy: region_of_interest.ROIFramingPolicy = (
      region_of_interest.ROIFramingPolicy.FIT_ASPECT_RATIO
  )


class FactoryMixinsTest(absltest.TestCase):

  def _make_loaded_checkpoint(self) -> model_loader.LoadedCheckpoint:
    return model_loader.LoadedCheckpoint(
        backend=mock.MagicMock(spec=backends_base.InferenceBackend),
        metadata=inference_metadata.InferenceMetadata(
            default_signature='serving_default',
            roi_info=roi_info.ROIInfo(),
        ),
        checkpoint_dir=epath.Path(self.create_tempdir().full_path),
    )

  def test_from_custom_dir_delegates_and_forwards_policy(self):
    loaded = self._make_loaded_checkpoint()
    mock_backend_cls = mock.MagicMock(spec=type[backends_base.InferenceBackend])
    with mock.patch.object(
        model_loader,
        'load_checkpoint_from_directory',
        return_value=loaded,
    ) as mock_load:
      model = _PlaceholderLandmarkModel.from_custom_dir(
          '/path/to/checkpoint',
          signature='custom_sig',
          roi_framing_policy=region_of_interest.ROIFramingPolicy.DIRECT_RESIZE,
          backend_cls=mock_backend_cls,
      )
      self.assertIs(model.backend, loaded.backend)
      self.assertEqual(model.signature, 'custom_sig')
      self.assertEqual(
          model.roi_framing_policy,
          region_of_interest.ROIFramingPolicy.DIRECT_RESIZE,
      )
      mock_load.assert_called_once_with(
          '/path/to/checkpoint',
          backend_cls=mock_backend_cls,
          accelerator=None,
          backend_options=None,
      )

  def test_from_custom_dir_forwards_accelerator_and_options(self):
    loaded = self._make_loaded_checkpoint()
    options = backends_base.BackendOptions(accelerator='gpu')
    with mock.patch.object(
        model_loader,
        'load_checkpoint_from_directory',
        return_value=loaded,
    ) as mock_load:
      _PlaceholderLandmarkModel.from_custom_dir(
          '/path/to/checkpoint',
          accelerator='gpu',
      )
      mock_load.assert_called_once_with(
          '/path/to/checkpoint',
          backend_cls=None,
          accelerator='gpu',
          backend_options=None,
      )
      mock_load.reset_mock()
      _PlaceholderLandmarkModel.from_custom_dir(
          '/path/to/checkpoint',
          backend_options=options,
      )
      mock_load.assert_called_once_with(
          '/path/to/checkpoint',
          backend_cls=None,
          accelerator=None,
          backend_options=options,
      )

  def test_from_custom_dir_rejects_gfs_user_argument(self):
    with self.assertRaises(TypeError):
      _PlaceholderLandmarkModel.from_custom_dir(
          '/path/to/checkpoint',
          gfs_user='test_user',  # pyrefly: ignore[unexpected-keyword]
      )

  def test_landmark_from_remote_uses_default_signature_and_forwards_args(self):
    loaded = self._make_loaded_checkpoint()
    cache_dir = self.create_tempdir().full_path
    spec = catalog.get_landmark_model_spec(
        gnm_specs.GNMMajorVersion.V4,
        gnm_shape_specs.GNMShapeVariant.HEAD,
        catalog.LandmarkModelPreset.EDGE_XXS,
    )
    options = backends_base.BackendOptions(accelerator='gpu')
    with mock.patch.object(
        model_loader,
        'load_landmark_checkpoint_from_remote',
        return_value=loaded,
    ) as mock_load:
      model = _PlaceholderLandmarkModel.from_remote(
          gnm_specs.GNMMajorVersion.V4,
          gnm_shape_specs.GNMShapeVariant.HEAD,
          catalog.LandmarkModelPreset.EDGE_XXS,
          gnm_shape_specs.GNMRemoteSource.HUGGING_FACE,
          roi_framing_policy=region_of_interest.ROIFramingPolicy.DIRECT_RESIZE,
          cache_dir=cache_dir,
          force_download=True,
          accelerator='gpu',
          backend_options=options,
      )
      self.assertIs(model.backend, loaded.backend)
      self.assertEqual(model.signature, spec.default_signature)
      self.assertEqual(
          model.roi_framing_policy,
          region_of_interest.ROIFramingPolicy.DIRECT_RESIZE,
      )
      mock_load.assert_called_once_with(
          gnm_specs.GNMMajorVersion.V4,
          gnm_shape_specs.GNMShapeVariant.HEAD,
          catalog.LandmarkModelPreset.EDGE_XXS,
          source=gnm_shape_specs.GNMRemoteSource.HUGGING_FACE,
          cache_dir=cache_dir,
          force_download=True,
          accelerator='gpu',
          backend_options=options,
      )

  def test_landmark_from_remote_rejects_empty_signature(self):
    loaded = self._make_loaded_checkpoint()
    with mock.patch.object(
        model_loader,
        'load_landmark_checkpoint_from_remote',
        return_value=loaded,
    ):
      with self.assertRaisesRegex(ValueError, 'non-empty'):
        _PlaceholderLandmarkModel.from_remote(
            gnm_specs.GNMMajorVersion.V4,
            gnm_shape_specs.GNMShapeVariant.HEAD,
            signature='',
        )

  def test_gmr_from_remote_uses_default_signature_and_forwards_args(self):
    loaded = self._make_loaded_checkpoint()
    cache_dir = self.create_tempdir().full_path
    spec = catalog.get_gmr_model_spec(
        test_versions.GMR_MAJOR_VERSION,
        gnm_shape_specs.GNMShapeVariant.HEAD,
        catalog.GMRModelPreset.VIT_LARGE,
    )
    options = backends_base.BackendOptions(accelerator='gpu')
    with mock.patch.object(
        model_loader,
        'load_gmr_checkpoint_from_remote',
        return_value=loaded,
    ) as mock_load:
      model = _PlaceholderGMRModel.from_remote(
          test_versions.GMR_MAJOR_VERSION,
          gnm_shape_specs.GNMShapeVariant.HEAD,
          catalog.GMRModelPreset.VIT_LARGE,
          gnm_shape_specs.GNMRemoteSource.KAGGLE,
          roi_framing_policy=region_of_interest.ROIFramingPolicy.DIRECT_RESIZE,
          cache_dir=cache_dir,
          force_download=True,
          accelerator='gpu',
          backend_options=options,
      )
      self.assertIs(model.backend, loaded.backend)
      self.assertEqual(model.signature, spec.default_signature)
      self.assertEqual(
          model.roi_framing_policy,
          region_of_interest.ROIFramingPolicy.DIRECT_RESIZE,
      )
      mock_load.assert_called_once_with(
          test_versions.GMR_MAJOR_VERSION,
          gnm_shape_specs.GNMShapeVariant.HEAD,
          catalog.GMRModelPreset.VIT_LARGE,
          source=gnm_shape_specs.GNMRemoteSource.KAGGLE,
          cache_dir=cache_dir,
          force_download=True,
          accelerator='gpu',
          backend_options=options,
      )

  def test_gmr_from_remote_rejects_empty_signature(self):
    loaded = self._make_loaded_checkpoint()
    with mock.patch.object(
        model_loader,
        'load_gmr_checkpoint_from_remote',
        return_value=loaded,
    ):
      with self.assertRaisesRegex(ValueError, 'non-empty'):
        _PlaceholderGMRModel.from_remote(
            test_versions.GMR_MAJOR_VERSION,
            gnm_shape_specs.GNMShapeVariant.HEAD,
            signature='',
        )


if __name__ == '__main__':
  absltest.main()
