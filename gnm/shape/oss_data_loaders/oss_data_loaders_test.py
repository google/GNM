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

"""Unit tests verifying OSS GNM model data loaders.

Tests remote file resolution and download logic for Hugging Face and Kaggle.
"""

# pylint: disable=protected-access

import email.message
import hashlib
import io
import os
from typing import Any
from unittest import mock
import urllib.error
import urllib.request

from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
from gnm.shape.data.versions import gnm_models_catalog
from gnm.shape.data.versions import gnm_specs
from gnm.shape.oss_data_loaders import oss_data_loaders
import numpy as np


def _get_dummy_gnm_data_dict() -> dict[str, Any]:
  """Returns a dummy GNM data dictionary."""
  return {
      'version': '3.0',
      'variant': 'head',
      'template_vertex_positions': np.zeros((1, 3)),
      'template_joint_positions': np.zeros((1, 3)),
      'vertex_identity_basis': np.zeros((1, 1, 3)),
      'joint_identity_basis': np.zeros((1, 1, 3)),
      'expression_basis': np.zeros((1, 1, 3)),
      'identity_names': ['id1'],
      'joint_names': ['joint1'],
      'expression_names': ['exp1'],
      'joint_parent_indices': np.array([0]),
      'skinning_weights': np.zeros((1, 1)),
      'quads': np.zeros((1, 4)),
      'triangles': np.zeros((1, 3)),
      'quad_uvs': np.zeros((1, 4, 2)),
      'triangle_uvs': np.zeros((1, 3, 2)),
      'mesh_component_names': ['part1'],
      'mirror_indices': np.array([0]),
      'joint_regressor': np.zeros((1, 1)),
      'pose_correctives_regressor': np.zeros((9, 3)),
      'bone_aligned_template_joint_orientations': np.zeros((1, 3, 3)),
      'vertex_groups': np.zeros((1, 1)),
      'vertex_group_names': ['group1'],
  }


class OSSDataLoadersTest(parameterized.TestCase):
  """Tests for remote model loading and caching in oss_data_loaders."""

  def setUp(self):
    super().setUp()
    self.temp_dir = epath.Path(self.create_tempdir().full_path)
    self.dummy_gnm_data_dict = _get_dummy_gnm_data_dict()
    # These tests use dummy model files, which cannot match released digests.
    self.enter_context(
        mock.patch.dict(gnm_models_catalog.SHA256_BY_MODEL_FILE, clear=True)
    )

    # Save a dummy npz in temp_dir.
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **self.dummy_gnm_data_dict)
    self.dummy_npz_bytes = buffer.getvalue()

  def test_get_default_gnm_cache_dir(self):
    with mock.patch.dict(os.environ, {'GNM_CACHE_DIR': '/custom/gnm/cache'}):
      self.assertEqual(
          oss_data_loaders.get_default_gnm_cache_dir(),
          epath.Path('/custom/gnm/cache'),
      )

    with mock.patch.dict(
        os.environ,
        {'XDG_CACHE_HOME': '/custom/xdg/cache'},
        clear=True,
    ):
      self.assertEqual(
          oss_data_loaders.get_default_gnm_cache_dir(),
          epath.Path('/custom/xdg/cache/gnm/models'),
      )

  def test_download_file_success(self):
    dest_path = self.temp_dir / 'downloaded_model.npz'
    mock_response = io.BytesIO(self.dummy_npz_bytes)

    with mock.patch.object(
        urllib.request, 'urlopen', return_value=mock_response
    ):
      result_path = oss_data_loaders._download_file(
          'https://huggingface.co/google/gnm-v3/resolve/main/v3_0/gnm_head.npz',
          dest_path,
      )
      self.assertEqual(result_path, dest_path)
      self.assertTrue(dest_path.exists())
      self.assertEqual(dest_path.read_bytes(), self.dummy_npz_bytes)

  def test_download_file_http_error(self):
    dest_path = self.temp_dir / 'fail_model.npz'
    with mock.patch.object(
        urllib.request,
        'urlopen',
        side_effect=urllib.error.HTTPError(
            'https://example.com/not_found.npz',
            404,
            'Not Found',
            email.message.Message(),
            None,
        ),
    ):
      with self.assertRaises(urllib.error.HTTPError):
        oss_data_loaders._download_file(
            'https://example.com/not_found.npz', dest_path
        )
      self.assertFalse(dest_path.exists())

  def test_load_model_from_remote_with_version_and_caching(self):
    dest_cache_file = self.temp_dir / 'v3_0' / 'gnm_head.npz'

    def _fake_download(url, dest, *, expected_sha256):
      del url, expected_sha256
      dest.parent.mkdir(parents=True, exist_ok=True)
      dest.write_bytes(self.dummy_npz_bytes)
      return dest

    with mock.patch.object(
        oss_data_loaders, '_download_file', side_effect=_fake_download
    ) as mock_download:
      # First load: triggers download
      data1 = oss_data_loaders.load_model_from_remote(
          gnm_specs.GNMMajorVersion.V3,
          gnm_specs.GNMVariant.HEAD,
          cache_dir=self.temp_dir,
      )
      self.assertIsInstance(data1, dict)
      self.assertEqual(mock_download.call_count, 1)
      self.assertTrue(dest_cache_file.exists())

      # Second load: uses cached file directly, does not re-download
      data2 = oss_data_loaders.load_model_from_remote(
          gnm_specs.GNMMajorVersion.V3,
          gnm_specs.GNMVariant.HEAD,
          cache_dir=self.temp_dir,
      )
      self.assertIsInstance(data2, dict)
      self.assertEqual(mock_download.call_count, 1)

      # Force download: re-downloads even if cached
      data3 = oss_data_loaders.load_model_from_remote(
          gnm_specs.GNMMajorVersion.V3,
          gnm_specs.GNMVariant.HEAD,
          cache_dir=self.temp_dir,
          force_download=True,
      )
      self.assertIsInstance(data3, dict)
      self.assertEqual(mock_download.call_count, 2)

  def test_load_model_from_remote_force_download_is_always_honored(self):
    def _fake_download(url, dest, *, expected_sha256):
      del url, expected_sha256
      dest.parent.mkdir(parents=True, exist_ok=True)
      dest.write_bytes(self.dummy_npz_bytes)
      return dest

    with mock.patch.object(
        oss_data_loaders, '_download_file', side_effect=_fake_download
    ) as mock_download:
      for expected_call_count in (1, 2, 3):
        oss_data_loaders.load_model_from_remote(
            gnm_specs.GNMMajorVersion.V3,
            gnm_specs.GNMVariant.HEAD,
            cache_dir=self.temp_dir,
            force_download=True,
        )
        self.assertEqual(mock_download.call_count, expected_call_count)

      # A non-forced load reuses the downloaded file.
      oss_data_loaders.load_model_from_remote(
          gnm_specs.GNMMajorVersion.V3,
          gnm_specs.GNMVariant.HEAD,
          cache_dir=self.temp_dir,
      )
      self.assertEqual(mock_download.call_count, 3)

  @parameterized.named_parameters(
      (
          'huggingface',
          'load_model_from_huggingface',
          '_resolve_huggingface_model_file',
      ),
      ('kaggle', 'load_model_from_kaggle', '_resolve_kaggle_model_file'),
  )
  def test_force_download_is_always_honored_by_wrappers(
      self, loader_name, resolver_name
  ):
    dest_file = self.temp_dir / 'v3_0' / 'gnm_head.npz'
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    dest_file.write_bytes(self.dummy_npz_bytes)
    loader = getattr(oss_data_loaders, loader_name)

    with mock.patch.object(
        oss_data_loaders, resolver_name, return_value=dest_file
    ) as mock_resolve:
      for _ in range(2):
        loader(
            gnm_specs.GNMMajorVersion.V3,
            gnm_specs.GNMVariant.HEAD,
            cache_dir=self.temp_dir,
            force_download=True,
        )

    self.assertEqual(
        mock_resolve.call_args_list,
        [
            mock.call(
                gnm_specs.GNMMajorVersion.V3,
                gnm_specs.GNMVariant.HEAD,
                self.temp_dir,
                True,
            )
        ]
        * 2,
    )

  def test_load_model_from_remote_returns_independent_data(self):
    dest_cache_file = self.temp_dir / 'v3_0' / 'gnm_head.npz'
    dest_cache_file.parent.mkdir(parents=True, exist_ok=True)
    dest_cache_file.write_bytes(self.dummy_npz_bytes)

    data1 = oss_data_loaders.load_model_from_remote(
        gnm_specs.GNMMajorVersion.V3,
        gnm_specs.GNMVariant.HEAD,
        cache_dir=self.temp_dir,
    )
    expected_positions = np.array(data1['template_vertex_positions'])
    data1['template_vertex_positions'][:] = 1.0
    data1['joint_names'].append('leaked_joint')
    data2 = oss_data_loaders.load_model_from_remote(
        gnm_specs.GNMMajorVersion.V3,
        gnm_specs.GNMVariant.HEAD,
        cache_dir=self.temp_dir,
    )

    self.assertIsNot(data1, data2)
    np.testing.assert_array_equal(
        data2['template_vertex_positions'], expected_positions
    )
    self.assertNotIn('leaked_joint', data2['joint_names'])

  def test_load_model_from_remote_with_str_cache_dir(self):
    dest_cache_file = self.temp_dir / 'v3_0' / 'gnm_head.npz'

    def _fake_download(url, dest, *, expected_sha256):
      del url, expected_sha256
      dest.parent.mkdir(parents=True, exist_ok=True)
      dest.write_bytes(self.dummy_npz_bytes)
      return dest

    with mock.patch.object(
        oss_data_loaders, '_download_file', side_effect=_fake_download
    ):
      data = oss_data_loaders.load_model_from_remote(
          gnm_specs.GNMMajorVersion.V3,
          gnm_specs.GNMVariant.HEAD,
          cache_dir=str(self.temp_dir),
      )
      self.assertIsInstance(data, dict)
      self.assertTrue(dest_cache_file.exists())

  def test_load_model_from_huggingface(self):
    dest_file = self.temp_dir / 'v3_0' / 'gnm_head.npz'
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    dest_file.write_bytes(self.dummy_npz_bytes)

    with mock.patch.object(
        oss_data_loaders,
        '_resolve_huggingface_model_file',
        return_value=dest_file,
    ) as mock_resolve:
      data = oss_data_loaders.load_model_from_huggingface(
          gnm_specs.GNMMajorVersion.V3,
          gnm_specs.GNMVariant.HEAD,
          cache_dir=self.temp_dir,
      )
      self.assertIsInstance(data, dict)
      mock_resolve.assert_called_once_with(
          gnm_specs.GNMMajorVersion.V3,
          gnm_specs.GNMVariant.HEAD,
          self.temp_dir,
          False,
      )

  def test_load_model_from_remote_huggingface(self):
    dest_file = self.temp_dir / 'v3_0' / 'gnm_head.npz'
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    dest_file.write_bytes(self.dummy_npz_bytes)

    with mock.patch.object(
        oss_data_loaders,
        '_resolve_huggingface_model_file',
        return_value=dest_file,
    ) as mock_resolve:
      data = oss_data_loaders.load_model_from_remote(
          gnm_specs.GNMMajorVersion.V3,
          gnm_specs.GNMVariant.HEAD,
          source=gnm_specs.GNMRemoteSource.HUGGING_FACE,
          cache_dir=self.temp_dir,
      )
      self.assertIsInstance(data, dict)
      mock_resolve.assert_called_once_with(
          gnm_specs.GNMMajorVersion.V3,
          gnm_specs.GNMVariant.HEAD,
          self.temp_dir,
          False,
      )

  def test_load_model_from_kaggle(self):
    dest_file = self.temp_dir / 'v3_0' / 'gnm_head.npz'
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    dest_file.write_bytes(self.dummy_npz_bytes)

    with mock.patch.object(
        oss_data_loaders,
        '_resolve_kaggle_model_file',
        return_value=dest_file,
    ) as mock_resolve:
      data = oss_data_loaders.load_model_from_kaggle(
          gnm_specs.GNMMajorVersion.V3,
          gnm_specs.GNMVariant.HEAD,
          cache_dir=self.temp_dir,
      )
      self.assertIsInstance(data, dict)
      mock_resolve.assert_called_once_with(
          gnm_specs.GNMMajorVersion.V3,
          gnm_specs.GNMVariant.HEAD,
          self.temp_dir,
          False,
      )

  def test_load_model_from_remote_kaggle(self):
    dest_file = self.temp_dir / 'v3_0' / 'gnm_head.npz'
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    dest_file.write_bytes(self.dummy_npz_bytes)

    with mock.patch.object(
        oss_data_loaders,
        '_resolve_kaggle_model_file',
        return_value=dest_file,
    ) as mock_resolve:
      data = oss_data_loaders.load_model_from_remote(
          gnm_specs.GNMMajorVersion.V3,
          gnm_specs.GNMVariant.HEAD,
          source=gnm_specs.GNMRemoteSource.KAGGLE,
          cache_dir=self.temp_dir,
      )
      self.assertIsInstance(data, dict)
      mock_resolve.assert_called_once_with(
          gnm_specs.GNMMajorVersion.V3,
          gnm_specs.GNMVariant.HEAD,
          self.temp_dir,
          False,
      )

  def test_load_model_from_remote_invalid_source(self):
    with self.assertRaisesRegex(ValueError, 'Unsupported remote source'):
      oss_data_loaders.load_model_from_remote(
          gnm_specs.GNMMajorVersion.V3,
          gnm_specs.GNMVariant.HEAD,
          source='invalid_source',  # pyrefly: ignore[bad-argument-type]
          cache_dir=self.temp_dir,
      )

  @parameterized.named_parameters(
      ('head', gnm_specs.GNMVariant.HEAD, 'gnm_head.npz'),
      ('openxr_head', gnm_specs.GNMVariant.OPENXR_HEAD, 'gnm_openxr_head.npz'),
  )
  def test_resolve_huggingface_model_file_sdk(
      self, variant: gnm_specs.GNMVariant, expected_filename: str
  ):
    mock_hf = mock.MagicMock()
    downloaded_path = f'/downloaded/path/{expected_filename}'
    mock_hf.hf_hub_download.return_value = downloaded_path
    with mock.patch.object(
        oss_data_loaders.importlib, 'import_module', return_value=mock_hf
    ):
      res = oss_data_loaders._resolve_huggingface_model_file(
          gnm_specs.GNMMajorVersion.V3,
          variant,
          cache_dir=self.temp_dir,
      )
      self.assertEqual(res, epath.Path(downloaded_path))
      mock_hf.hf_hub_download.assert_called_once_with(
          repo_id='google/gnm-v3',
          filename=f'v3_0/{expected_filename}',
          revision=gnm_models_catalog.HF_REVISION_BY_VERSION['v3_0'],
          cache_dir=str(self.temp_dir),
          force_download=False,
      )

  def test_resolve_huggingface_model_file_fallback_error(self):
    with mock.patch.object(
        oss_data_loaders.importlib,
        'import_module',
        side_effect=ImportError('No HF'),
    ):
      with mock.patch.object(
          oss_data_loaders,
          '_download_file',
          side_effect=RuntimeError('Network unreachable'),
      ):
        with self.assertRaises(FileNotFoundError):
          oss_data_loaders._resolve_huggingface_model_file(
              gnm_specs.GNMMajorVersion.V3,
              gnm_specs.GNMVariant.HEAD,
              cache_dir=self.temp_dir,
          )

  @parameterized.named_parameters(
      (
          'head',
          gnm_specs.GNMVariant.HEAD,
          'google/gnm-v3/other/gnm_head_v3_0',
          'gnm_head.npz',
      ),
      (
          'openxr_head',
          gnm_specs.GNMVariant.OPENXR_HEAD,
          'google/gnm-v3/other/gnm_openxr_head_v3_0',
          'gnm_openxr_head.npz',
      ),
  )
  def test_resolve_kaggle_model_file(
      self,
      variant: gnm_specs.GNMVariant,
      expected_handle: str,
      expected_filename: str,
  ):
    fake_kagglehub = mock.MagicMock()
    expected_file = self.temp_dir / expected_filename
    fake_kagglehub.model_download.return_value = str(expected_file)
    with mock.patch.dict('sys.modules', {'kagglehub': fake_kagglehub}):
      path = oss_data_loaders._resolve_kaggle_model_file(
          gnm_specs.GNMMajorVersion.V3,
          variant,
          cache_dir=self.temp_dir,
      )
      fake_kagglehub.model_download.assert_called_once_with(
          expected_handle,
          path=expected_filename,
          force_download=False,
      )
      self.assertEqual(path, expected_file)

  def test_resolve_remote_model_file_openxr_head(self):
    expected_dest = self.temp_dir / 'v3_0' / 'gnm_openxr_head.npz'
    with mock.patch.object(
        oss_data_loaders,
        '_download_file',
        autospec=True,
        return_value=expected_dest,
    ) as mock_download:
      path = oss_data_loaders._resolve_remote_model_file(
          gnm_specs.GNMMajorVersion.V3,
          gnm_specs.GNMVariant.OPENXR_HEAD,
          cache_dir=self.temp_dir,
      )
      self.assertEqual(path, expected_dest)
      mock_download.assert_called_once_with(
          'https://huggingface.co/google/gnm-v3/resolve/'
          f"{gnm_models_catalog.HF_REVISION_BY_VERSION['v3_0']}/v3_0/"
          'gnm_openxr_head.npz',
          expected_dest,
          expected_sha256=None,
      )


class PinnedDownloadsTest(parameterized.TestCase):
  """Tests that downloads use pinned revisions and verified digests."""

  _MODEL_FILE = 'v3_0/gnm_head.npz'

  def setUp(self):
    super().setUp()
    self.temp_dir = epath.Path(self.create_tempdir().full_path)
    self.model_bytes = b'published model'
    self.enter_context(
        mock.patch.dict(
            gnm_models_catalog.SHA256_BY_MODEL_FILE,
            {self._MODEL_FILE: hashlib.sha256(self.model_bytes).hexdigest()},
        )
    )

  def _patch_urlopen(self, payload: bytes) -> mock.MagicMock:
    return self.enter_context(
        mock.patch.object(
            urllib.request,
            'urlopen',
            side_effect=lambda *args, **kwargs: io.BytesIO(payload),
        )
    )

  def _resolve(self, resolver_name: str) -> epath.Path:
    return getattr(oss_data_loaders, resolver_name)(
        gnm_specs.GNMMajorVersion.V3,
        gnm_specs.GNMVariant.HEAD,
        cache_dir=self.temp_dir,
    )

  def _hide_huggingface_hub(self) -> None:
    self.enter_context(
        mock.patch.dict('sys.modules', {'huggingface_hub': None})
    )

  @parameterized.named_parameters(
      ('http', '_resolve_remote_model_file'),
      ('huggingface_fallback', '_resolve_huggingface_model_file'),
  )
  def test_http_download_uses_pinned_revision(self, resolver_name: str):
    self._hide_huggingface_hub()
    mock_urlopen = self._patch_urlopen(self.model_bytes)

    path = self._resolve(resolver_name)

    self.assertEqual(path.read_bytes(), self.model_bytes)
    revision = gnm_models_catalog.HF_REVISION_BY_VERSION['v3_0']
    self.assertEqual(
        mock_urlopen.call_args.args[0].full_url,
        f'https://huggingface.co/google/gnm-v3/resolve/{revision}/'
        f'{self._MODEL_FILE}',
    )

  @parameterized.named_parameters(
      ('http', '_resolve_remote_model_file'),
      ('huggingface_fallback', '_resolve_huggingface_model_file'),
  )
  def test_http_download_rejects_and_discards_mismatch(
      self, resolver_name: str
  ):
    self._hide_huggingface_hub()
    self._patch_urlopen(b'substituted model')

    with self.assertRaisesRegex(ValueError, 'SHA-256 checksum mismatch'):
      self._resolve(resolver_name)

    leftover_files = [
        name for *_, names in os.walk(self.temp_dir) for name in names
    ]
    self.assertEmpty(leftover_files)

  @parameterized.named_parameters(
      ('http', '_resolve_remote_model_file'),
      ('huggingface_fallback', '_resolve_huggingface_model_file'),
  )
  def test_mismatched_cached_file_is_downloaded_again(self, resolver_name: str):
    self._hide_huggingface_hub()
    mock_urlopen = self._patch_urlopen(self.model_bytes)
    path = self._resolve(resolver_name)

    self._resolve(resolver_name)
    self.assertEqual(mock_urlopen.call_count, 1)

    path.write_bytes(b'corrupted model')
    self._resolve(resolver_name)
    self.assertEqual(mock_urlopen.call_count, 2)
    self.assertEqual(path.read_bytes(), self.model_bytes)

  @parameterized.named_parameters(
      (
          'huggingface',
          'huggingface_hub',
          'hf_hub_download',
          '_resolve_huggingface_model_file',
      ),
      (
          'kaggle',
          'kagglehub',
          'model_download',
          '_resolve_kaggle_model_file',
      ),
  )
  def test_sdk_download_rejects_mismatch(
      self, module_name: str, function_name: str, resolver_name: str
  ):
    downloaded_file = self.temp_dir / 'gnm_head.npz'
    downloaded_file.write_bytes(b'substituted model')
    sdk = mock.MagicMock()
    getattr(sdk, function_name).return_value = str(downloaded_file)

    with mock.patch.dict('sys.modules', {module_name: sdk}):
      with self.assertRaisesRegex(ValueError, 'SHA-256 checksum mismatch'):
        self._resolve(resolver_name)

  def test_catalog_pins_every_version_and_digest(self):
    for version in gnm_specs.GNMMajorVersion:
      self.assertRegex(
          gnm_models_catalog.HF_REVISION_BY_VERSION[f'v{version.value}_0'],
          r'^[0-9a-f]{40}$',
      )
    self.assertSameElements(
        gnm_models_catalog.SHA256_BY_MODEL_FILE,
        (
            'v3_0/gnm_head.npz',
            'v3_0/gnm_openxr_head.npz',
            'v4_0/gnm_body.npz',
            'v4_0/gnm_head.npz',
            'v4_0/gnm_openxr_head.npz',
        ),
    )
    for digest in gnm_models_catalog.SHA256_BY_MODEL_FILE.values():
      self.assertRegex(digest, r'^[0-9a-f]{64}$')


class OSSDataLoadersLiveHubTest(parameterized.TestCase):
  """Live integration tests downloading published GNM models from hubs."""

  @parameterized.named_parameters(
      ('http', gnm_specs.GNMRemoteSource.HTTP),
      ('huggingface', gnm_specs.GNMRemoteSource.HUGGING_FACE),
      ('kaggle', gnm_specs.GNMRemoteSource.KAGGLE),
  )
  def test_load_openxr_head_from_hub(
      self, source: gnm_specs.GNMRemoteSource
  ):
    cache_dir = epath.Path(self.create_tempdir().full_path)
    data = oss_data_loaders.load_model_from_remote(
        gnm_specs.GNMMajorVersion.V3,
        gnm_specs.GNMVariant.OPENXR_HEAD,
        source=source,
        cache_dir=cache_dir,
    )
    self.assertIsInstance(data, dict)
    self.assertEqual(str(data['variant']), 'openxr_head')
    self.assertIn('template_vertex_positions', data)


if __name__ == '__main__':
  absltest.main()
