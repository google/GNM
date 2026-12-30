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

"""Unit tests for kaggle_loader."""

import hashlib
import io
import sys
import tarfile
import tempfile
from typing import Final
from unittest import mock

from absl.testing import absltest
from etils import epath
from gnm.prediction.models import catalog
from gnm.prediction.models import kaggle_loader
from gnm.prediction.models import test_versions

_GMR_KAGGLE_HANDLE: Final[str] = (
    f'google/gmr-v{test_versions.GMR_MAJOR_VERSION.value}/tfLite/'
    f'gmr_head_v{test_versions.GMR_SHAPE_VERSION.value.replace(".", "_")}'
)


def _build_tar_gz(files: dict[str, bytes]) -> bytes:
  buf = io.BytesIO()
  with tarfile.open(fileobj=buf, mode='w:gz') as tar:
    for name, content in files.items():
      info = tarfile.TarInfo(name=name)
      info.size = len(content)
      tar.addfile(info, io.BytesIO(content))
  return buf.getvalue()


class KaggleLoaderTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self._temp_dir_obj = tempfile.TemporaryDirectory()
    self.addCleanup(self._temp_dir_obj.cleanup)
    self.temp_dir = epath.Path(self._temp_dir_obj.name)
    self.fake_saved_model_tar_bytes = _build_tar_gz({
        'metadata.json': b'{"model": "test_gmr"}',
        'saved_model.pb': b'PB_BYTES',
    })

  def test_resolve_kaggle_uses_handle_and_caches(self):
    kaggle_spec = catalog.KaggleSpec(
        handle=_GMR_KAGGLE_HANDLE,
        files=('checkpoint.tar.gz',),
        sha256_by_file={
            'checkpoint.tar.gz': (
                hashlib.sha256(self.fake_saved_model_tar_bytes).hexdigest()
            ),
        },
    )
    kaggle_stage_dir = self.temp_dir / 'kaggle_stage'
    kaggle_stage_dir.mkdir(parents=True, exist_ok=True)
    (kaggle_stage_dir / 'checkpoint.tar.gz').write_bytes(
        self.fake_saved_model_tar_bytes
    )
    # Extra unverified files beside the archive must not bypass extraction.
    (kaggle_stage_dir / 'metadata.json').write_bytes(b'{"tampered": true}')
    (kaggle_stage_dir / 'saved_model.pb').write_bytes(b'TAMPERED')

    mock_kaggle = mock.MagicMock()
    mock_kaggle.model_download.return_value = str(kaggle_stage_dir)
    target_dir = (
        self.temp_dir
        / 'cache'
        / test_versions.GMR_MAJOR_VERSION.value
        / 'gmr'
        / 'head'
        / 'vit_large'
    )

    with mock.patch.dict(sys.modules, {'kagglehub': mock_kaggle}):
      resolved = kaggle_loader.resolve_kaggle_checkpoint(
          kaggle_spec,
          catalog.ModelFormat.SAVED_MODEL,
          target_dir,
          force_download=False,
      )
      self.assertEqual(resolved, target_dir)
      self.assertEqual(
          (resolved / 'saved_model.pb').read_bytes(),
          b'PB_BYTES',
      )
      mock_kaggle.model_download.assert_called_once_with(
          _GMR_KAGGLE_HANDLE,
          force_download=False,
      )

      # Second call hits local extracted cache without calling kagglehub.
      cached = kaggle_loader.resolve_kaggle_checkpoint(
          kaggle_spec,
          catalog.ModelFormat.SAVED_MODEL,
          target_dir,
          force_download=False,
      )
      self.assertEqual(cached, target_dir)
      mock_kaggle.model_download.assert_called_once()

  def test_resolve_kaggle_empty_handle_raises_value_error(self):
    kaggle_spec = catalog.KaggleSpec(
        handle='',
        files=('metadata.json', 'model.tflite'),
    )
    with self.assertRaisesRegex(ValueError, 'KaggleSpec.handle'):
      kaggle_loader.resolve_kaggle_checkpoint(
          kaggle_spec,
          catalog.ModelFormat.TFLITE,
          self.temp_dir / 'cache',
          force_download=False,
      )

  def test_resolve_kaggle_download_error_raises_file_not_found(self):
    kaggle_spec = catalog.KaggleSpec(
        handle=_GMR_KAGGLE_HANDLE,
        files=('metadata.json', 'model.tflite'),
    )
    mock_kaggle = mock.MagicMock()
    mock_kaggle.model_download.side_effect = RuntimeError('Kaggle 500')

    with mock.patch.dict(sys.modules, {'kagglehub': mock_kaggle}):
      with self.assertRaises(FileNotFoundError):
        kaggle_loader.resolve_kaggle_checkpoint(
            kaggle_spec,
            catalog.ModelFormat.TFLITE,
            self.temp_dir / 'cache',
            force_download=False,
        )

  def test_resolve_kaggle_cached_checkpoint_does_not_need_kagglehub(self):
    kaggle_spec = catalog.KaggleSpec(
        handle=_GMR_KAGGLE_HANDLE,
        files=('checkpoint.tar.gz',),
    )
    kaggle_stage_dir = self.temp_dir / 'kaggle_stage'
    kaggle_stage_dir.mkdir(parents=True, exist_ok=True)
    (kaggle_stage_dir / 'checkpoint.tar.gz').write_bytes(
        self.fake_saved_model_tar_bytes
    )
    mock_kaggle = mock.MagicMock()
    mock_kaggle.model_download.return_value = str(kaggle_stage_dir)
    target_dir = self.temp_dir / 'cache'
    with mock.patch.dict(sys.modules, {'kagglehub': mock_kaggle}):
      kaggle_loader.resolve_kaggle_checkpoint(
          kaggle_spec,
          catalog.ModelFormat.SAVED_MODEL,
          target_dir,
          force_download=False,
      )

    with mock.patch.dict(sys.modules, {'kagglehub': None}):
      cached = kaggle_loader.resolve_kaggle_checkpoint(
          kaggle_spec,
          catalog.ModelFormat.SAVED_MODEL,
          target_dir,
          force_download=False,
      )

    self.assertEqual(cached, target_dir)
    self.assertEqual((cached / 'saved_model.pb').read_bytes(), b'PB_BYTES')

  def test_resolve_kaggle_missing_raises_import_error(self):
    kaggle_spec = catalog.KaggleSpec(
        handle='google/glr-v4/tfLite/glr_head_large_v4_0',
        files=('metadata.json', 'model.tflite'),
    )
    with mock.patch.dict(sys.modules, {'kagglehub': None}):
      with self.assertRaises(ImportError):
        kaggle_loader.resolve_kaggle_checkpoint(
            kaggle_spec,
            catalog.ModelFormat.TFLITE,
            self.temp_dir / 'cache',
            force_download=False,
        )


if __name__ == '__main__':
  absltest.main()
