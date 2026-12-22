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

"""Unit tests for huggingface_loader."""

import hashlib
import http.client
import io
import os
import stat
import sys
import tarfile
import tempfile
from unittest import mock
import urllib.error
import urllib.request

from absl.testing import absltest
from etils import epath
from gnm.prediction.models import catalog
from gnm.prediction.models import huggingface_loader


def _build_tar_gz(files: dict[str, bytes]) -> bytes:
  buf = io.BytesIO()
  with tarfile.open(fileobj=buf, mode='w:gz') as tar:
    for name, content in files.items():
      info = tarfile.TarInfo(name=name)
      info.size = len(content)
      tar.addfile(info, io.BytesIO(content))
  return buf.getvalue()


class _FakeHTTPResponse:
  """Minimal mock of urllib HTTPResponse."""

  def __init__(self, data: bytes, content_length: int | None = None):
    self._stream = io.BytesIO(data)
    self.headers = (
        {'Content-Length': str(content_length)}
        if content_length is not None
        else {}
    )

  def read(self, size: int = -1) -> bytes:
    return self._stream.read(size)

  def __enter__(self):
    return self

  def __exit__(self, exc_type, exc_val, exc_tb):
    return False


class HuggingFaceLoaderTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self._temp_dir_obj = tempfile.TemporaryDirectory()
    self.addCleanup(self._temp_dir_obj.cleanup)
    self.temp_dir = epath.Path(self._temp_dir_obj.name)
    self.fake_saved_model_tar_bytes = _build_tar_gz({
        'metadata.json': b'{"model": "test_gmr"}',
        'saved_model.pb': b'PB_BYTES',
    })
    self.fake_tflite_bytes = b'TFLITE_BYTES'
    self.fake_metadata_bytes = b'{"model": "test_tflite"}'

  def test_resolve_http_tar_gz_and_caching(self):
    hf_spec = catalog.HuggingFaceHttpSpec(
        repo_id='google/gnm-prediction-v3',
        subdir='v3_0/gmr/head/test_saved_model',
        files=('checkpoint.tar.gz',),
    )
    target_dir = self.temp_dir / 'http_cache'
    download_urls = []

    def fake_urlopen(req, timeout=120):
      del timeout
      download_urls.append(req.full_url)
      return _FakeHTTPResponse(
          self.fake_saved_model_tar_bytes,
          content_length=len(self.fake_saved_model_tar_bytes),
      )

    with mock.patch.object(urllib.request, 'urlopen', side_effect=fake_urlopen):
      resolved = huggingface_loader.resolve_http_checkpoint(
          hf_spec,
          catalog.ModelFormat.SAVED_MODEL,
          target_dir,
          force_download=False,
      )
      self.assertEqual(resolved, target_dir)
      self.assertTrue((resolved / 'metadata.json').exists())
      self.assertTrue((resolved / 'saved_model.pb').exists())
      self.assertFalse((resolved / 'checkpoint.tar.gz').exists())
      self.assertEqual(
          download_urls,
          [
              'https://huggingface.co/google/gnm-prediction-v3/resolve/main/'
              'v3_0/gmr/head/test_saved_model/checkpoint.tar.gz'
          ],
      )

      # Second call hits local cache without calling urlopen.
      cached = huggingface_loader.resolve_http_checkpoint(
          hf_spec,
          catalog.ModelFormat.SAVED_MODEL,
          target_dir,
          force_download=False,
      )
      self.assertEqual(cached, target_dir)
      self.assertLen(download_urls, 1)

      # force_download=True triggers a fresh download.
      huggingface_loader.resolve_http_checkpoint(
          hf_spec,
          catalog.ModelFormat.SAVED_MODEL,
          target_dir,
          force_download=True,
      )
      self.assertLen(download_urls, 2)

  def test_resolve_http_flat_tflite_sha256_mismatch_raises(self):
    hf_spec = catalog.HuggingFaceHttpSpec(
        repo_id='google/gnm-prediction-v4',
        subdir='v4_0/landmarks/head/test_tflite',
        files=('metadata.json', 'model.tflite'),
        sha256_by_file={'metadata.json': '0' * 64},
    )
    target_dir = self.temp_dir / 'tflite_mismatch'

    with mock.patch.object(
        urllib.request,
        'urlopen',
        return_value=_FakeHTTPResponse(self.fake_metadata_bytes),
    ):
      with self.assertRaisesRegex(ValueError, 'SHA-256 checksum mismatch'):
        huggingface_loader.resolve_http_checkpoint(
            hf_spec,
            catalog.ModelFormat.TFLITE,
            target_dir,
            force_download=False,
        )
    self.assertFalse(target_dir.exists())

  def test_resolve_http_cached_permissions_follow_umask(self):
    if os.name == 'nt':
      self.skipTest('POSIX permission bits are not meaningful on Windows.')
    hf_spec = catalog.HuggingFaceHttpSpec(
        repo_id='google/gnm-prediction-v4',
        subdir='v4_0/landmarks/head/test_tflite',
        files=('metadata.json', 'model.tflite'),
    )

    def fake_urlopen(req, timeout=120):
      del req, timeout
      return _FakeHTTPResponse(b'payload', content_length=len(b'payload'))

    for umask, file_mode, dir_mode in (
        (0o022, 0o644, 0o755),
        (0o002, 0o664, 0o775),
    ):
      with self.subTest(umask=oct(umask)):
        target_dir = self.temp_dir / f'umask_{umask:03o}' / 'checkpoint'
        old_umask = os.umask(umask)
        try:
          with mock.patch.object(
              urllib.request, 'urlopen', side_effect=fake_urlopen
          ):
            resolved = huggingface_loader.resolve_http_checkpoint(
                hf_spec,
                catalog.ModelFormat.TFLITE,
                target_dir,
                force_download=False,
            )
        finally:
          os.umask(old_umask)
        self.assertEqual(stat.S_IMODE(os.stat(resolved).st_mode), dir_mode)
        for filename in hf_spec.files:
          self.assertEqual(
              stat.S_IMODE(os.stat(resolved / filename).st_mode), file_mode
          )
        self.assertEmpty(list(target_dir.parent.glob('.*')))

  def test_resolve_http_network_and_protocol_errors_raise_file_not_found(self):
    hf_spec = catalog.HuggingFaceHttpSpec(
        repo_id='google/gnm-prediction-v4',
        subdir='v4_0/landmarks/head/test_tflite',
        files=('metadata.json', 'model.tflite'),
    )
    target_dir = self.temp_dir / 'http_error'

    for exc in (
        urllib.error.URLError('Connection refused'),
        http.client.IncompleteRead(b'partial', 10),
    ):
      with mock.patch.object(urllib.request, 'urlopen', side_effect=exc):
        with self.assertRaises(FileNotFoundError):
          huggingface_loader.resolve_http_checkpoint(
              hf_spec,
              catalog.ModelFormat.TFLITE,
              target_dir,
              force_download=False,
          )
      self.assertFalse(target_dir.exists())

  def test_resolve_huggingface_hub_success_with_sha256_and_caches(self):
    tar_hash = hashlib.sha256(self.fake_saved_model_tar_bytes).hexdigest()
    hf_spec = catalog.HuggingFaceSpec(
        repo_id='google/gnm-prediction-v3',
        subdir='v3_0/gmr/head/test_saved_model',
        files=('checkpoint.tar.gz',),
        sha256_by_file={'checkpoint.tar.gz': tar_hash},
    )
    staged_tar = self.temp_dir / 'hf_download' / 'checkpoint.tar.gz'
    staged_tar.parent.mkdir(parents=True, exist_ok=True)
    staged_tar.write_bytes(self.fake_saved_model_tar_bytes)

    mock_hf = mock.MagicMock()
    mock_hf.hf_hub_download.return_value = str(staged_tar)
    target_dir = self.temp_dir / 'hf' / '3' / 'gmr' / 'head' / 'vit_large'
    fallback_dir = self.temp_dir / 'hf_cdn' / '3' / 'gmr' / 'head' / 'vit_large'
    hf_hub_cache = self.temp_dir / 'hf_hub'

    with mock.patch.dict(sys.modules, {'huggingface_hub': mock_hf}):
      resolved = huggingface_loader.resolve_huggingface_checkpoint(
          hf_spec,
          catalog.ModelFormat.SAVED_MODEL,
          target_dir,
          fallback_dir,
          hf_hub_cache,
          force_download=False,
      )
      self.assertEqual(resolved, target_dir)
      self.assertEqual(
          (resolved / 'saved_model.pb').read_bytes(),
          b'PB_BYTES',
      )
      mock_hf.hf_hub_download.assert_called_once_with(
          repo_id='google/gnm-prediction-v3',
          filename='v3_0/gmr/head/test_saved_model/checkpoint.tar.gz',
          revision='main',
          cache_dir=str(hf_hub_cache),
          force_download=False,
      )

      # Second call hits local cache without calling hf_hub_download.
      cached = huggingface_loader.resolve_huggingface_checkpoint(
          hf_spec,
          catalog.ModelFormat.SAVED_MODEL,
          target_dir,
          fallback_dir,
          hf_hub_cache,
          force_download=False,
      )
      self.assertEqual(cached, target_dir)
      mock_hf.hf_hub_download.assert_called_once()

  def test_resolve_huggingface_download_error_raises_file_not_found(self):
    hf_spec = catalog.HuggingFaceSpec(
        repo_id='google/gnm-prediction-v3',
        subdir='v3_0/gmr/head/vit_large',
        files=('metadata.json', 'model.tflite'),
    )
    mock_hf = mock.MagicMock()
    mock_hf.hf_hub_download.side_effect = RuntimeError('HF 503')

    with mock.patch.dict(sys.modules, {'huggingface_hub': mock_hf}):
      with self.assertRaises(FileNotFoundError):
        huggingface_loader.resolve_huggingface_checkpoint(
            hf_spec,
            catalog.ModelFormat.TFLITE,
            self.temp_dir / 'hf',
            self.temp_dir / 'hf_cdn',
            self.temp_dir / 'hf_hub',
            force_download=False,
        )

  def test_resolve_huggingface_import_error_falls_back_to_http_cdn(self):
    hf_spec = catalog.HuggingFaceSpec(
        repo_id='google/gnm-prediction-v3',
        subdir='v3_0/gmr/head/test_saved_model',
        files=('checkpoint.tar.gz',),
    )
    target_dir = self.temp_dir / 'hf' / 'target'
    fallback_dir = self.temp_dir / 'hf_cdn' / 'target'

    with mock.patch.dict(sys.modules, {'huggingface_hub': None}):
      with mock.patch.object(
          urllib.request,
          'urlopen',
          return_value=_FakeHTTPResponse(self.fake_saved_model_tar_bytes),
      ):
        resolved = huggingface_loader.resolve_huggingface_checkpoint(
            hf_spec,
            catalog.ModelFormat.SAVED_MODEL,
            target_dir,
            fallback_dir,
            self.temp_dir / 'hf_hub',
            force_download=False,
        )
    self.assertEqual(resolved, fallback_dir)
    self.assertTrue((resolved / 'metadata.json').exists())
    self.assertTrue((resolved / 'saved_model.pb').exists())


if __name__ == '__main__':
  absltest.main()
