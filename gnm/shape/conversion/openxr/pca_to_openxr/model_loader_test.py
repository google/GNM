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

"""Unit tests for OpenXR expression mapper model_loader."""

import hashlib
import http.client
import importlib
import io
import os
import stat
import types
from typing import Any, cast
from unittest import mock
import urllib.error
import urllib.request

from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
from gnm import gnm_specs
from gnm.shape import gnm_shape_specs
from gnm.shape.conversion.openxr.pca_to_openxr import catalog
from gnm.shape.conversion.openxr.pca_to_openxr import model_loader


class _FakeHTTPResponse:
  """Minimal urllib response context manager for hermetic HTTP tests."""

  def __init__(
      self,
      payload: bytes,
      *,
      content_length: int | None = None,
  ):
    self._stream = io.BytesIO(payload)
    self.headers = (
        {'Content-Length': str(content_length)}
        if content_length is not None
        else {'Content-Length': str(len(payload))}
    )

  def read(self, size: int = -1) -> bytes:
    return self._stream.read(size)

  def __enter__(self) -> '_FakeHTTPResponse':
    return self

  def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
    del exc_type, exc_val, exc_tb


def _sha256_hex(payload: bytes) -> str:
  return hashlib.sha256(payload).hexdigest()


def _first_configured_major_version() -> gnm_specs.GNMMajorVersion:
  """Returns the first GNM major version configured in the mapper catalog."""
  return catalog.list_openxr_expression_mapper_specs()[0].version


def _make_spec(
    *,
    sha256_by_file: dict[str, str] | None = None,
) -> catalog.OpenXRExpressionMapperSpec:
  return catalog.OpenXRExpressionMapperSpec(
      version=_first_configured_major_version(),
      hf_repo_id='google/test-expression-mapper',
      remote_subdir='v_test/tflite/gnm_head_pca_to_openxr',
      kaggle_handle=(
          'google/test-expression-mapper/tfLite/gnm_head_pca_to_openxr'
      ),
      remote_files=('metadata.json', 'model.tflite'),
      sha256_by_file=sha256_by_file or {},
  )


class ModelLoaderTest(parameterized.TestCase):

  def test_resolve_local_path_returns_epath(self):
    path = self.create_tempdir().full_path
    self.assertEqual(model_loader.resolve_local_path(path), epath.Path(path))

  def test_get_default_mapper_cache_dir_precedence(self):
    with mock.patch.dict(
        os.environ, {'GNM_CACHE_DIR': '/custom/gnm_cache'}, clear=True
    ):
      self.assertEqual(
          model_loader.get_default_mapper_cache_dir(),
          epath.Path('/custom/gnm_cache'),
      )

    with mock.patch.dict(
        os.environ, {'XDG_CACHE_HOME': '/xdg/cache'}, clear=True
    ):
      self.assertEqual(
          model_loader.get_default_mapper_cache_dir(),
          epath.Path('/xdg/cache/gnm/models'),
      )

    environment_without_cache_overrides = {
        key: value
        for key, value in os.environ.items()
        if key not in ('GNM_CACHE_DIR', 'XDG_CACHE_HOME')
    }
    with mock.patch.dict(
        os.environ, environment_without_cache_overrides, clear=True
    ):
      cache_dir = model_loader.get_default_mapper_cache_dir()
      self.assertEqual(cache_dir.parts[-3:], ('.cache', 'gnm', 'models'))

  def test_http_download_caches_and_verifies_sha256(self):
    metadata_bytes = b'{"gnm_shape_version": "V_TEST"}'
    tflite_bytes = b'fake-tflite-bytes'
    spec = _make_spec(
        sha256_by_file={
            'metadata.json': _sha256_hex(metadata_bytes),
            'model.tflite': _sha256_hex(tflite_bytes),
        }
    )
    payload_by_url = {
        (
            'https://huggingface.co/google/test-expression-mapper/'
            'resolve/main/v_test/tflite/gnm_head_pca_to_openxr/metadata.json'
        ): metadata_bytes,
        (
            'https://huggingface.co/google/test-expression-mapper/'
            'resolve/main/v_test/tflite/gnm_head_pca_to_openxr/model.tflite'
        ): tflite_bytes,
    }
    requested_urls: list[str] = []

    def fake_urlopen(request: urllib.request.Request, timeout: int = 120):
      del timeout
      requested_urls.append(request.full_url)
      return _FakeHTTPResponse(payload_by_url[request.full_url])

    cache_dir = epath.Path(self.create_tempdir().full_path)
    with (
        mock.patch.object(
            catalog,
            'get_openxr_expression_mapper_spec',
            autospec=True,
            return_value=spec,
        ),
        mock.patch.object(
            urllib.request, 'urlopen', autospec=True, side_effect=fake_urlopen
        ),
    ):
      resolved_dir = model_loader.resolve_openxr_mapper_dir_from_remote(
          _first_configured_major_version(),
          source=gnm_shape_specs.GNMRemoteSource.HTTP,
          cache_dir=cache_dir,
      )
      self.assertEqual(
          (resolved_dir / 'metadata.json').read_bytes(), metadata_bytes
      )
      self.assertEqual(
          (resolved_dir / 'model.tflite').read_bytes(),
          tflite_bytes,
      )
      self.assertLen(requested_urls, 2)

      # Second call uses cache without network requests.
      cached_dir = model_loader.resolve_openxr_mapper_dir_from_remote(
          _first_configured_major_version(),
          source=gnm_shape_specs.GNMRemoteSource.HTTP,
          cache_dir=cache_dir,
      )
      self.assertEqual(cached_dir, resolved_dir)
      self.assertLen(requested_urls, 2)

      # force_download refreshes the cache.
      model_loader.resolve_openxr_mapper_dir_from_remote(
          _first_configured_major_version(),
          source=gnm_shape_specs.GNMRemoteSource.HTTP,
          cache_dir=cache_dir,
          force_download=True,
      )
      self.assertLen(requested_urls, 4)

  @parameterized.named_parameters(
      dict(
          testcase_name='hf_token',
          env={'HF_TOKEN': 'secret-hf-token'},
          expected_auth='Bearer secret-hf-token',
      ),
      dict(
          testcase_name='hugging_face_hub_token',
          env={'HUGGING_FACE_HUB_TOKEN': 'legacy-token'},
          expected_auth='Bearer legacy-token',
      ),
      dict(
          testcase_name='hf_token_takes_precedence',
          env={
              'HF_TOKEN': 'primary-token',
              'HUGGING_FACE_HUB_TOKEN': 'fallback-token',
          },
          expected_auth='Bearer primary-token',
      ),
      dict(
          testcase_name='no_token',
          env={},
          expected_auth=None,
      ),
  )
  def test_http_download_sends_hf_bearer_token_only_to_allowed_hosts(
      self,
      env: dict[str, str],
      expected_auth: str | None,
  ):
    captured_requests: list[urllib.request.Request] = []

    def fake_urlopen(request: urllib.request.Request, timeout: int = 120):
      del timeout
      captured_requests.append(request)
      return _FakeHTTPResponse(b'payload')

    cache_dir = epath.Path(self.create_tempdir().full_path)
    redirect_handler = urllib.request.HTTPRedirectHandler()
    with (
        mock.patch.dict(os.environ, env, clear=True),
        mock.patch.object(
            urllib.request, 'urlopen', autospec=True, side_effect=fake_urlopen
        ),
    ):
      model_loader.resolve_openxr_mapper_dir_from_remote(
          _first_configured_major_version(),
          source=gnm_shape_specs.GNMRemoteSource.HTTP,
          cache_dir=cache_dir,
      )
      self.assertLen(captured_requests, 2)
      for request in captured_requests:
        self.assertNotIn('Authorization', request.headers)
        self.assertEqual(
            request.unredirected_hdrs.get('Authorization'), expected_auth
        )
        redirected = redirect_handler.redirect_request(
            request,
            io.BytesIO(b''),
            302,
            'Found',
            http.client.HTTPMessage(),
            'https://cdn-lfs.hf.co/obj',
        )
        self.assertIsNotNone(redirected)
        assert redirected is not None
        self.assertNotIn('Authorization', redirected.headers)
        self.assertNotIn('Authorization', redirected.unredirected_hdrs)
        self.assertNotIn('Authorization', dict(redirected.header_items()))

      # Plaintext HTTP and non-HF hosts must never receive the token.
      for disallowed_base_url in (
          'http://huggingface.co/{repo_id}/resolve/main',
          'https://example.com/{repo_id}/resolve/main',
          'http://localhost:8000/{repo_id}/resolve/main',
          'http://127.0.0.1:8000/{repo_id}/resolve/main',
      ):
        captured_requests.clear()
        with mock.patch.object(
            model_loader,
            'DEFAULT_HF_CDN_BASE_URL',
            disallowed_base_url,
        ):
          model_loader.resolve_openxr_mapper_dir_from_remote(
              _first_configured_major_version(),
              source=gnm_shape_specs.GNMRemoteSource.HTTP,
              cache_dir=cache_dir,
              force_download=True,
          )
        self.assertLen(captured_requests, 2)
        for request in captured_requests:
          self.assertNotIn('Authorization', request.headers)
          self.assertNotIn('Authorization', request.unredirected_hdrs)
          self.assertNotIn('Authorization', dict(request.header_items()))

  def test_corrupted_cached_file_triggers_redownload(self):
    metadata_bytes = b'{"gnm_shape_version": "V_TEST"}'
    tflite_bytes = b'valid-tflite-bytes'
    spec = _make_spec(
        sha256_by_file={
            'metadata.json': _sha256_hex(metadata_bytes),
            'model.tflite': _sha256_hex(tflite_bytes),
        }
    )
    payload_by_url = {
        (
            'https://huggingface.co/google/test-expression-mapper/'
            'resolve/main/v_test/tflite/gnm_head_pca_to_openxr/metadata.json'
        ): metadata_bytes,
        (
            'https://huggingface.co/google/test-expression-mapper/'
            'resolve/main/v_test/tflite/gnm_head_pca_to_openxr/model.tflite'
        ): tflite_bytes,
    }
    requested_urls: list[str] = []

    def fake_urlopen(request: urllib.request.Request, timeout: int = 120):
      del timeout
      requested_urls.append(request.full_url)
      return _FakeHTTPResponse(payload_by_url[request.full_url])

    cache_dir = epath.Path(self.create_tempdir().full_path)
    with (
        mock.patch.object(
            catalog,
            'get_openxr_expression_mapper_spec',
            autospec=True,
            return_value=spec,
        ),
        mock.patch.object(
            urllib.request, 'urlopen', autospec=True, side_effect=fake_urlopen
        ),
    ):
      resolved_dir = model_loader.resolve_openxr_mapper_dir_from_remote(
          _first_configured_major_version(),
          source=gnm_shape_specs.GNMRemoteSource.HTTP,
          cache_dir=cache_dir,
      )
      self.assertLen(requested_urls, 2)
      self.assertTrue(model_loader._is_mapper_dir_ready(resolved_dir, spec))

      (resolved_dir / 'model.tflite').write_bytes(
          b'corrupted-bytes'
      )
      self.assertFalse(model_loader._is_mapper_dir_ready(resolved_dir, spec))

      refreshed_dir = model_loader.resolve_openxr_mapper_dir_from_remote(
          _first_configured_major_version(),
          source=gnm_shape_specs.GNMRemoteSource.HTTP,
          cache_dir=cache_dir,
      )
      self.assertEqual(refreshed_dir, resolved_dir)
      self.assertLen(requested_urls, 4)
      self.assertEqual(
          (refreshed_dir / 'model.tflite').read_bytes(),
          tflite_bytes,
      )

  def test_http_download_rejects_sha256_mismatch_and_cleans_staging(self):
    spec = _make_spec(sha256_by_file={'metadata.json': '0' * 64})
    cache_dir = epath.Path(self.create_tempdir().full_path)
    with (
        mock.patch.object(
            catalog,
            'get_openxr_expression_mapper_spec',
            autospec=True,
            return_value=spec,
        ),
        mock.patch.object(
            urllib.request,
            'urlopen',
            autospec=True,
            return_value=_FakeHTTPResponse(b'wrong-bytes'),
        ),
    ):
      with self.assertRaisesRegex(ValueError, 'SHA-256 checksum mismatch'):
        model_loader.resolve_openxr_mapper_dir_from_remote(
            _first_configured_major_version(),
            source=gnm_shape_specs.GNMRemoteSource.HTTP,
            cache_dir=cache_dir,
        )
    target_dir = cache_dir / 'mappers' / 'openxr' / 'http' / spec.remote_subdir
    self.assertFalse(target_dir.exists())

  def test_http_download_cached_permissions_follow_umask(self):
    if os.name == 'nt':
      self.skipTest('POSIX permission bits are not meaningful on Windows.')
    spec = _make_spec()

    def fake_urlopen(request: urllib.request.Request, timeout: int = 120):
      del request, timeout
      return _FakeHTTPResponse(b'payload')

    for umask, file_mode, dir_mode in (
        (0o022, 0o644, 0o755),
        (0o002, 0o664, 0o775),
    ):
      with self.subTest(umask=oct(umask)):
        cache_dir = epath.Path(self.create_tempdir().full_path)
        old_umask = os.umask(umask)
        try:
          with (
              mock.patch.object(
                  catalog,
                  'get_openxr_expression_mapper_spec',
                  autospec=True,
                  return_value=spec,
              ),
              mock.patch.object(
                  urllib.request,
                  'urlopen',
                  autospec=True,
                  side_effect=fake_urlopen,
              ),
          ):
            resolved_dir = model_loader.resolve_openxr_mapper_dir_from_remote(
                _first_configured_major_version(),
                source=gnm_shape_specs.GNMRemoteSource.HTTP,
                cache_dir=cache_dir,
            )
        finally:
          os.umask(old_umask)
        self.assertEqual(
            stat.S_IMODE(os.stat(resolved_dir).st_mode), dir_mode
        )
        for filename in spec.remote_files:
          self.assertEqual(
              stat.S_IMODE(os.stat(resolved_dir / filename).st_mode),
              file_mode,
          )
        self.assertEmpty(list(resolved_dir.parent.glob('.*')))

  def test_http_download_rejects_truncated_response(self):
    cache_dir = epath.Path(self.create_tempdir().full_path)
    with mock.patch.object(
        urllib.request,
        'urlopen',
        autospec=True,
        return_value=_FakeHTTPResponse(b'short', content_length=100),
    ):
      with self.assertRaisesRegex(FileNotFoundError, 'Could not download'):
        model_loader.resolve_openxr_mapper_dir_from_remote(
            _first_configured_major_version(),
            source=gnm_shape_specs.GNMRemoteSource.HTTP,
            cache_dir=cache_dir,
        )

  def test_http_download_wraps_url_error(self):
    cache_dir = epath.Path(self.create_tempdir().full_path)
    with mock.patch.object(
        urllib.request,
        'urlopen',
        autospec=True,
        side_effect=urllib.error.URLError('network down'),
    ):
      with self.assertRaisesRegex(FileNotFoundError, 'Could not download'):
        model_loader.resolve_openxr_mapper_dir_from_remote(
            _first_configured_major_version(),
            source=gnm_shape_specs.GNMRemoteSource.HTTP,
            cache_dir=cache_dir,
        )

  def test_huggingface_download_via_sdk_and_sha256(self):
    metadata_bytes = b'{"gnm_shape_version": "V_TEST"}'
    tflite_bytes = b'hf-tflite-bytes'
    spec = _make_spec(
        sha256_by_file={
            'metadata.json': _sha256_hex(metadata_bytes),
            'model.tflite': _sha256_hex(tflite_bytes),
        }
    )
    hf_source_dir = epath.Path(self.create_tempdir().full_path)
    (hf_source_dir / 'metadata.json').write_bytes(metadata_bytes)
    (hf_source_dir / 'model.tflite').write_bytes(tflite_bytes)

    calls: list[dict[str, Any]] = []

    def fake_hf_hub_download(
        *,
        repo_id: str,
        filename: str,
        revision: str,
        cache_dir: str,
        force_download: bool,
    ) -> str:
      calls.append({
          'repo_id': repo_id,
          'filename': filename,
          'revision': revision,
          'cache_dir': cache_dir,
          'force_download': force_download,
      })
      return str(hf_source_dir / filename.rsplit('/', maxsplit=1)[-1])

    fake_hf_module = types.SimpleNamespace(hf_hub_download=fake_hf_hub_download)
    cache_dir = epath.Path(self.create_tempdir().full_path)
    with (
        mock.patch.object(
            catalog,
            'get_openxr_expression_mapper_spec',
            autospec=True,
            return_value=spec,
        ),
        mock.patch.object(
            importlib,
            'import_module',
            autospec=True,
            return_value=fake_hf_module,
        ),
    ):
      resolved_dir = model_loader.resolve_openxr_mapper_dir_from_remote(
          _first_configured_major_version(),
          source=gnm_shape_specs.GNMRemoteSource.HUGGING_FACE,
          cache_dir=cache_dir,
      )

    self.assertLen(calls, 2)
    self.assertEqual(calls[0]['repo_id'], 'google/test-expression-mapper')
    self.assertEqual(
        calls[0]['filename'],
        'v_test/tflite/gnm_head_pca_to_openxr/metadata.json',
    )
    self.assertEqual(
        (resolved_dir / 'model.tflite').read_bytes(),
        tflite_bytes,
    )

  def test_huggingface_falls_back_to_http_when_sdk_missing(self):
    cache_dir = epath.Path(self.create_tempdir().full_path)
    with (
        mock.patch.object(
            importlib,
            'import_module',
            autospec=True,
            side_effect=ImportError('no huggingface_hub'),
        ),
        mock.patch.object(
            urllib.request,
            'urlopen',
            autospec=True,
            side_effect=lambda req, timeout=120: _FakeHTTPResponse(b'cdn-data'),
        ),
    ):
      resolved_dir = model_loader.resolve_openxr_mapper_dir_from_remote(
          _first_configured_major_version(),
          source=gnm_shape_specs.GNMRemoteSource.HUGGING_FACE,
          cache_dir=cache_dir,
      )
    self.assertIn('hf_cdn', str(resolved_dir))
    self.assertEqual((resolved_dir / 'metadata.json').read_bytes(), b'cdn-data')

  def test_kaggle_download_succeeds_and_checks_missing_files(self):
    metadata_bytes = b'{"gnm_shape_version": "V_TEST"}'
    tflite_bytes = b'kaggle-tflite-bytes'
    spec = _make_spec(
        sha256_by_file={
            'model.tflite': _sha256_hex(tflite_bytes)
        }
    )
    kaggle_dir = epath.Path(self.create_tempdir().full_path)
    (kaggle_dir / 'metadata.json').write_bytes(metadata_bytes)
    (kaggle_dir / 'model.tflite').write_bytes(tflite_bytes)

    captured_handles: list[str] = []

    def fake_model_download(
        handle: str, *, force_download: bool = False
    ) -> str:
      del force_download
      captured_handles.append(handle)
      return str(kaggle_dir)

    fake_kaggle_module = types.SimpleNamespace(
        model_download=fake_model_download
    )
    cache_dir = epath.Path(self.create_tempdir().full_path)
    with (
        mock.patch.object(
            catalog,
            'get_openxr_expression_mapper_spec',
            autospec=True,
            return_value=spec,
        ),
        mock.patch.object(
            importlib,
            'import_module',
            autospec=True,
            return_value=fake_kaggle_module,
        ),
    ):
      resolved_dir = model_loader.resolve_openxr_mapper_dir_from_remote(
          _first_configured_major_version(),
          source=gnm_shape_specs.GNMRemoteSource.KAGGLE,
          cache_dir=cache_dir,
      )

    self.assertEqual(
        captured_handles,
        ['google/test-expression-mapper/tfLite/gnm_head_pca_to_openxr'],
    )
    self.assertEqual(
        (resolved_dir / 'model.tflite').read_bytes(),
        tflite_bytes,
    )

    # Missing required artifact raises FileNotFoundError.
    (kaggle_dir / 'metadata.json').unlink()
    with (
        mock.patch.object(
            catalog,
            'get_openxr_expression_mapper_spec',
            autospec=True,
            return_value=spec,
        ),
        mock.patch.object(
            importlib,
            'import_module',
            autospec=True,
            return_value=fake_kaggle_module,
        ),
    ):
      with self.assertRaisesRegex(FileNotFoundError, 'metadata.json'):
        model_loader.resolve_openxr_mapper_dir_from_remote(
            _first_configured_major_version(),
            source=gnm_shape_specs.GNMRemoteSource.KAGGLE,
            cache_dir=cache_dir,
            force_download=True,
        )

  def test_kaggle_raises_import_error_when_sdk_missing(self):
    cache_dir = epath.Path(self.create_tempdir().full_path)
    with mock.patch.object(
        importlib,
        'import_module',
        autospec=True,
        side_effect=ImportError('no kagglehub'),
    ):
      with self.assertRaisesRegex(ImportError, 'pip install kagglehub'):
        model_loader.resolve_openxr_mapper_dir_from_remote(
            _first_configured_major_version(),
            source=gnm_shape_specs.GNMRemoteSource.KAGGLE,
            cache_dir=cache_dir,
        )

  def test_unsupported_source_raises_value_error(self):
    with self.assertRaisesRegex(ValueError, 'Unsupported remote source'):
      model_loader.resolve_openxr_mapper_dir_from_remote(
          _first_configured_major_version(),
          source=cast(Any, 'ftp'),
          cache_dir=self.create_tempdir().full_path,
      )


if __name__ == '__main__':
  absltest.main()
