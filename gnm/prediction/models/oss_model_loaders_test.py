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
import dataclasses
import hashlib
import http.client
import io
import os
import pathlib
import sys
import tarfile
from typing import Final, Self, cast
from unittest import mock
import urllib.error
import urllib.request

from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
from gnm import gnm_specs
from gnm.prediction.models import catalog
from gnm.prediction.models import oss_model_loaders
from gnm.prediction.models import test_versions
from gnm.shape import gnm_shape_specs

_GMR_KAGGLE_HANDLE: Final[str] = (
    f'google/gmr-v{test_versions.GMR_MAJOR_VERSION.value}/tfLite/'
    f'gmr_head_v{test_versions.GMR_SHAPE_VERSION.value.replace(".", "_")}'
)


class _FakeHTTPResponse:
  """Minimal HTTP response fake supporting context manager, read, and headers.

  Attributes:
    headers: Mapping of HTTP response headers (e.g. `Content-Length`).
  """

  def __init__(
      self,
      payload: bytes,
      *,
      content_length: int | None = None,
  ) -> None:
    self._buffer = io.BytesIO(payload)
    self.headers: Mapping[str, str] = (
        {'Content-Length': str(content_length)}
        if content_length is not None
        else {}
    )

  def __enter__(self) -> Self:
    return self

  def __exit__(self, exc_type, exc_val, exc_tb) -> None:
    del exc_type, exc_val, exc_tb
    self._buffer.close()

  def read(self, size: int = -1) -> bytes:
    return self._buffer.read(size)


def _create_tar_gz_bytes(entries: Mapping[str, bytes]) -> bytes:
  buffer = io.BytesIO()
  with tarfile.open(fileobj=buffer, mode='w:gz') as tar:
    for name, content in entries.items():
      tarinfo = tarfile.TarInfo(name=name)
      tarinfo.size = len(content)
      tar.addfile(tarinfo, io.BytesIO(content))
  return buffer.getvalue()


class OSSModelLoadersTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.temp_dir = epath.Path(self.create_tempdir().full_path)
    self.fake_saved_model_tar_bytes = _create_tar_gz_bytes({
        'metadata.json': b'{"model": "test_saved_model"}',
        'saved_model.pb': b'PB_BYTES',
    })
    self.fake_tflite_bytes = b'TFLITE_BYTES'
    self.fake_metadata_bytes = b'{"model": "test_tflite"}'
    self.fake_saved_model_spec = catalog.ModelArtifactSpec(
        task=catalog.PredictionTask.GMR,
        version=gnm_specs.GNMMajorVersion.V3,
        minor_version=0,
        variant=gnm_shape_specs.GNMShapeVariant.HEAD,
        preset_name='test_saved_model',
        model_format=catalog.ModelFormat.SAVED_MODEL,
        default_signature='inference_with_camera_to_image',
        remote_spec=catalog.HuggingFaceHttpSpec(
            repo_id='google/gnm-prediction-v3',
            subdir='v3_0/gmr/head/test_saved_model',
            files=('checkpoint.tar.gz',),
        ),
    )

  def test_get_default_prediction_cache_dir_prediction_env(self):
    with mock.patch.dict(
        os.environ, {'GNM_PREDICTION_CACHE_DIR': '/custom/pred/cache'}
    ):
      self.assertEqual(
          oss_model_loaders.get_default_prediction_cache_dir(),
          epath.Path('/custom/pred/cache'),
      )

  def test_get_default_prediction_cache_dir_gnm_env(self):
    with mock.patch.dict(
        os.environ,
        {'GNM_CACHE_DIR': '/custom/gnm/cache'},
        clear=True,
    ):
      self.assertEqual(
          oss_model_loaders.get_default_prediction_cache_dir(),
          epath.Path('/custom/gnm/cache/prediction'),
      )

  def test_get_default_prediction_cache_dir_xdg_env(self):
    with mock.patch.dict(
        os.environ,
        {'XDG_CACHE_HOME': '/custom/xdg/cache'},
        clear=True,
    ):
      self.assertEqual(
          oss_model_loaders.get_default_prediction_cache_dir(),
          epath.Path('/custom/xdg/cache/gnm/prediction'),
      )

  def test_get_default_prediction_cache_dir_default_fallback(self):
    environment_without_cache_overrides = {
        key: value
        for key, value in os.environ.items()
        if key
        not in (
            'GNM_PREDICTION_CACHE_DIR',
            'GNM_CACHE_DIR',
            'XDG_CACHE_HOME',
        )
    }
    with mock.patch.dict(
        os.environ, environment_without_cache_overrides, clear=True
    ):
      expected = epath.Path(
          pathlib.Path('~/.cache/gnm/prediction').expanduser()
      )
      self.assertEqual(
          oss_model_loaders.get_default_prediction_cache_dir(),
          expected,
      )

  def test_resolve_http_tar_gz_saved_model_and_caching(self):
    spec = self.fake_saved_model_spec
    download_calls = []

    def fake_urlopen(req, timeout=120):
      del timeout
      download_calls.append(req.full_url)
      return _FakeHTTPResponse(
          self.fake_saved_model_tar_bytes,
          content_length=len(self.fake_saved_model_tar_bytes),
      )

    with mock.patch.object(urllib.request, 'urlopen', side_effect=fake_urlopen):
      target_dir = oss_model_loaders.resolve_remote_checkpoint_dir(
          spec,
          cache_dir=self.temp_dir,
      )
      self.assertTrue((target_dir / 'metadata.json').exists())
      self.assertTrue((target_dir / 'saved_model.pb').exists())
      self.assertFalse((target_dir / 'checkpoint.tar.gz').exists())
      self.assertLen(download_calls, 1)

      target_dir_cached = oss_model_loaders.resolve_remote_checkpoint_dir(
          spec,
          cache_dir=self.temp_dir,
      )
      self.assertEqual(target_dir, target_dir_cached)
      self.assertLen(download_calls, 1)

      oss_model_loaders.resolve_remote_checkpoint_dir(
          spec,
          cache_dir=self.temp_dir,
          force_download=True,
      )
      self.assertLen(download_calls, 2)

  def test_resolve_http_minor_version_bump_downloads_to_new_cache_dir(self):
    spec_v3_0 = self.fake_saved_model_spec
    spec_v3_1 = dataclasses.replace(
        self.fake_saved_model_spec,
        minor_version=1,
        remote_spec=catalog.HuggingFaceHttpSpec(
            repo_id='google/gnm-prediction-v3',
            subdir='v3_1/gmr/head/test_saved_model',
            files=('checkpoint.tar.gz',),
        ),
    )
    v3_1_tar_bytes = _create_tar_gz_bytes({
        'metadata.json': b'{"model": "test_saved_model_v3_1"}',
        'saved_model.pb': b'PB_BYTES_V3_1',
    })
    download_calls = []

    def fake_urlopen(req, timeout=120):
      del timeout
      download_calls.append(req.full_url)
      if '/v3_1/' in req.full_url:
        return _FakeHTTPResponse(v3_1_tar_bytes)
      return _FakeHTTPResponse(self.fake_saved_model_tar_bytes)

    with mock.patch.object(urllib.request, 'urlopen', side_effect=fake_urlopen):
      dir_v3_0 = oss_model_loaders.resolve_remote_checkpoint_dir(
          spec_v3_0,
          cache_dir=self.temp_dir,
      )
      dir_v3_1 = oss_model_loaders.resolve_remote_checkpoint_dir(
          spec_v3_1,
          cache_dir=self.temp_dir,
      )
      self.assertNotEqual(dir_v3_0, dir_v3_1)
      self.assertIn('v3_0', dir_v3_0.parts)
      self.assertIn('v3_1', dir_v3_1.parts)
      self.assertEqual((dir_v3_0 / 'saved_model.pb').read_bytes(), b'PB_BYTES')
      self.assertEqual(
          (dir_v3_1 / 'saved_model.pb').read_bytes(), b'PB_BYTES_V3_1'
      )
      self.assertLen(download_calls, 2)

  def test_resolve_http_flat_tflite_with_sha256(self):
    metadata_hash = hashlib.sha256(self.fake_metadata_bytes).hexdigest()
    model_hash = hashlib.sha256(self.fake_tflite_bytes).hexdigest()
    spec = catalog.ModelArtifactSpec(
        task=catalog.PredictionTask.LANDMARKS,
        version=gnm_specs.GNMMajorVersion.V4,
        minor_version=0,
        variant=gnm_shape_specs.GNMShapeVariant.HEAD,
        preset_name='test_tflite',
        model_format=catalog.ModelFormat.TFLITE,
        default_signature='face_dense_599',
        remote_spec=catalog.HuggingFaceHttpSpec(
            repo_id='google/gnm-prediction-v4',
            subdir='v4_0/landmarks/head/test_tflite',
            files=('metadata.json', 'model.tflite'),
            sha256_by_file={
                'metadata.json': metadata_hash,
                'model.tflite': model_hash,
            },
        ),
    )

    def fake_urlopen(req, timeout=120):
      del timeout
      if req.full_url.endswith('metadata.json'):
        return _FakeHTTPResponse(self.fake_metadata_bytes)
      if req.full_url.endswith('model.tflite'):
        return _FakeHTTPResponse(self.fake_tflite_bytes)
      raise urllib.error.URLError('Not found')

    with mock.patch.object(urllib.request, 'urlopen', side_effect=fake_urlopen):
      target_dir = oss_model_loaders.resolve_remote_checkpoint_dir(
          spec,
          cache_dir=self.temp_dir,
      )
      self.assertTrue((target_dir / 'metadata.json').exists())
      self.assertTrue((target_dir / 'model.tflite').exists())

  def test_resolve_http_flat_tflite_sha256_mismatch_raises(self):
    spec = catalog.ModelArtifactSpec(
        task=catalog.PredictionTask.LANDMARKS,
        version=gnm_specs.GNMMajorVersion.V4,
        minor_version=0,
        variant=gnm_shape_specs.GNMShapeVariant.HEAD,
        preset_name='test_tflite_mismatch',
        model_format=catalog.ModelFormat.TFLITE,
        default_signature='face_dense_599',
        remote_spec=catalog.HuggingFaceHttpSpec(
            repo_id='google/gnm-prediction-v4',
            subdir='v4_0/landmarks/head/test_tflite_mismatch',
            files=('metadata.json', 'model.tflite'),
            sha256_by_file={'metadata.json': '0' * 64},
        ),
    )

    def fake_urlopen(req, timeout=120):
      del req, timeout
      return _FakeHTTPResponse(self.fake_metadata_bytes)

    with mock.patch.object(urllib.request, 'urlopen', side_effect=fake_urlopen):
      with self.assertRaises(ValueError):
        oss_model_loaders.resolve_remote_checkpoint_dir(
            spec,
            cache_dir=self.temp_dir,
        )

  def test_resolve_http_flat_tflite_sha256_mismatch_is_atomic_and_recovers(
      self,
  ):
    metadata_hash = hashlib.sha256(self.fake_metadata_bytes).hexdigest()
    model_hash = hashlib.sha256(self.fake_tflite_bytes).hexdigest()
    spec = catalog.ModelArtifactSpec(
        task=catalog.PredictionTask.LANDMARKS,
        version=gnm_specs.GNMMajorVersion.V4,
        minor_version=0,
        variant=gnm_shape_specs.GNMShapeVariant.HEAD,
        preset_name='test_tflite_atomic_recovery',
        model_format=catalog.ModelFormat.TFLITE,
        default_signature='face_dense_599',
        remote_spec=catalog.HuggingFaceHttpSpec(
            repo_id='google/gnm-prediction-v4',
            subdir='v4_0/landmarks/head/test_tflite_atomic_recovery',
            files=('metadata.json', 'model.tflite'),
            sha256_by_file={
                'metadata.json': metadata_hash,
                'model.tflite': model_hash,
            },
        ),
    )
    target_dir = self.temp_dir / spec.cache_subdir
    serve_corrupt_model = True

    def fake_urlopen(req, timeout=120):
      del timeout
      if req.full_url.endswith('metadata.json'):
        return _FakeHTTPResponse(self.fake_metadata_bytes)
      if req.full_url.endswith('model.tflite'):
        if serve_corrupt_model:
          return _FakeHTTPResponse(b'CORRUPT_TFLITE_BYTES')
        return _FakeHTTPResponse(self.fake_tflite_bytes)
      raise urllib.error.URLError('Not found')

    with mock.patch.object(urllib.request, 'urlopen', side_effect=fake_urlopen):
      with self.assertRaisesRegex(ValueError, 'SHA-256 checksum mismatch'):
        oss_model_loaders.resolve_remote_checkpoint_dir(
            spec,
            cache_dir=self.temp_dir,
            force_download=False,
        )

      self.assertFalse(target_dir.exists())
      self.assertEmpty(list(target_dir.parent.glob('.*.staging.*')))

      serve_corrupt_model = False
      resolved_dir = oss_model_loaders.resolve_remote_checkpoint_dir(
          spec,
          cache_dir=self.temp_dir,
          force_download=False,
      )
      self.assertEqual(resolved_dir, target_dir)
      self.assertEqual(
          (target_dir / 'model.tflite').read_bytes(),
          self.fake_tflite_bytes,
      )

  def test_resolve_http_truncated_content_length_raises_file_not_found(self):
    spec = catalog.get_landmark_model_spec(
        gnm_specs.GNMMajorVersion.V4,
        gnm_shape_specs.GNMShapeVariant.HEAD,
    )
    target_dir = self.temp_dir / spec.cache_subdir

    def fake_urlopen(req, timeout=120):
      del req, timeout
      return _FakeHTTPResponse(
          self.fake_metadata_bytes,
          content_length=len(self.fake_metadata_bytes) + 100,
      )

    with mock.patch.object(urllib.request, 'urlopen', side_effect=fake_urlopen):
      with self.assertRaises(FileNotFoundError):
        oss_model_loaders.resolve_remote_checkpoint_dir(
            spec,
            cache_dir=self.temp_dir,
        )

    self.assertFalse(target_dir.exists())
    self.assertEmpty(list(target_dir.parent.glob('.*.staging.*')))

  def test_resolve_http_protocol_error_raises_file_not_found(self):
    spec = catalog.get_landmark_model_spec(
        gnm_specs.GNMMajorVersion.V4,
        gnm_shape_specs.GNMShapeVariant.HEAD,
    )
    target_dir = self.temp_dir / spec.cache_subdir

    with mock.patch.object(
        urllib.request,
        'urlopen',
        side_effect=http.client.IncompleteRead(b'partial', 10),
    ):
      with self.assertRaises(FileNotFoundError):
        oss_model_loaders.resolve_remote_checkpoint_dir(
            spec,
            cache_dir=self.temp_dir,
        )

    self.assertFalse(target_dir.exists())
    self.assertEmpty(list(target_dir.parent.glob('.*.staging.*')))

  def test_resolve_huggingface_hub_success(self):
    spec = dataclasses.replace(
        self.fake_saved_model_spec,
        remote_spec=catalog.HuggingFaceSpec(
            repo_id='google/gnm-prediction-v3',
            subdir='v3_0/gmr/head/test_saved_model',
            files=('checkpoint.tar.gz',),
        ),
    )
    tar_stage_file = self.temp_dir / 'staged_checkpoint.tar.gz'
    tar_stage_file.write_bytes(self.fake_saved_model_tar_bytes)

    mock_hf = mock.MagicMock()
    mock_hf.hf_hub_download.return_value = str(tar_stage_file)

    with mock.patch.dict(sys.modules, {'huggingface_hub': mock_hf}):
      target_dir = oss_model_loaders.resolve_remote_checkpoint_dir(
          spec,
          cache_dir=self.temp_dir,
      )
      self.assertTrue((target_dir / 'metadata.json').exists())
      self.assertTrue((target_dir / 'saved_model.pb').exists())
      self.assertIn('hf', target_dir.parts)

  def test_resolve_huggingface_download_error_raises_file_not_found(self):
    spec = catalog.get_gmr_model_spec(
        test_versions.GMR_MAJOR_VERSION,
        gnm_shape_specs.GNMShapeVariant.HEAD,
        catalog.GMRModelPreset.VIT_LARGE,
        source=gnm_shape_specs.GNMRemoteSource.HUGGING_FACE,
    )
    mock_hf = mock.MagicMock()
    mock_hf.hf_hub_download.side_effect = RuntimeError('HF 503')

    with mock.patch.dict(sys.modules, {'huggingface_hub': mock_hf}):
      with self.assertRaises(FileNotFoundError):
        oss_model_loaders.resolve_remote_checkpoint_dir(
            spec,
            cache_dir=self.temp_dir,
        )

  def test_resolve_huggingface_import_error_falls_back_to_cdn(self):
    spec = dataclasses.replace(
        self.fake_saved_model_spec,
        remote_spec=catalog.HuggingFaceSpec(
            repo_id='google/gnm-prediction-v3',
            subdir='v3_0/gmr/head/test_saved_model',
            files=('checkpoint.tar.gz',),
        ),
    )

    def fake_urlopen(req, timeout=120):
      del req, timeout
      return _FakeHTTPResponse(self.fake_saved_model_tar_bytes)

    with mock.patch.dict(sys.modules, {'huggingface_hub': None}):
      with mock.patch.object(
          urllib.request, 'urlopen', side_effect=fake_urlopen
      ):
        target_dir = oss_model_loaders.resolve_remote_checkpoint_dir(
            spec,
            cache_dir=self.temp_dir,
        )
        self.assertTrue((target_dir / 'metadata.json').exists())
        self.assertTrue((target_dir / 'saved_model.pb').exists())
        self.assertIn('hf_cdn', target_dir.parts)

  def test_resolve_kaggle_success_uses_subdir_version_and_caches(self):
    spec = catalog.ModelArtifactSpec(
        task=catalog.PredictionTask.GMR,
        version=test_versions.GMR_MAJOR_VERSION,
        minor_version=0,
        variant=gnm_shape_specs.GNMShapeVariant.HEAD,
        preset_name=catalog.GMRModelPreset.VIT_LARGE.value,
        model_format=catalog.ModelFormat.SAVED_MODEL,
        default_signature='inference_with_camera_to_image',
        remote_spec=catalog.KaggleSpec(
            handle=_GMR_KAGGLE_HANDLE,
            files=('checkpoint.tar.gz',),
            sha256_by_file={
                'checkpoint.tar.gz': (
                    hashlib.sha256(self.fake_saved_model_tar_bytes).hexdigest()
                ),
            },
        ),
    )
    kaggle_stage_dir = self.temp_dir / 'kaggle_stage'
    kaggle_stage_dir.mkdir(parents=True, exist_ok=True)
    tar_file = kaggle_stage_dir / 'checkpoint.tar.gz'
    tar_file.write_bytes(self.fake_saved_model_tar_bytes)
    # Extra unverified files beside the archive must not bypass extraction.
    (kaggle_stage_dir / 'metadata.json').write_bytes(b'{"tampered": true}')
    (kaggle_stage_dir / 'saved_model.pb').write_bytes(b'TAMPERED')

    mock_kaggle = mock.MagicMock()
    mock_kaggle.model_download.return_value = str(kaggle_stage_dir)

    with mock.patch.dict(sys.modules, {'kagglehub': mock_kaggle}):
      target_dir = oss_model_loaders.resolve_remote_checkpoint_dir(
          spec,
          cache_dir=self.temp_dir,
      )
      self.assertEqual(
          (target_dir / 'saved_model.pb').read_bytes(),
          b'PB_BYTES',
      )
      self.assertIn('kaggle', target_dir.parts)
      mock_kaggle.model_download.assert_called_once_with(
          _GMR_KAGGLE_HANDLE,
          force_download=False,
      )

      # Second call hits local extracted cache without calling kagglehub.
      cached_dir = oss_model_loaders.resolve_remote_checkpoint_dir(
          spec,
          cache_dir=self.temp_dir,
      )
      self.assertEqual(cached_dir, target_dir)
      mock_kaggle.model_download.assert_called_once()

  def test_resolve_kaggle_download_error_raises_file_not_found(self):
    spec = catalog.get_gmr_model_spec(
        test_versions.GMR_MAJOR_VERSION,
        gnm_shape_specs.GNMShapeVariant.HEAD,
        catalog.GMRModelPreset.VIT_LARGE,
        source=gnm_shape_specs.GNMRemoteSource.KAGGLE,
    )
    mock_kaggle = mock.MagicMock()
    mock_kaggle.model_download.side_effect = RuntimeError('Kaggle 500')

    with mock.patch.dict(sys.modules, {'kagglehub': mock_kaggle}):
      with self.assertRaises(FileNotFoundError):
        oss_model_loaders.resolve_remote_checkpoint_dir(
            spec,
            cache_dir=self.temp_dir,
        )

  def test_resolve_kaggle_missing_raises_import_error(self):
    spec = catalog.get_landmark_model_spec(
        gnm_specs.GNMMajorVersion.V4,
        gnm_shape_specs.GNMShapeVariant.HEAD,
        catalog.LandmarkModelPreset.VIT_LARGE,
        source=gnm_shape_specs.GNMRemoteSource.KAGGLE,
    )
    with mock.patch.dict(sys.modules, {'kagglehub': None}):
      with self.assertRaises(ImportError):
        oss_model_loaders.resolve_remote_checkpoint_dir(
            spec,
            cache_dir=self.temp_dir,
        )

  def test_resolve_invalid_source_raises_value_error(self):
    spec = dataclasses.replace(
        self.fake_saved_model_spec,
        remote_spec=cast(catalog.RemoteSpec, 'invalid_remote_spec'),
    )
    with self.assertRaises(ValueError):
      oss_model_loaders.resolve_remote_checkpoint_dir(
          spec,
          cache_dir=self.temp_dir,
      )

  def test_resolve_network_failure_raises_file_not_found(self):
    spec = catalog.get_landmark_model_spec(
        gnm_specs.GNMMajorVersion.V4,
        gnm_shape_specs.GNMShapeVariant.HEAD,
    )
    with mock.patch.object(
        urllib.request,
        'urlopen',
        side_effect=urllib.error.URLError('Network connection failed'),
    ):
      with self.assertRaises(FileNotFoundError):
        oss_model_loaders.resolve_remote_checkpoint_dir(
            spec,
            cache_dir=self.temp_dir,
        )

  def test_resolve_incomplete_archive_raises_file_not_found(self):
    incomplete_tar_bytes = _create_tar_gz_bytes({
        'other_file.txt': b'some content',
    })
    spec = self.fake_saved_model_spec
    with mock.patch.object(
        urllib.request,
        'urlopen',
        side_effect=lambda req, timeout=120: _FakeHTTPResponse(
            incomplete_tar_bytes
        ),
    ):
      with self.assertRaises(FileNotFoundError):
        oss_model_loaders.resolve_remote_checkpoint_dir(
            spec,
            cache_dir=self.temp_dir,
        )


if __name__ == '__main__':
  absltest.main()
