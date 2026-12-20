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

"""Unit tests for checkpoint_staging."""

import hashlib
import io
import os
import pathlib
import tarfile
import tempfile
from unittest import mock
import urllib.error
import urllib.request

from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
from gnm.prediction.models import catalog
from gnm.prediction.models import checkpoint_staging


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


class CheckpointStagingTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self._temp_dir_obj = tempfile.TemporaryDirectory()
    self.addCleanup(self._temp_dir_obj.cleanup)
    self.temp_dir = epath.Path(self._temp_dir_obj.name)

  def test_get_default_prediction_cache_dir_precedence(self):
    pred_dir = str(self.temp_dir / 'pred_cache')
    gnm_dir = str(self.temp_dir / 'gnm_cache')
    xdg_dir = str(self.temp_dir / 'xdg_cache')
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in (
            'GNM_PREDICTION_CACHE_DIR',
            'GNM_CACHE_DIR',
            'XDG_CACHE_HOME',
        )
    }

    with mock.patch.dict(
        os.environ,
        {
            **clean_env,
            'GNM_PREDICTION_CACHE_DIR': pred_dir,
            'GNM_CACHE_DIR': gnm_dir,
            'XDG_CACHE_HOME': xdg_dir,
        },
        clear=True,
    ):
      self.assertEqual(
          checkpoint_staging.get_default_prediction_cache_dir(),
          epath.Path(pred_dir),
      )

    with mock.patch.dict(
        os.environ,
        {
            **clean_env,
            'GNM_PREDICTION_CACHE_DIR': '',
            'GNM_CACHE_DIR': gnm_dir,
            'XDG_CACHE_HOME': xdg_dir,
        },
        clear=True,
    ):
      self.assertEqual(
          checkpoint_staging.get_default_prediction_cache_dir(),
          epath.Path(gnm_dir) / 'prediction',
      )

    with mock.patch.dict(
        os.environ,
        {**clean_env, 'XDG_CACHE_HOME': xdg_dir},
        clear=True,
    ):
      self.assertEqual(
          checkpoint_staging.get_default_prediction_cache_dir(),
          epath.Path(xdg_dir) / 'gnm' / 'prediction',
      )

    with mock.patch.dict(os.environ, clean_env, clear=True):
      self.assertEqual(
          checkpoint_staging.get_default_prediction_cache_dir(),
          epath.Path(pathlib.Path('~/.cache/gnm/prediction').expanduser()),
      )

  @parameterized.named_parameters(
      ('missing_metadata_saved_model', catalog.ModelFormat.SAVED_MODEL,
       ('saved_model.pb',), False),
      ('ready_saved_model', catalog.ModelFormat.SAVED_MODEL,
       ('metadata.json', 'saved_model.pb'), True),
      ('missing_weights_tflite', catalog.ModelFormat.TFLITE,
       ('metadata.json',), False),
      ('ambiguous_tflite', catalog.ModelFormat.TFLITE,
       ('metadata.json', 'a.tflite', 'b.tflite'), False),
      ('ready_tflite', catalog.ModelFormat.TFLITE,
       ('metadata.json', 'model.tflite'), True),
  )
  def test_is_checkpoint_ready(
      self,
      model_format: catalog.ModelFormat,
      filenames: tuple[str, ...],
      expected: bool,
  ):
    ckpt_dir = self.temp_dir / 'ckpt'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for name in filenames:
      (ckpt_dir / name).write_bytes(b'x')

    self.assertEqual(
        checkpoint_staging.is_checkpoint_ready(ckpt_dir, model_format),
        expected,
    )

  def test_verify_sha256_accepts_uppercase_and_rejects_mismatch(self):
    payload = b'checkpoint-weights'
    file_path = self.temp_dir / 'weights.bin'
    file_path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    checkpoint_staging.verify_sha256(file_path, digest.upper())

    with self.assertRaisesRegex(ValueError, 'SHA-256 checksum mismatch'):
      checkpoint_staging.verify_sha256(file_path, '0' * 64)

  def test_copy_file_streaming(self):
    payload = b'0123456789' * 20000
    src = self.temp_dir / 'src.bin'
    dst = self.temp_dir / 'dst.bin'
    src.write_bytes(payload)

    checkpoint_staging.copy_file_streaming(src, dst)
    self.assertEqual(dst.read_bytes(), payload)

  def test_download_file_success_and_sha256(self):
    payload = b'hello-model'
    digest = hashlib.sha256(payload).hexdigest()
    dest = self.temp_dir / 'sub' / 'model.bin'

    with mock.patch.object(
        urllib.request,
        'urlopen',
        return_value=_FakeHTTPResponse(payload, content_length=len(payload)),
    ):
      result = checkpoint_staging.download_file(
          'https://example.com/model.bin',
          dest,
          expected_sha256=digest,
      )

    self.assertEqual(result, dest)
    self.assertEqual(dest.read_bytes(), payload)
    self.assertEqual([p.name for p in dest.parent.iterdir()], ['model.bin'])

  def test_download_file_cleans_temp_file_on_errors(self):
    dest_dir = self.temp_dir / 'downloads'

    # Short read vs Content-Length.
    with mock.patch.object(
        urllib.request,
        'urlopen',
        return_value=_FakeHTTPResponse(b'abc', content_length=10),
    ):
      with self.assertRaises(FileNotFoundError):
        checkpoint_staging.download_file(
            'https://example.com/short.bin', dest_dir / 'short.bin'
        )
    self.assertEqual(list(dest_dir.iterdir()), [])

    # Network error.
    with mock.patch.object(
        urllib.request,
        'urlopen',
        side_effect=urllib.error.URLError('timed out'),
    ):
      with self.assertRaises(FileNotFoundError):
        checkpoint_staging.download_file(
            'https://example.com/err.bin', dest_dir / 'err.bin'
        )
    self.assertEqual(list(dest_dir.iterdir()), [])

    # Checksum mismatch.
    with mock.patch.object(
        urllib.request,
        'urlopen',
        return_value=_FakeHTTPResponse(b'bad', content_length=3),
    ):
      with self.assertRaisesRegex(ValueError, 'SHA-256 checksum mismatch'):
        checkpoint_staging.download_file(
            'https://example.com/bad.bin',
            dest_dir / 'bad.bin',
            expected_sha256='0' * 64,
        )
    self.assertEqual(list(dest_dir.iterdir()), [])

    # Atomic replace failure.
    with mock.patch.object(
        urllib.request,
        'urlopen',
        return_value=_FakeHTTPResponse(b'ok', content_length=2),
    ):
      with mock.patch.object(
          type(dest_dir / 'locked.bin'),
          'replace',
          side_effect=PermissionError('file locked'),
      ):
        with self.assertRaises(PermissionError):
          checkpoint_staging.download_file(
              'https://example.com/locked.bin', dest_dir / 'locked.bin'
          )
    self.assertEqual(list(dest_dir.iterdir()), [])

  def test_extract_tar_gz(self):
    archive_path = self.temp_dir / 'bundle.tar.gz'
    with tarfile.open(str(archive_path), 'w:gz') as tar:
      for name, data in (('metadata.json', b'{}'), ('saved_model.pb', b'pb')):
        info = tarfile.TarInfo(name=name)
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))

    out_dir = self.temp_dir / 'extracted' / 'model'
    checkpoint_staging.extract_tar_gz(archive_path, out_dir)
    self.assertEqual((out_dir / 'metadata.json').read_bytes(), b'{}')
    self.assertEqual((out_dir / 'saved_model.pb').read_bytes(), b'pb')

  def test_commit_staged_dir_incomplete_staging_cleans_up(self):
    target_dir = self.temp_dir / 'model'
    staging_dir = checkpoint_staging.create_staging_dir(target_dir)
    (staging_dir / 'metadata.json').write_bytes(b'{}')

    with self.assertRaisesRegex(FileNotFoundError, 'incomplete'):
      checkpoint_staging.commit_staged_dir(
          staging_dir,
          target_dir,
          catalog.ModelFormat.TFLITE,
          force_download=False,
      )
    self.assertFalse(staging_dir.exists())
    self.assertFalse(target_dir.exists())

  def test_commit_staged_dir_keeps_existing_when_not_forced(self):
    target_dir = self.temp_dir / 'model'
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / 'metadata.json').write_bytes(b'{"v": 1}')
    (target_dir / 'model.tflite').write_bytes(b'old')

    staging_dir = checkpoint_staging.create_staging_dir(target_dir)
    (staging_dir / 'metadata.json').write_bytes(b'{"v": 2}')
    (staging_dir / 'model.tflite').write_bytes(b'new')

    resolved = checkpoint_staging.commit_staged_dir(
        staging_dir,
        target_dir,
        catalog.ModelFormat.TFLITE,
        force_download=False,
    )
    self.assertEqual(resolved, target_dir)
    self.assertFalse(staging_dir.exists())
    self.assertEqual((target_dir / 'model.tflite').read_bytes(), b'old')

  def test_commit_staged_dir_force_download_replaces_and_cleans_backup(self):
    target_dir = self.temp_dir / 'model'
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / 'metadata.json').write_bytes(b'{"v": 1}')
    (target_dir / 'model.tflite').write_bytes(b'old')

    staging_dir = checkpoint_staging.create_staging_dir(target_dir)
    (staging_dir / 'metadata.json').write_bytes(b'{"v": 2}')
    (staging_dir / 'model.tflite').write_bytes(b'new')

    resolved = checkpoint_staging.commit_staged_dir(
        staging_dir,
        target_dir,
        catalog.ModelFormat.TFLITE,
        force_download=True,
    )
    self.assertEqual(resolved, target_dir)
    self.assertEqual((target_dir / 'model.tflite').read_bytes(), b'new')
    self.assertEqual([p.name for p in self.temp_dir.iterdir()], ['model'])

  def test_commit_staged_dir_backup_rename_failure_cleans_temp_dirs(self):
    target_dir = self.temp_dir / 'model'
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / 'metadata.json').write_bytes(b'{"v": 1}')
    (target_dir / 'model.tflite').write_bytes(b'old')

    staging_dir = checkpoint_staging.create_staging_dir(target_dir)
    (staging_dir / 'metadata.json').write_bytes(b'{"v": 2}')
    (staging_dir / 'model.tflite').write_bytes(b'new')

    with mock.patch.object(
        os, 'rename', side_effect=PermissionError('in use')
    ):
      with self.assertRaises(PermissionError):
        checkpoint_staging.commit_staged_dir(
            staging_dir,
            target_dir,
            catalog.ModelFormat.TFLITE,
            force_download=True,
        )

    self.assertEqual([p.name for p in self.temp_dir.iterdir()], ['model'])
    self.assertEqual((target_dir / 'model.tflite').read_bytes(), b'old')

  def test_commit_staged_dir_promote_failure_rolls_back_backup(self):
    target_dir = self.temp_dir / 'model'
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / 'metadata.json').write_bytes(b'{"v": 1}')
    (target_dir / 'model.tflite').write_bytes(b'old')

    staging_dir = checkpoint_staging.create_staging_dir(target_dir)
    (staging_dir / 'metadata.json').write_bytes(b'{"v": 2}')
    (staging_dir / 'model.tflite').write_bytes(b'new')

    real_rename = os.rename

    def fake_rename(src: str, dst: str) -> None:
      if src == str(staging_dir) and dst == str(target_dir):
        raise OSError('promote failed')
      real_rename(src, dst)

    with mock.patch.object(os, 'rename', side_effect=fake_rename):
      with self.assertRaises(OSError):
        checkpoint_staging.commit_staged_dir(
            staging_dir,
            target_dir,
            catalog.ModelFormat.TFLITE,
            force_download=True,
        )

    self.assertEqual([p.name for p in self.temp_dir.iterdir()], ['model'])
    self.assertEqual((target_dir / 'model.tflite').read_bytes(), b'old')

  def test_commit_staged_dir_returns_target_if_populated_concurrently(self):
    target_dir = self.temp_dir / 'model'
    staging_dir = checkpoint_staging.create_staging_dir(target_dir)
    (staging_dir / 'metadata.json').write_bytes(b'{"v": 2}')
    (staging_dir / 'model.tflite').write_bytes(b'new')

    def fake_rename(src: str, dst: str) -> None:
      del src, dst
      target_dir.mkdir(parents=True, exist_ok=True)
      (target_dir / 'metadata.json').write_bytes(b'{"v": 1}')
      (target_dir / 'model.tflite').write_bytes(b'winner')
      raise OSError('target exists')

    with mock.patch.object(os, 'rename', side_effect=fake_rename):
      resolved = checkpoint_staging.commit_staged_dir(
          staging_dir,
          target_dir,
          catalog.ModelFormat.TFLITE,
          force_download=False,
      )

    self.assertEqual(resolved, target_dir)
    self.assertFalse(staging_dir.exists())
    self.assertEqual((target_dir / 'model.tflite').read_bytes(), b'winner')


if __name__ == '__main__':
  absltest.main()
