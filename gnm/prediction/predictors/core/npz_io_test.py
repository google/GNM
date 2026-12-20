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

import io
import zipfile

from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
from gnm.prediction.predictors.core import npz_io
import numpy as np


class NpzIoTest(parameterized.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.sample_arrays = {
        'array_1': np.array([1, 2, 3], dtype=np.int32),
        'array_2': np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
    }

  def test_save_and_load_epath(self) -> None:
    path = epath.Path(self.create_tempdir().full_path) / 'test.npz'
    npz_io.save_npz(path, self.sample_arrays, compressed=True)
    loaded = npz_io.load_npz(path)
    self.assertEqual(set(loaded.keys()), {'array_1', 'array_2'})
    np.testing.assert_array_equal(
        loaded['array_1'], self.sample_arrays['array_1']
    )
    np.testing.assert_array_equal(
        loaded['array_2'], self.sample_arrays['array_2']
    )

  def test_save_and_load_str_path(self) -> None:
    str_path = str(epath.Path(self.create_tempdir().full_path) / 'test_str.npz')
    npz_io.save_npz(str_path, self.sample_arrays, compressed=False)
    loaded = npz_io.load_npz(str_path)
    self.assertEqual(set(loaded.keys()), {'array_1', 'array_2'})
    np.testing.assert_array_equal(
        loaded['array_1'], self.sample_arrays['array_1']
    )
    np.testing.assert_array_equal(
        loaded['array_2'], self.sample_arrays['array_2']
    )

  @parameterized.parameters(True, False)
  def test_save_and_load_bytes_io(self, compressed: bool) -> None:
    buffer = io.BytesIO()
    npz_io.save_npz(buffer, self.sample_arrays, compressed=compressed)
    buffer.seek(0)
    loaded = npz_io.load_npz(buffer)
    self.assertEqual(set(loaded.keys()), {'array_1', 'array_2'})
    np.testing.assert_array_equal(
        loaded['array_1'], self.sample_arrays['array_1']
    )
    np.testing.assert_array_equal(
        loaded['array_2'], self.sample_arrays['array_2']
    )

  def test_load_bytes(self) -> None:
    buffer = io.BytesIO()
    npz_io.save_npz(buffer, self.sample_arrays)
    raw_bytes = buffer.getvalue()
    loaded = npz_io.load_npz(raw_bytes)
    self.assertEqual(set(loaded.keys()), {'array_1', 'array_2'})
    np.testing.assert_array_equal(
        loaded['array_1'], self.sample_arrays['array_1']
    )
    np.testing.assert_array_equal(
        loaded['array_2'], self.sample_arrays['array_2']
    )

  def test_load_mapping(self) -> None:
    loaded = npz_io.load_npz(self.sample_arrays)
    self.assertEqual(set(loaded.keys()), {'array_1', 'array_2'})
    np.testing.assert_array_equal(
        loaded['array_1'], self.sample_arrays['array_1']
    )
    np.testing.assert_array_equal(
        loaded['array_2'], self.sample_arrays['array_2']
    )

  def test_load_npz_file(self) -> None:
    buffer = io.BytesIO()
    npz_io.save_npz(buffer, self.sample_arrays)
    buffer.seek(0)
    with np.load(buffer) as archive:
      loaded = npz_io.load_npz(archive)
      self.assertEqual(set(loaded.keys()), {'array_1', 'array_2'})
      np.testing.assert_array_equal(
          loaded['array_1'], self.sample_arrays['array_1']
      )
      np.testing.assert_array_equal(
          loaded['array_2'], self.sample_arrays['array_2']
      )

  @parameterized.parameters(True, False)
  def test_save_npz_rejects_structured_object_before_writing(
      self, compressed: bool
  ) -> None:
    bad_arrays = {
        'good': np.arange(3),
        'bad': np.zeros(1, dtype=[('nested', [('value', object)])]),
    }
    buffer = io.BytesIO(b'original contents')
    with self.assertRaisesRegex(ValueError, 'Object arrays cannot be saved'):
      npz_io.save_npz(buffer, bad_arrays, compressed=compressed)
    self.assertEqual(buffer.getvalue(), b'original contents')

  @parameterized.parameters(True, False)
  def test_save_npz_rejects_object_array(self, compressed: bool) -> None:
    bad_arrays = {'bad': np.array([{'key': 1}], dtype=object)}
    with self.assertRaisesRegex(ValueError, 'Object arrays cannot be saved'):
      npz_io.save_npz(io.BytesIO(), bad_arrays, compressed=compressed)

  def test_load_npz_rejects_pickled_archive_from_all_sources(self) -> None:
    raw_buffer = io.BytesIO()
    np.savez(
        raw_buffer,
        allow_pickle=True,
        bad=np.array([{'key': 1}], dtype=object),
    )
    raw_bytes = raw_buffer.getvalue()
    path = epath.Path(self.create_tempdir().full_path) / 'pickled.npz'
    path.write_bytes(raw_bytes)
    for source in (raw_bytes, io.BytesIO(raw_bytes), path):
      with self.assertRaisesRegex(ValueError, 'Object arrays cannot be loaded'):
        npz_io.load_npz(source)

  def test_load_npz_rejects_object_array_in_mapping(self) -> None:
    bad_arrays = {'bad': np.array([{'key': 1}], dtype=object)}
    with self.assertRaisesRegex(ValueError, 'Object arrays are not supported'):
      npz_io.load_npz(bad_arrays)

    raw_buffer = io.BytesIO()
    np.savez(raw_buffer, allow_pickle=True, **bad_arrays)
    raw_buffer.seek(0)
    with np.load(  # pylint: disable=g-unsafe-pickle-load
        raw_buffer, allow_pickle=True
    ) as archive:
      with self.assertRaisesRegex(
          ValueError, 'Object arrays are not supported'
      ):
        npz_io.load_npz(archive)

  def test_load_npz_rejects_single_npy_array(self) -> None:
    npy_buffer = io.BytesIO()
    np.save(
        npy_buffer,
        np.array([1, 2, 3], dtype=np.int32),
        allow_pickle=False,
    )
    with self.assertRaisesRegex(ValueError, r'Expected an \.npz archive'):
      npz_io.load_npz(npy_buffer.getvalue())

  @parameterized.parameters('empty', 'non_zip', 'truncated')
  def test_load_npz_rejects_invalid_bytes(self, payload_kind: str) -> None:
    if payload_kind == 'empty':
      payload = b''
    elif payload_kind == 'non_zip':
      payload = b'not an npz archive'
    else:
      buffer = io.BytesIO()
      npz_io.save_npz(buffer, self.sample_arrays)
      payload = buffer.getvalue()[:10]
    with self.assertRaises((EOFError, OSError, ValueError, zipfile.BadZipFile)):
      npz_io.load_npz(payload)

  def test_load_npz_missing_path_raises(self) -> None:
    missing_path = epath.Path(self.create_tempdir().full_path) / 'missing.npz'
    with self.assertRaisesRegex(FileNotFoundError, 'NPZ file does not exist'):
      npz_io.load_npz(missing_path)


if __name__ == '__main__':
  absltest.main()
