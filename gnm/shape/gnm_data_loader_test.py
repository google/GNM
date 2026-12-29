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

"""Unit tests verifying GNM model data loaders.

Tests loaders across runfiles and TFHub.
"""

# pylint: disable=protected-access

import io
import os
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
from gnm.shape import gnm_data_loader
from gnm.shape import gnm_data_schema
from gnm.shape import gnm_deformation_rig
from gnm.shape.data.versions import gnm_models_catalog
from gnm.shape.data.versions import gnm_specs
from gnm.shape.data.versions import gnm_test_catalog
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


def _make_placeholder_helper_rig() -> gnm_deformation_rig.DeformationRig:
  """Returns a 1-control-joint, 1-helper-joint placeholder rig."""
  return gnm_deformation_rig.DeformationRig(
      joint_names=('joint1', 'joint1_twist'),
      skinning_weights=np.array([[0.4], [0.6]], dtype=np.float32),
      control_joint_indices=(0, 0),
      twist_driver_indices=(gnm_deformation_rig.NO_TWIST_DRIVER, 0),
      twist_fractions=(0.0, 0.5),
  )


class GNMDataTest(parameterized.TestCase):

  def test_print_gnm_major_versions(self):
    """Prints all available GNMMajorVersion versions."""
    print('\nAvailable GNM Major Versions:')
    for version in gnm_specs.GNMMajorVersion:
      print(f'  {version.name}: {version.value}')

  def test_print_gnm_versions(self):
    """Prints all available GNMVersion versions."""
    print('\nAvailable GNM MajorMinor Versions:')
    for version in gnm_specs.GNMVersion:
      print(f'  {version.name}: {version.value}')


class GNMCustomFileLoadingTest(parameterized.TestCase):
  """Tests for loading GNM model data from custom files."""

  def setUp(self):
    super().setUp()
    self.temp_dir = epath.Path(self.create_tempdir().full_path)

  def _write_model(self, name: str = 'model.npz', **overrides) -> epath.Path:
    """Writes a valid dummy GNM model file, optionally overriding fields."""
    local_path = self.temp_dir / name
    np.savez(local_path, **(_get_dummy_gnm_data_dict() | overrides))
    return local_path

  @parameterized.named_parameters(
      ('path', epath.Path),
      ('str', str),
  )
  def test_load_model_from_custom_file_successful(self, path_type):
    """Exercises successful load_model_from_custom_file."""
    local_path = self._write_model()

    data = gnm_data_loader.load_model_from_custom_file(path_type(local_path))

    self.assertIsInstance(data, dict)
    self.assertEqual(data['version'], gnm_specs.GNMVersion('3.0'))
    self.assertEqual(data['variant'], gnm_specs.GNMVariant.HEAD)

  def test_load_model_from_custom_file_retains_extra_fields(self):
    local_path = self._write_model(extra_field=np.zeros((1,)))

    data = gnm_data_loader.load_model_from_custom_file(local_path)

    self.assertIn('extra_field', data)

  def test_load_model_from_custom_file_rereads_changed_file(self):
    """A model file that changed on disk is read again, not served stale."""
    local_path = self._write_model(joint_names=['joint1'])
    data1 = gnm_data_loader.load_model_from_custom_file(local_path)

    self._write_model(joint_names=['new_joint'])
    data2 = gnm_data_loader.load_model_from_custom_file(local_path)

    self.assertEqual(data1['joint_names'], ['joint1'])
    self.assertEqual(data2['joint_names'], ['new_joint'])

  def test_load_model_from_custom_file_fails_when_file_not_found(self):
    with self.assertRaisesRegex(ValueError, 'not found'):
      gnm_data_loader.load_model_from_custom_file(
          self.temp_dir / 'non_existent.npz'
      )

  def test_load_model_from_custom_file_fails_for_missing_fields(self):
    local_path = self.temp_dir / 'invalid_model.npz'
    np.savez(local_path, some_key='some_value')

    with self.assertRaisesRegex(
        ValueError, 'Required attribute version not found in GNM data'
    ):
      gnm_data_loader.load_model_from_custom_file(local_path)

  def test_load_model_from_custom_file_fails_for_unknown_version(self):
    local_path = self._write_model(version='99.0')

    with self.assertRaisesRegex(ValueError, 'Unknown GNM version: 99.0'):
      gnm_data_loader.load_model_from_custom_file(local_path)

  @parameterized.named_parameters(
      (
          'world_aligned_str',
          'world_aligned',
          gnm_data_schema.JointRotationFrame.WORLD_ALIGNED,
      ),
      (
          'bone_aligned_str',
          'bone_aligned',
          gnm_data_schema.JointRotationFrame.BONE_ALIGNED,
      ),
      (
          'numpy_str_scalar',
          np.str_('bone_aligned'),
          gnm_data_schema.JointRotationFrame.BONE_ALIGNED,
      ),
      (
          'enum_member',
          gnm_data_schema.JointRotationFrame.BONE_ALIGNED,
          gnm_data_schema.JointRotationFrame.BONE_ALIGNED,
      ),
  )
  def test_load_model_from_custom_file_parses_rotation_frame(
      self,
      raw_value: str,
      expected: gnm_data_schema.JointRotationFrame,
  ):
    local_path = self._write_model(
        name='with_rotation_frame.npz', rotation_frame=raw_value
    )

    data = gnm_data_loader.load_model_from_custom_file(local_path)

    self.assertIs(data['rotation_frame'], expected)

  def test_load_model_from_custom_file_omits_rotation_frame_when_absent(self):
    local_path = self._write_model(name='without_rotation_frame.npz')

    data = gnm_data_loader.load_model_from_custom_file(local_path)

    self.assertNotIn('rotation_frame', data)

  @parameterized.named_parameters(
      ('unknown_string', 'unknown'),
      ('uppercase_string', 'BONE_ALIGNED'),
      ('empty_string', ''),
      ('one_dimensional_array', np.array(['bone_aligned'])),
      ('bytes_scalar', np.array(b'bone_aligned')),
      ('integer_scalar', np.array(1)),
  )
  def test_load_model_from_custom_file_rejects_invalid_rotation_frame(
      self,
      invalid_value: object,
  ):
    local_path = self._write_model(
        name='invalid_rotation_frame.npz', rotation_frame=invalid_value
    )

    with self.assertRaisesRegex(ValueError, 'Unknown GNM rotation_frame'):
      gnm_data_loader.load_model_from_custom_file(local_path)

  def test_load_model_from_custom_file_folds_deformation_rig_keys(self):
    rig = _make_placeholder_helper_rig()
    local_path = self._write_model(name='with_rig.npz', **rig.to_flat_dict())

    data = gnm_data_loader.load_model_from_custom_file(local_path)

    self.assertEmpty([
        key for key in data if key.startswith(gnm_deformation_rig.KEY_PREFIX)
    ])
    loaded_rig = data['deformation_rig']
    self.assertIsInstance(loaded_rig, gnm_deformation_rig.DeformationRig)
    self.assertEqual(loaded_rig.joint_names, rig.joint_names)
    np.testing.assert_array_equal(
        loaded_rig.skinning_weights, rig.skinning_weights
    )
    np.testing.assert_array_equal(
        loaded_rig.control_joint_indices, rig.control_joint_indices
    )
    np.testing.assert_array_equal(
        loaded_rig.twist_driver_indices, rig.twist_driver_indices
    )
    np.testing.assert_array_equal(
        loaded_rig.twist_fractions, rig.twist_fractions
    )

  def test_load_model_from_custom_file_without_rig_keys_omits_deformation_rig(
      self,
  ):
    local_path = self._write_model(name='without_rig.npz')

    data = gnm_data_loader.load_model_from_custom_file(local_path)

    self.assertNotIn('deformation_rig', data)

  def test_load_model_from_custom_file_partial_rig_keys_raises_key_error(self):
    rig_dict = _make_placeholder_helper_rig().to_flat_dict()
    dropped_key = f'{gnm_deformation_rig.KEY_PREFIX}twist_fractions'
    del rig_dict[dropped_key]
    local_path = self._write_model(name='partial_rig.npz', **rig_dict)

    with self.assertRaisesRegex(
        KeyError, f'Missing deformation rig keys: {dropped_key}'
    ):
      gnm_data_loader.load_model_from_custom_file(local_path)

  def test_load_model_from_custom_file_unknown_rig_key_raises_value_error(self):
    rig_dict = _make_placeholder_helper_rig().to_flat_dict()
    rig_dict[f'{gnm_deformation_rig.KEY_PREFIX}unexpected'] = np.array([1])
    local_path = self._write_model(name='unknown_rig_key.npz', **rig_dict)

    with self.assertRaisesRegex(ValueError, 'Unknown deformation rig keys'):
      gnm_data_loader.load_model_from_custom_file(local_path)


class GNMRemoteModelLoadingTest(parameterized.TestCase):
  """Tests for remote model loading and caching in gnm_data_loader."""

  def setUp(self):
    super().setUp()
    self.temp_dir = epath.Path(self.create_tempdir().full_path)
    self.dummy_gnm_data_dict = _get_dummy_gnm_data_dict()

    # Save a dummy npz in temp_dir.
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **self.dummy_gnm_data_dict)
    self.dummy_npz_bytes = buffer.getvalue()

    # Dynamically determine the latest maintained version and an available
    # variant.
    version_key = gnm_test_catalog.MAINTAINED_MAJOR_VERSIONS[-1]
    self.test_version = gnm_specs.GNMMajorVersion(
        version_key.removeprefix('v')
    )
    variants = gnm_test_catalog.MAJOR_VERSION_TO_VARIANTS_MAP[version_key]
    if gnm_specs.GNMVariant.HEAD.value in variants:
      self.test_variant = gnm_specs.GNMVariant.HEAD
    else:
      self.test_variant = gnm_specs.GNMVariant(variants[0])
    version_dir_name = gnm_data_loader._get_version_dir_name(
        self.test_version
    )
    model_file_name = gnm_data_loader._get_model_filename(
        self.test_version, self.test_variant
    )
    self.dest_cache_file = self.temp_dir / version_dir_name / model_file_name
    # These tests use dummy model files, which cannot match released digests.
    self.enter_context(
        mock.patch.dict(gnm_models_catalog.SHA256_BY_MODEL_FILE, clear=True)
    )

  def test_get_default_gnm_cache_dir(self):
    with mock.patch.dict(os.environ, {'GNM_CACHE_DIR': '/custom/gnm/cache'}):
      self.assertEqual(
          gnm_data_loader.get_default_gnm_cache_dir(),
          epath.Path('/custom/gnm/cache'),
      )

    with mock.patch.dict(
        os.environ,
        {'XDG_CACHE_HOME': '/custom/xdg/cache'},
        clear=True,
    ):
      self.assertEqual(
          gnm_data_loader.get_default_gnm_cache_dir(),
          epath.Path('/custom/xdg/cache/gnm/models'),
      )

  def test_load_model_from_remote(self):
    def _fake_download(url, dest, *, expected_sha256):
      del url, expected_sha256
      dest.parent.mkdir(parents=True, exist_ok=True)
      dest.write_bytes(self.dummy_npz_bytes)
      return dest

    with mock.patch.object(
        oss_data_loaders, '_download_file', side_effect=_fake_download
    ) as mock_download:
      # First load: triggers download
      data1 = gnm_data_loader.load_model_from_remote(
          self.test_version,
          self.test_variant,
          cache_dir=self.temp_dir,
      )
      self.assertIsInstance(data1, dict)
      self.assertEqual(mock_download.call_count, 1)
      self.assertTrue(self.dest_cache_file.exists())

      # Second load: uses cached file directly, does not re-download
      data2 = gnm_data_loader.load_model_from_remote(
          self.test_version,
          self.test_variant,
          cache_dir=self.temp_dir,
      )
      self.assertIsInstance(data2, dict)
      self.assertEqual(mock_download.call_count, 1)

      # Force download: re-downloads even if cached
      data3 = gnm_data_loader.load_model_from_remote(
          self.test_version,
          self.test_variant,
          cache_dir=self.temp_dir,
          force_download=True,
      )
      self.assertIsInstance(data3, dict)
      self.assertEqual(mock_download.call_count, 2)

  def test_load_model_from_remote_with_str_cache_dir(self):
    def _fake_download(url, dest, *, expected_sha256):
      del url, expected_sha256
      dest.parent.mkdir(parents=True, exist_ok=True)
      dest.write_bytes(self.dummy_npz_bytes)
      return dest

    with mock.patch.object(
        oss_data_loaders, '_download_file', side_effect=_fake_download
    ):
      data = gnm_data_loader.load_model_from_remote(
          self.test_version,
          self.test_variant,
          cache_dir=str(self.temp_dir),
      )
      self.assertIsInstance(data, dict)
      self.assertTrue(self.dest_cache_file.exists())

  def test_load_model_from_remote_huggingface(self):
    dest_file = self.dest_cache_file
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    dest_file.write_bytes(self.dummy_npz_bytes)

    with mock.patch.object(
        oss_data_loaders,
        '_resolve_huggingface_model_file',
        return_value=dest_file,
    ) as mock_resolve:
      data = gnm_data_loader.load_model_from_remote(
          self.test_version,
          self.test_variant,
          source=gnm_specs.GNMRemoteSource.HUGGING_FACE,
          cache_dir=self.temp_dir,
      )
      self.assertIsInstance(data, dict)
      mock_resolve.assert_called_once_with(
          self.test_version,
          self.test_variant,
          self.temp_dir,
          False,
      )

  def test_load_model_from_remote_kaggle(self):
    dest_file = self.dest_cache_file
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    dest_file.write_bytes(self.dummy_npz_bytes)

    with mock.patch.object(
        oss_data_loaders,
        '_resolve_kaggle_model_file',
        return_value=dest_file,
    ) as mock_resolve:
      data = gnm_data_loader.load_model_from_remote(
          self.test_version,
          self.test_variant,
          source=gnm_specs.GNMRemoteSource.KAGGLE,
          cache_dir=self.temp_dir,
      )
      self.assertIsInstance(data, dict)
      mock_resolve.assert_called_once_with(
          self.test_version,
          self.test_variant,
          self.temp_dir,
          False,
      )


if __name__ == '__main__':
  absltest.main()
