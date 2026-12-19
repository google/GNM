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

"""GNM data loader."""

import io
from typing import Any

from etils import epath
from gnm.shape import gnm_data_schema
from gnm.shape import gnm_deformation_rig
from gnm.shape import gnm_shape_specs_utils
from gnm.shape.data.versions import gnm_models_catalog
from gnm.shape.data.versions import gnm_specs
import numpy as np


_VARIANT_TO_MODEL_FILE_NAME_MAP = (
    gnm_models_catalog.VARIANT_TO_MODEL_FILE_NAME_MAP
)


def major_to_newest_full_version(
    major: gnm_specs.GNMMajorVersion,
) -> gnm_specs.GNMVersion:
  """Returns the newest GNMVersion for a given GNMMajorVersion."""
  return gnm_shape_specs_utils.major_to_newest_full_version(major)


def full_version_to_major(
    version: gnm_specs.GNMVersion,
) -> gnm_specs.GNMMajorVersion:
  """Returns the major version of a GNMVersion."""
  return gnm_shape_specs_utils.full_version_to_major(version)


def _get_version_dir_name(version: gnm_specs.GNMMajorVersion) -> str:
  """Returns directory name for version (e.g. 'v3_0')."""
  version_value = major_to_newest_full_version(version).value.replace('.', '_')
  return f'v{version_value}'


def _get_model_filename(
    version: gnm_specs.GNMMajorVersion,
    variant: gnm_specs.GNMVariant,
) -> str:
  """Returns filename for model variant (e.g. 'gnm_head.npz')."""
  del version
  return f'{_VARIANT_TO_MODEL_FILE_NAME_MAP[variant]}.npz'


def _load_model_dict_from_file(
    model_file: epath.Path,
    version: gnm_specs.GNMMajorVersion,
    variant: gnm_specs.GNMVariant,
) -> dict[str, Any]:
  """Loads and standardizes model dict from a local file path."""
  data_dict = _load_npz_bytes(model_file.read_bytes())

  del version, variant

  return _standardize_gnm_data_types(data_dict)


def get_default_gnm_cache_dir() -> epath.Path:
  """Returns the default directory for caching downloaded GNM models."""
  from gnm.shape.oss_data_loaders import oss_data_loaders  # pylint: disable=import-outside-toplevel
  return oss_data_loaders.get_default_gnm_cache_dir()


def load_model_from_remote(
    version: gnm_specs.GNMMajorVersion,
    variant: gnm_specs.GNMVariant,
    **kwargs: Any,
) -> dict[str, Any]:
  """Loads GNM model data from a remote source."""
  from gnm.shape.oss_data_loaders import oss_data_loaders  # pylint: disable=import-outside-toplevel
  return oss_data_loaders.load_model_from_remote(version, variant, **kwargs)
def load_model_from_custom_file(
    model_file: epath.PathLike,
) -> dict[str, Any]:
  """Loads GNM model data from a custom file path.

  Args:
    model_file: The path to the GNM model file (.npz) as Path or str.

  Returns:
    A dictionary of GNM data.

  Raises:
    KeyError: If the file contains some `deformation_rig/` keys but not all
      five required keys.
    ValueError: If the file does not exist, if required fields are missing
      during type standardization, if its version, variant, or
      `rotation_frame` is unknown, or if `deformation_rig/` entries contain an
      unknown key or invalid values.
  """
  model_file = epath.Path(model_file)
  if not model_file.exists():
    raise ValueError(f'The GNM model file "{model_file}" not found.')

  return _load_custom_gnm_data_from_bytes(model_file.read_bytes())


def _load_npz_bytes(model_bytes: bytes) -> dict[str, Any]:
  """Loads the content of an .npz model file into a dict of arrays."""
  with io.BytesIO(model_bytes) as f:
    return dict(np.load(f))


def _load_custom_gnm_data_from_bytes(
    model_bytes: bytes,
) -> dict[str, Any]:
  """Loads and standardizes custom GNM model content."""
  data_dict = _load_npz_bytes(model_bytes)
  return _standardize_gnm_data_types(data_dict)


def _standardize_gnm_data_types(data: dict[str, Any]) -> dict[str, Any]:
  """Standardizes the GNM data data types in-place.

  The data loaded from the .npz model files are defined as NumPy arrays. This
  function converts the items to their expected Python types (converting
  optional `rotation_frame` to `JointRotationFrame` when present and leaving it
  absent when omitted) and folds any `deformation_rig/` entries into a single
  `deformation_rig` `DeformationRig` entry via
  `DeformationRig.from_flat_dict()`.

  Args:
    data: The GNM data dict to standardize.

  Returns:
    The GNM data dict with standardized data types.

  Raises:
    KeyError: If `data` contains some `deformation_rig/` keys but not all five
      required keys.
    ValueError: If a required attribute is missing, if `version`, `variant`, or
      `rotation_frame` is unknown, or if `deformation_rig/` entries contain an
      unknown key or do not form a valid `DeformationRig`.
  """
  keys_to_standardize = (
      'version',
      'variant',
      'identity_names',
      'joint_names',
      'expression_names',
      'mesh_component_names',
      'vertex_group_names',
  )
  for k in keys_to_standardize:
    if k not in data:
      raise ValueError(f'Required attribute {k} not found in GNM data.')

  try:
    data['version'] = gnm_specs.GNMVersion(str(data['version']))
  except ValueError as e:
    version_val = data['version']
    raise ValueError(f'Unknown GNM version: {version_val}') from e
  try:
    data['variant'] = gnm_specs.GNMVariant(str(data['variant']))
  except ValueError as e:
    variant_val = data['variant']
    raise ValueError(f'Unknown GNM variant: {variant_val}') from e
  if 'rotation_frame' in data:
    raw_rotation_frame = str(data['rotation_frame'])
    try:
      data['rotation_frame'] = gnm_data_schema.JointRotationFrame(
          raw_rotation_frame
      )
    except ValueError as e:
      valid_frames = ', '.join(
          frame.value for frame in gnm_data_schema.JointRotationFrame
      )
      raise ValueError(
          f'Unknown GNM rotation_frame: {raw_rotation_frame!r}. Expected one'
          f' of: {valid_frames}.'
      ) from e
  for key in (
      'identity_names',
      'joint_names',
      'expression_names',
      'mesh_component_names',
      'vertex_group_names',
  ):
    data[key] = [str(v) for v in data[key]]

  rig_keys = [
      key for key in data if key.startswith(gnm_deformation_rig.KEY_PREFIX)
  ]
  if rig_keys:
    rig_data = {key: data[key] for key in rig_keys}
    rig = gnm_deformation_rig.DeformationRig.from_flat_dict(rig_data)
    for key in rig_keys:
      del data[key]
    data['deformation_rig'] = rig

  return data


def _rename_legacy_basis_names(data: dict[str, Any]) -> None:
  """Renames legacy identity and expression basis names to their new names."""
  if 'identity_names' in data:
    identity_renames = [
        ('eyeballs_', 'eyes_'),
    ]
    new_identity_names = []
    for name in data['identity_names']:
      name_str = str(name)
      for old_prefix, new_prefix in identity_renames:
        if name_str.startswith(old_prefix) and not name_str.startswith(
            new_prefix
        ):
          name_str = new_prefix + name_str[len(old_prefix) :]
          break
      new_identity_names.append(name_str)
    data['identity_names'] = new_identity_names

  if 'expression_names' in data:
    expression_renames = [
        ('left_eye_', 'left_eye_region_'),
        ('right_eye_', 'right_eye_region_'),
        ('mouth_', 'lower_face_region_'),
        ('eyeballs_', 'pupils_'),
    ]
    new_expression_names = []
    for name in data['expression_names']:
      name_str = str(name)
      for old_prefix, new_prefix in expression_renames:
        if name_str.startswith(old_prefix) and not name_str.startswith(
            new_prefix
        ):
          name_str = new_prefix + name_str[len(old_prefix) :]
          break
      new_expression_names.append(name_str)
    data['expression_names'] = new_expression_names


def _populate_legacy_vertex_group_aliases(data: dict[str, Any]) -> None:
  """Populates standardized aliases for legacy vertex groups."""
  if 'vertex_group_names' not in data or 'vertex_groups' not in data:
    return

  vertex_group_names_list = [str(v) for v in data['vertex_group_names']]
  vertex_group_weights_array = np.array(data['vertex_groups'], dtype=np.float32)
  if (
      vertex_group_weights_array.ndim != 2
      or len(vertex_group_names_list) != vertex_group_weights_array.shape[0]
  ):
    return

  index_lookup = {name: i for i, name in enumerate(vertex_group_names_list)}
  extra_group_names = []
  extra_group_weights = []

  # Mapping to retrieve new vertex group name by combinating legacy ones.
  # Note that this list is not exhaustive, and mostly here to support the
  # standard GNM API calls.
  vertex_group_mappings = {
      'upper_teeth_and_gums': ('upper_teeth',),
      'lower_teeth_and_gums': ('lower_teeth',),
      'eyes': ('left_eye', 'right_eye'),
      'eye_interiors': ('eyeball_interior',),
      'eye_exteriors': ('eyeball_exterior',),
      'scleras': ('sclera',),
      'irises': ('iris',),
      'pupils': ('pupil',),
      'ears': ('left_ear', 'right_ear'),
  }
  for target_group_name, source_group_names in vertex_group_mappings.items():
    if target_group_name not in index_lookup and all(
        name in index_lookup for name in source_group_names
    ):
      source_weights_list = [
          vertex_group_weights_array[index_lookup[name]]
          for name in source_group_names
      ]
      extra_group_names.append(target_group_name)
      extra_group_weights.append(np.maximum.reduce(source_weights_list))

  if extra_group_names:
    data['vertex_group_names'] = vertex_group_names_list + extra_group_names
    data['vertex_groups'] = np.concatenate(
        (vertex_group_weights_array, np.stack(extra_group_weights)), axis=0
    )
