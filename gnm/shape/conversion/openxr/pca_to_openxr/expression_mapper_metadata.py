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

"""Companion metadata schema and validation for OpenXR expression mappers."""

from collections.abc import Mapping, Sequence
import dataclasses
import enum
import json
from typing import Any, Self, TypeVar

from etils import epath
from gnm import gnm_specs
from gnm.shape import gnm_shape_specs
from gnm.shape import gnm_shape_specs_utils

METADATA_FILENAME = 'metadata.json'

_EnumT = TypeVar('_EnumT', bound=enum.Enum)

_REQUIRED_KEYS = (
    'gnm_shape_version',
    'gnm_shape_variant',
    'input_dimension',
    'output_dimension',
    'input_expression_names',
    'output_expression_names',
)
_EXPECTED_SHAPE_VARIANT = gnm_shape_specs.GNMShapeVariant.HEAD


def _parse_enum_member(
    payload: Mapping[str, Any],
    key: str,
    enum_type: type[_EnumT],
) -> _EnumT:
  """Parses an enum member by name from `payload[key]`."""
  value = payload[key]
  if not isinstance(value, str):
    raise ValueError(
        f'Metadata field {key!r} must be a valid {enum_type.__name__} name,'
        f' got {value!r}.'
    )
  try:
    return enum_type[value]
  except KeyError as err:
    raise ValueError(
        f'Metadata field {key!r} must be a valid {enum_type.__name__} name,'
        f' got {value!r}.'
    ) from err


def _parse_positive_int(payload: Mapping[str, Any], key: str) -> int:
  """Parses a strictly positive integer field, rejecting booleans."""
  value = payload[key]
  if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
    raise ValueError(
        f'Metadata field {key!r} must be a positive integer, got {value!r}.'
    )
  return value


def _parse_expression_names(
    payload: Mapping[str, Any],
    key: str,
    *,
    expected_length: int,
) -> tuple[str, ...]:
  """Parses and validates a sequence of non-empty expression names."""
  raw_names = payload[key]
  if isinstance(raw_names, (str, bytes)) or not isinstance(raw_names, Sequence):
    raise ValueError(
        f'Metadata field {key!r} must be a sequence of strings, got'
        f' {type(raw_names).__name__}.'
    )
  names: list[str] = []
  for index, name in enumerate(raw_names):
    if not isinstance(name, str) or not name:
      raise ValueError(
          f'Metadata field {key!r} entry at index {index} must be a non-empty'
          f' string, got {name!r}.'
      )
    names.append(name)
  if len(names) != expected_length:
    raise ValueError(
        f'Metadata field {key!r} length {len(names)} does not match expected'
        f' dimension {expected_length}.'
    )
  return tuple(names)


@dataclasses.dataclass(frozen=True, kw_only=True)
class ExpressionMapperMetadata:
  """Validated companion `metadata.json` for an OpenXR expression mapper.

  Attributes:
    gnm_shape_version: Full target `gnm_shape_specs.GNMShapeVersion` (for
      example, `GNMShapeVersion.V4_0`).
    gnm_shape_variant: Target `gnm_shape_specs.GNMShapeVariant` (for example,
      `GNMShapeVariant.HEAD`).
    input_dimension: Expected GNM PCA expression input dimension.
    output_dimension: Expected OpenXR blendshape output dimension.
    input_expression_names: Ordered names for each input expression channel.
    output_expression_names: Ordered names for each output OpenXR blendshape.
  """

  gnm_shape_version: gnm_shape_specs.GNMShapeVersion
  gnm_shape_variant: gnm_shape_specs.GNMShapeVariant
  input_dimension: int
  output_dimension: int
  input_expression_names: tuple[str, ...]
  output_expression_names: tuple[str, ...]

  @classmethod
  def from_json_dict(cls, payload: Mapping[str, Any]) -> Self:
    """Parses and validates an `ExpressionMapperMetadata` from a JSON mapping.

    Args:
      payload: Decoded JSON object from `metadata.json`.

    Returns:
      Validated `ExpressionMapperMetadata` instance.

    Raises:
      ValueError: If `payload` is not a mapping, is missing required keys, or
        contains invalid field types or inconsistent dimensions.
    """
    if not isinstance(payload, Mapping):
      raise ValueError(
          'Expression mapper metadata must be a JSON object, got'
          f' {type(payload).__name__}.'
      )

    missing_keys = [key for key in _REQUIRED_KEYS if key not in payload]
    if missing_keys:
      raise ValueError(
          'Expression mapper metadata is missing required keys:'
          f' {missing_keys}.'
      )

    gnm_shape_version = _parse_enum_member(
        payload, 'gnm_shape_version', gnm_shape_specs.GNMShapeVersion
    )
    gnm_shape_variant = _parse_enum_member(
        payload, 'gnm_shape_variant', gnm_shape_specs.GNMShapeVariant
    )

    input_dimension = _parse_positive_int(payload, 'input_dimension')
    output_dimension = _parse_positive_int(payload, 'output_dimension')
    input_expression_names = _parse_expression_names(
        payload,
        'input_expression_names',
        expected_length=input_dimension,
    )
    output_expression_names = _parse_expression_names(
        payload,
        'output_expression_names',
        expected_length=output_dimension,
    )

    return cls(
        gnm_shape_version=gnm_shape_version,
        gnm_shape_variant=gnm_shape_variant,
        input_dimension=input_dimension,
        output_dimension=output_dimension,
        input_expression_names=input_expression_names,
        output_expression_names=output_expression_names,
    )

  @classmethod
  def from_json_file(cls, path: epath.PathLike) -> Self:
    """Loads and validates `ExpressionMapperMetadata` from a JSON file.

    Args:
      path: Path to a companion `metadata.json` file.

    Returns:
      Validated `ExpressionMapperMetadata` instance.

    Raises:
      FileNotFoundError: If `path` does not exist.
      ValueError: If the file is not valid JSON or fails schema validation.
    """
    metadata_path = epath.Path(path)
    raw_text = metadata_path.read_text(encoding='utf-8')
    try:
      payload = json.loads(raw_text)
    except json.JSONDecodeError as err:
      raise ValueError(
          f'Invalid JSON in expression mapper metadata {metadata_path}: {err}'
      ) from err
    return cls.from_json_dict(payload)

  def validate_against(
      self,
      *,
      gnm_version: gnm_specs.GNMMajorVersion,
      input_dimension: int,
      output_dimension: int,
  ) -> None:
    """Validates metadata compatibility against target version and tensors.

    Args:
      gnm_version: Expected target `gnm_specs.GNMMajorVersion`.
      input_dimension: Input expression dimension reported by the TFLite model.
      output_dimension: Output OpenXR dimension reported by the TFLite model.

    Raises:
      ValueError: If major version, variant, or input/output dimensions do not
        match.
    """
    metadata_major_version = gnm_shape_specs_utils.full_version_to_major(
        self.gnm_shape_version
    )
    if metadata_major_version != gnm_version:
      raise ValueError(
          f'Metadata gnm_shape_version {self.gnm_shape_version.name!r} is'
          f' incompatible with requested GNM major version {gnm_version.name}.'
      )

    if self.gnm_shape_variant != _EXPECTED_SHAPE_VARIANT:
      raise ValueError(
          f'Expected metadata gnm_shape_variant'
          f' {_EXPECTED_SHAPE_VARIANT.name!r},'
          f' got {self.gnm_shape_variant.name!r}.'
      )

    if self.input_dimension != input_dimension:
      raise ValueError(
          f'Metadata input_dimension ({self.input_dimension}) does not match'
          f' TFLite model input dimension ({input_dimension}).'
      )

    if self.output_dimension != output_dimension:
      raise ValueError(
          f'Metadata output_dimension ({self.output_dimension}) does not match'
          f' TFLite model output dimension ({output_dimension}).'
      )

    if len(self.input_expression_names) != input_dimension:
      raise ValueError(
          'Metadata input_expression_names length'
          f' ({len(self.input_expression_names)}) does not match TFLite model'
          f' input dimension ({input_dimension}).'
      )

    if len(self.output_expression_names) != output_dimension:
      raise ValueError(
          'Metadata output_expression_names length'
          f' ({len(self.output_expression_names)}) does not match TFLite model'
          f' output dimension ({output_dimension}).'
      )
