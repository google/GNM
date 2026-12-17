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

"""Schema validation tests for predictor metadata dataclasses.

Statically validates that every metadata dataclass in
`gnm.prediction.predictors.metadata` (and any nested `MetadataBase` submessage
reachable from its fields) conforms to the `MetadataBase` and
`ProtoJSONSerializableMixin` schema requirements:

* Inherits from `MetadataBase`.
* Declares `@dataclasses.dataclass(frozen=True, kw_only=True)`.
* Leaves `init=True` unchanged on both the class and every field.
* Annotates numeric and boolean scalar fields as non-optional native Python
  types, either required with no default or with zero defaults (`bool = False`,
  `int = 0`, `float = 0.0`), never optional unions or NumPy scalars
  (`np.int32`, `np.float32`, `np.generic`).
* Annotates singular `str`, `enum.Enum`, and nested `MetadataBase` fields either
  as optional `T | None` (or `None | T`) defaulting to `None`, or as required
  non-optional `T` with no default (except the four allowlisted legacy non-empty
  `GMRMetadata` string defaults).
* Annotates repeated fields as non-optional `tuple[ItemType, ...]` with a
  default of `()`.
"""

from collections.abc import Mapping, Sequence
import dataclasses
import enum
import importlib
import inspect
import math
import pathlib
import pkgutil
import types
import typing
from typing import Any, Union

from absl.testing import absltest
from absl.testing import parameterized
from gnm.prediction.predictors.metadata import metadata_base
from gnm.prediction.predictors.metadata import proto_json_serializable

_METADATA_PACKAGE = 'gnm.prediction.predictors.metadata'
_EXCLUDED_MODULES = frozenset({
    'metadata_base',
    'proto_json_serializable',
})
_SCALAR_DEFAULTS: Mapping[type[Any], Any] = types.MappingProxyType({
    bool: False,
    int: 0,
    float: 0.0,
})
# Legacy non-empty default string fields on `GMRMetadata`. New non-empty string
# defaults are prohibited; optional strings should use `str | None = None`.
_LEGACY_NON_EMPTY_STR_DEFAULTS: Mapping[tuple[str, str], str] = (
    types.MappingProxyType({
        ('GMRMetadata', 'identity_key'): 'identity',
        ('GMRMetadata', 'rotations_key'): 'rotations',
        ('GMRMetadata', 'translation_key'): 'translation',
        ('GMRMetadata', 'expression_key'): 'expression',
    })
)


def _discover_metadata_modules() -> Sequence[tuple[str, str]]:
  """Returns `(module_name, import_path)` pairs for metadata modules."""
  metadata_directory = pathlib.Path(metadata_base.__file__).parent
  module_test_cases: list[tuple[str, str]] = []
  for module_info in pkgutil.iter_modules([str(metadata_directory)]):
    if (
        not module_info.name.endswith('_test')
        and module_info.name not in _EXCLUDED_MODULES
    ):
      module_test_cases.append(
          (module_info.name, f'{_METADATA_PACKAGE}.{module_info.name}')
      )
  module_test_cases.sort()
  return tuple(module_test_cases)


def _validate_non_optional_scalar_default(
    cls: type[Any], field: dataclasses.Field[Any], scalar_type: type[Any]
) -> None:
  """Validates required or zero/false default for `bool`/`int`/`float`."""
  if field.default is dataclasses.MISSING:
    return
  expected = _SCALAR_DEFAULTS[scalar_type]
  default = field.default
  # Exact type check rejects `bool` for `int` and `np.float64` for `float`.
  is_exact_scalar = (
      type(default) is scalar_type  # pylint: disable=unidiomatic-typecheck
  )
  is_negative_zero = (
      scalar_type is float
      and isinstance(default, float)
      and math.copysign(1.0, default) < 0
  )
  if not is_exact_scalar or default != expected or is_negative_zero:
    raise TypeError(
        f'{cls.__name__}.{field.name}: `{scalar_type.__name__}` field must'
        f' omit its default (required) or default to {expected!r}, got'
        f' {default!r}.'
    )


def _validate_leaf_or_submessage(
    cls: type[Any],
    field_name: str,
    target_type: Any,
    visited: set[type[Any]],
) -> None:
  """Validates a leaf type or recurses into a nested `MetadataBase`."""
  if target_type in _SCALAR_DEFAULTS:
    return
  if isinstance(target_type, type):
    if target_type is str or issubclass(target_type, enum.Enum):
      return
    if issubclass(target_type, metadata_base.MetadataBase):
      _validate_metadata_class(target_type, visited)
      return
  raise TypeError(
      f'{cls.__name__}.{field_name}: unsupported field type {target_type!r}.'
      ' Expected `bool`, `int`, `float`, `str`, `Enum`, or `MetadataBase`.'
  )


def _validate_repeated_field(
    cls: type[Any],
    field: dataclasses.Field[Any],
    field_type: Any,
    visited: set[type[Any]],
) -> None:
  """Validates a repeated `tuple[ItemType, ...] = ()` field."""
  tuple_arguments = typing.get_args(field_type)
  if len(tuple_arguments) != 2 or tuple_arguments[1] is not Ellipsis:
    raise TypeError(
        f'{cls.__name__}.{field.name}: repeated tuple fields must use'
        f' variable-length `tuple[ItemType, ...]`, got {field_type!r}.'
    )
  if not isinstance(field.default, tuple) or field.default:
    # ProtoJSON omits empty repeated fields (`[]`) from JSON dicts, so
    # `from_proto_json_dict` relies on repeated fields defaulting to `()`.
    raise TypeError(
        f'{cls.__name__}.{field.name}: repeated tuple fields must default to'
        ' `()`.'
    )
  _validate_leaf_or_submessage(cls, field.name, tuple_arguments[0], visited)


def _validate_optional_field(
    cls: type[Any],
    field: dataclasses.Field[Any],
    field_type: Any,
    visited: set[type[Any]],
) -> None:
  """Validates a union annotation as `T | None = None`."""
  union_arguments = typing.get_args(field_type)
  if len(union_arguments) != 2 or types.NoneType not in union_arguments:
    raise TypeError(
        f'{cls.__name__}.{field.name}: union types other than `T | None` are'
        f' not supported, got {field_type!r}.'
    )
  inner_type = (
      union_arguments[1]
      if union_arguments[0] is types.NoneType
      else union_arguments[0]
  )
  if field.default is not None:
    # ProtoJSON omits unset optional fields from JSON dicts, so
    # `from_proto_json_dict` relies on optional fields defaulting to `None`.
    raise TypeError(
        f'{cls.__name__}.{field.name}: optional `T | None` fields must default'
        ' to `None`.'
    )
  if typing.get_origin(inner_type) is not None:
    raise TypeError(
        f'{cls.__name__}.{field.name}: unsupported container type'
        f' {field_type!r}; use non-optional `tuple[ItemType, ...]` for'
        ' repeated fields (proto `map` fields are not supported).'
    )
  if inner_type in _SCALAR_DEFAULTS:
    raise TypeError(
        f'{cls.__name__}.{field.name}: numeric and boolean scalar fields must'
        f' be non-optional (`{inner_type.__name__}`), got {field_type!r}.'
    )
  _validate_leaf_or_submessage(cls, field.name, inner_type, visited)


def _validate_field(
    cls: type[Any],
    field: dataclasses.Field[Any],
    field_type: Any,
    visited: set[type[Any]],
) -> None:
  """Validates one dataclass field and its default against ProtoJSON rules."""
  if field.default_factory is not dataclasses.MISSING:
    raise TypeError(
        f'{cls.__name__}.{field.name}: metadata fields must use a literal'
        ' default (or omit it when required), not `default_factory`.'
    )

  origin = typing.get_origin(field_type)
  if origin is tuple:
    _validate_repeated_field(cls, field, field_type, visited)
    return
  if origin in (types.UnionType, Union):
    _validate_optional_field(cls, field, field_type, visited)
    return
  if origin is not None:
    raise TypeError(
        f'{cls.__name__}.{field.name}: unsupported container type'
        f' {field_type!r}; use non-optional `tuple[ItemType, ...]` for'
        ' repeated fields (proto `map` fields are not supported).'
    )

  if field_type in _SCALAR_DEFAULTS:
    _validate_non_optional_scalar_default(cls, field, field_type)
    return

  _validate_leaf_or_submessage(cls, field.name, field_type, visited)
  if field.default is not dataclasses.MISSING:
    expected_legacy_default = _LEGACY_NON_EMPTY_STR_DEFAULTS.get(
        (cls.__name__, field.name)
    )
    if (
        field_type is str
        and expected_legacy_default is not None
        and type(field.default) is str  # pylint: disable=unidiomatic-typecheck
        and field.default == expected_legacy_default
    ):
      return
    raise TypeError(
        f'{cls.__name__}.{field.name}: `{field_type.__name__}` fields with a'
        f' default must be optional (`{field_type.__name__} | None = None`), or'
        ' omit the default to make the field required; got default'
        f' {field.default!r}.'
    )


def _validate_metadata_class(cls: type[Any], visited: set[type[Any]]) -> None:
  """Recursively validates a `MetadataBase` dataclass definition.

  Args:
    cls: Candidate metadata class to validate.
    visited: Set of already-visited classes to guard against recursive cycles.

  Raises:
    TypeError: If `cls` or any of its fields violates the schema contract.
  """
  if cls in visited:
    return
  visited.add(cls)

  if not issubclass(cls, metadata_base.MetadataBase):
    raise TypeError(f'{cls.__name__} must inherit from MetadataBase.')
  if '__dataclass_params__' not in cls.__dict__:
    raise TypeError(
        f'{cls.__name__} must be decorated with @dataclasses.dataclass.'
    )
  dataclass_parameters = cls.__dict__['__dataclass_params__']
  # Immutability (`frozen=True`) is enforced by `MetadataBase` at class
  # definition time; Python's `dataclasses` forbids non-frozen subclasses of a
  # frozen base class.
  if not dataclass_parameters.kw_only:
    raise TypeError(
        f'{cls.__name__} must declare'
        ' @dataclasses.dataclass(..., kw_only=True).'
    )
  if not dataclass_parameters.init:
    raise TypeError(
        f'{cls.__name__} must not declare @dataclasses.dataclass(init=False).'
    )
  if not dataclass_parameters.eq:
    raise TypeError(
        f'{cls.__name__} must not declare @dataclasses.dataclass(eq=False).'
    )

  field_types = typing.get_type_hints(cls)
  for field in dataclasses.fields(cls):
    if not field.init:
      # Every field must participate in the generated `__init__` so
      # `from_proto_json_dict` can instantiate a class with decoded keyword
      # arguments and let dataclass defaults apply to omitted fields.
      raise TypeError(f'{cls.__name__}.{field.name} must not set init=False.')
    _validate_field(cls, field, field_types[field.name], visited)


def _validate_dataclass_schema(cls: type[Any]) -> None:
  """Validates `cls` against ProtoJSON metadata dataclass schema rules.

  Enforces the static dataclass invariants required by `MetadataBase` and
  `ProtoJSONSerializableMixin` for Protobuf-JSON serialization
  (https://protobuf.dev/programming-guides/json/).

  Args:
    cls: Candidate metadata class to validate.

  Raises:
    TypeError: If `cls` or any of its fields violates the schema contract.
  """
  _validate_metadata_class(cls, visited=set())


class MetadataSchemaTest(parameterized.TestCase):
  """Enforces ProtoJSON dataclass schema rules across all metadata modules."""

  def test_metadata_base_enforces_frozen_subclasses(self) -> None:
    # Regression guard for `MetadataBase` itself: Python forbids non-frozen
    # subclasses of a frozen base dataclass at class definition time.
    with self.assertRaisesRegex(TypeError, 'non-frozen'):
      dataclasses.make_dataclass(
          '_NonFrozenMetadata',
          [('count', int, dataclasses.field(default=0))],
          bases=(metadata_base.MetadataBase,),
          frozen=False,
          kw_only=True,
      )

  @parameterized.named_parameters(*_discover_metadata_modules())
  def test_metadata_module_satisfies_schema_contract(
      self, module_import_path: str
  ) -> None:
    module = importlib.import_module(module_import_path)
    for _, member in inspect.getmembers(module, inspect.isclass):
      # Skip classes imported from other modules so each module test only
      # validates definitions declared in its own file.
      if member.__module__ != module.__name__:
        continue
      # Skip non-dataclass helper types (e.g. `StrEnum`s) while catching both
      # `@dataclass` classes missing `MetadataBase` and subclasses missing
      # `@dataclass`.
      is_serializable_subclass = issubclass(
          member, proto_json_serializable.ProtoJSONSerializableMixin
      )
      if dataclasses.is_dataclass(member) or is_serializable_subclass:
        with self.subTest(metadata_class=member.__qualname__):
          _validate_dataclass_schema(member)


if __name__ == '__main__':
  absltest.main()
