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

"""Mixin for converting between ProtoJSON dictionaries and dataclasses."""

from collections.abc import Mapping
import dataclasses
import enum
import math
import types
import typing
from typing import Any, Final, Self, Union, cast
import warnings

import numpy as np

_INT32_MIN: Final[int] = -(2**31)
_INT32_MAX: Final[int] = 2**31 - 1


class ProtoJSONSerializableMixin:
  """Mixin converting between ProtoJSON dictionaries and dataclasses.

  Converts between Python metadata dataclasses and Protobuf-JSON dictionaries
  (https://protobuf.dev/programming-guides/json/).
  """

  @typing.final
  @classmethod
  def from_proto_json_dict(cls, json_dict: Mapping[str, Any]) -> Self:
    """Creates a dataclass instance from a ProtoJSON-compatible mapping.

    Unknown keys in `json_dict` are ignored while emitting a `UserWarning` so
    older client code remains forward-compatible with payloads produced by
    newer schema versions, and payloads containing removed deprecated fields
    remain compatible.

    Args:
      json_dict: JSON-decoded mapping of field names to serialized JSON values
        (strings, numbers, booleans, lists, nested dicts, or `None`).

    Returns:
      A new instance of the dataclass populated from `json_dict`, using
      dataclass field defaults for any omitted keys or explicit JSON `null`
      values on singular fields.

    Raises:
      TypeError: If a dataclass field omits its default value and the key is
        absent from `json_dict` (or `None` for a singular field).
      ValueError: If `json_dict` cannot be parsed as the dataclass, or if a
        field annotation is unsupported.
    """
    if not isinstance(json_dict, Mapping):
      raise ValueError(
          f'Expected JSON object mapping for {cls.__name__}, got {json_dict!r}.'
      )
    fields = dataclasses.fields(cast(Any, cls))
    unknown_keys = sorted(json_dict.keys() - {field.name for field in fields})
    if unknown_keys:
      # Ignore unknown keys with a warning so older client code stays
      # forward-compatible with newer schema versions and payloads containing
      # removed deprecated fields remain compatible.
      warnings.warn(
          f'Ignoring unknown JSON keys for {cls.__name__} (forward'
          f' compatibility): {unknown_keys}.',
          UserWarning,
          stacklevel=2,
      )
    dataclass_field_types = typing.get_type_hints(cls)
    field_values: dict[str, Any] = {}
    for field in fields:
      # Omitted JSON keys and explicit JSON `null` values on singular fields
      # fall through to the dataclass's own field default.
      if field.name in json_dict:
        parsed_value = _field_from_json(
            json_dict[field.name], dataclass_field_types[field.name]
        )
        if parsed_value is not None:
          field_values[field.name] = parsed_value
    return cast(Any, cls)(**field_values)

  @typing.final
  def to_proto_json_dict(self) -> dict[str, Any]:
    """Converts this instance to a Protobuf-JSON dictionary.

    Always emits non-optional fields (e.g. `bool`, `int`, `float`), even when
    at their default values (`False`, `0`, `0.0`). Omits fields whose value is
    `None` or an empty repeated `tuple` (`()`). Validates `int` fields against
    signed 32-bit `int32` bounds and snaps `float` fields via `np.float32` to
    catch overflow and non-finite values before writing JSON.

    Returns:
      A JSON-serializable dictionary mapping field names to Python primitives,
      lists, or nested dictionaries.

    Raises:
      ValueError: If a field holds an unsupported value type, an out-of-range
        32-bit `int`, or an out-of-range / non-finite `float`.
    """
    result: dict[str, Any] = {}
    for field in dataclasses.fields(cast(Any, self)):
      value = getattr(self, field.name)
      # Protobuf JSON omits unset optional fields (`None`) and empty repeated
      # fields (`()`).
      if value is None or (isinstance(value, tuple) and not value):
        continue
      result[field.name] = _value_to_json(value)
    return result


def _unwrap_optional_type(field_type: Any) -> Any:
  """Unwraps `T | None` (or `None | T`) to `T`, or returns bare `T` as-is.

  Union types other than `T | None` / `None | T` are rejected for Protobuf
  compatibility.

  Args:
    field_type: Resolved singular field type annotation to inspect.

  Returns:
    The unwrapped inner type `T` for `T | None` / `None | T`, or `field_type`
    unchanged if it is not a union.

  Raises:
    ValueError: If `field_type` is a union other than `T | None`.
  """
  if typing.get_origin(field_type) in (types.UnionType, Union):
    # `T | None` and `None | T` (as well as `typing.Optional`) produce a
    # 2-argument union containing `T` and `NoneType` (`types.UnionType` or
    # `typing.Union` across Python 3.12+).
    union_arguments = typing.get_args(field_type)
    if len(union_arguments) == 2 and types.NoneType in union_arguments:
      return (
          union_arguments[1]
          if union_arguments[0] is types.NoneType
          else union_arguments[0]
      )
    raise ValueError(
        'Dataclasses with union types other than `T | None` are not'
        f' supported, got {field_type!r}.'
    )
  return field_type


def _is_supported_leaf_type(target_type: Any) -> bool:
  """Returns whether `target_type` is a supported scalar, Enum, or message."""
  if not isinstance(target_type, type):
    return False
  return target_type in (str, bool, int, float) or issubclass(
      target_type, (enum.Enum, ProtoJSONSerializableMixin)
  )


def _field_from_json(json_value: Any, field_type: Any) -> Any:
  """Converts a decoded JSON field value into `field_type`.

  Returns `None` for JSON `null` on singular fields so callers skip setting the
  keyword argument and let the dataclass default apply.

  Args:
    json_value: Decoded JSON value (primitive, `list`, `dict`, or `None`).
    field_type: Resolved type annotation for the dataclass field.

  Returns:
    The converted Python value matching `field_type`, or `None` when
    `json_value` is `None` for a singular field.

  Raises:
    ValueError: If `field_type` is unsupported or `json_value` cannot be
      converted to `field_type`.
  """
  origin = typing.get_origin(field_type)
  # Decode repeated fields. Repeated proto fields are represented as lists in
  # JSON, but annotated as variable-length tuples (`tuple[T, ...]`) in the
  # frozen dataclass.
  if origin is tuple:
    tuple_arguments = typing.get_args(field_type)
    if len(tuple_arguments) != 2 or tuple_arguments[1] is not Ellipsis:
      raise ValueError(f'Unsupported field type {field_type!r}.')
    return _parse_repeated_field(json_value, tuple_arguments[0])

  if origin is not None and origin not in (types.UnionType, Union):
    raise ValueError(f'Unsupported field type {field_type!r}.')

  # Validate `inner_type` before returning `None` so invalid annotations such as
  # `tuple[str, ...] | None` or `bytes` are rejected even for JSON `null`.
  inner_type = _unwrap_optional_type(field_type)
  if not _is_supported_leaf_type(inner_type):
    raise ValueError(f'Unsupported field type {field_type!r}.')

  if json_value is None:
    return None
  return _leaf_from_json(json_value, inner_type)


def _leaf_from_json(json_value: Any, target_type: type[Any]) -> Any:
  """Converts a non-optional JSON leaf value into concrete `target_type`."""
  if target_type is str:
    return _parse_as_str(json_value)
  if target_type is bool:
    return _parse_as_bool(json_value)
  if target_type is int:
    return _parse_as_int(json_value)
  if target_type is float:
    return _parse_as_float(json_value)

  # Decode enums. Protobuf JSON serializes enum fields by member `.name`.
  if issubclass(target_type, enum.Enum):
    return _parse_as_enum(json_value, target_type)

  # Decode submessages. Submessages must have a corresponding Python dataclass
  # implementation that inherits from `ProtoJSONSerializableMixin`. Nested
  # submessages arrive as `dict`s (an empty `{}` constructs a default
  # submessage instance).
  if issubclass(target_type, ProtoJSONSerializableMixin):
    return target_type.from_proto_json_dict(json_value)

  raise ValueError(f'Unsupported field type {target_type!r}.')


def _parse_as_str(json_value: Any) -> str:
  """Validates that `json_value` is a JSON string."""
  if not isinstance(json_value, str):
    raise ValueError(f'Expected string for str field, got {json_value!r}.')
  return json_value


def _parse_as_bool(json_value: Any) -> bool:
  """Validates that `json_value` is a JSON boolean."""
  if not isinstance(json_value, bool):
    raise ValueError(f'Expected boolean for bool field, got {json_value!r}.')
  return json_value


def _parse_as_int(json_value: Any) -> int:
  """Validates that `json_value` is a JSON integer (not a `bool`)."""
  if not isinstance(json_value, int) or isinstance(json_value, bool):
    raise ValueError(f'Expected integer for int field, got {json_value!r}.')
  return json_value


def _parse_as_float(json_value: Any) -> float:
  """Validates `json_value` is a finite JSON number and returns `float`."""
  if isinstance(json_value, bool) or not isinstance(json_value, (int, float)):
    raise ValueError(f'Expected number for float field, got {json_value!r}.')
  # JSON numbers without a decimal point (e.g. C++ proto `1` for `1.0f`) decode
  # as `int`; convert to `float`, catching huge `int`s (e.g. `10**400`).
  try:
    value = float(json_value)
  except OverflowError as error:
    raise ValueError(f'Float {json_value} overflows Python float.') from error
  if not math.isfinite(value):
    raise ValueError(f'Non-finite float {json_value!r} is not supported.')
  return value


def _parse_repeated_field(
    json_value: Any, element_type: Any
) -> tuple[Any, ...]:
  """Parses a JSON `list` into a `tuple` of `element_type` values."""
  if not _is_supported_leaf_type(element_type):
    raise ValueError(f'Unsupported repeated element type {element_type!r}.')
  if not isinstance(json_value, list):
    raise ValueError(f'Expected list for repeated field, got {json_value!r}.')
  return tuple(_leaf_from_json(item, element_type) for item in json_value)


def _parse_as_enum(json_value: Any, enum_type: type[enum.Enum]) -> enum.Enum:
  """Parses a Protobuf-JSON enum member name string into `enum_type`."""
  if not isinstance(json_value, str):
    raise ValueError(
        f'Expected enum name string for {enum_type.__name__}, got'
        f' {json_value!r}.'
    )
  try:
    return enum_type[json_value]
  except KeyError as error:
    raise ValueError(
        f'{json_value!r} is not a valid {enum_type.__name__} name.'
    ) from error


def _serialize_int32(value: int) -> int:
  """Validates `value` fits in signed 32-bit `int32` bounds."""
  if value < _INT32_MIN or value > _INT32_MAX:
    raise ValueError(f'Integer {value} is outside signed 32-bit int32 bounds.')
  return value


def _serialize_float32(value: float) -> float:
  """Validates `value` via `np.float32` and returns shortest JSON `float`."""
  # Narrowing 64-bit `float` -> `np.float32` turns values beyond float32 range
  # into `±inf` (emitting a NumPy `RuntimeWarning` unless ignored).
  with np.errstate(over='ignore'):
    converted = np.float32(value)
  if not np.isfinite(converted):
    raise ValueError(f'Float {value} is outside finite 32-bit float32 bounds.')
  # Going through `str` snaps to shortest float32 decimal and avoids
  # float32-to-float64 representation noise (e.g. `0.9` becoming
  # `0.8999999761581421`, matching Protobuf `ToShortestFloat`).
  return float(str(converted))


def _value_to_json(field_value: Any) -> Any:
  """Recursively converts a dataclass field value for JSON serialization.

  Args:
    field_value: Dataclass field value to serialize.

  Returns:
    A `json.dumps`-serializable Python primitive (`str`, `bool`, `int`, or
    `float`), `list`, or `dict`.

  Raises:
    ValueError: If `field_value` is an unsupported type, an out-of-range
      32-bit `int`, or an out-of-range / non-finite `float`.
  """
  if isinstance(field_value, ProtoJSONSerializableMixin):
    return field_value.to_proto_json_dict()
  if isinstance(field_value, enum.Enum):
    return field_value.name
  if isinstance(field_value, tuple):
    return [_value_to_json(item) for item in field_value]
  if isinstance(field_value, (str, bool)):
    return field_value
  if isinstance(field_value, int):
    return _serialize_int32(field_value)
  if isinstance(field_value, float):
    return _serialize_float32(field_value)
  raise ValueError(
      f'Unsupported field value {field_value!r} of type {type(field_value)}.'
  )
