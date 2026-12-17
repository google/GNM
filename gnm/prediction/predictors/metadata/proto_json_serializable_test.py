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
import enum
import json
import types
from typing import Any, ClassVar, Union, cast

from absl.testing import absltest
from absl.testing import parameterized
from gnm.prediction.predictors.metadata import proto_json_serializable
import numpy as np


class _SampleMode(enum.StrEnum):
  FAST = 'fast'
  ACCURATE = 'accurate'


@dataclasses.dataclass(frozen=True, kw_only=True)
class _SampleChild(proto_json_serializable.ProtoJSONSerializableMixin):
  label: str | None = None
  weight: float = 0.0


@dataclasses.dataclass(frozen=True, kw_only=True)
class _SampleParent(proto_json_serializable.ProtoJSONSerializableMixin):
  DEFAULT_LABEL: ClassVar[str] = 'default'
  name: str | None = None
  count: int = 0
  scale: float = 0.0
  enabled: bool = False
  mode: _SampleMode | None = None
  tags: tuple[str, ...] = ()
  indices: tuple[int, ...] = ()
  children: tuple[_SampleChild, ...] = ()
  optional_child: _SampleChild | None = None


class ProtoJSONSerializableMixinTest(parameterized.TestCase):

  def test_round_trip_preserves_scalars_tuples_enums_and_nested_objects(
      self,
  ) -> None:
    json_dict = {
        'name': 'sample_config',
        'count': 3,
        'scale': 1.5,
        'enabled': True,
        'mode': 'ACCURATE',
        'tags': ['alpha', 'beta'],
        'indices': [0, 1, -2],
        'children': [
            {'label': 'first', 'weight': 0.25},
            {'label': 'second', 'weight': 0.75},
        ],
        'optional_child': {'label': 'extra', 'weight': 2.0},
    }

    parsed = _SampleParent.from_proto_json_dict(json_dict)

    self.assertEqual(
        parsed,
        _SampleParent(
            name='sample_config',
            count=3,
            scale=1.5,
            enabled=True,
            mode=_SampleMode.ACCURATE,
            tags=('alpha', 'beta'),
            indices=(0, 1, -2),
            children=(
                _SampleChild(label='first', weight=0.25),
                _SampleChild(label='second', weight=0.75),
            ),
            optional_child=_SampleChild(label='extra', weight=2.0),
        ),
    )
    self.assertIs(type(parsed.count), int)
    self.assertIs(type(parsed.scale), float)
    self.assertIs(type(parsed.enabled), bool)
    serialized = parsed.to_proto_json_dict()
    self.assertEqual(serialized, json_dict)
    self.assertEqual(json.loads(json.dumps(serialized)), json_dict)

  def test_from_proto_json_dict_uses_dataclass_defaults_for_omitted_keys(
      self,
  ) -> None:
    parsed = _SampleParent.from_proto_json_dict({})

    self.assertEqual(parsed, _SampleParent())
    self.assertEqual(
        parsed.to_proto_json_dict(),
        {'count': 0, 'scale': 0.0, 'enabled': False},
    )

  def test_to_proto_json_dict_emits_defaults_and_omits_empty_repeated(
      self,
  ) -> None:
    partial_parent = _SampleParent(name='sample', tags=(), children=())
    self.assertEqual(
        partial_parent.to_proto_json_dict(),
        {'name': 'sample', 'count': 0, 'scale': 0.0, 'enabled': False},
    )

    with_empty_child = _SampleParent(optional_child=_SampleChild())
    self.assertEqual(
        with_empty_child.to_proto_json_dict(),
        {
            'count': 0,
            'scale': 0.0,
            'enabled': False,
            'optional_child': {'weight': 0.0},
        },
    )

    with_non_empty_tags = _SampleParent(tags=('alpha',))
    self.assertEqual(
        with_non_empty_tags.to_proto_json_dict(),
        {'count': 0, 'scale': 0.0, 'enabled': False, 'tags': ['alpha']},
    )

  def test_from_proto_json_dict_preserves_falsy_non_none_values(self) -> None:
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _OptionalInt(proto_json_serializable.ProtoJSONSerializableMixin):
      count: int | None = None

    parsed_parent = _SampleParent.from_proto_json_dict({
        'name': '',
        'count': 0,
        'scale': 0.0,
        'enabled': False,
        'tags': [],
        'children': [],
    })

    self.assertEqual(
        parsed_parent,
        _SampleParent(
            name='',
            count=0,
            scale=0.0,
            enabled=False,
            tags=(),
            children=(),
        ),
    )
    self.assertIs(type(parsed_parent.count), int)
    self.assertIs(type(parsed_parent.scale), float)
    self.assertIs(parsed_parent.enabled, False)
    self.assertEqual(
        parsed_parent.to_proto_json_dict(),
        {'name': '', 'count': 0, 'scale': 0.0, 'enabled': False},
    )

    parsed_optional = _OptionalInt.from_proto_json_dict({'count': 0})
    self.assertEqual(parsed_optional, _OptionalInt(count=0))
    self.assertEqual(parsed_optional.to_proto_json_dict(), {'count': 0})

  def test_all_optional_submessage_round_trips_empty_dict_presence(
      self,
  ) -> None:
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _OptionalOnlyChild(
        proto_json_serializable.ProtoJSONSerializableMixin
    ):
      label: str | None = None

    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _OptionalOnlyParent(
        proto_json_serializable.ProtoJSONSerializableMixin
    ):
      optional_child: _OptionalOnlyChild | None = None
      children: tuple[_OptionalOnlyChild, ...] = ()

    self.assertEqual(_OptionalOnlyParent().to_proto_json_dict(), {})

    with_empty_child = _OptionalOnlyParent(
        optional_child=_OptionalOnlyChild(),
        children=(_OptionalOnlyChild(),),
    )
    serialized = with_empty_child.to_proto_json_dict()

    self.assertEqual(serialized, {'optional_child': {}, 'children': [{}]})
    self.assertEqual(
        _OptionalOnlyParent.from_proto_json_dict(serialized),
        with_empty_child,
    )

  def test_generic_non_optional_str_field_round_trips(self) -> None:
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _NonOptionalStr(proto_json_serializable.ProtoJSONSerializableMixin):
      value: str = ''

    parsed = _NonOptionalStr.from_proto_json_dict({'value': 'hello'})

    self.assertEqual(parsed, _NonOptionalStr(value='hello'))
    self.assertEqual(parsed.to_proto_json_dict(), {'value': 'hello'})
    self.assertEqual(
        _NonOptionalStr.from_proto_json_dict({'value': None}),
        _NonOptionalStr(value=''),
    )
    self.assertEqual(_NonOptionalStr().to_proto_json_dict(), {'value': ''})

  @parameterized.named_parameters(
      dict(
          testcase_name='top_level',
          json_dict={
              'name': 'sample',
              'future_field': 123,
              'another_future_field': 'extra',
          },
          expected_warning_regex=(
              r'Ignoring unknown JSON keys for _SampleParent \(forward'
              r" compatibility\): \['another_future_field', 'future_field'\]"
          ),
          expected_instance=_SampleParent(name='sample'),
          expected_serialized={
              'name': 'sample',
              'count': 0,
              'scale': 0.0,
              'enabled': False,
          },
      ),
      dict(
          testcase_name='nested_submessage',
          json_dict={
              'optional_child': {'label': 'nested', 'future_nested': True}
          },
          expected_warning_regex=(
              r'Ignoring unknown JSON keys for _SampleChild \(forward'
              r" compatibility\): \['future_nested'\]"
          ),
          expected_instance=_SampleParent(
              optional_child=_SampleChild(label='nested')
          ),
          expected_serialized={
              'count': 0,
              'scale': 0.0,
              'enabled': False,
              'optional_child': {'label': 'nested', 'weight': 0.0},
          },
      ),
  )
  def test_from_proto_json_dict_ignores_unknown_keys_with_warning(
      self,
      json_dict: Mapping[str, Any],
      expected_warning_regex: str,
      expected_instance: _SampleParent,
      expected_serialized: Mapping[str, Any],
  ) -> None:
    with self.assertWarnsRegex(UserWarning, expected_warning_regex):
      parsed = _SampleParent.from_proto_json_dict(json_dict)

    self.assertEqual(parsed, expected_instance)
    self.assertEqual(parsed.to_proto_json_dict(), expected_serialized)

  @parameterized.named_parameters(
      ('zero', 0, 0.0),
      ('small_int', 2, 2.0),
      ('int_above_int32_max', 3_000_000_000, 3_000_000_000.0),
  )
  def test_from_proto_json_dict_promotes_json_int_to_float(
      self, json_int: int, expected_float: float
  ) -> None:
    parsed = _SampleChild.from_proto_json_dict(
        {'label': 'unit', 'weight': json_int}
    )

    self.assertIs(type(parsed.weight), float)
    self.assertEqual(parsed.weight, expected_float)
    self.assertEqual(parsed.to_proto_json_dict()['weight'], expected_float)

  @parameterized.named_parameters(
      ('zero_point_nine', 0.9, 0.9),
      ('negative_zero_point_nine', -0.9, -0.9),
      ('zero_point_four_five', 0.45, 0.45),
      ('zero_point_one_plus_zero_point_two', 0.1 + 0.2, 0.3),
      ('one_third', 1.0 / 3.0, 0.33333334),
      (
          'max_float32_widened_float64',
          float(np.finfo(np.float32).max),
          3.4028235e38,
      ),
  )
  def test_to_proto_json_dict_snaps_to_shortest_float32_representation(
      self, float_value: float, expected_json_float: float
  ) -> None:
    instance = _SampleParent(scale=float_value)

    serialized = instance.to_proto_json_dict()

    self.assertIs(type(serialized['scale']), float)
    self.assertEqual(serialized['scale'], expected_json_float)
    reparsed = _SampleParent.from_proto_json_dict(serialized)
    self.assertEqual(reparsed.scale, expected_json_float)
    # Pass 2 is strictly identical once snapped to shortest float32 decimal.
    self.assertEqual(
        _SampleParent.from_proto_json_dict(reparsed.to_proto_json_dict()),
        reparsed,
    )

  @parameterized.named_parameters(
      ('min_int32', -(2**31)),
      ('max_int32', 2**31 - 1),
  )
  def test_round_trip_accepts_int32_boundary_values(
      self, boundary_value: int
  ) -> None:
    parsed = _SampleParent.from_proto_json_dict({'count': boundary_value})

    self.assertIs(type(parsed.count), int)
    self.assertEqual(parsed.count, boundary_value)
    self.assertEqual(parsed.to_proto_json_dict()['count'], boundary_value)

  @parameterized.named_parameters(
      ('min_float32', -3.4028235e38),
      ('max_float32', 3.4028235e38),
  )
  def test_round_trip_accepts_shortest_float32_boundary_values(
      self, boundary_value: float
  ) -> None:
    parsed = _SampleParent.from_proto_json_dict({'scale': boundary_value})

    self.assertIs(type(parsed.scale), float)
    self.assertEqual(parsed.scale, boundary_value)
    reparsed = _SampleParent.from_proto_json_dict(parsed.to_proto_json_dict())
    self.assertEqual(reparsed.scale, parsed.scale)

  @parameterized.named_parameters(
      ('below_min_int32', -(2**31) - 1),
      ('above_max_int32', 2**31),
      ('large_64bit_positive', 2**60),
      ('large_64bit_negative', -(2**60)),
  )
  def test_out_of_range_int32_accepted_on_read_and_rejected_on_write(
      self, out_of_range_value: int
  ) -> None:
    parsed = _SampleParent.from_proto_json_dict({'count': out_of_range_value})
    self.assertEqual(parsed.count, out_of_range_value)

    with self.assertRaisesRegex(ValueError, '32-bit int32'):
      parsed.to_proto_json_dict()

  @parameterized.named_parameters(
      ('below_min_int32', -(2**31) - 1),
      ('above_max_int32', 2**31),
  )
  def test_to_proto_json_dict_out_of_range_int32_in_tuple_raises_value_error(
      self, out_of_range_value: int
  ) -> None:
    parsed = _SampleParent.from_proto_json_dict(
        {'indices': [0, out_of_range_value]}
    )
    self.assertEqual(parsed.indices, (0, out_of_range_value))

    with self.assertRaisesRegex(ValueError, '32-bit int32'):
      parsed.to_proto_json_dict()

  @parameterized.named_parameters(
      ('above_max_float32', 1e39),
      ('below_min_float32', -1e39),
  )
  def test_out_of_range_float32_accepted_on_read_and_rejected_on_write(
      self, out_of_range_value: float
  ) -> None:
    parsed = _SampleParent.from_proto_json_dict({'scale': out_of_range_value})
    self.assertEqual(parsed.scale, out_of_range_value)

    with self.assertRaisesRegex(ValueError, '32-bit float32'):
      parsed.to_proto_json_dict()

  @parameterized.named_parameters(
      ('huge_integer_overflowing_float64', 10**400, 'overflows Python float'),
      ('nan', float('nan'), 'Non-finite float'),
      ('positive_infinity', float('inf'), 'Non-finite float'),
      ('negative_infinity', float('-inf'), 'Non-finite float'),
  )
  def test_from_proto_json_dict_invalid_or_non_finite_float_raises_value_error(
      self, invalid_float_value: int | float, expected_error_regex: str
  ) -> None:
    with self.assertRaisesRegex(ValueError, expected_error_regex):
      _SampleParent.from_proto_json_dict({'scale': invalid_float_value})

  @parameterized.named_parameters(
      ('nan', float('nan')),
      ('positive_infinity', float('inf')),
      ('negative_infinity', float('-inf')),
  )
  def test_to_proto_json_dict_non_finite_float_raises_value_error(
      self, non_finite_value: float
  ) -> None:
    instance = _SampleParent(scale=non_finite_value)

    with self.assertRaisesRegex(ValueError, '32-bit float32'):
      instance.to_proto_json_dict()

  @parameterized.named_parameters(
      ('boolean_true', True),
      ('boolean_false', False),
      ('float_number', 1.5),
      ('whole_number_float', 1.0),
      ('numeric_string', '42'),
  )
  def test_from_proto_json_dict_non_integer_for_int_field_raises_value_error(
      self, invalid_int_value: Any
  ) -> None:
    with self.assertRaises(ValueError):
      _SampleParent.from_proto_json_dict({'count': invalid_int_value})

  @parameterized.named_parameters(
      ('integer', 123),
      ('boolean_true', True),
      ('float_number', 1.5),
      ('list_of_strings', ['alpha']),
  )
  def test_from_proto_json_dict_non_string_for_str_field_raises_value_error(
      self, invalid_str_value: Any
  ) -> None:
    with self.assertRaises(ValueError):
      _SampleParent.from_proto_json_dict({'name': invalid_str_value})

  @parameterized.named_parameters(
      ('string_false', 'false'),
      ('string_true', 'true'),
      ('integer_zero', 0),
      ('integer_one', 1),
  )
  def test_from_proto_json_dict_non_boolean_for_bool_field_raises_value_error(
      self, invalid_bool_value: Any
  ) -> None:
    with self.assertRaises(ValueError):
      _SampleParent.from_proto_json_dict({'enabled': invalid_bool_value})

  @parameterized.named_parameters(
      ('boolean_true', True),
      ('boolean_false', False),
      ('numeric_string', '1.5'),
      ('proto_json_nan_string', 'NaN'),
      ('list_of_floats', [1.5]),
  )
  def test_from_proto_json_dict_non_number_for_float_field_raises_value_error(
      self, invalid_float_value: Any
  ) -> None:
    with self.assertRaises(ValueError):
      _SampleParent.from_proto_json_dict({'scale': invalid_float_value})

  @parameterized.named_parameters(
      ('numpy_int32', _SampleParent(count=cast(Any, np.int32(5)))),
      ('numpy_int64', _SampleParent(count=cast(Any, np.int64(5)))),
      ('numpy_float32', _SampleParent(scale=cast(Any, np.float32(1.5)))),
      ('numpy_bool', _SampleParent(enabled=cast(Any, np.bool_(True)))),
      (
          'numpy_int32_in_tuple',
          _SampleParent(indices=(1, cast(Any, np.int32(2)))),
      ),
      ('mutable_list', _SampleParent(tags=cast(Any, ['alpha']))),
      ('none_in_tuple', _SampleParent(tags=('alpha', cast(Any, None)))),
  )
  def test_to_proto_json_dict_unsupported_runtime_value_type_raises_value_error(
      self,
      instance: proto_json_serializable.ProtoJSONSerializableMixin,
  ) -> None:
    with self.assertRaisesRegex(ValueError, 'Unsupported field value'):
      instance.to_proto_json_dict()

  def test_to_proto_json_dict_numpy_float64_validates_and_returns_python_float(
      self,
  ) -> None:
    valid_instance = _SampleParent(scale=cast(Any, np.float64(0.9)))
    serialized = valid_instance.to_proto_json_dict()
    self.assertIs(type(serialized['scale']), float)
    self.assertEqual(serialized['scale'], 0.9)

    overflow_instance = _SampleParent(scale=cast(Any, np.float64(1e39)))
    with self.assertRaisesRegex(ValueError, '32-bit float32'):
      overflow_instance.to_proto_json_dict()

  @parameterized.named_parameters(
      ('omitted_key', {}),
      ('explicit_none', {'optional_child': None}),
  )
  def test_from_proto_json_dict_omitted_or_none_optional_submessage_is_none(
      self, json_dict: Mapping[str, Any]
  ) -> None:
    parsed = _SampleParent.from_proto_json_dict(json_dict)

    self.assertIsNone(parsed.optional_child)
    self.assertNotIn('optional_child', parsed.to_proto_json_dict())

  def test_from_proto_json_dict_empty_optional_submessage_uses_default(
      self,
  ) -> None:
    parsed = _SampleParent.from_proto_json_dict({'optional_child': {}})

    self.assertEqual(parsed.optional_child, _SampleChild())
    self.assertEqual(
        parsed.to_proto_json_dict()['optional_child'], {'weight': 0.0}
    )

  @parameterized.named_parameters(
      ('empty_dict', {'optional_missing_default_child': {}}),
      (
          'explicit_none_skips_kwarg',
          {'optional_missing_default_child': {'width': None}},
      ),
  )
  def test_from_proto_json_dict_submessage_missing_default_raises_type_error(
      self, json_dict: Mapping[str, Any]
  ) -> None:
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _MissingDefaultChild(
        proto_json_serializable.ProtoJSONSerializableMixin
    ):
      width: int | None

    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _ParentWithMissingDefaultChild(
        proto_json_serializable.ProtoJSONSerializableMixin
    ):
      optional_missing_default_child: _MissingDefaultChild | None = None

    with self.assertRaisesRegex(TypeError, 'missing 1 required'):
      _ParentWithMissingDefaultChild.from_proto_json_dict(json_dict)

  def test_from_proto_json_dict_explicit_none_falls_through_to_defaults(
      self,
  ) -> None:
    parsed = _SampleParent.from_proto_json_dict({
        'name': None,
        'count': None,
        'scale': None,
        'enabled': None,
        'mode': None,
    })

    self.assertEqual(parsed, _SampleParent())
    self.assertIsNone(parsed.name)
    self.assertEqual(parsed.count, 0)
    self.assertEqual(parsed.scale, 0.0)
    self.assertIs(parsed.enabled, False)
    self.assertIsNone(parsed.mode)

  def test_from_proto_json_dict_explicit_none_triggers_post_init_validation(
      self,
  ) -> None:
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _StrictInit(proto_json_serializable.ProtoJSONSerializableMixin):
      width: int = 0

      def __post_init__(self) -> None:
        if self.width <= 0:
          raise ValueError(f'width must be positive, got {self.width}.')

    with self.assertRaisesRegex(ValueError, 'width must be positive'):
      _StrictInit.from_proto_json_dict({'width': None})

  def test_from_proto_json_dict_explicit_none_repeated_field_raises_value_error(
      self,
  ) -> None:
    with self.assertRaisesRegex(ValueError, 'Expected list'):
      _SampleParent.from_proto_json_dict({'tags': None})

  def test_from_proto_json_dict_none_element_in_repeated_field_raises_error(
      self,
  ) -> None:
    with self.assertRaisesRegex(ValueError, 'Expected string'):
      _SampleParent.from_proto_json_dict({'tags': ['alpha', None]})
    with self.assertRaisesRegex(ValueError, 'Expected integer'):
      _SampleParent.from_proto_json_dict({'indices': [1, None]})

  @parameterized.named_parameters(
      ('unknown_name', 'UNKNOWN_MODE'),
      ('enum_value_instead_of_name', 'accurate'),
      ('non_string_integer', 1),
  )
  def test_from_proto_json_dict_invalid_enum_name_raises_value_error(
      self, invalid_mode: Any
  ) -> None:
    with self.assertRaises(ValueError):
      _SampleParent.from_proto_json_dict({'mode': invalid_mode})

  def test_from_proto_json_dict_supports_reversed_none_union(self) -> None:
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _ReversedOptional(proto_json_serializable.ProtoJSONSerializableMixin):
      optional_child: None | _SampleChild = None
      reversed_optional_count: None | int = None

    parsed = _ReversedOptional.from_proto_json_dict({
        'optional_child': {'label': 'reversed', 'weight': 0.5},
        'reversed_optional_count': 7,
    })

    self.assertEqual(
        parsed,
        _ReversedOptional(
            optional_child=_SampleChild(label='reversed', weight=0.5),
            reversed_optional_count=7,
        ),
    )
    self.assertEqual(
        _ReversedOptional.from_proto_json_dict({
            'optional_child': None,
            'reversed_optional_count': None,
        }),
        _ReversedOptional(),
    )

  def test_from_proto_json_dict_supports_typing_union_origin(self) -> None:
    legacy_optional_int = types.GenericAlias(
        cast(Any, Union), (int, types.NoneType)
    )
    legacy_optional_class = dataclasses.make_dataclass(
        '_SampleTypingUnionOptional',
        [(
            'optional_count',
            legacy_optional_int,
            dataclasses.field(default=None),
        )],
        bases=(proto_json_serializable.ProtoJSONSerializableMixin,),
        frozen=True,
        kw_only=True,
    )

    parsed = legacy_optional_class.from_proto_json_dict({'optional_count': 5})

    self.assertIs(type(parsed.optional_count), int)
    self.assertEqual(parsed.optional_count, 5)
    self.assertEqual(parsed.to_proto_json_dict(), {'optional_count': 5})
    self.assertIsNone(
        legacy_optional_class.from_proto_json_dict({}).optional_count
    )

  @parameterized.named_parameters(
      ('none_payload', None),
      ('list_payload', ['alpha']),
      ('string_payload', 'label'),
      ('integer_payload', 42),
  )
  def test_from_proto_json_dict_non_mapping_root_input_raises_value_error(
      self, invalid_payload: Any
  ) -> None:
    with self.assertRaises(ValueError):
      _SampleChild.from_proto_json_dict(cast(Any, invalid_payload))

  @parameterized.named_parameters(
      ('integer_submessage', 42),
      ('list_submessage', ['alpha']),
      ('string_submessage', 'label'),
  )
  def test_from_proto_json_dict_non_mapping_submessage_field_raises_value_error(
      self, invalid_submessage: Any
  ) -> None:
    with self.assertRaises(ValueError):
      _SampleParent.from_proto_json_dict({'optional_child': invalid_submessage})

  @parameterized.named_parameters(
      ('string_repeated_field', 'alpha'),
      ('dict_repeated_field', {'primary': 'alpha'}),
      ('integer_repeated_field', 123),
  )
  def test_from_proto_json_dict_non_list_repeated_field_raises_value_error(
      self, invalid_repeated_value: Any
  ) -> None:
    with self.assertRaises(ValueError):
      _SampleParent.from_proto_json_dict({'tags': invalid_repeated_value})

  @parameterized.named_parameters(
      ('numpy_int32', np.int32 | None, 1, 'Unsupported field type'),
      (
          'numpy_int32_with_none',
          np.int32 | None,
          None,
          'Unsupported field type',
      ),
      ('numpy_float32', np.float32 | None, 1.0, 'Unsupported field type'),
      ('non_optional_numpy_int32', np.int32, 1, 'Unsupported field type'),
      ('bytes_with_none', bytes | None, None, 'Unsupported field type'),
      ('multi_type_union', int | str, 1, 'union types other than'),
      ('mutable_list', list[str], ['alpha'], 'Unsupported field type'),
      (
          'fixed_length_tuple',
          tuple[str, int],
          ['alpha', 1],
          'Unsupported field type',
      ),
      ('bare_tuple', tuple, ['alpha'], 'Unsupported field type'),
      (
          'optional_repeated_tuple_with_list',
          tuple[str, ...] | None,
          ['alpha'],
          'Unsupported field type',
      ),
      (
          'optional_repeated_tuple_with_none',
          tuple[str, ...] | None,
          None,
          'Unsupported field type',
      ),
      (
          'optional_element_tuple_with_item',
          tuple[str | None, ...],
          ['alpha'],
          'Unsupported repeated element type',
      ),
      (
          'optional_element_tuple_empty',
          tuple[str | None, ...],
          [],
          'Unsupported repeated element type',
      ),
  )
  def test_from_proto_json_dict_unsupported_field_annotation_raises_value_error(
      self,
      field_type: Any,
      json_value: Any,
      expected_error_regex: str,
  ) -> None:
    invalid_class = dataclasses.make_dataclass(
        '_UnsupportedDataclass',
        [('value', field_type)],
        bases=(proto_json_serializable.ProtoJSONSerializableMixin,),
        frozen=True,
        kw_only=True,
    )
    with self.assertRaisesRegex(ValueError, expected_error_regex):
      invalid_class.from_proto_json_dict({'value': json_value})


if __name__ == '__main__':
  absltest.main()
