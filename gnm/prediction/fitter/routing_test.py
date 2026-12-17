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

from collections.abc import Callable
from typing import Union, cast

from absl.testing import absltest
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import routing
import immutabledict
import jax


@pytree.pytree_dataclass
class ContextSample(pytree.PyTreeNode):
  input_data: int = 10
  shared_data: int = 5
  nested_data: dict[str, int] = pytree.field(
      default_factory=lambda: {"val": 42}
  )


@pytree.pytree_dataclass
class ProcessorSample(routing.RoutedDataclass):
  in_key: routing.Key[int] = routing.key("input_data", payload_type=int)
  nested_key: routing.Key[object] = routing.key("nested_data.val")
  optional_key: routing.Key[object] | None = routing.key(
      "missing_path", optional=True
  )
  out_key: routing.Key[object] = routing.key(
      "output_data", access=routing.Access.WRITE
  )
  in_out_key: routing.Key[object] = routing.key(
      "shared_data", access=routing.Access.READ_WRITE
  )


@pytree.pytree_dataclass
class UnionAnnotationProcessor(routing.RoutedDataclass):
  bare_required_key: routing.Key[object]
  required_helper_key: routing.Key[object] = routing.key()
  union_optional_key: Union[routing.Key[object], None] = routing.Key(
      "default.union_path", optional=True
  )
  disabled_by_default_key: routing.Key[object] | None = routing.key(None)
  optional_write_key: routing.Key[object] | None = routing.key(
      None, access=routing.Access.WRITE, optional=True
  )
  bare_none_key: routing.Key[object] | None = None
  alt_key: routing.Key[object] = routing.Key("parameters.alt")
  non_key_meta: int = pytree.field(default=7, pytree_node=False)


@pytree.pytree_dataclass
class DerivedProcessorSample(ProcessorSample):
  extra_key: routing.Key[object] = routing.key("collection.extra")
  validated_in_post_init: bool = pytree.field(default=False, pytree_node=False)

  def __post_init__(self) -> None:
    object.__setattr__(
        self, "validated_in_post_init", self.extra_key.name == "extra_key"
    )


class RoutingTest(absltest.TestCase):

  def test_require_absolute_path_valid_and_invalid(self):
    self.assertEqual(
        routing.require_absolute_path("collection.landmarks"),
        ("collection", "landmarks"),
    )
    self.assertEqual(
        routing.require_absolute_path("parameters.camera.focal_length"),
        ("parameters", "camera.focal_length"),
    )
    self.assertEqual(
        routing.require_absolute_path("forward_output.vertices"),
        ("forward_output", "vertices"),
    )
    self.assertEqual(
        routing.require_absolute_path(
            "custom.field", allowed_roots=frozenset(("custom",))
        ),
        ("custom", "field"),
    )

    with self.assertRaises(ValueError):
      routing.require_absolute_path("unknown.landmarks")
    with self.assertRaises(ValueError):
      routing.require_absolute_path("collection")
    with self.assertRaises(ValueError):
      routing.require_absolute_path("collection.")
    with self.assertRaises(ValueError):
      routing.require_absolute_path("")

  def test_resolve_keys_required_optional_missing_and_write_only(self):
    context = ContextSample()
    processor = ProcessorSample()
    resolved = routing.resolve_keys(processor, context)
    self.assertEqual(
        resolved,
        {
            "in_key": 10,
            "nested_key": 42,
            "optional_key": None,
            "in_out_key": 5,
        },
    )
    self.assertNotIn("out_key", resolved)

    missing_required = ProcessorSample(in_key=routing.Key("does_not_exist"))
    with self.assertRaises(KeyError):
      routing.resolve_keys(missing_required, context)

  def test_access_flags(self):
    self.assertIn(routing.Access.READ, routing.Access.READ)
    self.assertNotIn(routing.Access.WRITE, routing.Access.READ)
    self.assertIn(routing.Access.WRITE, routing.Access.WRITE)
    self.assertNotIn(routing.Access.READ, routing.Access.WRITE)
    self.assertIn(routing.Access.READ, routing.Access.READ_WRITE)
    self.assertIn(routing.Access.WRITE, routing.Access.READ_WRITE)
    self.assertEqual(
        routing.Access.READ_WRITE,
        routing.Access.READ | routing.Access.WRITE,
    )

  def test_key_properties_and_immutability(self):
    read_key: routing.Key[int] = routing.Key(
        "a.b.c",
        access=routing.Access.READ,
        payload_type=int,
        name="target_name",
        optional=False,
    )
    self.assertTrue(read_key.is_read)
    self.assertFalse(read_key.is_write)
    self.assertTrue(read_key.is_read_only)
    self.assertFalse(read_key.is_write_only)
    self.assertFalse(read_key.is_read_write)
    self.assertEqual(read_key.root, "a")
    self.assertEqual(read_key.parent_path, "a.b")
    self.assertEqual(read_key.segments, ("a", "b", "c"))
    self.assertEqual(read_key.name, "target_name")
    self.assertEqual(read_key.payload_type, int)
    self.assertFalse(read_key.optional)

    write_key = routing.Key("out.path", access=routing.Access.WRITE)
    self.assertFalse(write_key.is_read)
    self.assertTrue(write_key.is_write)
    self.assertFalse(write_key.is_read_only)
    self.assertTrue(write_key.is_write_only)
    self.assertFalse(write_key.is_read_write)

    read_write_key = routing.Key("inout.path", access=routing.Access.READ_WRITE)
    self.assertTrue(read_write_key.is_read)
    self.assertTrue(read_write_key.is_write)
    self.assertFalse(read_write_key.is_read_only)
    self.assertFalse(read_write_key.is_write_only)
    self.assertTrue(read_write_key.is_read_write)

    top_level_key = routing.Key("single_segment")
    self.assertEqual(top_level_key.root, "single_segment")
    self.assertIsNone(top_level_key.parent_path)
    self.assertEqual(top_level_key.segments, ("single_segment",))

    empty_key = routing.Key("")
    self.assertEqual(empty_key.root, "")
    self.assertIsNone(empty_key.parent_path)
    self.assertEqual(empty_key.segments, ())

    copied_key = read_key.with_path("x.y")
    self.assertEqual(copied_key, "x.y")
    self.assertEqual(copied_key.access, routing.Access.READ)
    self.assertEqual(copied_key.payload_type, int)
    self.assertEqual(copied_key.name, "target_name")
    self.assertFalse(copied_key.optional)

    prefixed_key = routing.Key("collection.landmarks")
    self.assertEqual(prefixed_key.root, "collection")
    self.assertEqual(prefixed_key.subpath, "landmarks")
    self.assertIsNone(prefixed_key.parent_path)

    nested_prefixed_key = routing.Key(
        "parameters.camera_parameters.focal_length"
    )
    self.assertEqual(nested_prefixed_key.root, "parameters")
    self.assertEqual(
        nested_prefixed_key.subpath, "camera_parameters.focal_length"
    )
    self.assertEqual(
        nested_prefixed_key.parent_path, "parameters.camera_parameters"
    )

    self.assertIn("Key('a.b.c'", repr(read_key))

    with self.assertRaises(AttributeError):
      read_key.access = routing.Access.WRITE  # pyrefly: ignore[read-only-property]

    with self.assertRaises(ValueError):
      routing.Key("items.*.val", access=routing.Access.WRITE)

    with self.assertRaises(ValueError):
      routing.Key("items.**.val", access=routing.Access.WRITE)

  def test_routed_dataclass_key_override_preserves_template_metadata(self):
    proc = ProcessorSample(
        in_key=routing.Key("custom.input"),
        optional_key=routing.Key("custom.optional"),
    )
    self.assertEqual(proc.in_key, routing.Key("custom.input"))
    self.assertEqual(proc.in_key.name, "in_key")
    self.assertEqual(proc.in_key.access, routing.Access.READ)
    self.assertIs(proc.in_key.payload_type, int)
    self.assertIsNotNone(proc.optional_key)
    self.assertTrue(proc.optional_key.optional)

    template: routing.Key[float] = routing.Key(
        "collection.landmarks",
        access=routing.Access.WRITE,
        payload_type=float,
        optional=True,
    )
    resolved = routing.Key("collection.custom").resolve_runtime(
        field_name="landmarks_key",
        template=template,
    )
    self.assertEqual(resolved, "collection.custom")
    self.assertEqual(resolved.name, "landmarks_key")
    self.assertEqual(resolved.access, routing.Access.WRITE)
    self.assertIs(resolved.payload_type, float)
    self.assertTrue(resolved.optional)
    self.assertIs(
        resolved.resolve_runtime(
            field_name="landmarks_key",
            template=template,
        ),
        resolved,
    )

  def test_routed_dataclass_string_override_coercion(self):
    proc = ProcessorSample(
        in_key=cast(routing.Key[int], "custom.input_str"),
        optional_key=cast(routing.Key[object], "custom.optional_str"),
    )
    self.assertIsInstance(proc.in_key, routing.Key)
    self.assertEqual(proc.in_key, "custom.input_str")
    self.assertEqual(proc.in_key.name, "in_key")
    self.assertEqual(proc.in_key.access, routing.Access.READ)
    self.assertIs(proc.in_key.payload_type, int)
    self.assertIsNotNone(proc.optional_key)
    self.assertTrue(proc.optional_key.optional)

    with self.assertRaises(TypeError):
      ProcessorSample(in_key=cast(routing.Key[int], 12345))

  def test_routed_dataclass_access_properties(self):
    processor = ProcessorSample()
    self.assertIsInstance(processor.in_key, routing.Key)
    self.assertEqual(processor.in_key.name, "in_key")
    self.assertTrue(processor.in_key.is_read)
    self.assertFalse(processor.in_key.is_write)

    no_optional = ProcessorSample(optional_key=None)
    self.assertNotIn("optional_key", no_optional.routing_keys)

    self.assertIn(processor.in_key, processor.input_keys)
    self.assertIn(processor.out_key, processor.output_keys)
    self.assertIn(processor.in_out_key, processor.input_output_keys)
    self.assertIn(processor.in_key, processor.read_keys)
    self.assertIn(processor.in_out_key, processor.read_keys)
    self.assertIn(processor.out_key, processor.write_keys)
    self.assertIn(processor.in_out_key, processor.write_keys)
    self.assertIn(processor.optional_key, processor.optional_keys)
    self.assertIn(processor.in_key, processor.required_read_keys)

  def test_routed_dataclass_union_annotation_discovery(self):
    union_processor = UnionAnnotationProcessor(
        bare_required_key=routing.Key("collection.bare_req"),
        required_helper_key=routing.Key("collection.helper_req"),
    )
    self.assertEmpty(jax.tree.leaves(union_processor))
    self.assertEqual(
        union_processor.bare_required_key.name, "bare_required_key"
    )
    self.assertEqual(
        union_processor.required_helper_key.name, "required_helper_key"
    )
    self.assertIsInstance(union_processor.union_optional_key, routing.Key)
    self.assertEqual(union_processor.union_optional_key, "default.union_path")
    self.assertTrue(union_processor.union_optional_key.optional)
    self.assertIsNone(union_processor.disabled_by_default_key)
    self.assertNotIn("disabled_by_default_key", union_processor.routing_keys)
    self.assertIsNone(union_processor.optional_write_key)
    self.assertIsNone(union_processor.bare_none_key)
    self.assertEqual(union_processor.alt_key, "parameters.alt")

    custom_union = UnionAnnotationProcessor(
        bare_required_key=routing.Key("collection.bare_req"),
        required_helper_key=routing.Key("collection.helper_req"),
        union_optional_key=routing.Key("collection.custom"),
        disabled_by_default_key=routing.Key("collection.enabled"),
        optional_write_key=routing.Key("collection.opt_out"),
    )
    self.assertEqual(custom_union.union_optional_key, "collection.custom")
    self.assertIsNotNone(custom_union.union_optional_key)
    self.assertTrue(custom_union.union_optional_key.optional)
    self.assertIsInstance(custom_union.disabled_by_default_key, routing.Key)
    self.assertEqual(custom_union.disabled_by_default_key, "collection.enabled")
    self.assertFalse(custom_union.disabled_by_default_key.optional)
    self.assertIsNotNone(custom_union.optional_write_key)
    self.assertIn(custom_union.optional_write_key, custom_union.optional_keys)
    self.assertIn(custom_union.optional_write_key, custom_union.write_keys)

    derived = DerivedProcessorSample()
    self.assertTrue(derived.validated_in_post_init)
    self.assertIn("in_key", derived.routing_keys)
    self.assertIn("extra_key", derived.routing_keys)

  def test_collect_routing_keys_nested_and_deduplication(self):
    @pytree.pytree_dataclass
    class ChildA(routing.RoutedDataclass):
      param_key: routing.Key[int] = routing.key(
          "shared.path", access=routing.Access.READ, payload_type=int
      )
      unique_a: routing.Key[object] = routing.key("path.a")

    @pytree.pytree_dataclass
    class ChildB(routing.RoutedDataclass):
      param_key: routing.Key[object] = routing.key(
          "shared.path", access=routing.Access.WRITE
      )
      unique_b: routing.Key[object] = routing.key("path.b", optional=True)

    @pytree.pytree_dataclass
    class Parent(routing.RoutedDataclass):
      root_key: routing.Key[object] = routing.key(
          "shared.path", access=routing.Access.READ, optional=True
      )
      child_a: ChildA = pytree.field(default_factory=ChildA)
      children: tuple[ChildB, ...] = pytree.field(
          default_factory=lambda: (ChildB(),)
      )
      skipped_child: ChildA = pytree.field(default_factory=ChildA)

    parent = Parent()
    collected = routing.collect_routing_keys(
        parent, skip_fields=("skipped_child",)
    )

    self.assertIn("root_key", collected)
    self.assertEqual(collected["root_key"], "shared.path")
    self.assertIn("child_a", collected)
    child_a_map = cast(dict[str, object], collected["child_a"])
    self.assertEqual(child_a_map["unique_a"], "path.a")
    self.assertEqual(child_a_map["param_key"], "shared.path")
    self.assertIn("children", collected)
    children_tuple = cast(tuple[dict[str, object], ...], collected["children"])
    self.assertEqual(children_tuple[0]["unique_b"], "path.b")
    self.assertEqual(children_tuple[0]["param_key"], "shared.path")
    self.assertNotIn("skipped_child", collected)

    leaves = jax.tree.leaves(parent.routing_keys)
    self.assertLen(leaves, 7)
    self.assertLen(jax.tree.leaves(collected), 5)

    leaves_with_path = jax.tree.leaves_with_path(parent.routing_keys)
    self.assertNotEmpty(leaves_with_path)

    self.assertEqual(
        set(parent.required_read_keys),
        {routing.Key("shared.path"), routing.Key("path.a")},
    )
    self.assertEqual(
        set(parent.optional_keys),
        {routing.Key("path.b", optional=True)},
    )

  def test_collect_routing_keys_nested_child_structure(self):
    @pytree.pytree_dataclass
    class SubItem(routing.RoutedDataclass):
      feature: routing.Key[object] = routing.key("feature.default")

    @pytree.pytree_dataclass
    class ContainerParent(routing.RoutedDataclass):
      first: SubItem = pytree.field(
          default_factory=lambda: SubItem(feature=routing.Key("path.one"))
      )
      second: SubItem = pytree.field(
          default_factory=lambda: SubItem(feature=routing.Key("path.two"))
      )

    parent = ContainerParent()
    collected = parent.routing_keys
    self.assertIn("first", collected)
    first_map = cast(dict[str, routing.Key[object]], collected["first"])
    self.assertEqual(first_map["feature"].path, "path.one")
    second_map = cast(dict[str, routing.Key[object]], collected["second"])
    self.assertEqual(second_map["feature"].path, "path.two")

  def test_collect_routing_keys_mapping_container(self):
    @pytree.pytree_dataclass
    class Item(routing.RoutedDataclass):
      data: routing.Key[object] = routing.key("data.path")

    @pytree.pytree_dataclass
    class MappingParent(routing.RoutedDataclass):
      items: dict[str, Item] = pytree.field(
          default_factory=lambda: {"first": Item()}
      )

    parent = MappingParent()
    self.assertIn("items", parent.routing_keys)
    items_map = cast(
        dict[str, dict[str, routing.Key[object]]], parent.routing_keys["items"]
    )
    self.assertEqual(items_map["first"]["data"].path, "data.path")

  def test_stringified_key_annotations_normalized_as_static_fields(self):
    namespace: dict[str, object] = {
        "pytree": pytree,
        "routing": routing,
    }
    exec(  # pylint: disable=exec-used
        (
            "from __future__ import annotations\n"
            "@pytree.pytree_dataclass\n"
            "class FutureAnnotatedNode(routing.RoutedDataclass):\n"
            "  required_key: routing.Key[int]\n"
            "  default_key: routing.Key[object] ="
            " routing.Key('collection.points')\n"
            "  optional_key: routing.Key[object] | None = None\n"
        ),
        namespace,
    )
    future_cls = cast(
        Callable[..., routing.RoutedDataclass],
        namespace["FutureAnnotatedNode"],
    )
    instance = future_cls(required_key="parameters.scale")
    self.assertEqual(jax.tree.leaves(instance), [])
    self.assertEqual(
        [item.path for item in instance.input_keys],
        ["parameters.scale", "collection.points"],
    )

  def test_routing_key_map_pytree_and_immutabledict_traversal(self):
    @pytree.pytree_dataclass
    class Item(routing.RoutedDataclass):
      data: routing.Key[object] = routing.key("collection.data")

    @pytree.pytree_dataclass
    class ImmutableParent(routing.RoutedDataclass):
      items: immutabledict.immutabledict[str, Item] = pytree.field(
          default_factory=lambda: immutabledict.immutabledict({"a": Item()}),
          pytree_node=False,
      )

    parent = ImmutableParent()
    self.assertIsInstance(parent.routing_keys, routing.RoutingKeyMap)
    self.assertEqual(
        [item.path for item in parent.input_keys], ["collection.data"]
    )
    leaves = jax.tree.leaves(parent.routing_keys)
    self.assertLen(leaves, 1)
    self.assertEqual(leaves[0].path, "collection.data")
    raw_map = immutabledict.immutabledict({"x": 1, "y": 2})
    self.assertEqual(jax.tree.leaves(raw_map), [raw_map])


if __name__ == "__main__":
  absltest.main()
