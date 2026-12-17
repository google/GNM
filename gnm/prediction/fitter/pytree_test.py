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

from collections.abc import Callable, Mapping, Sequence
import dataclasses
from typing import cast

from absl.testing import absltest
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import pytree
import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np


class SimpleSubclass(pytree.PyTreeNode):
  first_leaf: jt.Array
  second_leaf: jt.Array = pytree.field(batched=False)
  tag: str = pytree.field(pytree_node=False, default="default_tag")

  @property
  def total_leaf_sum(self) -> jt.Array:
    return jnp.sum(self.first_leaf) + jnp.sum(self.second_leaf)


class NodeWithPendingField(pytree.PyTreeNode):
  data: jt.Array
  optional_field: pending.Pending[jt.Array] = pending.PENDING


@pytree.pytree_dataclass
class NamedElement(pytree.PyTreeNode):
  name: str
  value: int


@pytree.pytree_dataclass
class ContainerWithSequence(pytree.PyTreeNode):
  elements: Sequence[NamedElement]
  mapping: dict[str, int]


class PyTreeTest(absltest.TestCase):

  def test_keyword_only_enforced(self):
    ctor = cast(Callable[..., SimpleSubclass], SimpleSubclass)
    with self.assertRaises(TypeError):
      ctor(jnp.array([1.0]), jnp.array([2.0]))

  def test_field_metadata_batched_and_pytree_node(self):
    fields_by_name = {
        field_info.name: field_info
        for field_info in dataclasses.fields(SimpleSubclass)
    }
    self.assertTrue(
        fields_by_name["first_leaf"].metadata.get("pytree_node", True)
    )
    self.assertFalse(fields_by_name["second_leaf"].metadata["batched"])
    self.assertTrue(fields_by_name["second_leaf"].metadata["pytree_node"])
    self.assertFalse(fields_by_name["tag"].metadata["pytree_node"])
    self.assertFalse(fields_by_name["tag"].metadata["batched"])

  def test_pytree_flatten_unflatten(self):
    node = SimpleSubclass(
        first_leaf=jnp.array([1.0, 2.0]),
        second_leaf=jnp.array([3.0]),
        tag="test",
    )
    leaves, treedef = jax.tree.flatten(node)
    self.assertLen(leaves, 2)
    np.testing.assert_allclose(leaves[0], np.array([1.0, 2.0]))
    np.testing.assert_allclose(leaves[1], np.array([3.0]))

    reconstructed = jax.tree.unflatten(treedef, leaves)
    self.assertEqual(reconstructed.tag, "test")
    np.testing.assert_allclose(reconstructed.first_leaf, node.first_leaf)
    np.testing.assert_allclose(reconstructed.second_leaf, node.second_leaf)

  def test_pytree_map(self):
    node = SimpleSubclass(
        first_leaf=jnp.array([1.0, 2.0]),
        second_leaf=jnp.array([3.0]),
        tag="keep",
    )
    doubled = jax.tree.map(lambda leaf_array: leaf_array * 2.0, node)
    np.testing.assert_allclose(doubled.first_leaf, np.array([2.0, 4.0]))
    np.testing.assert_allclose(doubled.second_leaf, np.array([6.0]))
    self.assertEqual(doubled.tag, "keep")

  def test_jit_and_grad(self):
    @jax.jit
    def evaluate_loss(node: SimpleSubclass) -> jt.Array:
      return jnp.sum(node.first_leaf**2) + jnp.sum(node.second_leaf**2)

    node = SimpleSubclass(
        first_leaf=jnp.array([3.0, 4.0]), second_leaf=jnp.array([5.0])
    )
    loss_value = evaluate_loss(node)
    np.testing.assert_allclose(loss_value, 3.0**2 + 4.0**2 + 5.0**2)

    grad_node = jax.grad(evaluate_loss)(node)
    np.testing.assert_allclose(grad_node.first_leaf, np.array([6.0, 8.0]))
    np.testing.assert_allclose(grad_node.second_leaf, np.array([10.0]))
    self.assertEqual(grad_node.tag, "default_tag")

  def test_replace_method(self):
    node = SimpleSubclass(
        first_leaf=jnp.array([1.0]),
        second_leaf=jnp.array([2.0]),
        tag="original",
    )
    updated = node.replace(tag="updated")
    self.assertEqual(updated.tag, "updated")
    np.testing.assert_allclose(updated.first_leaf, node.first_leaf)

  def test_replace_at_path_replace_by_path_and_get_by_path_node(self):
    node = SimpleSubclass(
        first_leaf=jnp.array([1.0, 2.0]),
        second_leaf=jnp.array([3.0]),
        tag="original",
    )
    self.assertEqual(node.get_by_path("tag"), "original")
    np.testing.assert_allclose(
        cast(jt.Array, node.get_by_path("first_leaf")), np.array([1.0, 2.0])
    )

    updated = node.replace_by_path("tag", "new_tag")
    self.assertEqual(updated.tag, "new_tag")
    self.assertEqual(node.tag, "original")

    by_path_kw = node.replace_by_path(path="tag", value="kw_tag")
    self.assertEqual(by_path_kw.tag, "kw_tag")

    batch_updated = node.replace_by_path({
        "tag": "batch_tag",
        "second_leaf": jnp.array([9.0]),
    })
    self.assertEqual(batch_updated.tag, "batch_tag")
    np.testing.assert_allclose(batch_updated.second_leaf, np.array([9.0]))
    np.testing.assert_allclose(node.second_leaf, np.array([3.0]))

  def test_pytree_node_with_pending_field(self):
    node = NodeWithPendingField(data=jnp.array([1.0, 2.0]))
    self.assertIs(node.optional_field, pending.PENDING)

    leaves, treedef = jax.tree.flatten(node)
    self.assertLen(leaves, 1)
    np.testing.assert_allclose(leaves[0], np.array([1.0, 2.0]))

    reconstructed = jax.tree.unflatten(treedef, leaves)
    self.assertIs(reconstructed.optional_field, pending.PENDING)
    np.testing.assert_allclose(reconstructed.data, node.data)

  def test_parse_path(self):
    self.assertEqual(pytree.parse_path(""), ())
    self.assertEqual(pytree.parse_path("a.b.c"), ("a", "b", "c"))
    self.assertEqual(pytree.parse_path(["a", 1, "b"]), ("a", 1, "b"))
    self.assertEqual(pytree.parse_path(("x", "y")), ("x", "y"))
    with self.assertRaises(TypeError):
      pytree.parse_path(123)  # pyrefly: ignore[bad-argument-type]
    with self.assertRaises(TypeError):
      pytree.parse_path(b"bytes_path")  # pyrefly: ignore[bad-argument-type]

  def test_get_by_path_sequence_name_lookup_and_ambiguity(self):
    container = ContainerWithSequence(
        elements=[
            NamedElement(name="first", value=10),
            NamedElement(name="second", value=20),
        ],
        mapping={"key_a": 100},
    )
    self.assertEqual(pytree.get_by_path(container, "elements.first.value"), 10)
    self.assertEqual(pytree.get_by_path(container, "elements.second.value"), 20)
    self.assertEqual(pytree.get_by_path(container, "elements.0.value"), 10)
    self.assertEqual(pytree.get_by_path(container, "elements.1.name"), "second")
    self.assertEqual(
        pytree.get_by_path(container, "elements.missing", default="none"),
        "none",
    )
    with self.assertRaises(KeyError):
      pytree.get_by_path(container, "elements.missing")

    ambiguous = ContainerWithSequence(
        elements=[
            NamedElement(name="dup", value=1),
            NamedElement(name="dup", value=2),
        ],
        mapping={},
    )
    with self.assertRaises(KeyError):
      pytree.get_by_path(ambiguous, "elements.dup.value")

  def test_get_by_path_wildcards(self):
    container = ContainerWithSequence(
        elements=[
            NamedElement(name="a", value=1),
            NamedElement(name="b", value=2),
        ],
        mapping={"m1": 10, "m2": 20},
    )
    matched_mapping = pytree.get_by_path(container, "mapping.*")
    self.assertEqual(matched_mapping, {"mapping.m1": 10, "mapping.m2": 20})

    matched_elements = pytree.get_by_path(container, "elements.*.value")
    self.assertEqual(
        matched_elements,
        {"elements.0.value": 1, "elements.1.value": 2},
    )

    matched_recursive = cast(
        Mapping[str, object], pytree.get_by_path(container, "mapping.**")
    )
    self.assertIn("mapping.m1", matched_recursive)
    self.assertIn("mapping.m2", matched_recursive)

  def test_has_path_and_contains(self):
    node = SimpleSubclass(
        first_leaf=jnp.array([1.0]),
        second_leaf=jnp.array([2.0]),
        tag="tag_val",
    )
    self.assertTrue(pytree.has_path(node, "first_leaf"))
    self.assertTrue(pytree.has_path(node, "tag"))
    self.assertFalse(pytree.has_path(node, "non_existent"))

    self.assertIn("first_leaf", node)
    self.assertIn("tag", node)
    self.assertNotIn("non_existent", node)

  def test_flatten_with_path(self):
    node = SimpleSubclass(
        first_leaf=jnp.array([1.0, 2.0]),
        second_leaf=jnp.array([3.0]),
        tag="tag_val",
    )
    flattened = pytree.flatten_with_path(node)
    self.assertIn("first_leaf", flattened)
    self.assertIn("second_leaf", flattened)
    np.testing.assert_allclose(flattened["first_leaf"], np.array([1.0, 2.0]))
    np.testing.assert_allclose(flattened["second_leaf"], np.array([3.0]))

  def test_replace_by_path_sequence_name_and_wildcards(self):
    container = ContainerWithSequence(
        elements=[
            NamedElement(name="alpha", value=1),
            NamedElement(name="beta", value=2),
        ],
        mapping={"p": 10, "q": 20},
    )
    updated_named = pytree.replace_by_path(
        container, "elements.alpha.value", 99
    )
    self.assertEqual(updated_named.elements[0].value, 99)
    self.assertEqual(container.elements[0].value, 1)

    updated_mapping_wildcard = pytree.replace_by_path(container, "mapping.*", 0)
    self.assertEqual(updated_mapping_wildcard.mapping, {"p": 0, "q": 0})

    with self.assertRaises(NotImplementedError):
      pytree.replace_by_path(container, "mapping.**", 0)

    with self.assertRaises(ValueError):
      pytree.replace_by_path(container, "mapping.p")

    with self.assertRaises(ValueError):
      pytree.replace_by_path(container, {"mapping.p": 1}, 2)

    with self.assertRaises(TypeError):
      pytree.replace_by_path(container, 123)  # pyrefly: ignore[bad-argument-type]

  def test_wildcard_replace_skips_init_false_fields(self):
    class NodeWithDerivedField(pytree.PyTreeNode):
      first: int = 1
      second: int = 2
      derived: int = pytree.field(init=False, default=3, pytree_node=False)

    node = NodeWithDerivedField()
    updated = pytree.replace_by_path(node, "*", 42)
    self.assertEqual(updated.first, 42)
    self.assertEqual(updated.second, 42)
    self.assertEqual(updated.derived, 3)

  def test_module_helpers_dispatch_through_pytree_node_overrides(self):
    class AliasedNode(pytree.PyTreeNode):
      items: Mapping[str, int]

      def get_by_path(self, path: pytree.PathInput, default: object = ...):
        if path == "alias" or path == ("alias",):
          return self.items["target"]
        return super().get_by_path(path, default=default)

      def replace_by_path(
          self,
          path_or_overrides=None,
          value=...,
          *,
          path=None,
      ):
        if path_or_overrides == "alias" or path == "alias":
          return super().replace_by_path("items.target", value)
        return super().replace_by_path(path_or_overrides, value, path=path)

    node = AliasedNode(items={"target": 7})
    self.assertEqual(pytree.get_by_path(node, "alias"), 7)
    self.assertTrue(pytree.has_path(node, "alias"))
    self.assertTrue(node.has_path("alias"))
    self.assertIn("alias", node)
    updated = pytree.replace_by_path(node, "alias", 99)
    self.assertEqual(updated.items["target"], 99)

  def test_with_overrides(self):
    node = SimpleSubclass(
        first_leaf=jnp.array([1.0]),
        second_leaf=jnp.array([2.0]),
        tag="original",
    )
    updated = node.with_overrides(
        {"tag": "mapping_tag"}, second_leaf=jnp.array([5.0])
    )
    self.assertEqual(updated.tag, "mapping_tag")
    np.testing.assert_allclose(updated.second_leaf, np.array([5.0]))
    self.assertEqual(node.tag, "original")

  def test_pytree_dataclass_avoids_type_self_cycle_and_registers_subclasses(
      self,
  ) -> None:
    @pytree.pytree_dataclass
    class PlainNode:
      value: jax.Array

    @pytree.pytree_dataclass
    class SubclassNode(pytree.PyTreeNode):
      value: jax.Array

    for registered_cls in (PlainNode, SubclassNode):
      self.assertIs(
          registered_cls.__dict__.get("_pytree_registered"),
          True,
      )
      for attr_value in registered_cls.__dict__.values():
        self.assertIsNot(attr_value, registered_cls)

    self.assertIs(pytree.pytree_dataclass(PlainNode), PlainNode)
    self.assertIs(pytree.pytree_dataclass(SubclassNode), SubclassNode)

    @pytree.pytree_dataclass
    class ParentNode(pytree.PyTreeNode):
      base: jax.Array

    @pytree.pytree_dataclass
    class ChildNode(ParentNode):
      extra: jax.Array

    self.assertIs(ChildNode.__dict__.get("_pytree_registered"), True)
    child = ChildNode(
        base=jnp.array([1.0, 2.0]),
        extra=jnp.array([3.0]),
    )
    leaves = jax.tree.leaves(child)
    self.assertLen(leaves, 2)
    np.testing.assert_allclose(leaves[0], np.array([1.0, 2.0]))
    np.testing.assert_allclose(leaves[1], np.array([3.0]))

    doubled = jax.tree.map(lambda leaf_array: leaf_array * 2.0, child)
    np.testing.assert_allclose(doubled.base, np.array([2.0, 4.0]))
    np.testing.assert_allclose(doubled.extra, np.array([6.0]))


if __name__ == "__main__":
  absltest.main()
