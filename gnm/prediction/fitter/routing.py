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

"""Unified routing keys and routed dataclass base for GNM JAX fitting."""

from collections.abc import Iterator, Mapping, Sequence
import dataclasses
import enum
import functools
import re
import sys
import types
from typing import Any, ClassVar, Final, Generic, Self, TypeAlias, TypeVar, Union, get_args, get_origin, overload
from gnm.prediction.fitter import pytree
import immutabledict
import jax

_PayloadT_co = TypeVar("_PayloadT_co", covariant=True)

SchemaType: TypeAlias = Any

VALID_ROOTS: Final[frozenset[str]] = frozenset(
    ("collection", "parameters", "forward_output")
)

_ROUTING_KEY_TEMPLATE_KEY: Final[str] = "routing_key_template"
_MISSING_DEFAULT: Final[object] = object()
_KEY_ANNOTATION_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?:^|[\s\[|,(\.])Key(?:\[|\s|\||\]|\)|$)"
)


class Access(enum.Flag):
  """Read/write access mode for a routing key."""

  READ = enum.auto()
  WRITE = enum.auto()
  READ_WRITE = READ | WRITE


class Key(str, Generic[_PayloadT_co]):
  """Immutable hierarchical path string carrying access and payload metadata.

  Attributes:
    access: Read/write access mode for this routing key.
    payload_type: Expected payload type at the target path.
    name: Dataclass field name or identifier to which this key is bound.
    optional: Whether this key may be absent or unresolvable at runtime.
  """

  access: Access
  payload_type: SchemaType
  name: str
  optional: bool

  def __new__(
      cls,
      path: str,
      *,
      access: Access = Access.READ,
      payload_type: SchemaType = object,
      name: str = "",
      optional: bool = False,
  ) -> Self:
    """Constructs an immutable `Key`.

    Args:
      path: Dot-separated container or context path string.
      access: Read/write access mode (`Access.READ`, `WRITE`, `READ_WRITE`).
      payload_type: Expected static payload type at `path`.
      name: Logical field name on the declaring `RoutedDataclass`.
      optional: Whether `path` may be absent or `None` at runtime.

    Returns:
      Immutable `Key` string subclass instance.

    Raises:
      ValueError: If `Access.WRITE in access` and `path` contains `*` or `**`.
    """
    if Access.WRITE in access and any(
        wildcard in path for wildcard in pytree.WILDCARDS
    ):
      raise ValueError(
          f"Write routing key {path!r} cannot contain wildcard {pytree.STAR!r}."
      )
    instance = super().__new__(cls, path)
    super().__setattr__(instance, "access", access)
    super().__setattr__(instance, "payload_type", payload_type)
    super().__setattr__(instance, "name", name)
    super().__setattr__(instance, "optional", optional)
    return instance

  def __setattr__(self, name: str, value: object) -> None:
    raise AttributeError(
        f"Key is immutable; cannot assign to attribute '{name}'."
    )

  @property
  def path(self) -> str:
    """Returns the path string."""
    return str(self)

  @property
  def root(self) -> str:
    """Returns the top-level root segment of the path."""
    return self.split(".", 1)[0] if self else ""

  @property
  def subpath(self) -> str:
    """Returns the path relative to `root`."""
    return self.split(".", 1)[1] if "." in self else ""

  @property
  def segments(self) -> tuple[str, ...]:
    """Returns the dot-separated path segments."""
    return tuple(self.split(".")) if self else ()

  @property
  def parent_path(self) -> str | None:
    """Returns parent path before last '.', or None if top-level under root."""
    if "." not in self.subpath:
      return None
    return self.rsplit(".", 1)[0]

  @property
  def is_read(self) -> bool:
    """Returns True if `Access.READ` is set on this key."""
    return Access.READ in self.access

  @property
  def is_write(self) -> bool:
    """Returns True if `Access.WRITE` is set on this key."""
    return Access.WRITE in self.access

  @property
  def is_read_only(self) -> bool:
    """Returns True if this key is strictly read-only (`Access.READ`)."""
    return self.access == Access.READ

  @property
  def is_write_only(self) -> bool:
    """Returns True if this key is strictly write-only (`Access.WRITE`)."""
    return self.access == Access.WRITE

  @property
  def is_read_write(self) -> bool:
    """Returns True if this key both reads and writes."""
    return self.access == Access.READ_WRITE

  def with_path(self, new_path: str) -> Self:
    """Returns a copy of this `Key` pointing to `new_path`."""
    return type(self)(
        str(new_path),
        access=self.access,
        payload_type=self.payload_type,
        name=self.name,
        optional=self.optional,
    )

  def resolve_runtime(
      self,
      *,
      field_name: str,
      template: "Key[object] | None" = None,
  ) -> Self:
    """Returns a `Key` bound to `field_name` inheriting `template` metadata."""
    access = self.access
    payload_type = self.payload_type
    optional = self.optional
    if template is not None:
      if self.is_read_only:
        access = template.access
      if payload_type is object:
        payload_type = template.payload_type
      optional = template.optional or self.optional
    if (
        self.access == access
        and self.payload_type is payload_type
        and self.optional == optional
        and self.name == field_name
    ):
      return self
    return type(self)(
        self.path,
        access=access,
        optional=optional,
        payload_type=payload_type,
        name=field_name,
    )

  def __repr__(self) -> str:
    return (
        f"Key({str(self)!r}, access={self.access!r},"
        f" payload_type={self.payload_type!r}, name={self.name!r},"
        f" optional={self.optional!r})"
    )


class RoutingKeyMap(immutabledict.immutabledict[str, object]):
  """Immutable mapping registered as a JAX PyTree for routing key trees."""


RoutingKeyTree: TypeAlias = immutabledict.immutabledict[str, object]


@overload
def key(
    *,
    access: Access = Access.READ,
    payload_type: type[_PayloadT_co],
    optional: bool = False,
) -> Key[_PayloadT_co]:
  ...


@overload
def key(
    *,
    access: Access = Access.READ,
    payload_type: SchemaType = object,
    optional: bool = False,
) -> Any:
  ...


@overload
def key(
    default: str,
    *,
    access: Access = Access.READ,
    payload_type: type[_PayloadT_co],
    optional: bool = False,
) -> Key[_PayloadT_co]:
  ...


@overload
def key(
    default: str,
    *,
    access: Access = Access.READ,
    payload_type: SchemaType = object,
    optional: bool = False,
) -> Any:
  ...


@overload
def key(
    default: None,
    *,
    access: Access = Access.READ,
    payload_type: type[_PayloadT_co],
    optional: bool = False,
) -> Key[_PayloadT_co] | None:
  ...


@overload
def key(
    default: None,
    *,
    access: Access = Access.READ,
    payload_type: SchemaType = object,
    optional: bool = False,
) -> Any:
  ...


def key(
    default: str | None | object = _MISSING_DEFAULT,
    *,
    access: Access = Access.READ,
    payload_type: SchemaType = object,
    optional: bool = False,
) -> object:
  """Declares a non-PyTree dataclass field storing a `Key`."""
  if default is _MISSING_DEFAULT:
    template_key: Key[object] = Key(
        "",
        access=access,
        payload_type=payload_type,
        optional=optional,
    )
    return pytree.field(
        pytree_node=False,
        metadata={_ROUTING_KEY_TEMPLATE_KEY: template_key},
    )
  if default is None:
    template_key = Key(
        "",
        access=access,
        payload_type=payload_type,
        optional=optional,
    )
    return pytree.field(
        default=None,
        pytree_node=False,
        metadata={_ROUTING_KEY_TEMPLATE_KEY: template_key},
    )
  if not isinstance(default, str):
    template_key = Key(
        "",
        access=access,
        payload_type=payload_type,
        optional=optional,
    )
    return pytree.field(
        default=default,
        pytree_node=False,
        metadata={_ROUTING_KEY_TEMPLATE_KEY: template_key},
    )
  default_key: Key[object] = Key(
      default,
      access=access,
      payload_type=payload_type,
      optional=optional,
  )
  return pytree.field(
      default=default_key,
      pytree_node=False,
      metadata={_ROUTING_KEY_TEMPLATE_KEY: default_key},
  )


class RoutedDataclass(pytree.PyTreeNode):
  """Base PyTree dataclass with declarative `Key` registration and traversal."""

  _routing_key_templates: ClassVar[Mapping[str, Key[object] | None]] = {}

  def __init_subclass__(cls, **kwargs: object) -> None:
    cls._normalize_bare_key_fields()
    if (
        "__post_init__" in cls.__dict__
        and cls.__dict__["__post_init__"] is not RoutedDataclass.__post_init__
    ):
      custom_post_init = cls.__dict__["__post_init__"]

      @functools.wraps(custom_post_init)
      def _wrapped_post_init(self: RoutedDataclass) -> None:
        RoutedDataclass.__post_init__(self)
        custom_post_init(self)

      setattr(cls, "__post_init__", _wrapped_post_init)
    super().__init_subclass__(**kwargs)
    cls._register_routing_key_templates()

  @classmethod
  def _normalize_bare_key_fields(cls) -> None:
    """Converts bare `Key` annotations or defaults into `key()` fields."""
    if (
        "__annotations__" not in cls.__dict__
        and "__annotate_func__" not in cls.__dict__
    ):
      return
    module = sys.modules.get(cls.__module__)
    globalns = vars(module) if module is not None else {}
    for field_name, field_type in cls.__annotations__.items():
      if not _is_key_type_annotation(field_type, globalns=globalns):
        continue
      default_val = cls.__dict__.get(field_name, dataclasses.MISSING)
      if isinstance(default_val, dataclasses.Field):
        continue
      if isinstance(default_val, Key):
        setattr(
            cls,
            field_name,
            key(
                default_val.path,
                access=default_val.access,
                payload_type=default_val.payload_type,
                optional=default_val.optional,
            ),
        )
      elif default_val is None:
        setattr(cls, field_name, key(None))
      elif default_val is dataclasses.MISSING:
        setattr(cls, field_name, key())

  def __post_init__(self) -> None:
    self._initialize_routing_keys()

  @property
  def routing_keys(self) -> RoutingKeyTree:
    """Recursively collects a nested mapping of active routing keys."""
    return collect_routing_keys(self)

  @property
  def input_keys(self) -> tuple[Key[object], ...]:
    """Returns keys with strictly `Access.READ` (`access == Access.READ`)."""
    return tuple(
        routing_key
        for routing_key in iter_routing_key_leaves(self.routing_keys)
        if routing_key.access == Access.READ
    )

  @property
  def output_keys(self) -> tuple[Key[object], ...]:
    """Returns keys with strictly `Access.WRITE` (`access == Access.WRITE`)."""
    return tuple(
        routing_key
        for routing_key in iter_routing_key_leaves(self.routing_keys)
        if routing_key.access == Access.WRITE
    )

  @property
  def input_output_keys(self) -> tuple[Key[object], ...]:
    """Returns keys with `Access.READ_WRITE`."""
    return tuple(
        routing_key
        for routing_key in iter_routing_key_leaves(self.routing_keys)
        if routing_key.access == Access.READ_WRITE
    )

  @property
  def read_keys(self) -> tuple[Key[object], ...]:
    """Returns all keys that read from state (`Access.READ in access`)."""
    return tuple(
        routing_key
        for routing_key in iter_routing_key_leaves(self.routing_keys)
        if routing_key.is_read
    )

  @property
  def write_keys(self) -> tuple[Key[object], ...]:
    """Returns all keys that write to state (`Access.WRITE in access`)."""
    return tuple(
        routing_key
        for routing_key in iter_routing_key_leaves(self.routing_keys)
        if routing_key.is_write
    )

  @property
  def optional_keys(self) -> tuple[Key[object], ...]:
    """Returns active routing keys marked `optional=True`."""
    required_paths = {req_key.path for req_key in self.required_read_keys}
    return tuple(
        routing_key
        for routing_key in iter_routing_key_leaves(self.routing_keys)
        if routing_key.optional and routing_key.path not in required_paths
    )

  @property
  def required_read_keys(self) -> tuple[Key[object], ...]:
    """Returns read keys marked `optional=False`."""
    return tuple(
        routing_key
        for routing_key in self.read_keys
        if not routing_key.optional
    )

  @classmethod
  def _register_routing_key_templates(cls) -> None:
    """Collects routing key templates from dataclass fields."""
    cls._routing_key_templates = _extract_class_routing_templates(cls)

  def _initialize_routing_keys(self) -> None:
    """Validates Key fields, coercing str overrides and inheriting metadata."""
    routing_templates = type(self)._routing_key_templates
    for field_info in dataclasses.fields(self):
      field_name = field_info.name
      value = getattr(self, field_name)
      is_routing_field = field_name in routing_templates
      template = routing_templates.get(field_name)
      if isinstance(value, Key):
        resolved = value.resolve_runtime(
            field_name=field_name,
            template=template,
        )
        if resolved is not value:
          object.__setattr__(self, field_name, resolved)
      elif is_routing_field and isinstance(value, str):
        resolved = Key(value).resolve_runtime(
            field_name=field_name,
            template=template,
        )
        object.__setattr__(self, field_name, resolved)
      elif is_routing_field and value is not None:
        raise TypeError(
            f"Routing field '{field_name}' on {type(self).__name__} must be a"
            f" Key or str (or None if optional), got {type(value).__name__}:"
            f" {value!r}"
        )


def require_absolute_path(
    path: str, *, allowed_roots: frozenset[str] = VALID_ROOTS
) -> tuple[str, str]:
  """Splits an absolute routing path into `(root, subpath)` and validates it.

  Args:
    path: Dot-separated routing path string.
    allowed_roots: Set of permitted top-level root names.

  Returns:
    Tuple `(root, subpath)` where `root` is in `allowed_roots` and `subpath` is
    non-empty.

  Raises:
    ValueError: If `root not in allowed_roots` or `subpath` is empty.
  """
  root, _, subpath = path.partition(".")
  if root not in allowed_roots or not subpath:
    raise ValueError(
        f"Path {path!r} must be an absolute path with root in"
        f" {sorted(allowed_roots)!r} and a non-empty subpath."
    )
  return root, subpath


def resolve_keys(
    instance: RoutedDataclass,
    context: pytree.PyTreeNode | Mapping[str, object],
) -> dict[str, object]:
  """Resolves all `read_keys` of `instance` from `context`.

  For each `(field_name, routing_key)` in `instance.routing_keys.items()` where
  `routing_key` is a `Key` with `routing_key.is_read`:
  - If `routing_key.optional` is True: resolves via
    `pytree.get_by_path(context, routing_key, default=None)`.
  - If `routing_key.optional` is False: resolves via
    `pytree.get_by_path(context, routing_key)`, raising `KeyError` if missing.

  Args:
    instance: The `RoutedDataclass` whose read keys should be resolved.
    context: The context PyTree node or mapping to read paths from.

  Returns:
    A dictionary mapping `field_name` to its resolved value from `context`.

  Raises:
    KeyError: If a required read key (`optional=False`) is missing on `context`.
  """
  resolved: dict[str, object] = {}
  for field_name, routing_key in instance.routing_keys.items():
    if not isinstance(routing_key, Key) or not routing_key.is_read:
      continue
    if routing_key.optional:
      resolved[field_name] = pytree.get_by_path(
          context, routing_key, default=None
      )
    else:
      resolved[field_name] = pytree.get_by_path(context, routing_key)
  return resolved


def collect_routing_keys(
    instance: RoutedDataclass,
    *,
    skip_fields: Sequence[str] = (),
) -> RoutingKeyTree:
  """Collects active `Key` leaves and nested `RoutedDataclass` trees."""
  result: dict[str, object] = {}

  for field_info in dataclasses.fields(instance):
    if field_info.name in skip_fields:
      continue
    field_value = getattr(instance, field_info.name)
    if isinstance(field_value, Key):
      result[field_info.name] = field_value
      continue

    child_tree = _collect_nested_routing_keys(field_value)
    if child_tree is not None:
      result[field_info.name] = child_tree

  return RoutingKeyMap(result)


def iter_routing_key_leaves(tree: object) -> Iterator[Key[object]]:
  """Yields `Key` leaves from `tree` in insertion and sequence order."""
  if isinstance(tree, Key):
    yield tree
    return
  if isinstance(tree, Mapping):
    for child in tree.values():
      yield from iter_routing_key_leaves(child)
    return
  if isinstance(tree, Sequence) and not isinstance(tree, (str, bytes)):
    for child in tree:
      yield from iter_routing_key_leaves(child)


def _collect_nested_routing_keys(value: object) -> object | None:
  """Collects nested `RoutedDataclass` routing trees from containers/PyTrees."""
  if isinstance(value, RoutedDataclass):
    return value.routing_keys or None
  if isinstance(value, Mapping):
    nested_map: dict[str, object] = {}
    for entry_key, entry_val in value.items():
      child_tree = _collect_nested_routing_keys(entry_val)
      if child_tree is not None:
        nested_map[str(entry_key)] = child_tree
    return RoutingKeyMap(nested_map) if nested_map else None
  if isinstance(value, (tuple, list)):
    nested_items = [_collect_nested_routing_keys(item) for item in value]
    if not any(item is not None for item in nested_items):
      return None
    return tuple(nested_items) if isinstance(value, tuple) else nested_items

  is_routed_leaf = lambda node: isinstance(node, RoutedDataclass)
  leaves = jax.tree.leaves(value, is_leaf=is_routed_leaf)
  if not any(isinstance(leaf, RoutedDataclass) for leaf in leaves):
    return None

  child_tree = jax.tree.map(
      lambda node: (
          node.routing_keys if isinstance(node, RoutedDataclass) else None
      ),
      value,
      is_leaf=is_routed_leaf,
  )
  if isinstance(child_tree, Mapping):
    child_tree = RoutingKeyMap(child_tree)
  return child_tree if jax.tree.leaves(child_tree) else None


def _extract_class_routing_templates(
    cls: type[object],
) -> dict[str, Key[object] | None]:
  """Extracts routing key field templates from a dataclass."""
  templates: dict[str, Key[object] | None] = {}
  if dataclasses.is_dataclass(cls):
    for field_info in dataclasses.fields(cls):
      template = field_info.metadata.get(_ROUTING_KEY_TEMPLATE_KEY)
      if isinstance(template, Key):
        templates[field_info.name] = template.resolve_runtime(
            field_name=field_info.name
        )
      elif _ROUTING_KEY_TEMPLATE_KEY in field_info.metadata:
        templates[field_info.name] = None
  return templates


def _is_key_type_annotation(
    field_type: object,
    *,
    globalns: Mapping[str, object] | None = None,
) -> bool:
  """Returns True if `field_type` is `Key` or a union containing `Key`."""
  if isinstance(field_type, str):
    try:
      resolved = eval(  # pylint: disable=eval-used
          field_type, dict(globalns or {}), {"Key": Key}
      )
    except (NameError, SyntaxError, TypeError, AttributeError):
      return bool(_KEY_ANNOTATION_PATTERN.search(field_type))
    return _is_key_type_annotation(resolved)
  if field_type is Key or get_origin(field_type) is Key:
    return True
  origin = get_origin(field_type)
  if origin in (types.UnionType, Union):
    return any(
        arg is Key or get_origin(arg) is Key for arg in get_args(field_type)
    )
  return False


# Register RoutingKeyMap as a JAX PyTree node without altering immutabledict.
try:
  jax.tree_util.register_pytree_with_keys(
      RoutingKeyMap,
      lambda mapping: (
          [
              (jax.tree_util.DictKey(entry_key), mapping[entry_key])
              for entry_key in sorted(mapping.keys(), key=str)
          ],
          tuple(sorted(mapping.keys(), key=str)),
      ),
      lambda keys, values: RoutingKeyMap(zip(keys, values)),
  )
except (ValueError, AttributeError):
  try:
    jax.tree_util.register_pytree_node(
        RoutingKeyMap,
        lambda mapping: (
            tuple(
                mapping[entry_key]
                for entry_key in sorted(mapping.keys(), key=str)
            ),
            tuple(sorted(mapping.keys(), key=str)),
        ),
        lambda keys, values: RoutingKeyMap(zip(keys, values)),
    )
  except ValueError:
    # Duplicate PyTree registration is expected and safe to ignore.
    pass
