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

"""Lightweight JAX PyTree dataclass decorator and base class."""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
from typing import Final, Never, Self, TypeAlias, TypeVar, cast, dataclass_transform, overload
import jax
import jaxtyping as jt

_T = TypeVar("_T")
_LeafT = TypeVar("_LeafT")
PathInput: TypeAlias = str | Sequence[str | int]
PathSegments: TypeAlias = tuple[str | int, ...]

STAR: Final[str] = "*"
DOUBLE_STAR: Final[str] = "**"
WILDCARDS: Final[frozenset[str]] = frozenset((STAR, DOUBLE_STAR))
_MISSING_DEFAULT: Final[object] = object()
_PYTREE_REGISTERED_ATTR: Final[str] = "_pytree_registered"


@overload
def field(
    *,
    pytree_node: bool = True,
    batched: bool = True,
    default: _T,
    init: bool = True,
    repr: bool = True,  # pylint: disable=redefined-builtin
    hash: bool | None = None,  # pylint: disable=redefined-builtin
    compare: bool = True,
    metadata: Mapping[str, object] | None = None,
    kw_only: bool = ...,
) -> _T:
  ...


@overload
def field(
    *,
    pytree_node: bool = True,
    batched: bool = True,
    default_factory: Callable[[], _T],
    init: bool = True,
    repr: bool = True,  # pylint: disable=redefined-builtin
    hash: bool | None = None,  # pylint: disable=redefined-builtin
    compare: bool = True,
    metadata: Mapping[str, object] | None = None,
    kw_only: bool = ...,
) -> _T:
  ...


@overload
def field(
    *,
    pytree_node: bool = True,
    batched: bool = True,
    init: bool = True,
    repr: bool = True,  # pylint: disable=redefined-builtin
    hash: bool | None = None,  # pylint: disable=redefined-builtin
    compare: bool = True,
    metadata: Mapping[str, object] | None = None,
    kw_only: bool = ...,
) -> Never:
  ...


def field(
    *,
    pytree_node: bool = True,
    batched: bool = True,
    default: object = _MISSING_DEFAULT,
    default_factory: Callable[[], object] | None = None,
    init: bool = True,
    repr: bool = True,  # pylint: disable=redefined-builtin
    hash: bool | None = None,  # pylint: disable=redefined-builtin
    compare: bool = True,
    metadata: Mapping[str, object] | None = None,
    kw_only: bool = cast(bool, dataclasses.MISSING),
) -> object:
  """Declares a dataclass field with JAX PyTree and batching metadata."""
  metadata_dict = dict(metadata) if metadata is not None else {}
  metadata_dict["pytree_node"] = pytree_node
  metadata_dict["batched"] = batched and pytree_node
  if default is not _MISSING_DEFAULT:
    return dataclasses.field(
        default=default,
        init=init,
        repr=repr,
        hash=hash,
        compare=compare,
        metadata=metadata_dict,
        kw_only=kw_only,
    )
  if default_factory is not None:
    return dataclasses.field(
        default_factory=default_factory,
        init=init,
        repr=repr,
        hash=hash,
        compare=compare,
        metadata=metadata_dict,
        kw_only=kw_only,
    )
  return dataclasses.field(
      init=init,
      repr=repr,
      hash=hash,
      compare=compare,
      metadata=metadata_dict,
      kw_only=kw_only,
  )


@dataclass_transform(
    frozen_default=True,
    kw_only_default=True,
    field_specifiers=(field, dataclasses.field),
)
@overload
def pytree_dataclass(cls: type[_T], *, kw_only: bool = True) -> type[_T]:
  ...


@dataclass_transform(
    frozen_default=True,
    kw_only_default=True,
    field_specifiers=(field, dataclasses.field),
)
@overload
def pytree_dataclass(*, kw_only: bool = True) -> Callable[[type[_T]], type[_T]]:
  ...


@dataclass_transform(
    frozen_default=True,
    kw_only_default=True,
    field_specifiers=(field, dataclasses.field),
)
def pytree_dataclass(
    cls: type[_T] | None = None,
    *,
    kw_only: bool = True,
) -> type[_T] | Callable[[type[_T]], type[_T]]:
  """Transforms a class into a frozen, keyword-only JAX PyTree dataclass."""

  def wrap(target_cls: type[_T]) -> type[_T]:
    if target_cls.__dict__.get(_PYTREE_REGISTERED_ATTR, False):
      return target_cls

    dataclass_cls = dataclasses.dataclass(frozen=True, kw_only=kw_only)(
        target_cls
    )

    data_fields: list[str] = []
    meta_fields: list[str] = []
    if dataclasses.is_dataclass(dataclass_cls):
      for field_info in dataclasses.fields(dataclass_cls):
        if not field_info.init:
          continue
        if field_info.metadata.get("pytree_node", True):
          data_fields.append(field_info.name)
        else:
          meta_fields.append(field_info.name)

    jax.tree_util.register_dataclass(  # pyrefly: ignore[bad-specialization]
        dataclass_cls,
        data_fields=data_fields,
        meta_fields=meta_fields,
    )
    setattr(dataclass_cls, _PYTREE_REGISTERED_ATTR, True)
    return dataclass_cls

  if cls is None:
    return wrap
  return wrap(cls)


def parse_path(path: PathInput) -> PathSegments:
  """Parses a dot-separated string or segment sequence into a tuple.

  Args:
    path: Dot-separated path string or sequence of string/int segments.

  Returns:
    Tuple of normalized path segments.

  Raises:
    TypeError: If `path` is neither a `str` nor a `Sequence[str | int]`.
  """
  match path:
    case "":
      return ()
    case str():
      return tuple(path.split("."))
    case Sequence():
      if isinstance(path, (bytes, bytearray)):
        raise TypeError(f"Unsupported path type: {type(path)}")
      return tuple(path)
    case _:
      raise TypeError(f"Unsupported path type: {type(path)}")


def _get_by_path_impl(
    pytree_obj: object,
    path: PathInput,
    default: object = ...,
) -> object:
  """Default structural `get_by_path` traversal without method dispatch."""
  parts = parse_path(path)
  has_default = default is not ... and default is not dataclasses.MISSING

  if not parts:
    return pytree_obj

  if any(wildcard in parts for wildcard in WILDCARDS):
    matched: dict[str, object] = {}
    _collect_wildcard_matches(pytree_obj, parts, prefix="", out=matched)
    if not matched and has_default:
      return default
    return matched

  current = pytree_obj
  for part in parts:
    try:
      current = _step_into(current, part)
    except KeyError:
      if has_default:
        return default
      raise
  return current


def get_by_path(
    pytree_obj: object,
    path: PathInput,
    default: object = ...,
) -> object:
  """Retrieves a nested attribute, key, sequence index/name, or `*` glob dict.

  Args:
    pytree_obj: Root container or PyTree object to traverse.
    path: Dot-separated path string or sequence of segments.
    default: Fallback value returned when `path` is absent.

  Returns:
    Resolved value at `path`, a dict of matched paths for `*` globs, or
    `default` when specified and `path` cannot be resolved.

  Raises:
    KeyError: If any path segment cannot be resolved and `default` is omitted,
      or if a sequence `.name` lookup matches multiple elements.
  """
  if isinstance(pytree_obj, PyTreeNode):
    return pytree_obj.get_by_path(path, default=default)
  return _get_by_path_impl(pytree_obj, path, default=default)


def _has_path_impl(pytree_obj: object, path: PathInput) -> bool:
  """Default structural `has_path` check using `get_by_path`."""
  parts = parse_path(path)
  try:
    resolved = get_by_path(pytree_obj, parts)
    if any(wildcard in parts for wildcard in WILDCARDS):
      return isinstance(resolved, dict) and bool(resolved)
    return True
  except (KeyError, IndexError, TypeError):
    return False


def has_path(pytree_obj: object, path: PathInput) -> bool:
  """Returns True if `path` resolves on `pytree_obj` without error."""
  if isinstance(pytree_obj, PyTreeNode):
    return pytree_obj.has_path(path)
  return _has_path_impl(pytree_obj, path)


def flatten_with_path(pytree_obj: jt.PyTree[_LeafT]) -> dict[str, _LeafT]:
  """Flattens a JAX PyTree into a dict keyed by dot-separated leaf paths."""
  leaves_with_path = jax.tree.leaves_with_path(pytree_obj)
  result: dict[str, _LeafT] = {}
  for key_path, leaf_value in leaves_with_path:
    str_segments = [_key_entry_to_str(entry) for entry in key_path]
    dot_path = ".".join(str_segments)
    result[dot_path] = leaf_value
  return result


def _replace_by_path_impl(
    instance: _T,
    path_or_overrides: Mapping[str, object] | PathInput | None = None,
    value: object = ...,
    *,
    path: PathInput | None = None,
) -> _T:
  """Default structural `replace_by_path` without method dispatch."""
  if path is not None:
    if path_or_overrides is not None:
      raise ValueError(
          "Specify either `path_or_overrides` or keyword `path`, not both."
      )
    target: Mapping[str, object] | PathInput = path
  elif path_or_overrides is None:
    raise ValueError(
        "Either `path_or_overrides` or keyword `path` must be provided."
    )
  else:
    target = path_or_overrides

  if isinstance(target, Mapping):
    if value is not ... and value is not dataclasses.MISSING:
      raise ValueError(
          "value must not be provided when path_or_overrides is a mapping."
      )
    current = instance
    for path_key, new_val in target.items():
      parts = parse_path(path_key)
      if not parts:
        current = cast(_T, new_val)
      else:
        current = _replace_parts(current, parts, new_val)
    return current
  if isinstance(target, (str, Sequence)) and not isinstance(
      target, (bytes, bytearray)
  ):
    if value is ... or value is dataclasses.MISSING:
      raise ValueError(
          "A replacement value must be provided when path_or_overrides is a"
          " path."
      )
    parts = parse_path(target)
    if not parts:
      return cast(_T, value)
    return _replace_parts(instance, parts, value)
  raise TypeError(
      f"path_or_overrides must be a path or Mapping, got {type(target)}."
  )


def replace_by_path(
    instance: _T,
    path_or_overrides: Mapping[str, object] | PathInput | None = None,
    value: object = ...,
    *,
    path: PathInput | None = None,
) -> _T:
  """Immutably replaces nested fields at dot-separated paths or `*` globs.

  Args:
    instance: Target container or PyTree instance to update.
    path_or_overrides: Positional path or mapping of path overrides.
    value: Replacement value when updating a single path.
    path: Keyword-only target path alternative to `path_or_overrides`.

  Returns:
    Updated copy of `instance` with requested path replacements applied.

  Raises:
    TypeError: If `path_or_overrides` is not a path or `Mapping`.
    ValueError: If `path` / `path_or_overrides` or `value` arguments conflict.
    KeyError: If any path segment cannot be resolved on `instance`.
  """
  if isinstance(instance, PyTreeNode):
    return cast(
        _T,
        instance.replace_by_path(path_or_overrides, value, path=path),
    )
  return _replace_by_path_impl(instance, path_or_overrides, value, path=path)


def _with_overrides_impl(
    instance: _T,
    overrides: Mapping[str, object] | None = None,
    /,
    **kw_overrides: object,
) -> _T:
  """Default `with_overrides` implementation without method dispatch."""
  updated = instance
  if overrides is not None:
    updated = replace_by_path(updated, overrides)
  if kw_overrides:
    updated = replace_by_path(updated, kw_overrides)
  return updated


def with_overrides(
    instance: _T,
    overrides: Mapping[str, object] | None = None,
    /,
    **kw_overrides: object,
) -> _T:
  """Returns a copy of `instance` with mapping and keyword path overrides."""
  if isinstance(instance, PyTreeNode):
    return cast(_T, instance.with_overrides(overrides, **kw_overrides))
  return _with_overrides_impl(instance, overrides, **kw_overrides)


@dataclass_transform(
    frozen_default=True,
    kw_only_default=True,
    field_specifiers=(field, dataclasses.field),
)
class PyTreeNode:
  """Base class for frozen, keyword-only JAX PyTree dataclasses."""

  def __init_subclass__(cls, **kwargs: object) -> None:
    super().__init_subclass__(**kwargs)
    pytree_dataclass(cls)

  def replace(self, **updates: object) -> Self:
    """Returns a new instance with the specified fields updated."""
    return dataclasses.replace(self, **updates)  # pyrefly: ignore[bad-specialization]

  def replace_by_path(
      self,
      path_or_overrides: Mapping[str, object] | PathInput | None = None,
      value: object = ...,
      *,
      path: PathInput | None = None,
  ) -> Self:
    """Immutably replaces nested fields by positional or keyword path."""
    return _replace_by_path_impl(self, path_or_overrides, value, path=path)

  def with_overrides(
      self,
      overrides: Mapping[str, object] | None = None,
      /,
      **kw_overrides: object,
  ) -> Self:
    """Returns a copy of this node with path overrides applied."""
    return _with_overrides_impl(self, overrides, **kw_overrides)

  def get_by_path(self, path: PathInput, default: object = ...) -> object:
    """Retrieves a nested attribute or key value by dot-separated path."""
    return _get_by_path_impl(self, path, default=default)

  def has_path(self, path: PathInput) -> bool:
    """Returns True if `path` resolves on this instance without error."""
    return _has_path_impl(self, path)

  def __contains__(self, path: object) -> bool:
    """Returns True if `path` resolves on this instance without error."""
    if isinstance(path, (str, Sequence)) and not isinstance(
        path, (bytes, bytearray)
    ):
      return self.has_path(path)
    return False


def _parse_sequence_index(part: str | int) -> int | None:
  """Parses an integer or signed integer string into a sequence index."""
  match part:
    case int():
      return part
    case str() if part.isdigit() or (
        part.startswith("-") and part[1:].isdigit()
    ):
      return int(part)
    case _:
      return None


def _resolve_sequence_index(seq: Sequence[object], part: str | int) -> int:
  """Resolves an integer index or unique element `.name` on `seq`."""
  index = _parse_sequence_index(part)
  if index is not None:
    if -len(seq) <= index < len(seq):
      return index
    raise KeyError(f"Index {index} out of range for {type(seq).__name__}")
  if isinstance(part, str) and part not in WILDCARDS:
    matched = [
        i for i, item in enumerate(seq) if getattr(item, "name", None) == part
    ]
    if len(matched) > 1:
      raise KeyError(
          f"Ambiguous element name {part!r} matched {len(matched)} elements in"
          f" {type(seq).__name__}"
      )
    if len(matched) == 1:
      return matched[0]
  raise KeyError(f"Invalid sequence index {part!r} for {type(seq).__name__}")


def _step_into(current: object, part: str | int) -> object:
  """Resolves a single path segment on `current`."""
  if isinstance(current, Mapping):
    if part in current:
      return current[part]
    if isinstance(part, str) and part.isdigit():
      int_key = int(part)
      if int_key in current:
        return current[int_key]
    raise KeyError(f"Key {part!r} not found in mapping")
  if isinstance(current, Sequence) and not isinstance(
      current, (str, bytes, bytearray)
  ):
    index = _resolve_sequence_index(current, part)
    return current[index]
  if isinstance(part, str) and hasattr(current, part):
    return getattr(current, part)
  raise KeyError(
      f"Attribute or key {part!r} not found on {type(current).__name__}"
  )


def _iter_child_items(container: object) -> list[tuple[str, object]]:
  """Returns child `(str_key, child_value)` pairs for wildcard expansion."""
  if dataclasses.is_dataclass(container) and not isinstance(container, type):
    return [
        (field_info.name, getattr(container, field_info.name))
        for field_info in dataclasses.fields(container)
    ]
  if isinstance(container, Mapping):
    return [
        (str(entry_key), entry_val)
        for entry_key, entry_val in container.items()
    ]
  if isinstance(container, Sequence) and not isinstance(
      container, (str, bytes, bytearray)
  ):
    return [(str(i), item) for i, item in enumerate(container)]
  return []


def _collect_wildcard_matches(
    current: object,
    parts: Sequence[str | int],
    prefix: str,
    out: dict[str, object],
) -> None:
  """Recursively collects wildcard path matches into `out`."""
  if not parts:
    out[prefix] = current
    return

  head = parts[0]
  tail = parts[1:]
  if head == STAR:
    for child_key, child_val in _iter_child_items(current):
      child_prefix = f"{prefix}.{child_key}" if prefix else child_key
      _collect_wildcard_matches(child_val, tail, child_prefix, out)
    return

  if head == DOUBLE_STAR:
    _collect_wildcard_matches(current, tail, prefix, out)
    for child_key, child_val in _iter_child_items(current):
      child_prefix = f"{prefix}.{child_key}" if prefix else child_key
      _collect_wildcard_matches(child_val, parts, child_prefix, out)
    return

  try:
    next_val = _step_into(current, head)
  except KeyError:
    return
  next_prefix = f"{prefix}.{head}" if prefix else str(head)
  _collect_wildcard_matches(next_val, tail, next_prefix, out)


def _key_entry_to_str(entry: object) -> str:
  """Converts a JAX key path entry to a clean string key."""
  if hasattr(entry, "name"):
    return str(entry.name)
  if hasattr(entry, "key"):
    return str(entry.key)
  if hasattr(entry, "idx"):
    return str(entry.idx)
  return str(entry).strip("().[]'\"")


def _replace_parts(
    node: _T,
    parts: Sequence[str | int],
    new_val: object,
) -> _T:
  """Recursively replaces the value at `parts` within `node`."""
  if DOUBLE_STAR in parts:
    raise NotImplementedError(
        "DOUBLE_STAR is not supported for replace_by_path."
    )
  if not parts:
    return cast(_T, new_val)

  head = parts[0]
  tail = parts[1:]

  if head == STAR:
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
      updates = {}
      for field_info in dataclasses.fields(node):
        if not field_info.init:
          continue
        child_val = getattr(node, field_info.name)
        updates[field_info.name] = (
            new_val if not tail else _replace_parts(child_val, tail, new_val)
        )
      return dataclasses.replace(node, **updates)
    if isinstance(node, Mapping):
      mapping_updates = {}
      for entry_key, entry_val in node.items():
        mapping_updates[entry_key] = (
            new_val if not tail else _replace_parts(entry_val, tail, new_val)
        )
      return type(node)(mapping_updates)  # pyrefly: ignore[bad-return]
    if isinstance(node, (list, tuple)):
      seq_updates = [
          new_val if not tail else _replace_parts(item, tail, new_val)
          for item in node
      ]
      return type(node)(seq_updates)  # pyrefly: ignore[bad-return]
    raise KeyError(f"Cannot expand wildcard '*' on {type(node).__name__}")

  if isinstance(node, Mapping):
    if head in node:
      head_key = head
    elif isinstance(head, str) and head.isdigit() and int(head) in node:
      head_key = int(head)
    else:
      raise KeyError(f"Key {head!r} not found in mapping")
    updated_mapping = dict(node)
    if not tail:
      updated_mapping[head_key] = new_val
    else:
      updated_mapping[head_key] = _replace_parts(node[head_key], tail, new_val)
    return type(node)(updated_mapping)  # pyrefly: ignore[bad-return]

  if isinstance(node, (list, tuple)):
    index = _resolve_sequence_index(node, head)
    updated_seq = list(node)
    if not tail:
      updated_seq[index] = new_val
    else:
      updated_seq[index] = _replace_parts(node[index], tail, new_val)
    return type(node)(updated_seq)  # pyrefly: ignore[bad-return]

  if dataclasses.is_dataclass(node) and not isinstance(node, type):
    field_name = str(head)
    valid_fields = {f.name for f in dataclasses.fields(node)}
    if field_name not in valid_fields:
      raise KeyError(f"Field {field_name!r} not found on {type(node).__name__}")
    if not tail:
      return dataclasses.replace(node, **{field_name: new_val})
    child_val = getattr(node, field_name)
    updated_child = _replace_parts(child_val, tail, new_val)
    return dataclasses.replace(node, **{field_name: updated_child})

  raise KeyError(f"Cannot replace segment {head!r} on {type(node).__name__}")
