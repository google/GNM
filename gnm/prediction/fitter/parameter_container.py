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

"""Base PyTree container for hierarchical Parameter collections."""

from collections.abc import Sequence
import dataclasses
import enum
from typing import Self

from gnm.prediction.fitter import pending
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import slicing
import jax
import jax.numpy as jnp
import jaxtyping as jt


class ParameterSharing(enum.Enum):
  """Sharing strategies across Person (0), Frame (1), and View (2)."""

  GLOBAL = "global"
  PER_PERSON = "per_person"
  PER_FRAME = "per_frame"
  PER_VIEW = "per_view"
  PER_PERSON_FRAME = "per_person_frame"
  PER_PERSON_VIEW = "per_person_view"
  PER_FRAME_VIEW = "per_frame_view"
  UNIQUE = "unique"

  @property
  def active_axes(self) -> tuple[int, ...]:
    """Returns active (non-singleton) batch axis indices in (0=P, 1=F, 2=U)."""
    match self:
      case ParameterSharing.GLOBAL:
        return ()
      case ParameterSharing.PER_PERSON:
        return (0,)
      case ParameterSharing.PER_FRAME:
        return (1,)
      case ParameterSharing.PER_VIEW:
        return (2,)
      case ParameterSharing.PER_PERSON_FRAME:
        return (0, 1)
      case ParameterSharing.PER_PERSON_VIEW:
        return (0, 2)
      case ParameterSharing.PER_FRAME_VIEW:
        return (1, 2)
      case ParameterSharing.UNIQUE:
        return (0, 1, 2)

  @property
  def reduction_axes(self) -> tuple[int, ...]:
    """Returns the shared (singleton) batch axis indices in (0=P, 1=F, 2=U)."""
    active = self.active_axes
    return tuple(axis for axis in (0, 1, 2) if axis not in active)

  def axis_flags(self, num_batch_dims: int = 3) -> tuple[bool, ...]:
    """Returns booleans indicating which axes vary for this sharing mode.

    Args:
      num_batch_dims: Number of leading batch dimensions (2 for (P, F), 3 for
        (P, F, U)).

    Returns:
      Tuple of booleans of length `num_batch_dims`, where True indicates the
      axis varies and False indicates the axis is shared (size 1).

    Raises:
      ValueError: If `num_batch_dims` is not 2 or 3.
    """
    flags_3d = tuple(axis in self.active_axes for axis in (0, 1, 2))
    if num_batch_dims == 3:
      return flags_3d
    if num_batch_dims == 2:
      return flags_3d[:2]
    raise ValueError(f"Unsupported num_batch_dims: {num_batch_dims}")


def validate_axis_invariance(
    sharing: ParameterSharing,
    axis: int,
    name: str,
) -> None:
  """Validates that `sharing` does not vary along `axis` (0=P, 1=F, 2=U).

  Args:
    sharing: ParameterSharing mode to validate.
    axis: Batch axis index (0=Person, 1=Frame, 2=View) that must be shared.
    name: Human-readable parameter name for error reporting.

  Raises:
    ValueError: If `axis in sharing.active_axes`.
  """
  axis_names = {0: "person (P)", 1: "frame (F)", 2: "view (U)"}
  if axis in sharing.active_axes:
    axis_label = axis_names.get(axis, str(axis))
    raise ValueError(
        f"Parameter '{name}' must be invariant along the {axis_label} axis,"
        f" but got sharing={sharing}."
    )


def canonicalize_parameter_value(
    value: jt.Shaped[jt.ArrayLike, "..."],
    sharing: ParameterSharing,
    semantic_rank: int,
) -> jt.Shaped[jt.Array, "P F U *B"]:
  """Canonicalizes a parameter array to 3 leading (P, F, U) batch dimensions.

  Args:
    value: Raw array-like parameter value.
    sharing: ParameterSharing strategy.
    semantic_rank: Number of trailing semantic dimensions.

  Returns:
    A JAX array with shape `(P, F, U, *semantic_shape)` satisfying the sharing
    invariants.

  Raises:
    ValueError: If `value` rank or shared dimensions are incompatible with
      `sharing` and `semantic_rank`.
  """
  arr = jnp.asarray(value, dtype=jnp.float32)

  if arr.ndim < semantic_rank:
    raise ValueError(
        f"Array ndim ({arr.ndim}) must be >= semantic_rank ({semantic_rank})."
    )

  semantic_shape = (
      arr.shape[arr.ndim - semantic_rank :] if semantic_rank > 0 else ()
  )
  batch_shape = arr.shape[: arr.ndim - semantic_rank]
  batch_ndim = len(batch_shape)
  active_axes = sharing.active_axes

  if batch_ndim == 0:
    return arr.reshape((1, 1, 1, *semantic_shape))

  if batch_ndim == 3:
    for axis_index in sharing.reduction_axes:
      if batch_shape[axis_index] != 1:
        raise ValueError(
            f"Shared axis {axis_index} for sharing {sharing} must have size 1,"
            f" but got size {batch_shape[axis_index]} in batch shape"
            f" {batch_shape}."
        )
    return arr

  if batch_ndim == len(active_axes):
    canonical_batch = [1, 1, 1]
    for src_index, target_axis in enumerate(active_axes):
      canonical_batch[target_axis] = batch_shape[src_index]
    return arr.reshape((*canonical_batch, *semantic_shape))

  if batch_ndim == 2:
    flags_2d = sharing.axis_flags(2)
    for axis_index, is_varying in enumerate(flags_2d):
      if not is_varying and batch_shape[axis_index] != 1:
        raise ValueError(
            f"Shared axis {axis_index} for sharing {sharing} must have size 1,"
            f" but got size {batch_shape[axis_index]} in batch shape"
            f" {batch_shape}."
        )
    return arr.reshape((batch_shape[0], batch_shape[1], 1, *semantic_shape))

  if batch_ndim == 1 and batch_shape[0] == 1:
    return arr.reshape((1, 1, 1, *semantic_shape))

  raise ValueError(
      f"Cannot canonicalize parameter value with shape {arr.shape}"
      f" (batch_shape={batch_shape}) for sharing={sharing} and"
      f" semantic_rank={semantic_rank}."
  )


@pytree.pytree_dataclass
class Parameter(pytree.PyTreeNode):
  """Wraps an optimizable array parameter with static optimization metadata.

  Attributes:
    value: Underlying JAX array or boolean mask flag.
    optimize: Static boolean flag indicating whether this parameter is active.
    sharing: Strategy defining how parameter is shared across batch dimensions.
    semantic_rank: Number of semantic trailing dimensions for the parameter.
  """

  value: jt.Shaped[jt.Array, "..."]
  optimize: bool = pytree.field(default=True, pytree_node=False, kw_only=False)
  sharing: ParameterSharing = pytree.field(
      default=ParameterSharing.UNIQUE, pytree_node=False, kw_only=False
  )
  semantic_rank: int = pytree.field(default=1, pytree_node=False, kw_only=False)

  @classmethod
  def create(
      cls,
      value: jt.Shaped[jt.ArrayLike, "..."],
      optimize: bool = True,
      sharing: ParameterSharing = ParameterSharing.UNIQUE,
      semantic_rank: int = 1,
      *,
      canonicalize: bool = False,
  ) -> Self:
    """Constructs and validates a Parameter instance.

    Args:
      value: Raw array-like data.
      optimize: Whether this parameter is active for optimization.
      sharing: Parameter sharing strategy across batch dimensions.
      semantic_rank: Trailing semantic dimensions count.
      canonicalize: If True, reshapes `value` to have 3 leading `(P, F, U)`
        batch dimensions.

    Returns:
      A validated Parameter instance.

    Raises:
      ValueError: If array ndim is less than semantic rank or violates sharing
        axis size constraints.
    """
    if canonicalize:
      value_array = canonicalize_parameter_value(
          value, sharing=sharing, semantic_rank=semantic_rank
      )
    else:
      value_array = jnp.asarray(value, dtype=jnp.float32)
      canonicalize_parameter_value(
          value_array, sharing=sharing, semantic_rank=semantic_rank
      )
    return cls(
        value=value_array,
        optimize=optimize,
        sharing=sharing,
        semantic_rank=semantic_rank,
    )

  @property
  def batch_shape(self) -> tuple[int, ...]:
    """Returns the leading batch dimensions before `semantic_rank`."""
    if isinstance(self.value, bool):
      return ()
    return self.value.shape[: self.value.ndim - self.semantic_rank]

  def validate(self) -> None:
    """Validates parameter rank and sharing axis constraints."""
    if isinstance(self.value, bool):
      return
    canonicalize_parameter_value(
        self.value, sharing=self.sharing, semantic_rank=self.semantic_rank
    )

  def broadcast_to(self, batch_shape: tuple[int, ...]) -> Self:
    """Broadcasts parameter value to the target batch shape."""
    if isinstance(self.value, bool):
      return self

    num_batch_dims = len(batch_shape)
    semantic_shape = (
        self.value.shape[self.value.ndim - self.semantic_rank :]
        if self.semantic_rank > 0
        else ()
    )
    current_batch_ndim = self.value.ndim - self.semantic_rank
    if current_batch_ndim > num_batch_dims:
      raise ValueError(
          f"Parameter value has {current_batch_ndim} batch dimensions, which"
          f" exceeds target batch shape {batch_shape}."
      )

    if current_batch_ndim == num_batch_dims:
      expanded_value = self.value
    elif num_batch_dims == 3:
      expanded_value = canonicalize_parameter_value(
          self.value, sharing=self.sharing, semantic_rank=self.semantic_rank
      )
    elif current_batch_ndim == 0:
      expanded_value = self.value.reshape(
          (1,) * num_batch_dims + semantic_shape
      )
    else:
      flags = self.sharing.axis_flags(num_batch_dims)
      varying_indices = [
          axis_index for axis_index, is_var in enumerate(flags) if is_var
      ]
      if current_batch_ndim == len(varying_indices):
        expanded_value = self.value
        for axis_index, is_var in enumerate(flags):
          if not is_var:
            expanded_value = jnp.expand_dims(expanded_value, axis=axis_index)
      else:
        missing_dims = num_batch_dims - current_batch_ndim
        expanded_value = jnp.expand_dims(
            self.value, axis=tuple(range(missing_dims))
        )

    target_shape = (*batch_shape, *semantic_shape)
    broadcasted_value = jnp.broadcast_to(expanded_value, target_shape)
    return self.replace(value=broadcasted_value)

  def update(
      self,
      new_value: jt.Float[jt.ArrayLike, "P F U *B"],
      mask: jt.Bool[jt.ArrayLike, "P F U"] | None = None,
  ) -> Self:
    """Updates parameter by reducing `new_value` over `sharing.reduction_axes`.

    Args:
      new_value: Updated parameter array with 3D `(P, F, U)` batch dimensions
        (or canonicalizable to 3D).
      mask: Optional boolean validity mask of shape `(P, F, U)`. When provided,
        only masked-true entries update the parameter or contribute to the mean
        over `reduction_axes`, and masked-out slices preserve existing values
        when broadcast-compatible.

    Returns:
      A new `Parameter` instance with the reduced value.
    """
    arr = jnp.asarray(new_value, dtype=self.value.dtype)
    if arr.ndim == self.semantic_rank + 2:
      arr = jnp.expand_dims(arr, axis=2)
    elif arr.ndim != self.semantic_rank + 3:
      arr = canonicalize_parameter_value(
          arr, sharing=self.sharing, semantic_rank=self.semantic_rank
      )

    reduction_axes = self.sharing.reduction_axes
    if mask is None:
      if not reduction_axes:
        reduced = arr
      else:
        reduced = jnp.mean(arr, axis=reduction_axes, keepdims=True)
      return self.replace(value=reduced)

    raw_mask = jnp.asarray(mask)
    if raw_mask.ndim == 2:
      raw_mask = jnp.expand_dims(raw_mask, axis=2)
    active_3d = jnp.broadcast_to(
        raw_mask if raw_mask.dtype == jnp.bool_ else (raw_mask > 0),
        arr.shape[:3],
    )
    expanded_shape = (*arr.shape[:3], *((1,) * self.semantic_rank))
    expanded_active = jnp.reshape(active_3d, expanded_shape)

    target_reduced_batch = tuple(
        1 if axis in reduction_axes else arr.shape[axis] for axis in range(3)
    )
    target_reduced_shape = (*target_reduced_batch, *arr.shape[3:])
    prior_canonical = canonicalize_parameter_value(
        self.value, sharing=self.sharing, semantic_rank=self.semantic_rank
    ).astype(arr.dtype)
    can_broadcast_prior = prior_canonical.shape[3:] == arr.shape[3:] and all(
        prior_dim in (1, target_dim)
        for prior_dim, target_dim in zip(
            prior_canonical.shape[:3], target_reduced_batch
        )
    )

    if not reduction_axes:
      if can_broadcast_prior:
        fallback_reduced = jnp.broadcast_to(
            prior_canonical, target_reduced_shape
        )
        reduced = jnp.where(expanded_active, arr, fallback_reduced)
      else:
        reduced = arr
      return self.replace(value=reduced)

    safe_arr = jnp.where(expanded_active, arr, 0.0)
    if raw_mask.dtype == jnp.bool_:
      expanded_weights = expanded_active.astype(arr.dtype)
    else:
      weights_3d = jnp.broadcast_to(
          raw_mask.astype(arr.dtype), arr.shape[:3]
      )
      expanded_weights = jnp.where(
          expanded_active,
          jnp.reshape(weights_3d, expanded_shape),
          0.0,
      )
    weighted_sum = jnp.sum(
        safe_arr * expanded_weights, axis=reduction_axes, keepdims=True
    )
    weight_count = jnp.sum(
        expanded_weights, axis=reduction_axes, keepdims=True
    )
    safe_weight_count = jnp.where(weight_count > 0, weight_count, 1.0)
    if can_broadcast_prior:
      fallback_reduced = jnp.broadcast_to(
          prior_canonical, target_reduced_shape
      )
    else:
      fallback_reduced = jnp.mean(arr, axis=reduction_axes, keepdims=True)
    reduced = jnp.where(
        weight_count > 0,
        weighted_sum / safe_weight_count,
        fallback_reduced,
    )
    return self.replace(value=reduced)

  def __getitem__(self, key: slicing.IndexKey) -> Self:
    """Slices the parameter along (P, F, U) while preserving its batch rank."""
    if isinstance(self.value, bool):
      return self
    if key is None:
      return self
    norm_key = slicing.normalize_key(key)
    batch_ndim = self.value.ndim - self.semantic_rank
    if batch_ndim <= 0:
      return self
    if batch_ndim == 3:
      sliced = slicing.slice_array(self.value, key)
      masked_sliced = slicing.apply_trainable_mask(
          key, sliced, self.semantic_rank
      )
      return self.replace(value=masked_sliced)

    active_axes = self.sharing.active_axes
    if batch_ndim == len(active_axes):
      batch_axes = active_axes
    else:
      batch_axes = tuple(range(batch_ndim))

    sliced = self.value
    for value_axis, canonical_axis in enumerate(batch_axes):
      dim_slice = slicing.to_dim_slice(
          norm_key[canonical_axis], sliced.shape[value_axis]
      )
      if not isinstance(dim_slice, slice) or dim_slice != slice(None):
        index_tuple = (slice(None),) * value_axis + (dim_slice, ...)
        sliced = sliced[index_tuple]

    masked_sliced = _apply_trainable_mask_for_axes(
        key, sliced, batch_axes, self.semantic_rank
    )
    return self.replace(value=masked_sliced)


@pytree.pytree_dataclass
class ParameterContainer(pytree.PyTreeNode):
  """Base PyTree container for hierarchical `Parameter` collections."""

  def __getitem__(self, key: slicing.IndexKey) -> Self:
    """Slices `Parameter` and nested `ParameterContainer` leaves by `key`."""
    if key is None:
      return self
    slicing.normalize_key(key)
    return jax.tree.map(
        lambda node: node[key] if _is_parameter_leaf(node) else node,
        self,
        is_leaf=lambda node: (
            _is_parameter_leaf(node) or node is pending.PENDING
        ),
    )

  def broadcast_to(self, batch_shape: tuple[int, ...]) -> Self:
    """Broadcasts all `Parameter` leaves to `batch_shape`."""
    return jax.tree.map(
        lambda node: (
            node.broadcast_to(batch_shape) if _is_parameter_leaf(node) else node
        ),
        self,
        is_leaf=lambda node: (
            _is_parameter_leaf(node) or node is pending.PENDING
        ),
    )

  def create_mask(
      self,
      *,
      trainable_keys: Sequence[str] | None = None,
  ) -> Self:
    """Creates a boolean optimization mask tree over `Parameter` leaves.

    Args:
      trainable_keys: Optional sequence of dot-separated path globs (supporting
        `*` wildcards) relative to this container. When provided, a parameter
        leaf is marked active iff its `optimize` flag is True AND its path
        matches at least one entry in `trainable_keys`.

    Returns:
      A copy of this container where each `Parameter` leaf has a boolean
      `value` indicating whether it should be optimized.

    Raises:
      KeyError: If any key in `trainable_keys` does not resolve on `self`.
    """
    base_mask = jax.tree.map(
        lambda node: (
            node.replace(value=bool(node.optimize))
            if _is_parameter_leaf(node)
            else node
        ),
        self,
        is_leaf=lambda node: (
            _is_parameter_leaf(node) or node is pending.PENDING
        ),
    )
    if trainable_keys is None:
      return base_mask

    all_false_mask = jax.tree.map(
        lambda node: (
            node.replace(value=False) if _is_parameter_leaf(node) else node
        ),
        self,
        is_leaf=lambda node: (
            _is_parameter_leaf(node) or node is pending.PENDING
        ),
    )
    current_mask = all_false_mask
    for key in trainable_keys:
      resolved = pytree.get_by_path(base_mask, key)
      if resolved is pending.PENDING or resolved is None:
        continue
      has_wildcard = any(
          wildcard in pytree.parse_path(key) for wildcard in pytree.WILDCARDS
      )
      if has_wildcard and isinstance(resolved, dict):
        if not resolved:
          raise KeyError(
              f"Trainable key pattern '{key}' did not match any fields on"
              f" {type(self).__name__}."
          )
        active_resolved = {
            entry_key: entry_val
            for entry_key, entry_val in resolved.items()
            if entry_val is not pending.PENDING
        }
        if not active_resolved:
          continue
        current_mask = pytree.replace_by_path(current_mask, active_resolved)
      else:
        current_mask = pytree.replace_by_path(current_mask, key, resolved)
    return current_mask

  def update(
      self,
      *,
      mask: jt.Bool[jt.ArrayLike, "P F U"] | None = None,
      **new_values: jt.Float[jt.ArrayLike, "P F U *B"],
  ) -> Self:
    """Updates named `Parameter` fields on this container.

    Args:
      mask: Optional boolean validity mask of shape (P, F, U) for weighted
        reduction over shared axes.
      **new_values: Mapping from field name to new `(P, F, U, *B)` array value.

    Returns:
      Updated container instance.

    Raises:
      AttributeError: If a field name does not exist on `self`.
      TypeError: If a targeted attribute is not a `Parameter` instance.
    """
    updates: dict[str, object] = {}
    for field_name, new_val in new_values.items():
      if not hasattr(self, field_name):
        raise AttributeError(
            f"{type(self).__name__} has no attribute '{field_name}'."
        )
      current_attr = getattr(self, field_name)
      if not _is_parameter_leaf(current_attr):
        raise TypeError(
            f"Attribute '{field_name}' on {type(self).__name__} must be a"
            f" Parameter to use update(), got {type(current_attr).__name__}."
        )
      updates[field_name] = current_attr.update(new_val, mask=mask)
    return self.replace(**updates)

  def to_dict(self) -> dict[str, pytree.PyTreeNode]:
    """Returns a dict mapping field names to parameters, skipping PENDING."""
    result: dict[str, pytree.PyTreeNode] = {}
    for field_info in dataclasses.fields(self):
      field_val = getattr(self, field_info.name)
      if field_val is pending.PENDING or field_val is None:
        continue
      if isinstance(field_val, (ParameterContainer, pytree.PyTreeNode)):
        result[field_info.name] = field_val
    return result

  def validate(self) -> None:
    """Validates all `Parameter` and nested `ParameterContainer` fields."""
    for field_info in dataclasses.fields(self):
      field_val = getattr(self, field_info.name)
      if field_val is pending.PENDING or field_val is None:
        continue
      if isinstance(field_val, ParameterContainer):
        field_val.validate()
      elif _is_parameter_leaf(field_val):
        field_val.validate()


def _is_parameter_leaf(node: object) -> bool:
  """Returns True if `node` is a `Parameter` leaf instance."""
  return isinstance(node, Parameter)


def _apply_trainable_mask_for_axes(
    key: slicing.IndexKey,
    sliced_value: jt.Shaped[jt.Array, "..."],
    batch_axes: tuple[int, ...],
    semantic_rank: int,
) -> jt.Shaped[jt.Array, "..."]:
  """Applies `jax.lax.stop_gradient` to `sliced_value` using `batch_axes`."""
  if (
      not isinstance(key, slicing.SampledIndicesProtocol)
      or key.trainable_mask is None
  ):
    return sliced_value

  train_mask = key.trainable_mask
  non_batch_axes = tuple(axis for axis in (0, 1, 2) if axis not in batch_axes)
  if non_batch_axes:
    train_mask = jnp.any(train_mask, axis=non_batch_axes)

  for value_axis in range(len(batch_axes)):
    if sliced_value.shape[value_axis] == 1 and train_mask.shape[value_axis] > 1:
      train_mask = jnp.any(train_mask, axis=value_axis, keepdims=True)

  batch_ndim = sliced_value.ndim - semantic_rank
  if batch_ndim == 1 and not batch_axes:
    train_mask = train_mask[jnp.newaxis]

  for _ in range(semantic_rank):
    train_mask = train_mask[..., jnp.newaxis]

  return jnp.where(
      train_mask, sliced_value, jax.lax.stop_gradient(sliced_value)
  )
