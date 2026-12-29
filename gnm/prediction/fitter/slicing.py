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

"""Rank-preserving indexing and slicing utilities for (P, F, U) containers."""

import types
from typing import Protocol, TypeAlias, cast, overload, runtime_checkable

import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np

AxisIndexKey: TypeAlias = (
    int | slice | jt.Int[jt.ArrayLike, ""] | jt.Shaped[jt.ArrayLike, "N"]
)
SingleIndexKey: TypeAlias = AxisIndexKey | types.EllipsisType


@runtime_checkable
class SampledIndicesProtocol(Protocol):
  """Structural protocol for sampled (P, F, U) index containers."""

  @property
  def persons(self) -> AxisIndexKey | None:
    ...

  @property
  def frames(self) -> AxisIndexKey | None:
    ...

  @property
  def views(self) -> AxisIndexKey | None:
    ...

  @property
  def mask(self) -> jt.Bool[jt.Array, "P F U"] | None:
    ...

  @property
  def trainable_mask(self) -> jt.Bool[jt.Array, "P F U"] | None:
    ...


IndexKey: TypeAlias = (
    SingleIndexKey | tuple[SingleIndexKey, ...] | SampledIndicesProtocol | None
)
DimensionSlice: TypeAlias = slice | jt.Shaped[jt.Array, "N"]
NormalizedSliceKey: TypeAlias = tuple[AxisIndexKey, AxisIndexKey, AxisIndexKey]


def normalize_key(key: IndexKey) -> NormalizedSliceKey:
  """Normalizes an indexing key into `(person_key, frame_key, view_key)`.

  Args:
    key: A single slice/index, tuple of up to 3 slices/indices,
      SampledIndicesProtocol instance, or None.

  Returns:
    A 3-tuple of indexing keys corresponding to (P, F, U).

  Raises:
    TypeError: If `key` is a string or a tuple containing a string.
    IndexError: If `key` has more than 3 non-Ellipsis elements or multiple
      Ellipsis objects.
  """
  if isinstance(key, str):
    raise TypeError(
        "Container indexing requires integer, slice, or array indices for"
        f" (P, F, U), got str key {key!r}."
    )
  if key is None:
    return (slice(None), slice(None), slice(None))
  if isinstance(key, SampledIndicesProtocol):
    sampled_key = from_sampled_indices(key)
    assert sampled_key is not None
    return sampled_key
  if not isinstance(key, tuple):
    if key is Ellipsis:
      return (slice(None), slice(None), slice(None))
    return (key, slice(None), slice(None))

  for item in key:
    if isinstance(item, str):
      raise TypeError(
          "Container indexing requires integer, slice, or array indices for"
          f" (P, F, U), got str element {item!r} in key {key!r}."
      )

  ellipsis_count = sum(1 for item in key if item is Ellipsis)
  if ellipsis_count > 1:
    raise IndexError("An index can only have a single ellipsis ('...').")

  if ellipsis_count == 1:
    num_non_ellipsis = len(key) - 1
    if num_non_ellipsis > 3:
      raise IndexError(
          f"Too many indices for 3D batch container: got {num_non_ellipsis}"
          " non-ellipsis indices, expected at most 3 (P, F, U)."
      )
    ellipsis_pos = next(i for i, item in enumerate(key) if item is Ellipsis)
    num_expand = 3 - num_non_ellipsis
    expanded = (
        key[:ellipsis_pos]
        + (slice(None),) * num_expand
        + key[ellipsis_pos + 1 :]
    )
    return cast(NormalizedSliceKey, (expanded[0], expanded[1], expanded[2]))

  if len(key) > 3:
    raise IndexError(
        f"Too many indices for 3D batch container: got {len(key)}, expected at"
        " most 3 (P, F, U)."
    )

  padded = key + (slice(None),) * (3 - len(key))
  return cast(NormalizedSliceKey, (padded[0], padded[1], padded[2]))


def from_sampled_indices(
    sampled_indices: SampledIndicesProtocol | None,
) -> NormalizedSliceKey | None:
  """Builds a 3-tuple of (person_key, frame_key, view_key) from sampled indices.

  Args:
    sampled_indices: Optional sampled indices object with `persons`, `frames`,
      and `views` properties.

  Returns:
    A 3-tuple `(person_key, frame_key, view_key)` where `None` axes become
    `slice(None)`, or `None` if `sampled_indices` is `None`.
  """
  if sampled_indices is None:
    return None
  persons = sampled_indices.persons
  frames = sampled_indices.frames
  views = sampled_indices.views
  person_key: AxisIndexKey = slice(None) if persons is None else persons
  frame_key: AxisIndexKey = slice(None) if frames is None else frames
  view_key: AxisIndexKey = slice(None) if views is None else views
  return (person_key, frame_key, view_key)


def to_dim_slice(index: AxisIndexKey, dim_size: int) -> DimensionSlice:
  """Converts a single-axis index to a rank-preserving slice or 1D index array.

  If `dim_size == 1`, returns `slice(None)` to preserve broadcastable singleton
  dimensions. If `index` is an integer, converts it to a length-1
  `slice(index, index + 1)` to preserve array rank.

  Args:
    index: The index key for the dimension (int, slice, or 1D array).
    dim_size: The size of the dimension being sliced.

  Returns:
    A `slice` or 1D `jax.Array` that preserves the dimension rank.

  Raises:
    TypeError: If `index` is a bool scalar or a 0D array with non-integer
      dtype.
    IndexError: If an integer index is out of bounds for `dim_size`, or if an
      array index has rank > 1.
  """
  if dim_size == 1:
    return slice(None)

  if isinstance(index, slice):
    return index

  if isinstance(index, bool):
    raise TypeError(f"Index cannot be a bool scalar, got {index!r}.")

  if isinstance(index, (int, np.integer)):
    py_index = int(index)
    if py_index < -dim_size or py_index >= dim_size:
      raise IndexError(
          f"Index {py_index} is out of bounds for axis with size {dim_size}."
      )
    stop = None if py_index == -1 else py_index + 1
    return slice(py_index, stop)

  if isinstance(index, (np.ndarray, jax.Array)) and index.ndim == 0:
    if not jnp.issubdtype(index.dtype, jnp.integer):
      raise TypeError(
          f"0D array index must have integer dtype, got {index.dtype}."
      )
    if not isinstance(index, jax.core.Tracer):
      py_index = int(index)
      if py_index < -dim_size or py_index >= dim_size:
        raise IndexError(
            f"Index {py_index} is out of bounds for axis with size {dim_size}."
        )
      stop = None if py_index == -1 else py_index + 1
      return slice(py_index, stop)
    return jnp.expand_dims(index, axis=0)

  arr = jnp.asarray(index)
  if arr.ndim != 1:
    raise IndexError(
        f"Index array must be 1D, got shape {arr.shape} with ndim {arr.ndim}."
    )
  return arr


def build_slice_tuple(
    key: IndexKey,
    shape: tuple[int, ...],
) -> tuple[DimensionSlice, ...]:
  """Builds a 3-tuple of rank-preserving slices for a (P, F, U, ...) shape.

  Args:
    key: The indexing key passed to `__getitem__`.
    shape: The full shape of the array being sliced (must have >= 3 dims).

  Returns:
    A 3-tuple of rank-preserving slice objects for the leading (P, F, U) axes.

  Raises:
    ValueError: If `len(shape) < 3`.
  """
  if len(shape) < 3:
    raise ValueError(
        "Expected array with at least 3 batch dimensions (P, F, U), got shape"
        f" {shape}."
    )
  p_key, f_key, u_key = normalize_key(key)
  return (
      to_dim_slice(p_key, shape[0]),
      to_dim_slice(f_key, shape[1]),
      to_dim_slice(u_key, shape[2]),
  )


@overload
def slice_array(
    array: jt.Shaped[jt.Array, "..."],
    key: IndexKey,
) -> jt.Shaped[jt.Array, "..."]:
  ...


@overload
def slice_array(
    array: np.ndarray,
    key: IndexKey,
) -> np.ndarray:
  ...


def slice_array(
    array: jt.Shaped[jt.Array, "..."] | np.ndarray,
    key: IndexKey,
) -> jt.Shaped[jt.Array, "..."] | np.ndarray:
  """Slices a (P, F, U, ...) array while preserving its 3D batch rank.

  Args:
    array: Array with at least 3 leading batch dimensions (P, F, U, ...).
    key: Indexing key for (P, F, U).

  Returns:
    The sliced array with the same rank as `array`.

  Raises:
    ValueError: If `array.ndim < 3`.
  """
  if array.ndim < 3:
    raise ValueError(
        "Expected array with ndim >= 3 for (P, F, U) slicing, got shape"
        f" {array.shape}."
    )
  p_slice, f_slice, u_slice = build_slice_tuple(key, array.shape)
  sliced = array
  if not isinstance(p_slice, slice) or p_slice != slice(None):
    sliced = sliced[p_slice, ...]
  if not isinstance(f_slice, slice) or f_slice != slice(None):
    sliced = sliced[:, f_slice, ...]
  if not isinstance(u_slice, slice) or u_slice != slice(None):
    sliced = sliced[:, :, u_slice, ...]
  return sliced


def apply_sampled_mask(
    key: IndexKey,
    sliced_mask: jt.Bool[jt.Array, "P F U"] | None,
    batch_shape: tuple[int, int, int],
) -> jt.Bool[jt.Array, "P F U"] | None:
  """Intersects `sliced_mask` with `key.mask` when `key` carries a sample mask.

  Args:
    key: Indexing key, optionally a `SampledIndicesProtocol` instance.
    sliced_mask: Pre-existing sliced boolean mask of shape `(P, F, U)` or None.
    batch_shape: Expected `(P, F, U)` shape for broadcasting `key.mask`.

  Returns:
    Updated boolean mask or None.
  """
  if isinstance(key, SampledIndicesProtocol) and key.mask is not None:
    sampled_mask = key.mask
    for axis_index in range(min(len(batch_shape), sampled_mask.ndim)):
      if batch_shape[axis_index] == 1 and sampled_mask.shape[axis_index] > 1:
        sampled_mask = jnp.any(sampled_mask, axis=axis_index, keepdims=True)
    sampled_mask = jnp.broadcast_to(sampled_mask, batch_shape)
    if sliced_mask is not None:
      return sliced_mask & sampled_mask
    return sampled_mask
  return sliced_mask


def apply_trainable_mask(
    key: IndexKey,
    sliced_value: jt.Shaped[jt.Array, "..."],
    semantic_rank: int,
) -> jt.Shaped[jt.Array, "..."]:
  """Applies `jax.lax.stop_gradient` where `key.trainable_mask` is False.

  Args:
    key: Indexing key, optionally a `SampledIndicesProtocol` instance.
    sliced_value: Sliced parameter or observation array.
    semantic_rank: Number of trailing non-batch semantic dimensions.

  Returns:
    Array with gradients stopped for elements masked out by
    `key.trainable_mask`.

  Raises:
    ValueError: If `semantic_rank < 0` or `sliced_value.ndim < semantic_rank`.
  """
  if semantic_rank < 0:
    raise ValueError(
        f"semantic_rank must be non-negative, got {semantic_rank}."
    )
  if sliced_value.ndim < semantic_rank:
    raise ValueError(
        f"sliced_value.ndim ({sliced_value.ndim}) must be >= semantic_rank"
        f" ({semantic_rank})."
    )
  if not isinstance(key, SampledIndicesProtocol) or key.trainable_mask is None:
    return sliced_value

  train_mask = key.trainable_mask
  batch_ndim = sliced_value.ndim - semantic_rank
  if batch_ndim < train_mask.ndim:
    trailing_batch_axes = tuple(range(batch_ndim, train_mask.ndim))
    train_mask = jnp.any(train_mask, axis=trailing_batch_axes)

  for axis_index in range(min(batch_ndim, train_mask.ndim)):
    if sliced_value.shape[axis_index] == 1 and train_mask.shape[axis_index] > 1:
      train_mask = jnp.any(train_mask, axis=axis_index, keepdims=True)

  for _ in range(semantic_rank):
    train_mask = train_mask[..., jnp.newaxis]

  return jnp.where(
      train_mask, sliced_value, jax.lax.stop_gradient(sliced_value)
  )
