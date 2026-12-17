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

"""Base PyTree container for (Person, Frame, View) batched observation data."""

import dataclasses
from typing import Self

from gnm.prediction.fitter import pending
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import slicing
import jax
import jax.numpy as jnp
import numpy as np


@pytree.pytree_dataclass
class DataContainer(pytree.PyTreeNode):
  """Base PyTree container for (Person, Frame, View) batched observation data.

  Fields declared with `pytree.field(batched=True)` (the default) are validated
  to have at least 3 leading `(P, F, U)` batch dimensions that are mutually
  broadcast-compatible across the container, and are sliced in a rank-preserving
  manner via `__getitem__`. Fields declared with `batched=False` or
  `pytree_node=False` (as well as `None` or `PENDING` values) are preserved
  unchanged during slicing and skipped during batch shape validation.
  """

  def __getitem__(self, key: slicing.IndexKey) -> Self:
    """Slices along (Person, Frame, View) while preserving rank."""
    normalized_key = slicing.normalize_key(key)
    return self._slice(normalized_key)

  def validate(self) -> None:
    """Validates batched fields have >= 3 dims and broadcastable shapes.

    All batched fields must have broadcastable (P, F, U) leading shapes.

    Raises:
      ValueError: If any batched array field has `ndim < 3` or incompatible
        `(P, F, U)` leading dimensions.
    """
    self._collect_batch_shapes()

  def _slice(self, slices: slicing.NormalizedSliceKey) -> Self:
    """Applies normalized (P, F, U) slices across all batched fields."""
    updates: dict[str, object] = {}
    for field_info in dataclasses.fields(self):
      if not field_info.init or not _is_batched_field(field_info):
        continue
      field_value = getattr(self, field_info.name)
      if field_value is None or field_value is pending.PENDING:
        continue
      if isinstance(field_value, DataContainer):
        updates[field_info.name] = field_value._slice(slices)  # pylint: disable=protected-access
      else:
        updates[field_info.name] = jax.tree.map(
            lambda leaf: _slice_leaf(leaf, slices),
            field_value,
            is_leaf=lambda node: (
                node is pending.PENDING or isinstance(node, DataContainer)
            ),
        )
    return self.replace(**updates)

  def _collect_batch_shapes(self) -> list[tuple[int, int, int]]:
    """Recursively validates batched fields and returns `(P, F, U)` shapes."""
    batch_shapes: list[tuple[int, int, int]] = []
    for field_info in dataclasses.fields(self):
      if not _is_batched_field(field_info):
        continue
      field_value = getattr(self, field_info.name)
      if field_value is None or field_value is pending.PENDING:
        continue
      if isinstance(field_value, DataContainer):
        batch_shapes.extend(field_value._collect_batch_shapes())  # pylint: disable=protected-access
        continue
      for leaf in jax.tree.leaves(
          field_value,
          is_leaf=lambda node: (
              isinstance(node, DataContainer) or node is pending.PENDING
          ),
      ):
        if leaf is None or leaf is pending.PENDING:
          continue
        if isinstance(leaf, DataContainer):
          batch_shapes.extend(leaf._collect_batch_shapes())  # pylint: disable=protected-access
          continue
        if isinstance(leaf, (np.ndarray, jax.Array)):
          if leaf.ndim < 3:
            raise ValueError(
                f"Batched field '{field_info.name}' in"
                f" {type(self).__name__} must have at least 3 dimensions"
                f" (P, F, U, ...), got shape {leaf.shape} with ndim"
                f" {leaf.ndim}."
            )
          batch_shapes.append(
              (int(leaf.shape[0]), int(leaf.shape[1]), int(leaf.shape[2]))
          )

    if len(batch_shapes) > 1:
      try:
        jnp.broadcast_shapes(*batch_shapes)
      except ValueError as err:
        raise ValueError(
            f"Incompatible (P, F, U) batch shapes in {type(self).__name__}:"
            f" {batch_shapes}."
        ) from err
    return batch_shapes


def _is_batched_field(field_info: dataclasses.Field[object]) -> bool:
  """Returns True if `field_info` represents a batched PyTree data field."""
  if not field_info.metadata.get("pytree_node", True):
    return False
  return bool(field_info.metadata.get("batched", True))


def _slice_leaf(
    leaf: object,
    slices: slicing.NormalizedSliceKey,
) -> object:
  """Slices a single PyTree leaf within a batched `DataContainer` field."""
  if leaf is None or leaf is pending.PENDING:
    return leaf
  if isinstance(leaf, DataContainer):
    return leaf._slice(slices)  # pylint: disable=protected-access
  if isinstance(leaf, (np.ndarray, jax.Array)):
    return slicing.slice_array(leaf, slices)
  return leaf
