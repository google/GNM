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

"""Base processor interface and typed container routing helpers."""

import abc
from typing import Final, cast

from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import routing

_RESERVED_PROCESSOR_NAMES: Final[frozenset[str]] = frozenset(
    ("processors", "name")
)
_CONTAINER_ROOTS: Final[frozenset[str]] = frozenset(
    ("collection", "parameters")
)


def resolve_container_read(
    collection: collection_module.Collection,
    parameters: param_module.FittingParameters,
    target_key: routing.Key[object] | str,
) -> object:
  """Reads `target_key` from `collection` or `parameters`."""
  key_str = str(target_key)
  if key_str == "collection":
    return collection
  if key_str == "parameters":
    return parameters
  root, subpath = routing.require_absolute_path(
      key_str, allowed_roots=_CONTAINER_ROOTS
  )
  target_container = collection if root == "collection" else parameters
  return pytree.get_by_path(target_container, subpath)


def apply_container_write(
    collection: collection_module.Collection,
    parameters: param_module.FittingParameters,
    target_key: routing.Key[object] | str,
    value: object,
) -> tuple[collection_module.Collection, param_module.FittingParameters]:
  """Immutably writes `value` at `target_key` on `collection`/`parameters`."""
  key_str = str(target_key)
  if key_str == "collection":
    return cast(collection_module.Collection, value), parameters
  if key_str == "parameters":
    return collection, cast(param_module.FittingParameters, value)
  root, subpath = routing.require_absolute_path(
      key_str, allowed_roots=_CONTAINER_ROOTS
  )
  if root == "collection":
    new_collection = cast(
        collection_module.Collection,
        pytree.replace_by_path(collection, subpath, value),
    )
    return new_collection, parameters
  new_parameters = cast(
      param_module.FittingParameters,
      pytree.replace_by_path(parameters, subpath, value),
  )
  return collection, new_parameters


@pytree.pytree_dataclass
class Processor(routing.RoutedDataclass, abc.ABC):
  """Base class for all fitting pipeline processors.

  Subclasses are frozen, keyword-only dataclasses registered as JAX PyTrees
  via `routing.RoutedDataclass`. Subclasses declare routing dependencies as
  `routing.Key` fields (typically via `routing.key(...)`) and expose them via
  `routing_keys`, `input_keys`, `output_keys`, `input_output_keys`,
  `read_keys`, and `write_keys`.

  Attributes:
    name: Processor identifier used for path-based lookup and overrides in
      `ProcessorPipeline`. Defaults to `type(self).__name__` when omitted or
      empty.
  """

  name: str = pytree.field(default="", pytree_node=False)

  @abc.abstractmethod
  def process(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters,
  ) -> tuple[collection_module.Collection, param_module.FittingParameters]:
    """Transforms `(collection, parameters)` functionally."""

  def read_from(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters,
      target_key: routing.Key[object] | str,
  ) -> object:
    """Reads `target_key` from `collection` or `parameters`."""
    return resolve_container_read(
        collection=collection,
        parameters=parameters,
        target_key=target_key,
    )

  def write_to(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters,
      target_key: routing.Key[object] | str,
      value: object,
  ) -> tuple[collection_module.Collection, param_module.FittingParameters]:
    """Writes `value` to `target_key` on `collection` or `parameters`."""
    return apply_container_write(
        collection=collection,
        parameters=parameters,
        target_key=target_key,
        value=value,
    )

  def _initialize_routing_keys(self) -> None:
    """Initializes and validates `name`, and binds processor routing keys.

    Raises:
      ValueError: If `self.name` contains `'.'` or shadows a
        `ProcessorPipeline` field name (`'processors'` or `'name'`).
    """
    if not self.name:
      object.__setattr__(self, "name", type(self).__name__)
    if "." in self.name:
      raise ValueError(f"Processor name {self.name!r} must not contain '.'.")
    if self.name in _RESERVED_PROCESSOR_NAMES:
      raise ValueError(
          f"Processor name {self.name!r} is reserved and cannot shadow"
          " ProcessorPipeline field names."
      )
    super()._initialize_routing_keys()
