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

"""Sequential pipeline executing a sequence of GNM fitting processors."""

from collections.abc import Iterable, Iterator, Mapping, Sequence
import dataclasses
from typing import Self, overload

from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter.processors import base as base_module


@pytree.pytree_dataclass
class ProcessorPipeline(base_module.Processor):
  """Sequential pipeline of observation and parameter processors.

  Attributes:
    processors: Ordered sequence of processor instances executed sequentially,
      normalized to an immutable tuple upon initialization.
  """

  processors: Sequence[base_module.Processor] = ()

  def __post_init__(self) -> None:
    super().__post_init__()
    object.__setattr__(self, "processors", tuple(self.processors))

  @property
  def flat_processors(self) -> Sequence[base_module.Processor]:
    """Recursively flattens nested pipelines into leaf processors."""
    flattened: list[base_module.Processor] = []
    for processor in self.processors:
      if isinstance(processor, ProcessorPipeline):
        flattened.extend(processor.flat_processors)
      else:
        flattened.append(processor)
    return tuple(flattened)

  def process(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters,
  ) -> tuple[collection_module.Collection, param_module.FittingParameters]:
    """Sequentially executes each processor in the pipeline."""
    for processor in self.processors:
      collection, parameters = processor.process(collection, parameters)
    return collection, parameters

  def __len__(self) -> int:
    """Returns the number of processors in the pipeline."""
    return len(self.processors)

  def __iter__(self) -> Iterator[base_module.Processor]:
    """Returns an iterator over the processors in the pipeline."""
    return iter(self.processors)

  @overload
  def __getitem__(self, index: int | str) -> base_module.Processor:
    pass

  @overload
  def __getitem__(self, index: slice) -> Self:
    pass

  def __getitem__(
      self, index: int | slice | str
  ) -> base_module.Processor | Self:
    """Returns the processor at `index` (or name) or a sliced pipeline."""
    if isinstance(index, slice):
      return self.replace(processors=self.processors[index])
    if isinstance(index, str):
      resolved = self.get_by_path(index)
      if not isinstance(resolved, base_module.Processor):
        raise KeyError(
            f"Path {index!r} resolved to {type(resolved).__name__}, expected"
            " a Processor."
        )
      return resolved
    return self.processors[index]

  def append(self, processor: base_module.Processor) -> Self:
    """Returns a new pipeline with the processor appended."""
    return self.replace(processors=(*self.processors, processor))

  def extend(self, processors: Iterable[base_module.Processor]) -> Self:
    """Returns a new pipeline extended with the given processors."""
    return self.replace(processors=(*self.processors, *processors))

  def get_by_path(
      self,
      path: pytree.PathInput,
      default: object = ...,
  ) -> object:
    """Extracts a value by path or processor name from this pipeline."""
    try:
      resolved_path = self._resolve_processor_path(path)
    except KeyError:
      if default is not ...:
        return default
      raise
    if default is not ...:
      return super().get_by_path(resolved_path, default=default)
    return super().get_by_path(resolved_path)

  def replace_by_path(
      self,
      path_or_overrides: Mapping[str, object] | pytree.PathInput | None = None,
      value: object = ...,
      *,
      path: pytree.PathInput | None = None,
  ) -> Self:
    """Returns a new pipeline with the field at `path` replaced."""
    if path is not None:
      if path_or_overrides is not None:
        raise ValueError(
            "Specify either `path_or_overrides` or keyword `path`, not both."
        )
      resolved_path = self._resolve_processor_path(path)
      return super().replace_by_path(path=resolved_path, value=value)
    if path_or_overrides is None:
      raise ValueError(
          "Either `path_or_overrides` or keyword `path` must be provided."
      )
    if isinstance(path_or_overrides, Mapping):
      if value is not ...:
        raise ValueError(
            "value must not be provided when path_or_overrides is a mapping."
        )
      resolved_overrides: dict[str, object] = {
          ".".join(str(p) for p in self._resolve_processor_path(k)): v
          for k, v in path_or_overrides.items()
      }
      return super().replace_by_path(resolved_overrides)
    resolved_path = self._resolve_processor_path(path_or_overrides)
    return super().replace_by_path(resolved_path, value)

  def with_overrides(
      self,
      overrides: Mapping[str, object] | None = None,
      /,
      **kw_overrides: object,
  ) -> Self:
    """Returns a new pipeline with processor-name or path overrides applied."""
    updated = self
    if overrides is not None:
      updated = updated.replace_by_path(overrides)
    if kw_overrides:
      updated = updated.replace_by_path(kw_overrides)
    return updated

  def _resolve_processor_path(
      self,
      path: pytree.PathInput,
  ) -> tuple[str | int, ...]:
    """Rewrites a leading processor name into `('processors', i, ...)`."""
    parts = pytree.parse_path(path)
    if not parts:
      return parts
    head, *tail = parts
    if (
        not isinstance(head, str)
        or head in pytree.WILDCARDS
        or any(
            field_info.name == head
            for field_info in dataclasses.fields(type(self))
        )
    ):
      return parts
    matched_paths = _find_processor_paths(self, head)
    if not matched_paths:
      raise KeyError(
          f"Processor name {head!r} not found on {type(self).__name__}."
      )
    if len(matched_paths) > 1:
      raise KeyError(
          f"Ambiguous processor name {head!r} matched {len(matched_paths)}"
          f" processors on {type(self).__name__}."
      )
    return (*matched_paths[0], *tail)


def _find_processor_paths(
    pipeline: ProcessorPipeline,
    processor_name: str,
) -> list[tuple[str | int, ...]]:
  """Finds `('processors', i, ...)` paths matching `processor_name`."""
  matched_paths: list[tuple[str | int, ...]] = []
  for i, processor in enumerate(pipeline.processors):
    prefix: tuple[str | int, ...] = ("processors", i)
    if processor.name == processor_name:
      matched_paths.append(prefix)
    if isinstance(processor, ProcessorPipeline):
      for sub_path in _find_processor_paths(processor, processor_name):
        matched_paths.append((*prefix, *sub_path))
  return matched_paths
