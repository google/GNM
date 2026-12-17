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

"""Base classes and context definitions for modular fitting losses."""

import abc
from collections.abc import Mapping
from typing import Self, TypeAlias

from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.losses import context as context_module
import jaxtyping as jt

FittingContext: TypeAlias = context_module.FittingContext


@pytree.pytree_dataclass
class LossTerm(routing.RoutedDataclass, abc.ABC):
  """Abstract base class for all modular loss terms.

  Attributes:
    weight: Loss scaling weight multiplier.
    name: Human-readable diagnostic name for metrics tracking.
    weight_name: Name of the weight key for group overrides. Defaults to name.
  """

  weight: float = 1.0
  name: str = pytree.field(default="loss_term", pytree_node=False)
  weight_name: str | None = pytree.field(default=None, pytree_node=False)

  def __post_init__(self) -> None:
    super().__post_init__()
    if self.weight_name is None:
      object.__setattr__(self, "weight_name", self.name)

  @abc.abstractmethod
  def __call__(self, **kwargs: object) -> jt.Float[jt.Array, ""]:
    """Evaluates the weighted scalar loss on resolved keyword inputs."""
    raise NotImplementedError("Subclasses must implement __call__.")

  def with_overrides(
      self,
      overrides: Mapping[str, object] | float | int | None = None,
      /,
      **kw_overrides: object,
  ) -> Self:
    """Returns a new LossTerm instance with the specified overrides applied."""
    updated = self
    if isinstance(overrides, (int, float)):
      updated = updated.replace(weight=float(overrides))
    elif overrides is not None:
      updated = pytree.replace_by_path(updated, overrides)
    if kw_overrides:
      updated = pytree.replace_by_path(updated, kw_overrides)
    return updated
