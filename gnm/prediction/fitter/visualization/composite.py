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

"""Composite visualizers for overlaying and concatenating Visualizer outputs."""

from collections.abc import Mapping, Sequence
import enum
from typing import Self, cast

from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.visualization import base
import immutabledict
import numpy as np


class ConcatDirection(enum.StrEnum):
  """Spatial direction for visualizer canvas concatenation."""

  HORIZONTAL = "horizontal"
  VERTICAL = "vertical"


@pytree.pytree_dataclass
class OverlayVisualizer(base.Visualizer):
  """Chains a sequence of `Visualizer` modules onto a shared RGB canvas.

  Each child visualizer receives the output canvas of the preceding visualizer.
  The leading person dimension `(1 or P)` of the canvas is preserved throughout
  the chain.

  Attributes:
    visualizers: Ordered sequence of child Visualizer modules.
  """

  visualizers: tuple[base.Visualizer, ...] = pytree.field(pytree_node=False)

  def __post_init__(self) -> None:
    """Coerces `visualizers` to tuple and validates non-empty.

    Raises:
      ValueError: If `visualizers` is empty.
    """
    object.__setattr__(self, "visualizers", tuple(self.visualizers))
    if not self.visualizers:
      raise ValueError("OverlayVisualizer requires at least one visualizer.")

  def visualize(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters | None = None,
      *,
      canvas: base.CanvasArray | None = None,
  ) -> base.CanvasArray:
    """Sequentially overlays all child visualizers onto a shared RGB canvas.

    Args:
      collection: Observation Collection to visualize.
      parameters: Optional FittingParameters.
      canvas: Optional initial canvas passed to the first child visualizer.

    Returns:
      Final overlaid uint8 canvas of shape `(P_canvas, F, U, H, W, 3)`.
    """
    current_canvas = canvas
    for visualizer in self.visualizers:
      current_canvas = visualizer.visualize(
          collection, parameters, canvas=current_canvas
      )
    return cast(base.CanvasArray, current_canvas)


@pytree.pytree_dataclass
class ConcatVisualizer(base.Visualizer):
  """Concatenates outputs of multiple Visualizer modules along spatial axes.

  Attributes:
    visualizers: Ordered sequence of child Visualizer modules evaluated
      independently.
    direction: Spatial concatenation direction (horizontal across width or
      vertical across height).
  """

  visualizers: tuple[base.Visualizer, ...] = pytree.field(pytree_node=False)
  direction: ConcatDirection = pytree.field(
      default=ConcatDirection.HORIZONTAL, pytree_node=False
  )

  def __post_init__(self) -> None:
    """Coerces `visualizers` to tuple and validates non-empty.

    Raises:
      ValueError: If `visualizers` is empty.
    """
    object.__setattr__(self, "visualizers", tuple(self.visualizers))
    if not self.visualizers:
      raise ValueError("ConcatVisualizer requires at least one visualizer.")

  def visualize(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters | None = None,
      *,
      canvas: base.CanvasArray | None = None,
  ) -> base.CanvasArray:
    """Evaluates child visualizers independently and concatenates them.

    Args:
      collection: Observation Collection to visualize.
      parameters: Optional FittingParameters.
      canvas: Optional initial canvas forwarded to each child visualizer.

    Returns:
      Concatenated uint8 visualization array.

    Raises:
      ValueError: If child outputs do not have identical dimensions on all axes
        other than the concatenation axis.
    """
    renders = [
        visualizer.visualize(collection, parameters, canvas=canvas)
        for visualizer in self.visualizers
    ]
    axis = 4 if self.direction == ConcatDirection.HORIZONTAL else 3
    _validate_concat_shapes(renders, axis=axis)
    return np.concatenate(renders, axis=axis)


@pytree.pytree_dataclass
class MultiVisualizer(routing.RoutedDataclass):
  """Evaluates a mapping of named Visualizer branches independently.

  Attributes:
    visualizers: Mapping from branch name to Visualizer module.
  """

  visualizers: immutabledict.immutabledict[str, base.Visualizer] = pytree.field(
      pytree_node=False
  )

  @classmethod
  def create(cls, visualizers: Mapping[str, base.Visualizer]) -> Self:
    """Creates a MultiVisualizer from a mapping of named visualizers.

    Args:
      visualizers: Mapping from branch name to Visualizer module.

    Returns:
      A MultiVisualizer instance.

    Raises:
      ValueError: If visualizers is empty.
    """
    frozen_visualizers = immutabledict.immutabledict(visualizers)
    if not frozen_visualizers:
      raise ValueError("MultiVisualizer requires at least one visualizer.")
    return cls(visualizers=frozen_visualizers)

  def visualize(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters | None = None,
      *,
      canvas: base.CanvasArray | None = None,
  ) -> dict[str, base.CanvasArray]:
    """Evaluates each named Visualizer branch on collection and parameters.

    Args:
      collection: Observation Collection to visualize.
      parameters: Optional FittingParameters.
      canvas: Optional initial canvas forwarded to each child visualizer.

    Returns:
      Dictionary mapping each branch name to its rendered CanvasArray.
    """
    return {
        name: visualizer.visualize(collection, parameters, canvas=canvas)
        for name, visualizer in self.visualizers.items()
    }


def _validate_concat_shapes(
    renders: Sequence[base.CanvasArray],
    *,
    axis: int,
) -> None:
  """Validates that all renders share identical non-concatenated dimensions."""
  reference_shape = renders[0].shape
  concat_axis = axis if axis >= 0 else len(reference_shape) + axis
  for index, render in enumerate(renders[1:], start=1):
    render_shape = render.shape
    if (
        render_shape[:concat_axis] != reference_shape[:concat_axis]
        or render_shape[concat_axis + 1 :] != reference_shape[concat_axis + 1 :]
    ):
      raise ValueError(
          f"ConcatVisualizer child at index {index} has shape {render_shape},"
          f" which is incompatible with child 0 shape {reference_shape} along"
          f" axis {axis} (all dimensions except axis {concat_axis} must match)."
      )
