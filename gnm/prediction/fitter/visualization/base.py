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

"""Base interface and shared canvas validation for GNM visualizers."""

import abc
from typing import TypeAlias, TypeVar, overload

from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import forward as forward_module
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import routing
import jaxtyping as jt
import numpy as np

_T = TypeVar("_T")
_DefaultT = TypeVar("_DefaultT")
CanvasArray: TypeAlias = jt.UInt8[np.ndarray, "P_canvas F U H W 3"]
RgbColor: TypeAlias = tuple[int, int, int]


def validate_canvas(
    canvas: jt.UInt8[np.ndarray, "..."],
    collection: collection_module.Collection,
) -> CanvasArray:
  """Validates 6D uint8 `(P_canvas, F, U, H, W, 3)` canvas and returns a copy.

  Args:
    canvas: Candidate uint8 RGB canvas array to validate.
    collection: Observation collection defining `(P, F, U)` dimensions.

  Returns:
    Validated copy of `canvas` with shape `(P_canvas, F, U, H, W, 3)`.

  Raises:
    ValueError: If `canvas` rank, dtype, channel count, or `(P_canvas, F, U)`
      dimensions are incompatible with `collection`.
  """
  canvas_array = np.asarray(canvas)
  if canvas_array.ndim != 6 or canvas_array.shape[-1] != 3:
    raise ValueError(
        "Expected 6D RGB canvas of shape (P_canvas, F, U, H, W, 3), got"
        f" shape {canvas_array.shape}."
    )
  if canvas_array.dtype != np.uint8:
    raise ValueError(f"Expected canvas dtype uint8, got {canvas_array.dtype}.")
  canvas_people = int(canvas_array.shape[0])
  if canvas_people not in (1, collection.num_people):
    raise ValueError(
        f"Canvas leading person dimension {canvas_people} must be 1 or"
        f" collection.num_people ({collection.num_people})."
    )
  canvas_frames = int(canvas_array.shape[1])
  if canvas_frames != collection.num_frames:
    raise ValueError(
        f"Canvas frame dimension {canvas_frames} must equal"
        f" collection.num_frames ({collection.num_frames})."
    )
  canvas_views = int(canvas_array.shape[2])
  if canvas_views != collection.num_views:
    raise ValueError(
        f"Canvas view dimension {canvas_views} must equal"
        f" collection.num_views ({collection.num_views})."
    )
  return canvas_array.copy()


def validate_key_root(
    key: routing.Key[object] | str,
    expected_root: str,
) -> str:
  """Validates that `key` has `expected_root` and a non-empty `subpath`.

  Args:
    key: Routing key or path string to validate.
    expected_root: Expected root namespace ('collection' or 'parameters').

  Returns:
    The non-empty subpath string without root prefix.

  Raises:
    ValueError: If root does not match expected_root or subpath is empty.
  """
  prefix = f"{expected_root}."
  key_str = str(key)
  if not key_str.startswith(prefix) or len(key_str) <= len(prefix):
    raise ValueError(
        f"Expected routing key with root {expected_root!r} and non-empty"
        f" subpath, got {key_str!r}."
    )
  return key_str[len(prefix) :]


def validate_positive_size(size: tuple[int, int], name: str) -> None:
  """Validates that a 2D `(width, height)` size has positive dimensions.

  Args:
    size: Two-element `(width, height)` tuple to validate.
    name: Parameter name used in the error message.

  Raises:
    ValueError: If either dimension is non-positive.
  """
  if size[0] <= 0 or size[1] <= 0:
    raise ValueError(
        f"Expected {name} dimensions to be positive, got {size!r}."
    )


def validate_min_value(
    value: int | float,
    min_value: int | float,
    name: str,
    *,
    inclusive: bool = True,
) -> None:
  """Validates that `value` satisfies a minimum bound.

  Args:
    value: Numeric value to validate.
    min_value: Minimum allowed value.
    name: Parameter name used in the error message.
    inclusive: Whether `value == min_value` is permitted.

  Raises:
    ValueError: If `value` violates the minimum bound.
  """
  invalid = value < min_value if inclusive else value <= min_value
  if invalid:
    comparator = ">=" if inclusive else ">"
    raise ValueError(f"Expected {name} {comparator} {min_value}, got {value}.")


def validate_range(
    value: float,
    min_value: float,
    max_value: float,
    name: str,
    *,
    include_min: bool = True,
    include_max: bool = True,
) -> None:
  """Validates that `value` falls within `[min_value, max_value]` (or open).

  Args:
    value: Numeric value to validate.
    min_value: Lower bound.
    max_value: Upper bound.
    name: Parameter name used in the error message.
    include_min: Whether `value == min_value` is permitted.
    include_max: Whether `value == max_value` is permitted.

  Raises:
    ValueError: If `value` falls outside the configured range.
  """
  below_min = value < min_value if include_min else value <= min_value
  above_max = value > max_value if include_max else value >= max_value
  if below_min or above_max:
    left_bracket = "[" if include_min else "("
    right_bracket = "]" if include_max else ")"
    raise ValueError(
        f"Expected {name} in {left_bracket}{min_value}, {max_value}"
        f"{right_bracket}, got {value}."
    )


@overload
def resolve_key(
    key: routing.Key[_T],
    collection: collection_module.Collection,
    parameters: param_module.FittingParameters | None = None,
    *,
    forward_output: forward_module.ForwardOutput | None = None,
) -> _T | pending.PendingType | None:
  ...


@overload
def resolve_key(
    key: routing.Key[_T],
    collection: collection_module.Collection,
    parameters: param_module.FittingParameters | None = None,
    *,
    forward_output: forward_module.ForwardOutput | None = None,
    default: _DefaultT,
) -> _T | pending.PendingType | _DefaultT:
  ...


@overload
def resolve_key(
    key: str,
    collection: collection_module.Collection,
    parameters: param_module.FittingParameters | None = None,
    *,
    forward_output: forward_module.ForwardOutput | None = None,
    default: object = None,
) -> object:
  ...


def resolve_key(
    key: routing.Key[object] | str,
    collection: collection_module.Collection,
    parameters: param_module.FittingParameters | None = None,
    *,
    forward_output: forward_module.ForwardOutput | None = None,
    default: object = None,
) -> object:
  """Resolves an absolute routing key path from context containers."""
  root, subpath = routing.require_absolute_path(str(key))
  if root == "collection":
    return pytree.get_by_path(collection, subpath, default=default)
  if root == "parameters":
    if parameters is None:
      return default
    return pytree.get_by_path(parameters, subpath, default=default)
  if forward_output is None:
    return default
  return pytree.get_by_path(forward_output, subpath, default=default)


@pytree.pytree_dataclass
class Visualizer(routing.RoutedDataclass, abc.ABC):
  """Base class for composable `(P_canvas, F, U, H, W, 3)` visualizers."""

  @abc.abstractmethod
  def visualize(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters | None = None,
      *,
      canvas: CanvasArray | None = None,
  ) -> CanvasArray:
    """Renders visual elements onto a 6D uint8 RGB `CanvasArray`."""

  def resolve_canvas(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters | None,
      canvas: CanvasArray | None,
      *,
      canvas_initializer: "Visualizer",
  ) -> CanvasArray:
    """Validates `canvas`, or initializes one via `canvas_initializer`."""
    if canvas is not None:
      return validate_canvas(canvas, collection)
    return canvas_initializer.visualize(collection, parameters, canvas=None)

  @overload
  def resolve(
      self,
      key: routing.Key[_T],
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters | None = None,
      *,
      forward_output: forward_module.ForwardOutput | None = None,
  ) -> _T | pending.PendingType | None:
    ...

  @overload
  def resolve(
      self,
      key: routing.Key[_T],
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters | None = None,
      *,
      forward_output: forward_module.ForwardOutput | None = None,
      default: _DefaultT,
  ) -> _T | pending.PendingType | _DefaultT:
    ...

  @overload
  def resolve(
      self,
      key: str,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters | None = None,
      *,
      forward_output: forward_module.ForwardOutput | None = None,
      default: object = None,
  ) -> object:
    ...

  def resolve(
      self,
      key: routing.Key[object] | str,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters | None = None,
      *,
      forward_output: forward_module.ForwardOutput | None = None,
      default: object = None,
  ) -> object:
    """Resolves an absolute routing key path against context containers."""
    return resolve_key(
        key,
        collection,
        parameters,
        forward_output=forward_output,
        default=default,
    )
