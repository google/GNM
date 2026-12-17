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

"""Dynamic coefficient activation bar chart visualizer for Collections."""

from typing import Self

from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.visualization import base
from gnm.prediction.fitter.visualization import text as text_module
import jaxtyping as jt
import matplotlib
import numpy as np


@pytree.pytree_dataclass
class CoefficientChartVisualizer(base.Visualizer):
  """Renders dynamic bar charts of GNM parameter coefficient activations.

  Attributes:
    coefficient_key: Routing path to the coefficient Parameter.
    mask_key: Optional routing path to the collection validity mask.
    height: Inner chart height in pixels before border padding.
    limit: Symmetric activation range [-limit, +limit] mapped to chart extents.
    bar_width: Horizontal pixel width of each coefficient component bar.
    colormap: Matplotlib colormap name used to color bar magnitudes.
    show_magnitude: Whether to overlay L1 coefficient magnitude text.
  """

  coefficient_key: routing.Key[parameter_container.Parameter] = routing.key(
      "parameters.gnm.expression",
      access=routing.Access.READ,
      payload_type=parameter_container.Parameter,
  )
  mask_key: routing.Key[object] | None = routing.key(
      "collection.mask", access=routing.Access.READ, optional=True
  )
  height: int = pytree.field(default=300, pytree_node=False)
  limit: float = pytree.field(default=4.0, pytree_node=False)
  bar_width: int = pytree.field(default=2, pytree_node=False)
  colormap: str = pytree.field(default="Reds", pytree_node=False)
  show_magnitude: bool = pytree.field(default=True, pytree_node=False)

  def __post_init__(self) -> None:
    super().__post_init__()
    base.validate_min_value(self.height, 2, "height")
    base.validate_min_value(self.limit, 0.0, "limit", inclusive=False)
    base.validate_min_value(self.bar_width, 1, "bar_width")

  @classmethod
  def from_expression(
      cls,
      *,
      height: int = 300,
      limit: float = 4.0,
      bar_width: int = 2,
      colormap: str = "Reds",
      show_magnitude: bool = True,
  ) -> Self:
    """Creates a CoefficientChartVisualizer for GNM expression parameters."""
    return cls(
        coefficient_key=routing.Key(
            "parameters.gnm.expression",
            access=routing.Access.READ,
            payload_type=parameter_container.Parameter,
        ),
        height=height,
        limit=limit,
        bar_width=bar_width,
        colormap=colormap,
        show_magnitude=show_magnitude,
    )

  @classmethod
  def from_identity(
      cls,
      *,
      height: int = 300,
      limit: float = 4.0,
      bar_width: int = 2,
      colormap: str = "Blues",
      show_magnitude: bool = True,
  ) -> Self:
    """Creates a CoefficientChartVisualizer for GNM identity parameters."""
    return cls(
        coefficient_key=routing.Key(
            "parameters.gnm.identity",
            access=routing.Access.READ,
            payload_type=parameter_container.Parameter,
        ),
        height=height,
        limit=limit,
        bar_width=bar_width,
        colormap=colormap,
        show_magnitude=show_magnitude,
    )

  def visualize(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters | None = None,
      *,
      canvas: base.CanvasArray | None = None,
  ) -> base.CanvasArray:
    """Renders per-person coefficient bar charts across frames and views.

    Args:
      collection: Observation Collection defining (num_people, num_frames,
        num_views) and optional mask.
      parameters: FittingParameters containing coefficient_key.
      canvas: Must be None as CoefficientChartVisualizer allocates its canvas.

    Returns:
      Rendered uint8 RGB chart array of shape (num_people, num_frames,
      num_views, height + 2, coefficient_dim * bar_width + 18, 3).

    Raises:
      ValueError: If parameters is None, canvas is not None, or
        coefficient_dim is 0.
    """
    if canvas is not None:
      raise ValueError(
          "CoefficientChartVisualizer does not accept an input canvas."
      )
    if parameters is None:
      raise ValueError(
          "CoefficientChartVisualizer requires non-None parameters."
      )

    raw_coefficients = self.resolve(
        self.coefficient_key, collection, parameters
    )
    coefficient_param = pending.require(
        raw_coefficients,
        str(self.coefficient_key),
        parameter_container.Parameter,
    )

    batch_shape = collection.batch_shape
    num_people, num_frames, num_views = batch_shape

    broadcast_coefficients = coefficient_param.broadcast_to(
        (num_people, num_frames, 1)
    )
    coefficient_values = np.asarray(
        broadcast_coefficients.value, dtype=np.float32
    )[:, :, 0, :]
    coefficient_dim = int(coefficient_values.shape[-1])
    if coefficient_dim == 0:
      raise ValueError(
          "CoefficientChartVisualizer requires coefficient_dim > 0, got 0."
      )

    if self.mask_key is not None:
      raw_mask = self.resolve(self.mask_key, collection, parameters)
    else:
      raw_mask = None

    if raw_mask is not None and raw_mask is not pending.PENDING:
      collection_mask = np.broadcast_to(
          np.asarray(raw_mask, dtype=bool), batch_shape
      )
    else:
      collection_mask = np.ones(batch_shape, dtype=bool)

    person_frame_masks = np.any(collection_mask, axis=-1)
    label_prefix = str(self.coefficient_key).rsplit(".", maxsplit=1)[-1]

    person_renders: list[jt.UInt8[np.ndarray, "F H W 3"]] = []
    for person_index in range(num_people):
      person_chart = _render_person_coefficient_chart(
          coefficients=coefficient_values[person_index],
          valid_mask=person_frame_masks[person_index],
          height=self.height,
          limit=self.limit,
          bar_width=self.bar_width,
          colormap=self.colormap,
          show_magnitude=self.show_magnitude,
          label_prefix=label_prefix,
      )
      person_renders.append(person_chart)

    people_charts = np.stack(person_renders, axis=0)
    chart_height = int(people_charts.shape[2])
    chart_width = int(people_charts.shape[3])
    broadcast_charts = np.broadcast_to(
        people_charts[:, :, np.newaxis, :, :, :],
        (num_people, num_frames, num_views, chart_height, chart_width, 3),
    )
    return broadcast_charts.copy()


def _render_coefficient_chart(
    coefficients: jt.Float[np.ndarray, "D"],
    height: int,
    limit: float = 2.0,
    colormap: str = "plasma",
) -> jt.UInt8[np.ndarray, "H W 3"]:
  """Renders a 1D coefficient vector into a 2D bar chart image."""
  half_height = height // 2
  scale = half_height / limit
  coefficient_dim = int(coefficients.shape[0])

  background = np.full((height, coefficient_dim, 3), 255, dtype=np.uint8)
  for step_index in range(-int(limit), int(limit) + 1):
    grid_y = int(round(half_height + step_index * scale))
    if 0 <= grid_y < height:
      background[grid_y, ::2] = 220

  chart = background.copy()
  cmap = matplotlib.colormaps[colormap]
  normalized_magnitudes = np.clip(np.abs(coefficients) / limit, 0.0, 1.0)
  bar_colors = np.asarray(
      cmap(normalized_magnitudes, bytes=True), dtype=np.uint8
  )[:, :3]

  y1s = np.clip(coefficients * scale + half_height, 0.0, float(height))
  y_bounds = np.vstack([np.full(coefficient_dim, half_height), y1s]).T
  y_bounds = np.sort(np.rint(y_bounds).astype(np.int32), axis=1)
  for dim_index, (y0, y1) in enumerate(y_bounds):
    chart[y0:y1, dim_index] = bar_colors[dim_index]

  return chart


def _render_person_coefficient_chart(
    *,
    coefficients: jt.Float[np.ndarray, "F D"],
    valid_mask: jt.Bool[np.ndarray, "F"],
    height: int,
    limit: float,
    bar_width: int,
    colormap: str,
    show_magnitude: bool,
    label_prefix: str,
) -> jt.UInt8[np.ndarray, "F H W 3"]:
  """Renders animated coefficient activation charts for a single person."""
  coefficient_dim = int(coefficients.shape[1])
  blank_coefficients = np.zeros(coefficient_dim, dtype=np.float32)
  blank_chart = _render_coefficient_chart(
      coefficients=blank_coefficients,
      height=height,
      limit=limit,
      colormap=colormap,
  )

  frames: list[jt.UInt8[np.ndarray, "H W 3"]] = []
  for frame_index, frame_coefficients in enumerate(coefficients):
    if valid_mask[frame_index]:
      chart = _render_coefficient_chart(
          coefficients=frame_coefficients,
          height=height,
          limit=limit,
          colormap=colormap,
      )
    else:
      chart = blank_chart.copy()
    frames.append(chart)

  animation = np.repeat(np.stack(frames, axis=0), bar_width, axis=2)
  animation = np.pad(
      animation,
      ((0, 0), (0, 0), (8, 8), (0, 0)),
      mode="constant",
      constant_values=255,
  )
  animation = np.pad(
      animation,
      ((0, 0), (1, 1), (1, 1), (0, 0)),
      mode="constant",
      constant_values=200,
  )

  if show_magnitude:
    style = text_module.TextStyle(
        font_scale=1.0,
        thickness=1,
        color=(128, 128, 128),
        outline_thickness=0,
        location=(4, 0),
    )
    for frame_index, frame_coefficients in enumerate(coefficients):
      if valid_mask[frame_index]:
        animation[frame_index] = text_module.image_with_text(
            image=animation[frame_index],
            text=(
                f"{label_prefix} magnitude ="
                f" {np.abs(frame_coefficients).sum():.2f}"
            ),
            style=style,
            copy=False,
        )

  return animation
