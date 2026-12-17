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

"""Optimization parameter history rendering utilities for GNM fitting."""

from collections.abc import Sequence

from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import loggers as loggers_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import slicing
from gnm.prediction.fitter.visualization import mesh as mesh_viz
from gnm.prediction.fitter.visualization import text as text_viz
from gnm.shape import gnm_numpy
import jaxtyping as jt
import numpy as np


def render_parameter_history(
    history: loggers_module.History,
    gnm_np: gnm_numpy.GNM,
    renderer: mesh_viz.GNMMeshRenderer,
    background_image: jt.UInt8[np.ndarray, "H W 3"] | None = None,
    alpha: float = 0.85,
    slice_key: slicing.IndexKey = None,
    stage_index: int | None = None,
    text_style: text_viz.TextStyle = text_viz.TextStyle(),
    default_background_color: tuple[float, float, float] = (
        0.15,
        0.15,
        0.15,
    ),
    verbose: bool = False,
) -> Sequence[jt.UInt8[np.ndarray, "H W 3"]]:
  """Renders 3D GNM mesh overlays for each optimization history step.

  Args:
    history: Optimization History container holding (step_index,
      FittingParameters) snapshots.
    gnm_np: NumPy GNM shape model used to compute 3D mesh vertices.
    renderer: Configured GNMMeshRenderer instance used for mesh evaluation and
      rendering.
    background_image: Optional background RGB image.
    alpha: Opacity factor for the rendered mesh.
    slice_key: Optional `(P, F, U)` slicing key applied to each snapshot via
      `step_parameters[slice_key]` before rendering.
    stage_index: Optional stage index to render from `stage_parameter_histories`
      instead of the combined `parameter_history`.
    text_style: Text styling configuration for the step label overlay.
    default_background_color: RGB background color tuple in [0.0, 1.0] used when
      background_image is None.
    verbose: Whether to enable progress bar during rendering.

  Returns:
    Sequence of labeled RGB images showing the rendered mesh at each
    optimization step.
  """
  if stage_index is not None:
    if stage_index < 0 or stage_index >= len(history.stage_parameter_histories):
      return []
    snapshots = history.stage_parameter_histories[stage_index]
  else:
    snapshots = history.parameter_history

  if not snapshots:
    return []

  num_steps = len(snapshots)
  gnm_step_dicts: list[dict[str, jt.Float[np.ndarray, "..."]]] = []
  camera_rotations: list[jt.Float[np.ndarray, "3"]] = []
  camera_positions: list[jt.Float[np.ndarray, "3"]] = []
  camera_focal_lengths: list[jt.Float[np.ndarray, "2"]] = []
  camera_principal_points: list[jt.Float[np.ndarray, "2"]] = []
  camera_image_sizes: list[jt.Int[np.ndarray, "2"]] = []

  for unused_step_number, step_parameters in snapshots:
    if slice_key is not None:
      step_parameters = step_parameters[slice_key]
    gnm_step_dicts.append(_extract_step_gnm_dict(step_parameters))
    step_camera = _extract_step_camera(step_parameters)
    camera_rotations.append(
        np.asarray(step_camera.rotation.value, dtype=np.float32)
    )
    camera_positions.append(
        np.asarray(step_camera.position.value, dtype=np.float32)
    )
    camera_focal_lengths.append(
        np.asarray(step_camera.focal_length.value, dtype=np.float32)
    )
    camera_principal_points.append(
        np.asarray(step_camera.principal_point.value, dtype=np.float32)
    )
    camera_image_sizes.append(
        np.asarray(step_camera.image_size.value, dtype=np.int32)
    )

  batched_gnm_dict = {
      key: np.stack([step_dict[key] for step_dict in gnm_step_dicts], axis=0)
      for key in gnm_step_dicts[0]
  }
  raw_vertices = np.asarray(gnm_np(**batched_gnm_dict), dtype=np.float32)
  batched_vertices = np.broadcast_to(
      raw_vertices.reshape(-1, *raw_vertices.shape[-2:]),
      (num_steps, *raw_vertices.shape[-2:]),
  )

  # Mitsuba sensors require square pixels (fx == fy); average focal lengths to
  # match GNMMeshVisualizer._render_observed.
  stacked_focal_lengths = np.stack(camera_focal_lengths, axis=0)
  mean_focal_length = np.mean(stacked_focal_lengths, axis=-1, keepdims=True)
  square_focal_lengths = np.broadcast_to(
      mean_focal_length, stacked_focal_lengths.shape
  ).copy()

  batched_camera = camera_module.Camera.create(
      rotation=np.stack(camera_rotations, axis=0),
      position=np.stack(camera_positions, axis=0),
      focal_length=square_focal_lengths,
      principal_point=np.stack(camera_principal_points, axis=0),
      image_size=np.stack(camera_image_sizes, axis=0),
      sharing=parameter_container.ParameterSharing.PER_FRAME,
  )

  render_output = renderer.render(
      vertices=batched_vertices,
      camera=batched_camera,
      verbose=verbose,
  )
  background = (
      default_background_color if background_image is None else background_image
  )
  rendered_batch = render_output.composite(
      background=background,
      alpha=alpha,
  )

  rendered_frames: list[jt.UInt8[np.ndarray, "H W 3"]] = []
  for (step_number, unused_step_params), frame_rgb in zip(
      snapshots, rendered_batch
  ):
    labeled_frame = text_viz.image_with_text(
        image=frame_rgb,
        text=f"Step {step_number}",
        style=text_style,
    )
    rendered_frames.append(labeled_frame)

  return rendered_frames


def _extract_step_gnm_dict(
    step_parameters: param_module.FittingParameters,
) -> dict[str, jt.Float[np.ndarray, "..."]]:
  """Extracts unbatched GNM step arrays taking index 0 on leading dims."""
  gnm_params = pending.require(
      step_parameters.gnm,
      "step_parameters.gnm",
  )
  result: dict[str, jt.Float[np.ndarray, "..."]] = {}
  for key, val in gnm_params.as_dict().items():
    arr = np.asarray(val, dtype=np.float32)
    result[key] = arr[0, 0, 0] if arr.ndim >= 4 else arr
  return result


def _extract_step_camera(
    step_parameters: param_module.FittingParameters,
) -> camera_module.Camera:
  """Extracts an unbatched Camera taking index 0 on leading batch dims."""
  cam_params = pending.require(
      step_parameters.camera,
      "step_parameters.camera",
  )

  def _squeeze_leading_dims(
      field_val: (
          jt.Shaped[jt.ArrayLike, "... 2"] | jt.Shaped[jt.ArrayLike, "... 3"]
      ),
  ) -> jt.Shaped[np.ndarray, "..."]:
    arr = np.asarray(field_val)
    while arr.ndim > 1:
      arr = arr[0]
    return arr

  return camera_module.Camera.create(
      rotation=_squeeze_leading_dims(cam_params.rotation.value),
      position=_squeeze_leading_dims(cam_params.position.value),
      focal_length=_squeeze_leading_dims(cam_params.focal_length.value),
      principal_point=_squeeze_leading_dims(cam_params.principal_point.value),
      image_size=_squeeze_leading_dims(cam_params.image_size.value),
  )
