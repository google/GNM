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

"""Visualization and display utilities for GNM fitting pipelines."""

import dataclasses
import pprint
from typing import TypeAlias

import einops
from gnm.prediction.fitter import forward as forward_module
from gnm.prediction.fitter import loggers
from gnm.prediction.fitter.visualization import base as base_viz
from gnm.prediction.fitter.visualization import bounding_box as bbox_viz
from gnm.prediction.fitter.visualization import canvas as canvas_viz
from gnm.prediction.fitter.visualization import coefficient_chart as coefficient_chart_viz
from gnm.prediction.fitter.visualization import composite as composite_viz
from gnm.prediction.fitter.visualization import landmarks as landmarks_viz
from gnm.prediction.fitter.visualization import stabilized as stabilized_viz
from gnm.prediction.fitter.visualization import text as text_viz
from gnm.shape import gnm_jax
from gnm.shape import gnm_numpy
import immutabledict
import jaxtyping as jt
import mediapy as media
import numpy as np

ImageOrVideoArray: TypeAlias = (
    jt.UInt8[np.ndarray, "H W 3"] | jt.UInt8[np.ndarray, "F H W 3"]
)
LandmarksPanelArray: TypeAlias = (
    jt.Float[jt.ArrayLike, "L 2"]
    | jt.Float[jt.ArrayLike, "N L 2"]
    | jt.Float[jt.ArrayLike, "P F L 2"]
)


@dataclasses.dataclass(frozen=True, kw_only=True)
class FittingSummary:
  """Rounded terminal loss and metric scalars extracted from a `History`.

  Attributes:
    final_losses: Mapping from loss term name to final scalar loss value.
    final_metrics: Mapping from metric name to final scalar metric value.
  """

  final_losses: immutabledict.immutabledict[str, float]
  final_metrics: immutabledict.immutabledict[str, float]


@dataclasses.dataclass(frozen=True, kw_only=True)
class FittingPanels:
  """Rendered per-frame fitting comparison panels and optional toggle GIF.

  Attributes:
    images: Normalized input RGB frames of shape `(F, H, W, 3)`.
    landmark_overlays: Per-frame target (cyan) and fitted (coral) landmark
      overlay images of shape `(F, H, W, 3)`.
    rendered_meshes: Normalized rendered 3D mesh images of shape `(F, H, W, 3)`.
    toggle_frames: Tuple of labeled horizontal strip frames for animated GIF
      toggling across `"Input Image"`, `"Landmarks"`, and `"GNM Fit"`.
  """

  images: jt.UInt8[np.ndarray, "F H W 3"]
  landmark_overlays: jt.UInt8[np.ndarray, "F H W 3"]
  rendered_meshes: jt.UInt8[np.ndarray, "F H W 3"]
  toggle_frames: tuple[jt.UInt8[np.ndarray, "H_gif W_gif 3"], ...] = ()


def summarize_fitting_history(
    history: loggers.History,
    *,
    ndigits: int = 6,
) -> FittingSummary:
  """Extracts rounded final-stage losses and metrics from `history`."""
  stage_losses = (
      history.stage_loss_histories[-1]
      if history.stage_loss_histories
      else history.loss_history
  )
  stage_metrics = (
      history.stage_metric_histories[-1]
      if history.stage_metric_histories
      else history.metric_history
  )

  final_losses: dict[str, float] = {}
  for term_name, loss_values in stage_losses.items():
    if loss_values:
      final_losses[term_name] = round(float(loss_values[-1]), ndigits)

  final_metrics: dict[str, float] = {}
  for metric_name, metric_values in stage_metrics.items():
    if metric_values:
      final_metrics[metric_name] = round(float(metric_values[-1]), ndigits)

  return FittingSummary(
      final_losses=immutabledict.immutabledict(final_losses),
      final_metrics=immutabledict.immutabledict(final_metrics),
  )


def print_fitting_summary(
    history: loggers.History,
    *,
    ndigits: int = 6,
) -> None:
  """Pretty-prints final optimization losses and evaluation metrics."""
  summary = summarize_fitting_history(history, ndigits=ndigits)
  print("Final Losses:")
  pprint.pprint(dict(summary.final_losses), sort_dicts=False)
  if summary.final_metrics:
    print("Final Metrics:")
    pprint.pprint(dict(summary.final_metrics), sort_dicts=False)


def build_demo_visualizer(
    gnm_np: gnm_numpy.GNM,
    *,
    include_expression_chart: bool = False,
    include_stabilized: bool = False,
    show_residual_lines: bool = False,
    use_studio_beauty: bool = False,
) -> composite_viz.MultiVisualizer:
  """Constructs a `MultiVisualizer` with strip, landmark, and canonical.

  Builds `"strip"`, `"reprojected_landmarks"`, `"landmark_overlay"`, and
  `"canonical"` branches, plus optional `"expression_chart"` and
  `"stabilized"` branches.

  Args:
    gnm_np: NumPy GNM model used for mesh rendering and 2D re-projection.
    include_expression_chart: Whether to include the `"expression_chart"`
      branch.
    include_stabilized: Whether to include the `"stabilized"` branch.
    show_residual_lines: Whether to draw residual segments connecting each
      target landmark to its re-projected counterpart in `"landmark_overlay"`.
    use_studio_beauty: Whether `"strip"` and `"stabilized"` use
      `GNMStudioVisualizer` instead of `GNMMeshVisualizer`.

  Returns:
    Configured `MultiVisualizer` containing the enabled named branches.
  """
  # pylint: disable-next=import-outside-toplevel
  from gnm.prediction.fitter.visualization import gnm_mesh as gnm_mesh_viz
  # pylint: disable-next=import-outside-toplevel
  from gnm.prediction.fitter.visualization import gnm_studio as gnm_studio_viz

  def _make_observed_mesh_visualizer() -> base_viz.Visualizer:
    if use_studio_beauty:
      return gnm_studio_viz.GNMStudioVisualizer(gnm_np=gnm_np)
    return gnm_mesh_viz.GNMMeshVisualizer(gnm_np=gnm_np)

  gnm_jnp = gnm_jax.GNM.from_gnm(gnm_np)
  forward_fn = lambda parameters, collection: (
      forward_module.landmark_fitting_forward(
          gnm_jnp=gnm_jnp,
          parameters=parameters,
          collection=collection,
      )
  )

  strip_branch = composite_viz.ConcatVisualizer(
      visualizers=(
          canvas_viz.ImageCanvasInitializer(),
          composite_viz.OverlayVisualizer(
              visualizers=(
                  landmarks_viz.LandmarkVisualizer(),
                  bbox_viz.BoundingBoxVisualizer(),
              )
          ),
          _make_observed_mesh_visualizer(),
      )
  )
  canonical_branch = composite_viz.ConcatVisualizer(
      visualizers=(
          gnm_mesh_viz.GNMMeshVisualizer.for_identity(
              gnm_np, canonical_image_size=(256, 256)
          ),
          gnm_mesh_viz.GNMMeshVisualizer.for_expression(
              gnm_np, canonical_image_size=(256, 256)
          ),
      )
  )
  branches: dict[str, base_viz.Visualizer] = {
      "strip": strip_branch,
      "reprojected_landmarks": landmarks_viz.ReprojectedLandmarkVisualizer(
          forward_fn=forward_fn
      ),
      "landmark_overlay": landmarks_viz.LandmarkOverlayVisualizer(
          forward_fn=forward_fn,
          show_residual_lines=show_residual_lines,
      ),
      "canonical": canonical_branch,
  }
  if include_expression_chart:
    branches["expression_chart"] = (
        coefficient_chart_viz.CoefficientChartVisualizer.from_expression()
    )
  if include_stabilized:
    branches["stabilized"] = stabilized_viz.StabilizedVisualizer(
        visualizer=_make_observed_mesh_visualizer(),
        roi_size=(384, 384),
    )
  return composite_viz.MultiVisualizer.create(branches)


def build_fitting_panels(
    image: ImageOrVideoArray,
    target_landmarks: LandmarksPanelArray,
    fitted_landmarks: LandmarksPanelArray,
    rendered_mesh: ImageOrVideoArray,
    *,
    connectivity: jt.Int[jt.ArrayLike, "E 2"] | None = None,
    desired_height: int = 320,
    build_toggle_frames: bool = False,
    toggle_rgb: bool = True,
    toggle_landmarks: bool = True,
    toggle_gnm_fit: bool = True,
    font_scale: float = 2.0,
    show_residual_lines: bool = False,
) -> FittingPanels:
  """Builds per-frame RGB, landmark overlay, mesh, and toggle GIF frames.

  Args:
    image: Single RGB image `(H, W, 3)` or frame sequence `(F, H, W, 3)`.
    target_landmarks: Target 2D landmarks of shape `(L, 2)`, `(F, L, 2)` (for
      multi-frame single-person), `(P, L, 2)` (for single-frame multi-person),
      or `(P, F, L, 2)`.
    fitted_landmarks: Reprojected 2D landmarks matching `target_landmarks` rank
      and dimensions.
    rendered_mesh: Rendered 3D mesh overlay matching `image` shape.
    connectivity: Optional single-person landmark edge indices `(E, 2)`.
    desired_height: Target height in pixels for resized toggle strip frames.
    build_toggle_frames: Whether to build labeled horizontal toggle frames.
    toggle_rgb: Whether to include the `"Input Image"` frame in toggle GIF.
    toggle_landmarks: Whether to include the `"Landmarks"` frame.
    toggle_gnm_fit: Whether to include the `"GNM Fit"` frame.
    font_scale: Font scale passed to `TextStyle` on toggle frames.
    show_residual_lines: Whether to draw yellow residual lines connecting target
      and fitted landmarks on the overlay frames.

  Returns:
    Constructed `FittingPanels` bundle.

  Raises:
    ValueError: If `image` and `rendered_mesh` shapes do not match or
      landmark dimensions are incompatible with frame count `F`.
  """
  image_array = np.asarray(image, dtype=np.uint8)
  mesh_array = np.asarray(rendered_mesh, dtype=np.uint8)

  if image_array.shape != mesh_array.shape:
    raise ValueError(
        f"image shape {image_array.shape} does not match rendered_mesh shape"
        f" {mesh_array.shape}."
    )
  if image_array.ndim not in (3, 4) or image_array.shape[-1] != 3:
    raise ValueError(
        "image must have shape (H, W, 3) or (F, H, W, 3), got"
        f" {image_array.shape}."
    )

  is_single_image = image_array.ndim == 3
  images = image_array[np.newaxis, ...] if is_single_image else image_array
  rendered_meshes = (
      mesh_array[np.newaxis, ...] if is_single_image else mesh_array
  )
  num_frames = int(images.shape[0])

  target_pf = _normalize_panel_landmarks(
      target_landmarks,
      is_single_image=is_single_image,
      num_frames=num_frames,
  )
  fitted_pf = _normalize_panel_landmarks(
      fitted_landmarks,
      is_single_image=is_single_image,
      num_frames=num_frames,
  )

  if target_pf.shape != fitted_pf.shape:
    raise ValueError(
        f"target_landmarks shape {target_pf.shape} does not match"
        f" fitted_landmarks shape {fitted_pf.shape}."
    )

  connectivity_arr: jt.Int[np.ndarray, "E 2"] | None = None
  if connectivity is not None:
    connectivity_arr = np.asarray(connectivity, dtype=np.int32)
    if connectivity_arr.ndim != 2 or connectivity_arr.shape[1] != 2:
      raise ValueError(
          f"connectivity must have shape (E, 2), got {connectivity_arr.shape}."
      )

  num_people = int(target_pf.shape[0])
  overlays: list[jt.UInt8[np.ndarray, "H W 3"]] = []
  for frame_index in range(num_frames):
    canvas = images[frame_index].copy()
    if show_residual_lines:
      for person_index in range(num_people):
        landmarks_viz.draw_landmarks_overlay(
            image=canvas,
            target_landmarks=target_pf[person_index, frame_index],
            fitted_landmarks=fitted_pf[person_index, frame_index],
            connectivity=connectivity_arr,
            show_residual_lines=True,
            copy=False,
        )
    else:
      landmarks_viz.draw_multi_person_landmarks(
          image=canvas,
          coordinates=target_pf[:, frame_index],
          connectivity=connectivity_arr,
          landmark_color=(0, 255, 255),
          circle_radius=2.0,
          line_color=(0, 200, 200),
          line_thickness=1.0,
          copy=False,
      )
      landmarks_viz.draw_multi_person_landmarks(
          image=canvas,
          coordinates=fitted_pf[:, frame_index],
          connectivity=connectivity_arr,
          landmark_color=(255, 127, 80),
          circle_radius=2.0,
          line_color=(255, 127, 80),
          line_thickness=1.0,
          copy=False,
      )
    overlays.append(canvas)
  landmark_overlays = np.stack(overlays, axis=0)

  toggle_frames: list[jt.UInt8[np.ndarray, "H_gif W_gif 3"]] = []
  if build_toggle_frames:
    rgb_concat = einops.rearrange(images, "f h w c -> h (f w) c")
    landmarks_concat = einops.rearrange(
        landmark_overlays, "f h w c -> h (f w) c"
    )
    mesh_concat = einops.rearrange(rendered_meshes, "f h w c -> h (f w) c")

    concat_height, concat_width = rgb_concat.shape[:2]
    gif_width = max(
        1, int(round(desired_height * (concat_width / concat_height)))
    )
    style = text_viz.TextStyle(font_scale=font_scale)

    if toggle_rgb:
      rgb_resized = np.asarray(
          media.resize_image(rgb_concat, (desired_height, gif_width)),
          dtype=np.uint8,
      )
      toggle_frames.append(
          text_viz.image_with_text(rgb_resized, "Input Image", style=style)
      )
    if toggle_landmarks:
      landmarks_resized = np.asarray(
          media.resize_image(landmarks_concat, (desired_height, gif_width)),
          dtype=np.uint8,
      )
      toggle_frames.append(
          text_viz.image_with_text(landmarks_resized, "Landmarks", style=style)
      )
    if toggle_gnm_fit:
      mesh_resized = np.asarray(
          media.resize_image(mesh_concat, (desired_height, gif_width)),
          dtype=np.uint8,
      )
      toggle_frames.append(
          text_viz.image_with_text(mesh_resized, "GNM Fit", style=style)
      )

  return FittingPanels(
      images=images,
      landmark_overlays=landmark_overlays,
      rendered_meshes=rendered_meshes,
      toggle_frames=tuple(toggle_frames),
  )


def show_fitting_panels(
    image: ImageOrVideoArray,
    target_landmarks: LandmarksPanelArray,
    fitted_landmarks: LandmarksPanelArray,
    rendered_mesh: ImageOrVideoArray,
    *,
    connectivity: jt.Int[jt.ArrayLike, "E 2"] | None = None,
    desired_height: int = 320,
    show_toggle_gif: bool = False,
    toggle_rgb: bool = True,
    toggle_landmarks: bool = True,
    toggle_gnm_fit: bool = True,
    toggle_fps: float = 1.0,
    font_scale: float = 2.0,
    show_residual_lines: bool = False,
) -> FittingPanels:
  """Displays fitting panels via `mediapy` and returns `FittingPanels`."""
  panels = build_fitting_panels(
      image=image,
      target_landmarks=target_landmarks,
      fitted_landmarks=fitted_landmarks,
      rendered_mesh=rendered_mesh,
      connectivity=connectivity,
      desired_height=desired_height,
      build_toggle_frames=show_toggle_gif,
      toggle_rgb=toggle_rgb,
      toggle_landmarks=toggle_landmarks,
      toggle_gnm_fit=toggle_gnm_fit,
      font_scale=font_scale,
      show_residual_lines=show_residual_lines,
  )
  for frame_index in range(panels.images.shape[0]):
    media.show_images(
        {
            "Input Image": panels.images[frame_index],
            "Landmarks (Cyan=Target, Coral=Fitted)": panels.landmark_overlays[
                frame_index
            ],
            "3D Mesh Rendering": panels.rendered_meshes[frame_index],
        },
        height=desired_height,
    )
  if show_toggle_gif and panels.toggle_frames:
    media.show_video(
        panels.toggle_frames,
        codec="gif",
        fps=toggle_fps,
        height=desired_height,
        border="max-width:none",
    )
  return panels


def _normalize_panel_landmarks(
    landmarks: LandmarksPanelArray,
    *,
    is_single_image: bool,
    num_frames: int,
) -> jt.Float[np.ndarray, "P F L 2"]:
  """Normalizes 2D, 3D, or 4D landmark inputs to `(P, F, L, 2)`."""
  arr = np.asarray(landmarks, dtype=np.float32)
  if arr.ndim not in (2, 3, 4) or arr.shape[-1] != 2:
    raise ValueError(
        "Landmarks array must have rank 2, 3, or 4 and final dimension 2, got"
        f" shape {arr.shape}."
    )
  if arr.ndim == 2:
    if num_frames != 1:
      raise ValueError(
          f"2D landmark array of shape {arr.shape} is only valid when"
          f" num_frames == 1, got num_frames={num_frames}."
      )
    return arr[np.newaxis, np.newaxis, :, :]
  if arr.ndim == 3:
    if is_single_image:
      return arr[:, np.newaxis, :, :]
    if arr.shape[0] != num_frames:
      raise ValueError(
          f"3D landmark array first dimension {arr.shape[0]} does not match"
          f" num_frames {num_frames}."
      )
    return arr[np.newaxis, :, :, :]
  if arr.shape[1] != num_frames:
    raise ValueError(
        f"4D landmark array frame dimension {arr.shape[1]} does not match"
        f" num_frames {num_frames}."
    )
  return arr
