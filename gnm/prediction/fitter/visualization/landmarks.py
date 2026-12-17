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

"""Functions to draw landmarks on an image."""

import itertools
import logging
from typing import Self, TypeAlias

import cv2
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import forward as forward_module
from gnm.prediction.fitter import landmarks as landmarks_module
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.visualization import base
from gnm.prediction.fitter.visualization import canvas as canvas_module
from gnm.shape import gnm_jax
import jaxtyping as jt
import numpy as np

Color: TypeAlias = base.RgbColor

_GREEN: Color = (0, 255, 0)
_RED: Color = (255, 0, 0)
_CYAN: Color = (0, 255, 255)
_DARK_CYAN: Color = (0, 200, 200)
_CORAL: Color = (255, 127, 80)
_YELLOW: Color = (255, 255, 0)

_MAXIMUM_UPSCALE_FACTOR: int = 8  # Used for subpixel widths and thickness.


def image_with_landmarks(
    image: jt.UInt8[np.ndarray, "H W 3"],
    coordinates: jt.Float[np.ndarray, "L 2"],
    connectivity: jt.Int[np.ndarray, "E 2"] | None = None,
    landmark_color: Color = _GREEN,
    circle_radius: float = 1.0,
    circle_thickness: float = -1.0,
    line_color: Color | None = None,
    line_colors: jt.UInt8[np.ndarray, "E 3"] | None = None,
    line_thickness: float = 1.0,
    is_valid: jt.Bool[np.ndarray, "L"] | None = None,
    invalid_color: Color = _RED,
    copy: bool = True,
    landmark_colors: jt.UInt8[np.ndarray, "L 3"] | None = None,
    hide_invalid_landmarks: bool = False,
    shift: int = 0,
) -> jt.UInt8[np.ndarray, "H W 3"]:
  """Returns an image with landmarks drawn on it.

  Args:
    image: The image where the landmarks will be drawn.
    coordinates: The landmark coordinates, (num_landmarks, 2). If the
      coordinates are outside the bounds of the image, they will be ignored.
    connectivity: The connectivity of the landmarks, (num_edges, 2). If not
      given, then no line connections are drawn.
    landmark_color: The color of the landmark circles.
    circle_radius: Radius of each landmark circle.
    circle_thickness: Thickness of circle border (-1 for fully filled circle).
    line_color: The color of the lines connecting the landmarks. If None and
      connectivity is provided, defaults to the average color of connected
      landmarks.
    line_colors: A per-line color array, (num_edges, 3). If provided, overrides
      line_color. Colors are in the range [0, 255].
    line_thickness: Thickness of the line connecting the landmarks.
    is_valid: A per-landmark boolean indicating whether the landmark is valid.
      If None, all landmarks are assumed to be valid.
    invalid_color: The color to use for invalid landmarks.
    copy: Whether to copy the image.
    landmark_colors: A per-landmark color array, (num_landmarks, 3). If None,
      all landmarks will be drawn with landmark_color. Overrides landmark_color
      and invalid_color.
    hide_invalid_landmarks: Whether to hide invalid landmarks.
    shift: Subpixel accuracy - a shift value of s allows pixel accuracy of 2^-s.

  Returns:
    The image with landmarks as circles and connecting lines.
  """
  image_canvas = image.copy() if copy else image

  # Upscale for subpixel thicknesses.
  thicknesses = [circle_thickness, line_thickness, circle_radius]
  height, width = image_canvas.shape[:2]
  upscale = 1
  fractional_thicknesses = [
      float(thickness_val)
      for thickness_val in thicknesses
      if thickness_val > 0 and float(thickness_val) % 1.0 != 0.0
  ]
  if fractional_thicknesses:
    upscales = np.round([
        np.ceil(thickness_val) / thickness_val
        for thickness_val in fractional_thicknesses
    ]).astype(np.int32)
    upscale = int(np.max(upscales))
    if upscale > _MAXIMUM_UPSCALE_FACTOR:
      logging.warning(
          "Clipping subpixel landmark thickness due to maximum upscale factor"
          " %d.",
          _MAXIMUM_UPSCALE_FACTOR,
      )
      upscale = _MAXIMUM_UPSCALE_FACTOR

    if upscale > 1:
      image_canvas = cv2.resize(
          image_canvas, (width * upscale, height * upscale)
      )

    coordinates = coordinates * upscale

    if circle_thickness > 0:
      circle_thickness = int(round(circle_thickness * upscale))

    line_thickness = int(round(line_thickness * upscale))
    circle_radius = int(round(circle_radius * upscale))

  if connectivity is not None and len(connectivity) == 0:
    connectivity = None

  if is_valid is None:
    is_valid = np.ones_like(coordinates[..., 0], dtype=bool)
  is_valid = is_valid.astype(bool)

  if landmark_colors is None:
    resolved_point_colors = np.full(
        [len(coordinates), 3], landmark_color, dtype=np.uint8
    )
    resolved_point_colors[~is_valid] = invalid_color
  else:
    resolved_point_colors = np.array(landmark_colors, dtype=np.uint8, copy=True)

  resolved_edge_colors: jt.UInt8[np.ndarray, "E 3"] | None = None
  if connectivity is not None:
    num_edges = len(connectivity)
    if line_colors is not None:
      resolved_edge_colors = np.array(line_colors, dtype=np.uint8, copy=True)
    elif line_color is not None:
      resolved_edge_colors = np.broadcast_to(
          np.asarray(line_color, dtype=np.uint8),
          (num_edges, 3),
      ).copy()
    else:
      resolved_edge_colors = (
          resolved_point_colors[connectivity].mean(axis=-2).astype(np.uint8)
      )
    invalid_edge_mask = ~np.all(is_valid[connectivity], axis=-1)
    resolved_edge_colors[invalid_edge_mask] = invalid_color

  if not hide_invalid_landmarks and not is_valid.all():
    # Draw invalid landmarks first, so valid landmarks render on top.
    _draw_landmarks(
        image=image_canvas,
        coordinates=coordinates,
        landmark_colors=resolved_point_colors,
        connectivity=connectivity,
        is_valid=~is_valid,
        line_colors=resolved_edge_colors,
        circle_radius=int(round(circle_radius)),
        circle_thickness=int(round(circle_thickness)),
        line_thickness=int(round(line_thickness)),
        hide_invalid_landmarks=True,
        shift=shift,
    )

  _draw_landmarks(
      image=image_canvas,
      coordinates=coordinates,
      landmark_colors=resolved_point_colors,
      connectivity=connectivity,
      is_valid=is_valid,
      line_colors=resolved_edge_colors,
      circle_radius=int(round(circle_radius)),
      circle_thickness=int(round(circle_thickness)),
      line_thickness=int(round(line_thickness)),
      hide_invalid_landmarks=True,
      shift=shift,
  )

  if upscale > 1:
    # Resize back to original resolution.
    if copy:
      image_canvas = cv2.resize(
          image_canvas, (width, height), interpolation=cv2.INTER_AREA
      )
    else:
      cv2.resize(
          image_canvas,
          (width, height),
          dst=image,
          interpolation=cv2.INTER_AREA,
      )
      image_canvas = image

  return image_canvas


def draw_multi_person_landmarks(
    image: jt.UInt8[np.ndarray, "H W 3"],
    coordinates: jt.Float[np.ndarray, "P L 2"],
    connectivity: jt.Int[np.ndarray, "E 2"] | None = None,
    *,
    is_valid: jt.Bool[np.ndarray, "P L"] | None = None,
    landmark_color: Color = _GREEN,
    circle_radius: float = 1.0,
    line_color: Color | None = None,
    line_thickness: float = 1.0,
    hide_invalid_landmarks: bool = False,
    copy: bool = True,
) -> jt.UInt8[np.ndarray, "H W 3"]:
  """Draws 2D landmarks for multiple people sequentially onto an RGB image.

  Args:
    image: Base RGB image of shape `(H, W, 3)`.
    coordinates: Multi-person landmark coordinates of shape `(P, L, 2)`.
    connectivity: Optional single-person landmark edge indices of shape `(E,
      2)`.
    is_valid: Optional per-person landmark validity mask of shape `(P, L)`.
    landmark_color: Color for landmark circles.
    circle_radius: Radius in pixels for landmark circles.
    line_color: Optional color for connecting lines.
    line_thickness: Thickness in pixels for connecting lines.
    hide_invalid_landmarks: Whether to omit invalid landmarks.
    copy: Whether to draw onto a copy of `image`.

  Returns:
    RGB image of shape `(H, W, 3)` with all people's landmarks drawn.
  """
  output_canvas = image.copy() if copy else image
  num_people = int(coordinates.shape[0])
  for person_index in range(num_people):
    person_valid = None if is_valid is None else is_valid[person_index]
    image_with_landmarks(
        image=output_canvas,
        coordinates=coordinates[person_index],
        connectivity=connectivity,
        landmark_color=landmark_color,
        circle_radius=circle_radius,
        line_color=line_color,
        line_thickness=line_thickness,
        is_valid=person_valid,
        copy=False,
        hide_invalid_landmarks=hide_invalid_landmarks,
    )
  return output_canvas


def draw_landmarks_overlay(
    image: jt.UInt8[np.ndarray, "H W 3"],
    target_landmarks: jt.Float[np.ndarray, "L 2"],
    fitted_landmarks: jt.Float[np.ndarray, "L 2"],
    connectivity: jt.Int[np.ndarray, "E 2"] | None = None,
    landmark_radius: float = 2.0,
    line_thickness: float = 1.0,
    *,
    target_color: Color = _CYAN,
    target_line_color: Color | None = _DARK_CYAN,
    fitted_color: Color = _CORAL,
    fitted_line_color: Color | None = _CORAL,
    is_valid: jt.Bool[np.ndarray, "L"] | None = None,
    hide_invalid_landmarks: bool = False,
    show_residual_lines: bool = False,
    residual_line_color: Color = _YELLOW,
    residual_line_thickness: int = 1,
    copy: bool = True,
) -> jt.UInt8[np.ndarray, "H W 3"]:
  """Draws target and fitted 2D landmarks with optional residual lines.

  Args:
    image: Base RGB image of shape `(H, W, 3)`.
    target_landmarks: Target 2D landmark coordinates of shape `(L, 2)`.
    fitted_landmarks: Fitted 2D landmark coordinates of shape `(L, 2)`.
    connectivity: Optional landmark edge indices of shape `(E, 2)`.
    landmark_radius: Radius in pixels for landmark circles.
    line_thickness: Thickness in pixels for connectivity lines.
    target_color: Color for target landmark circles.
    target_line_color: Color for target landmark connectivity lines.
    fitted_color: Color for fitted landmark circles.
    fitted_line_color: Color for fitted landmark connectivity lines.
    is_valid: Optional per-landmark validity mask of shape `(L,)`.
    hide_invalid_landmarks: Whether to omit invalid landmarks.
    show_residual_lines: Whether to draw residual segments between target and
      fitted landmarks.
    residual_line_color: Color for residual line segments.
    residual_line_thickness: Thickness in pixels for residual line segments.
    copy: Whether to draw onto a copy of `image`.

  Returns:
    RGB image of shape `(H, W, 3)` with target and fitted landmarks overlaid.
  """
  canvas = image.copy() if copy else image
  target_coordinates = np.asarray(target_landmarks, dtype=np.float32)
  fitted_coordinates = np.asarray(fitted_landmarks, dtype=np.float32)

  if show_residual_lines:
    _draw_residual_lines(
        image=canvas,
        target_coordinates=target_coordinates,
        fitted_coordinates=fitted_coordinates,
        is_valid=is_valid,
        line_color=residual_line_color,
        line_thickness=residual_line_thickness,
    )

  image_with_landmarks(
      image=canvas,
      coordinates=target_coordinates,
      connectivity=connectivity,
      landmark_color=target_color,
      circle_radius=landmark_radius,
      line_color=target_line_color,
      line_thickness=line_thickness,
      is_valid=is_valid,
      copy=False,
      hide_invalid_landmarks=hide_invalid_landmarks,
  )
  image_with_landmarks(
      image=canvas,
      coordinates=fitted_coordinates,
      connectivity=connectivity,
      landmark_color=fitted_color,
      circle_radius=landmark_radius,
      line_color=fitted_line_color,
      line_thickness=line_thickness,
      is_valid=is_valid,
      copy=False,
      hide_invalid_landmarks=hide_invalid_landmarks,
  )
  return canvas


@pytree.pytree_dataclass
class LandmarkVisualizer(base.Visualizer):
  """Visualizes 2D landmarks and connectivity on RGB canvases.

  Attributes:
    landmark_key: Routing path to the Landmarks container on collection.
    mask_key: Optional routing path to collection validity mask.
    landmark_color: Default color for landmark circles.
    line_color: Color for edge lines connecting landmarks.
    circle_radius: Radius in pixels for landmark circles.
    line_thickness: Thickness in pixels for connecting lines.
    hide_invalid_landmarks: Whether to omit landmarks with zero weight/mask.
    canvas_initializer: Visualizer used when canvas is None.
  """

  landmark_key: routing.Key[landmarks_module.Landmarks] = routing.key(
      "collection.landmarks",
      access=routing.Access.READ,
      payload_type=landmarks_module.Landmarks,
  )
  mask_key: routing.Key[object] | None = routing.key(
      "collection.mask", access=routing.Access.READ, optional=True
  )
  landmark_color: Color = pytree.field(default=(0, 255, 255), pytree_node=False)
  line_color: Color | None = pytree.field(
      default=(0, 200, 200), pytree_node=False
  )
  circle_radius: float = pytree.field(default=2.0, pytree_node=False)
  line_thickness: float = pytree.field(default=1.0, pytree_node=False)
  hide_invalid_landmarks: bool = pytree.field(default=True, pytree_node=False)
  canvas_initializer: base.Visualizer = pytree.field(
      default_factory=canvas_module.ImageCanvasInitializer, pytree_node=False
  )

  def visualize(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters | None = None,
      *,
      canvas: base.CanvasArray | None = None,
  ) -> base.CanvasArray:
    """Draws 2D landmarks and connectivity onto canvas."""
    output_canvas = self.resolve_canvas(
        collection,
        parameters,
        canvas,
        canvas_initializer=self.canvas_initializer,
    )

    landmarks_val = self.resolve(self.landmark_key, collection, parameters)
    landmarks_obj = pending.require(landmarks_val, str(self.landmark_key))

    coordinates = np.asarray(landmarks_obj.points)
    weights = np.asarray(landmarks_obj.weights)
    mask = np.asarray(landmarks_obj.mask, dtype=bool)

    connectivity = (
        np.asarray(landmarks_obj.connectivity)
        if landmarks_obj.connectivity is not None
        else None
    )

    collection_mask: jt.Bool[np.ndarray, "P F U"] | None = None
    if self.mask_key is not None:
      raw_mask = self.resolve(self.mask_key, collection, parameters)
      if raw_mask is not None and raw_mask is not pending.PENDING:
        collection_mask = np.asarray(raw_mask, dtype=bool)

    num_people = collection.num_people
    num_frames = collection.num_frames
    num_views = collection.num_views
    num_canvases = output_canvas.shape[0]

    for frame_index, view_index in itertools.product(
        range(num_frames), range(num_views)
    ):
      for person_index in range(num_people):
        if (
            collection_mask is not None
            and not collection_mask[person_index, frame_index, view_index]
        ):
          continue

        canvas_person_index = 0 if num_canvases == 1 else person_index
        frame_image = output_canvas[
            canvas_person_index, frame_index, view_index
        ]
        frame_coords = coordinates[person_index, frame_index, view_index]
        is_valid = mask[person_index, frame_index, view_index]
        if self.hide_invalid_landmarks:
          is_valid = is_valid & (
              weights[person_index, frame_index, view_index] > 0
          )

        output_canvas[canvas_person_index, frame_index, view_index] = (
            image_with_landmarks(
                image=frame_image,
                coordinates=frame_coords,
                connectivity=connectivity,
                landmark_color=self.landmark_color,
                circle_radius=self.circle_radius,
                line_color=self.line_color,
                line_thickness=self.line_thickness,
                is_valid=is_valid,
                copy=False,
                hide_invalid_landmarks=self.hide_invalid_landmarks,
            )
        )

    return output_canvas


@pytree.pytree_dataclass
class ReprojectedLandmarkVisualizer(base.Visualizer):
  """Projects 3D GNM landmarks into 2D and draws them on RGB canvases.

  Attributes:
    forward_fn: Forward evaluation function mapping `(parameters, collection)`
      to a `ForwardOutput` with `landmarks_2d`.
    landmark_key: Routing path to the `Landmarks` container on collection.
    mask_key: Optional routing path to the collection validity mask.
    landmark_color: Color for re-projected landmark circles.
    line_color: Color for edge lines connecting re-projected landmarks.
    circle_radius: Radius in pixels for landmark circles.
    line_thickness: Thickness in pixels for connecting lines.
    hide_invalid_landmarks: Whether to omit landmarks whose observed mask is
      `False` or weight is non-positive.
    canvas_initializer: `Visualizer` used when `canvas` is `None`.
  """

  forward_fn: forward_module.ForwardFn = pytree.field(pytree_node=False)
  landmark_key: routing.Key[landmarks_module.Landmarks] = routing.key(
      "collection.landmarks",
      access=routing.Access.READ,
      payload_type=landmarks_module.Landmarks,
  )
  mask_key: routing.Key[object] | None = routing.key(
      "collection.mask",
      access=routing.Access.READ,
      payload_type=jt.Bool[jt.ArrayLike, "..."],
      optional=True,
  )
  landmark_color: Color = pytree.field(default=_CORAL, pytree_node=False)
  line_color: Color | None = pytree.field(default=_CORAL, pytree_node=False)
  circle_radius: float = pytree.field(default=2.0, pytree_node=False)
  line_thickness: float = pytree.field(default=1.0, pytree_node=False)
  hide_invalid_landmarks: bool = pytree.field(default=False, pytree_node=False)
  canvas_initializer: base.Visualizer = pytree.field(
      default_factory=canvas_module.ImageCanvasInitializer, pytree_node=False
  )

  @classmethod
  def from_gnm(
      cls,
      gnm_jnp: gnm_jax.GNM,
      *,
      landmark_color: Color = _CORAL,
      line_color: Color | None = _CORAL,
      circle_radius: float = 2.0,
      line_thickness: float = 1.0,
      hide_invalid_landmarks: bool = False,
      canvas_initializer: base.Visualizer | None = None,
  ) -> Self:
    """Creates a `ReprojectedLandmarkVisualizer` from a JAX `GNM` model."""
    resolved_initializer = (
        canvas_module.ImageCanvasInitializer()
        if canvas_initializer is None
        else canvas_initializer
    )
    return cls(
        forward_fn=lambda parameters, collection: (
            forward_module.landmark_fitting_forward(
                gnm_jnp=gnm_jnp,
                parameters=parameters,
                collection=collection,
            )
        ),
        landmark_color=landmark_color,
        line_color=line_color,
        circle_radius=circle_radius,
        line_thickness=line_thickness,
        hide_invalid_landmarks=hide_invalid_landmarks,
        canvas_initializer=resolved_initializer,
    )

  def visualize(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters | None = None,
      *,
      canvas: base.CanvasArray | None = None,
  ) -> base.CanvasArray:
    """Projects and draws re-projected 2D GNM landmarks onto canvases.

    Args:
      collection: Input collection containing landmark correspondences, optional
        connectivity, images, and validity masks.
      parameters: Fitted parameters containing GNM and camera values.
      canvas: Optional pre-existing canvas batch of shape `(P, F, U, H, W, 3)`
        to draw onto.

    Returns:
      Rendered uint8 RGB canvas array of shape `(P, F, U, H, W, 3)`.

    Raises:
      ValueError: If `parameters` is `None` or required keys are `PENDING` or
        `None`.
    """
    if parameters is None:
      raise ValueError(
          "ReprojectedLandmarkVisualizer requires non-None parameters."
      )

    output_canvas = self.resolve_canvas(
        collection,
        parameters,
        canvas,
        canvas_initializer=self.canvas_initializer,
    )

    landmarks_val = self.resolve(self.landmark_key, collection, parameters)
    landmarks_obj = pending.require(landmarks_val, str(self.landmark_key))

    collection_mask = _resolve_collection_mask(
        visualizer=self,
        mask_key=self.mask_key,
        collection=collection,
        parameters=parameters,
    )
    forward_output = self.forward_fn(parameters, collection)
    projected_coordinates = np.asarray(
        pending.require(
            forward_output.landmarks_2d, "forward_output.landmarks_2d"
        ),
        dtype=np.float32,
    )

    weights = np.asarray(landmarks_obj.weights)
    mask = np.asarray(landmarks_obj.mask, dtype=bool)
    connectivity = (
        np.asarray(landmarks_obj.connectivity)
        if landmarks_obj.connectivity is not None
        else None
    )

    num_people, num_frames, num_views = collection.batch_shape
    num_canvases = output_canvas.shape[0]

    for person_index, frame_index, view_index in itertools.product(
        range(num_people), range(num_frames), range(num_views)
    ):
      if not collection_mask[person_index, frame_index, view_index]:
        continue

      canvas_person_index = 0 if num_canvases == 1 else person_index
      frame_image = output_canvas[canvas_person_index, frame_index, view_index]
      frame_coordinates = projected_coordinates[
          person_index, frame_index, view_index
      ]
      is_valid = mask[person_index, frame_index, view_index] & (
          weights[person_index, frame_index, view_index] > 0
      )

      output_canvas[canvas_person_index, frame_index, view_index] = (
          image_with_landmarks(
              image=frame_image,
              coordinates=frame_coordinates,
              connectivity=connectivity,
              landmark_color=self.landmark_color,
              circle_radius=self.circle_radius,
              line_color=self.line_color,
              line_thickness=self.line_thickness,
              is_valid=is_valid,
              copy=False,
              hide_invalid_landmarks=self.hide_invalid_landmarks,
          )
      )

    return output_canvas


@pytree.pytree_dataclass
class LandmarkOverlayVisualizer(base.Visualizer):
  """Overlays target and re-projected 2D landmarks with optional residuals.

  Attributes:
    forward_fn: Forward evaluation function mapping `(parameters, collection)`
      to a `ForwardOutput` with `landmarks_2d`.
    landmark_key: Routing path to the `Landmarks` container on collection.
    mask_key: Optional routing path to the collection validity mask.
    target_color: Color for observed target landmark circles.
    target_line_color: Color for connectivity lines on target landmarks.
    fitted_color: Color for re-projected GNM landmark circles.
    fitted_line_color: Color for connectivity lines on re-projected landmarks.
    circle_radius: Radius in pixels for landmark circles.
    line_thickness: Thickness in pixels for connectivity lines.
    show_residual_lines: Whether to draw line segments connecting valid target
      landmarks to their re-projected counterparts.
    residual_line_color: Color for residual line segments.
    residual_line_thickness: Thickness in pixels for residual lines.
    hide_invalid_landmarks: Whether to hide target landmarks (and matching
      re-projected points/residuals) with `False` mask or zero weight.
    canvas_initializer: `Visualizer` used when `canvas` is `None`.
  """

  forward_fn: forward_module.ForwardFn = pytree.field(pytree_node=False)
  landmark_key: routing.Key[landmarks_module.Landmarks] = routing.key(
      "collection.landmarks",
      access=routing.Access.READ,
      payload_type=landmarks_module.Landmarks,
  )
  mask_key: routing.Key[object] | None = routing.key(
      "collection.mask",
      access=routing.Access.READ,
      payload_type=jt.Bool[jt.ArrayLike, "..."],
      optional=True,
  )
  target_color: Color = pytree.field(default=_CYAN, pytree_node=False)
  target_line_color: Color | None = pytree.field(
      default=_DARK_CYAN, pytree_node=False
  )
  fitted_color: Color = pytree.field(default=_CORAL, pytree_node=False)
  fitted_line_color: Color | None = pytree.field(
      default=_CORAL, pytree_node=False
  )
  circle_radius: float = pytree.field(default=2.0, pytree_node=False)
  line_thickness: float = pytree.field(default=1.0, pytree_node=False)
  show_residual_lines: bool = pytree.field(default=False, pytree_node=False)
  residual_line_color: Color = pytree.field(default=_YELLOW, pytree_node=False)
  residual_line_thickness: int = pytree.field(default=1, pytree_node=False)
  hide_invalid_landmarks: bool = pytree.field(default=True, pytree_node=False)
  canvas_initializer: base.Visualizer = pytree.field(
      default_factory=canvas_module.ImageCanvasInitializer, pytree_node=False
  )

  @classmethod
  def from_gnm(
      cls,
      gnm_jnp: gnm_jax.GNM,
      *,
      show_residual_lines: bool = False,
      circle_radius: float = 2.0,
      line_thickness: float = 1.0,
      hide_invalid_landmarks: bool = True,
      canvas_initializer: base.Visualizer | None = None,
  ) -> Self:
    """Creates a `LandmarkOverlayVisualizer` from a JAX `GNM` model."""
    resolved_initializer = (
        canvas_module.ImageCanvasInitializer()
        if canvas_initializer is None
        else canvas_initializer
    )
    return cls(
        forward_fn=lambda parameters, collection: (
            forward_module.landmark_fitting_forward(
                gnm_jnp=gnm_jnp,
                parameters=parameters,
                collection=collection,
            )
        ),
        show_residual_lines=show_residual_lines,
        circle_radius=circle_radius,
        line_thickness=line_thickness,
        hide_invalid_landmarks=hide_invalid_landmarks,
        canvas_initializer=resolved_initializer,
    )

  def __post_init__(self) -> None:
    """Validates `residual_line_thickness`.

    Raises:
      ValueError: If `residual_line_thickness < 1`.
    """
    super().__post_init__()
    if self.residual_line_thickness < 1:
      raise ValueError(
          "Expected residual_line_thickness >= 1, got"
          f" {self.residual_line_thickness}."
      )

  def visualize(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters | None = None,
      *,
      canvas: base.CanvasArray | None = None,
  ) -> base.CanvasArray:
    """Overlays target and re-projected 2D landmarks onto canvases.

    Args:
      collection: Input collection containing target landmarks, landmark
        correspondences, optional connectivity, images, and validity masks.
      parameters: Fitted parameters containing GNM and camera values.
      canvas: Optional pre-existing canvas batch of shape `(P, F, U, H, W, 3)`
        to draw onto.

    Returns:
      Rendered uint8 RGB canvas array of shape `(P, F, U, H, W, 3)`.

    Raises:
      ValueError: If `parameters` is `None` or required keys are `PENDING` or
        `None`.
    """
    if parameters is None:
      raise ValueError(
          "LandmarkOverlayVisualizer requires non-None parameters."
      )

    output_canvas = self.resolve_canvas(
        collection,
        parameters,
        canvas,
        canvas_initializer=self.canvas_initializer,
    )

    landmarks_val = self.resolve(self.landmark_key, collection, parameters)
    landmarks_obj = pending.require(landmarks_val, str(self.landmark_key))

    collection_mask = _resolve_collection_mask(
        visualizer=self,
        mask_key=self.mask_key,
        collection=collection,
        parameters=parameters,
    )
    forward_output = self.forward_fn(parameters, collection)
    fitted_coordinates = np.asarray(
        pending.require(
            forward_output.landmarks_2d, "forward_output.landmarks_2d"
        ),
        dtype=np.float32,
    )

    target_coordinates = np.asarray(landmarks_obj.points, dtype=np.float32)
    weights = np.asarray(landmarks_obj.weights)
    mask = np.asarray(landmarks_obj.mask, dtype=bool)
    connectivity = (
        np.asarray(landmarks_obj.connectivity)
        if landmarks_obj.connectivity is not None
        else None
    )

    num_people, num_frames, num_views = collection.batch_shape
    num_canvases = output_canvas.shape[0]

    for person_index, frame_index, view_index in itertools.product(
        range(num_people), range(num_frames), range(num_views)
    ):
      if not collection_mask[person_index, frame_index, view_index]:
        continue

      canvas_person_index = 0 if num_canvases == 1 else person_index
      frame_image = output_canvas[canvas_person_index, frame_index, view_index]
      is_valid = mask[person_index, frame_index, view_index] & (
          weights[person_index, frame_index, view_index] > 0
      )

      output_canvas[canvas_person_index, frame_index, view_index] = (
          draw_landmarks_overlay(
              image=frame_image,
              target_landmarks=target_coordinates[
                  person_index, frame_index, view_index
              ],
              fitted_landmarks=fitted_coordinates[
                  person_index, frame_index, view_index
              ],
              connectivity=connectivity,
              landmark_radius=self.circle_radius,
              line_thickness=self.line_thickness,
              target_color=self.target_color,
              target_line_color=self.target_line_color,
              fitted_color=self.fitted_color,
              fitted_line_color=self.fitted_line_color,
              is_valid=is_valid,
              hide_invalid_landmarks=self.hide_invalid_landmarks,
              show_residual_lines=self.show_residual_lines,
              residual_line_color=self.residual_line_color,
              residual_line_thickness=self.residual_line_thickness,
              copy=False,
          )
      )

    return output_canvas


def _draw_landmarks(
    image: jt.UInt8[np.ndarray, "H W 3"],
    coordinates: jt.Float[np.ndarray, "L 2"],
    landmark_colors: jt.UInt8[np.ndarray, "L 3"],
    connectivity: jt.Int[np.ndarray, "E 2"] | None = None,
    is_valid: jt.Bool[np.ndarray, "L"] | None = None,
    line_colors: jt.UInt8[np.ndarray, "E 3"] | None = None,
    circle_radius: int = 1,
    circle_thickness: int = -1,
    line_thickness: int = 1,
    hide_invalid_landmarks: bool = False,
    shift: int = 0,
) -> None:
  """Draws landmarks in place on the image."""
  factor = 2**shift

  height, width = image.shape[:2]
  within_bounds = (
      (coordinates[:, 0] >= 0)
      & (coordinates[:, 0] < width)
      & (coordinates[:, 1] >= 0)
      & (coordinates[:, 1] < height)
  )

  if hide_invalid_landmarks:
    if is_valid is None:
      raise ValueError(
          "is_valid must be provided if hide_invalid_landmarks is True."
      )
    within_bounds = np.logical_and(within_bounds, is_valid)

  nan_landmarks = np.any(np.isnan(coordinates), axis=-1)
  safe_coordinates = np.where(np.isnan(coordinates), -1.0, coordinates)
  scaled_coordinates = np.round(safe_coordinates * factor).astype(np.int32)

  for (coord_x, coord_y), lmk_color, landmark_within_bounds in zip(
      scaled_coordinates, landmark_colors, within_bounds
  ):
    if not landmark_within_bounds:
      continue
    cv2.circle(
        image,
        (coord_x, coord_y),
        radius=circle_radius * factor,
        color=tuple(lmk_color.tolist()),
        thickness=circle_thickness,
        lineType=cv2.LINE_AA,
        shift=shift,
    )

  if connectivity is not None and len(connectivity) > 0:
    if line_colors is None:
      line_colors = np.full([len(connectivity), 3], _GREEN, dtype=np.uint8)

    for (
        (point_start, point_end),
        line_color,
        (landmark_within_bounds1, landmark_within_bounds2),
        (is_nan1, is_nan2),
    ) in zip(
        scaled_coordinates[connectivity],
        line_colors,
        within_bounds[connectivity],
        nan_landmarks[connectivity],
    ):
      if (is_nan1 or is_nan2) or (
          not landmark_within_bounds1 and not landmark_within_bounds2
      ):
        continue
      line_color_tuple = tuple(line_color.tolist())
      cv2.line(
          image,
          tuple(point_start),
          tuple(point_end),
          line_color_tuple,
          line_thickness,
          cv2.LINE_8,
          shift=shift,
      )


def _draw_residual_lines(
    image: jt.UInt8[np.ndarray, "H W 3"],
    target_coordinates: jt.Float[np.ndarray, "L 2"],
    fitted_coordinates: jt.Float[np.ndarray, "L 2"],
    *,
    is_valid: jt.Bool[np.ndarray, "L"] | None = None,
    line_color: Color = _YELLOW,
    line_thickness: int = 1,
) -> None:
  """Draws anti-aliased residual lines between valid finite landmark pairs."""
  num_landmarks = int(target_coordinates.shape[0])
  for index in range(num_landmarks):
    if is_valid is not None and not bool(is_valid[index]):
      continue
    target_point = target_coordinates[index]
    fitted_point = fitted_coordinates[index]
    if not (
        np.all(np.isfinite(target_point)) and np.all(np.isfinite(fitted_point))
    ):
      continue
    target_pixel = (
        int(round(float(target_point[0]))),
        int(round(float(target_point[1]))),
    )
    fitted_pixel = (
        int(round(float(fitted_point[0]))),
        int(round(float(fitted_point[1]))),
    )
    cv2.line(
        image,
        target_pixel,
        fitted_pixel,
        line_color,
        line_thickness,
        lineType=cv2.LINE_AA,
    )


def _resolve_collection_mask(
    *,
    visualizer: base.Visualizer,
    mask_key: routing.Key[object] | None,
    collection: collection_module.Collection,
    parameters: param_module.FittingParameters | None,
) -> jt.Bool[np.ndarray, "P F U"]:
  """Resolves optional collection validity mask broadcast to `(P, F, U)`."""
  batch_shape = collection.batch_shape
  if mask_key is None:
    return np.ones(batch_shape, dtype=bool)
  raw_mask = visualizer.resolve(mask_key, collection, parameters)
  if raw_mask is None or raw_mask is pending.PENDING:
    return np.ones(batch_shape, dtype=bool)
  return np.broadcast_to(np.asarray(raw_mask, dtype=bool), batch_shape)
