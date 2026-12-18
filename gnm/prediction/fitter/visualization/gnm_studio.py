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

"""Studio-lit Mitsuba GNM visualizer with Principled BSDFs and neck fade."""

from collections.abc import Mapping, Sequence
import dataclasses
import math
from typing import Any

import cv2
from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as parameter_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.visualization import base
from gnm.prediction.fitter.visualization import canvas as canvas_module
from gnm.prediction.fitter.visualization import gnm_mesh
from gnm.shape import gnm_numpy
from gnm.shape.visualization import camera_conversions
from gnm.shape.visualization import render_common
from gnm.shape.visualization import render_gnm_mitsuba
import jax.numpy as jnp
import jaxtyping as jt
import mitsuba as mi
import numpy as np

_REFERENCE_FACE_CENTER_OPENGL: tuple[float, float, float] = (0.0, 0.0, -1.02)
_GAMMA_CORRECTION_EXPONENT: float = 1.0 / 2.2
_DEFAULT_SKIN_SRGB: tuple[float, float, float] = (
    36.0 / 255.0,
    174.0 / 255.0,
    232.0 / 255.0,
)
_EDGEFLOW_ERODE_WEIGHT: float = 0.40
_EDGEFLOW_TARGET_SIZE: int = 2048
_EDGEFLOW_GAMMA: float = 2.2
_DEFAULT_EDGEFLOW_STRENGTH: float = 0.62
_IRIS_TEXTURE_SIZE: int = 256
_BACKFACE_CULL_VERTEX_GROUPS: tuple[str, ...] = (
    "ears",
    "mouth_sock",
    "lower_lip",
    "upper_lip",
    "chin_region",
)
_DEFAULT_DENOISE_STRENGTH: float = 4.0
_ALBEDO_DENOISE_EPSILON: float = 0.15
_ALBEDO_DENOISE_TEMPLATE_WINDOW: int = 3
_ALBEDO_DENOISE_SEARCH_WINDOW: int = 11
_REC709_LUMA_WEIGHTS: tuple[float, float, float] = (0.2126, 0.7152, 0.0722)


@dataclasses.dataclass(frozen=True, kw_only=True)
class AreaLightSpec:
  """Studio rectangular area light specification in camera-local OpenGL space.

  Attributes:
    offset_opengl: Light origin offset relative to the reference face center in
      camera-local OpenGL coordinates.
    width: Width of the rectangular area emitter in meters.
    height: Height of the rectangular area emitter in meters.
    energy_watts: Total radiant flux scaled onto irradiance.
    color: Linear RGB color multiplier for the emitter.
  """

  offset_opengl: tuple[float, float, float]
  width: float
  height: float
  energy_watts: float
  color: tuple[float, float, float] = (1.0, 1.0, 1.0)


_DEFAULT_STUDIO_LIGHTS: tuple[tuple[str, AreaLightSpec], ...] = (
    (
        "key",
        AreaLightSpec(
            offset_opengl=(0.873, 0.182, 0.240),
            width=0.50,
            height=0.50,
            energy_watts=31.0,
        ),
    ),
    (
        "fill",
        AreaLightSpec(
            offset_opengl=(-0.892, -0.032, -0.897),
            width=0.40,
            height=0.40,
            energy_watts=1.5,
        ),
    ),
    (
        "rim",
        AreaLightSpec(
            offset_opengl=(-0.500, 0.129, -2.341),
            width=0.50,
            height=0.20,
            energy_watts=17.0,
        ),
    ),
)

_AGX_INSET_MATRIX = np.array(
    [
        [0.842479062253094, 0.0784335999999992, 0.0792237451477643],
        [0.0423282422610123, 0.878468636469772, 0.0791661274605434],
        [0.0423756549057051, 0.0784336, 0.879142973793104],
    ],
    dtype=np.float32,
)
_AGX_OUTSET_MATRIX = np.linalg.inv(_AGX_INSET_MATRIX).astype(np.float32)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _StudioPartGeometry:
  """Precomputed triangle subset and BSDF definition for a GNM anatomical part.

  Attributes:
    name: Part identifier (`skin`, `sclera`, `iris`, `pupil`, `teeth`, `gums`,
      or `tongue`).
    triangles: Triangle vertex index array of shape `(F_part, 3)`.
    bsdf_dict: Mitsuba BSDF dictionary configuration for `mi.load_dict`.
    triangle_uvs: Optional per-triangle-corner UVs `(F_part, 3, 2)`.
    texture_rgb: Optional linear RGB texture bitmap `(H, W, 3)` for UV-mapped
      parts (`skin` edgeflow or procedural `iris`).
    vertex_colors: Optional linear RGB per-vertex colors `(V, 3)`.
    backface_cull_mask: Optional boolean mask `(F_part,)` marking triangles in
      self-intersection-prone regions whose backfaces are culled before
      primary path tracing.
  """

  name: str
  triangles: jt.Int[np.ndarray, "F_part 3"]
  bsdf_dict: Mapping[str, Any]
  triangle_uvs: jt.Float[np.ndarray, "F_part 3 2"] | None = None
  texture_rgb: jt.Float[np.ndarray, "H W 3"] | None = None
  vertex_colors: jt.Float[np.ndarray, "V 3"] | None = None
  backface_cull_mask: jt.Bool[np.ndarray, "F_part"] | None = None


@dataclasses.dataclass(frozen=True, kw_only=True)
class _CorneaPassAssets:
  """Prebuilt geometry and BSDFs for the additive corneal specular pass."""

  triangles: jt.Int[np.ndarray, "F_cornea 3"]
  cornea_bsdf: "mi.BSDF"
  holdout_bsdf: "mi.BSDF"


def build_rect_area_light_dict(
    *,
    origin_world: Sequence[float],
    target_world: Sequence[float],
    width: float,
    height: float,
    energy_watts: float,
    color: tuple[float, float, float] = (1.0, 1.0, 1.0),
    up_vector: Sequence[float] = (0.0, 1.0, 0.0),
) -> dict[str, Any]:
  """Builds a Mitsuba rectangular area emitter dictionary looking at target.

  Args:
    origin_world: Emitter center `(x, y, z)` in world space.
    target_world: Target point `(x, y, z)` the emitter faces in world space.
    width: Width of the rectangle in meters.
    height: Height of the rectangle in meters.
    energy_watts: Radiant power scaled inversely by surface area * pi.
    color: Linear RGB color multiplier.
    up_vector: World up vector used for `look_at` orientation.

  Returns:
    Mitsuba plugin dictionary describing a `rectangle` shape with `area`
    emitter.
  """
  area = max(float(width) * float(height), 1e-4)
  radiance = float(energy_watts) / (math.pi * area)
  look_at_transform = mi.ScalarTransform4f.look_at(
      origin=list(origin_world),
      target=list(target_world),
      up=list(up_vector),
  )
  scale_transform = mi.ScalarTransform4f.scale(
      [float(width) * 0.5, float(height) * 0.5, 1.0]
  )
  return {
      "type": "rectangle",
      "to_world": look_at_transform @ scale_transform,
      "emitter": {
          "type": "area",
          "radiance": {
              "type": "rgb",
              "value": [
                  float(color[0]) * radiance,
                  float(color[1]) * radiance,
                  float(color[2]) * radiance,
              ],
          },
      },
  }


def compute_mitsuba_sensor_parameters(
    world_to_camera: jt.Float[np.ndarray, "4 4"],
    camera_to_image: jt.Float[np.ndarray, "3 3"] | jt.Float[np.ndarray, "4 4"],
    image_size: tuple[int, int],
) -> tuple[float, float, float, jt.Float[np.ndarray, "4 4"]]:
  """Converts OpenCV extrinsics and intrinsics into Mitsuba perspective fields.

  Args:
    world_to_camera: OpenCV world-to-camera matrix `(4, 4)` or `(3, 4)`.
    camera_to_image: OpenCV intrinsic matrix `(3, 3)` or `(4, 4)`.
    image_size: Target image `(width, height)` in pixels.

  Returns:
    Tuple `(fov_x, offset_x, offset_y, to_world_mitsuba)`.

  Raises:
    NotImplementedError: If `camera_to_image` contains non-square pixels or
    skew.
  """
  width, height = image_size
  intrinsics = np.asarray(camera_to_image, dtype=np.float32)
  extrinsics = np.asarray(world_to_camera, dtype=np.float32)
  if extrinsics.shape == (3, 4):
    bottom_row = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
    extrinsics = np.concatenate([extrinsics, bottom_row], axis=0)

  focal_x = float(intrinsics[0, 0])
  focal_y = float(intrinsics[1, 1])
  skew = float(intrinsics[0, 1])
  principal_x = float(intrinsics[0, 2])
  principal_y = float(intrinsics[1, 2])

  focal_max = max(abs(focal_x), abs(focal_y), 1e-6)
  if abs(focal_x - focal_y) / focal_max > 1e-2 or abs(skew) / focal_max > 1e-4:
    raise NotImplementedError(
        "Mitsuba sensor only supports square pixels (fx == fy) and zero"
        f" skew, got fx={focal_x}, fy={focal_y}, skew={skew}."
    )

  focal_mean = (focal_x + focal_y) * 0.5
  fov_x = float(np.rad2deg(2.0 * np.arctan(width / (2.0 * focal_mean))))
  offset_x = float(0.5 - principal_x / width)
  offset_y = float(0.5 - principal_y / height)

  camera_to_world = np.linalg.inv(extrinsics)
  coordinate_flip = np.diag([-1.0, -1.0, 1.0, 1.0]).astype(np.float32)
  to_world_mitsuba = np.asarray(
      camera_to_world @ coordinate_flip, dtype=np.float32
  )
  return fov_x, offset_x, offset_y, to_world_mitsuba


def linear_rgb_to_srgb(
    linear_rgb: jt.Float[np.ndarray, "... 3"],
) -> jt.Float[np.ndarray, "... 3"]:
  """Converts linear RGB radiance values in `[0, 1]` to standard sRGB."""
  clipped = np.clip(linear_rgb, 0.0, 1.0)
  return np.where(
      clipped <= 0.0031308,
      12.92 * clipped,
      1.055 * np.power(np.maximum(clipped, 1e-8), 1.0 / 2.4) - 0.055,
  ).astype(np.float32)


def _srgb_to_linear(
    srgb: jt.Float[np.ndarray, "... 3"] | Sequence[float],
) -> jt.Float[np.ndarray, "... 3"]:
  """Converts sRGB color values in `[0, 1]` to linear RGB."""
  clipped = np.clip(np.asarray(srgb, dtype=np.float32), 0.0, 1.0)
  return np.where(
      clipped <= 0.04045,
      clipped / 12.92,
      np.power((clipped + 0.055) / 1.055, 2.4),
  ).astype(np.float32)


def agx_tonemap(
    linear_rgb: jt.Float[np.ndarray, "... 3"],
    *,
    exposure: float = 1.22,
    power: float = 1.34,
    s_curve: float = 0.22,
    saturation: float = 1.12,
) -> jt.Float[np.ndarray, "... 3"]:
  """Applies Blender 4.x AgX display transform with contrast and chroma."""
  x = np.maximum(linear_rgb * exposure, 0.0) @ _AGX_INSET_MATRIX.T
  min_ev, max_ev = -12.47393, 4.026069
  x = np.clip(np.log2(np.maximum(x, 1e-10)), min_ev, max_ev)
  x = (x - min_ev) / (max_ev - min_ev)
  x2 = x * x
  x4 = x2 * x2
  y = (
      15.5 * x4 * x2
      - 40.14 * x4 * x
      + 31.96 * x4
      - 6.868 * x2 * x
      + 0.4298 * x2
      + 0.1191 * x
      - 0.00232
  )
  out = np.clip(y @ _AGX_OUTSET_MATRIX.T, 0.0, 1.0)
  if power != 1.0:
    out = np.power(out, power)
  if s_curve > 0.0:
    smooth = out * out * (3.0 - 2.0 * out)
    out = np.clip((1.0 - s_curve) * out + s_curve * smooth, 0.0, 1.0)
  if saturation != 1.0:
    weight_r, weight_g, weight_b = _REC709_LUMA_WEIGHTS
    luminance = (
        weight_r * out[..., 0:1]
        + weight_g * out[..., 1:2]
        + weight_b * out[..., 2:3]
    )
    out = np.clip(luminance + (out - luminance) * saturation, 0.0, 1.0)
  return np.clip(out, 0.0, 1.0).astype(np.float32)


def denoise_uint8_image(
    image_uint8: jt.UInt8[np.ndarray, "H W 3"],
    filter_strength: float,
) -> jt.UInt8[np.ndarray, "H W 3"]:
  """Applies OpenCV non-local means color denoising when strength > 0."""
  if filter_strength <= 0.0:
    return image_uint8
  return cv2.fastNlMeansDenoisingColored(
      image_uint8,
      None,
      filter_strength,
      filter_strength,
      7,
      21,
  )


def _denoise_irradiance_with_albedo(
    linear_rgb: jt.Float[np.ndarray, "H W 3"],
    albedo: jt.Float[np.ndarray, "H W 3"],
    coverage: jt.Float[np.ndarray, "H W 1"],
    *,
    filter_strength: float,
) -> jt.Float[np.ndarray, "H W 3"]:
  """Denoises linear radiance in albedo-demodulated irradiance space.

  Dividing out surface albedo before OpenCV non-local means filtering removes
  Monte Carlo variance inside recessed cavities while preserving sharp edgeflow
  and iris texture details.

  Args:
    linear_rgb: Unpremultiplied linear RGB radiance of shape `(H, W, 3)`.
    albedo: Unpremultiplied linear surface albedo AOV of shape `(H, W, 3)`.
    coverage: Foreground silhouette coverage in `[0, 1]` of shape `(H, W, 1)`.
    filter_strength: Non-local means filter strength (`<= 0` skips denoising).

  Returns:
    Denoised linear RGB radiance of shape `(H, W, 3)`.
  """
  if filter_strength <= 0.0:
    return np.nan_to_num(linear_rgb, nan=0.0, posinf=1e4, neginf=0.0)
  foreground_mask = coverage[..., 0] > 0.5
  safe_albedo = np.clip(
      np.nan_to_num(albedo, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0
  )
  safe_linear_rgb = np.nan_to_num(linear_rgb, nan=0.0, posinf=0.0, neginf=0.0)
  if not np.any(foreground_mask):
    return safe_linear_rgb

  denominator = safe_albedo.astype(np.float64) + _ALBEDO_DENOISE_EPSILON
  irradiance = safe_linear_rgb.astype(np.float64) / denominator
  compressed = np.log1p(np.maximum(irradiance, 0.0))
  finite_foreground = foreground_mask & np.all(
      np.isfinite(linear_rgb) & np.isfinite(albedo) & np.isfinite(compressed),
      axis=-1,
  )
  if not np.any(finite_foreground):
    return safe_linear_rgb
  scale = max(float(np.percentile(compressed[finite_foreground], 99.95)), 1e-4)
  safe_compressed = np.nan_to_num(compressed, nan=0.0, posinf=scale, neginf=0.0)
  irradiance_uint8 = np.clip(
      (safe_compressed / scale) * 255.0, 0.0, 255.0
  ).astype(np.uint8)
  denoised_uint8 = cv2.fastNlMeansDenoisingColored(
      irradiance_uint8,
      None,
      filter_strength,
      filter_strength,
      _ALBEDO_DENOISE_TEMPLATE_WINDOW,
      _ALBEDO_DENOISE_SEARCH_WINDOW,
  )
  denoised_irradiance = np.expm1(
      (denoised_uint8.astype(np.float64) / 255.0) * scale
  )
  # Preserve bright specular peaks above the companding ceiling (e.g. cornea).
  denoised_irradiance = np.where(
      (safe_compressed > scale)
      & np.all(np.isfinite(linear_rgb), axis=-1, keepdims=True),
      irradiance,
      denoised_irradiance,
  )
  reconstructed = np.nan_to_num(
      denoised_irradiance * denominator, nan=0.0, posinf=1e4, neginf=0.0
  )
  return np.clip(reconstructed, 0.0, float(np.finfo(np.float32).max)).astype(
      np.float32
  )


def _sanitize_coverage(
    alpha: jt.Float[np.ndarray, "H W 1"],
) -> jt.Float[np.ndarray, "H W 1"]:
  """Clamps non-finite alpha coverage values into `[0.0, 1.0]`."""
  return np.clip(
      np.nan_to_num(alpha, nan=0.0, posinf=1.0, neginf=0.0),
      0.0,
      1.0,
  ).astype(np.float32)


def compute_smooth_vertex_normals(
    vertices: jt.Float[np.ndarray, "V 3"],
    triangles: jt.Int[np.ndarray, "F 3"],
) -> jt.Float[np.ndarray, "V 3"]:
  """Computes area-weighted smooth unit vertex normals."""
  vertex_0 = vertices[triangles[:, 0]]
  vertex_1 = vertices[triangles[:, 1]]
  vertex_2 = vertices[triangles[:, 2]]
  face_normals = np.cross(vertex_1 - vertex_0, vertex_2 - vertex_0)
  vertex_normals = np.zeros_like(vertices, dtype=np.float32)
  np.add.at(vertex_normals, triangles[:, 0], face_normals)
  np.add.at(vertex_normals, triangles[:, 1], face_normals)
  np.add.at(vertex_normals, triangles[:, 2], face_normals)
  lengths = np.maximum(
      np.linalg.norm(vertex_normals, axis=-1, keepdims=True), 1e-8
  )
  return (vertex_normals / lengths).astype(np.float32)


def _camera_front_facing_mask(
    vertices: jt.Float[np.ndarray, "V 3"],
    triangles: jt.Int[np.ndarray, "F 3"],
    camera_position: jt.Float[np.ndarray, "3"],
) -> jt.Bool[np.ndarray, "F"]:
  """Returns a boolean mask of triangles facing `camera_position`."""
  vertex_0 = vertices[triangles[:, 0]]
  vertex_1 = vertices[triangles[:, 1]]
  vertex_2 = vertices[triangles[:, 2]]
  face_normals = np.cross(vertex_1 - vertex_0, vertex_2 - vertex_0)
  view_vectors = camera_position[np.newaxis, :] - vertex_0
  return np.sum(face_normals * view_vectors, axis=-1) > 0.0


def _resolve_group_mask(
    gnm_np: gnm_numpy.GNM,
    *group_names: str,
) -> jt.Bool[np.ndarray, "V"]:
  """Returns boolean vertex mask for present `group_names`, or all-False."""
  present = [name for name in group_names if name in gnm_np.vertex_group_names]
  if present:
    return np.asarray(gnm_np.vertex_group_mask(*present), dtype=bool)
  return np.zeros(gnm_np.num_vertices, dtype=bool)


def _build_neck_fade_colors(
    gnm_np: gnm_numpy.GNM,
    *,
    min_weight: float,
    max_weight: float,
) -> jt.Float[np.ndarray, "V 3"]:
  """Computes per-vertex fade multiplier fading static lower neck skin to 0."""
  num_vertices = gnm_np.num_vertices
  fade_colors = np.ones((num_vertices, 3), dtype=np.float32)
  skinning_weights = np.asarray(gnm_np.skinning_weights, dtype=np.float32)
  if skinning_weights.shape[0] > skinning_weights.shape[1]:
    skinning_weights = skinning_weights.T
  if skinning_weights.shape[0] <= 1:
    return fade_colors

  head_weight_sum = np.sum(skinning_weights[1:], axis=0)
  denom = max(float(max_weight) - float(min_weight), 1e-6)
  normalized = np.clip((head_weight_sum - float(min_weight)) / denom, 0.0, 1.0)
  smooth_fade = (normalized * normalized * (3.0 - 2.0 * normalized)).astype(
      np.float32
  )
  skin_mask = _resolve_group_mask(gnm_np, "skin")
  if np.any(skin_mask):
    fade_colors[skin_mask, :] = smooth_fade[skin_mask, np.newaxis]
  else:
    fade_colors[:, :] = smooth_fade[:, np.newaxis]
  return fade_colors


def _compute_iris_vertex_colors(
    template_vertices: jt.Float[np.ndarray, "V 3"],
    iris_triangles: jt.Int[np.ndarray, "F_iris 3"],
) -> jt.Float[np.ndarray, "V 3"]:
  """Computes procedural radial steel-blue-grey iris vertex colors."""
  colors = np.zeros((len(template_vertices), 3), dtype=np.float32)
  if iris_triangles.size == 0:
    return colors
  iris_vertex_indices = np.unique(iris_triangles)
  inner_color = np.array([0.16, 0.28, 0.38], dtype=np.float32)
  outer_color = np.array([0.015, 0.025, 0.038], dtype=np.float32)
  for side_sign in (-1.0, 1.0):
    side_indices = iris_vertex_indices[
        template_vertices[iris_vertex_indices, 0] * side_sign >= 0.0
    ]
    if side_indices.size == 0:
      continue
    points = template_vertices[side_indices]
    center = np.mean(points, axis=0)
    radial = np.linalg.norm(points[:, :2] - center[:2], axis=1)
    r_min, r_max = float(np.min(radial)), float(np.max(radial))
    normalized_r = np.clip(
        (radial - r_min) / max(r_max - r_min, 1e-6), 0.0, 1.0
    )
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    fibers = 0.82 + 0.18 * np.sin(28.0 * angles) * np.cos(13.0 * angles)
    limbal = np.clip((normalized_r - 0.58) / 0.42, 0.0, 1.0) ** 1.15
    colors[side_indices] = (
        inner_color[None, :] * (1.0 - limbal[:, None])
        + outer_color[None, :] * limbal[:, None]
    ) * fibers[:, None]
  return colors


def _build_edgeflow_skin_texture(
    edgeflow: jt.Float[np.ndarray, "H W"],
    skin_base_color: jt.Float[np.ndarray, "3"],
    *,
    strength: float,
) -> jt.Float[np.ndarray, "H_out W_out 3"]:
  """Builds a linearized, lightly eroded RGB edgeflow texture for skin."""
  # `render_common.load_edgeflow_texture` rescales raw [0, 255] to [0.5, 1.0].
  raw_uint8 = np.round(
      np.clip((edgeflow - 0.5) * 2.0, 0.0, 1.0) * 255.0
  ).astype(np.uint8)
  kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
  eroded = cv2.erode(raw_uint8, kernel, iterations=1)
  blended = (
      (1.0 - _EDGEFLOW_ERODE_WEIGHT) * raw_uint8.astype(np.float32)
      + _EDGEFLOW_ERODE_WEIGHT * eroded.astype(np.float32)
  )
  if max(blended.shape[:2]) > _EDGEFLOW_TARGET_SIZE:
    blended = cv2.resize(
        blended,
        (_EDGEFLOW_TARGET_SIZE, _EDGEFLOW_TARGET_SIZE),
        interpolation=cv2.INTER_AREA,
    )
  linear_edgeflow = np.power(
      np.clip(blended / 255.0, 0.0, 1.0), _EDGEFLOW_GAMMA
  )
  multiplier = (1.0 - strength) + strength * linear_edgeflow
  return (
      multiplier[..., np.newaxis] * skin_base_color[np.newaxis, np.newaxis, :]
  ).astype(np.float32)


def _build_procedural_iris_texture(
    size: int = _IRIS_TEXTURE_SIZE,
) -> jt.Float[np.ndarray, "H W 3"]:
  """Synthesizes a linear RGB radial steel-blue iris texture in UV space."""
  grid = (np.arange(size, dtype=np.float32) + 0.5) / float(size) - 0.5
  grid_y, grid_x = np.meshgrid(grid, grid, indexing="ij")
  radius = np.sqrt(grid_x * grid_x + grid_y * grid_y)
  angle = np.arctan2(grid_y, grid_x)

  # Normalize radial coordinate across the GNM iris UV annulus [0.050, 0.185].
  radial_t = np.clip((radius - 0.050) / 0.135, 0.0, 1.0)
  fibers = (
      0.50 * np.sin(24.0 * angle + 5.0 * radial_t)
      + 0.32 * np.cos(47.0 * angle - 9.0 * radial_t)
      + 0.18 * np.sin(83.0 * angle + 14.0 * radial_t)
  )
  collarette_radius = (
      0.28 + 0.045 * np.sin(11.0 * angle) + 0.025 * np.cos(19.0 * angle)
  )
  collarette = np.exp(-(((radial_t - collarette_radius) / 0.12) ** 2))
  limbal_fade = np.clip((radial_t - 0.72) / 0.28, 0.0, 1.0) ** 1.4
  pupil_fade = np.clip(radial_t / 0.08, 0.0, 1.0)

  stroma_srgb = np.array([54.0, 84.0, 104.0], dtype=np.float32) / 255.0
  collarette_srgb = np.array([96.0, 120.0, 132.0], dtype=np.float32) / 255.0
  limbal_srgb = np.array([32.0, 42.0, 52.0], dtype=np.float32) / 255.0

  base_srgb = (
      stroma_srgb * (1.0 - collarette[..., np.newaxis] * 0.65)
      + collarette_srgb * (collarette[..., np.newaxis] * 0.65)
  )
  fiber_gain = 1.0 + 0.26 * fibers * (1.0 - 0.55 * limbal_fade)
  textured_srgb = base_srgb * fiber_gain[..., np.newaxis]
  with_limbus = (
      textured_srgb * (1.0 - limbal_fade[..., np.newaxis])
      + limbal_srgb * limbal_fade[..., np.newaxis]
  )
  iris_srgb = with_limbus * (0.65 + 0.35 * pupil_fade[..., np.newaxis])
  return _srgb_to_linear(iris_srgb)


def _eye_shading_fields(part_name: str, has_cornea: bool) -> dict[str, float]:
  """Returns Principled BSDF shading fields for an interior eyeball part."""
  if has_cornea:
    roughness, specular = {
        "iris": (0.55, 0.05),
        "sclera": (0.40, 0.10),
        "pupil": (0.60, 0.02),
    }[part_name]
    return {"roughness": roughness, "specular": specular}
  roughness, specular, clearcoat_gloss = {
      "iris": (0.05, 0.55, 0.98),
      "sclera": (0.05, 0.50, 0.98),
      "pupil": (0.02, 0.60, 0.99),
  }[part_name]
  return {
      "roughness": roughness,
      "specular": specular,
      "clearcoat": 1.0,
      "clearcoat_gloss": clearcoat_gloss,
  }


def _build_studio_part_geometries(
    gnm_np: gnm_numpy.GNM,
    *,
    use_edgeflow: bool = True,
    edgeflow_strength: float = _DEFAULT_EDGEFLOW_STRENGTH,
) -> tuple[
    tuple[_StudioPartGeometry, ...],
    jt.Int[np.ndarray, "F_vis 3"],
    jt.Int[np.ndarray, "F_cornea 3"],
]:
  """Splits GNM mesh triangles into Principled BSDF parts and cornea faces."""
  all_triangles = np.asarray(gnm_np.triangles, dtype=np.int32)
  eye_exterior_mask = _resolve_group_mask(gnm_np, "eye_exteriors")[
      all_triangles
  ].all(axis=1)
  sclera_group = _resolve_group_mask(gnm_np, "scleras")
  iris_group = _resolve_group_mask(gnm_np, "irises", "pupils")
  iris_mask = iris_group[all_triangles].all(axis=1)
  pupil_mask = _resolve_group_mask(gnm_np, "pupils")[all_triangles].all(axis=1)
  eyeball_mask = (sclera_group | iris_group)[all_triangles].all(
      axis=1
  ) & ~eye_exterior_mask
  sclera_mask = eyeball_mask & ~iris_mask
  teeth_mask = (
      _resolve_group_mask(gnm_np, "teeth")[all_triangles].any(axis=1)
      & ~eye_exterior_mask
  )
  gums_mask = (
      _resolve_group_mask(gnm_np, "gums")[all_triangles].any(axis=1)
      & ~teeth_mask
      & ~eye_exterior_mask
  )
  tongue_group = _resolve_group_mask(gnm_np, "tongue", "mouth_sock")
  tongue_mask = (
      tongue_group[all_triangles].any(axis=1)
      & ~teeth_mask
      & ~gums_mask
      & ~eye_exterior_mask
  )
  skin_mask = ~(
      eye_exterior_mask
      | iris_mask
      | sclera_mask
      | teeth_mask
      | gums_mask
      | tongue_mask
  )

  skin_base_color = _srgb_to_linear(_DEFAULT_SKIN_SRGB)
  triangle_uvs_attr = getattr(gnm_np, "triangle_uvs", None)
  all_triangle_uvs: jt.Float[np.ndarray, "F_all 3 2"] | None = None
  if triangle_uvs_attr is not None:
    candidate_uvs = np.asarray(triangle_uvs_attr, dtype=np.float32)
    if candidate_uvs.shape == (len(all_triangles), 3, 2):
      all_triangle_uvs = candidate_uvs

  skin_triangle_uvs: jt.Float[np.ndarray, "F_skin 3 2"] | None = None
  skin_edgeflow_rgb: jt.Float[np.ndarray, "H W 3"] | None = None
  if use_edgeflow and edgeflow_strength > 0.0 and all_triangle_uvs is not None:
    edgeflow_path = render_common.EDGEFLOW_TEXTURE_BY_BODY_PART.get(
        gnm_np.body_part
    )
    if edgeflow_path is not None:
      edgeflow = render_common.load_edgeflow_texture(edgeflow_path)
      if edgeflow is not None:
        skin_edgeflow_rgb = _build_edgeflow_skin_texture(
            edgeflow,
            skin_base_color,
            strength=float(edgeflow_strength),
        )
        skin_triangle_uvs = all_triangle_uvs[skin_mask]

  cornea_triangles = all_triangles[eye_exterior_mask]
  has_cornea = len(cornea_triangles) > 0
  iris_only_mask = iris_mask & ~pupil_mask
  iris_triangles = all_triangles[iris_only_mask]
  iris_triangle_uvs: jt.Float[np.ndarray, "F_iris 3 2"] | None = None
  iris_texture_rgb: jt.Float[np.ndarray, "H W 3"] | None = None
  iris_vertex_colors: jt.Float[np.ndarray, "V 3"] | None = None
  if (
      all_triangle_uvs is not None
      and len(iris_triangles) > 0
      and np.any(all_triangle_uvs[iris_only_mask] != 0.0)
  ):
    iris_triangle_uvs = all_triangle_uvs[iris_only_mask]
    iris_texture_rgb = _build_procedural_iris_texture()
    iris_bsdf_dict: dict[str, Any] = {
        "type": "principled",
        "base_color": {"type": "rgb", "value": [0.05, 0.10, 0.16]},
        **_eye_shading_fields("iris", has_cornea),
    }
  else:
    iris_vertex_colors = _compute_iris_vertex_colors(
        np.asarray(gnm_np.template_vertex_positions, dtype=np.float32),
        iris_triangles,
    )
    iris_bsdf_dict = {
        "type": "principled",
        "base_color": {
            "type": "mesh_attribute",
            "name": "vertex_colors",
        },
        **_eye_shading_fields("iris", has_cornea),
    }

  candidate_parts = (
      _StudioPartGeometry(
          name="skin",
          triangles=all_triangles[skin_mask],
          bsdf_dict={
              "type": "principled",
              "base_color": {
                  "type": "rgb",
                  "value": skin_base_color.tolist(),
              },
              "roughness": 0.55,
              "specular": 0.46,
          },
          triangle_uvs=skin_triangle_uvs,
          texture_rgb=skin_edgeflow_rgb,
      ),
      _StudioPartGeometry(
          name="sclera",
          triangles=all_triangles[sclera_mask],
          bsdf_dict={
              "type": "principled",
              "base_color": {"type": "rgb", "value": [0.85, 0.88, 0.92]},
              **_eye_shading_fields("sclera", has_cornea),
          },
      ),
      _StudioPartGeometry(
          name="iris",
          triangles=iris_triangles,
          bsdf_dict=iris_bsdf_dict,
          triangle_uvs=iris_triangle_uvs,
          texture_rgb=iris_texture_rgb,
          vertex_colors=iris_vertex_colors,
      ),
      _StudioPartGeometry(
          name="pupil",
          triangles=all_triangles[pupil_mask],
          bsdf_dict={
              "type": "principled",
              "base_color": {"type": "rgb", "value": [0.004, 0.004, 0.004]},
              **_eye_shading_fields("pupil", has_cornea),
          },
      ),
      _StudioPartGeometry(
          name="teeth",
          triangles=all_triangles[teeth_mask],
          bsdf_dict={
              "type": "principled",
              "base_color": {"type": "rgb", "value": [0.82, 0.84, 0.87]},
              "roughness": 0.20,
              "specular": 0.50,
          },
      ),
      _StudioPartGeometry(
          name="gums",
          triangles=all_triangles[gums_mask],
          bsdf_dict={
              "type": "principled",
              "base_color": {
                  "type": "rgb",
                  "value": (skin_base_color * 0.55).tolist(),
              },
              "roughness": 0.35,
              "specular": 0.68,
          },
      ),
      _StudioPartGeometry(
          name="tongue",
          triangles=all_triangles[tongue_mask],
          bsdf_dict={
              "type": "principled",
              "base_color": {
                  "type": "rgb",
                  "value": (skin_base_color * 0.45).tolist(),
              },
              "roughness": 0.40,
              "specular": 0.35,
          },
      ),
  )
  # Omit `eye_exteriors` from the primary path-traced pass so Mitsuba's NEE
  # shadow rays illuminate `sclera`, `iris`, and `pupil` directly without
  # darkening; corneal catchlights are rendered in a separate specular pass.
  backface_cull_vertices = _resolve_group_mask(
      gnm_np, *_BACKFACE_CULL_VERTEX_GROUPS
  )
  active_parts: list[_StudioPartGeometry] = []
  for part in candidate_parts:
    if len(part.triangles) == 0:
      continue
    cull_mask = backface_cull_vertices[part.triangles].any(axis=1)
    if np.any(cull_mask):
      part = dataclasses.replace(part, backface_cull_mask=cull_mask)
    active_parts.append(part)
  visible_triangles = all_triangles[~eye_exterior_mask]
  return tuple(active_parts), visible_triangles, cornea_triangles


@pytree.pytree_dataclass
class GNMStudioVisualizer(base.Visualizer):
  """Renders GNM meshes with studio Principled BSDF lighting and neck fade.

  Produces corneal catchlights via an additive specular pass on `eye_exteriors`
  (falling back to clearcoat eye shading when absent), separated intra-oral
  materials, backface culling for self-intersection-prone regions, camera-local
  3-point studio area illumination (`path` integrator with albedo-demodulated
  irradiance denoising), and smooth neck alpha compositing onto the observed
  background canvas.

  Attributes:
    gnm_np: NumPy `GNM` shape model instance.
    identity_key: Optional `routing` path to `identity` `Parameter`.
    expression_key: Optional `routing` path to `expression` `Parameter`.
    rotations_key: Optional `routing` path to `rotations` `Parameter`.
    translation_key: Optional `routing` path to `translation` `Parameter`.
    camera_key: `routing` path to `Camera` parameters.
    mask_key: Optional `routing` path to collection validity mask.
    canvas_initializer: Visualizer used when `canvas` is omitted.
    zero_rotation_joint_indices: Optional joint indices zeroed during skinning.
    spp: Samples per pixel for Mitsuba path-traced studio rendering.
    denoise_strength: Albedo-demodulated irradiance non-local means filter
      strength (`0` disables denoising).
    enable_neck_fade: Whether to run the white-BSDF `NeckFade` alpha pass.
    neck_fade_min_weight: Lower bound of non-root skinning weight for fade ramp.
    neck_fade_max_weight: Upper bound of non-root skinning weight for fade ramp.
    use_edgeflow: Whether to modulate the blue skin BSDF with the GNM edgeflow
      texture when UVs are available.
    edgeflow_strength: Blend weight in `[0.0, 1.0]` for the edgeflow overlay.
    device: Target Mitsuba execution device (`CPU`, `GPU`, or `AUTO`).
    batch_size: Optional chunk size for NumPy vertex evaluation.
  """

  gnm_np: gnm_numpy.GNM = pytree.field(pytree_node=False)
  identity_key: routing.Key[parameter_container.Parameter] | None = routing.key(
      "parameters.gnm.identity",
      access=routing.Access.READ,
      payload_type=parameter_container.Parameter,
      optional=True,
  )
  expression_key: routing.Key[parameter_container.Parameter] | None = (
      routing.key(
          "parameters.gnm.expression",
          access=routing.Access.READ,
          payload_type=parameter_container.Parameter,
          optional=True,
      )
  )
  rotations_key: routing.Key[parameter_container.Parameter] | None = (
      routing.key(
          "parameters.gnm.rotations",
          access=routing.Access.READ,
          payload_type=parameter_container.Parameter,
          optional=True,
      )
  )
  translation_key: routing.Key[parameter_container.Parameter] | None = (
      routing.key(
          "parameters.gnm.translation",
          access=routing.Access.READ,
          payload_type=parameter_container.Parameter,
          optional=True,
      )
  )
  camera_key: routing.Key[camera_module.Camera] = routing.key(
      "parameters.camera",
      access=routing.Access.READ,
      payload_type=camera_module.Camera,
  )
  mask_key: routing.Key[object] | None = routing.key(
      "collection.mask",
      access=routing.Access.READ,
      payload_type=jt.Bool[jt.ArrayLike, "..."],
      optional=True,
  )
  canvas_initializer: base.Visualizer | None = pytree.field(
      default_factory=canvas_module.ImageCanvasInitializer,
      pytree_node=False,
  )
  zero_rotation_joint_indices: tuple[int, ...] | None = pytree.field(
      default=None,
      pytree_node=False,
  )
  spp: int = pytree.field(default=64, pytree_node=False)
  denoise_strength: float = pytree.field(
      default=_DEFAULT_DENOISE_STRENGTH, pytree_node=False
  )
  enable_neck_fade: bool = pytree.field(default=True, pytree_node=False)
  neck_fade_min_weight: float = pytree.field(default=0.01, pytree_node=False)
  neck_fade_max_weight: float = pytree.field(default=0.28, pytree_node=False)
  use_edgeflow: bool = pytree.field(default=True, pytree_node=False)
  edgeflow_strength: float = pytree.field(
      default=_DEFAULT_EDGEFLOW_STRENGTH, pytree_node=False
  )
  device: gnm_mesh.RenderDevice = pytree.field(
      default=gnm_mesh.RenderDevice.AUTO,
      pytree_node=False,
  )
  batch_size: int | None = pytree.field(default=None, pytree_node=False)

  def __post_init__(self) -> None:
    """Validates scalar parameters after dataclass construction."""
    super().__post_init__()
    base.validate_min_value(self.spp, 1, "spp")
    base.validate_min_value(self.denoise_strength, 0.0, "denoise_strength")
    if not 0.0 <= self.edgeflow_strength <= 1.0:
      raise ValueError(
          "Expected edgeflow_strength in [0.0, 1.0], got"
          f" {self.edgeflow_strength}."
      )
    if self.batch_size is not None:
      base.validate_min_value(self.batch_size, 1, "batch_size")
    if self.neck_fade_max_weight <= self.neck_fade_min_weight:
      raise ValueError(
          "Expected neck_fade_max_weight > neck_fade_min_weight, got"
          f" ({self.neck_fade_min_weight}, {self.neck_fade_max_weight})."
      )

  @property
  def routing_keys(self) -> routing.RoutingKeyTree:
    return routing.collect_routing_keys(
        self,
        skip_fields=("gnm_np",),
    )

  def visualize(
      self,
      collection: collection_module.Collection,
      parameters: parameter_module.FittingParameters | None = None,
      *,
      canvas: base.CanvasArray | None = None,
  ) -> base.CanvasArray:
    """Renders studio-lit GNM overlays onto resolved canvases for all views."""
    resolved_parameters = pending.require(
        parameters, "GNMStudioVisualizer.visualize parameters"
    )
    if self.canvas_initializer is None:
      if canvas is None:
        raise ValueError(
            "GNMStudioVisualizer requires either a pre-initialized"
            " canvas or a non-None canvas_initializer."
        )
      background_images = base.validate_canvas(canvas, collection)
    else:
      background_images = self.resolve_canvas(
          collection,
          resolved_parameters,
          canvas,
          canvas_initializer=self.canvas_initializer,
      )

    gnm_parameters = _resolve_gnm_parameters(
        parameters=resolved_parameters,
        gnm_np=self.gnm_np,
        identity_key=self.identity_key,
        expression_key=self.expression_key,
        rotations_key=self.rotations_key,
        translation_key=self.translation_key,
    )
    camera_subpath = base.validate_key_root(self.camera_key, "parameters")
    camera = pending.require(
        resolved_parameters.get_by_path(camera_subpath),
        str(self.camera_key),
        camera_module.Camera,
    )
    collection_mask = self._resolve_mask(collection)
    num_people, num_frames, num_views = collection_mask.shape
    world_to_camera_jax, intrinsic_jax = camera.broadcast_to(
        (num_people, num_frames, num_views)
    ).get_opencv_matrices()
    world_to_camera = np.asarray(world_to_camera_jax, dtype=np.float32).copy()
    camera_matrix = np.asarray(intrinsic_jax, dtype=np.float32).copy()
    mean_focal_length = 0.5 * (
        camera_matrix[:, :, :, 0, 0] + camera_matrix[:, :, :, 1, 1]
    )
    camera_matrix[:, :, :, 0, 0] = mean_focal_length
    camera_matrix[:, :, :, 1, 1] = mean_focal_length
    camera_matrix[:, :, :, 0, 1] = 0.0

    is_shared_background = background_images.shape[0] == 1 and num_people > 1
    if is_shared_background:
      if not np.allclose(
          world_to_camera, world_to_camera[:1]
      ) or not np.allclose(camera_matrix, camera_matrix[:1]):
        raise ValueError(
            "Shared-scene rendering (canvas.shape[0] == 1 with num_people > 1)"
            " requires camera parameters to be shared across people."
        )

    if not np.any(collection_mask):
      return background_images.copy()

    parts, visible_triangles, cornea_triangles = _build_studio_part_geometries(
        self.gnm_np,
        use_edgeflow=self.use_edgeflow,
        edgeflow_strength=self.edgeflow_strength,
    )
    if not parts:
      return background_images.copy()

    fade_colors = _build_neck_fade_colors(
        self.gnm_np,
        min_weight=self.neck_fade_min_weight,
        max_weight=self.neck_fade_max_weight,
    )
    posed_vertices = _evaluate_posed_vertices(
        gnm_np=self.gnm_np,
        gnm_parameters=gnm_parameters,
        num_people=num_people,
        num_frames=num_frames,
        batch_size=self.batch_size,
        zero_rotation_joint_indices=self.zero_rotation_joint_indices,
    )

    height = int(background_images.shape[-3])
    width = int(background_images.shape[-2])
    output_canvas = background_images.copy()

    with gnm_mesh.set_render_device(self.device):
      part_bsdfs = {}
      for part in parts:
        bsdf_dict = dict(part.bsdf_dict)
        if part.texture_rgb is not None:
          bsdf_dict["base_color"] = {
              "type": "bitmap",
              "bitmap": mi.Bitmap(part.texture_rgb),
              "raw": True,
              "filter_type": "bilinear",
          }
        part_bsdfs[part.name] = mi.load_dict(bsdf_dict)
      alpha_white_bsdf = mi.load_dict({
          "type": "diffuse",
          "reflectance": {"type": "rgb", "value": [1.0, 1.0, 1.0]},
      })
      cornea_assets: _CorneaPassAssets | None = None
      if len(cornea_triangles) > 0:
        cornea_assets = _CorneaPassAssets(
            triangles=cornea_triangles,
            cornea_bsdf=mi.load_dict({
                "type": "principled",
                "base_color": {"type": "rgb", "value": [0.0, 0.0, 0.0]},
                "roughness": 0.015,
                "specular": 0.35,
                "clearcoat": 0.0,
            }),
            holdout_bsdf=mi.load_dict({
                "type": "diffuse",
                "reflectance": {"type": "rgb", "value": [0.0, 0.0, 0.0]},
            }),
        )

      if is_shared_background:
        active_frame_view = np.any(collection_mask, axis=0)
        f_indices, u_indices = np.nonzero(active_frame_view)
        for frame_index, view_index in zip(f_indices, u_indices):
          active_people = np.flatnonzero(
              collection_mask[:, frame_index, view_index]
          )
          camera_person = int(active_people[0])
          background_frame = output_canvas[0, frame_index, view_index]
          rendered_frame = self._render_single_frame(
              vertices_per_person=[
                  posed_vertices[int(p), frame_index] for p in active_people
              ],
              world_to_camera=world_to_camera[
                  camera_person, frame_index, view_index
              ],
              camera_to_image=camera_matrix[
                  camera_person, frame_index, view_index, :3, :3
              ],
              background_uint8=background_frame,
              image_size=(width, height),
              parts=parts,
              visible_triangles=visible_triangles,
              part_bsdfs=part_bsdfs,
              fade_colors=fade_colors,
              alpha_white_bsdf=alpha_white_bsdf,
              cornea_assets=cornea_assets,
          )
          output_canvas[0, frame_index, view_index] = rendered_frame
      else:
        p_indices, f_indices, u_indices = np.nonzero(collection_mask)
        for person_index, frame_index, view_index in zip(
            p_indices, f_indices, u_indices
        ):
          background_frame = output_canvas[
              person_index, frame_index, view_index
          ]
          rendered_frame = self._render_single_frame(
              vertices_per_person=[posed_vertices[person_index, frame_index]],
              world_to_camera=world_to_camera[
                  person_index, frame_index, view_index
              ],
              camera_to_image=camera_matrix[
                  person_index, frame_index, view_index, :3, :3
              ],
              background_uint8=background_frame,
              image_size=(width, height),
              parts=parts,
              visible_triangles=visible_triangles,
              part_bsdfs=part_bsdfs,
              fade_colors=fade_colors,
              alpha_white_bsdf=alpha_white_bsdf,
              cornea_assets=cornea_assets,
          )
          output_canvas[person_index, frame_index, view_index] = rendered_frame
    return output_canvas

  def _resolve_mask(
      self, collection: collection_module.Collection
  ) -> jt.Bool[np.ndarray, "P F U"]:
    """Resolves valid `(P, F, U)` boolean mask from `mask_key` or batch."""
    if self.mask_key is None:
      return np.ones(collection.batch_shape, dtype=bool)
    mask_value = self.resolve(self.mask_key, collection)
    if pending.is_pending(mask_value) or mask_value is None:
      return np.ones(collection.batch_shape, dtype=bool)
    return np.broadcast_to(
        np.asarray(mask_value, dtype=bool), collection.batch_shape
    )

  def _render_single_frame(
      self,
      *,
      vertices_per_person: Sequence[jt.Float[np.ndarray, "V 3"]],
      world_to_camera: jt.Float[np.ndarray, "4 4"],
      camera_to_image: jt.Float[np.ndarray, "3 3"],
      background_uint8: jt.UInt8[np.ndarray, "H W 3"],
      image_size: tuple[int, int],
      parts: tuple[_StudioPartGeometry, ...],
      visible_triangles: jt.Int[np.ndarray, "F_vis 3"],
      part_bsdfs: Mapping[str, "mi.BSDF"],
      fade_colors: jt.Float[np.ndarray, "V 3"],
      alpha_white_bsdf: "mi.BSDF",
      cornea_assets: _CorneaPassAssets | None = None,
  ) -> jt.UInt8[np.ndarray, "H W 3"]:
    """Renders one frame of studio-lit GNM mesh(es) and composites it."""
    width, height = image_size
    fov_x, offset_x, offset_y, to_world_mitsuba = (
        compute_mitsuba_sensor_parameters(
            world_to_camera, camera_to_image, image_size
        )
    )
    world_to_camera_opengl = (
        camera_conversions.OPENCV_TO_OPENGL @ world_to_camera
    )
    camera_to_world_opengl = np.linalg.inv(world_to_camera_opengl)
    camera_position = np.asarray(
        camera_to_world_opengl[:3, 3], dtype=np.float32
    )
    all_vertices = np.concatenate(vertices_per_person, axis=0)
    vertices_opengl = (
        all_vertices @ world_to_camera_opengl[:3, :3].T
        + world_to_camera_opengl[:3, 3]
    )
    mean_opengl = np.mean(vertices_opengl, axis=0)
    reference_center = np.array(_REFERENCE_FACE_CENTER_OPENGL, dtype=np.float32)
    face_offset_opengl = mean_opengl - reference_center

    def opengl_to_world(point_opengl: np.ndarray) -> list[float]:
      homogeneous = np.array(
          [point_opengl[0], point_opengl[1], point_opengl[2], 1.0],
          dtype=np.float32,
      )
      return (camera_to_world_opengl @ homogeneous)[:3].tolist()

    target_world = opengl_to_world(mean_opengl)
    camera_up_world = camera_to_world_opengl[:3, 1].tolist()
    path_integrator: dict[str, Any] = {
        "type": "path",
        "max_depth": 3,
        "hide_emitters": True,
    }
    use_albedo_denoise = self.denoise_strength > 0.0
    if use_albedo_denoise:
      integrator_dict: dict[str, Any] = {
          "type": "aov",
          "aovs": "albedo:albedo",
          "path_integrator": path_integrator,
      }
    else:
      integrator_dict = path_integrator
    studio_lights: dict[str, Any] = {}
    for light_name, light_spec in _DEFAULT_STUDIO_LIGHTS:
      offset = np.array(light_spec.offset_opengl, dtype=np.float32)
      studio_lights[light_name] = build_rect_area_light_dict(
          origin_world=opengl_to_world(offset + face_offset_opengl),
          target_world=target_world,
          width=light_spec.width,
          height=light_spec.height,
          energy_watts=light_spec.energy_watts,
          color=light_spec.color,
          up_vector=camera_up_world,
      )
    scene_dict: dict[str, Any] = {
        "type": "scene",
        "integrator": integrator_dict,
        **studio_lights,
    }
    holdout_meshes: list[tuple[np.ndarray, np.ndarray]] = []
    for mesh_index, vertices in enumerate(vertices_per_person):
      body_normals = compute_smooth_vertex_normals(
          vertices,
          visible_triangles,
      )
      holdout_faces: list[np.ndarray] = []
      for part in parts:
        part_triangles = part.triangles
        part_triangle_uvs = part.triangle_uvs
        if part.backface_cull_mask is not None:
          keep_mask = (~part.backface_cull_mask) | _camera_front_facing_mask(
              vertices, part.triangles, camera_position
          )
          part_triangles = part.triangles[keep_mask]
          if part_triangle_uvs is not None:
            part_triangle_uvs = part_triangle_uvs[keep_mask]
        if len(part_triangles) == 0:
          continue
        properties = mi.Properties()
        properties["bsdf"] = part_bsdfs[part.name]
        mesh_key = f"gnm_{mesh_index}_{part.name}"
        if part_triangle_uvs is not None:
          flat_indices = part_triangles.reshape(-1)
          part_vertices = vertices[flat_indices]
          part_normals = body_normals[flat_indices]
          part_uvs = part_triangle_uvs.reshape(-1, 2)
          part_faces = np.arange(flat_indices.size, dtype=np.int32).reshape(
              -1, 3
          )
          scene_dict[mesh_key] = render_gnm_mitsuba.create_mitsuba_mesh(
              vertices=part_vertices,
              faces=part_faces,
              texture_coordinates=part_uvs,
              vertex_normals=part_normals,
              properties=properties,
              flip_texture_coordinates=True,
          )
        elif part.vertex_colors is not None:
          scene_dict[mesh_key] = render_gnm_mitsuba.create_mitsuba_mesh(
              vertices=vertices,
              faces=part_triangles,
              vertex_normals=body_normals,
              vertex_colors=part.vertex_colors,
              properties=properties,
          )
        else:
          scene_dict[mesh_key] = render_gnm_mitsuba.create_mitsuba_mesh(
              vertices=vertices,
              faces=part_triangles,
              vertex_normals=body_normals,
              properties=properties,
          )
        if cornea_assets is not None:
          holdout_faces.append(part_triangles)
      if cornea_assets is not None and holdout_faces:
        holdout_meshes.append((vertices, np.concatenate(holdout_faces, axis=0)))

    sensor_dict: dict[str, Any] = {
        "type": "perspective",
        "fov": fov_x,
        "principal_point_offset_x": offset_x,
        "principal_point_offset_y": offset_y,
        "to_world": mi.ScalarTransform4f(to_world_mitsuba),
        "film": {
            "type": "hdrfilm",
            "width": width,
            "height": height,
            "pixel_format": "rgba",
            "rfilter": {"type": "gaussian", "stddev": 0.4},
        },
        "sampler": {"type": "multijitter", "sample_count": self.spp},
    }
    sensor = mi.load_dict(sensor_dict)
    scene = mi.load_dict(scene_dict)
    if use_albedo_denoise:
      mi.render(scene, sensor=sensor, spp=self.spp)
      splits = dict(sensor.film().bitmap().split())
      rendered_rgba = np.asarray(splits["<root>"], dtype=np.float32)
      albedo_raw = np.asarray(splits["albedo"], dtype=np.float32)[..., :3]
      # Area-light rectangles hit by primary rays in the AOV pass have zero
      # BSDF albedo while every GNM surface part has strictly positive albedo.
      # Keep raw RGB/albedo unsanitized until `_denoise_irradiance_with_albedo`
      # so its `np.isfinite` guards exclude non-finite pixels from percentile
      # scaling and specular peak preservation.
      safe_albedo_max = np.nan_to_num(
          albedo_raw, nan=0.0, posinf=1.0, neginf=0.0
      ).max(axis=-1, keepdims=True)
      is_emitter_hit = np.all(
          np.isfinite(albedo_raw), axis=-1, keepdims=True
      ) & (safe_albedo_max < 1e-6)
      rendered_coverage = np.where(
          is_emitter_hit, 0.0, _sanitize_coverage(rendered_rgba[..., 3:4])
      )
    else:
      rendered_rgba = np.asarray(
          mi.render(scene, sensor=sensor, spp=self.spp),
          dtype=np.float32,
      )
      albedo_raw = None
      rendered_coverage = _sanitize_coverage(rendered_rgba[..., 3:4])

    cornea_specular_linear = None
    if cornea_assets is not None:
      cornea_specular_linear = _render_cornea_specular(
          vertices_per_person=vertices_per_person,
          holdout_meshes=holdout_meshes,
          cornea_assets=cornea_assets,
          camera_position=camera_position,
          world_to_camera=world_to_camera,
          camera_to_image=camera_to_image,
          studio_lights=studio_lights,
          sensor_dict=sensor_dict,
      )

    if self.enable_neck_fade and len(visible_triangles) > 0:
      alpha_scene_dict: dict[str, Any] = {
          "type": "scene",
          "integrator": {
              "type": "gnm_half_lambert",
              "include_shading": False,
              "ambient_light": 0.0,
              "backface_culling": True,
          },
      }
      for mesh_idx, vertices in enumerate(vertices_per_person):
        # Pre-filter back-facing triangles out of the BVH so protruding
        # backfaces do not occlude front-facing surfaces behind them.
        front_visible = visible_triangles[
            _camera_front_facing_mask(
                vertices, visible_triangles, camera_position
            )
        ]
        if len(front_visible) == 0:
          continue
        alpha_properties = mi.Properties()
        alpha_properties["bsdf"] = alpha_white_bsdf
        alpha_scene_dict[f"alpha_mesh_{mesh_idx}"] = (
            render_gnm_mitsuba.create_mitsuba_mesh(
                vertices=vertices,
                faces=front_visible,
                vertex_colors=fade_colors,
                properties=alpha_properties,
            )
        )
      alpha_rgba = np.asarray(
          mi.render(mi.load_dict(alpha_scene_dict), sensor=sensor, spp=4),
          dtype=np.float32,
      )
      alpha_coverage = _sanitize_coverage(alpha_rgba[..., 3:4])
      alpha_fade = np.where(
          alpha_coverage > 1e-6,
          np.nan_to_num(alpha_rgba[..., 0:1], nan=0.0, posinf=1.0, neginf=0.0)
          / np.maximum(alpha_coverage, 1e-6),
          0.0,
      )
      composite_alpha = (
          np.power(np.clip(alpha_fade, 0.0, 1.0), _GAMMA_CORRECTION_EXPONENT)
          * alpha_coverage
      )
    else:
      composite_alpha = rendered_coverage

    rendered_linear_rgb = np.where(
        rendered_coverage > 1e-6,
        rendered_rgba[..., :3] / np.maximum(rendered_coverage, 1e-6),
        0.0,
    )
    if albedo_raw is not None:
      albedo_unpremultiplied = np.where(
          rendered_coverage > 1e-6,
          albedo_raw / np.maximum(rendered_coverage, 1e-6),
          0.0,
      )
      rendered_linear_rgb = _denoise_irradiance_with_albedo(
          rendered_linear_rgb,
          albedo_unpremultiplied,
          rendered_coverage,
          filter_strength=self.denoise_strength,
      )
    if cornea_specular_linear is not None:
      rendered_linear_rgb = rendered_linear_rgb + cornea_specular_linear
    safe_alpha = np.clip(
        np.nan_to_num(composite_alpha, nan=0.0, posinf=1.0, neginf=0.0),
        0.0,
        1.0,
    )
    safe_linear_rgb = np.clip(
        np.nan_to_num(rendered_linear_rgb, nan=0.0, posinf=1e4, neginf=0.0),
        0.0,
        1e4,
    )
    foreground_float = np.clip(
        np.nan_to_num(
            agx_tonemap(safe_linear_rgb),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ),
        0.0,
        1.0,
    )
    background_float = background_uint8.astype(np.float32) / 255.0
    composited = np.clip(
        foreground_float * safe_alpha + background_float * (1.0 - safe_alpha),
        0.0,
        1.0,
    )
    composited = np.nan_to_num(composited, nan=0.0, posinf=1.0, neginf=0.0)
    return (composited * 255.0 + 0.5).astype(np.uint8)


def _compute_cornea_crop_window(
    cornea_vertices: jt.Float[np.ndarray, "V_cornea 3"],
    world_to_camera: jt.Float[np.ndarray, "4 4"],
    camera_to_image: jt.Float[np.ndarray, "3 3"],
    image_size: tuple[int, int],
) -> tuple[int, int, int, int] | None:
  """Returns padded `(x0, y0, width, height)` for projected corneas, or None."""
  width, height = image_size
  vertices_camera = (
      cornea_vertices @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
  )
  depths = vertices_camera[:, 2]
  if np.all(depths <= 1e-4):
    return None
  if np.any(depths <= 1e-4):
    return (0, 0, width, height)
  projected = (vertices_camera @ camera_to_image.T)[:, :2] / depths[:, None]
  low = np.maximum(np.floor(projected.min(axis=0)).astype(int) - 4, 0)
  high = np.minimum(
      np.ceil(projected.max(axis=0)).astype(int) + 4, [width, height]
  )
  if np.any(high <= low):
    return None
  return (
      int(low[0]),
      int(low[1]),
      int(high[0] - low[0]),
      int(high[1] - low[1]),
  )


def _render_cornea_specular(
    *,
    vertices_per_person: Sequence[jt.Float[np.ndarray, "V 3"]],
    holdout_meshes: Sequence[tuple[np.ndarray, np.ndarray]],
    cornea_assets: _CorneaPassAssets,
    camera_position: jt.Float[np.ndarray, "3"],
    world_to_camera: jt.Float[np.ndarray, "4 4"],
    camera_to_image: jt.Float[np.ndarray, "3 3"],
    studio_lights: Mapping[str, Any],
    sensor_dict: Mapping[str, Any],
) -> jt.Float[np.ndarray, "H W 3"] | None:
  """Renders additive linear HDR corneal catchlights over a cropped window."""
  front_corneas = []
  for mesh_index, vertices in enumerate(vertices_per_person):
    front_faces = cornea_assets.triangles[
        _camera_front_facing_mask(
            vertices, cornea_assets.triangles, camera_position
        )
    ]
    if len(front_faces) > 0:
      front_corneas.append((mesh_index, vertices, front_faces))
  if not front_corneas:
    return None

  film = sensor_dict["film"]
  width, height = int(film["width"]), int(film["height"])
  cornea_vertices = np.concatenate(
      [vertices[np.unique(faces)] for _, vertices, faces in front_corneas],
      axis=0,
  )
  crop_window = _compute_cornea_crop_window(
      cornea_vertices, world_to_camera, camera_to_image, (width, height)
  )
  if crop_window is None:
    return None

  scene_dict: dict[str, Any] = {
      "type": "scene",
      "integrator": {"type": "path", "max_depth": 2, "hide_emitters": True},
      **studio_lights,
  }
  for mesh_index, vertices, front_faces in front_corneas:
    properties = mi.Properties()
    properties["bsdf"] = cornea_assets.cornea_bsdf
    scene_dict[f"cornea_{mesh_index}"] = render_gnm_mitsuba.create_mitsuba_mesh(
        vertices=vertices,
        faces=front_faces,
        vertex_normals=compute_smooth_vertex_normals(
            vertices, cornea_assets.triangles
        ),
        properties=properties,
    )
  for mesh_index, (vertices, faces) in enumerate(holdout_meshes):
    properties = mi.Properties()
    properties["bsdf"] = cornea_assets.holdout_bsdf
    scene_dict[f"holdout_{mesh_index}"] = (
        render_gnm_mitsuba.create_mitsuba_mesh(
            vertices=vertices, faces=faces, properties=properties
        )
    )

  crop_x, crop_y, crop_width, crop_height = crop_window
  cornea_sensor = mi.load_dict({
      **sensor_dict,
      "film": {
          **film,
          "crop_offset_x": crop_x,
          "crop_offset_y": crop_y,
          "crop_width": crop_width,
          "crop_height": crop_height,
      },
  })
  cornea_rgba = np.asarray(
      mi.render(
          mi.load_dict(scene_dict),
          sensor=cornea_sensor,
          spp=sensor_dict["sampler"]["sample_count"],
      ),
      dtype=np.float32,
  )
  cornea_linear = np.zeros((height, width, 3), dtype=np.float32)
  cornea_linear[crop_y : crop_y + crop_height, crop_x : crop_x + crop_width] = (
      np.clip(
          np.nan_to_num(cornea_rgba[..., :3], nan=0.0, posinf=1e4, neginf=0.0),
          0.0,
          1e4,
      )
  )
  return cornea_linear


def _skin_chunk(
    *,
    gnm_np: gnm_numpy.GNM,
    chunk: parameter_module.GNMParameterBatch,
    zero_rotation_joint_indices: Sequence[int] | None,
) -> jt.Float[np.ndarray, "B V 3"]:
  """Applies optional rotation zeroing and evaluates `gnm_np` skinning."""
  rotations_input = chunk["rotations"]
  if zero_rotation_joint_indices:
    rotations_input = np.array(rotations_input, copy=True)
    rotations_input[:, list(zero_rotation_joint_indices), :] = 0.0
  return np.asarray(
      gnm_np(
          identity=chunk["identity"],
          expression=chunk["expression"],
          rotations=rotations_input,
          translation=chunk["translation"],
      ),
      dtype=np.float32,
  )


def _evaluate_posed_vertices(
    *,
    gnm_np: gnm_numpy.GNM,
    gnm_parameters: parameter_module.GNMParameters,
    num_people: int,
    num_frames: int,
    batch_size: int | None,
    zero_rotation_joint_indices: Sequence[int] | None,
) -> jt.Float[np.ndarray, "P F V 3"]:
  """Evaluates posed 3D GNM vertices across `(P, F)` in batches."""
  parameters_per_frame = gnm_parameters[:, :num_frames, :].broadcast_to(
      (num_people, num_frames, 1)
  )
  vertex_chunks = [
      _skin_chunk(
          gnm_np=gnm_np,
          chunk=chunk,
          zero_rotation_joint_indices=zero_rotation_joint_indices,
      )
      for chunk in parameter_module.iter_parameter_batches(
          parameters_per_frame, batch_size=batch_size
      )
  ]
  return np.concatenate(vertex_chunks, axis=0).reshape(
      num_people, num_frames, gnm_np.num_vertices, 3
  )


def _resolve_parameter_by_key(
    *,
    parameters: parameter_module.FittingParameters,
    key: routing.Key[parameter_container.Parameter] | None,
    fallback: parameter_container.Parameter,
) -> parameter_container.Parameter:
  """Resolves an optional `Parameter` by routing key or returns `fallback`."""
  if key is None:
    return fallback
  subpath = base.validate_key_root(key, "parameters")
  return pending.require(
      parameters.get_by_path(subpath),
      str(key),
      parameter_container.Parameter,
  )


def _resolve_gnm_parameters(
    *,
    parameters: parameter_module.FittingParameters,
    gnm_np: gnm_numpy.GNM,
    identity_key: routing.Key[parameter_container.Parameter] | None,
    expression_key: routing.Key[parameter_container.Parameter] | None,
    rotations_key: routing.Key[parameter_container.Parameter] | None,
    translation_key: routing.Key[parameter_container.Parameter] | None,
) -> parameter_module.GNMParameters:
  """Resolves individual GNM parameter fields into a `GNMParameters` object."""
  global_sharing = parameter_container.ParameterSharing.GLOBAL
  identity = _resolve_parameter_by_key(
      parameters=parameters,
      key=identity_key,
      fallback=parameter_container.Parameter.create(
          jnp.zeros((1, 1, 1, gnm_np.identity_dim), dtype=jnp.float32),
          sharing=global_sharing,
          semantic_rank=1,
      ),
  )
  expression = _resolve_parameter_by_key(
      parameters=parameters,
      key=expression_key,
      fallback=parameter_container.Parameter.create(
          jnp.zeros((1, 1, 1, gnm_np.expression_dim), dtype=jnp.float32),
          sharing=global_sharing,
          semantic_rank=1,
      ),
  )
  rotations = _resolve_parameter_by_key(
      parameters=parameters,
      key=rotations_key,
      fallback=parameter_container.Parameter.create(
          jnp.zeros((1, 1, 1, gnm_np.num_joints, 3), dtype=jnp.float32),
          sharing=global_sharing,
          semantic_rank=2,
      ),
  )
  translation = _resolve_parameter_by_key(
      parameters=parameters,
      key=translation_key,
      fallback=parameter_container.Parameter.create(
          jnp.zeros((1, 1, 1, 3), dtype=jnp.float32),
          sharing=global_sharing,
          semantic_rank=1,
      ),
  )
  return parameter_module.GNMParameters.create(
      identity=identity,
      expression=expression,
      rotations=rotations,
      translation=translation,
  )
