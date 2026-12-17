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

"""OpenXR-driven riggable avatar visualizer using NumPy LBS and Mitsuba."""

import base64
from collections.abc import Sequence
import dataclasses
import math
import os
import pathlib
import tempfile
from typing import Any, TYPE_CHECKING
from urllib import parse as urllib_parse

import cv2
from etils import epath
from gnm import gnm_specs
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as parameter_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.visualization import base
from gnm.prediction.fitter.visualization import gnm_mesh
from gnm.prediction.fitter.visualization import gnm_studio
from gnm.shape import gnm_shape_specs
from gnm.shape.conversion.openxr import openxr_conversion
from gnm.shape.visualization import render_gnm_mitsuba
import immutabledict
import jaxtyping as jt
import mitsuba as mi
import numpy as np
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
  import pygltflib.lib as gltflib  # pylint: disable=import-outside-toplevel
else:
  try:
    import pygltflib.lib as gltflib  # pylint: disable=import-outside-toplevel
  except ModuleNotFoundError:
    import pygltflib as gltflib  # pylint: disable=import-outside-toplevel

_DEFAULT_STUDIO_BACKGROUND_RGB: tuple[int, int, int] = (240, 242, 245)
_DEFAULT_WORLD_RADIANCE: tuple[float, float, float] = (0.46, 0.47, 0.49)
_DEFAULT_FOCAL_LENGTH_MM: float = 88.0
_MAX_EYE_YAW_RADIANS: float = math.radians(28.0)
_MAX_EYE_PITCH_RADIANS: float = math.radians(16.0)
_NECK_ROTATION_FRACTIONS: tuple[float, float, float] = (0.20, 0.30, 0.50)

# glTF defines +Y up and +Z forward; Mitsuba studio scenes use +Z up and -Y
# forward. Rotating +90 deg around +X maps (+X, +Y, +Z) -> (+X, -Z, +Y).
_R_GLTF_TO_WORLD: tuple[tuple[float, float, float], ...] = (
    (1.0, 0.0, 0.0),
    (0.0, 0.0, -1.0),
    (0.0, 1.0, 0.0),
)

_GLTF_COMPONENT_DTYPES = immutabledict.immutabledict({
    gltflib.BYTE: np.dtype(np.int8),
    gltflib.UNSIGNED_BYTE: np.dtype(np.uint8),
    gltflib.SHORT: np.dtype(np.int16),
    gltflib.UNSIGNED_SHORT: np.dtype(np.uint16),
    gltflib.UNSIGNED_INT: np.dtype(np.uint32),
    gltflib.FLOAT: np.dtype(np.float32),
})

_GLTF_ACCESSOR_WIDTHS = immutabledict.immutabledict({
    gltflib.SCALAR: 1,
    gltflib.VEC2: 2,
    gltflib.VEC3: 3,
    gltflib.VEC4: 4,
    gltflib.MAT2: 4,
    gltflib.MAT3: 9,
    gltflib.MAT4: 16,
})

# Canonical 68 XR_ANDROID_face_tracking names matching OpenXRConversion output.
_OPENXR_EXPRESSION_NAMES: tuple[str, ...] = (
    "BrowLowererL",
    "BrowLowererR",
    "CheekPuffL",
    "CheekPuffR",
    "CheekRaiserL",
    "CheekRaiserR",
    "CheekSuckL",
    "CheekSuckR",
    "ChinRaiserB",
    "ChinRaiserT",
    "DimplerL",
    "DimplerR",
    "EyesClosedL",
    "EyesClosedR",
    "EyesLookDownL",
    "EyesLookDownR",
    "EyesLookLeftL",
    "EyesLookLeftR",
    "EyesLookRightL",
    "EyesLookRightR",
    "EyesLookUpL",
    "EyesLookUpR",
    "InnerBrowRaiserL",
    "InnerBrowRaiserR",
    "JawDrop",
    "JawSidewaysLeft",
    "JawSidewaysRight",
    "JawThrust",
    "LidTightenerL",
    "LidTightenerR",
    "LipCornerDepressorL",
    "LipCornerDepressorR",
    "LipCornerPullerL",
    "LipCornerPullerR",
    "LipFunnelerLB",
    "LipFunnelerLT",
    "LipFunnelerRB",
    "LipFunnelerRT",
    "LipPressorL",
    "LipPressorR",
    "LipPuckerL",
    "LipPuckerR",
    "LipStretcherL",
    "LipStretcherR",
    "LipSuckLB",
    "LipSuckLT",
    "LipSuckRB",
    "LipSuckRT",
    "LipTightenerL",
    "LipTightenerR",
    "LipsToward",
    "LowerLipDepressorL",
    "LowerLipDepressorR",
    "MouthLeft",
    "MouthRight",
    "NoseWrinklerL",
    "NoseWrinklerR",
    "OuterBrowRaiserL",
    "OuterBrowRaiserR",
    "UpperLidRaiserL",
    "UpperLidRaiserR",
    "UpperLipRaiserL",
    "UpperLipRaiserR",
    "TongueOut",
    "TongueTipAlveolar",
    "TongueTipInterdental",
    "TongueFrontDorsalPalate",
    "TongueMidDorsalPalate",
)

_OPENXR_NORMALIZED_TO_INDEX = immutabledict.immutabledict({
    name.lower().replace("_", ""): idx
    for idx, name in enumerate(_OPENXR_EXPRESSION_NAMES)
})

_DEFAULT_BONE_NAMES: tuple[str, ...] = (
    "cn_neckBase_jnt",
    "cn_neckMid_jnt",
    "cn_head_jnt",
    "lf_eye_jnt",
    "rt_eye_jnt",
)

# Priority-ordered substring tuples per bone slot for mapping varied rigs.
_BONE_SLOT_PATTERNS: tuple[tuple[str, ...], ...] = (
    ("cn_neckbase_jnt", "neck_base", "neckbase", "neck_01", "neck01"),
    ("cn_neckmid_jnt", "neck_mid", "neckmid", "neck_02", "neck02", "neck"),
    ("cn_head_jnt", "m_head", "head"),
    (
        "lf_eye_jnt",
        "l_eye",
        "eye_l",
        "left_eye",
        "lefteye",
        "eyeball_l",
        "l_eyeball",
    ),
    (
        "rt_eye_jnt",
        "r_eye",
        "eye_r",
        "right_eye",
        "righteye",
        "eyeball_r",
        "r_eyeball",
    ),
)

_IGNORED_BONE_SUFFIXES: tuple[str, ...] = ("_end", "headtop", "effector")


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class AvatarSubmesh:
  """Per-material indexed triangle subset sharing deformed avatar vertices.

  Attributes:
    vertex_indices: Indices into the deformed rig vertex array `(V_sub,)`.
    uv: Per-submesh-vertex UV coordinates of shape `(V_sub, 2)`.
    triangles: Triangle connectivity indices `(F_sub, 3)` into `vertex_indices`.
  """

  vertex_indices: jt.Int[np.ndarray, "V_sub"]
  uv: jt.Float[np.ndarray, "V_sub 2"]
  triangles: jt.Int[np.ndarray, "F_sub 3"]


@dataclasses.dataclass(frozen=True, kw_only=True)
class AvatarMaterial:
  """Principled material properties and optional texture sources.

  Attributes:
    base_color: Linear RGB color multiplier of shape `(3,)`.
    roughness: Principled surface roughness scalar in `[0, 1]`.
    specular: Principled specular intensity scalar in `[0, 1]`.
    albedo_path: Optional path to base color PNG texture.
    normal_path: Optional path to tangent-space normal map PNG texture.
    albedo_bytes: Optional encoded PNG/JPEG bytes for base color texture.
    normal_bytes: Optional encoded PNG/JPEG bytes for tangent-space normal map.
  """

  base_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
  roughness: float = 0.5
  specular: float = 0.25
  albedo_path: pathlib.Path | None = None
  normal_path: pathlib.Path | None = None
  albedo_bytes: bytes | None = None
  normal_bytes: bytes | None = None


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class OpenXRAvatarBundle:
  """Loaded OpenXR blendshape and linear-blend-skinning avatar rig bundle.

  Attributes:
    rest_vertices: Neutral rest vertices `(V, 3)` in meters.
    shape_deltas: Blendshape displacement basis `(B, V, 3)`.
    openxr_names: Ordered OpenXR blendshape names corresponding to axis 0 of
      `shape_deltas`.
    bone_pivots: Joint pivot positions `(J_bone, 3)` in world space.
    bone_parents: Parent bone indices `(J_bone,)` (`-1` for hierarchy roots).
    armature_rotation: Orthonormal `3 x 3` transform from armature local axes to
      world axes.
    active_weights: Skinning weights `(V, J_bone)` for driven hierarchy bones.
    rest_weights: Remainder static torso weight `(V, 1)`.
    target_z: Vertical camera look-at coordinate in world meters.
    z_max: Maximum vertex height used to anchor studio lights.
    focal_length_mm: Canonical full-frame camera lens focal length in mm.
    materials: Ordered `AvatarMaterial` definitions.
    submeshes: Ordered `AvatarSubmesh` geometry partitions matching `materials`.
  """

  rest_vertices: jt.Float[np.ndarray, "V 3"]
  shape_deltas: jt.Float[np.ndarray, "B V 3"]
  openxr_names: tuple[str, ...]
  bone_pivots: jt.Float[np.ndarray, "J_bone 3"]
  bone_parents: jt.Int[np.ndarray, "J_bone"]
  armature_rotation: jt.Float[np.ndarray, "3 3"]
  active_weights: jt.Float[np.ndarray, "V J_bone"]
  rest_weights: jt.Float[np.ndarray, "V 1"]
  target_z: float
  z_max: float
  focal_length_mm: float
  materials: tuple[AvatarMaterial, ...]
  submeshes: tuple[AvatarSubmesh, ...]


_REQUIRED_RIG_KEYS: tuple[str, ...] = (
    "v_rest",
    "shape_deltas",
    "oxr_names",
    "bone_pivots",
    "bone_parents",
    "arm_rot",
    "w_active",
    "w_rest",
    "target_z",
    "z_max",
    "lens",
    "num_mats",
    "mat_colors",
    "mat_roughness",
    "mat_specular",
    "mat_albedo_files",
    "mat_bump_files",
)


def _resolve_contained_file(
    base_dir: pathlib.Path,
    relative_name: str,
    *,
    label: str,
) -> pathlib.Path:
  """Resolves `relative_name` inside `base_dir`, rejecting traversal/escapes."""
  if not relative_name or "\x00" in relative_name or "\\" in relative_name:
    raise ValueError(f"Invalid {label} path: {relative_name!r}.")
  pure = pathlib.PurePosixPath(relative_name)
  candidate_rel = pathlib.Path(relative_name)
  if pure.is_absolute() or candidate_rel.is_absolute() or ".." in pure.parts:
    raise ValueError(
        f"Expected {label} to be a relative path within {base_dir}, got"
        f" {relative_name!r}."
    )
  candidate = base_dir / candidate_rel
  resolved = candidate.resolve(strict=False)
  if not resolved.is_relative_to(base_dir):
    raise ValueError(
        f"Avatar {label} path {relative_name!r} escapes bundle directory"
        f" {base_dir}."
    )
  if not resolved.exists():
    raise FileNotFoundError(f"Avatar {label} file does not exist: {candidate}")
  if not resolved.is_file():
    raise ValueError(f"Avatar {label} path is not a regular file: {resolved}")
  return resolved


def _require_finite_array(
    array: np.ndarray, *, name: str, expected_ndim: int
) -> np.ndarray:
  """Validates array rank and finiteness."""
  if array.ndim != expected_ndim:
    raise ValueError(
        f"Expected {name} to have ndim={expected_ndim}, got shape"
        f" {array.shape}."
    )
  if not np.all(np.isfinite(array)):
    raise ValueError(f"Expected {name} to contain only finite values.")
  return array


def load_openxr_avatar_bundle(
    bundle_directory: str | os.PathLike[str],
    *,
    rig_filename: str | None = None,
) -> OpenXRAvatarBundle:
  """Loads an OpenXR avatar bundle from a `.glb`/`.gltf` file or `.npz` dir.

  Args:
    bundle_directory: Either a path to a `.glb`/`.gltf` file or a local
      filesystem directory containing a single exported `.npz` rig archive and
      texture files.
    rig_filename: Optional relative filename of the `.npz` file inside
      `bundle_directory` when loading a directory bundle; when omitted, picks
      the single `.npz` archive in that directory.

  Returns:
    Populated `OpenXRAvatarBundle`.

  Raises:
    FileNotFoundError: If `bundle_directory`, rig archive, or referenced texture
      file does not exist.
    ValueError: If paths escape `bundle_directory`, no unique `.npz` rig file is
      found when `rig_filename` is omitted, rig arrays fail schema, finiteness,
      or index-bounds validation, or a `.glb`/`.gltf` asset contains invalid
      geometry.
  """
  path_str = str(bundle_directory)
  if path_str.lower().endswith((".glb", ".gltf")):
    return load_openxr_avatar_glb(bundle_directory)

  directory_path = pathlib.Path(bundle_directory)
  if not directory_path.is_dir():
    raise FileNotFoundError(
        f"Avatar bundle directory does not exist: {directory_path}"
    )
  base_dir = directory_path.resolve(strict=True)

  if rig_filename is not None:
    rig_path = _resolve_contained_file(base_dir, rig_filename, label="rig")
  else:
    candidates = sorted(base_dir.glob("*.npz"))
    if len(candidates) != 1:
      raise ValueError(
          "Expected exactly one .npz rig archive in"
          f" {base_dir}, found {len(candidates)}."
      )
    rig_path = _resolve_contained_file(
        base_dir, candidates[0].name, label="rig"
    )

  with np.load(rig_path, allow_pickle=False) as rig:
    missing_keys = [key for key in _REQUIRED_RIG_KEYS if key not in rig]
    if missing_keys:
      raise ValueError(
          f"Avatar rig archive {rig_path} is missing keys: {missing_keys}."
      )

    rest_vertices = _require_finite_array(
        np.asarray(rig["v_rest"], dtype=np.float32),
        name="v_rest",
        expected_ndim=2,
    )
    num_vertices = int(rest_vertices.shape[0])
    if num_vertices < 1 or rest_vertices.shape[1] != 3:
      raise ValueError(
          f"Expected v_rest shape (V>=1, 3), got {rest_vertices.shape}."
      )

    shape_deltas = _require_finite_array(
        np.asarray(rig["shape_deltas"], dtype=np.float32),
        name="shape_deltas",
        expected_ndim=3,
    )
    if shape_deltas.shape[1] != num_vertices or shape_deltas.shape[2] != 3:
      raise ValueError(
          f"Expected shape_deltas shape (B, {num_vertices}, 3), got"
          f" {shape_deltas.shape}."
      )
    openxr_names = tuple(str(name) for name in np.asarray(rig["oxr_names"]))
    if len(openxr_names) != shape_deltas.shape[0]:
      raise ValueError(
          f"Expected {shape_deltas.shape[0]} oxr_names, got"
          f" {len(openxr_names)}."
      )

    bone_pivots = _require_finite_array(
        np.asarray(rig["bone_pivots"], dtype=np.float32),
        name="bone_pivots",
        expected_ndim=2,
    )
    num_bones = int(bone_pivots.shape[0])
    if bone_pivots.shape[1] != 3:
      raise ValueError(
          f"Expected bone_pivots shape (J, 3), got {bone_pivots.shape}."
      )
    bone_parents = np.asarray(rig["bone_parents"], dtype=np.int32)
    if bone_parents.ndim != 1 or bone_parents.shape[0] != num_bones:
      raise ValueError(
          f"Expected bone_parents shape ({num_bones},), got"
          f" {bone_parents.shape}."
      )
    for bone_index, parent_index in enumerate(bone_parents.tolist()):
      if parent_index != -1 and not (0 <= parent_index < bone_index):
        raise ValueError(
            f"Invalid bone_parents[{bone_index}]={parent_index}; expected -1"
            f" or 0 <= parent < {bone_index}."
        )

    armature_rotation = _require_finite_array(
        np.asarray(rig["arm_rot"], dtype=np.float32),
        name="arm_rot",
        expected_ndim=2,
    )
    if armature_rotation.shape != (3, 3):
      raise ValueError(
          f"Expected arm_rot shape (3, 3), got {armature_rotation.shape}."
      )

    active_weights = _require_finite_array(
        np.asarray(rig["w_active"], dtype=np.float32),
        name="w_active",
        expected_ndim=2,
    )
    if active_weights.shape != (num_vertices, num_bones):
      raise ValueError(
          f"Expected w_active shape ({num_vertices}, {num_bones}), got"
          f" {active_weights.shape}."
      )
    rest_weights = _require_finite_array(
        np.asarray(rig["w_rest"], dtype=np.float32),
        name="w_rest",
        expected_ndim=2,
    )
    if rest_weights.shape != (num_vertices, 1):
      raise ValueError(
          f"Expected w_rest shape ({num_vertices}, 1), got"
          f" {rest_weights.shape}."
      )

    target_z = float(rig["target_z"])
    z_max = float(rig["z_max"])
    focal_length_mm = float(rig["lens"])
    if not (
        math.isfinite(target_z)
        and math.isfinite(z_max)
        and math.isfinite(focal_length_mm)
    ):
      raise ValueError(
          "Expected finite target_z, z_max, and lens scalars, got"
          f" ({target_z}, {z_max}, {focal_length_mm})."
      )
    if focal_length_mm <= 0.0:
      raise ValueError(f"Expected lens > 0.0, got {focal_length_mm}.")

    num_materials = int(rig["num_mats"])
    if num_materials < 0:
      raise ValueError(f"Expected num_mats >= 0, got {num_materials}.")
    mat_colors = _require_finite_array(
        np.asarray(rig["mat_colors"], dtype=np.float32),
        name="mat_colors",
        expected_ndim=2,
    )
    mat_roughness = _require_finite_array(
        np.asarray(rig["mat_roughness"], dtype=np.float32),
        name="mat_roughness",
        expected_ndim=1,
    )
    mat_specular = _require_finite_array(
        np.asarray(rig["mat_specular"], dtype=np.float32),
        name="mat_specular",
        expected_ndim=1,
    )
    mat_albedo_files = np.asarray(rig["mat_albedo_files"])
    mat_bump_files = np.asarray(rig["mat_bump_files"])
    if (
        mat_colors.shape != (num_materials, 3)
        or mat_roughness.shape != (num_materials,)
        or mat_specular.shape != (num_materials,)
        or mat_albedo_files.shape != (num_materials,)
        or mat_bump_files.shape != (num_materials,)
    ):
      raise ValueError(
          f"Material metadata arrays do not match num_mats={num_materials}."
      )

    materials: list[AvatarMaterial] = []
    submeshes: list[AvatarSubmesh] = []
    for material_index in range(num_materials):
      raw_color = mat_colors[material_index]
      color = (
          float(raw_color[0]),
          float(raw_color[1]),
          float(raw_color[2]),
      )
      albedo_name = str(mat_albedo_files[material_index])
      normal_name = str(mat_bump_files[material_index])
      if albedo_name:
        albedo_path = _resolve_contained_file(
            base_dir,
            albedo_name,
            label=f"mat_albedo_files[{material_index}]",
        )
      else:
        albedo_path = None
      if normal_name:
        normal_path = _resolve_contained_file(
            base_dir,
            normal_name,
            label=f"mat_bump_files[{material_index}]",
        )
      else:
        normal_path = None
      materials.append(
          AvatarMaterial(
              base_color=color,
              roughness=float(mat_roughness[material_index]),
              specular=float(mat_specular[material_index]),
              albedo_path=albedo_path,
              normal_path=normal_path,
          )
      )

      vi_key = f"m{material_index}_orig_vi"
      uv_key = f"m{material_index}_uv"
      tris_key = f"m{material_index}_tris"
      for sub_key in (vi_key, uv_key, tris_key):
        if sub_key not in rig:
          raise ValueError(
              f"Avatar rig archive {rig_path} is missing submesh key"
              f" {sub_key!r}."
          )
      vertex_indices = np.asarray(rig[vi_key], dtype=np.int32)
      if vertex_indices.ndim != 1:
        raise ValueError(
            f"Expected {vi_key} to be 1D, got shape {vertex_indices.shape}."
        )
      num_sub_vertices = int(vertex_indices.shape[0])
      if num_sub_vertices > 0 and (
          int(vertex_indices.min()) < 0
          or int(vertex_indices.max()) >= num_vertices
      ):
        raise ValueError(
            f"{vi_key} indices out of bounds for V={num_vertices}."
        )
      uv = _require_finite_array(
          np.asarray(rig[uv_key], dtype=np.float32),
          name=uv_key,
          expected_ndim=2,
      )
      if uv.shape != (num_sub_vertices, 2):
        raise ValueError(
            f"Expected {uv_key} shape ({num_sub_vertices}, 2), got {uv.shape}."
        )
      triangles = np.asarray(rig[tris_key], dtype=np.int32)
      if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError(
            f"Expected {tris_key} shape (F_sub, 3), got {triangles.shape}."
        )
      if triangles.size > 0 and (
          int(triangles.min()) < 0 or int(triangles.max()) >= num_sub_vertices
      ):
        raise ValueError(
            f"{tris_key} indices out of bounds for V_sub={num_sub_vertices}."
        )
      submeshes.append(
          AvatarSubmesh(
              vertex_indices=vertex_indices,
              uv=uv,
              triangles=triangles,
          )
      )

    return OpenXRAvatarBundle(
        rest_vertices=rest_vertices,
        shape_deltas=shape_deltas,
        openxr_names=openxr_names,
        bone_pivots=bone_pivots,
        bone_parents=bone_parents,
        armature_rotation=armature_rotation,
        active_weights=active_weights,
        rest_weights=rest_weights,
        target_z=target_z,
        z_max=z_max,
        focal_length_mm=focal_length_mm,
        materials=tuple(materials),
        submeshes=tuple(submeshes),
    )


def _normalize_openxr_name(name: str) -> str:
  """Normalizes OpenXR blendshape names across PascalCase and snake_case."""
  return name.strip().lower().replace("_", "")


def align_openxr_weights(
    raw_openxr: jt.Float[np.ndarray, "F D"],
    target_names: Sequence[str],
    *,
    source_names: Sequence[str] | None = None,
) -> jt.Float[np.ndarray, "F B"]:
  """Aligns `raw_openxr` channels to `target_names`.

  When `source_names` is provided, channels are matched case-insensitively
  ignoring underscores (supporting both `EyesClosedL` and `eyes_closed_l`),
  handling subsets and arbitrary channel orderings. When `source_names` is
  `None`, requires `raw_openxr.shape[1] == len(target_names)` so mismatched
  bundles fail loudly instead of silently misindexing blendshapes.

  Args:
    raw_openxr: Source OpenXR expression weights of shape `(F, D)`.
    target_names: Target avatar bundle OpenXR blendshape names of length `B`.
    source_names: Optional ordered names of the `D` source channels.

  Returns:
    Float32 array of shape `(F, B)` aligned to `target_names`.

  Raises:
    ValueError: If `raw_openxr` is not 2D, `len(source_names) != D`, or
      `source_names` is `None` and `D != len(target_names)`.
  """
  weights = np.asarray(raw_openxr, dtype=np.float32)
  if weights.ndim != 2:
    raise ValueError(
        f"Expected 2D OpenXR weights of shape (F, D), got {weights.shape}."
    )
  if source_names is not None:
    if len(source_names) != weights.shape[1]:
      raise ValueError(
          f"Expected len(source_names) == {weights.shape[1]}, got"
          f" {len(source_names)}."
      )
    source_index = {
        _normalize_openxr_name(name): idx
        for idx, name in enumerate(source_names)
    }
    aligned = np.zeros((weights.shape[0], len(target_names)), dtype=np.float32)
    for target_idx, target_name in enumerate(target_names):
      src_idx = source_index.get(_normalize_openxr_name(target_name))
      if src_idx is not None:
        aligned[:, target_idx] = weights[:, src_idx]
    return aligned

  if weights.shape[1] != len(target_names):
    raise ValueError(
        f"OpenXR weight channel count ({weights.shape[1]}) does not match"
        f" bundle.openxr_names ({len(target_names)}); provide source_names"
        " to align subset or reordered channels."
    )
  return weights


def _decode_data_uri(uri: str) -> bytes:
  """Decodes a base64 `data:` URI payload into raw bytes."""
  header, sep, payload = uri.partition(",")
  if not sep or ";base64" not in header.lower():
    raise ValueError(f"Unsupported non-base64 glTF data URI: {header!r}.")
  return base64.b64decode(payload)


def _resolve_safe_relative_path(
    base_dir: epath.Path,
    uri: str,
) -> epath.Path:
  """Resolves a relative glTF URI inside `base_dir`, rejecting traversal."""
  if not uri or "\x00" in uri or "\\" in uri:
    raise ValueError(f"Unsafe external glTF URI outside asset root: {uri!r}.")
  parsed = urllib_parse.urlsplit(uri)
  if parsed.scheme or parsed.netloc:
    raise ValueError(f"Unsafe external glTF URI outside asset root: {uri!r}.")
  unquoted = urllib_parse.unquote(parsed.path)
  if not unquoted or "\x00" in unquoted or "\\" in unquoted:
    raise ValueError(f"Unsafe external glTF URI outside asset root: {uri!r}.")
  posix_rel = pathlib.PurePosixPath(unquoted)
  win_rel = pathlib.PureWindowsPath(unquoted)
  if (
      posix_rel.is_absolute()
      or win_rel.is_absolute()
      or bool(win_rel.drive)
      or ".." in posix_rel.parts
      or ".." in win_rel.parts
  ):
    raise ValueError(f"Unsafe external glTF URI outside asset root: {uri!r}.")
  if not urllib_parse.urlsplit(str(base_dir)).scheme:
    base_local = pathlib.Path(os.fspath(base_dir)).resolve(strict=False)
    resolved_local = (base_local / unquoted).resolve(strict=False)
    if not resolved_local.is_relative_to(base_local):
      raise ValueError(f"Unsafe external glTF URI outside asset root: {uri!r}.")
    return epath.Path(resolved_local)
  return base_dir / unquoted


def _get_gltf_buffer_view(
    gltf: gltflib.GLTF2,
    view_index: int,
) -> gltflib.BufferView:
  """Returns validated `gltf.bufferViews[view_index]`."""
  views = gltf.bufferViews or []
  if view_index < 0 or view_index >= len(views):
    raise ValueError(f"Invalid glTF bufferView index {view_index}.")
  return views[view_index]


def _read_gltf_buffer(
    gltf: gltflib.GLTF2,
    buffer_index: int,
    buffer_cache: dict[int, bytes],
    base_dir: epath.Path | None,
) -> bytes:
  """Returns raw byte contents of glTF buffer `buffer_index`."""
  if buffer_index in buffer_cache:
    return buffer_cache[buffer_index]
  if buffer_index < 0 or buffer_index >= len(gltf.buffers):
    raise ValueError(f"Invalid glTF buffer index {buffer_index}.")
  buf = gltf.buffers[buffer_index]
  if buf.uri is None:
    blob = gltf.binary_blob()
    if blob is None:
      raise ValueError("GLB asset is missing its binary BIN chunk.")
    data = bytes(blob)
  elif buf.uri.startswith("data:"):
    data = _decode_data_uri(buf.uri)
  elif base_dir is not None:
    uri_path = _resolve_safe_relative_path(base_dir, buf.uri)
    if not uri_path.is_file():
      raise FileNotFoundError(f"Missing external glTF buffer file: {uri_path}")
    data = uri_path.read_bytes()
  else:
    raise ValueError(f"Cannot resolve external glTF buffer URI: {buf.uri!r}.")
  buffer_cache[buffer_index] = data
  return data


def _extract_buffer_view_elements(
    raw_buffer: bytes,
    *,
    view_offset: int,
    view_length: int,
    accessor_offset: int = 0,
    byte_stride: int | None,
    count: int,
    dtype: np.dtype[Any],
    width: int,
) -> np.ndarray:
  """Extracts `(count, width)` elements from a tight or strided BufferView."""
  elem_bytes = dtype.itemsize * width
  if (
      view_offset < 0
      or view_length < 0
      or view_offset + view_length > len(raw_buffer)
  ):
    raise ValueError(
        "glTF bufferView bounds exceed buffer size:"
        f" [{view_offset}, {view_offset + view_length}) vs {len(raw_buffer)}."
    )
  if accessor_offset < 0 or accessor_offset > view_length:
    raise ValueError(
        f"glTF accessor byteOffset {accessor_offset} exceeds bufferView length"
        f" {view_length}."
    )
  if count < 0:
    raise ValueError(f"Invalid negative glTF accessor count: {count}.")
  if count == 0:
    return np.empty((0,) if width == 1 else (0, width), dtype=dtype)
  if byte_stride is not None and byte_stride < 0:
    raise ValueError(f"Invalid negative glTF byteStride: {byte_stride}.")
  stride = (
      byte_stride if byte_stride and byte_stride > elem_bytes else elem_bytes
  )
  required_bytes = (count - 1) * stride + elem_bytes
  if accessor_offset + required_bytes > view_length:
    raise ValueError(
        "glTF accessor exceeds bufferView bounds:"
        f" [{accessor_offset}, {accessor_offset + required_bytes}) vs"
        f" {view_length}."
    )
  byte_offset = view_offset + accessor_offset
  if stride == elem_bytes:
    arr = np.frombuffer(
        raw_buffer, dtype=dtype, count=count * width, offset=byte_offset
    ).copy()
  else:
    rows = np.frombuffer(
        raw_buffer,
        dtype=np.uint8,
        count=required_bytes,
        offset=byte_offset,
    )
    packed = np.empty((count, elem_bytes), dtype=np.uint8)
    for row_idx in range(count):
      start = row_idx * stride
      packed[row_idx] = rows[start : start + elem_bytes]
    arr = packed.reshape(-1).view(dtype).copy()
  return arr if width == 1 else arr.reshape(count, width)


def _apply_gltf_normalization(
    values: np.ndarray,
    component_type: int,
) -> np.ndarray:
  """Normalizes glTF integer accessor values into floating-point range."""
  if component_type == gltflib.UNSIGNED_BYTE:
    return (values.astype(np.float32) / 255.0).astype(np.float32)
  if component_type == gltflib.UNSIGNED_SHORT:
    return (values.astype(np.float32) / 65535.0).astype(np.float32)
  if component_type == gltflib.BYTE:
    return np.maximum(values.astype(np.float32) / 127.0, -1.0).astype(
        np.float32
    )
  if component_type == gltflib.SHORT:
    return np.maximum(values.astype(np.float32) / 32767.0, -1.0).astype(
        np.float32
    )
  return values.astype(np.float32)


def _read_gltf_accessor(
    gltf: gltflib.GLTF2,
    accessor_index: int,
    buffer_cache: dict[int, bytes],
    base_dir: epath.Path | None,
) -> np.ndarray:
  """Decodes a dense or sparse glTF accessor into a row-major NumPy array."""
  if accessor_index < 0 or accessor_index >= len(gltf.accessors):
    raise ValueError(f"Invalid glTF accessor index {accessor_index}.")
  acc = gltf.accessors[accessor_index]
  if acc.componentType not in _GLTF_COMPONENT_DTYPES:
    raise ValueError(f"Unsupported glTF componentType: {acc.componentType}.")
  if acc.type not in _GLTF_ACCESSOR_WIDTHS:
    raise ValueError(f"Unsupported glTF accessor type: {acc.type!r}.")

  dtype = _GLTF_COMPONENT_DTYPES[acc.componentType]
  width = _GLTF_ACCESSOR_WIDTHS[acc.type]
  count = int(acc.count or 0)
  if count < 0:
    raise ValueError(f"Negative glTF accessor count: {count}.")

  if acc.bufferView is not None:
    view = _get_gltf_buffer_view(gltf, acc.bufferView)
    raw_buf = _read_gltf_buffer(gltf, view.buffer, buffer_cache, base_dir)
    values = _extract_buffer_view_elements(
        raw_buf,
        view_offset=int(view.byteOffset or 0),
        view_length=int(view.byteLength),
        accessor_offset=int(acc.byteOffset or 0),
        byte_stride=view.byteStride,
        count=count,
        dtype=dtype,
        width=width,
    )
  else:
    # Cap unbacked zero-initialized accessors to prevent OOM on malformed glTFs.
    if count > 10_000_000:
      raise ValueError(
          f"Unbacked glTF accessor count {count} exceeds maximum 10,000,000."
      )
    shape = (count,) if width == 1 else (count, width)
    values = np.zeros(shape, dtype=dtype)

  if acc.sparse is not None:
    sp = acc.sparse
    sp_count = int(sp.count)
    if sp_count < 0 or sp_count > count:
      raise ValueError(
          f"Invalid glTF sparse accessor count {sp_count} for count {count}."
      )
    if sp_count > 0:
      if sp.indices.componentType not in (
          gltflib.UNSIGNED_BYTE,
          gltflib.UNSIGNED_SHORT,
          gltflib.UNSIGNED_INT,
      ):
        raise ValueError(
            "Unsupported glTF sparse index componentType:"
            f" {sp.indices.componentType}."
        )
      idx_dtype = _GLTF_COMPONENT_DTYPES[sp.indices.componentType]
      idx_view = _get_gltf_buffer_view(gltf, sp.indices.bufferView)
      idx_buf = _read_gltf_buffer(gltf, idx_view.buffer, buffer_cache, base_dir)
      sp_indices = _extract_buffer_view_elements(
          idx_buf,
          view_offset=int(idx_view.byteOffset or 0),
          view_length=int(idx_view.byteLength),
          accessor_offset=int(sp.indices.byteOffset or 0),
          byte_stride=idx_view.byteStride,
          count=sp_count,
          dtype=idx_dtype,
          width=1,
      )
      if np.any(sp_indices >= count):
        raise ValueError(
            f"glTF sparse accessor index out of bounds for count {count}."
        )
      val_view = _get_gltf_buffer_view(gltf, sp.values.bufferView)
      val_buf = _read_gltf_buffer(gltf, val_view.buffer, buffer_cache, base_dir)
      sp_values = _extract_buffer_view_elements(
          val_buf,
          view_offset=int(val_view.byteOffset or 0),
          view_length=int(val_view.byteLength),
          accessor_offset=int(sp.values.byteOffset or 0),
          byte_stride=val_view.byteStride,
          count=sp_count,
          dtype=dtype,
          width=width,
      )
      values = values.copy()
      values[sp_indices] = sp_values

  if acc.normalized:
    values = _apply_gltf_normalization(values, acc.componentType)

  if acc.type == gltflib.MAT4:
    values = values.reshape(count, 4, 4).transpose(0, 2, 1)
  elif acc.type == gltflib.MAT3:
    values = values.reshape(count, 3, 3).transpose(0, 2, 1)
  elif acc.type == gltflib.MAT2:
    values = values.reshape(count, 2, 2).transpose(0, 2, 1)
  return values


def _compute_gltf_node_world_matrices(
    gltf: gltflib.GLTF2,
) -> tuple[list[np.ndarray], list[int]]:
  """Computes world matrices and traversal indices for the active scene.

  Args:
    gltf: Parsed glTF2 asset.

  Returns:
    A `(world_matrices, traversal_node_indices)` tuple.
  """
  nodes = gltf.nodes or []
  num_nodes = len(nodes)
  parent_of: dict[int, int] = {}
  local_matrices: list[np.ndarray] = []
  for node_idx, node in enumerate(nodes):
    for child_idx in node.children or []:
      parent_of[child_idx] = node_idx
    if node.matrix is not None:
      local_mat = (
          np.asarray(node.matrix, dtype=np.float64).reshape(4, 4).T.copy()
      )
    else:
      scale_mat = np.eye(4, dtype=np.float64)
      if node.scale is not None:
        scale_mat = np.diag([*node.scale, 1.0]).astype(np.float64)
      rot_mat = np.eye(4, dtype=np.float64)
      if node.rotation is not None:
        rot_mat[:3, :3] = Rotation.from_quat(node.rotation).as_matrix()
      trans_mat = np.eye(4, dtype=np.float64)
      if node.translation is not None:
        trans_mat[:3, 3] = node.translation
      local_mat = trans_mat @ rot_mat @ scale_mat
    local_matrices.append(local_mat)

  world_cache: dict[int, np.ndarray] = {}

  def resolve_world(idx: int, visiting: set[int]) -> np.ndarray:
    if idx in world_cache:
      return world_cache[idx]
    if idx in visiting:
      raise ValueError(f"Cycle detected in glTF node hierarchy at node {idx}.")
    visiting.add(idx)
    if idx in parent_of:
      world_mat = resolve_world(parent_of[idx], visiting) @ local_matrices[idx]
    else:
      world_mat = local_matrices[idx]
    visiting.remove(idx)
    world_cache[idx] = world_mat
    return world_mat

  world_matrices = [resolve_world(i, set()) for i in range(num_nodes)]

  if gltf.scenes:
    scene_idx = int(gltf.scene or 0)
    roots = list(gltf.scenes[scene_idx].nodes or [])
  else:
    roots = [i for i in range(num_nodes) if i not in parent_of]

  ordered_nodes: list[int] = []
  visited: set[int] = set()

  def walk(idx: int) -> None:
    if idx in visited or idx < 0 or idx >= num_nodes:
      return
    visited.add(idx)
    ordered_nodes.append(idx)
    for child_idx in nodes[idx].children or []:
      walk(child_idx)

  for root_idx in roots:
    walk(root_idx)

  return world_matrices, ordered_nodes


def _triangulate_primitive_indices(
    indices: np.ndarray | None,
    vertex_count: int,
    mode: int | None,
) -> np.ndarray:
  """Converts a primitive's index buffer into `(F, 3)` `int32` triangles."""
  resolved_mode = gltflib.TRIANGLES if mode is None else int(mode)
  if resolved_mode not in (
      gltflib.TRIANGLES,
      gltflib.TRIANGLE_STRIP,
      gltflib.TRIANGLE_FAN,
  ):
    raise ValueError(
        f"Unsupported glTF primitive topology mode {resolved_mode}."
    )
  if indices is None:
    flat = np.arange(vertex_count, dtype=np.int32)
  else:
    raw = np.asarray(indices).reshape(-1)
    if raw.size > 0:
      if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(
            f"glTF primitive indices must be integers, got {raw.dtype}."
        )
      raw_i64 = raw.astype(np.int64, copy=False)
      if int(raw_i64.min()) < 0 or int(raw_i64.max()) >= vertex_count:
        raise ValueError(
            "glTF primitive triangle index out of bounds for vertex count"
            f" {vertex_count}."
        )
    flat = raw.astype(np.int32, copy=False)
  if resolved_mode == gltflib.TRIANGLES:
    usable = (len(flat) // 3) * 3
    return flat[:usable].reshape(-1, 3)
  if len(flat) < 3:
    return np.zeros((0, 3), dtype=np.int32)
  if resolved_mode == gltflib.TRIANGLE_STRIP:
    tris = [
        (flat[i], flat[i + 1], flat[i + 2])
        if i % 2 == 0
        else (flat[i + 1], flat[i], flat[i + 2])
        for i in range(len(flat) - 2)
    ]
    return np.asarray(tris, dtype=np.int32)
  tris = [(flat[0], flat[k], flat[k + 1]) for k in range(1, len(flat) - 1)]
  return np.asarray(tris, dtype=np.int32)


_EXCLUDED_FACIAL_BONE_SUBSTRINGS: tuple[str, ...] = (
    "lid",
    "lash",
    "brow",
    "forehead",
    "cheek",
    "jaw",
    "lip",
    "nose",
    "chin",
    "tongue",
    "teeth",
)


def _match_joint_slot(joint_name: str) -> tuple[int, int] | None:
  """Matches a glTF joint name to a `(slot_index, priority_rank)` pair.

  Args:
    joint_name: Raw glTF joint node name.

  Returns:
    `(slot_index, priority_rank)` if recognized, otherwise `None`.
  """
  lower = joint_name.strip().lower()
  if (
      not lower
      or any(lower.endswith(sfx) for sfx in _IGNORED_BONE_SUFFIXES)
      or any(excl in lower for excl in _EXCLUDED_FACIAL_BONE_SUBSTRINGS)
  ):
    return None
  best: tuple[int, int] | None = None
  for slot_idx, patterns in enumerate(_BONE_SLOT_PATTERNS):
    for pat_idx, pat in enumerate(patterns):
      if pat in lower:
        # Rank lower = better: prefer exact equality, then earlier pattern.
        rank = (0 if lower == pat else 1) * 100 + pat_idx
        if best is None or rank < best[1]:
          best = (slot_idx, rank)
        break
  return best


def _extract_skin_slot_mapping(
    gltf: gltflib.GLTF2,
    skin_index: int,
    node_world: list[np.ndarray],
    buffer_cache: dict[int, bytes],
    base_dir: epath.Path | None,
) -> tuple[np.ndarray, dict[int, int], np.ndarray]:
  """Computes skin bind transforms `(J, 4, 4)` and matched bone-slot pivots."""
  skins = gltf.skins or []
  if skin_index < 0 or skin_index >= len(skins):
    raise ValueError(f"Invalid glTF skin index {skin_index}.")
  skin = skins[skin_index]
  joints = list(skin.joints or [])
  num_joints = len(joints)
  if skin.inverseBindMatrices is not None:
    ibms = _read_gltf_accessor(
        gltf, skin.inverseBindMatrices, buffer_cache, base_dir
    ).astype(np.float64)
    if ibms.ndim != 3 or ibms.shape[0] < num_joints or ibms.shape[1:] != (4, 4):
      raise ValueError(
          f"Expected inverseBindMatrices shape (>={num_joints}, 4, 4), got"
          f" {ibms.shape}."
      )
  else:
    ibms = np.broadcast_to(
        np.eye(4, dtype=np.float64), (num_joints, 4, 4)
    ).copy()

  skin_mats = np.empty((num_joints, 4, 4), dtype=np.float64)
  slot_candidates: dict[int, tuple[int, int, np.ndarray]] = {}
  r_world = np.asarray(_R_GLTF_TO_WORLD, dtype=np.float64)

  for j_idx, node_idx in enumerate(joints):
    if node_idx < 0 or node_idx >= len(node_world):
      raise ValueError(
          f"Invalid glTF skin joint node index {node_idx} for"
          f" {len(node_world)} nodes."
      )
    world_j = node_world[node_idx]
    skin_mats[j_idx] = world_j @ ibms[j_idx]
    name = (gltf.nodes[node_idx].name or "").strip()
    match = _match_joint_slot(name)
    if match is not None:
      slot_idx, rank = match
      if slot_idx not in slot_candidates or rank < slot_candidates[slot_idx][0]:
        pivot_world = (r_world @ world_j[:3, 3]).astype(np.float32)
        slot_candidates[slot_idx] = (rank, j_idx, pivot_world)

  joint_to_slot: dict[int, int] = {}
  # If a rig defines child joints (e.g. second eye/neck bone), map matching
  # joint indices for the same slot name onto that slot as well.
  for j_idx, node_idx in enumerate(joints):
    name = (gltf.nodes[node_idx].name or "").strip()
    match = _match_joint_slot(name)
    if match is not None:
      joint_to_slot[j_idx] = match[0]

  pivots = np.zeros((5, 3), dtype=np.float32)
  found_slots = set(slot_candidates.keys())
  for slot_idx, (_, _, pivot_world) in slot_candidates.items():
    pivots[slot_idx] = pivot_world
  # Fill missing parent/eye pivots cleanly from children or parent so hierarchy
  # compositions do not introduce origin lever arms.
  if 2 in found_slots and 1 not in found_slots:
    pivots[1] = pivots[2]
  if 1 in found_slots and 0 not in found_slots:
    pivots[0] = pivots[1]
  if 2 in found_slots and 0 not in found_slots and 1 not in found_slots:
    pivots[0] = pivots[2]
  if 2 in found_slots:
    for eye_slot in (3, 4):
      if eye_slot not in found_slots:
        pivots[eye_slot] = pivots[2]
  return skin_mats, joint_to_slot, pivots


def _extract_gltf_image_bytes(
    gltf: gltflib.GLTF2,
    texture_index: int | None,
    buffer_cache: dict[int, bytes],
    base_dir: epath.Path | None,
) -> tuple[bytes | None, pathlib.Path | None]:
  """Extracts raw image bytes or relative path from a glTF `TextureInfo`."""
  if texture_index is None:
    return None, None
  textures = gltf.textures or []
  images = gltf.images or []
  if texture_index < 0 or texture_index >= len(textures):
    return None, None
  image_index = textures[texture_index].source
  if image_index is None or image_index < 0 or image_index >= len(images):
    return None, None
  img = images[image_index]
  if img.bufferView is not None:
    view = _get_gltf_buffer_view(gltf, img.bufferView)
    raw_buf = _read_gltf_buffer(gltf, view.buffer, buffer_cache, base_dir)
    offset = int(view.byteOffset or 0)
    length = int(view.byteLength)
    if offset < 0 or length < 0 or offset + length > len(raw_buf):
      raise ValueError(
          "glTF image bufferView bounds exceed buffer size:"
          f" [{offset}, {offset + length}) vs {len(raw_buf)}."
      )
    return raw_buf[offset : offset + length], None
  if img.uri:
    if img.uri.startswith("data:"):
      return _decode_data_uri(img.uri), None
    if base_dir is not None:
      uri_path = _resolve_safe_relative_path(base_dir, img.uri)
      return uri_path.read_bytes(), None
  return None, None


def _build_gltf_materials(
    gltf: gltflib.GLTF2,
    buffer_cache: dict[int, bytes],
    base_dir: epath.Path | None,
) -> list[AvatarMaterial]:
  """Parses glTF PBR materials and embedded textures into `AvatarMaterial`s."""
  parsed: list[AvatarMaterial] = []
  for mat in gltf.materials or []:
    pbr = mat.pbrMetallicRoughness
    base_color = (1.0, 1.0, 1.0)
    roughness = 0.5
    albedo_bytes = None
    albedo_path = None
    if pbr is not None:
      if pbr.baseColorFactor is not None and len(pbr.baseColorFactor) >= 3:
        base_color = (
            float(pbr.baseColorFactor[0]),
            float(pbr.baseColorFactor[1]),
            float(pbr.baseColorFactor[2]),
        )
      if pbr.roughnessFactor is not None:
        roughness = float(pbr.roughnessFactor)
      if pbr.baseColorTexture is not None:
        albedo_bytes, albedo_path = _extract_gltf_image_bytes(
            gltf, pbr.baseColorTexture.index, buffer_cache, base_dir
        )
    normal_bytes = None
    normal_path = None
    if mat.normalTexture is not None:
      normal_bytes, normal_path = _extract_gltf_image_bytes(
          gltf, mat.normalTexture.index, buffer_cache, base_dir
      )
    parsed.append(
        AvatarMaterial(
            base_color=base_color,
            roughness=roughness,
            specular=0.25,
            albedo_path=albedo_path,
            normal_path=normal_path,
            albedo_bytes=albedo_bytes,
            normal_bytes=normal_bytes,
        )
    )
  return parsed


def _get_target_position_accessor(
    target: gltflib.Attributes | dict[str, Any],
) -> int | None:
  """Extracts the `POSITION` accessor index from a glTF morph target."""
  if isinstance(target, dict):
    value = target.get("POSITION")
    return int(value) if value is not None else None
  value = target.POSITION
  return int(value) if value is not None else None


def _get_mesh_target_names(
    mesh: gltflib.Mesh,
    primitive: gltflib.Primitive,
) -> tuple[str, ...]:
  """Extracts ordered morph target names for a glTF mesh/primitive."""
  num_targets = len(primitive.targets or [])
  if num_targets == 0:
    return ()
  extras = mesh.extras if isinstance(mesh.extras, dict) else {}
  raw_names = extras.get("targetNames")
  if isinstance(raw_names, list) and len(raw_names) == num_targets:
    return tuple(str(name) for name in raw_names)
  names: list[str] = []
  for idx, target in enumerate(primitive.targets or []):
    t_extras = target.get("extras") if isinstance(target, dict) else None
    if isinstance(t_extras, dict) and "name" in t_extras:
      names.append(str(t_extras["name"]))
    else:
      names.append(f"target_{idx}")
  return tuple(names)


def _resolve_target_mapping(
    all_raw_names: Sequence[str],
) -> tuple[tuple[str, ...], dict[str, tuple[int, ...]]]:
  """Maps glTF morph target names to canonical OpenXR or custom indices."""
  unique_names = tuple(dict.fromkeys(all_raw_names))
  has_known_openxr = any(
      _normalize_openxr_name(name) in _OPENXR_NORMALIZED_TO_INDEX
      for name in unique_names
  )
  if not unique_names or has_known_openxr:
    mapping: dict[str, tuple[int, ...]] = {}
    for raw_name in unique_names:
      normalized = _normalize_openxr_name(raw_name)
      if normalized in _OPENXR_NORMALIZED_TO_INDEX:
        mapping[raw_name] = (_OPENXR_NORMALIZED_TO_INDEX[normalized],)
    return _OPENXR_EXPRESSION_NAMES, mapping

  return unique_names, {
      raw_name: (idx,) for idx, raw_name in enumerate(unique_names)
  }


def _estimate_portrait_framing(
    rest_vertices: np.ndarray,
    bone_pivots: np.ndarray,
    has_eye_pivots: bool,
) -> tuple[float, float]:
  """Estimates `(target_z, z_max)` studio portrait framing from world bounds."""
  z_max = float(rest_vertices[:, 2].max())
  if has_eye_pivots:
    eye_z = 0.5 * float(bone_pivots[3, 2] + bone_pivots[4, 2])
    return eye_z - 0.005, z_max
  z_min = float(rest_vertices[:, 2].min())
  if z_max - z_min > 0.6:
    return z_max - 0.16, z_max
  return 0.5 * (z_min + z_max), z_max


def load_openxr_avatar_glb(
    glb_path: epath.PathLike,
    *,
    target_z: float | None = None,
    focal_length_mm: float | None = None,
) -> OpenXRAvatarBundle:
  """Loads a `.glb` or `.gltf` rigged avatar into an `OpenXRAvatarBundle`.

  Supports multi-mesh/multi-primitive glTF 2.0 assets with skeletal skinning,
  sparse or dense morph targets (canonical OpenXR or custom morph target names),
  and embedded PNG/JPEG PBR albedo and normal textures.

  Args:
    glb_path: Path to `.glb` (recommended) or `.gltf` asset.
    target_z: Optional override for vertical studio camera target in meters.
    focal_length_mm: Optional override for full-frame focal length in mm.

  Returns:
    Populated `OpenXRAvatarBundle` ready for `OpenXRAvatarVisualizer`.

  Raises:
    FileNotFoundError: If `glb_path` does not exist.
    ValueError: If `glb_path` contains no valid mesh primitives or malformed
      glTF buffers/accessors.
  """
  source = epath.Path(glb_path)
  if not source.is_file():
    raise FileNotFoundError(f"Avatar GLB file does not exist: {source}")

  base_dir = source.parent
  if source.suffix.lower() in (".glb", ".bin"):
    gltf = gltflib.GLTF2.load_from_bytes(source.read_bytes())
  else:
    gltf = gltflib.GLTF2.gltf_from_json(source.read_text())
  if gltf is None:
    raise ValueError(f"Failed to parse glTF asset: {source}")

  buffer_cache: dict[int, bytes] = {}
  node_world, ordered_nodes = _compute_gltf_node_world_matrices(gltf)
  r_world = np.asarray(_R_GLTF_TO_WORLD, dtype=np.float64)

  parsed_materials = _build_gltf_materials(gltf, buffer_cache, base_dir)
  default_material_index: int | None = None

  skin_cache: dict[int, tuple[np.ndarray, dict[int, int], np.ndarray]] = {}
  raw_target_names_all: list[str] = []
  primitive_records: list[dict[str, Any]] = []

  meshes = gltf.meshes or []
  for node_idx in ordered_nodes:
    node = gltf.nodes[node_idx]
    if node.mesh is None:
      continue
    if node.mesh < 0 or node.mesh >= len(meshes):
      raise ValueError(f"Invalid glTF mesh index {node.mesh}.")
    mesh = meshes[node.mesh]
    skin_mats = None
    joint_to_slot: dict[int, int] = {}
    if node.skin is not None:
      if node.skin < 0 or node.skin >= len(gltf.skins or []):
        raise ValueError(f"Invalid glTF skin index {node.skin}.")
      if node.skin not in skin_cache:
        skin_cache[node.skin] = _extract_skin_slot_mapping(
            gltf, node.skin, node_world, buffer_cache, base_dir
        )
      skin_mats, joint_to_slot, _ = skin_cache[node.skin]

    for prim in mesh.primitives or []:
      attrs = prim.attributes
      if attrs is None or attrs.POSITION is None:
        continue
      pos_local = _read_gltf_accessor(
          gltf, attrs.POSITION, buffer_cache, base_dir
      ).astype(np.float64)
      num_verts = pos_local.shape[0]
      if attrs.TEXCOORD_0 is not None:
        uv = _read_gltf_accessor(
            gltf, attrs.TEXCOORD_0, buffer_cache, base_dir
        ).astype(np.float32)
      else:
        uv = np.zeros((num_verts, 2), dtype=np.float32)

      idx_arr = (
          _read_gltf_accessor(gltf, prim.indices, buffer_cache, base_dir)
          if prim.indices is not None
          else None
      )
      tris = _triangulate_primitive_indices(idx_arr, num_verts, prim.mode)
      if len(tris) == 0:
        continue

      active_weights = np.zeros((num_verts, 5), dtype=np.float32)
      if (
          skin_mats is not None
          and attrs.JOINTS_0 is not None
          and attrs.WEIGHTS_0 is not None
      ):
        if len(skin_mats) == 0:
          raise ValueError(
              "glTF primitive has JOINTS_0/WEIGHTS_0 but skin has 0 joints."
          )
        j0_raw = _read_gltf_accessor(
            gltf, attrs.JOINTS_0, buffer_cache, base_dir
        )
        if not np.issubdtype(j0_raw.dtype, np.integer):
          raise ValueError(
              f"glTF JOINTS_0 must have integer dtype, got {j0_raw.dtype}."
          )
        j0_i64 = j0_raw.astype(np.int64, copy=False)
        if j0_i64.size > 0 and (
            int(j0_i64.min()) < 0 or int(j0_i64.max()) >= len(skin_mats)
        ):
          raise ValueError(
              f"glTF JOINTS_0 index out of range for {len(skin_mats)} skin"
              " joints."
          )
        j0 = j0_i64.astype(np.int32, copy=False)
        w0 = _read_gltf_accessor(
            gltf, attrs.WEIGHTS_0, buffer_cache, base_dir
        ).astype(np.float64)
        vertex_mats = np.zeros((num_verts, 4, 4), dtype=np.float64)
        for col in range(j0.shape[1]):
          w_col = w0[:, col]
          j_col = j0[:, col]
          vertex_mats += w_col[:, None, None] * skin_mats[j_col]
          for j_idx, slot_idx in joint_to_slot.items():
            match_mask = j_col == j_idx
            if np.any(match_mask):
              active_weights[match_mask, slot_idx] += w_col[match_mask].astype(
                  np.float32
              )
        w_sum = w0.sum(axis=1)
        zero_w = w_sum <= 1e-6
        if np.any(zero_w):
          vertex_mats[zero_w] = node_world[node_idx]
        pos_scene = (
            np.einsum("vij,vj->vi", vertex_mats[:, :3, :3], pos_local)
            + vertex_mats[:, :3, 3]
        )
        lin_mats = vertex_mats[:, :3, :3]
      else:
        m_node = node_world[node_idx]
        pos_scene = pos_local @ m_node[:3, :3].T + m_node[:3, 3]
        lin_mats = np.broadcast_to(m_node[:3, :3], (num_verts, 3, 3))

      pos_world = (pos_scene @ r_world.T).astype(np.float32)
      lin_world = np.einsum("ij,vjk->vik", r_world, lin_mats)

      t_names = _get_mesh_target_names(mesh, prim)
      raw_target_names_all.extend(t_names)
      prim_targets: list[tuple[str, np.ndarray]] = []
      for t_name, target in zip(t_names, prim.targets or [], strict=True):
        t_pos_idx = _get_target_position_accessor(target)
        if t_pos_idx is None:
          continue
        delta_local = _read_gltf_accessor(
            gltf, t_pos_idx, buffer_cache, base_dir
        ).astype(np.float64)
        delta_world = np.einsum("vij,vj->vi", lin_world, delta_local).astype(
            np.float32
        )
        prim_targets.append((t_name, delta_world))

      if prim.material is not None and 0 <= prim.material < len(
          parsed_materials
      ):
        mat_idx = int(prim.material)
      else:
        if default_material_index is None:
          default_material_index = len(parsed_materials)
          parsed_materials.append(AvatarMaterial())
        mat_idx = default_material_index

      primitive_records.append({
          "pos_world": pos_world,
          "uv": uv,
          "tris": tris,
          "active_weights": active_weights,
          "targets": prim_targets,
          "mat_idx": mat_idx,
      })

  if not primitive_records:
    raise ValueError(
        f"No triangle mesh primitives found in glTF asset: {source}"
    )

  openxr_names, target_index_map = _resolve_target_mapping(raw_target_names_all)
  num_blendshapes = len(openxr_names)

  # Group primitives by material so submeshes align 1-to-1 with materials.
  records_by_mat: dict[int, list[dict[str, Any]]] = {}
  for rec in primitive_records:
    records_by_mat.setdefault(rec["mat_idx"], []).append(rec)

  ordered_mat_indices = sorted(records_by_mat.keys())
  materials = tuple(parsed_materials[m] for m in ordered_mat_indices)

  all_pos: list[np.ndarray] = []
  all_weights: list[np.ndarray] = []
  submeshes: list[AvatarSubmesh] = []
  vertex_cursor = 0
  delta_chunks: list[tuple[int, int, list[tuple[str, np.ndarray]]]] = []

  for mat_idx in ordered_mat_indices:
    sub_verts_list: list[np.ndarray] = []
    sub_uv_list: list[np.ndarray] = []
    sub_tris_list: list[np.ndarray] = []
    sub_offset = 0
    for rec in records_by_mat[mat_idx]:
      n_v = rec["pos_world"].shape[0]
      all_pos.append(rec["pos_world"])
      all_weights.append(rec["active_weights"])
      delta_chunks.append((vertex_cursor, n_v, rec["targets"]))
      sub_verts_list.append(rec["pos_world"])
      sub_uv_list.append(rec["uv"])
      sub_tris_list.append(rec["tris"] + sub_offset)
      vertex_cursor += n_v
      sub_offset += n_v

    total_sub_verts = sum(arr.shape[0] for arr in sub_verts_list)
    submeshes.append(
        AvatarSubmesh(
            vertex_indices=np.arange(
                vertex_cursor - total_sub_verts, vertex_cursor, dtype=np.int32
            ),
            uv=np.concatenate(sub_uv_list, axis=0).astype(np.float32),
            triangles=np.concatenate(sub_tris_list, axis=0).astype(np.int32),
        )
    )

  rest_vertices = np.concatenate(all_pos, axis=0).astype(np.float32)
  active_weights = np.concatenate(all_weights, axis=0).astype(np.float32)
  rest_weights = np.maximum(
      0.0, 1.0 - active_weights.sum(axis=1, keepdims=True)
  ).astype(np.float32)
  shape_deltas = np.zeros(
      (num_blendshapes, rest_vertices.shape[0], 3), dtype=np.float32
  )
  for v_start, v_len, targets in delta_chunks:
    for t_name, delta_world in targets:
      for out_idx in target_index_map.get(t_name, ()):
        shape_deltas[out_idx, v_start : v_start + v_len] = delta_world

  if skin_cache:
    primary_skin = min(skin_cache.keys())
    bone_pivots = skin_cache[primary_skin][2]
    has_eye_pivots = bool(
        np.any(bone_pivots[3] != 0.0) and np.any(bone_pivots[4] != 0.0)
    )
  else:
    bone_pivots = np.zeros((5, 3), dtype=np.float32)
    has_eye_pivots = False

  extras = gltf.extras if isinstance(gltf.extras, dict) else {}
  if "gnm_armature_rotation" in extras:
    armature_rotation = np.asarray(
        extras["gnm_armature_rotation"], dtype=np.float32
    ).reshape(3, 3)
  else:
    armature_rotation = np.asarray(_R_GLTF_TO_WORLD, dtype=np.float32)

  _require_finite_array(rest_vertices, name="rest_vertices", expected_ndim=2)
  _require_finite_array(shape_deltas, name="shape_deltas", expected_ndim=3)
  _require_finite_array(bone_pivots, name="bone_pivots", expected_ndim=2)
  _require_finite_array(
      armature_rotation, name="armature_rotation", expected_ndim=2
  )
  _require_finite_array(active_weights, name="active_weights", expected_ndim=2)
  _require_finite_array(rest_weights, name="rest_weights", expected_ndim=2)

  auto_target_z, auto_z_max = _estimate_portrait_framing(
      rest_vertices, bone_pivots, has_eye_pivots
  )
  resolved_target_z = (
      float(target_z)
      if target_z is not None
      else float(extras.get("gnm_target_z", auto_target_z))
  )
  resolved_z_max = float(extras.get("gnm_z_max", auto_z_max))
  resolved_focal_length = (
      float(focal_length_mm)
      if focal_length_mm is not None
      else float(extras.get("gnm_focal_length_mm", _DEFAULT_FOCAL_LENGTH_MM))
  )
  if not math.isfinite(resolved_focal_length) or resolved_focal_length <= 0.0:
    raise ValueError(
        "Expected finite positive focal_length_mm, got"
        f" {resolved_focal_length}."
    )
  if not math.isfinite(resolved_target_z) or not math.isfinite(resolved_z_max):
    raise ValueError(
        f"Expected finite framing bounds, got target_z={resolved_target_z},"
        f" z_max={resolved_z_max}."
    )

  return OpenXRAvatarBundle(
      rest_vertices=rest_vertices,
      shape_deltas=shape_deltas,
      openxr_names=openxr_names,
      bone_pivots=bone_pivots,
      bone_parents=np.array([-1, 0, 1, 2, 2], dtype=np.int32),
      armature_rotation=armature_rotation,
      active_weights=active_weights,
      rest_weights=rest_weights,
      target_z=resolved_target_z,
      z_max=resolved_z_max,
      focal_length_mm=resolved_focal_length,
      materials=materials,
      submeshes=tuple(submeshes),
  )


def _append_glb_chunk(
    binary_parts: list[bytes],
    buffer_views: list[gltflib.BufferView],
    payload: bytes,
    *,
    target: int | None = None,
) -> int:
  """Appends 4-byte-aligned bytes to the BIN buffer and returns view index."""
  offset = sum(len(part) for part in binary_parts)
  pad = (-len(payload)) % 4
  aligned = payload + b"\x00" * pad
  binary_parts.append(aligned)
  view_idx = len(buffer_views)
  buffer_views.append(
      gltflib.BufferView(
          buffer=0,
          byteOffset=offset,
          byteLength=len(payload),
          target=target,
      )
  )
  return view_idx


def _append_glb_accessor(
    binary_parts: list[bytes],
    buffer_views: list[gltflib.BufferView],
    accessors: list[gltflib.Accessor],
    array: np.ndarray,
    *,
    component_type: int,
    accessor_type: str,
    target: int | None = None,
    include_bounds: bool = False,
) -> int:
  """Writes an array as a BufferView + Accessor and returns accessor index."""
  contiguous = np.ascontiguousarray(array)
  view_idx = _append_glb_chunk(
      binary_parts, buffer_views, contiguous.tobytes(), target=target
  )
  acc_kwargs: dict[str, Any] = {
      "bufferView": view_idx,
      "byteOffset": 0,
      "componentType": component_type,
      "count": int(contiguous.shape[0]),
      "type": accessor_type,
  }
  if include_bounds and contiguous.shape[0] > 0:
    flat = contiguous.reshape(contiguous.shape[0], -1)
    acc_kwargs["min"] = [float(x) for x in flat.min(axis=0)]
    acc_kwargs["max"] = [float(x) for x in flat.max(axis=0)]
  acc_idx = len(accessors)
  accessors.append(gltflib.Accessor(**acc_kwargs))
  return acc_idx


def _encode_material_image(
    source_path: pathlib.Path | None,
    source_bytes: bytes | None,
) -> tuple[bytes, str] | None:
  """Loads material texture bytes and detects or transcodes glTF MIME type."""
  if source_bytes is not None:
    raw = source_bytes
  elif source_path is not None:
    raw = source_path.read_bytes()
  else:
    return None
  if raw.startswith(b"\x89PNG\r\n\x1a\n"):
    return raw, "image/png"
  if raw.startswith(b"\xff\xd8\xff"):
    return raw, "image/jpeg"
  decoded = cv2.imdecode(
      np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED
  )
  if decoded is None:
    raise ValueError("Unable to decode material texture bytes for GLB export.")
  ok, encoded = cv2.imencode(".png", decoded)
  if not ok:
    raise ValueError("Failed to encode material texture as PNG for GLB export.")
  return bytes(encoded), "image/png"


def export_openxr_avatar_glb(
    bundle: OpenXRAvatarBundle,
    output_path: epath.PathLike,
) -> epath.Path:
  """Exports an `OpenXRAvatarBundle` into a single self-contained `.glb` file.

  Args:
    bundle: Populated `OpenXRAvatarBundle`.
    output_path: Destination `.glb` path.

  Returns:
    Resolved `epath.Path` of the written `.glb` archive.
  """
  r_world_to_gltf = np.asarray(_R_GLTF_TO_WORLD, dtype=np.float32).T
  binary_parts: list[bytes] = []
  buffer_views: list[gltflib.BufferView] = []
  accessors: list[gltflib.Accessor] = []
  images: list[gltflib.Image] = []
  textures: list[gltflib.Texture] = []
  materials: list[gltflib.Material] = []

  def add_texture(encoded_image: tuple[bytes, str] | None) -> int | None:
    if encoded_image is None:
      return None
    img_bytes, mime_type = encoded_image
    view_idx = _append_glb_chunk(binary_parts, buffer_views, img_bytes)
    img_idx = len(images)
    images.append(gltflib.Image(bufferView=view_idx, mimeType=mime_type))
    tex_idx = len(textures)
    textures.append(gltflib.Texture(source=img_idx))
    return tex_idx

  for mat in bundle.materials:
    albedo_tex_idx = add_texture(
        _encode_material_image(mat.albedo_path, mat.albedo_bytes)
    )
    normal_tex_idx = add_texture(
        _encode_material_image(mat.normal_path, mat.normal_bytes)
    )
    pbr = gltflib.PbrMetallicRoughness(
        baseColorFactor=[
            float(mat.base_color[0]),
            float(mat.base_color[1]),
            float(mat.base_color[2]),
            1.0,
        ],
        metallicFactor=0.0,
        roughnessFactor=float(mat.roughness),
        baseColorTexture=(
            gltflib.TextureInfo(index=albedo_tex_idx)
            if albedo_tex_idx is not None
            else None
        ),
    )
    materials.append(
        gltflib.Material(
            pbrMetallicRoughness=pbr,
            normalTexture=(
                gltflib.NormalMaterialTexture(index=normal_tex_idx)
                if normal_tex_idx is not None
                else None
            ),
        )
    )

  # Nodes 0..num_bones-1 hold active bones; node `num_bones` holds static root
  # bone so rest_weights round-trip losslessly; node `num_bones + 1` holds mesh.
  num_bones = int(len(bundle.bone_parents))
  pivots_yup = (bundle.bone_pivots @ r_world_to_gltf.T).astype(np.float32)
  joint_children: list[list[int]] = [[] for _ in range(num_bones)]
  root_bone_indices: list[int] = []
  for j_idx, p_idx in enumerate(bundle.bone_parents):
    parent_int = int(p_idx)
    if parent_int < 0:
      root_bone_indices.append(j_idx)
    elif parent_int < num_bones:
      joint_children[parent_int].append(j_idx)
    else:
      raise ValueError(
          f"Invalid bone parent index {parent_int} for bone {j_idx}"
          f" (num_bones={num_bones})."
      )

  nodes: list[gltflib.Node] = []
  for j_idx in range(num_bones):
    p_idx = int(bundle.bone_parents[j_idx])
    local_pos = (
        pivots_yup[j_idx]
        if p_idx < 0
        else pivots_yup[j_idx] - pivots_yup[p_idx]
    )
    bone_name = (
        _DEFAULT_BONE_NAMES[j_idx]
        if j_idx < len(_DEFAULT_BONE_NAMES)
        else f"bone_{j_idx}"
    )
    nodes.append(
        gltflib.Node(
            name=bone_name,
            translation=[float(x) for x in local_pos],
            children=joint_children[j_idx] or None,
        )
    )
  root_node_idx = num_bones
  mesh_node_idx = num_bones + 1
  nodes.append(
      gltflib.Node(name="avatar_root", children=root_bone_indices or None)
  )

  total_joints = num_bones + 1
  ibms = np.broadcast_to(
      np.eye(4, dtype=np.float32), (total_joints, 4, 4)
  ).copy()
  for j_idx in range(num_bones):
    ibms[j_idx, :3, 3] = -pivots_yup[j_idx]
  ibms_col_major = np.ascontiguousarray(ibms.transpose(0, 2, 1))
  ibm_acc = _append_glb_accessor(
      binary_parts,
      buffer_views,
      accessors,
      ibms_col_major,
      component_type=gltflib.FLOAT,
      accessor_type=gltflib.MAT4,
  )
  skin = gltflib.Skin(
      name="OpenXRHeadSkin",
      joints=list(range(total_joints)),
      skeleton=root_node_idx,
      inverseBindMatrices=ibm_acc,
  )

  # Map active bone weights + 1 static rest weight into top-4 JOINTS_0.
  combined_weights = np.concatenate(
      [bundle.active_weights, bundle.rest_weights], axis=1
  ).astype(np.float32)
  num_verts = combined_weights.shape[0]
  if total_joints <= 4:
    top4_indices = np.zeros((num_verts, 4), dtype=np.uint8)
    top4_weights = np.zeros((num_verts, 4), dtype=np.float32)
    top4_indices[:, :total_joints] = np.arange(total_joints, dtype=np.uint8)
    top4_weights[:, :total_joints] = combined_weights
  else:
    top4_indices = np.argpartition(-combined_weights, kth=4, axis=1)[
        :, :4
    ].astype(np.uint8)
    top4_weights = np.take_along_axis(
        combined_weights, top4_indices, axis=1
    ).astype(np.float32)
    row_sums = top4_weights.sum(axis=1, keepdims=True)
    safe_sums = np.where(row_sums > 0.0, row_sums, 1.0)
    top4_weights = np.where(
        row_sums > 0.0, top4_weights / safe_sums, 0.0
    ).astype(np.float32)

  primitives: list[gltflib.Primitive] = []
  for mat_idx, submesh in enumerate(bundle.submeshes):
    if len(submesh.triangles) == 0:
      continue
    vi = submesh.vertex_indices
    pos_yup = (bundle.rest_vertices[vi] @ r_world_to_gltf.T).astype(np.float32)
    normals_yup = gnm_studio.compute_smooth_vertex_normals(
        pos_yup, submesh.triangles
    )
    pos_acc = _append_glb_accessor(
        binary_parts,
        buffer_views,
        accessors,
        pos_yup,
        component_type=gltflib.FLOAT,
        accessor_type=gltflib.VEC3,
        target=gltflib.ARRAY_BUFFER,
        include_bounds=True,
    )
    norm_acc = _append_glb_accessor(
        binary_parts,
        buffer_views,
        accessors,
        normals_yup,
        component_type=gltflib.FLOAT,
        accessor_type=gltflib.VEC3,
        target=gltflib.ARRAY_BUFFER,
    )
    uv_acc = _append_glb_accessor(
        binary_parts,
        buffer_views,
        accessors,
        submesh.uv.astype(np.float32),
        component_type=gltflib.FLOAT,
        accessor_type=gltflib.VEC2,
        target=gltflib.ARRAY_BUFFER,
    )
    joints_acc = _append_glb_accessor(
        binary_parts,
        buffer_views,
        accessors,
        top4_indices[vi],
        component_type=gltflib.UNSIGNED_BYTE,
        accessor_type=gltflib.VEC4,
        target=gltflib.ARRAY_BUFFER,
    )
    weights_acc = _append_glb_accessor(
        binary_parts,
        buffer_views,
        accessors,
        top4_weights[vi],
        component_type=gltflib.FLOAT,
        accessor_type=gltflib.VEC4,
        target=gltflib.ARRAY_BUFFER,
    )
    tri_acc = _append_glb_accessor(
        binary_parts,
        buffer_views,
        accessors,
        submesh.triangles.reshape(-1).astype(np.uint32),
        component_type=gltflib.UNSIGNED_INT,
        accessor_type=gltflib.SCALAR,
        target=gltflib.ELEMENT_ARRAY_BUFFER,
    )
    morph_targets: list[gltflib.Attributes] = []
    for b_idx in range(bundle.shape_deltas.shape[0]):
      delta_yup = (bundle.shape_deltas[b_idx, vi] @ r_world_to_gltf.T).astype(
          np.float32
      )
      delta_acc = _append_glb_accessor(
          binary_parts,
          buffer_views,
          accessors,
          delta_yup,
          component_type=gltflib.FLOAT,
          accessor_type=gltflib.VEC3,
          target=gltflib.ARRAY_BUFFER,
          include_bounds=True,
      )
      morph_targets.append(gltflib.Attributes(POSITION=delta_acc))

    primitives.append(
        gltflib.Primitive(
            attributes=gltflib.Attributes(
                POSITION=pos_acc,
                NORMAL=norm_acc,
                TEXCOORD_0=uv_acc,
                JOINTS_0=joints_acc,
                WEIGHTS_0=weights_acc,
            ),
            indices=tri_acc,
            material=mat_idx,
            targets=morph_targets,
        )
    )

  nodes.append(gltflib.Node(name="avatar_mesh", mesh=0, skin=0))
  mesh = gltflib.Mesh(
      name="OpenXRAvatarMesh",
      primitives=primitives,
      extras={"targetNames": list(bundle.openxr_names)},
  )
  blob = b"".join(binary_parts)
  gltf = gltflib.GLTF2(
      asset=gltflib.Asset(version="2.0", generator="gnm.openxr_avatar"),
      scenes=[gltflib.Scene(nodes=[root_node_idx, mesh_node_idx])],
      scene=0,
      nodes=nodes,
      meshes=[mesh],
      skins=[skin],
      materials=materials,
      textures=textures,
      images=images,
      accessors=accessors,
      bufferViews=buffer_views,
      buffers=[gltflib.Buffer(byteLength=len(blob))],
      extras={
          "gnm_target_z": float(bundle.target_z),
          "gnm_z_max": float(bundle.z_max),
          "gnm_focal_length_mm": float(bundle.focal_length_mm),
          "gnm_armature_rotation": bundle.armature_rotation.tolist(),
      },
  )
  gltf.set_binary_blob(blob)

  destination = epath.Path(output_path)
  destination.parent.mkdir(parents=True, exist_ok=True)
  destination.write_bytes(b"".join(gltf.save_to_bytes()))
  return destination


def apply_eyelid_wink_calibration(
    openxr_weights: jt.Float[np.ndarray, "F B"],
    openxr_names: Sequence[str],
) -> jt.Float[np.ndarray, "F B"]:
  """Applies smoothstep eyelid-closure boost from closed and squint axes."""
  calibrated = np.clip(
      np.asarray(openxr_weights, dtype=np.float32), 0.0, 1.0
  ).copy()
  name_to_index = {
      _normalize_openxr_name(name): index
      for index, name in enumerate(openxr_names)
  }
  pairs = (
      ("eyesclosedl", "lidtightenerl"),
      ("eyesclosedr", "lidtightenerr"),
  )
  for closed_name, tight_name in pairs:
    if closed_name not in name_to_index or tight_name not in name_to_index:
      continue
    closed_index = name_to_index[closed_name]
    tight_index = name_to_index[tight_name]
    if (
        closed_index >= calibrated.shape[1]
        or tight_index >= calibrated.shape[1]
    ):
      continue
    wink_signal = np.minimum(
        1.0, calibrated[:, closed_index] + 0.5 * calibrated[:, tight_index]
    )
    ramp = np.clip((wink_signal - 0.56) / (0.72 - 0.56), 0.0, 1.0)
    smooth = ramp * ramp * (3.0 - 2.0 * ramp)
    calibrated[:, closed_index] = (
        calibrated[:, closed_index] * (1.0 - smooth) + smooth
    )
  return np.clip(calibrated, 0.0, 1.0).astype(np.float32)


def compute_relative_head_and_eye_rotations(
    gnm_rotations: jt.Float[np.ndarray, "F J 3"],
    *,
    stabilization_frames: int = 6,
    valid_mask: jt.Bool[np.ndarray, "F"] | None = None,
    world_to_yup: (
        jt.Float[np.ndarray, "3 3"] | Sequence[Sequence[float]] | None
    ) = None,
    absolute_head_rotation: bool = False,
) -> tuple[
    jt.Float[np.ndarray, "F 3 3"],
    jt.Float[np.ndarray, "F 3 3"],
    jt.Float[np.ndarray, "F 3 3"],
]:
  """Computes relative Y-up head and clamped eye gaze rotation matrices.

  Args:
    gnm_rotations: Fitted GNM per-frame joint axis-angles `(F, J, 3)` where
      joints 0..3 correspond to `[root/neck, head, left_eye, right_eye]`.
    stabilization_frames: Number of initial valid frames averaged for neutral
      eye gaze.
    valid_mask: Optional per-frame boolean mask `(F,)` indicating valid frames.
      When provided with at least one `True` entry, anchors `reference_head` at
      the first valid frame and averages neutral eye gaze over the first
      `stabilization_frames` valid frames.
    world_to_yup: Optional 3x3 orthogonal change-of-basis matrix mapping the
      fitter's world frame into Y-up avatar space. Defaults to `diag(1, -1, -1)`
      (matching the fitter's default OpenCV world frame where +Y is down and +Z
      is forward); pass `np.eye(3)` for Y-up worlds or `diag(1, -1, -1) @
      world_to_camera[:3, :3]` for rotated cameras.
    absolute_head_rotation: When `True`, preserves absolute head orientation
      relative to neutral front-facing pose (`basis_to_yup @ world_head`)
      instead of anchoring frame 0 to upright.

  Returns:
    Tuple `(head_matrices_yup, left_eye_matrices_yup, right_eye_matrices_yup)`.
  """
  rotations = np.asarray(gnm_rotations, dtype=np.float32)
  if (
      rotations.ndim != 3
      or rotations.shape[0] < 1
      or rotations.shape[1] < 4
      or rotations.shape[2] != 3
  ):
    raise ValueError(
        f"Expected gnm_rotations shape (F>=1, J>=4, 3), got {rotations.shape}."
    )
  num_frames = int(rotations.shape[0])
  if valid_mask is not None:
    mask_arr = np.asarray(valid_mask, dtype=bool)
    if mask_arr.shape != (num_frames,):
      raise ValueError(
          f"Expected valid_mask shape ({num_frames},), got {mask_arr.shape}."
      )
    valid_indices = np.flatnonzero(mask_arr)
  else:
    valid_indices = np.arange(num_frames)
  if valid_indices.size == 0:
    valid_indices = np.arange(num_frames)

  anchor_frame = int(valid_indices[0])
  if world_to_yup is None:
    basis_to_yup = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
  else:
    basis_to_yup = np.asarray(world_to_yup, dtype=np.float32)
    if basis_to_yup.shape != (3, 3):
      raise ValueError(
          f"Expected world_to_yup shape (3, 3), got {basis_to_yup.shape}."
      )
  reference_head = Rotation.from_rotvec(
      rotations[anchor_frame, 0]
  ) * Rotation.from_rotvec(rotations[anchor_frame, 1])
  reference_head_inv = reference_head.inv()

  baseline_count = max(1, min(int(stabilization_frames), valid_indices.size))
  baseline_indices = valid_indices[:baseline_count]
  neutral_left = rotations[baseline_indices, 2].mean(axis=0)
  neutral_right = rotations[baseline_indices, 3].mean(axis=0)
  delta_left_seq = rotations[:, 2] - neutral_left
  delta_right_seq = rotations[:, 3] - neutral_right

  head_matrices = np.empty((num_frames, 3, 3), dtype=np.float32)
  left_eye_matrices = np.empty((num_frames, 3, 3), dtype=np.float32)
  right_eye_matrices = np.empty((num_frames, 3, 3), dtype=np.float32)

  for frame_index in range(num_frames):
    world_head = Rotation.from_rotvec(
        rotations[frame_index, 0]
    ) * Rotation.from_rotvec(rotations[frame_index, 1])
    if absolute_head_rotation:
      head_matrices[frame_index] = basis_to_yup @ world_head.as_matrix().astype(
          np.float32
      )
    else:
      combined = world_head * reference_head_inv
      head_matrices[frame_index] = (
          basis_to_yup
          @ combined.as_matrix().astype(np.float32)
          @ basis_to_yup.T
      )

    left_delta = (
        0.8 * delta_left_seq[frame_index] + 0.2 * delta_right_seq[frame_index]
    )
    right_delta = (
        0.8 * delta_right_seq[frame_index] + 0.2 * delta_left_seq[frame_index]
    )
    clamped_left = np.array(
        [
            np.clip(
                left_delta[0], -_MAX_EYE_PITCH_RADIANS, _MAX_EYE_PITCH_RADIANS
            ),
            np.clip(left_delta[1], -_MAX_EYE_YAW_RADIANS, _MAX_EYE_YAW_RADIANS),
            np.clip(left_delta[2], -0.1, 0.1),
        ],
        dtype=np.float32,
    )
    clamped_right = np.array(
        [
            np.clip(
                right_delta[0], -_MAX_EYE_PITCH_RADIANS, _MAX_EYE_PITCH_RADIANS
            ),
            np.clip(
                right_delta[1], -_MAX_EYE_YAW_RADIANS, _MAX_EYE_YAW_RADIANS
            ),
            np.clip(right_delta[2], -0.1, 0.1),
        ],
        dtype=np.float32,
    )
    left_eye_matrices[frame_index] = (
        Rotation.from_rotvec(clamped_left).as_matrix().astype(np.float32)
    )
    right_eye_matrices[frame_index] = (
        Rotation.from_rotvec(clamped_right).as_matrix().astype(np.float32)
    )

  return head_matrices, left_eye_matrices, right_eye_matrices


def deform_avatar_vertices(
    bundle: OpenXRAvatarBundle,
    *,
    openxr_weights: jt.Float[np.ndarray, "B"],
    head_rotation_yup: jt.Float[np.ndarray, "3 3"],
    left_eye_rotation_yup: jt.Float[np.ndarray, "3 3"],
    right_eye_rotation_yup: jt.Float[np.ndarray, "3 3"],
) -> jt.Float[np.ndarray, "V 3"]:
  """Applies OpenXR blendshapes and hierarchical neck/eye LBS to `bundle`."""
  active_weights_vec = np.clip(openxr_weights, 0.0, 1.0)
  num_blendshapes = min(
      active_weights_vec.shape[0], bundle.shape_deltas.shape[0]
  )
  shaped_vertices = bundle.rest_vertices + np.tensordot(
      active_weights_vec[:num_blendshapes],
      bundle.shape_deltas[:num_blendshapes],
      axes=(0, 0),
  )

  head_rotvec = Rotation.from_matrix(head_rotation_yup).as_rotvec()
  angle = float(np.linalg.norm(head_rotvec))
  axis = (
      head_rotvec / angle
      if angle > 1e-8
      else np.array([1.0, 0.0, 0.0], dtype=np.float32)
  )
  local_rotations = (
      Rotation.from_rotvec(axis * (angle * _NECK_ROTATION_FRACTIONS[0]))
      .as_matrix()
      .astype(np.float32),
      Rotation.from_rotvec(axis * (angle * _NECK_ROTATION_FRACTIONS[1]))
      .as_matrix()
      .astype(np.float32),
      Rotation.from_rotvec(axis * (angle * _NECK_ROTATION_FRACTIONS[2]))
      .as_matrix()
      .astype(np.float32),
      left_eye_rotation_yup,
      right_eye_rotation_yup,
  )

  world_transforms: list[np.ndarray] = []
  armature_rot = bundle.armature_rotation
  identity_rot = np.eye(3, dtype=np.float32)
  for bone_index in range(len(bundle.bone_parents)):
    local_rotation = (
        local_rotations[bone_index]
        if bone_index < len(local_rotations)
        else identity_rot
    )
    rotation_world = armature_rot @ local_rotation @ armature_rot.T
    pivot = bundle.bone_pivots[bone_index]
    local_transform = np.eye(4, dtype=np.float32)
    local_transform[:3, :3] = rotation_world
    local_transform[:3, 3] = pivot - rotation_world @ pivot
    parent_index = int(bundle.bone_parents[bone_index])
    world_transform = (
        local_transform
        if parent_index < 0
        else world_transforms[parent_index] @ local_transform
    )
    world_transforms.append(world_transform)

  posed_vertices = bundle.rest_weights * shaped_vertices
  for bone_index, transform in enumerate(world_transforms):
    bone_weight = bundle.active_weights[:, bone_index : bone_index + 1]
    posed_vertices += bone_weight * (
        shaped_vertices @ transform[:3, :3].T + transform[:3, 3]
    )
  return posed_vertices.astype(np.float32)


def _prepare_texture_file(
    source_path: pathlib.Path | None = None,
    *,
    source_bytes: bytes | None = None,
    scratch_directory: pathlib.Path,
    output_stem: str,
    max_texture_dim: int,
    tint_linear_rgb: tuple[float, float, float] | None,
) -> str:
  """Optionally resizes/tints a PNG/byte texture into `scratch_directory`."""
  needs_tint = tint_linear_rgb is not None and tuple(
      round(channel, 3) for channel in tint_linear_rgb
  ) != (1.0, 1.0, 1.0)
  if source_bytes is not None:
    encoded = np.frombuffer(source_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
    if image_bgr is None:
      raise ValueError(
          f"Failed to decode embedded texture bytes: {output_stem}"
      )
  elif source_path is not None:
    image_bgr = cv2.imread(str(source_path), cv2.IMREAD_UNCHANGED)
    if image_bgr is None:
      raise FileNotFoundError(f"Failed to read texture image: {source_path}")
  else:
    raise ValueError(f"No texture source provided for {output_stem}.")

  height, width = image_bgr.shape[:2]
  needs_resize = max(height, width) > max_texture_dim
  if (
      source_bytes is None
      and source_path is not None
      and not needs_resize
      and not needs_tint
  ):
    return str(source_path)

  if needs_resize:
    scale = float(max_texture_dim) / float(max(height, width))
    target_size = (
        max(1, int(round(width * scale))),
        max(1, int(round(height * scale))),
    )
    image_bgr = cv2.resize(image_bgr, target_size, interpolation=cv2.INTER_AREA)

  if needs_tint and tint_linear_rgb is not None:
    alpha_channel: np.ndarray | None = None
    if image_bgr.ndim == 2:
      image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    elif image_bgr.shape[2] == 4:
      alpha_channel = image_bgr[:, :, 3:4]
      image_bgr = image_bgr[:, :, :3]

    if np.issubdtype(image_bgr.dtype, np.integer):
      max_val = float(np.iinfo(image_bgr.dtype).max)
      rgb = (
          cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
          / max_val
      )
      if alpha_channel is not None:
        alpha_u8 = (
            np.clip(alpha_channel.astype(np.float32) / max_val, 0.0, 1.0)
            * 255.0
            + 0.5
        ).astype(np.uint8)
      else:
        alpha_u8 = None
    else:
      rgb = np.clip(
          cv2.cvtColor(image_bgr.astype(np.float32), cv2.COLOR_BGR2RGB),
          0.0,
          1.0,
      )
      if alpha_channel is not None:
        alpha_u8 = (
            np.clip(alpha_channel.astype(np.float32), 0.0, 1.0) * 255.0 + 0.5
        ).astype(np.uint8)
      else:
        alpha_u8 = None

    linear = np.where(
        rgb <= 0.04045, rgb / 12.92, np.power((rgb + 0.055) / 1.055, 2.4)
    )
    linear *= np.array(tint_linear_rgb, dtype=np.float32)
    tinted_rgb = gnm_studio.linear_rgb_to_srgb(linear)
    image_bgr = cv2.cvtColor(
        (np.clip(tinted_rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8),
        cv2.COLOR_RGB2BGR,
    )
    if alpha_u8 is not None:
      image_bgr = np.concatenate([image_bgr, alpha_u8], axis=2)

  destination_path = scratch_directory / f"{output_stem}.png"
  if not cv2.imwrite(str(destination_path), image_bgr):
    raise OSError(f"Failed to write prepared texture to {destination_path}.")
  return str(destination_path)


def _build_material_bsdf_dict(
    material: AvatarMaterial,
    *,
    material_index: int,
    scratch_directory: pathlib.Path,
    max_texture_dim: int,
) -> dict[str, Any]:
  """Constructs a Mitsuba Principled/normalmap BSDF dict for an avatar part."""
  if material.albedo_path is not None or material.albedo_bytes is not None:
    albedo_file = _prepare_texture_file(
        material.albedo_path,
        source_bytes=material.albedo_bytes,
        scratch_directory=scratch_directory,
        output_stem=f"material_{material_index}_albedo",
        max_texture_dim=max_texture_dim,
        tint_linear_rgb=material.base_color,
    )
    base_color_spec: dict[str, Any] = {
        "type": "bitmap",
        "filename": albedo_file,
    }
  else:
    base_color_spec = {"type": "rgb", "value": list(material.base_color)}

  base_bsdf: dict[str, Any] = {
      "type": "principled",
      "base_color": base_color_spec,
      "roughness": material.roughness,
      "specular": material.specular,
  }
  if material.normal_path is not None or material.normal_bytes is not None:
    normal_file = _prepare_texture_file(
        material.normal_path,
        source_bytes=material.normal_bytes,
        scratch_directory=scratch_directory,
        output_stem=f"material_{material_index}_normal",
        max_texture_dim=max_texture_dim,
        tint_linear_rgb=None,
    )
    return {
        "type": "normalmap",
        "normalmap": {"type": "bitmap", "filename": normal_file, "raw": True},
        "bsdf": base_bsdf,
    }
  return base_bsdf


@pytree.pytree_dataclass
class OpenXRAvatarVisualizer(base.Visualizer):
  """Renders a rigged OpenXR avatar driven by fitted GNM parameters.

  Attributes:
    bundle: Preloaded `OpenXRAvatarBundle` containing rest geometry, OpenXR
      blendshape basis, LBS weights, and material definitions.
    gnm_version: GNM major version used by `OpenXRConversion`.
    expression_key: `routing` path to GNM expression parameters.
    rotations_key: `routing` path to GNM joint rotation parameters.
    mask_key: Optional `routing` path to collection validity mask.
    image_size: Render `(width, height)` in pixels.
    spp: Samples per pixel for Mitsuba studio direct rendering.
    denoise_strength: OpenCV non-local means strength (`0.0` skips).
    max_texture_dim: Maximum texture edge length in pixels.
    background_color: Studio uint8 RGB background tuple.
    stabilization_frames: Initial frame window averaged for neutral eye gaze.
    device: Target Mitsuba execution device.
    converter_model_path: Optional explicit `.tflite` or converter directory
      passed to `OpenXRConversion.from_remote`.
    absolute_head_rotation: Whether to mirror the subject's absolute head
      orientation (tilt, yaw, pitch) instead of anchoring frame 0 to upright.
    remote_source: Remote distribution source passed to
      `OpenXRConversion.from_remote`.
  """

  bundle: OpenXRAvatarBundle = pytree.field(pytree_node=False)
  gnm_version: gnm_specs.GNMMajorVersion = pytree.field(
      default=gnm_specs.GNMMajorVersion.V4,
      pytree_node=False,
  )
  expression_key: routing.Key[parameter_container.Parameter] = routing.key(
      "parameters.gnm.expression",
      access=routing.Access.READ,
      payload_type=parameter_container.Parameter,
  )
  rotations_key: routing.Key[parameter_container.Parameter] = routing.key(
      "parameters.gnm.rotations",
      access=routing.Access.READ,
      payload_type=parameter_container.Parameter,
  )
  mask_key: routing.Key[object] | None = routing.key(
      "collection.mask",
      access=routing.Access.READ,
      payload_type=jt.Bool[jt.ArrayLike, "..."],
      optional=True,
  )
  image_size: tuple[int, int] = pytree.field(
      default=(384, 480), pytree_node=False
  )
  spp: int = pytree.field(default=24, pytree_node=False)
  denoise_strength: float = pytree.field(default=3.0, pytree_node=False)
  max_texture_dim: int = pytree.field(default=1024, pytree_node=False)
  background_color: base.RgbColor = pytree.field(
      default=_DEFAULT_STUDIO_BACKGROUND_RGB,
      pytree_node=False,
  )
  stabilization_frames: int = pytree.field(default=6, pytree_node=False)
  device: gnm_mesh.RenderDevice = pytree.field(
      default=gnm_mesh.RenderDevice.AUTO,
      pytree_node=False,
  )
  converter_model_path: epath.PathLike | None = pytree.field(
      default=None,
      pytree_node=False,
  )
  absolute_head_rotation: bool = pytree.field(
      default=True,
      pytree_node=False,
  )
  world_to_yup: (
      jt.Float[np.ndarray, "3 3"] | Sequence[Sequence[float]] | None
  ) = pytree.field(
      default=None,
      pytree_node=False,
  )
  remote_source: gnm_shape_specs.GNMRemoteSource | None = pytree.field(
      default=None,
      pytree_node=False,
  )

  def __post_init__(self) -> None:
    """Validates image dimensions, sampling, color, and routing key roots."""
    super().__post_init__()
    base.validate_positive_size(self.image_size, "image_size")
    base.validate_min_value(self.spp, 1, "spp")
    base.validate_min_value(self.denoise_strength, 0.0, "denoise_strength")
    base.validate_min_value(self.max_texture_dim, 2, "max_texture_dim")
    base.validate_min_value(
        self.stabilization_frames, 1, "stabilization_frames"
    )
    if len(self.background_color) != 3:
      raise ValueError(
          "Expected background_color to have 3 RGB channels, got"
          f" {self.background_color!r}."
      )
    for channel_index, channel_value in enumerate(self.background_color):
      base.validate_range(
          channel_value,
          0,
          255,
          f"background_color[{channel_index}]",
      )
    base.validate_key_root(self.expression_key, "parameters")
    base.validate_key_root(self.rotations_key, "parameters")
    if self.mask_key is not None:
      base.validate_key_root(self.mask_key, "collection")
    if self.world_to_yup is not None:
      matrix = np.asarray(self.world_to_yup, dtype=np.float32)
      if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError(
            "Expected world_to_yup to be a finite (3, 3) matrix, got shape"
            f" {matrix.shape}."
        )
      object.__setattr__(
          self,
          "world_to_yup",
          tuple(tuple(float(v) for v in row) for row in matrix),
      )

  @property
  def routing_keys(self) -> routing.RoutingKeyTree:
    return routing.collect_routing_keys(
        self,
        skip_fields=("bundle",),
    )

  def visualize(
      self,
      collection: collection_module.Collection,
      parameters: parameter_module.FittingParameters | None = None,
      *,
      canvas: base.CanvasArray | None = None,
  ) -> base.CanvasArray:
    """Renders OpenXR avatar frames for all valid views in `collection`."""
    del canvas
    resolved_parameters = pending.require(
        parameters, "OpenXRAvatarVisualizer.visualize parameters"
    )
    expression_subpath = base.validate_key_root(
        self.expression_key, "parameters"
    )
    rotations_subpath = base.validate_key_root(self.rotations_key, "parameters")
    expression_param = pending.require(
        resolved_parameters.get_by_path(expression_subpath),
        str(self.expression_key),
        parameter_container.Parameter,
    )
    rotations_param = pending.require(
        resolved_parameters.get_by_path(rotations_subpath),
        str(self.rotations_key),
        parameter_container.Parameter,
    )

    num_people, num_frames, num_views = collection.batch_shape
    collection_mask = self._resolve_mask(collection)
    width, height = self.image_size
    output_canvas = np.broadcast_to(
        np.asarray(self.background_color, dtype=np.uint8),
        (num_people, num_frames, num_views, height, width, 3),
    ).copy()
    if not np.any(collection_mask):
      return output_canvas

    expression_array = np.asarray(
        expression_param[:, :num_frames, :]
        .broadcast_to((num_people, num_frames, 1))
        .value[:, :, 0],
        dtype=np.float32,
    )
    rotations_array = np.asarray(
        rotations_param[:, :num_frames, :]
        .broadcast_to((num_people, num_frames, 1))
        .value[:, :, 0],
        dtype=np.float32,
    )
    converter = openxr_conversion.OpenXRConversion.from_remote(
        self.gnm_version,
        source=(
            self.remote_source
            if self.remote_source is not None
            else gnm_shape_specs.GNMRemoteSource.HTTP
        ),
        model_path=self.converter_model_path,
    )

    with (
        tempfile.TemporaryDirectory() as scratch_dir_str,
        gnm_mesh.set_render_device(self.device),
    ):
      scratch_dir = pathlib.Path(scratch_dir_str)
      material_bsdfs = [
          mi.load_dict(
              _build_material_bsdf_dict(
                  material,
                  material_index=index,
                  scratch_directory=scratch_dir,
                  max_texture_dim=self.max_texture_dim,
              )
          )
          for index, material in enumerate(self.bundle.materials)
      ]
      fov_x = float(
          math.degrees(
              2.0 * math.atan(36.0 / (2.0 * self.bundle.focal_length_mm))
          )
      )
      sensor = mi.load_dict({
          "type": "perspective",
          "fov": fov_x,
          "to_world": mi.ScalarTransform4f.look_at(
              origin=[0.0, -1.00, self.bundle.target_z + 0.01],
              target=[0.0, 0.0, self.bundle.target_z],
              up=[0, 0, 1],
          ),
          "film": {
              "type": "hdrfilm",
              "width": width,
              "height": height,
              "pixel_format": "rgba",
              "rfilter": {"type": "gaussian"},
          },
          "sampler": {"type": "independent", "sample_count": self.spp},
      })

      for person_index in range(num_people):
        raw_openxr = converter.pca_to_openxr(expression_array[person_index])
        aligned_openxr = align_openxr_weights(
            raw_openxr,
            self.bundle.openxr_names,
            source_names=converter.output_expression_names,
        )
        calibrated_openxr = apply_eyelid_wink_calibration(
            aligned_openxr, self.bundle.openxr_names
        )
        head_mats, left_eye_mats, right_eye_mats = (
            compute_relative_head_and_eye_rotations(
                rotations_array[person_index],
                stabilization_frames=self.stabilization_frames,
                valid_mask=np.any(collection_mask[person_index], axis=-1),
                world_to_yup=self.world_to_yup,
                absolute_head_rotation=self.absolute_head_rotation,
            )
        )
        for frame_index in range(num_frames):
          valid_views = np.flatnonzero(
              collection_mask[person_index, frame_index]
          )
          if valid_views.size == 0:
            continue
          rendered = self._render_single_frame(
              openxr_weights=calibrated_openxr[frame_index],
              head_rotation_yup=head_mats[frame_index],
              left_eye_rotation_yup=left_eye_mats[frame_index],
              right_eye_rotation_yup=right_eye_mats[frame_index],
              material_bsdfs=material_bsdfs,
              sensor=sensor,
          )
          output_canvas[person_index, frame_index, valid_views] = rendered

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
      openxr_weights: jt.Float[np.ndarray, "B"],
      head_rotation_yup: jt.Float[np.ndarray, "3 3"],
      left_eye_rotation_yup: jt.Float[np.ndarray, "3 3"],
      right_eye_rotation_yup: jt.Float[np.ndarray, "3 3"],
      material_bsdfs: Sequence["mi.BSDF"],
      sensor: "mi.Sensor",
  ) -> jt.UInt8[np.ndarray, "H W 3"]:
    """Deforms the avatar rig for one frame and renders studio lighting."""
    posed_vertices = deform_avatar_vertices(
        self.bundle,
        openxr_weights=openxr_weights,
        head_rotation_yup=head_rotation_yup,
        left_eye_rotation_yup=left_eye_rotation_yup,
        right_eye_rotation_yup=right_eye_rotation_yup,
    )
    target_z = self.bundle.target_z
    z_max = self.bundle.z_max
    scene_dict: dict[str, Any] = {
        "type": "scene",
        "integrator": {
            "type": "direct",
            "emitter_samples": 4,
            "bsdf_samples": 1,
            "hide_emitters": True,
        },
        "world": {
            "type": "constant",
            "radiance": {"type": "rgb", "value": list(_DEFAULT_WORLD_RADIANCE)},
        },
        "key": gnm_studio.build_rect_area_light_dict(
            origin_world=[0.75, -1.0, z_max + 0.30],
            target_world=[0.0, 0.0, target_z],
            width=1.25,
            height=1.25,
            energy_watts=42.0,
            color=(1.0, 0.98, 0.95),
            up_vector=(0.0, 0.0, 1.0),
        ),
        "fill": gnm_studio.build_rect_area_light_dict(
            origin_world=[-0.95, -0.75, z_max + 0.08],
            target_world=[0.0, 0.0, target_z],
            width=1.45,
            height=1.45,
            energy_watts=22.0,
            color=(0.90, 0.94, 1.0),
            up_vector=(0.0, 0.0, 1.0),
        ),
        "rim": gnm_studio.build_rect_area_light_dict(
            origin_world=[0.0, 0.85, z_max + 0.35],
            target_world=[0.0, 0.0, target_z],
            width=1.15,
            height=1.15,
            energy_watts=24.0,
            color=(0.96, 0.98, 1.0),
            up_vector=(0.0, 0.0, 1.0),
        ),
    }

    for material_index, submesh in enumerate(self.bundle.submeshes):
      if len(submesh.triangles) == 0:
        continue
      submesh_vertices = posed_vertices[submesh.vertex_indices]
      vertex_normals = gnm_studio.compute_smooth_vertex_normals(
          submesh_vertices, submesh.triangles
      )
      properties = mi.Properties()
      properties["bsdf"] = material_bsdfs[material_index]
      scene_dict[f"avatar_part_{material_index}"] = (
          render_gnm_mitsuba.create_mitsuba_mesh(
              vertices=submesh_vertices,
              faces=submesh.triangles,
              texture_coordinates=submesh.uv,
              vertex_normals=vertex_normals,
              properties=properties,
          )
      )

    rgba = np.asarray(
        mi.render(mi.load_dict(scene_dict), sensor=sensor, spp=self.spp),
        dtype=np.float32,
    )
    alpha = np.clip(rgba[..., 3:4], 0.0, 1.0)
    linear_rgb = np.where(
        alpha > 1e-6, rgba[..., :3] / np.maximum(alpha, 1e-6), 0.0
    )
    foreground_srgb = gnm_studio.linear_rgb_to_srgb(linear_rgb)
    foreground_uint8 = gnm_studio.denoise_uint8_image(
        (np.clip(foreground_srgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8),
        self.denoise_strength,
    )
    foreground_float = foreground_uint8.astype(np.float32) / 255.0
    studio_bg = np.asarray(self.background_color, dtype=np.float32) / 255.0
    composited = np.clip(
        foreground_float * alpha + studio_bg * (1.0 - alpha), 0.0, 1.0
    )
    return (composited * 255.0 + 0.5).astype(np.uint8)
