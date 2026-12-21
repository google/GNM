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

"""Perspective-n-Point (PnP) algorithms for rigid 2D-to-3D spatial alignment.

Provides functions to estimate rigid 3D-to-2D camera poses or relative spatial
alignments from correspondences between 3D points and 2D landmark
observations using Perspective-n-Point (PnP) solvers.
"""

from collections.abc import Iterator
import dataclasses
import itertools

import cv2
from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import correspondences as correspondences_module
from gnm.prediction.fitter import parameters as param_module
from gnm.shape import gnm_numpy
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np
from scipy.spatial import transform as scipy_transform

# OpenCV's cv2.solvePnP / cv2.solvePnPRansac requires at least 4 2D-3D
# correspondences to uniquely determine a 6-DoF rigid pose.
_MIN_LANDMARKS_FOR_SOLVE_PNP = 4


@dataclasses.dataclass(frozen=True, kw_only=True)
class SolvePnPParams:
  """Configuration parameters for OpenCV PnP / PnP-RANSAC solvers.

  Attributes:
    use_ransac: Whether to use cv2.solvePnPRansac instead of cv2.solvePnP.
    iterations_count: Number of RANSAC iterations when use_ransac is True.
    reprojection_error: RANSAC inlier threshold in pixels.
    confidence: RANSAC confidence probability in (0, 1).
  """

  use_ransac: bool = True
  iterations_count: int = 100
  reprojection_error: float = 8.0
  confidence: float = 0.99


@dataclasses.dataclass(frozen=True, kw_only=True)
class PnPResult:
  """Batched OpenCV object-to-camera PnP solution `(p_cam = R @ p_obj + t)`.

  Attributes:
    rotations: Leading-dims x (3, 3) rotation matrices.
    translations: Leading-dims x (3,) translation vectors.
    valid_mask: Leading-dims boolean mask indicating PnP success.
  """

  rotations: jt.Float[np.ndarray, "... 3 3"]
  translations: jt.Float[np.ndarray, "... 3"]
  valid_mask: jt.Bool[np.ndarray, "..."]


@dataclasses.dataclass(frozen=True, kw_only=True)
class PnPSingleFrameResult:
  """Result of single-frame PnP estimation.

  Attributes:
    success: Whether PnP estimation succeeded.
    rotation: (3, 3) rotation matrix from world to camera frame.
    translation: (3,) translation vector from world to camera frame.
  """

  success: bool
  rotation: jt.Float[np.ndarray, "3 3"]
  translation: jt.Float[np.ndarray, "3"]


def reduce_camera_rotations(
    rotations: jt.Float[np.ndarray, "... 3 3"],
    *,
    axes: int | tuple[int, ...],
    weights: jt.Float[np.ndarray, "..."] | None = None,
    keepdims: bool = True,
) -> jt.Float[np.ndarray, "... 3 3"]:
  """Computes weighted chordal `SO(3)` mean rotation over `axes`.

  Args:
    rotations: Input array of 3x3 rotation matrices of shape (..., 3, 3).
    axes: Axis or tuple of axes to reduce over.
    weights: Optional positive weights broadcastable to the leading batch shape
      of rotations.
    keepdims: Whether to keep reduced dimensions with length 1.

  Returns:
    Reduced rotation matrices of shape matching the reduction specification.

  Raises:
    ValueError: If any axis in `axes` is out of bounds for the leading batch
      dimensions of `rotations`.
  """
  rotations_arr = np.asarray(rotations, dtype=np.float64)
  batch_shape = rotations_arr.shape[:-2]
  batch_ndim = len(batch_shape)

  axes_tuple = (axes,) if isinstance(axes, int) else tuple(axes)
  if not axes_tuple:
    return rotations_arr.astype(rotations.dtype, copy=True)
  if batch_ndim == 0:
    raise ValueError(
        f"Cannot reduce axes {axes_tuple} when rotations has no batch"
        " dimensions."
    )
  for axis in axes_tuple:
    if axis < -batch_ndim or axis >= batch_ndim:
      raise ValueError(
          f"Axis {axis} is out of bounds for rotations with"
          f" batch_ndim={batch_ndim}."
      )
  norm_axes = tuple(
      axis + batch_ndim if axis < 0 else axis for axis in axes_tuple
  )
  norm_axes_set = set(norm_axes)
  kept_axes = tuple(ax for ax in range(batch_ndim) if ax not in norm_axes_set)
  reduced_axes = tuple(ax for ax in range(batch_ndim) if ax in norm_axes_set)

  if keepdims:
    target_shape = tuple(
        1 if ax in norm_axes_set else batch_shape[ax]
        for ax in range(batch_ndim)
    ) + (3, 3)
  else:
    target_shape = tuple(batch_shape[ax] for ax in kept_axes) + (3, 3)

  perm = kept_axes + reduced_axes + (batch_ndim, batch_ndim + 1)
  transposed_rot = np.transpose(rotations_arr, perm)
  num_kept = (
      int(np.prod([batch_shape[ax] for ax in kept_axes])) if kept_axes else 1
  )
  num_reduced = (
      int(np.prod([batch_shape[ax] for ax in reduced_axes]))
      if reduced_axes
      else 1
  )
  reshaped_rot = transposed_rot.reshape((num_kept, num_reduced, 3, 3))

  if weights is not None:
    weights_arr = np.broadcast_to(
        np.asarray(weights, dtype=np.float64), batch_shape
    )
    transposed_weights = np.transpose(weights_arr, kept_axes + reduced_axes)
    reshaped_weights = transposed_weights.reshape((num_kept, num_reduced))
  else:
    reshaped_weights = None

  reduced_rot = np.zeros((num_kept, 3, 3), dtype=np.float64)
  for group_index in range(num_kept):
    sub_rots = reshaped_rot[group_index]
    if reshaped_weights is not None:
      sub_weights = reshaped_weights[group_index]
      positive_mask = sub_weights > 0.0
      if not np.any(positive_mask):
        reduced_rot[group_index] = np.eye(3, dtype=np.float64)
      else:
        valid_rots = sub_rots[positive_mask]
        valid_weights = sub_weights[positive_mask]
        if len(valid_rots) == 1:
          reduced_rot[group_index] = valid_rots[0]
        else:
          mean_rot = scipy_transform.Rotation.from_matrix(valid_rots).mean(
              weights=valid_weights
          )
          reduced_rot[group_index] = mean_rot.as_matrix()
    else:
      if num_reduced == 0:
        reduced_rot[group_index] = np.eye(3, dtype=np.float64)
      elif num_reduced == 1:
        reduced_rot[group_index] = sub_rots[0]
      else:
        mean_rot = scipy_transform.Rotation.from_matrix(sub_rots).mean()
        reduced_rot[group_index] = mean_rot.as_matrix()

  return reduced_rot.reshape(target_shape).astype(rotations.dtype)


def interpolate_and_smooth_trajectories(
    rotations: jt.Float[np.ndarray, "P F U 3 3"],
    translations: jt.Float[np.ndarray, "P F U 3"],
    valid_mask: jt.Bool[np.ndarray, "P F U"],
    *,
    smoothing_window: int = 1,
) -> tuple[
    jt.Float[np.ndarray, "P F U 3 3"],
    jt.Float[np.ndarray, "P F U 3"],
]:
  """Interpolates missing frames per `(P, U)` via SLERP + linear interp.

  Interior missing frames are interpolated using SLERP for rotations and linear
  interpolation for translations. Missing frames before the first valid frame or
  after the last valid frame hold the endpoint valid pose constant. If zero
  frames are valid, returns identity rotations and zero translations.

  Args:
    rotations: Array of 3x3 rotation matrices of shape (P, F, U, 3, 3).
    translations: Array of translations of shape (P, F, U, 3).
    valid_mask: Boolean mask indicating valid frames of shape (P, F, U).
    smoothing_window: Moving average boxcar window length.

  Returns:
    A tuple of (interpolated_rotations, interpolated_translations).

  Raises:
    ValueError: If `smoothing_window < 1`.
  """
  if smoothing_window < 1:
    raise ValueError(f"smoothing_window must be >= 1, got {smoothing_window}.")

  num_people, num_frames, num_views = valid_mask.shape
  out_rotations = np.zeros_like(rotations)
  out_translations = np.zeros_like(translations)

  if num_frames == 0:
    return out_rotations, out_translations

  for person_index, view_index in itertools.product(
      range(num_people), range(num_views)
  ):
    person_rotations = rotations[person_index, :, view_index]
    person_translations = translations[person_index, :, view_index]
    person_mask = valid_mask[person_index, :, view_index]
    valid_indices = np.where(person_mask)[0]

    if len(valid_indices) == 0:
      interpolated_rotations = np.repeat(
          np.eye(3, dtype=rotations.dtype)[np.newaxis, ...],
          num_frames,
          axis=0,
      )
      interpolated_translations = np.zeros(
          (num_frames, 3), dtype=translations.dtype
      )
    elif len(valid_indices) == 1:
      first_valid_index = valid_indices[0]
      interpolated_rotations = np.repeat(
          person_rotations[first_valid_index : first_valid_index + 1],
          num_frames,
          axis=0,
      )
      interpolated_translations = np.repeat(
          person_translations[first_valid_index : first_valid_index + 1],
          num_frames,
          axis=0,
      )
    elif len(valid_indices) == num_frames:
      interpolated_rotations = person_rotations.copy()
      interpolated_translations = person_translations.copy()
    else:
      key_rots = scipy_transform.Rotation.from_matrix(
          person_rotations[valid_indices]
      )
      slerp = scipy_transform.Slerp(valid_indices, key_rots)
      clamped_indices = np.clip(
          np.arange(num_frames), valid_indices[0], valid_indices[-1]
      )
      interpolated_rotations = (
          slerp(clamped_indices).as_matrix().astype(rotations.dtype)
      )
      interpolated_translations = np.zeros(
          (num_frames, 3), dtype=translations.dtype
      )
      for dim_index in range(3):
        interpolated_translations[:, dim_index] = np.interp(
            np.arange(num_frames),
            valid_indices,
            person_translations[valid_indices, dim_index],
        )

    out_rotations[person_index, :, view_index] = interpolated_rotations
    out_translations[person_index, :, view_index] = interpolated_translations

  if smoothing_window > 1:
    smoothed_rot = np.zeros_like(out_rotations)
    smoothed_trans = np.zeros_like(out_translations)
    half_window_left = (smoothing_window - 1) // 2
    half_window_right = smoothing_window // 2 + 1
    for frame_index in range(num_frames):
      start_frame = max(0, frame_index - half_window_left)
      end_frame = min(num_frames, frame_index + half_window_right)
      window_rots = out_rotations[:, start_frame:end_frame, :, :, :]
      smoothed_rot[:, frame_index, :, :, :] = reduce_camera_rotations(
          window_rots, axes=1, keepdims=False
      )
      window_trans = out_translations[:, start_frame:end_frame, :, :]
      smoothed_trans[:, frame_index, :, :] = np.mean(window_trans, axis=1)
    return smoothed_rot, smoothed_trans

  return out_rotations, out_translations


def iter_posed_landmarks_3d(
    gnm_np: gnm_numpy.GNM,
    gnm_params: param_module.GNMParameters,
    correspondences: correspondences_module.CorrespondencesProtocol,
    *,
    include_pose: bool = True,
    batch_size: int | None = 64,
) -> Iterator[tuple[int, int, jt.Float[np.ndarray, "chunk L 3"]]]:
  """Yields `(start_index, end_index, landmarks_3d_chunk)` over `(P * F)`.

  Args:
    gnm_np: GNM model instance (NumPy backend).
    gnm_params: GNM parameters container providing shape and identity.
    correspondences: Correspondence mapping from vertices to landmarks.
    include_pose: Whether to apply root rotations and root translations. When
      False, evaluates in neutral/bind pose with zero rotations and translation.
    batch_size: Maximum chunk size when evaluating the GNM model across
      (num_people * num_frames). If None, evaluates all instances at once.

  Yields:
    Tuples of (start_index, end_index, landmarks_3d_chunk).

  Raises:
    ValueError: If `batch_size is not None and batch_size <= 0`.
  """
  if batch_size is not None and batch_size <= 0:
    raise ValueError(
        f"batch_size must be a positive integer or None, got {batch_size}."
    )

  for batch in param_module.iter_parameter_batches(
      gnm_params, batch_size=batch_size
  ):
    if include_pose:
      rotations = batch["rotations"]
      translation = batch["translation"]
    else:
      rotations = batch["rotations"].copy()
      rotations[..., 0, :] = 0.0
      translation = np.zeros_like(batch["translation"])

    vertices_3d = gnm_np(
        batch["identity"],
        batch["expression"],
        rotations,
        translation,
    )
    chunk_vertices = np.asarray(vertices_3d, dtype=np.float32)
    chunk_len = batch["end_index"] - batch["start_index"]
    if chunk_vertices.ndim == 2:
      chunk_vertices = np.broadcast_to(
          chunk_vertices, (chunk_len, *chunk_vertices.shape)
      )
    chunk_points_3d = np.asarray(
        correspondences.apply(jnp.asarray(chunk_vertices, dtype=jnp.float32)),
        dtype=np.float32,
    )
    chunk_points_3d = chunk_points_3d.reshape(chunk_len, -1, 3)
    yield batch["start_index"], batch["end_index"], chunk_points_3d


def extrinsics_from_pnp_single_frame(
    landmarks_2d: jt.Float[jt.ArrayLike, "num_landmarks 2"],
    weights: jt.Float[jt.ArrayLike, "num_landmarks"],
    landmarks_3d: jt.Float[jt.ArrayLike, "num_landmarks 3"],
    camera: camera_module.Camera,
    min_landmarks: int = _MIN_LANDMARKS_FOR_SOLVE_PNP,
    *,
    mask: jt.Bool[jt.ArrayLike, "num_landmarks"] | None = None,
    solve_params: SolvePnPParams = SolvePnPParams(),
) -> PnPSingleFrameResult:
  """Estimates world-to-camera pose for a single frame via PnP.

  Args:
    landmarks_2d: 2D landmark coordinates (num_landmarks, 2).
    weights: Landmark confidence weights (num_landmarks,).
    landmarks_3d: 3D template landmarks (num_landmarks, 3).
    camera: Camera instance defining projection intrinsics and distortion.
    min_landmarks: Minimum required valid landmarks.
    mask: Optional boolean landmark validity mask (num_landmarks,).
    solve_params: SolvePnP solver parameters.

  Returns:
    PnPSingleFrameResult containing (success, rotation, translation). The
    estimation is unsuccessful if the solved pose is non-finite or places a
    used landmark behind the camera.
  """
  points_2d = np.asarray(landmarks_2d, dtype=np.float64)
  points_3d = np.asarray(landmarks_3d, dtype=np.float64)
  weight_array = np.asarray(weights, dtype=np.float64)

  valid_landmarks_mask = weight_array > 0.0
  if mask is not None:
    valid_landmarks_mask = valid_landmarks_mask & np.asarray(mask, dtype=bool)

  image_size_arr = np.asarray(
      camera.image_size.value, dtype=np.float64
  ).reshape(-1)[:2]
  width, height = float(image_size_arr[0]), float(image_size_arr[1])
  inside_bounds = (
      (points_2d[:, 0] >= 0.0)
      & (points_2d[:, 0] < width)
      & (points_2d[:, 1] >= 0.0)
      & (points_2d[:, 1] < height)
  )
  valid_landmarks_mask = valid_landmarks_mask & inside_bounds

  if np.count_nonzero(valid_landmarks_mask) < min_landmarks:
    return PnPSingleFrameResult(
        success=False,
        rotation=np.eye(3, dtype=np.float64),
        translation=np.zeros((3,), dtype=np.float64),
    )

  object_points = points_3d[valid_landmarks_mask]
  image_points = points_2d[valid_landmarks_mask].copy()

  _, intrinsic_matrix_jnp = camera.get_opencv_matrices()
  intrinsic_matrix = (
      np.asarray(intrinsic_matrix_jnp, dtype=np.float64)
      .reshape(-1, 3, 3)[0]
      .copy()
  )

  skew = float(intrinsic_matrix[0, 1])
  if abs(skew) > 0.0:
    fy = max(abs(float(intrinsic_matrix[1, 1])), 1e-7)
    cy = float(intrinsic_matrix[1, 2])
    image_points[:, 0] = (
        image_points[:, 0] - skew * (image_points[:, 1] - cy) / fy
    )
    intrinsic_matrix[0, 1] = 0.0

  distortion_coefficients = np.zeros((4, 1), dtype=np.float64)

  try:
    if solve_params.use_ransac:
      success, rotation_vector, translation_vector, _ = cv2.solvePnPRansac(
          object_points,
          image_points,
          intrinsic_matrix,
          distortion_coefficients,
          iterationsCount=solve_params.iterations_count,
          reprojectionError=solve_params.reprojection_error,
          confidence=solve_params.confidence,
          flags=cv2.SOLVEPNP_EPNP,
      )
    else:
      success, rotation_vector, translation_vector = cv2.solvePnP(
          object_points,
          image_points,
          intrinsic_matrix,
          distortion_coefficients,
          flags=cv2.SOLVEPNP_EPNP,
      )
  except cv2.error:
    success = False
    rotation_vector = np.zeros((3, 1), dtype=np.float64)
    translation_vector = np.zeros((3, 1), dtype=np.float64)

  if not success:
    return PnPSingleFrameResult(
        success=False,
        rotation=np.eye(3, dtype=np.float64),
        translation=np.zeros((3,), dtype=np.float64),
    )

  rotation_matrix = cv2.Rodrigues(rotation_vector)[0]
  translation = translation_vector.reshape(3)
  depths = object_points @ rotation_matrix[2] + translation[2]
  # cv2 can return success for a non-finite pose or one behind the camera.
  if not (
      np.all(np.isfinite(rotation_matrix))
      and np.all(np.isfinite(translation))
      and np.all(depths > 0.0)
  ):
    return PnPSingleFrameResult(
        success=False,
        rotation=np.eye(3, dtype=np.float64),
        translation=np.zeros((3,), dtype=np.float64),
    )
  return PnPSingleFrameResult(
      success=True,
      rotation=rotation_matrix,
      translation=translation,
  )
