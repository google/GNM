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

"""PnP rigid alignment pre-initialization processor for GNM fitting."""

import dataclasses
import itertools

from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import landmarks as landmarks_module
from gnm.prediction.fitter import math as fitter_math
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.initialization import pnp as pnp_module
from gnm.prediction.fitter.processors import base as base_module
from gnm.shape import gnm_common
from gnm.shape import gnm_numpy
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np


@pytree.pytree_dataclass
class GNMPnPInitializer(base_module.Processor):
  """Initializes rigid global orientation and translation via PnP.

  Uses 2D landmark observations and 3D GNM mesh vertices to estimate
  rigid camera-to-object extrinsics using OpenCV PnP, transforming the
  resulting camera-frame pose back into world-space coordinates.

  Attributes:
    gnm_np: NumPy GNM shape model instance (`gnm_numpy.GNM`) used to evaluate
      neutrality.
    landmark_key: Absolute routing key of the landmark entry within the
      observation collection.
    camera_key: Absolute routing key of the camera within FittingParameters.
    gnm_key: Absolute routing key of the GNM parameters within
      FittingParameters.
    min_landmarks: Minimum number of visible/valid landmarks required for PnP.
    initialize_translations: Whether to update world translation in parameters.
    initialize_rotations: Whether to update root joint rotation in parameters.
    batch_size: Maximum chunk size when evaluating the GNM model across batch
      instances. None disables chunking.
    use_ransac: Whether to use RANSAC during PnP solving.
    smoothing_window: Moving average boxcar window length for trajectory
      smoothing along frames.
  """

  gnm_np: gnm_numpy.GNM = pytree.field(pytree_node=False)
  landmark_key: routing.Key[landmarks_module.Landmarks] = routing.key(
      "collection.landmarks",
      access=routing.Access.READ,
      payload_type=landmarks_module.Landmarks,
  )
  camera_key: routing.Key[camera_module.Camera] = routing.key(
      "parameters.camera",
      access=routing.Access.READ,
      payload_type=camera_module.Camera,
  )
  gnm_key: routing.Key[param_module.GNMParameters] = routing.key(
      "parameters.gnm",
      access=routing.Access.READ_WRITE,
      payload_type=param_module.GNMParameters,
  )
  min_landmarks: int = pytree.field(default=4, pytree_node=False)
  initialize_translations: bool = pytree.field(default=True, pytree_node=False)
  initialize_rotations: bool = pytree.field(default=True, pytree_node=False)
  batch_size: int | None = pytree.field(default=64, pytree_node=False)
  use_ransac: bool = pytree.field(default=True, pytree_node=False)
  smoothing_window: int = pytree.field(default=1, pytree_node=False)

  def __post_init__(self) -> None:
    super().__post_init__()
    container_roots = frozenset(("collection", "parameters"))
    routing.require_absolute_path(
        self.landmark_key, allowed_roots=container_roots
    )
    routing.require_absolute_path(
        self.camera_key, allowed_roots=container_roots
    )
    routing.require_absolute_path(self.gnm_key, allowed_roots=container_roots)
    if self.batch_size is not None and self.batch_size <= 0:
      raise ValueError(
          "batch_size must be a positive integer or None, got"
          f" {self.batch_size}."
      )
    if self.smoothing_window < 1:
      raise ValueError(
          f"smoothing_window must be >= 1, got {self.smoothing_window}."
      )

  def process(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters,
  ) -> tuple[collection_module.Collection, param_module.FittingParameters]:
    """Estimates rigid alignment via PnP and updates fitting parameters.

    Args:
      collection: Target landmark observations Collection.
      parameters: Current composite FittingParameters container.

    Returns:
      A tuple of (collection, parameters) with updated GNM pose parameters.
    """
    resolved_camera = pending.require(
        base_module.resolve_container_read(
            collection, parameters, self.camera_key
        ),
        self.camera_key,
        camera_module.Camera,
    )
    gnm_params = pending.require(
        base_module.resolve_container_read(
            collection, parameters, self.gnm_key
        ),
        self.gnm_key,
        param_module.GNMParameters,
    )
    landmarks_entry = pending.require(
        base_module.resolve_container_read(
            collection, parameters, self.landmark_key
        ),
        self.landmark_key,
        landmarks_module.Landmarks,
    )
    if landmarks_entry.correspondences is None:
      raise ValueError(
          "Correspondences not found in collection landmarks"
          f" '{self.landmark_key}'."
      )
    combined_mask = _resolve_combined_landmark_mask(
        collection=collection, landmarks_entry=landmarks_entry
    )

    pnp_result = _solve_gnm_pnp(
        landmarks_entry=landmarks_entry,
        gnm_np=self.gnm_np,
        gnm_params=gnm_params,
        camera=resolved_camera,
        combined_mask=combined_mask,
        min_landmarks=self.min_landmarks,
        batch_size=self.batch_size,
        solve_params=pnp_module.SolvePnPParams(use_ransac=self.use_ransac),
    )

    view_weights = _compute_view_weights(
        landmarks_entry=landmarks_entry, combined_mask=combined_mask
    )

    batch_pfu = landmarks_entry.points.shape[:3]
    root_joint_bind_pose = _compute_root_joint_bind_pose(
        gnm_np=self.gnm_np,
        identity_value=gnm_params.identity.broadcast_to(batch_pfu).value,
        target_shape=(*batch_pfu, 3),
    )

    updated_gnm_params = _apply_gnm_pnp_alignment(
        gnm_params=gnm_params,
        camera=resolved_camera,
        pnp_result=pnp_result,
        view_weights=view_weights,
        initialize_translations=self.initialize_translations,
        initialize_rotations=self.initialize_rotations,
        root_joint_bind_pose=root_joint_bind_pose,
        smoothing_window=self.smoothing_window,
    )

    return base_module.apply_container_write(
        collection,
        parameters,
        self.gnm_key,
        updated_gnm_params,
    )


def _solve_gnm_pnp(
    *,
    landmarks_entry: landmarks_module.Landmarks,
    gnm_np: gnm_numpy.GNM,
    gnm_params: param_module.GNMParameters,
    camera: camera_module.Camera,
    combined_mask: jt.Bool[jt.Array, "P F U L"],
    min_landmarks: int,
    batch_size: int | None,
    solve_params: pnp_module.SolvePnPParams,
) -> pnp_module.PnPResult:
  """Solves single-frame PnP across `(P, F, U)` for GNM neutral landmarks."""
  points_np = np.asarray(landmarks_entry.points, dtype=np.float64)
  weights_np = np.asarray(landmarks_entry.weights, dtype=np.float64)
  mask_np = np.asarray(combined_mask, dtype=bool)
  num_people, num_frames, num_views = points_np.shape[:3]

  pnp_rotations = np.broadcast_to(
      np.eye(3, dtype=np.float64), (num_people, num_frames, num_views, 3, 3)
  ).copy()
  pnp_translations = np.zeros(
      (num_people, num_frames, num_views, 3), dtype=np.float64
  )
  valid_mask = np.zeros((num_people, num_frames, num_views), dtype=bool)

  broadcast_gnm = gnm_params.broadcast_to((num_people, num_frames, 1))
  camera_pfu = camera.broadcast_to((num_people, num_frames, num_views))
  correspondences = landmarks_entry.correspondences
  assert correspondences is not None
  for (
      start_index,
      end_index,
      chunk_points_3d,
  ) in pnp_module.iter_posed_landmarks_3d(
      gnm_np,
      broadcast_gnm,
      correspondences,
      include_pose=False,
      batch_size=batch_size,
  ):
    for flat_index in range(start_index, end_index):
      person_index = flat_index // num_frames
      frame_index = flat_index % num_frames
      landmarks_3d_pf = chunk_points_3d[flat_index - start_index]
      for view_index in range(num_views):
        single_result = pnp_module.extrinsics_from_pnp_single_frame(
            landmarks_2d=points_np[person_index, frame_index, view_index],
            weights=weights_np[person_index, frame_index, view_index],
            landmarks_3d=landmarks_3d_pf,
            camera=camera_pfu[person_index, frame_index, view_index],
            min_landmarks=min_landmarks,
            mask=mask_np[person_index, frame_index, view_index],
            solve_params=solve_params,
        )
        pnp_rotations[person_index, frame_index, view_index] = (
            single_result.rotation
        )
        pnp_translations[person_index, frame_index, view_index] = (
            single_result.translation
        )
        valid_mask[person_index, frame_index, view_index] = (
            single_result.success
        )

  return pnp_module.PnPResult(
      rotations=pnp_rotations,
      translations=pnp_translations,
      valid_mask=valid_mask,
  )


def _apply_gnm_pnp_alignment(
    gnm_params: param_module.GNMParameters,
    camera: camera_module.Camera,
    pnp_result: pnp_module.PnPResult,
    view_weights: jt.Float[np.ndarray, "P F U"],
    initialize_translations: bool,
    initialize_rotations: bool,
    root_joint_bind_pose: jt.Float[jt.Array, "... 3"] | None = None,
    smoothing_window: int = 1,
) -> param_module.GNMParameters:
  """Transforms PnP extrinsics to world space and updates GNM parameters."""
  pnp_rotations = np.asarray(pnp_result.rotations, dtype=np.float64)
  pnp_translations = np.asarray(pnp_result.translations, dtype=np.float64)
  valid_mask = np.asarray(pnp_result.valid_mask, dtype=bool)

  if pnp_rotations.ndim == 4:
    pnp_rotations = pnp_rotations[:, :, np.newaxis, :, :]
    pnp_translations = pnp_translations[:, :, np.newaxis, :]
    valid_mask = valid_mask[:, :, np.newaxis]
  if view_weights.ndim == 2:
    view_weights = view_weights[:, :, np.newaxis]

  batch_pfu = pnp_rotations.shape[:-2]
  camera_pfu = camera.broadcast_to(batch_pfu)
  camera_rotation_matrix = jnp.asarray(
      gnm_common.axis_angle_to_rotation_matrix(camera_pfu.rotation.value),
      dtype=jnp.float32,
  )
  camera_position = jnp.asarray(camera_pfu.position.value, dtype=jnp.float32)

  r_cam = np.broadcast_to(
      np.asarray(camera_rotation_matrix, dtype=np.float64),
      (*batch_pfu, 3, 3),
  )
  c_cam = np.broadcast_to(
      np.asarray(camera_position, dtype=np.float64),
      (*batch_pfu, 3),
  )

  # World object rotation: R_world = R_cam.T @ R_pnp
  # World object translation: t_world = R_cam.T @ t_pnp + c_cam
  r_world = np.einsum("...ji,...jk->...ik", r_cam, pnp_rotations)
  t_world = np.einsum("...ji,...j->...i", r_cam, pnp_translations) + c_cam

  if root_joint_bind_pose is None:
    pivot_joint = np.zeros((*batch_pfu, 3), dtype=np.float64)
  else:
    pivot_joint = np.broadcast_to(
        np.asarray(root_joint_bind_pose, dtype=np.float64),
        (*batch_pfu, 3),
    )

  # PnP solves against unposed landmarks (zero root rotation and translation).
  zero_pose = np.zeros_like(pivot_joint)
  composed_root_axis_angle_np, pivoted_translations = (
      fitter_math.transform_gnm_parameters(
          root_rotation=zero_pose,
          translation=zero_pose,
          root_joint_bind_pose=pivot_joint,
          transform_rotation=r_world,
          transform_translation=t_world,
      )
  )

  effective_weights = np.where(
      valid_mask, np.where(view_weights > 0.0, view_weights, 1.0), 0.0
  )

  updated_translation_param = gnm_params.translation
  if initialize_translations:
    trans_reduction_axes = gnm_params.translation.sharing.reduction_axes
    if trans_reduction_axes:
      aggregated_translations = _reduce_weighted_translations(
          pivoted_translations, effective_weights, trans_reduction_axes
      )
      trans_valid_mask = np.any(
          valid_mask, axis=trans_reduction_axes, keepdims=True
      )
    else:
      aggregated_translations = pivoted_translations
      trans_valid_mask = valid_mask

    if 1 not in trans_reduction_axes and batch_pfu[1] > 1:
      track_has_valid = np.any(trans_valid_mask, axis=1, keepdims=True)
      if np.any(track_has_valid):
        identity_rot_mat = np.broadcast_to(
            np.eye(3, dtype=np.float64),
            (*aggregated_translations.shape[:3], 3, 3),
        ).copy()
        _, aggregated_translations = (
            pnp_module.interpolate_and_smooth_trajectories(
                identity_rot_mat,
                aggregated_translations,
                trans_valid_mask,
                smoothing_window=smoothing_window,
            )
        )
        trans_valid_mask = np.broadcast_to(
            track_has_valid, trans_valid_mask.shape
        ).copy()

    trans_valid_mask_jnp = jnp.asarray(trans_valid_mask, dtype=bool)
    trans_target_batch = aggregated_translations.shape[:3]
    fallback_translation = gnm_params.translation.broadcast_to(
        trans_target_batch
    ).value
    candidate_translations = jnp.where(
        trans_valid_mask_jnp[..., jnp.newaxis],
        jnp.asarray(aggregated_translations, dtype=jnp.float32),
        fallback_translation,
    )
    updated_translation_param = gnm_params.translation.update(
        candidate_translations,
        mask=trans_valid_mask_jnp,
    )

  updated_rotations_param = gnm_params.rotations
  if initialize_rotations:
    rot_reduction_axes = gnm_params.rotations.sharing.reduction_axes
    if rot_reduction_axes:
      aggregated_rotvec = _reduce_weighted_rotations(
          composed_root_axis_angle_np,
          effective_weights=effective_weights,
          axes=rot_reduction_axes,
      )
      rot_valid_mask = np.any(
          valid_mask, axis=rot_reduction_axes, keepdims=True
      )
    else:
      aggregated_rotvec = np.asarray(
          composed_root_axis_angle_np, dtype=np.float32
      )
      rot_valid_mask = valid_mask

    if 1 not in rot_reduction_axes and batch_pfu[1] > 1:
      track_has_valid = np.any(rot_valid_mask, axis=1, keepdims=True)
      if np.any(track_has_valid):
        aggregated_rot_mat = np.asarray(
            gnm_common.axis_angle_to_rotation_matrix(
                jnp.asarray(aggregated_rotvec, dtype=jnp.float32)
            ),
            dtype=np.float64,
        )
        zero_trans = np.zeros(
            (*aggregated_rotvec.shape[:3], 3), dtype=np.float64
        )
        smoothed_rot_mat, _ = pnp_module.interpolate_and_smooth_trajectories(
            aggregated_rot_mat,
            zero_trans,
            rot_valid_mask,
            smoothing_window=smoothing_window,
        )
        aggregated_rotvec = np.asarray(
            gnm_common.rotation_matrix_to_axis_angles(
                jnp.asarray(smoothed_rot_mat, dtype=jnp.float32)
            ),
            dtype=np.float32,
        )
        rot_valid_mask = np.broadcast_to(
            track_has_valid, rot_valid_mask.shape
        ).copy()

    composed_root_axis_angle = jnp.asarray(aggregated_rotvec, dtype=jnp.float32)
    rot_valid_mask_jnp = jnp.asarray(rot_valid_mask, dtype=bool)
    rot_target_batch = aggregated_rotvec.shape[:3]
    fallback_rotations = gnm_params.rotations.broadcast_to(
        rot_target_batch
    ).value
    masked_root_axis_angle = jnp.where(
        rot_valid_mask_jnp[..., jnp.newaxis],
        composed_root_axis_angle,
        fallback_rotations[..., 0, :],
    )
    candidate_rotations = fallback_rotations.at[..., 0, :].set(
        masked_root_axis_angle
    )
    updated_rotations_param = gnm_params.rotations.update(
        candidate_rotations,
        mask=rot_valid_mask_jnp,
    )

  return dataclasses.replace(
      gnm_params,
      translation=updated_translation_param,
      rotations=updated_rotations_param,
  )


def _compute_root_joint_bind_pose(
    gnm_np: gnm_numpy.GNM,
    identity_value: jt.Float[jt.Array, "... D"] | None,
    target_shape: tuple[int, ...],
) -> jt.Float[jt.Array, "... 3"]:
  """Computes the bind-pose root joint position j_0 from the GNM model."""
  if identity_value is None:
    return jnp.zeros(target_shape, dtype=jnp.float32)
  identity_array = np.asarray(identity_value, dtype=np.float32)
  batch_shape = identity_array.shape[:-1]
  identity_dim = identity_array.shape[-1]
  flat_batch_size = max(int(np.prod(batch_shape)), 1)
  flat_identity = identity_array.reshape((flat_batch_size, identity_dim))
  joints_bind_pose = jnp.asarray(
      gnm_np.joint_positions_bind_pose(flat_identity), dtype=jnp.float32
  )
  root_joint = joints_bind_pose[..., 0, :].reshape((*batch_shape, 3))
  while root_joint.ndim < len(target_shape):
    root_joint = jnp.expand_dims(root_joint, axis=-2)
  return jnp.broadcast_to(root_joint, target_shape)


def _resolve_combined_landmark_mask(
    collection: collection_module.Collection,
    landmarks_entry: landmarks_module.Landmarks,
) -> jt.Bool[jt.Array, "P F U L"]:
  """Combines per-landmark and observation-level masks into `(P, F, U, L)`."""
  combined_mask = landmarks_entry.mask
  if collection.mask is not None:
    combined_mask = combined_mask & collection.mask[..., jnp.newaxis]
  return combined_mask


def _compute_view_weights(
    landmarks_entry: landmarks_module.Landmarks,
    combined_mask: jt.Bool[jt.ArrayLike, "P F U L"],
) -> jt.Float[np.ndarray, "P F U"]:
  """Computes per-view summed landmark weights under `combined_mask`."""
  combined_mask_np = np.asarray(combined_mask, dtype=bool)
  weights_np = np.asarray(landmarks_entry.weights, dtype=np.float64)
  if weights_np.ndim < combined_mask_np.ndim:
    weights_np = np.broadcast_to(weights_np, combined_mask_np.shape)
  return np.sum(np.where(combined_mask_np, weights_np, 0.0), axis=-1)


def _reduce_weighted_rotations(
    rotations: jt.Float[np.ndarray, "P F U 3"],
    *,
    effective_weights: jt.Float[np.ndarray, "P F U"],
    axes: tuple[int, ...],
) -> jt.Float32[np.ndarray, "P_out F_out U_out 3"]:
  """Reduces axis-angle rotations across `axes` on SO(3) with weights."""
  num_people, num_frames, num_views, _ = rotations.shape
  target_p = 1 if 0 in axes else num_people
  target_f = 1 if 1 in axes else num_frames
  target_u = 1 if 2 in axes else num_views

  reduced = np.zeros((target_p, target_f, target_u, 3), dtype=np.float32)
  for p_out, f_out, u_out in itertools.product(
      range(target_p), range(target_f), range(target_u)
  ):
    p_slice: int | slice = slice(None) if 0 in axes else p_out
    f_slice: int | slice = slice(None) if 1 in axes else f_out
    u_slice: int | slice = slice(None) if 2 in axes else u_out

    bucket_rotations = rotations[p_slice, f_slice, u_slice].reshape(-1, 3)
    bucket_weights = effective_weights[p_slice, f_slice, u_slice].reshape(-1)
    positive_mask = bucket_weights > 0.0
    if np.any(positive_mask):
      reduced[p_out, f_out, u_out] = fitter_math.average_rotations_so3(
          bucket_rotations[positive_mask],
          weights=bucket_weights[positive_mask],
      )
  return reduced


def _reduce_weighted_translations(
    translations: jt.Float[np.ndarray, "P F U 3"],
    effective_weights: jt.Float[np.ndarray, "P F U"],
    axes: int | tuple[int, ...],
) -> jt.Float[np.ndarray, "*batch 3"]:
  """Reduces translations across `axes` using `effective_weights`."""
  total_weights = np.sum(effective_weights, axis=axes, keepdims=True)
  weighted_translations = np.sum(
      translations * effective_weights[..., np.newaxis],
      axis=axes,
      keepdims=True,
  )
  mean_translations = np.mean(translations, axis=axes, keepdims=True)
  return np.where(
      total_weights[..., np.newaxis] > 0.0,
      weighted_translations / np.maximum(total_weights[..., np.newaxis], 1e-8),
      mean_translations,
  )
