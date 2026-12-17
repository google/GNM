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

"""GMR parameter regression warm-start processor for GNM fitting."""

import itertools

from absl import logging
from gnm.prediction.fitter import bounding_box
from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import landmarks as landmarks_module
from gnm.prediction.fitter import math as fitter_math
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.processors import base as base_module
from gnm.prediction.predictors import gmr as gmr_pred
from gnm.prediction.predictors.core import camera as pred_camera
from gnm.prediction.predictors.core import rectangle
from gnm.prediction.predictors.core import region_of_interest
from gnm.shape import gnm_numpy
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np


@pytree.pytree_dataclass
class GMRProcessor(base_module.Processor):
  """Warm-starts `GNMParameters` in world space using `GMRModel` regression.

  Extracts aspect-matched crops per active `(P, F, U)` entry from valid
  in-frame `collection.landmarks` when `collection.landmarks` is populated (or
  from `collection.boxes` when landmarks are unset/disabled), runs
  `model.predict_from_rois` (passing camera intrinsics when
  `'camera_to_image' in model.required_arguments`), transforms camera-space root
  pose `(R_0, t)` into world space compensating for the bind-pose root joint
  pivot `j_0`, averages joint rotations on `SO(3)` across active views and
  shared `(P, F)` axes, and updates `parameters.gnm`.

  Attributes:
    model: Bound `GMRModel` instance.
    gnm_np: NumPy `GNM` shape model providing parameter dimensions and
      `joint_positions_bind_pose` for root-pivot compensation.
    batch_size: Optional chunk size for `model.predict_from_rois`. When `None`,
      resolves to `model.batch_size` if static, else `32`.
    initialize_identity: Whether to update `gnm.identity`.
    initialize_expression: Whether to update `gnm.expression`.
    initialize_rotations: Whether to update `gnm.rotations`.
    initialize_root: Whether to update `gnm.translation`.
    max_identity_rms: Optional RMS norm cap applied to the GMR identity vectors.
      Defaults to `1.5`. Set to `None` to disable.
    image_key: Input routing key for `collection.image`.
    boxes_key: Input routing key for `collection.boxes`.
    landmarks_key: Optional input routing key for `collection.landmarks`. When
      populated, tight ROIs are built via `model.roi_from_points` over valid
      in-frame landmarks instead of using `collection.boxes`.
    camera_key: Input routing key for `parameters.camera`.
    gnm_key: Input-output routing key for `parameters.gnm`.
  """

  model: gmr_pred.GMRModel = pytree.field(pytree_node=False)
  gnm_np: gnm_numpy.GNM = pytree.field(pytree_node=False)
  batch_size: int | None = pytree.field(default=None, pytree_node=False)
  initialize_identity: bool = pytree.field(default=True, pytree_node=False)
  initialize_expression: bool = pytree.field(default=True, pytree_node=False)
  initialize_rotations: bool = pytree.field(default=True, pytree_node=False)
  initialize_root: bool = pytree.field(default=True, pytree_node=False)
  max_identity_rms: float | None = pytree.field(default=1.5, pytree_node=False)
  image_key: routing.Key[object] = routing.key(
      "collection.image",
      access=routing.Access.READ,
  )
  boxes_key: routing.Key[bounding_box.BoundingBox] = routing.key(
      "collection.boxes",
      access=routing.Access.READ,
      payload_type=bounding_box.BoundingBox,
  )
  landmarks_key: routing.Key[landmarks_module.Landmarks] | None = routing.key(
      "collection.landmarks",
      access=routing.Access.READ,
      payload_type=landmarks_module.Landmarks,
      optional=True,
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

  def __post_init__(self) -> None:
    """Validates `batch_size` and `max_identity_rms`.

    Raises:
      ValueError: If `batch_size` is non-positive, or if `max_identity_rms` is
        non-finite or non-positive.
    """
    super().__post_init__()
    if self.batch_size is not None and self.batch_size <= 0:
      raise ValueError(
          f"batch_size must be positive when provided, got {self.batch_size}."
      )
    if self.max_identity_rms is not None and (
        not np.isfinite(self.max_identity_rms) or self.max_identity_rms <= 0.0
    ):
      raise ValueError(
          "max_identity_rms must be finite and positive when provided, got"
          f" {self.max_identity_rms}."
      )

  def process(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters,
  ) -> tuple[collection_module.Collection, param_module.FittingParameters]:
    """Runs GMR inference and updates `parameters.gnm` in world coordinates.

    Args:
      collection: Observation container with `image`, `boxes`, and optionally
        `landmarks`.
      parameters: Fitting parameters with seeded `camera` and `gnm`.

    Returns:
      `(collection, updated_parameters)` with warm-started `parameters.gnm`.

    Raises:
      ValueError: If `image`, `boxes`, `camera`, or `gnm` is `PENDING`/`None`,
        if zero active `(P, F, U)` ROIs exist, if populated `landmarks` have
        invalid shape, if predicted GMR `(D_id, D_exp, J)` dimensions do not
        match `gnm_np`, or if identity clamping is enabled and predicted
        identity contains non-finite values.
      TypeError: If populated `landmarks` at `landmarks_key` is not an instance
        of `Landmarks`.
    """
    raw_image = self.read_from(collection, parameters, self.image_key)
    if pending.is_pending(raw_image) or raw_image is None:
      raise ValueError(
          "collection.image must be populated before GMRProcessor."
      )
    image_uint8 = np.asarray(raw_image, dtype=np.uint8)

    boxes_entry = pending.require(
        self.read_from(collection, parameters, self.boxes_key),
        "collection.boxes",
        bounding_box.BoundingBox,
    )
    landmarks_entry: landmarks_module.Landmarks | None = None
    if self.landmarks_key is not None:
      raw_landmarks = self.read_from(collection, parameters, self.landmarks_key)
      if not pending.is_pending(raw_landmarks) and raw_landmarks is not None:
        if not isinstance(raw_landmarks, landmarks_module.Landmarks):
          raise TypeError(
              f"Expected '{self.landmarks_key}' to be Landmarks, got"
              f" {type(raw_landmarks).__name__}."
          )
        landmarks_entry = raw_landmarks
    resolved_camera = pending.require(
        self.read_from(collection, parameters, self.camera_key),
        "parameters.camera",
        camera_module.Camera,
    )
    gnm_params = pending.require(
        self.read_from(collection, parameters, self.gnm_key),
        "parameters.gnm",
        param_module.GNMParameters,
    )

    num_people = collection.num_people
    num_frames = collection.num_frames
    num_views = collection.num_views
    (
        num_image_people,
        num_image_frames,
        num_image_views,
        image_height,
        image_width,
    ) = image_uint8.shape[:5]
    if (
        num_image_people not in (1, num_people)
        or num_image_frames not in (1, num_frames)
        or num_image_views not in (1, num_views)
    ):
      raise ValueError(
          f"Image batch shape ({num_image_people}, {num_image_frames},"
          f" {num_image_views}) is incompatible with collection batch shape"
          f" ({num_people}, {num_frames}, {num_views})."
      )
    image_uint8 = np.broadcast_to(
        image_uint8,
        (num_people, num_frames, num_views, image_height, image_width, 3),
    )

    extrinsics_jnp, intrinsics_jnp = resolved_camera.get_opencv_matrices()
    extrinsics = np.broadcast_to(
        np.asarray(extrinsics_jnp, dtype=np.float32),
        (num_people, num_frames, num_views, 4, 4),
    )
    full_intrinsics_k = np.broadcast_to(
        np.asarray(intrinsics_jnp, dtype=np.float32),
        (num_people, num_frames, num_views, 3, 3),
    )

    active_indices, active_rois = _collect_active_rois(
        model=self.model,
        boxes_entry=boxes_entry,
        landmarks_entry=landmarks_entry,
        num_people=num_people,
        num_frames=num_frames,
        num_views=num_views,
        image_width=image_width,
        image_height=image_height,
    )
    if not active_rois:
      raise ValueError("Zero active (P, F, U) ROIs found for GMR inference.")

    roi_source = "landmarks" if landmarks_entry is not None else "boxes"
    logging.info(
        "GMRProcessor running on %d active ROI(s) sourced from %s.",
        len(active_rois),
        roi_source,
    )

    active_images = [
        image_uint8[person_index, frame_index, view_index]
        for person_index, frame_index, view_index in active_indices
    ]
    predict_kwargs: dict[str, object] = {}
    if "camera_to_image" in self.model.required_arguments:
      active_camera_to_image = np.stack(
          [
              full_intrinsics_k[person_index, frame_index, view_index]
              for person_index, frame_index, view_index in active_indices
          ],
          axis=0,
      )
      predict_kwargs["camera_to_image"] = pred_camera.PinholeIntrinsics(
          camera_to_image=active_camera_to_image
      ).crop(active_rois)

    if self.model.batch_size is not None:
      resolved_batch_size = self.model.batch_size
    elif self.batch_size is not None:
      resolved_batch_size = self.batch_size
    else:
      resolved_batch_size = 32

    prediction = self.model.predict_from_rois(
        active_images,
        active_rois,
        batch_size=resolved_batch_size,
        **predict_kwargs,
    )
    pred_identity = prediction.identity
    pred_expression = prediction.expression
    pred_rotations = prediction.rotations
    pred_translation = prediction.translation

    if (
        pred_identity.shape[-1] != self.gnm_np.identity_dim
        or pred_expression.shape[-1] != self.gnm_np.expression_dim
        or pred_rotations.shape[-2] != self.gnm_np.num_joints
    ):
      raise ValueError(
          "GMR prediction dimensions"
          f" (identity={pred_identity.shape[-1]},"
          f" expression={pred_expression.shape[-1]},"
          f" num_joints={pred_rotations.shape[-2]}) do not match gnm_np"
          f" (identity={self.gnm_np.identity_dim},"
          f" expression={self.gnm_np.expression_dim},"
          f" num_joints={self.gnm_np.num_joints})."
      )

    if self.initialize_identity and self.max_identity_rms is not None:
      if not np.all(np.isfinite(pred_identity)):
        raise ValueError("GMR predicted identity contains non-finite values.")
      identity_rms = np.sqrt(
          np.mean(np.square(pred_identity), axis=-1, keepdims=True)
      )
      scale = np.minimum(
          1.0,
          self.max_identity_rms / np.maximum(identity_rms, 1e-8),
      )
      num_clamped = int(np.sum(scale < 1.0))
      if num_clamped > 0:
        logging.info(
            "GMRProcessor clamped %d/%d identity prediction(s) to"
            " max_identity_rms=%.3f (max raw rms=%.3f).",
            num_clamped,
            pred_identity.shape[0],
            self.max_identity_rms,
            float(np.max(identity_rms)),
        )
      pred_identity = (pred_identity * scale).astype(
          pred_identity.dtype, copy=False
      )

    existing_gnm = gnm_params.broadcast_to((num_people, num_frames, num_views))
    existing_identity_pfu = np.broadcast_to(
        np.asarray(existing_gnm.identity.value, dtype=np.float32),
        (num_people, num_frames, num_views, self.gnm_np.identity_dim),
    ).copy()
    existing_expression_pfu = np.broadcast_to(
        np.asarray(existing_gnm.expression.value, dtype=np.float32),
        (num_people, num_frames, num_views, self.gnm_np.expression_dim),
    ).copy()
    existing_rotations_pfu = np.broadcast_to(
        np.asarray(existing_gnm.rotations.value, dtype=np.float32),
        (num_people, num_frames, num_views, self.gnm_np.num_joints, 3),
    ).copy()
    existing_translation_pfu = np.broadcast_to(
        np.asarray(existing_gnm.translation.value, dtype=np.float32),
        (num_people, num_frames, num_views, 3),
    ).copy()

    active_extrinsics = np.stack(
        [
            extrinsics[person_index, frame_index, view_index]
            for person_index, frame_index, view_index in active_indices
        ],
        axis=0,
    )
    active_existing_identity = np.stack(
        [
            existing_identity_pfu[person_index, frame_index, view_index]
            for person_index, frame_index, view_index in active_indices
        ],
        axis=0,
    )
    effective_identity = (
        pred_identity if self.initialize_identity else active_existing_identity
    )

    rot_extrinsics = active_extrinsics[:, :3, :3].astype(np.float64)
    trans_extrinsics = active_extrinsics[:, :3, 3].astype(np.float64)
    rot_c2w = np.swapaxes(rot_extrinsics, -1, -2)
    pos_c2w = -np.einsum("bij,bj->bi", rot_c2w, trans_extrinsics)
    root_joint_bind = np.asarray(
        self.gnm_np.joint_positions_bind_pose(effective_identity)[:, 0, :],
        dtype=np.float64,
    )
    world_root_rotvec, world_translation_f64 = (
        fitter_math.transform_gnm_parameters(
            root_rotation=pred_rotations[:, 0, :].astype(np.float64),
            translation=pred_translation.astype(np.float64),
            root_joint_bind_pose=root_joint_bind,
            transform_rotation=rot_c2w,
            transform_translation=pos_c2w,
        )
    )
    world_rotations = pred_rotations.copy()
    world_rotations[:, 0, :] = np.asarray(world_root_rotvec, dtype=np.float32)
    world_translation = np.asarray(world_translation_f64, dtype=np.float32)

    active_mask = np.zeros((num_people, num_frames, num_views), dtype=bool)
    identity_pfu = existing_identity_pfu.copy()
    expression_pfu = existing_expression_pfu.copy()
    rotations_pfu = existing_rotations_pfu.copy()
    translation_pfu = existing_translation_pfu.copy()

    for index, (person_index, frame_index, view_index) in enumerate(
        active_indices
    ):
      active_mask[person_index, frame_index, view_index] = True
      identity_pfu[person_index, frame_index, view_index] = pred_identity[index]
      expression_pfu[person_index, frame_index, view_index] = pred_expression[
          index
      ]
      rotations_pfu[person_index, frame_index, view_index] = world_rotations[
          index
      ]
      translation_pfu[person_index, frame_index, view_index] = (
          world_translation[index]
      )

    active_mask_jnp = jnp.asarray(active_mask, dtype=bool)
    updated_identity = gnm_params.identity
    if self.initialize_identity:
      updated_identity = gnm_params.identity.update(
          jnp.asarray(identity_pfu), mask=active_mask_jnp
      )
    updated_expression = gnm_params.expression
    if self.initialize_expression:
      updated_expression = gnm_params.expression.update(
          jnp.asarray(expression_pfu), mask=active_mask_jnp
      )
    updated_translation = gnm_params.translation
    if self.initialize_root:
      updated_translation = gnm_params.translation.update(
          jnp.asarray(translation_pfu), mask=active_mask_jnp
      )
    if self.initialize_rotations:
      reduced_rotations = _average_rotations_so3(
          rotations_pfu=rotations_pfu,
          existing_rotations_pfu=existing_rotations_pfu,
          active_mask=active_mask,
          sharing=gnm_params.rotations.sharing,
      )
      updated_rotations = gnm_params.rotations.replace(
          value=jnp.asarray(reduced_rotations, dtype=jnp.float32)
      )
    else:
      updated_rotations = gnm_params.rotations

    updated_gnm_params = gnm_params.replace(
        identity=updated_identity,
        expression=updated_expression,
        rotations=updated_rotations,
        translation=updated_translation,
    )
    return self.write_to(
        collection,
        parameters,
        self.gnm_key,
        updated_gnm_params,
    )


def _collect_active_rois(
    *,
    model: gmr_pred.GMRModel,
    boxes_entry: bounding_box.BoundingBox,
    landmarks_entry: landmarks_module.Landmarks | None,
    num_people: int,
    num_frames: int,
    num_views: int,
    image_width: int,
    image_height: int,
) -> tuple[list[tuple[int, int, int]], list[region_of_interest.ROI]]:
  """Builds aspect-matched ROIs for all active `(P, F, U)` entries."""
  boxes_xyxy_np = np.broadcast_to(
      np.asarray(boxes_entry.xyxy, dtype=np.float32),
      (num_people, num_frames, num_views, 4),
  )
  boxes_mask_np = np.broadcast_to(
      np.asarray(boxes_entry.mask, dtype=bool),
      (num_people, num_frames, num_views),
  )

  landmarks_points_np: np.ndarray | None = None
  landmarks_weights_np: np.ndarray | None = None
  landmarks_mask_np: np.ndarray | None = None
  if landmarks_entry is not None:
    raw_points = np.asarray(landmarks_entry.points, dtype=np.float32)
    if raw_points.ndim != 5 or raw_points.shape[-1] != 2:
      raise ValueError(
          "Expected collection.landmarks.points to have shape (P, F, U, L, 2),"
          f" got {raw_points.shape}."
      )
    num_landmarks = raw_points.shape[-2]
    landmarks_points_np = np.broadcast_to(
        raw_points, (num_people, num_frames, num_views, num_landmarks, 2)
    )
    landmarks_weights_np = np.broadcast_to(
        np.asarray(landmarks_entry.weights, dtype=np.float32),
        (num_people, num_frames, num_views, num_landmarks),
    )
    landmarks_mask_np = np.broadcast_to(
        np.asarray(landmarks_entry.mask, dtype=bool),
        (num_people, num_frames, num_views, num_landmarks),
    )

  active_indices: list[tuple[int, int, int]] = []
  active_rois: list[region_of_interest.ROI] = []

  for person_index, frame_index, view_index in itertools.product(
      range(num_people), range(num_frames), range(num_views)
  ):
    # Use boxes.mask as the per-(P, F, U) presence gate even when landmarks
    # supply the crop; invalid/out-of-frame landmarks drop the ROI rather than
    # falling back to boxes so callers fail fast.
    if not bool(boxes_mask_np[person_index, frame_index, view_index]):
      continue

    if landmarks_points_np is not None:
      assert landmarks_weights_np is not None and landmarks_mask_np is not None
      roi = _build_roi_from_landmarks(
          model=model,
          points=landmarks_points_np[person_index, frame_index, view_index],
          weights=landmarks_weights_np[person_index, frame_index, view_index],
          mask=landmarks_mask_np[person_index, frame_index, view_index],
          image_width=image_width,
          image_height=image_height,
      )
    else:
      roi = _build_roi_from_box(
          model=model,
          xyxy=boxes_xyxy_np[person_index, frame_index, view_index],
          image_width=image_width,
          image_height=image_height,
      )

    if roi is not None and not roi.source_rectangle.is_empty:
      active_indices.append((person_index, frame_index, view_index))
      active_rois.append(roi)

  return active_indices, active_rois


def _build_roi_from_landmarks(
    *,
    model: gmr_pred.GMRModel,
    points: np.ndarray,
    weights: np.ndarray,
    mask: np.ndarray,
    image_width: int,
    image_height: int,
) -> region_of_interest.ROI | None:
  """Builds a tight GMR ROI from valid in-frame landmarks if non-empty."""
  in_frame_mask = (
      mask
      & np.all(np.isfinite(points), axis=-1)
      & np.isfinite(weights)
      & (weights > 0.0)
      & (points[:, 0] >= 0.0)
      & (points[:, 0] < float(image_width))
      & (points[:, 1] >= 0.0)
      & (points[:, 1] < float(image_height))
  )
  if not np.any(in_frame_mask):
    return None
  if rectangle.Rectangle.from_points(points[in_frame_mask]).is_empty:
    return None
  return model.roi_from_points(
      points,
      weights=weights,
      mask=in_frame_mask,
  )


def _build_roi_from_box(
    *,
    model: gmr_pred.GMRModel,
    xyxy: np.ndarray,
    image_width: int,
    image_height: int,
) -> region_of_interest.ROI | None:
  """Builds a GMR ROI from a `[x_min, y_min, x_max, y_max]` box."""
  if not np.all(np.isfinite(xyxy)):
    return None
  rect = rectangle.Rectangle(
      top_left=xyxy[:2],
      size=xyxy[2:] - xyxy[:2],
  )
  if model.crop_to_image:
    rect = rect.clip_to_image(float(image_width), float(image_height))
  if rect.is_empty:
    return None
  return model.roi_from_box(rect)


def _average_rotations_so3(
    *,
    rotations_pfu: jt.Float32[np.ndarray, "P F U J 3"],
    existing_rotations_pfu: jt.Float32[np.ndarray, "P F U J 3"],
    active_mask: jt.Bool[np.ndarray, "P F U"],
    sharing: parameter_container.ParameterSharing,
) -> jt.Float32[np.ndarray, "P_out F_out U_out J 3"]:
  """Averages active axis-angle rotations on SO(3) over shared `(P, F, U)`."""
  num_people, num_frames, num_views, num_joints, _ = rotations_pfu.shape
  active_axes = sharing.active_axes
  target_p = num_people if 0 in active_axes else 1
  target_f = num_frames if 1 in active_axes else 1
  target_u = num_views if 2 in active_axes else 1

  reduced = np.zeros(
      (target_p, target_f, target_u, num_joints, 3), dtype=np.float32
  )
  for p_out, f_out, u_out in itertools.product(
      range(target_p), range(target_f), range(target_u)
  ):
    p_slice: int | slice = p_out if 0 in active_axes else slice(None)
    f_slice: int | slice = f_out if 1 in active_axes else slice(None)
    u_slice: int | slice = u_out if 2 in active_axes else slice(None)

    bucket_mask = active_mask[p_slice, f_slice, u_slice].reshape(-1)
    bucket_rotations = rotations_pfu[p_slice, f_slice, u_slice].reshape(
        -1, num_joints, 3
    )
    if np.any(bucket_mask):
      active_rotations = bucket_rotations[bucket_mask]
      for joint_index in range(num_joints):
        reduced[p_out, f_out, u_out, joint_index] = (
            fitter_math.average_rotations_so3(
                active_rotations[:, joint_index, :]
            )
        )
    else:
      bucket_existing = existing_rotations_pfu[
          p_slice, f_slice, u_slice
      ].reshape(-1, num_joints, 3)
      reduced[p_out, f_out, u_out] = bucket_existing[0]

  return reduced
