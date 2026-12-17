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

"""Out-of-frame landmark weighting utilities and pipeline processor."""

import enum
import math

from absl import logging
from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import landmarks as landmarks_module
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.processors import base as base_module
import jax.numpy as jnp
import jaxtyping as jt


class OutOfFrameBehavior(enum.Enum):
  """Strategy for weighting landmarks that fall outside the image frame.

  Attributes:
    ZERO: Landmarks outside `[0, width) x [0, height)` receive weight `0.0`.
    KEEP: Landmark weights outside the image frame are preserved unchanged.
  """

  ZERO = "zero"
  KEEP = "keep"


def out_of_frame_weights(
    points_2d: jt.Float[jt.ArrayLike, "... L 2"],
    weights: jt.Float[jt.ArrayLike, "... L"],
    image_size: jt.Float[jt.ArrayLike, "... 2"] | tuple[float, float],
    behavior: OutOfFrameBehavior = OutOfFrameBehavior.ZERO,
) -> jt.Float[jt.Array, "... L"]:
  """Adjusts landmark weights based on whether 2D coordinates lie in frame.

  Args:
    points_2d: 2D landmark pixel coordinates of shape `(..., L, 2)`.
    weights: Initial landmark weights of shape `(..., L)`.
    image_size: Image dimensions `(width, height)` in pixels of shape `(...,
      2)`.
    behavior: `KEEP` preserves finite weights; `ZERO` zeroes weights outside
      `[0, width) x [0, height)`.

  Returns:
    Adjusted landmark weights of shape `(..., L)`.
  """
  points_arr = jnp.asarray(points_2d, dtype=jnp.float32)
  weights_arr = jnp.broadcast_to(
      jnp.asarray(weights, dtype=jnp.float32), points_arr.shape[:-1]
  )
  size_arr = _broadcast_image_size(image_size, points_arr.ndim)
  width = size_arr[..., 0]
  height = size_arr[..., 1]

  is_finite = jnp.all(jnp.isfinite(points_arr), axis=-1)
  safe_points = jnp.where(is_finite[..., jnp.newaxis], points_arr, 0.0)
  coord_x = safe_points[..., 0]
  coord_y = safe_points[..., 1]

  match behavior:
    case OutOfFrameBehavior.KEEP:
      return jnp.where(is_finite, weights_arr, 0.0)
    case OutOfFrameBehavior.ZERO:
      inside_frame = (
          is_finite
          & (coord_x >= 0.0)
          & (coord_x < width)
          & (coord_y >= 0.0)
          & (coord_y < height)
      )
      return jnp.where(inside_frame, weights_arr, 0.0)


def normalize_landmark_weights(
    points_2d: jt.Float[jt.ArrayLike, "... L 2"],
    weights: jt.Float[jt.ArrayLike, "... L"],
    *,
    target_scale: float = 25_000.0,
    power: float = 0.25,
    eps: float = 1e-6,
) -> jt.Float[jt.Array, "... L"]:
  """Normalizes positive landmark weights for scale and model invariance.

  For each instance, this function scales each valid landmark weight with:

      w_norm_i = target_scale * (w_i / median(w_valid)) ** power / D_bbox ** 2

  A landmark is valid when its coordinates and weight are finite and its weight
  is at least the smallest positive normal `float32` value. Because this floor
  is separate from `eps`, positive normal weights below `eps` stay valid.
  Excluding subnormals also keeps results consistent across flush-to-zero (FTZ)
  and IEEE-754 backends. `D_bbox` is the 2D diagonal of the bounding box around
  the valid landmarks.

  - `w_i / median(w_valid)` removes overall scale differences across detectors.
  - `power` rescales those relative weights. For `1 / sigma^2` weights, the
    default `power=0.25` gives weights proportional to `1 / sqrt(sigma)`, which
    compresses wide ranges while keeping relative uncertainty.
  - `D_bbox ** 2` removes dependence on pixel scale.

  Scaling runs in log space with an overflow-safe arithmetic median. Invalid
  landmarks receive `0.0`. Every weight in an instance is set to `0.0` when the
  instance has no valid landmarks or when `D_bbox ** 2` is non-finite or at most
  `eps`.

  Args:
    points_2d: 2D landmark pixel coordinates of shape `(..., L, 2)`.
    weights: Landmark weights of shape `(..., L)`.
    target_scale: Dimensionless `median(w) * D_bbox^2` scale target calibrated
      to standard portrait prior balance.
    power: Exponent applied to relative weights `w_i / median(w_valid)`.
    eps: Numerical stability floor for the squared 2D bounding-box diagonal.

  Returns:
    Normalized landmark weights of shape `(..., L)`.

  Raises:
    ValueError: If `target_scale` is non-finite or non-positive, `power` is
      non-finite or negative, `eps` is non-finite or non-positive, or
      `points_2d` does not have shape `(..., L, 2)` with `ndim >= 2`.
  """
  if not math.isfinite(target_scale) or target_scale <= 0.0:
    raise ValueError(
        f"target_scale must be finite and positive, got {target_scale}."
    )
  if not math.isfinite(power) or power < 0.0:
    raise ValueError(f"power must be finite and non-negative, got {power}.")
  if not math.isfinite(eps) or eps <= 0.0:
    raise ValueError(f"eps must be finite and positive, got {eps}.")

  points_arr, weights_arr = _prepare_normalization_inputs(points_2d, weights)
  valid, _, diag_sq, log_median, can_normalize = _compute_normalization_stats(
      points_arr, weights_arr, eps=eps
  )
  return _apply_normalization(
      weights_arr,
      valid=valid,
      diag_sq=diag_sq,
      log_median=log_median,
      can_normalize=can_normalize,
      target_scale=target_scale,
      power=power,
  )


@pytree.pytree_dataclass
class OutOfFrameWeightsProcessor(base_module.Processor):
  """Processor that adjusts 2D landmark weights outside the image frame.

  Attributes:
    behavior: Strategy for out-of-frame landmarks (`ZERO`, `KEEP`).
    normalize: Whether to apply weight normalization to valid landmarks to make
      them scale and model invariant.
    landmark_key: Absolute path to the `Landmarks` entry within `collection`.
    camera_key: Absolute path to the `Camera` entry within `parameters` used to
      read `image_size`.
  """

  behavior: OutOfFrameBehavior = pytree.field(
      default=OutOfFrameBehavior.ZERO, pytree_node=False
  )
  normalize: bool = pytree.field(default=True, pytree_node=False)
  landmark_key: routing.Key[landmarks_module.Landmarks] = routing.key(
      "collection.landmarks",
      access=routing.Access.READ_WRITE,
      payload_type=landmarks_module.Landmarks,
  )
  camera_key: routing.Key[camera_module.Camera] = routing.key(
      "parameters.camera",
      access=routing.Access.READ,
      payload_type=camera_module.Camera,
  )

  def process(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters,
  ) -> tuple[collection_module.Collection, param_module.FittingParameters]:
    """Adjusts out-of-frame weights and optionally normalizes valid weights.

    When `normalize` is `True`, instances that contain valid landmarks (weights
    at least the smallest positive normal `float32`) but cannot be normalized
    (degenerate or non-finite 2D bounding box) log a warning and receive weight
    `0.0` rather than aborting the rest of the batch.

    Args:
      collection: Observation collection containing target landmarks.
      parameters: Fitting parameters container (returned unchanged).

    Returns:
      Tuple `(updated_collection, parameters)`.

    Raises:
      ValueError: If `landmark_key` or `camera_key` is `PENDING` or `None`, or
        if `normalize` is `True` and either `landmarks.points` does not have
        shape `(..., L, 2)` with `ndim >= 2` or normalized weights contain
        non-finite values.
    """
    raw_landmarks = self.read_from(
        collection=collection,
        parameters=parameters,
        target_key=self.landmark_key,
    )
    landmarks_entry = pending.require(
        raw_landmarks,
        self.landmark_key,
        landmarks_module.Landmarks,
    )
    raw_camera = self.read_from(
        collection=collection,
        parameters=parameters,
        target_key=self.camera_key,
    )
    camera = pending.require(
        raw_camera,
        self.camera_key,
        camera_module.Camera,
    )
    points_arr = landmarks_entry.points
    weights_for_adjustment = landmarks_entry.weights
    if self.normalize:
      points_arr, weights_for_adjustment = _prepare_normalization_inputs(
          landmarks_entry.points, landmarks_entry.weights
      )
    adjusted_weights = out_of_frame_weights(
        points_2d=points_arr,
        weights=weights_for_adjustment,
        image_size=camera.image_size.broadcast_to(
            landmarks_entry.batch_shape
        ).value,
        behavior=self.behavior,
    )
    masked_weights = jnp.where(landmarks_entry.mask, adjusted_weights, 0.0)
    if self.normalize:
      target_scale = 25_000.0
      power = 0.25
      _, weights_arr = _prepare_normalization_inputs(points_arr, masked_weights)
      valid, has_valid, diag_sq, log_median, can_normalize = (
          _compute_normalization_stats(points_arr, weights_arr)
      )
      degenerate = has_valid[..., jnp.newaxis] & ~can_normalize
      num_degenerate = int(jnp.sum(degenerate))
      if num_degenerate > 0:
        logging.warning(
            "%s (%s): zeroing landmark weights for %d/%d instance(s) with valid"
            " landmarks but a degenerate or non-finite 2D bounding box.",
            self.name,
            self.landmark_key,
            num_degenerate,
            int(has_valid.size),
        )
      masked_weights = _apply_normalization(
          weights_arr,
          valid=valid,
          diag_sq=diag_sq,
          log_median=log_median,
          can_normalize=can_normalize,
          target_scale=target_scale,
          power=power,
      )
      if not bool(jnp.all(jnp.isfinite(masked_weights))):
        raise ValueError(
            f"{self.name} ({self.landmark_key}): normalized landmark weights"
            " contain non-finite values"
            f" (target_scale={target_scale:g}, power={power:g})."
        )
      logging.info(
          "%s (%s): normalized landmark weights (target_scale=%g, power=%g).",
          self.name,
          self.landmark_key,
          target_scale,
          power,
      )
    updated_landmarks = landmarks_entry.replace(weights=masked_weights)
    return self.write_to(
        collection=collection,
        parameters=parameters,
        target_key=self.landmark_key,
        value=updated_landmarks,
    )


def _broadcast_image_size(
    image_size: jt.Float[jt.ArrayLike, "... 2"] | tuple[float, float],
    points_ndim: int,
) -> jt.Float[jt.Array, "... 2"]:
  """Broadcasts `image_size` of shape `(..., 2)` to match `points_ndim`."""
  size_arr = jnp.asarray(image_size, dtype=jnp.float32)
  if size_arr.shape[-1] != 2:
    raise ValueError(
        f"image_size must have last dimension 2, got shape {size_arr.shape}."
    )
  if size_arr.ndim < points_ndim:
    size_arr = jnp.expand_dims(size_arr, axis=-2)
  return size_arr


def _prepare_normalization_inputs(
    points_2d: jt.Float[jt.ArrayLike, "... L 2"],
    weights: jt.Float[jt.ArrayLike, "... L"],
) -> tuple[jt.Float[jt.Array, "... L 2"], jt.Float[jt.Array, "... L"]]:
  """Casts inputs to float32, validates point shape, and broadcasts weights."""
  points_arr = jnp.asarray(points_2d, dtype=jnp.float32)
  if points_arr.ndim < 2 or points_arr.shape[-1] != 2:
    raise ValueError(
        "points_2d must have at least 2 dimensions and last dimension 2, got"
        f" shape {points_arr.shape}."
    )
  weights_arr = jnp.broadcast_to(
      jnp.asarray(weights, dtype=jnp.float32), points_arr.shape[:-1]
  )
  return points_arr, weights_arr


def _compute_normalization_stats(
    points_arr: jt.Float[jt.Array, "... L 2"],
    weights_arr: jt.Float[jt.Array, "... L"],
    *,
    eps: float = 1e-6,
) -> tuple[
    jt.Bool[jt.Array, "... L"],
    jt.Bool[jt.Array, "..."],
    jt.Float[jt.Array, "... 1"],
    jt.Float[jt.Array, "... 1"],
    jt.Bool[jt.Array, "... 1"],
]:
  """Computes validity mask, box squared diagonal, and log arithmetic median.

  Args:
    points_arr: 2D landmark pixel coordinates of shape `(..., L, 2)` in
      `float32`.
    weights_arr: Landmark weights of shape `(..., L)` in `float32`, broadcast to
      match `points_arr.shape[:-1]`.
    eps: Numerical stability floor for the squared 2D bounding-box diagonal.

  Returns:
    Tuple `(valid, has_valid, diag_sq, log_median, can_normalize)`:
      - `valid`: Boolean mask of shape `(..., L)` marking landmarks with finite
        coordinates and finite weights at least the smallest positive normal
        `float32` value.
      - `has_valid`: Boolean array of shape `(...)` indicating whether each
        instance has at least one valid landmark.
      - `diag_sq`: Squared 2D bounding-box diagonal of valid landmarks with
        shape `(..., 1)` in `float32`.
      - `log_median`: Natural log of the arithmetic median of valid weights with
        shape `(..., 1)` in `float32`.
      - `can_normalize`: Boolean mask of shape `(..., 1)` marking instances with
        `has_valid`, finite `diag_sq`, and `diag_sq > eps`.
  """
  batch_shape = points_arr.shape[:-2]
  if points_arr.shape[-2] == 0:
    return (
        jnp.zeros(weights_arr.shape, dtype=bool),
        jnp.zeros(batch_shape, dtype=bool),
        jnp.zeros((*batch_shape, 1), dtype=jnp.float32),
        jnp.zeros((*batch_shape, 1), dtype=jnp.float32),
        jnp.zeros((*batch_shape, 1), dtype=bool),
    )

  valid = (
      jnp.all(jnp.isfinite(points_arr), axis=-1)
      & jnp.isfinite(weights_arr)
      & (weights_arr >= float(jnp.finfo(jnp.float32).tiny))
  )
  has_valid = jnp.any(valid, axis=-1)

  safe_min_points = jnp.where(valid[..., jnp.newaxis], points_arr, jnp.inf)
  safe_max_points = jnp.where(valid[..., jnp.newaxis], points_arr, -jnp.inf)
  xy_min = jnp.min(safe_min_points, axis=-2)
  xy_max = jnp.max(safe_max_points, axis=-2)
  span = jnp.where(has_valid[..., jnp.newaxis], xy_max - xy_min, 0.0)
  diag_sq = jnp.sum(jnp.square(span), axis=-1, keepdims=True)

  # Compute log of the arithmetic median with a single sort and ratio <= 1 so
  # even-count medians near float32 max do not overflow (lower + upper) / 2.
  sorted_weights = jnp.sort(jnp.where(valid, weights_arr, jnp.inf), axis=-1)
  valid_count = jnp.sum(valid, axis=-1, keepdims=True)
  lower_index = jnp.maximum((valid_count - 1) // 2, 0)
  upper_index = jnp.maximum(valid_count // 2, 0)
  lower_weight = jnp.take_along_axis(sorted_weights, lower_index, axis=-1)
  upper_weight = jnp.take_along_axis(sorted_weights, upper_index, axis=-1)
  has_valid_expanded = has_valid[..., jnp.newaxis]
  safe_lower = jnp.where(has_valid_expanded, lower_weight, 1.0)
  safe_upper = jnp.where(has_valid_expanded, upper_weight, 1.0)
  log_median = jnp.log(safe_upper) + jnp.log(
      0.5 * (1.0 + safe_lower / safe_upper)
  )

  can_normalize = has_valid_expanded & jnp.isfinite(diag_sq) & (diag_sq > eps)
  return valid, has_valid, diag_sq, log_median, can_normalize


def _apply_normalization(
    weights_arr: jt.Float[jt.Array, "... L"],
    *,
    valid: jt.Bool[jt.Array, "... L"],
    diag_sq: jt.Float[jt.Array, "... 1"],
    log_median: jt.Float[jt.Array, "... 1"],
    can_normalize: jt.Bool[jt.Array, "... 1"],
    target_scale: float,
    power: float,
) -> jt.Float[jt.Array, "... L"]:
  """Applies scale and tempered median normalization from precomputed stats."""
  # Mask on `valid & can_normalize` before both log and exp so degenerate or
  # extreme masked entries never overflow intermediates or emit NaN gradients.
  active = valid & can_normalize
  safe_log_median = jnp.where(can_normalize, log_median, 0.0)
  safe_diag_sq = jnp.where(can_normalize, diag_sq, 1.0)
  safe_weights = jnp.where(active, weights_arr, 1.0)
  # Evaluate math.log(target_scale) in Python float64 before casting to float32
  # so extreme values outside the float32 normal range do not overflow or
  # underflow.
  log_target_scale = jnp.asarray(math.log(target_scale), dtype=jnp.float32)
  log_scale = log_target_scale - jnp.log(safe_diag_sq)
  log_normalized = jnp.where(
      active,
      log_scale + power * (jnp.log(safe_weights) - safe_log_median),
      0.0,
  )
  return jnp.where(active, jnp.exp(log_normalized), 0.0)
