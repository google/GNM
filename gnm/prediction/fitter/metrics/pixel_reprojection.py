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

"""Pixel reprojection error evaluation metrics."""

from gnm.prediction.fitter import landmarks as landmarks_module
from gnm.prediction.fitter import math as fitting_math
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import reduce as reduce_module
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.losses import context as losses_context
from gnm.prediction.fitter.metrics import base
import jax.numpy as jnp
import jaxtyping as jt
import typeguard


@jt.jaxtyped(typechecker=typeguard.typechecked)
def compute_reprojection_error_px(
    projected_landmarks_2d: jt.Float[jt.Array, "... L 2"],
    target_landmarks_2d: jt.Float[jt.Array, "... L 2"],
    weights: jt.Float[jt.Array, "... L"] | None = None,
    *,
    mask: jt.Bool[jt.Array, "..."] | None = None,
) -> jt.Float[jt.Array, ""]:
  """Computes mean weighted Euclidean pixel error between 2D landmarks.

  Args:
    projected_landmarks_2d: Predicted or projected 2D coordinates in pixel
      space.
    target_landmarks_2d: Ground-truth target 2D coordinates in pixel space.
    weights: Optional landmark visibility or confidence weights.
    mask: Optional boolean validity mask broadcastable to `(..., L)` or leading
      observation dimensions `(...)`.

  Returns:
    Mean (weighted) 2D Euclidean distance in pixel units.
  """
  landmark_shape = jnp.broadcast_shapes(
      projected_landmarks_2d.shape[:-1], target_landmarks_2d.shape[:-1]
  )
  effective_mask = None
  if mask is not None:
    effective_mask = jnp.asarray(mask, dtype=jnp.bool_)
    if effective_mask.ndim == len(landmark_shape) - 1:
      effective_mask = effective_mask[..., jnp.newaxis]
    effective_mask = jnp.broadcast_to(effective_mask, landmark_shape)

  broadcast_weights = None
  if weights is not None:
    broadcast_weights = jnp.broadcast_to(weights, landmark_shape)
    if effective_mask is not None:
      broadcast_weights = jnp.where(effective_mask, broadcast_weights, 0.0)
    valid_entry_mask = (
        (broadcast_weights > 0.0)
        if effective_mask is None
        else (effective_mask & (broadcast_weights > 0.0))
    )
  else:
    valid_entry_mask = (
        jnp.ones(landmark_shape, dtype=jnp.bool_)
        if effective_mask is None
        else effective_mask
    )

  # Mask both operands before subtraction so excluded non-finite predictions
  # cannot contaminate the norm's gradients.
  coordinate_mask = valid_entry_mask[..., jnp.newaxis]
  safe_prediction = jnp.where(coordinate_mask, projected_landmarks_2d, 0.0)
  safe_target = jnp.where(coordinate_mask, target_landmarks_2d, 0.0)
  difference = safe_prediction - safe_target
  distance = jnp.asarray(fitting_math.safe_norm(difference, axis=-1))

  if broadcast_weights is not None:
    return reduce_module.reduce(
        distance,
        mask=broadcast_weights,
        reduction=reduce_module.Reduction.MEAN,
    )

  return reduce_module.reduce(
      distance,
      mask=effective_mask,
      reduction=reduce_module.Reduction.MEAN,
  )


@pytree.pytree_dataclass
class PixelReprojectionMetric(base.Metric):
  """Measures mean 2D Euclidean reprojection error in pixel units.

  Attributes:
    name: Metric diagnostic identifier.
    landmarks_2d: Routing key for predicted 2D landmarks.
    target_landmarks: Routing key for ground-truth 2D landmarks.
    mask: Routing key for collection mask.
  """

  name: str = pytree.field(
      default="pixel_reprojection_error", pytree_node=False
  )
  landmarks_2d: routing.Key[object] | None = routing.key(
      "forward_output.landmarks_2d",
      access=routing.Access.READ,
      optional=True,
  )
  target_landmarks: routing.Key[object] = routing.key(
      "collection.landmarks.points",
      access=routing.Access.READ,
  )
  mask: routing.Key[object] | None = routing.key(
      "collection.mask",
      access=routing.Access.READ,
      optional=True,
  )

  def compute(
      self,
      context: losses_context.FittingContext,
  ) -> jt.Float[jt.Array, ""]:
    """Computes mean weighted Euclidean pixel error between 2D landmarks."""
    if self.target_landmarks.path == "collection.landmarks.points":
      landmarks_entry = pending.require(
          context.collection.landmarks,
          "collection.landmarks",
          landmarks_module.Landmarks,
      )
      target_points = landmarks_entry.points
      target_weights = landmarks_entry.weights
      target_mask = landmarks_entry.mask
      target_correspondences = landmarks_entry.correspondences
    else:
      target_val = pytree.get_by_path(context, self.target_landmarks.path)
      if isinstance(target_val, landmarks_module.Landmarks):
        target_points = target_val.points
        target_weights = target_val.weights
        target_mask = target_val.mask
        target_correspondences = target_val.correspondences
      else:
        target_points = jnp.asarray(target_val)
        target_weights = None
        target_mask = None
        target_correspondences = None

    predicted_landmarks_2d = None
    if self.landmarks_2d is not None:
      resolved_landmarks_2d = pytree.get_by_path(
          context, self.landmarks_2d.path, default=None
      )
      if (
          resolved_landmarks_2d is not None
          and resolved_landmarks_2d is not pending.PENDING
      ):
        predicted_landmarks_2d = jnp.asarray(resolved_landmarks_2d)
    if predicted_landmarks_2d is None:
      if target_correspondences is None:
        raise ValueError(
            "No correspondences available to extract 2D landmarks from"
            " vertices."
        )
      landmarks_3d = target_correspondences.apply(
          context.forward_output.vertices
      )
      predicted_landmarks_2d = context.forward_output.camera.project(
          landmarks_3d
      )

    combined_mask = target_mask
    collection_mask = None
    if self.mask is not None:
      resolved_mask = pytree.get_by_path(context, self.mask.path, default=None)
      if resolved_mask is not None and resolved_mask is not pending.PENDING:
        collection_mask = jnp.asarray(resolved_mask, dtype=jnp.bool_)

    if collection_mask is not None:
      if combined_mask is not None:
        combined_mask = combined_mask & collection_mask[..., jnp.newaxis]
      else:
        combined_mask = collection_mask

    return compute_reprojection_error_px(
        projected_landmarks_2d=predicted_landmarks_2d,
        target_landmarks_2d=target_points,
        weights=target_weights,
        mask=combined_mask,
    )

  def evaluate(
      self,
      parameters: param_module.FittingParameters,
      context: losses_context.FittingContext,
  ) -> jt.Float[jt.Array, ""]:
    """Evaluates the pixel reprojection metric on parameters and context."""
    del parameters
    return self.compute(context)
