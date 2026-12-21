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

"""2D Landmark reprojection loss module."""

from gnm.prediction.fitter import landmarks as landmarks_module
from gnm.prediction.fitter import math as fitting_math
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import reduce as reduce_module
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.losses import base
from gnm.prediction.fitter.losses import kernels
import jax.numpy as jnp
import jaxtyping as jt
import typeguard


@jt.jaxtyped(typechecker=typeguard.typechecked)
def landmark_reprojection_loss(
    predicted_2d: jt.Float[jt.Array, "... L 2"],
    target_2d: jt.Float[jt.Array, "... L 2"],
    weights: jt.Float[jt.Array, "... L"] | None = None,
    *,
    robustifier: kernels.Robustifier = kernels.L2Robustifier(),
    mask: jt.Bool[jt.Array, "..."] | None = None,
    collection_mask: jt.Bool[jt.Array, "..."] | None = None,
    normalize_weights: bool = True,
    reduction: reduce_module.Reduction = reduce_module.Reduction.MEAN,
) -> jt.Float[jt.Array, "..."]:
  """Computes weighted 2D landmark reprojection loss.

  Rescaling of landmark coordinates or weights, if desired, should be performed
  by a `Processor` before fitting.

  Args:
    predicted_2d: Predicted 2D landmark coordinates of shape `(..., L, 2)`.
    target_2d: Target 2D landmark coordinates of shape `(..., L, 2)`.
    weights: Optional landmark confidence weights of shape `(..., L)`.
    robustifier: Robustifier applied to residuals or distances.
    mask: Optional boolean validity mask broadcastable to `(..., L)`.
    collection_mask: Optional boolean validity mask for observations.
    normalize_weights: Whether MEAN reduction divides by sum(weights) (True) or
      averages weights * residual across coordinates (False).
    reduction: Reduction mode applied to residuals.

  Returns:
    Reduced landmark reprojection loss.
  """
  landmark_shape = jnp.broadcast_shapes(
      predicted_2d.shape[:-1], target_2d.shape[:-1]
  )

  if weights is None:
    effective_weights = jnp.ones(landmark_shape, dtype=predicted_2d.dtype)
  else:
    effective_weights = jnp.broadcast_to(
        jnp.asarray(weights, dtype=predicted_2d.dtype),
        landmark_shape,
    )

  valid_mask = jnp.ones(landmark_shape, dtype=jnp.bool_)
  if mask is not None:
    lm_mask = jnp.asarray(mask, dtype=jnp.bool_)
    if lm_mask.ndim < valid_mask.ndim:
      lm_mask = lm_mask.reshape(
          lm_mask.shape + (1,) * (valid_mask.ndim - lm_mask.ndim)
      )
    valid_mask = valid_mask & jnp.broadcast_to(lm_mask, landmark_shape)
    effective_weights = jnp.where(valid_mask, effective_weights, 0.0)

  if collection_mask is not None:
    c_mask = jnp.asarray(collection_mask, dtype=jnp.bool_)
    if c_mask.ndim < valid_mask.ndim:
      c_mask = c_mask.reshape(
          c_mask.shape + (1,) * (valid_mask.ndim - c_mask.ndim)
      )
    valid_mask = valid_mask & jnp.broadcast_to(c_mask, landmark_shape)
    effective_weights = jnp.where(valid_mask, effective_weights, 0.0)

  valid_entry_mask = valid_mask & (effective_weights > 0.0)

  # Mask both operands before subtraction: non-finite excluded predictions
  # must not enter the norm/robustifier or contaminate its gradients.
  coordinate_mask = valid_entry_mask[..., jnp.newaxis]
  safe_prediction = jnp.where(coordinate_mask, predicted_2d, 0.0)
  safe_target = jnp.where(coordinate_mask, target_2d, 0.0)
  diff = safe_prediction - safe_target

  if normalize_weights:
    distance = jnp.asarray(fitting_math.safe_norm(diff, axis=-1))
    per_landmark_loss = robustifier(distance)

    if weights is None and mask is None and collection_mask is None:
      return reduce_module.reduce(
          per_landmark_loss, mask=None, reduction=reduction
      )

    return reduce_module.reduce(
        per_landmark_loss,
        mask=effective_weights,
        reduction=reduction,
        epsilon=1e-8,
    )

  coord_loss = robustifier(diff)
  weighted_coord = effective_weights[..., jnp.newaxis] * coord_loss
  if reduction == reduce_module.Reduction.NONE:
    return jnp.mean(weighted_coord, axis=-1)
  return reduce_module.reduce(
      weighted_coord, mask=valid_entry_mask, reduction=reduction
  )


@pytree.pytree_dataclass
class LandmarkReprojectionLoss(base.LossTerm):
  """Loss term evaluating weighted 2D landmark reprojection error.

  Attributes:
    weight: Loss term scale multiplier. Defaults to 2.0.
    name: Identifier name for loss tracking.
    weight_name: Name of the weight key for configuration overrides.
    predicted_2d: Routing key for predicted 2D landmarks.
    landmarks: Routing key for observed landmarks container.
    collection_mask: Optional routing key for collection observation mask.
    robustifier: Robust loss kernel applied to residuals.
    normalize_weights: Whether `MEAN` reduction divides by `sum(weights)`
      (`True`) or averages `weights * residual` across coordinates (`False`,
      matching inverse-variance Gaussian precision weighting).
    reduction: Reduction mode applied to residuals.
  """

  weight: float = 2.0
  name: str = pytree.field(default="landmark_reprojection", pytree_node=False)
  weight_name: str | None = pytree.field(default="landmark", pytree_node=False)
  predicted_2d: routing.Key[jt.Float[jt.Array, "... L 2"]] = routing.key(
      "forward_output.landmarks_2d"
  )
  landmarks: routing.Key[landmarks_module.Landmarks] = routing.key(
      "collection.landmarks"
  )
  collection_mask: routing.Key[jt.Bool[jt.Array, "..."]] | None = routing.key(
      "collection.mask", optional=True
  )
  robustifier: kernels.Robustifier = pytree.field(
      default_factory=kernels.L2Robustifier, pytree_node=True
  )
  normalize_weights: bool = pytree.field(default=False, pytree_node=False)
  reduction: reduce_module.Reduction = pytree.field(
      default=reduce_module.Reduction.MEAN, pytree_node=False
  )

  def __call__(
      self,
      *,
      predicted_2d: jt.Float[jt.Array, "... L 2"],
      landmarks: landmarks_module.Landmarks,
      collection_mask: jt.Bool[jt.Array, "..."] | None = None,
  ) -> jt.Float[jt.Array, ""]:
    """Evaluates the weighted landmark reprojection loss."""
    landmarks_entry = pending.require(
        landmarks,
        "collection.landmarks",
        landmarks_module.Landmarks,
    )
    loss_val = landmark_reprojection_loss(
        predicted_2d=predicted_2d,
        target_2d=landmarks_entry.points,
        weights=landmarks_entry.weights,
        robustifier=self.robustifier,
        mask=landmarks_entry.mask,
        collection_mask=collection_mask,
        normalize_weights=self.normalize_weights,
        reduction=self.reduction,
    )
    return jnp.where(
        self.weight > 0.0,
        self.weight * loss_val,
        jnp.zeros_like(loss_val),
    )
