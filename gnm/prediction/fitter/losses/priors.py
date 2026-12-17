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

"""Prior regularization loss terms for GNM parameters."""

from collections.abc import Mapping, Sequence
from typing import Self

from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import reduce as reduce_module
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.losses import base
from gnm.shape import gnm_numpy
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np
import typeguard


@jt.jaxtyped(typechecker=typeguard.typechecked)
def l2_prior_loss(
    parameter_tensor: jt.Float[jt.Array, "..."],
    *,
    mask: jt.Bool[jt.Array, "..."] | jt.Float[jt.Array, "..."] | None = None,
    reduction: reduce_module.Reduction = reduce_module.Reduction.MEAN,
) -> jt.Float[jt.Array, "..."]:
  """Computes elementwise L2 regularization on parameter tensors.

  Args:
    parameter_tensor: Tensor of parameters to regularize.
    mask: Optional boolean or float mask array broadcastable to the leading
      dimensions of parameter_tensor.
    reduction: Reduction mode (MEAN, SUM, or NONE).

  Returns:
    Reduced L2 regularization loss.
  """
  squared = jnp.square(parameter_tensor)
  if reduction == reduce_module.Reduction.NONE:
    per_sample = jnp.mean(squared, axis=-1) if squared.ndim >= 1 else squared
    return reduce_module.reduce(
        per_sample,
        mask=_align_mask_to_tensor(per_sample, mask),
        reduction=reduction,
    )
  return reduce_module.reduce(
      squared, mask=_align_mask_to_tensor(squared, mask), reduction=reduction
  )


@jt.jaxtyped(typechecker=typeguard.typechecked)
def pose_prior_loss(
    rotations: jt.Float[jt.ArrayLike, "... J 3"],
    joint_weights: float | Sequence[float] | jt.Float[jt.ArrayLike, "J"] = 1.0,
    *,
    mask: jt.Bool[jt.Array, "..."] | jt.Float[jt.Array, "..."] | None = None,
    reduction: reduce_module.Reduction = reduce_module.Reduction.MEAN,
) -> jt.Float[jt.Array, "..."]:
  """Computes weighted mean squared joint rotation prior loss.

  Note:
    `rotations` must be 3D axis-angle rotation vectors with trailing shape
    `(..., J, 3)`, representing rotation angle * axis of rotation.

  GNM joint indexing convention (4 joints):
    - Joint 0: Head / Root orientation
    - Joint 1: Jaw joint
    - Joint 2: Left eye joint
    - Joint 3: Right eye joint

  Args:
    rotations: 3D axis-angle joint rotation vectors of shape `(..., J, 3)`.
    joint_weights: Scalar or per-joint weights of shape `(J,)`.
    mask: Optional boolean or float validity mask.
    reduction: Reduction mode (`MEAN`, `SUM`, or `NONE`).

  Returns:
    Reduced weighted rotation prior loss.

  Raises:
    ValueError: If `rotations` has `ndim < 2` or `rotations.shape[-1] != 3`.
  """
  rotations_arr = jnp.asarray(rotations)
  if rotations_arr.ndim < 2 or rotations_arr.shape[-1] != 3:
    raise ValueError(
        "pose_prior_loss expects 3D axis-angle rotation vectors with trailing"
        f" shape (..., J, 3), got shape {rotations_arr.shape} with"
        f" ndim={rotations_arr.ndim}."
    )

  num_joints = rotations_arr.shape[-2]
  if num_joints == 0:
    return jnp.array(0.0, dtype=rotations_arr.dtype)

  weights_tensor = jnp.broadcast_to(
      jnp.asarray(joint_weights, dtype=rotations_arr.dtype),
      (num_joints,),
  )
  weighted_rot_sq = weights_tensor[..., jnp.newaxis] * jnp.square(rotations_arr)

  if reduction == reduce_module.Reduction.SUM:
    return reduce_module.reduce(
        weighted_rot_sq,
        mask=_align_mask_to_tensor(weighted_rot_sq, mask),
        reduction=reduce_module.Reduction.SUM,
    )

  active_joint_count = jnp.maximum(jnp.sum(weights_tensor > 0.0), 1.0)
  per_sample_mean = jnp.sum(weighted_rot_sq, axis=(-2, -1)) / (
      active_joint_count * 3.0
  )
  return reduce_module.reduce(
      per_sample_mean,
      mask=_align_mask_to_tensor(per_sample_mean, mask),
      reduction=reduction,
  )


@pytree.pytree_dataclass
class IdentityPriorLoss(base.LossTerm):
  """Regularization prior loss for GNM identity blendshape coefficients.

  Attributes:
    weight: Loss term scale multiplier.
    name: Identifier name for loss tracking.
    identity: Routing key for identity parameter tensor.
    mask: Optional routing key for validity mask.
    num_identity_components: Number of leading identity components to
      regularize.
    identity_names: Tuple of identity component names used for weight lookup.
    region_weights: Mapping from region name to regularization weight.
    region_component_masks: Mapping from region name to per-component boolean
      masks indicating region-dominant components.
    reduction: Reduction mode applied to computed residuals.
  """

  weight: float = 1e-3
  name: str = pytree.field(default="identity_prior", pytree_node=False)
  identity: routing.Key[jt.Float[jt.Array, "... D"]] = routing.key(
      "parameters.gnm.identity.value"
  )
  mask: routing.Key[jt.Bool[jt.Array, "..."]] | None = routing.key(
      "collection.mask", optional=True
  )
  num_identity_components: int | None = pytree.field(
      default=None, pytree_node=False
  )
  identity_names: tuple[str, ...] = pytree.field(default=(), pytree_node=False)
  region_weights: Mapping[str, float] = pytree.field(
      default_factory=lambda: {"teeth": 100.0}, pytree_node=False
  )
  region_component_masks: Mapping[str, tuple[bool, ...]] = pytree.field(
      default_factory=dict, pytree_node=False
  )
  reduction: reduce_module.Reduction = pytree.field(
      default=reduce_module.Reduction.MEAN, pytree_node=False
  )

  @property
  def component_weights(self) -> jt.Float[jt.Array, "D"]:
    """Per-component regularization weights derived from stored metadata."""
    total_comps = (
        self.num_identity_components
        if self.num_identity_components is not None
        else len(self.identity_names)
    )
    weights = np.ones(total_comps, dtype=np.float32)
    matched_indices: set[int] = set()
    for i, comp_name in enumerate(self.identity_names[:total_comps]):
      for region_name, region_weight in self.region_weights.items():
        if region_name.lower() in comp_name.lower():
          weights[i] = float(region_weight)
          matched_indices.add(i)

    for region_name, region_weight in self.region_weights.items():
      if region_name in self.region_component_masks:
        comp_mask = self.region_component_masks[region_name]
        for i in range(min(total_comps, len(comp_mask))):
          if i not in matched_indices and comp_mask[i]:
            weights[i] = float(region_weight)

    return jnp.asarray(weights, dtype=jnp.float32)

  @classmethod
  def from_gnm(
      cls,
      gnm_np: gnm_numpy.GNM,
      *,
      weight: float = 1e-3,
      name: str = "identity_prior",
      num_identity_components: int | None = None,
      region_weights: Mapping[str, float] | None = None,
  ) -> Self:
    """Creates an IdentityPriorLoss configured with GNM component metadata.

    Args:
      gnm_np: NumPy GNM model instance.
      weight: Loss scaling weight multiplier.
      name: Identifier name for loss tracking.
      num_identity_components: Number of leading identity blendshape components
        to regularize.
      region_weights: Optional mapping of region names to loss weights. Defaults
        to {"teeth": 100.0} when region_weights is None.

    Returns:
      A configured IdentityPriorLoss instance.
    """
    total_comps = (
        num_identity_components
        if num_identity_components is not None
        else gnm_np.identity_dim
    )
    active_region_weights = (
        {"teeth": 100.0} if region_weights is None else dict(region_weights)
    )
    identity_names = tuple(gnm_np.identity_names[:total_comps])

    basis = np.asarray(
        gnm_np.vertex_identity_basis[:total_comps], dtype=np.float32
    )
    total_disp = np.linalg.norm(basis, axis=(1, 2))
    region_component_masks: dict[str, tuple[bool, ...]] = {}
    for region_name in active_region_weights:
      if region_name in gnm_np.vertex_group_names:
        group_mask = gnm_np.vertex_group_mask(region_name)
        group_disp = np.linalg.norm(basis[:, group_mask, :], axis=(1, 2))
        comp_flags = tuple(
            bool(total_disp[i] > 1e-6 and group_disp[i] / total_disp[i] > 0.5)
            for i in range(total_comps)
        )
        region_component_masks[region_name] = comp_flags

    return cls(
        weight=weight,
        name=name,
        num_identity_components=num_identity_components,
        identity_names=identity_names,
        region_weights=active_region_weights,
        region_component_masks=region_component_masks,
    )

  def __call__(
      self,
      *,
      identity: jt.Float[jt.Array, "... D"],
      mask: jt.Bool[jt.Array, "..."] | None = None,
  ) -> jt.Float[jt.Array, ""]:
    """Evaluates the weighted identity prior loss."""
    parameter_tensor = identity
    if self.num_identity_components is not None:
      parameter_tensor = parameter_tensor[..., : self.num_identity_components]

    squared = jnp.square(parameter_tensor)
    comp_weights = self.component_weights
    if comp_weights.shape[0] > 0:
      squared = squared * comp_weights.astype(parameter_tensor.dtype)
    if self.reduction == reduce_module.Reduction.NONE:
      per_sample = jnp.mean(squared, axis=-1) if squared.ndim >= 1 else squared
      loss = reduce_module.reduce(
          per_sample,
          mask=_align_mask_to_tensor(per_sample, mask),
          reduction=self.reduction,
      )
    else:
      loss = reduce_module.reduce(
          squared,
          mask=_align_mask_to_tensor(squared, mask),
          reduction=self.reduction,
      )
    return jnp.where(
        self.weight > 0.0,
        self.weight * loss,
        jnp.zeros_like(loss),
    )


@pytree.pytree_dataclass
class ExpressionPriorLoss(base.LossTerm):
  """Regularization prior loss for GNM facial expression coefficients.

  Attributes:
    weight: Loss term scale multiplier.
    name: Identifier name for loss tracking.
    expression: Routing key for expression parameter tensor.
    mask: Optional routing key for validity mask.
    reduction: Reduction mode applied to computed residuals.
  """

  weight: float = 5e-2
  name: str = pytree.field(default="expression_prior", pytree_node=False)
  expression: routing.Key[jt.Float[jt.Array, "... E"]] = routing.key(
      "parameters.gnm.expression.value"
  )
  mask: routing.Key[jt.Bool[jt.Array, "..."]] | None = routing.key(
      "collection.mask", optional=True
  )
  reduction: reduce_module.Reduction = pytree.field(
      default=reduce_module.Reduction.MEAN, pytree_node=False
  )

  def __call__(
      self,
      *,
      expression: jt.Float[jt.Array, "... E"],
      mask: jt.Bool[jt.Array, "..."] | None = None,
  ) -> jt.Float[jt.Array, ""]:
    """Evaluates the weighted expression prior loss."""
    loss = l2_prior_loss(expression, mask=mask, reduction=self.reduction)
    return jnp.where(
        self.weight > 0.0,
        self.weight * loss,
        jnp.zeros_like(loss),
    )


@pytree.pytree_dataclass
class JointPosePriorLoss(base.LossTerm):
  """Regularization prior loss for GNM articulated joint rotations.

  Attributes:
    weight: Loss term scale multiplier.
    name: Identifier name for loss tracking.
    rotations: Routing key for joint rotation parameter tensor.
    mask: Optional routing key for validity mask.
    exclude_root: If True, root joint (joint 0) is excluded when constructing
      default weights.
    joint_indices: Optional sequence of joint indices to regularize.
    joint_weights: Optional sequence of weights corresponding to
      `joint_indices`.
    reduction: Reduction mode applied to computed residuals.
  """

  weight: float = 1e-1
  name: str = pytree.field(default="pose_prior", pytree_node=False)
  rotations: routing.Key[jt.Float[jt.Array, "... J 3"]] = routing.key(
      "parameters.gnm.rotations.value"
  )
  mask: routing.Key[jt.Bool[jt.Array, "..."]] | None = routing.key(
      "collection.mask", optional=True
  )
  exclude_root: bool = pytree.field(default=True, pytree_node=False)
  joint_indices: tuple[int, ...] | None = pytree.field(
      default=None, pytree_node=False
  )
  joint_weights: tuple[float, ...] | None = pytree.field(
      default=None, pytree_node=False
  )
  reduction: reduce_module.Reduction = pytree.field(
      default=reduce_module.Reduction.MEAN, pytree_node=False
  )

  @classmethod
  def from_names(
      cls,
      gnm_np: gnm_numpy.GNM,
      *,
      weight: float = 1e-1,
      name: str = "pose_prior",
      joint_names: Sequence[str] | None = None,
      joint_weights: Mapping[str, float] | None = None,
      default_weight: float | None = None,
      exclude_root: bool = True,
  ) -> Self:
    """Creates a JointPosePriorLoss with joint weights inferred by name.

    Args:
      gnm_np: NumPy GNM model instance providing joint names.
      weight: Loss scaling weight multiplier.
      name: Identifier name for loss tracking.
      joint_names: Optional sequence of joint names to regularize.
      joint_weights: Optional mapping from joint name to loss weight.
      default_weight: Fallback weight applied to joints not in joint_weights.
        Defaults to 1.0 when `joint_weights` is None, and 0.0 otherwise.
      exclude_root: If True and root is not in joint_weights, root joint weight
        is set to 0.0.

    Returns:
      A configured JointPosePriorLoss instance.
    """
    if joint_names is None and joint_weights is None:
      target_joint = "head" if "head" in gnm_np.joint_names else "neck"
      if target_joint in gnm_np.joint_names:
        target_index = gnm_np.joint_names.index(target_joint)
        return cls(
            weight=weight,
            name=name,
            exclude_root=exclude_root,
            joint_indices=(target_index,),
            joint_weights=(1.0,),
        )
      return cls(
          weight=weight,
          name=name,
          exclude_root=exclude_root,
          joint_indices=(),
          joint_weights=(),
      )

    resolved_default_weight = (
        1.0
        if default_weight is None and joint_weights is None
        else (0.0 if default_weight is None else float(default_weight))
    )
    candidates = joint_names if joint_names is not None else gnm_np.joint_names
    indices: list[int] = []
    weights: list[float] = []
    for joint_name in candidates:
      if joint_name not in gnm_np.joint_names:
        continue
      i = gnm_np.joint_names.index(joint_name)
      if (
          i == 0
          and exclude_root
          and (joint_weights is None or joint_name not in joint_weights)
      ):
        continue
      indices.append(i)
      if joint_weights is not None and joint_name in joint_weights:
        weights.append(float(joint_weights[joint_name]))
      elif i == 0 and exclude_root:
        weights.append(0.0)
      else:
        weights.append(resolved_default_weight)

    return cls(
        weight=weight,
        name=name,
        exclude_root=exclude_root,
        joint_indices=tuple(indices),
        joint_weights=tuple(weights),
    )

  def __call__(
      self,
      *,
      rotations: jt.Float[jt.Array, "... J 3"],
      mask: jt.Bool[jt.Array, "..."] | None = None,
  ) -> jt.Float[jt.Array, ""]:
    """Evaluates the weighted joint pose prior loss."""
    if self.joint_indices is not None:
      indices_arr = jnp.asarray(self.joint_indices, dtype=jnp.int32)
      selected = jnp.take(rotations, indices_arr, axis=-2)
      weights = (
          self.joint_weights
          if self.joint_weights is not None
          else (1.0,) * len(self.joint_indices)
      )
      loss_value = pose_prior_loss(
          selected,
          joint_weights=weights,
          mask=mask,
          reduction=self.reduction,
      )
    elif self.joint_weights is not None:
      loss_value = pose_prior_loss(
          rotations,
          joint_weights=self.joint_weights,
          mask=mask,
          reduction=self.reduction,
      )
    else:
      num_joints = rotations.shape[-2]
      default_weights = tuple(
          1.0 if (i == 1 or (i == 0 and not self.exclude_root)) else 0.0
          for i in range(num_joints)
      )
      loss_value = pose_prior_loss(
          rotations,
          joint_weights=default_weights,
          mask=mask,
          reduction=self.reduction,
      )
    return jnp.where(
        self.weight > 0.0,
        self.weight * loss_value,
        jnp.zeros_like(loss_value),
    )


def _align_mask_to_tensor(
    tensor: jt.Float[jt.Array, "..."],
    mask: jt.Bool[jt.Array, "..."] | jt.Float[jt.Array, "..."] | None,
) -> jt.Bool[jt.Array, "..."] | jt.Float[jt.Array, "..."] | None:
  """Collapses leading batch axes of `mask` where `tensor` is singleton."""
  if mask is None:
    return None
  aligned_mask = mask
  for axis_index in range(min(3, aligned_mask.ndim, tensor.ndim)):
    if tensor.shape[axis_index] == 1 and aligned_mask.shape[axis_index] > 1:
      aligned_mask = jnp.any(
          jnp.asarray(aligned_mask, dtype=jnp.bool_),
          axis=axis_index,
          keepdims=True,
      )
  return aligned_mask
