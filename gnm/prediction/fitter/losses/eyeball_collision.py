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

"""Eyeball-eyelid contact, intersection, and thickness loss terms."""

from collections.abc import Mapping, Sequence
import enum
from typing import Final, Self

from gnm.prediction.fitter import math as fitting_math
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import reduce as reduce_module
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.losses import base
from gnm.shape import gnm_numpy
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np
import typeguard


@enum.unique
class CollisionKind(enum.Enum):
  """Constraint mode relative to the offset eyeball surface."""

  CONTACT = "contact"
  INTERSECTION = "intersection"
  THICKNESS = "thickness"


CONTACT_OFFSET: Final[float] = -0.0002
SKIN_OFFSET: Final[float] = 0.001
THICKNESS_OFFSET: Final[float] = 0.0005

SCLERA_SIDE_INDICES: Final[Mapping[str, tuple[int, int]]] = {
    "left": (17094, 17067),
    "right": (17480, 17453),
}

CORNEAL_APEX_INDEX: Final[Mapping[str, int]] = {
    "left": 17303,
    "right": 17689,
}

LIMBUS_POINT_INDEX: Final[Mapping[str, int]] = {
    "left": 17179,
    "right": 17565,
}

COLLISION_VERTEX_GROUP: Final[Mapping[CollisionKind, str]] = {
    CollisionKind.CONTACT: "eyelid_shrinkwrap",
    CollisionKind.INTERSECTION: "eyelid_keepabove",
    CollisionKind.THICKNESS: "eyelid_thickness",
}

DEFAULT_OFFSET: Final[Mapping[CollisionKind, float]] = {
    CollisionKind.CONTACT: CONTACT_OFFSET,
    CollisionKind.INTERSECTION: SKIN_OFFSET,
    CollisionKind.THICKNESS: THICKNESS_OFFSET,
}


@pytree.pytree_dataclass
class EyeballSurfaceDistanceData(pytree.PyTreeNode):
  """Definition of marker and check vertices for one eyeball surface constraint.

  Attributes:
    sclera_side_indices: Two opposite scleral vertex indices of shape (2,).
    corneal_apex_index: Scalar vertex index of the corneal apex.
    limbus_point_index: Scalar vertex index on the corneal limbus rim.
    check_indices: 1D array of eyelid vertex indices to check against the
      eyeball surface.
    collision_kind: Constraint mode (CONTACT, INTERSECTION, or THICKNESS).
    offset: Distance offset from the eyeball surface in meters.
  """

  sclera_side_indices: jt.Int32[jt.Array, "2"] = pytree.field(pytree_node=True)
  corneal_apex_index: jt.Int32[jt.Array, ""] = pytree.field(pytree_node=True)
  limbus_point_index: jt.Int32[jt.Array, ""] = pytree.field(pytree_node=True)
  check_indices: jt.Int32[jt.Array, "C"] = pytree.field(pytree_node=True)
  collision_kind: CollisionKind = pytree.field(pytree_node=False)
  offset: jt.Float[jt.Array, ""] = pytree.field(pytree_node=True)

  def __post_init__(self) -> None:
    """Validates shapes and dtypes of index tensors.

    Raises:
      ValueError: If index arrays do not have int32 dtype or expected ranks.
    """
    if self.sclera_side_indices.dtype != jnp.int32:
      raise ValueError("sclera_side_indices must have dtype jnp.int32.")
    if self.corneal_apex_index.dtype != jnp.int32:
      raise ValueError("corneal_apex_index must have dtype jnp.int32.")
    if self.limbus_point_index.dtype != jnp.int32:
      raise ValueError("limbus_point_index must have dtype jnp.int32.")
    if self.check_indices.dtype != jnp.int32:
      raise ValueError("check_indices must have dtype jnp.int32.")
    if self.sclera_side_indices.shape != (2,):
      raise ValueError("sclera_side_indices must have shape (2,).")
    if self.check_indices.ndim != 1:
      raise ValueError("check_indices must be 1D.")
    if self.corneal_apex_index.ndim != 0:
      raise ValueError("corneal_apex_index must be a scalar.")
    if self.limbus_point_index.ndim != 0:
      raise ValueError("limbus_point_index must be a scalar.")

  @classmethod
  def create(
      cls,
      eye_name: str,
      collision_kind: CollisionKind,
      check_indices: jt.Int[jt.ArrayLike, "C"] | Sequence[int],
      offset: float | None = None,
      sclera_side_indices: Mapping[str, tuple[int, int]] | None = None,
      corneal_apex_index: Mapping[str, int] | None = None,
      limbus_point_index: Mapping[str, int] | None = None,
  ) -> Self:
    """Creates an EyeballSurfaceDistanceData instance for `'left'` or `'right'`.

    Raises:
      ValueError: If `eye_name` is not `'left'` or `'right'`.
    """
    if eye_name not in ("left", "right"):
      raise ValueError(
          f"Invalid eye_name: {eye_name!r}. Must be 'left' or 'right'."
      )
    resolved_offset = (
        DEFAULT_OFFSET[collision_kind] if offset is None else offset
    )
    resolved_sclera = (
        SCLERA_SIDE_INDICES
        if sclera_side_indices is None
        else sclera_side_indices
    )
    resolved_apex = (
        CORNEAL_APEX_INDEX if corneal_apex_index is None else corneal_apex_index
    )
    resolved_limbus = (
        LIMBUS_POINT_INDEX if limbus_point_index is None else limbus_point_index
    )
    return cls(
        sclera_side_indices=jnp.asarray(
            resolved_sclera[eye_name], dtype=jnp.int32
        ),
        corneal_apex_index=jnp.asarray(
            resolved_apex[eye_name], dtype=jnp.int32
        ),
        limbus_point_index=jnp.asarray(
            resolved_limbus[eye_name], dtype=jnp.int32
        ),
        check_indices=jnp.asarray(check_indices, dtype=jnp.int32),
        collision_kind=collision_kind,
        offset=jnp.asarray(resolved_offset, dtype=jnp.float32),
    )


def make_eyeball_data(
    gnm_np: gnm_numpy.GNM,
    collision_kind: CollisionKind,
    offset: float | None = None,
    sclera_side_indices: Mapping[str, tuple[int, int]] | None = None,
    corneal_apex_index: Mapping[str, int] | None = None,
    limbus_point_index: Mapping[str, int] | None = None,
) -> tuple[EyeballSurfaceDistanceData, ...]:
  """Builds EyeballSurfaceDistanceData for `'left'` and `'right'` eyes.

  Requires the collision eyelid vertex group
  (`COLLISION_VERTEX_GROUP[collision_kind]`) and outer eyeball subregion
  groups (`'sclera_exteriors'`, `'corneas'`) to be registered on `gnm_np`
  (for example via `gnm.prediction.gnm_loader.load_gnm_from_remote` or
  `gnm.prediction.gnm_loader.register_fitter_vertex_groups`). Does not
  mutate `gnm_np`.

  Args:
    gnm_np: NumPy GNM head model instance.
    collision_kind: Constraint mode relative to the eyeball surface.
    offset: Optional signed surface offset override in meters.
    sclera_side_indices: Optional per-eye scleral pole index pairs.
    corneal_apex_index: Optional per-eye corneal apex vertex index.
    limbus_point_index: Optional per-eye corneal limbus vertex index.

  Returns:
    Two-element tuple of `EyeballSurfaceDistanceData` for `'left'` and
    `'right'`.

  Raises:
    ValueError: If `gnm_np` is missing any required vertex group, or if any
      resolved eyeball reference marker lies outside its eye's outer
      eyeball shell vertex groups (`'eye_exteriors'` / `'eyeball_exterior'`,
      `'sclera_exteriors'`, `'corneas'`).
  """
  group_name = COLLISION_VERTEX_GROUP[collision_kind]
  required_groups = (group_name, "sclera_exteriors", "corneas")
  existing_groups = set(gnm_np.vertex_group_names)
  missing_groups = [
      name for name in required_groups if name not in existing_groups
  ]
  if missing_groups:
    raise ValueError(
        f"GNM model is missing required vertex group(s): {missing_groups!r}."
        " Load or register them via gnm.prediction.gnm_loader"
        " (load_gnm_from_remote or register_fitter_vertex_groups)."
    )
  all_check_indices = gnm_np.vertex_group_indices(group_name)

  resolved_sclera_sides = (
      sclera_side_indices
      if sclera_side_indices is not None
      else SCLERA_SIDE_INDICES
  )
  resolved_apex = (
      corneal_apex_index
      if corneal_apex_index is not None
      else CORNEAL_APEX_INDEX
  )
  resolved_limbus = (
      limbus_point_index
      if limbus_point_index is not None
      else LIMBUS_POINT_INDEX
  )

  surface_data: list[EyeballSurfaceDistanceData] = []
  for side in ("left", "right"):
    _validate_outer_eyeball_markers(
        gnm_np=gnm_np,
        eye_name=f"{side}_eye",
        sclera_pair=resolved_sclera_sides[side],
        limbus_index=resolved_limbus[side],
        apex_index=resolved_apex[side],
    )
    side_indices = gnm_np.vertex_group_indices(side)
    side_check_indices = np.intersect1d(side_indices, all_check_indices)
    surface_data.append(
        EyeballSurfaceDistanceData.create(
            eye_name=side,
            collision_kind=collision_kind,
            check_indices=side_check_indices,
            offset=offset,
            sclera_side_indices=resolved_sclera_sides,
            corneal_apex_index=resolved_apex,
            limbus_point_index=resolved_limbus,
        )
    )
  return tuple(surface_data)


@jt.jaxtyped(typechecker=typeguard.typechecked)
def eyeball_surface_distance_errors(
    points_3d: jt.Float[jt.Array, "... V 3"],
    eyeball_surface_data: Sequence[EyeballSurfaceDistanceData],
) -> jt.Float[jt.Array, "... M"]:
  """Computes unreduced squared distance errors relative to the eyeball surface.

  Raises:
    ValueError: If `eyeball_surface_data` is empty.
  """
  if not eyeball_surface_data:
    raise ValueError("eyeball_surface_data must not be empty.")

  all_squared_errors: list[jt.Float[jt.Array, "... C"]] = []

  for data in eyeball_surface_data:
    sclera_sides = jnp.take(points_3d, data.sclera_side_indices, axis=-2)
    limbus_point = points_3d[..., data.limbus_point_index, :]
    corneal_apex = points_3d[..., data.corneal_apex_index, :]

    sclera_center = jnp.mean(sclera_sides, axis=-2)

    sclera_stretch = sclera_sides[..., 0, :] - sclera_sides[..., 1, :]
    sclera_radius = fitting_math.safe_norm(sclera_stretch, axis=-1) / 2.0

    cornea_vector = corneal_apex - sclera_center
    cornea_offset = fitting_math.safe_norm(cornea_vector, axis=-1)
    cornea_bulge = cornea_offset - sclera_radius

    optical_axis = jnp.asarray(
        fitting_math.safe_normalize(cornea_vector, axis=-1)
    )
    limbus_vector = limbus_point - sclera_center
    limbus_axis = jnp.asarray(
        fitting_math.safe_normalize(limbus_vector, axis=-1)
    )

    limbus_angle, limbus_cos = fitting_math.safe_angle_between_vectors(
        optical_axis, limbus_axis
    )

    check_points = jnp.take(points_3d, data.check_indices, axis=-2)
    check_vectors = check_points - sclera_center[..., jnp.newaxis, :]

    check_distances = fitting_math.safe_norm(check_vectors, axis=-1)
    check_directions = jnp.asarray(
        fitting_math.safe_normalize(check_vectors, axis=-1)
    )

    check_angles, check_cos = fitting_math.safe_angle_between_vectors(
        check_directions, optical_axis[..., jnp.newaxis, :]
    )

    safe_limbus_angle = jnp.where(
        limbus_angle <= 0.0,
        jnp.array(1.0, dtype=limbus_angle.dtype),
        limbus_angle,
    )
    bulge_cosine = jnp.cos(
        check_angles / safe_limbus_angle[..., jnp.newaxis] * jnp.pi
    )

    bulge_offset = jnp.where(
        limbus_angle[..., jnp.newaxis] <= 0.0,
        jnp.array(0.0, dtype=points_3d.dtype),
        (1.0 + bulge_cosine) / 2.0 * cornea_bulge[..., jnp.newaxis],
    )
    surface_offsets = jnp.ones_like(check_cos) * sclera_radius[..., jnp.newaxis]

    surface_offsets = jnp.where(
        limbus_cos[..., jnp.newaxis] < check_cos,
        surface_offsets + bulge_offset,
        surface_offsets,
    )

    errors = data.offset + surface_offsets - check_distances

    if data.collision_kind == CollisionKind.INTERSECTION:
      errors = jnp.maximum(errors, 0.0)
    elif data.collision_kind == CollisionKind.THICKNESS:
      errors = jnp.minimum(errors, 0.0)

    all_squared_errors.append(jnp.square(errors))

  return jnp.concatenate(all_squared_errors, axis=-1)


@jt.jaxtyped(typechecker=typeguard.typechecked)
def eyeball_surface_distance_loss(
    points_3d: jt.Float[jt.Array, "... V 3"],
    eyeball_surface_data: Sequence[EyeballSurfaceDistanceData],
    *,
    mask: jt.Bool[jt.Array, "..."] | None = None,
    reduction: reduce_module.Reduction = reduce_module.Reduction.MEAN,
) -> jt.Float[jt.Array, "..."]:
  """Computes squared eyeball surface distance loss with optional masking."""
  squared_errors = eyeball_surface_distance_errors(
      points_3d,
      eyeball_surface_data,
  )
  effective_mask = mask
  if effective_mask is not None:
    if (
        effective_mask.ndim == 3
        and squared_errors.ndim >= 3
        and effective_mask.shape[2] > 1
        and squared_errors.shape[2] == 1
    ):
      effective_mask = jnp.any(effective_mask, axis=2, keepdims=True)
  return reduce_module.reduce(
      squared_errors, mask=effective_mask, reduction=reduction
  )


@pytree.pytree_dataclass
class EyeballCollisionLoss(base.LossTerm):
  """Penalizes eyelid-eyeball contact, intersection, or thickness errors.

  Attributes:
    weight: Loss term scale multiplier.
    name: Identifier name for loss tracking.
    vertices: Routing key for posed 3D mesh vertices.
    mask: Optional routing key for validity mask.
    eyeball_surface_data: Tuple of EyeballSurfaceDistanceData definitions.
    reduction: Reduction mode applied to the loss (MEAN, SUM, or NONE).
  """

  weight: float = 1.0
  name: str = pytree.field(default="eyeball_collision", pytree_node=False)
  vertices: routing.Key[jt.Float[jt.Array, "... V 3"]] = routing.key(
      "forward_output.gnm_output.vertices"
  )
  mask: routing.Key[jt.Bool[jt.Array, "..."]] | None = routing.key(
      "collection.mask", optional=True
  )
  eyeball_surface_data: tuple[EyeballSurfaceDistanceData, ...] = pytree.field(
      default=(), pytree_node=True
  )
  reduction: reduce_module.Reduction = pytree.field(
      default=reduce_module.Reduction.MEAN, pytree_node=False
  )

  def __post_init__(self) -> None:
    super().__post_init__()
    object.__setattr__(
        self, "eyeball_surface_data", tuple(self.eyeball_surface_data)
    )

  @classmethod
  def from_gnm(
      cls,
      gnm_np: gnm_numpy.GNM,
      *,
      collision_kind: CollisionKind = CollisionKind.CONTACT,
      offset: float | None = None,
      weight: float = 1.0,
      name: str = "eyeball_collision",
      reduction: reduce_module.Reduction = reduce_module.Reduction.MEAN,
  ) -> Self:
    """Creates an EyeballCollisionLoss from a `gnm_numpy.GNM` model."""
    surface_data = make_eyeball_data(
        gnm_np=gnm_np,
        collision_kind=collision_kind,
        offset=offset,
    )
    return cls(
        weight=weight,
        name=name,
        eyeball_surface_data=surface_data,
        reduction=reduction,
    )

  def __call__(
      self,
      *,
      vertices: jt.Float[jt.Array, "... V 3"],
      mask: jt.Bool[jt.Array, "..."] | None = None,
  ) -> jt.Float[jt.Array, ""]:
    """Evaluates the weighted eyeball collision loss."""
    if not self.eyeball_surface_data:
      return jnp.array(0.0, dtype=jnp.float32)
    loss_value = eyeball_surface_distance_loss(
        vertices,
        self.eyeball_surface_data,
        mask=mask,
        reduction=self.reduction,
    )
    return jnp.where(
        self.weight > 0.0,
        self.weight * loss_value,
        jnp.zeros_like(loss_value),
    )


def _validate_outer_eyeball_markers(
    gnm_np: gnm_numpy.GNM,
    eye_name: str,
    sclera_pair: tuple[int, int],
    limbus_index: int,
    apex_index: int,
) -> None:
  """Validates that eyeball markers belong to `eye_name` outer-shell groups.

  Args:
    gnm_np: NumPy GNM shape model instance.
    eye_name: Eyeball vertex group name (`'left_eye'` or `'right_eye'`).
    sclera_pair: Opposite sclera vertex index pair `(side_0, side_1)`.
    limbus_index: Limbus boundary vertex index.
    apex_index: Corneal apex vertex index.

  Raises:
    ValueError: If any marker index lies outside the present outer-shell
      vertex groups (`'eye_exteriors'`, `'sclera_exteriors'`, `'corneas'`).
  """
  eye_vertex_set = set(
      int(index) for index in gnm_np.vertex_group_indices(eye_name)
  )
  all_markers = (*sclera_pair, limbus_index, apex_index)
  for vertex_index in all_markers:
    if vertex_index not in eye_vertex_set:
      raise ValueError(
          f"Eyeball marker {vertex_index} is outside {eye_name!r}."
      )

  outer_group_name: str | None = None
  if "eye_exteriors" in gnm_np.vertex_group_names:
    outer_group_name = "eye_exteriors"
  elif "eyeball_exterior" in gnm_np.vertex_group_names:
    outer_group_name = "eyeball_exterior"
  if outer_group_name is not None:
    outer_vertex_set = set(
        int(index) for index in gnm_np.vertex_group_indices(outer_group_name)
    )
    for vertex_index in all_markers:
      if vertex_index not in outer_vertex_set:
        raise ValueError(
            f"Eyeball marker {vertex_index} for {eye_name!r} is outside"
            f" outer-shell group {outer_group_name!r}."
        )

  sclera_exterior_set = set(
      int(index) for index in gnm_np.vertex_group_indices("sclera_exteriors")
  )
  for vertex_index in sclera_pair:
    if vertex_index not in sclera_exterior_set:
      raise ValueError(
          f"Sclera marker {vertex_index} for {eye_name!r} is outside"
          " 'sclera_exteriors'."
      )

  cornea_set = set(
      int(index) for index in gnm_np.vertex_group_indices("corneas")
  )
  for vertex_index in (limbus_index, apex_index):
    if vertex_index not in cornea_set:
      raise ValueError(
          f"Cornea marker {vertex_index} for {eye_name!r} is outside 'corneas'."
      )
