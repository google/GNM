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

"""Sticky lips loss term penalizing small unnatural mouth openings."""

from typing import Self

from gnm.prediction.fitter import math as fitting_math
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import reduce as reduce_module
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.losses import base
from gnm.shape import gnm_numpy
import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np
import typeguard

# fmt: off
LIP_EDGE_LOOPS: jt.Int[np.ndarray, "8 58"] = np.array(
    [
        [10701, 10699, 10697, 10694, 10695, 11884, 11912, 11856],
        [10700, 10698, 10696, 10693, 10692, 11885, 11913, 11857],
        [10714, 10793, 10794, 10738, 10737, 11887, 11915, 11859],
        [10715, 10792, 10795, 10740, 10741, 11888, 11916, 11860],
        [10716, 10790, 10796, 10744, 10743, 11890, 11918, 11862],
        [10717, 10791, 10797, 10746, 10747, 11892, 11920, 11864],
        [10720, 10799, 10798, 10750, 10749, 11894, 11922, 11866],
        [10719, 10800, 10802, 10767, 10768, 11906, 11934, 11878],
        [10718, 10801, 10803, 10765, 10764, 11904, 11932, 11876],
        [10733, 10806, 10805, 10762, 10761, 11902, 11930, 11874],
        [10732, 10807, 10804, 10758, 10759, 11900, 11928, 11872],
        [10731, 10779, 10777, 10752, 10753, 11897, 11924, 11868],
        [10734, 10778, 10776, 10755, 10754, 11896, 11925, 11869],
        [10711, 10710, 10709, 10708, 10707, 11880, 11908, 11852],
        [12276, 12272, 12285, 12282, 12275, 12277, 12278, 12348],
        [4583, 4582, 4581, 4580, 4579, 5752, 5780, 5724],
        [4606, 4650, 4648, 4627, 4626, 5768, 5797, 5741],
        [4603, 4651, 4649, 4624, 4625, 5769, 5796, 5740],
        [4604, 4679, 4676, 4630, 4631, 5772, 5800, 5744],
        [4605, 4678, 4677, 4634, 4633, 5774, 5802, 5746],
        [4590, 4673, 4675, 4637, 4636, 5776, 5804, 5748],
        [4591, 4672, 4674, 4639, 4640, 5778, 5806, 5750],
        [4592, 4671, 4670, 4622, 4621, 5766, 5794, 5738],
        [4589, 4663, 4669, 4618, 4619, 5764, 5792, 5736],
        [4588, 4662, 4668, 4616, 4615, 5762, 5790, 5734],
        [4587, 4664, 4667, 4612, 4613, 5760, 5788, 5732],
        [4586, 4665, 4666, 4610, 4609, 5759, 5787, 5731],
        [4572, 4570, 4568, 4565, 4564, 5757, 5785, 5729],
        [4573, 4571, 4569, 4566, 4567, 5756, 5784, 5728],
        [5155, 5156, 5157, 5158, 4608, 5754, 5783, 5727],
        [4602, 4699, 4693, 4653, 4607, 5755, 5782, 5726],
        [4597, 4696, 4694, 4652, 4611, 5758, 5786, 5730],
        [4596, 4695, 4698, 4654, 4614, 5761, 5789, 5733],
        [4601, 4697, 4680, 4655, 4617, 5763, 5791, 5735],
        [4600, 4682, 4681, 4656, 4620, 5765, 5793, 5737],
        [4599, 4683, 4684, 4657, 4623, 5767, 5795, 5739],
        [4598, 4685, 4686, 4658, 4641, 5779, 5807, 5751],
        [4595, 4687, 4688, 4659, 4638, 5777, 5805, 5749],
        [4594, 4690, 4689, 4660, 4635, 5775, 5803, 5747],
        [4593, 4691, 4692, 4661, 4632, 5773, 5801, 5745],
        [4585, 4643, 4645, 4647, 4628, 5770, 5799, 5743],
        [4584, 4642, 4644, 4646, 4629, 5771, 5798, 5742],
        [4574, 4575, 4576, 4577, 4578, 5753, 5781, 5725],
        [12270, 12284, 12271, 12280, 12281, 12265, 12264, 12347],
        [10702, 10703, 10704, 10705, 10706, 11881, 11909, 11853],
        [10712, 10770, 10772, 10774, 10757, 11899, 11926, 11870],
        [10713, 10771, 10773, 10775, 10756, 11898, 11927, 11871],
        [10721, 10819, 10820, 10789, 10760, 11901, 11929, 11873],
        [10722, 10818, 10817, 10788, 10763, 11903, 11931, 11875],
        [10723, 10815, 10816, 10787, 10766, 11905, 11933, 11877],
        [10726, 10813, 10814, 10786, 10769, 11907, 11935, 11879],
        [10727, 10811, 10812, 10785, 10751, 11895, 11923, 11867],
        [10728, 10810, 10809, 10784, 10748, 11893, 11921, 11865],
        [10729, 10825, 10808, 10783, 10745, 11891, 11919, 11863],
        [10724, 10823, 10826, 10782, 10742, 11889, 11917, 11861],
        [10725, 10824, 10822, 10780, 10739, 11886, 11914, 11858],
        [10730, 10827, 10821, 10781, 10735, 11883, 11910, 11854],
        [11283, 11284, 11285, 11286, 10736, 11882, 11911, 11855],
    ],
    dtype=np.int32,
).T
# fmt: on

_HALF_LIP_LOOP_WIDTH = LIP_EDGE_LOOPS.shape[1] // 2
UPPER_LIP_CONTOURS = LIP_EDGE_LOOPS[:, :_HALF_LIP_LOOP_WIDTH]
LOWER_LIP_CONTOURS = LIP_EDGE_LOOPS[:, _HALF_LIP_LOOP_WIDTH:]
DEFAULT_UPPER_LIP_GRID_INDICES: jt.Int[np.ndarray, "5 19"] = UPPER_LIP_CONTOURS[
    1:-2, 5:-5
]
DEFAULT_LOWER_LIP_GRID_INDICES: jt.Int[np.ndarray, "5 19"] = LOWER_LIP_CONTOURS[
    1:-2, 5:-5
]

_SUPPORTED_MAJOR_VERSIONS: tuple[gnm_numpy.GNMMajorVersion, ...] = (
    gnm_numpy.GNMMajorVersion.V3,
    gnm_numpy.GNMMajorVersion.V4,
)


@jt.jaxtyped(typechecker=typeguard.typechecked)
def sticky_lips_loss(
    vertices: jt.Float[jt.Array, "... V 3"],
    triangles: jt.Int[jt.Array, "T 3"],
    *,
    upper_lip_indices: jt.Int[jt.ArrayLike, "Hu Wu"] = (
        DEFAULT_UPPER_LIP_GRID_INDICES
    ),
    lower_lip_indices: jt.Int[jt.ArrayLike, "Hl Wl"] = (
        DEFAULT_LOWER_LIP_GRID_INDICES
    ),
    gap_size: float = 0.0015,
    mask: jt.Bool[jt.Array, "..."] | jt.Float[jt.Array, "..."] | None = None,
    reduction: reduce_module.Reduction = reduce_module.Reduction.MEAN,
) -> jt.Float[jt.Array, "..."]:
  """Computes smooth-ramp sticky lips penalty scaled by 2.0.

  Args:
    vertices: Posed 3D mesh vertices of shape `(..., V, 3)`.
    triangles: Mesh triangle face indices of shape `(T, 3)`.
    upper_lip_indices: 2D array of upper lip contour vertex indices `(Hu, Wu)`.
    lower_lip_indices: 2D array of lower lip contour vertex indices `(Hl, Wl)`.
    gap_size: Distance threshold in meters below which lip separation is
      penalized.
    mask: Optional boolean or float mask broadcastable to `vertices`.
    reduction: Reduction strategy (MEAN, SUM, or NONE).

  Returns:
    Reduced sticky lips penalty scaled by a factor of 2.0.
  """
  upper_indices_arr = jnp.asarray(upper_lip_indices, dtype=jnp.int32)
  lower_indices_arr = jnp.asarray(lower_lip_indices, dtype=jnp.int32)

  vertices_detached = jax.lax.stop_gradient(vertices)
  (
      closest_upper_indices,
      closest_lower_point_index,
      closest_lower_indices,
      closest_upper_point_index,
  ) = _compute_correspondences(
      vertices_detached, upper_indices_arr, lower_indices_arr
  )

  normals = fitting_math.compute_vertex_normals(vertices, triangles)

  upper_points = jnp.take(vertices, upper_indices_arr, axis=-2)
  lower_points = jnp.take(vertices, lower_indices_arr, axis=-2)

  upper_normals = jnp.take(normals, upper_indices_arr, axis=-2)
  lower_normals = jnp.take(normals, lower_indices_arr, axis=-2)

  batch_dims = vertices.shape[:-2]
  upper_points_flat = upper_points.reshape(batch_dims + (-1, 3))
  lower_points_flat = lower_points.reshape(batch_dims + (-1, 3))
  upper_normals_flat = upper_normals.reshape(batch_dims + (-1, 3))
  lower_normals_flat = lower_normals.reshape(batch_dims + (-1, 3))

  indices_upper_expanded = jnp.broadcast_to(
      jnp.expand_dims(closest_upper_indices, axis=(-3, -1)),
      (
          *closest_upper_indices.shape[:-1],
          1,
          closest_upper_indices.shape[-1],
          3,
      ),
  )
  upper_peak_points = jnp.take_along_axis(
      upper_points, indices_upper_expanded, axis=-3
  ).squeeze(axis=-3)

  indices_lower_expanded = jnp.broadcast_to(
      jnp.expand_dims(closest_lower_point_index, axis=-1),
      (*closest_lower_point_index.shape, 3),
  )
  lower_closest_points = jnp.take_along_axis(
      lower_points_flat, indices_lower_expanded, axis=-2
  )
  lower_closest_normals = jnp.take_along_axis(
      lower_normals_flat, indices_lower_expanded, axis=-2
  )

  indices_lower_peak_expanded = jnp.broadcast_to(
      jnp.expand_dims(closest_lower_indices, axis=(-3, -1)),
      (
          *closest_lower_indices.shape[:-1],
          1,
          closest_lower_indices.shape[-1],
          3,
      ),
  )
  lower_peak_points = jnp.take_along_axis(
      lower_points, indices_lower_peak_expanded, axis=-3
  ).squeeze(axis=-3)

  indices_upper_closest_expanded = jnp.broadcast_to(
      jnp.expand_dims(closest_upper_point_index, axis=-1),
      (*closest_upper_point_index.shape, 3),
  )
  upper_closest_points = jnp.take_along_axis(
      upper_points_flat, indices_upper_closest_expanded, axis=-2
  )
  upper_closest_normals = jnp.take_along_axis(
      upper_normals_flat, indices_upper_closest_expanded, axis=-2
  )

  upper_distances = fitting_math.point_to_plane_distance(
      upper_peak_points, lower_closest_points, lower_closest_normals
  )
  lower_distances = fitting_math.point_to_plane_distance(
      lower_peak_points, upper_closest_points, upper_closest_normals
  )

  upper_penalties = fitting_math.smooth_ramp(upper_distances, 0.0, gap_size)
  lower_penalties = fitting_math.smooth_ramp(lower_distances, 0.0, gap_size)

  all_penalties = 2.0 * jnp.stack([upper_penalties, lower_penalties], axis=-1)

  effective_mask = mask
  if effective_mask is not None:
    if (
        effective_mask.ndim == 3
        and all_penalties.ndim >= 3
        and effective_mask.shape[2] > 1
        and all_penalties.shape[2] == 1
    ):
      if effective_mask.dtype == jnp.bool_:
        effective_mask = jnp.any(effective_mask, axis=2, keepdims=True)
      else:
        effective_mask = jnp.mean(effective_mask, axis=2, keepdims=True)

  return reduce_module.reduce(
      all_penalties, mask=effective_mask, reduction=reduction
  )


@pytree.pytree_dataclass
class StickyLipsLoss(base.LossTerm):
  """Loss term penalizing small unnatural gaps between upper and lower lips.

  Attributes:
    weight: Loss term scale multiplier.
    name: Identifier name for loss tracking.
    vertices: Routing key for posed 3D mesh vertices.
    mask: Optional routing key for validity mask.
    triangles: Mesh triangle face indices of shape (T, 3) for normal
      computation.
    upper_lip_indices: 2D array of upper lip contour vertex indices (Hu, Wu).
    lower_lip_indices: 2D array of lower lip contour vertex indices (Hl, Wl).
    gap_size: Distance threshold in meters below which lip separation is
      penalized.
    reduction: Reduction mode applied to the penalties (MEAN, SUM, or NONE).
  """

  weight: float = 1e-3
  name: str = pytree.field(default="sticky_lips", pytree_node=False)
  vertices: routing.Key[jt.Float[jt.Array, "... V 3"]] = routing.key(
      "forward_output.gnm_output.vertices"
  )
  mask: routing.Key[jt.Bool[jt.Array, "..."]] | None = routing.key(
      "collection.mask", optional=True
  )
  triangles: jt.Int[jt.Array, "T 3"] = pytree.field(
      default_factory=lambda: jnp.zeros((0, 3), dtype=jnp.int32),
      pytree_node=True,
  )
  upper_lip_indices: jt.Int[jt.Array, "Hu Wu"] = pytree.field(
      default_factory=lambda: jnp.asarray(
          DEFAULT_UPPER_LIP_GRID_INDICES, dtype=jnp.int32
      ),
      pytree_node=True,
  )
  lower_lip_indices: jt.Int[jt.Array, "Hl Wl"] = pytree.field(
      default_factory=lambda: jnp.asarray(
          DEFAULT_LOWER_LIP_GRID_INDICES, dtype=jnp.int32
      ),
      pytree_node=True,
  )
  gap_size: float = pytree.field(default=0.0015, pytree_node=False)
  reduction: reduce_module.Reduction = pytree.field(
      default=reduce_module.Reduction.MEAN, pytree_node=False
  )

  @classmethod
  def from_gnm(
      cls,
      gnm_np: gnm_numpy.GNM,
      *,
      weight: float = 1e-3,
      name: str = "sticky_lips",
      gap_size: float = 0.0015,
      reduction: reduce_module.Reduction = reduce_module.Reduction.MEAN,
  ) -> Self:
    """Creates a StickyLipsLoss with head lip indices from `gnm_np`.

    Raises:
      ValueError: If `gnm_np` is not a `HEAD` variant, has an unsupported
        major version, or has fewer vertices than required by the lip indices.
    """
    if gnm_np.variant != gnm_numpy.GNMVariant.HEAD:
      raise ValueError(
          "StickyLipsLoss requires a HEAD GNM model, got variant"
          f" {gnm_np.variant!r}."
      )
    if gnm_np.major_version not in _SUPPORTED_MAJOR_VERSIONS:
      raise ValueError(
          "StickyLipsLoss requires GNM major version in"
          f" {_SUPPORTED_MAJOR_VERSIONS!r}, got {gnm_np.major_version!r}."
      )
    lip_vertices = np.union1d(
        DEFAULT_UPPER_LIP_GRID_INDICES.ravel(),
        DEFAULT_LOWER_LIP_GRID_INDICES.ravel(),
    )
    max_lip_vertex = int(lip_vertices.max())
    if max_lip_vertex >= gnm_np.num_vertices:
      raise ValueError(
          f"StickyLipsLoss lip vertex index {max_lip_vertex} exceeds"
          f" gnm_np.num_vertices={gnm_np.num_vertices}."
      )
    triangles_np = np.asarray(gnm_np.triangles, dtype=np.int32)
    incident_mask = np.any(np.isin(triangles_np, lip_vertices), axis=-1)
    return cls(
        weight=weight,
        name=name,
        triangles=jnp.asarray(triangles_np[incident_mask], dtype=jnp.int32),
        upper_lip_indices=jnp.asarray(
            DEFAULT_UPPER_LIP_GRID_INDICES, dtype=jnp.int32
        ),
        lower_lip_indices=jnp.asarray(
            DEFAULT_LOWER_LIP_GRID_INDICES, dtype=jnp.int32
        ),
        gap_size=float(gap_size),
        reduction=reduction,
    )

  def __call__(
      self,
      *,
      vertices: jt.Float[jt.Array, "... V 3"],
      mask: jt.Bool[jt.Array, "..."] | None = None,
  ) -> jt.Float[jt.Array, ""]:
    """Evaluates the weighted sticky lips loss."""
    if self.triangles.shape[0] == 0:
      return jnp.array(0.0, dtype=jnp.float32)

    loss_value = sticky_lips_loss(
        vertices,
        self.triangles,
        upper_lip_indices=self.upper_lip_indices,
        lower_lip_indices=self.lower_lip_indices,
        gap_size=self.gap_size,
        mask=mask,
        reduction=self.reduction,
    )
    return jnp.where(
        self.weight > 0.0,
        self.weight * loss_value,
        jnp.zeros_like(loss_value),
    )


def _compute_correspondences(
    vertices: jt.Float[jt.Array, "... V 3"],
    upper_indices: jt.Int[jt.Array, "Hu Wu"],
    lower_indices: jt.Int[jt.Array, "Hl Wl"],
) -> tuple[
    jt.Int[jt.Array, "... Wu"],
    jt.Int[jt.Array, "... Wu"],
    jt.Int[jt.Array, "... Wl"],
    jt.Int[jt.Array, "... Wl"],
]:
  """Computes closest correspondences between upper and lower lip grids."""
  batch_dims = vertices.shape[:-2]

  upper_points = jnp.take(vertices, upper_indices, axis=-2)
  lower_points = jnp.take(vertices, lower_indices, axis=-2)

  height_upper, width_upper = upper_indices.shape
  height_lower, width_lower = lower_indices.shape

  upper_points_flat = upper_points.reshape(batch_dims + (-1, 3))
  lower_points_flat = lower_points.reshape(batch_dims + (-1, 3))

  upper_expanded = jnp.expand_dims(upper_points_flat, axis=-2)
  lower_expanded = jnp.expand_dims(lower_points_flat, axis=-3)
  dists_sq = jnp.sum(jnp.square(upper_expanded - lower_expanded), axis=-1)

  dists_sq_grid = dists_sq.reshape(
      batch_dims + (height_upper, width_upper, height_lower, width_lower)
  )

  min_lower_distances = jnp.min(dists_sq_grid, axis=(-2, -1))
  min_upper_distances = jnp.min(dists_sq_grid, axis=(-4, -3))

  closest_upper_indices = jnp.argmin(min_lower_distances, axis=-2)
  closest_lower_indices = jnp.argmin(min_upper_distances, axis=-2)

  closest_upper_indices_expanded = closest_upper_indices.reshape(
      (*batch_dims, 1, width_upper, 1, 1)
  )
  dists_per_upper_peak = jnp.take_along_axis(
      dists_sq_grid, closest_upper_indices_expanded, axis=-4
  )
  dists_per_upper_peak = jnp.squeeze(dists_per_upper_peak, axis=-4)
  dists_per_upper_peak_flat = dists_per_upper_peak.reshape(
      batch_dims + (width_upper, -1)
  )
  closest_lower_point_index = jnp.argmin(dists_per_upper_peak_flat, axis=-1)

  closest_lower_indices_expanded = closest_lower_indices.reshape(
      (*batch_dims, 1, 1, 1, width_lower)
  )
  dists_per_lower_peak = jnp.take_along_axis(
      dists_sq_grid, closest_lower_indices_expanded, axis=-2
  )
  dists_per_lower_peak = jnp.squeeze(dists_per_lower_peak, axis=-2)
  dists_per_lower_peak_transposed = jnp.moveaxis(dists_per_lower_peak, -1, -3)
  dists_per_lower_peak_flat = dists_per_lower_peak_transposed.reshape(
      batch_dims + (width_lower, -1)
  )
  closest_upper_point_index = jnp.argmin(dists_per_lower_peak_flat, axis=-1)

  return (
      closest_upper_indices,
      closest_lower_point_index,
      closest_lower_indices,
      closest_upper_point_index,
  )
