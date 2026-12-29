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

"""Self-intersection loss against convex hulls for GNM fitting."""

from collections.abc import Sequence
import dataclasses
from typing import Self

from gnm.prediction.fitter import correspondences as correspondences_module
from gnm.prediction.fitter import math as fitting_math
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import reduce as reduce_module
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.losses import base
from gnm.shape import gnm_numpy
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np
from scipy import spatial
import typeguard


_FPS_DENSE_DISTANCE_BUDGET_BYTES = 8 * 1024**2
_FPS_DISTANCE_BLOCK_ROWS = 64


@pytree.pytree_dataclass
class ConvexHullTest(pytree.PyTreeNode):
  """Precomputed specification of an intersection test for one convex hull.

  Attributes:
    hull_triangles: Indices of shape `(T, 3)` for the outward-wound triangles
      that define the template hull.
    hull_vertex_indices: All unique vertex indices of shape `(U,)` referenced by
      `hull_triangles`.
    correspondences: `LandmarkCorrespondences` instance that maps mesh vertices
      to the query points tested against the hull.
    padding: Safety margin for skin thickness, in meters, subtracted from signed
      distances before clamping to non-positive values and squaring.
  """

  hull_triangles: jt.Int32[jt.Array, "T 3"] = pytree.field(pytree_node=True)
  hull_vertex_indices: jt.Int32[jt.Array, "U"] = pytree.field(pytree_node=True)
  correspondences: correspondences_module.LandmarkCorrespondences = (
      pytree.field(pytree_node=True)
  )
  padding: float = pytree.field(default=0.002, pytree_node=False)


@dataclasses.dataclass(frozen=True, kw_only=True)
class VertexGroupConvexHullTest:
  """Config that builds a `ConvexHullTest` from GNM vertex groups.

  Attributes:
    hull_group: Expression for the vertex group that defines the hull geometry
      (for example, `'lower_teeth_and_gums'` or `'upper_teeth_and_gums'`).
    query_groups: Expressions for the vertex groups that define the query region
      (for example, `('upper_lip_region', 'lower_lip_region')`).
    query_point_count: Maximum count of query vertices kept by deterministic
      furthest-point sampling.
    padding: Safety margin for skin thickness, in meters.
  """

  hull_group: str
  query_groups: tuple[str, ...]
  query_point_count: int = 400
  padding: float = 0.002

  def build_convex_hull_test(
      self,
      gnm_np: gnm_numpy.GNM,
  ) -> ConvexHullTest:
    """Builds a `ConvexHullTest` from the template mesh of `gnm_np`.

    Args:
      gnm_np: NumPy GNM model that supplies template vertices and vertex groups.

    Returns:
      A `ConvexHullTest` with triangles of the template hull, unique vertex
      indices, and subsampled query correspondences.
    """
    template_vertices = np.asarray(
        gnm_np.template_vertex_positions, dtype=np.float32
    )
    hull_group_indices = np.asarray(
        gnm_np.vertex_group_indices(self.hull_group), dtype=np.int32
    )
    hull_vertices = template_vertices[hull_group_indices]
    hull_triangles = _compute_outward_convex_hull_triangles(
        hull_vertices, hull_group_indices
    )
    hull_vertex_indices = np.unique(hull_triangles)

    query_group_indices = np.asarray(
        gnm_np.vertex_group_indices(*self.query_groups), dtype=np.int32
    )
    if len(query_group_indices) > self.query_point_count:
      query_points = template_vertices[query_group_indices]
      sampled_local_indices = _furthest_point_sample(
          query_points, self.query_point_count
      )
      query_group_indices = query_group_indices[sampled_local_indices]

    correspondences = correspondences_module.LandmarkCorrespondences.create(
        indices=query_group_indices[:, np.newaxis],
        weights=np.ones((len(query_group_indices), 1), dtype=np.float32),
    )
    return ConvexHullTest(
        hull_triangles=jnp.asarray(hull_triangles, dtype=jnp.int32),
        hull_vertex_indices=jnp.asarray(hull_vertex_indices, dtype=jnp.int32),
        correspondences=correspondences,
        padding=float(self.padding),
    )


@jt.jaxtyped(typechecker=typeguard.typechecked)
def convex_hull_signed_distance(
    vertices: jt.Float[jt.Array, "... V 3"],
    hull_triangles: jt.Int[jt.Array, "T 3"],
    query_points: jt.Float[jt.Array, "... Q 3"],
    hull_vertex_indices: jt.Int[jt.Array, "U"],
) -> jt.Float[jt.Array, "... Q"]:
  """Computes signed distances from `query_points` to a deformed convex hull.

  Normalizes each triangle's edges before the cross product so face normals keep
  unit length on sub-millimeter triangles. Orients each normal outward from the
  centroid of the hull vertices so inverted triangles keep pointing outward.
  Computes exact support offsets `max_v <n, v>` over the vertices indexed by
  `hull_vertex_indices`.

  Negative values mark points strictly inside the hull, zero marks points on the
  boundary, and positive values mark points outside. If either edge or the cross
  product of the normalized edges has squared norm at or below `eps**2` (where
  `eps` is the dtype machine epsilon), that face is masked with `-1e9` so JAX
  gradients stay finite.

  Args:
    vertices: Positions of mesh vertices with shape `(..., V, 3)`.
    hull_triangles: Triangle indices of shape `(T, 3)` that define hull faces.
    query_points: 3D query points of shape `(..., Q, 3)`.
    hull_vertex_indices: All unique vertex indices of shape `(U,)` referenced by
      `hull_triangles`.

  Returns:
    Signed distances of shape `(..., Q)`. Returns `0.0` where every hull face is
    degenerate.
  """
  plane_vertices = jnp.take(vertices, hull_triangles, axis=-2)
  hull_points = jnp.take(vertices, hull_vertex_indices, axis=-2)

  vertex_0 = plane_vertices[..., 0, :]
  edge_1 = plane_vertices[..., 1, :] - vertex_0
  edge_2 = plane_vertices[..., 2, :] - vertex_0

  # Normalize edges first so `raw_normals` is scale-invariant on small teeth
  # triangles, and match `safe_norm`'s dtype floor (`eps**2`) so every unmasked
  # face keeps a unit normal.
  min_sq_norm = fitting_math.get_epsilon(plane_vertices) ** 2
  unit_edge_1 = jnp.asarray(fitting_math.safe_normalize(edge_1, axis=-1))
  unit_edge_2 = jnp.asarray(fitting_math.safe_normalize(edge_2, axis=-1))
  raw_normals = jnp.cross(unit_edge_1, unit_edge_2)
  degenerate = (
      (jnp.sum(jnp.square(edge_1), axis=-1) <= min_sq_norm)
      | (jnp.sum(jnp.square(edge_2), axis=-1) <= min_sq_norm)
      | (jnp.sum(jnp.square(raw_normals), axis=-1) <= min_sq_norm)
  )
  normals = jnp.asarray(fitting_math.safe_normalize(raw_normals, axis=-1))

  centroid = jnp.mean(hull_points, axis=-2)
  outward_dots = jnp.einsum(
      "...ti,...ti->...t", normals, vertex_0 - centroid[..., jnp.newaxis, :]
  )
  outward_sign = jnp.where(outward_dots < 0.0, -1.0, 1.0)
  normals = normals * outward_sign[..., jnp.newaxis]

  support_offsets = jnp.max(
      jnp.einsum("...ti,...ui->...tu", normals, hull_points), axis=-1
  )

  signed_distances_all_planes = (
      jnp.einsum("...ti,...qi->...qt", normals, query_points)
      - support_offsets[..., jnp.newaxis, :]
  )
  # Mask zero-area faces with a finite sentinel instead of -inf so reverse-mode
  # JAX gradients through `jnp.max` and `jnp.where` remain finite.
  signed_distances_all_planes = jnp.where(
      degenerate[..., jnp.newaxis, :],
      -1e9,
      signed_distances_all_planes,
  )
  all_degenerate = jnp.all(degenerate, axis=-1, keepdims=True)
  return jnp.where(
      all_degenerate, 0.0, jnp.max(signed_distances_all_planes, axis=-1)
  )


@jt.jaxtyped(typechecker=typeguard.typechecked)
def convex_hull_intersection_loss(
    vertices: jt.Float[jt.Array, "... V 3"],
    intersection_tests: Sequence[ConvexHullTest],
    *,
    mask: jt.Bool[jt.Array, "..."] | None = None,
    reduction: reduce_module.Reduction = reduce_module.Reduction.MEAN,
) -> jt.Float[jt.Array, "..."]:
  """Computes squared penetration loss summed across `intersection_tests`.

  Args:
    vertices: Positions of mesh vertices with shape `(..., V, 3)`.
    intersection_tests: Non-empty sequence of `ConvexHullTest` specifications.
    mask: Optional boolean mask aligned with leading batch dimensions. If a 3D
      mask has multiple views and the per-point loss has size 1 on the view
      axis, any valid view keeps that entry active. When `None`, all entries
      stay active.
    reduction: Reduction applied to each test term before summing.

  Returns:
    Reduced penetration loss across all entries in `intersection_tests`.

  Raises:
    ValueError: If `intersection_tests` is empty.
  """
  if not intersection_tests:
    raise ValueError("intersection_tests must not be empty.")

  total_loss = jnp.array(0.0, dtype=vertices.dtype)
  for test_spec in intersection_tests:
    hull_triangles = jnp.asarray(test_spec.hull_triangles, dtype=jnp.int32)
    query_points = test_spec.correspondences.apply(vertices)
    signed_dists = convex_hull_signed_distance(
        vertices,
        hull_triangles,
        query_points,
        hull_vertex_indices=test_spec.hull_vertex_indices,
    )
    shifted_dists = signed_dists - test_spec.padding
    penetration_sq = jnp.square(jnp.minimum(shifted_dists, 0.0))

    effective_mask = mask
    if effective_mask is not None:
      if (
          effective_mask.ndim == 3
          and penetration_sq.ndim >= 3
          and effective_mask.shape[2] > 1
          and penetration_sq.shape[2] == 1
      ):
        effective_mask = jnp.any(effective_mask, axis=2, keepdims=True)

    reduced_term = reduce_module.reduce(
        penetration_sq, mask=effective_mask, reduction=reduction
    )
    total_loss = total_loss + reduced_term

  return total_loss


@pytree.pytree_dataclass
class ConvexHullIntersectionLoss(base.LossTerm):
  """Loss term that penalizes query points within padded convex hulls.

  Attributes:
    weight: Scalar multiplier applied to the summed loss when positive.
    name: Identifier used to log this loss term.
    vertices: Routing key for posed mesh vertices of shape `(..., V, 3)`.
    mask: Optional routing key for the validity mask. When `None` or absent, all
      entries stay active.
    intersection_tests: Tuple of `ConvexHullTest` specifications evaluated on
      each call.
    reduction: Reduction applied to each test term (`MEAN`, `SUM`, or `NONE`).
  """

  weight: float = 1.0
  name: str = pytree.field(
      default="convex_hull_intersection", pytree_node=False
  )
  vertices: routing.Key[jt.Float[jt.Array, "... V 3"]] = routing.key(
      "forward_output.gnm_output.vertices"
  )
  mask: routing.Key[jt.Bool[jt.Array, "..."]] | None = routing.key(
      "collection.mask", optional=True
  )
  intersection_tests: tuple[ConvexHullTest, ...] = pytree.field(
      default=(), pytree_node=True
  )
  reduction: reduce_module.Reduction = pytree.field(
      default=reduce_module.Reduction.MEAN, pytree_node=False
  )

  def __post_init__(self) -> None:
    super().__post_init__()
    object.__setattr__(
        self, "intersection_tests", tuple(self.intersection_tests)
    )

  @classmethod
  def from_vertex_groups(
      cls,
      gnm_np: gnm_numpy.GNM,
      *,
      hull_group: str,
      query_groups: Sequence[str],
      query_point_count: int = 400,
      padding: float = 0.002,
      weight: float = 1.0,
      name: str = "convex_hull_intersection",
      weight_name: str | None = None,
      reduction: reduce_module.Reduction = reduce_module.Reduction.MEAN,
  ) -> Self:
    """Creates a loss term for one hull group and its query groups.

    Args:
      gnm_np: NumPy GNM model that supplies template vertices and vertex groups.
      hull_group: Expression for the vertex group that defines the hull.
      query_groups: Expressions for the vertex groups tested against the hull.
      query_point_count: Maximum count of query vertices kept by deterministic
        furthest-point sampling.
      padding: Safety margin for skin thickness, in meters.
      weight: Scalar multiplier applied to the loss when positive.
      name: Identifier used to log this loss term.
      weight_name: Optional shared key used to override `weight`. Defaults to
        `name` when `None`.
      reduction: Reduction applied to the test term.

    Returns:
      A configured `ConvexHullIntersectionLoss` with one `ConvexHullTest`.
    """
    builder = VertexGroupConvexHullTest(
        hull_group=hull_group,
        query_groups=tuple(query_groups),
        query_point_count=query_point_count,
        padding=padding,
    )
    hull_test = builder.build_convex_hull_test(gnm_np)
    return cls(
        weight=weight,
        name=name,
        weight_name=weight_name,
        intersection_tests=(hull_test,),
        reduction=reduction,
    )

  def __call__(
      self,
      *,
      vertices: jt.Float[jt.Array, "... V 3"],
      mask: jt.Bool[jt.Array, "..."] | None = None,
  ) -> jt.Float[jt.Array, ""]:
    """Evaluates the weighted loss for `vertices`.

    Args:
      vertices: Positions of mesh vertices with shape `(..., V, 3)`.
      mask: Optional boolean mask aligned with leading batch dimensions. When
        `None`, all entries stay active.

    Returns:
      Weighted penetration loss, or `0.0` when `intersection_tests` is empty or
      `weight` is not positive.
    """
    if not self.intersection_tests:
      return jnp.array(0.0, dtype=jnp.float32)
    loss_value = convex_hull_intersection_loss(
        vertices,
        self.intersection_tests,
        mask=mask,
        reduction=self.reduction,
    )
    return jnp.where(
        self.weight > 0.0,
        self.weight * loss_value,
        jnp.zeros_like(loss_value),
    )


def _compute_outward_convex_hull_triangles(
    group_vertices: jt.Float[np.ndarray, "V_group 3"],
    group_indices: jt.Int[np.ndarray, "V_group"],
) -> jt.Int[np.ndarray, "T 3"]:
  """Computes hull triangles with outward counter-clockwise winding."""
  hull = spatial.ConvexHull(group_vertices)
  simplices = np.asarray(hull.simplices, dtype=np.int32).copy()
  centroid = np.mean(group_vertices[np.unique(simplices)], axis=0)

  v0 = group_vertices[simplices[:, 0]]
  v1 = group_vertices[simplices[:, 1]]
  v2 = group_vertices[simplices[:, 2]]
  face_normals = np.cross(v1 - v0, v2 - v0)
  outward_dots = np.sum(face_normals * (v0 - centroid), axis=-1)

  inward_mask = outward_dots < 0.0
  simplices[inward_mask, 1], simplices[inward_mask, 2] = (
      simplices[inward_mask, 2].copy(),
      simplices[inward_mask, 1].copy(),
  )
  return group_indices[simplices]


def _furthest_point_sample(
    points: jt.Float[np.ndarray, "N 3"],
    count: int,
) -> jt.Int[np.ndarray, "K"]:
  """Subsamples `count` indices via deterministic furthest-point sampling."""
  num_points = points.shape[0]
  if count >= num_points:
    return np.arange(num_points, dtype=np.int32)
  if count <= 1:
    return np.array([0], dtype=np.int32)

  # Keep small groups on the dense path (at most 8 MiB of float64 distances).
  # Larger groups find the exact diameter in row blocks, then compute only the
  # distances needed by each greedy step. The diameter search remains O(N**2)
  # work, but no longer requires O(N**2) storage.
  all_pairs_dists = None
  float64_bytes = np.dtype(np.float64).itemsize
  dense_bytes = num_points * num_points * float64_bytes
  if dense_bytes <= _FPS_DENSE_DISTANCE_BUDGET_BYTES:
    all_pairs_dists = spatial.distance.cdist(points, points, metric="euclidean")
    flat_max_index = int(np.argmax(all_pairs_dists))
  else:
    # cdist promotes to float64; convert once rather than once per row block.
    points = np.asarray(points, dtype=np.float64)
    block_rows = max(1, min(
        _FPS_DISTANCE_BLOCK_ROWS,
        _FPS_DENSE_DISTANCE_BUDGET_BYTES // (num_points * float64_bytes),
    ))
    largest_distance = -np.inf
    flat_max_index = 0
    for start in range(0, num_points, block_rows):
      block_distances = spatial.distance.cdist(
          points[start : start + block_rows], points, metric="euclidean"
      )
      local_index = int(np.argmax(block_distances))
      maximum = block_distances.flat[local_index]
      # Strict comparison retains the first row-major maximum on ties, as in
      # np.argmax of the dense matrix. Its first NaN also wins, if present.
      if np.isnan(maximum) or maximum > largest_distance:
        largest_distance = maximum
        flat_max_index = start * num_points + local_index
      del block_distances
      if np.isnan(maximum):
        break

  first_index, second_index = divmod(flat_max_index, num_points)
  selected_indices: list[int] = [int(first_index), int(second_index)]
  if all_pairs_dists is not None:
    min_distances = np.minimum(
        all_pairs_dists[:, first_index], all_pairs_dists[:, second_index]
    )
  else:
    min_distances = spatial.distance.cdist(
        points[[first_index, second_index]], points, metric="euclidean"
    ).min(axis=0)

  while len(selected_indices) < count:
    next_index = int(np.argmax(min_distances))
    selected_indices.append(next_index)
    if all_pairs_dists is not None:
      next_distances = all_pairs_dists[:, next_index]
    else:
      next_distances = spatial.distance.cdist(
          points[next_index : next_index + 1], points, metric="euclidean"
      )[0]
    min_distances = np.minimum(min_distances, next_distances)

  return np.asarray(selected_indices, dtype=np.int32)
