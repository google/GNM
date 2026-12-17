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

"""Numerically stable, differentiable math and geometry operations."""

from etils import enp
from gnm.shape import gnm_common
import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np
from scipy.spatial import transform
import typeguard

_DEFAULT_EPSILON: float = 1e-7


@jt.jaxtyped(typechecker=typeguard.typechecked)
def get_epsilon(
    array: jt.Float[jt.ArrayLike, "..."],
    explicit_epsilon: float | None = None,
) -> float:
  """Returns hardware and dtype-agnostic epsilon if not explicitly provided.

  Args:
    array: Array-like object to inspect dtype.
    explicit_epsilon: Explicit epsilon override.

  Returns:
    Floating point machine epsilon or fallback.
  """
  if explicit_epsilon is not None:
    return float(explicit_epsilon)
  array_module = enp.lazy.get_xnp(array, strict=False)
  try:
    dtype = array_module.asarray(array).dtype
    return float(array_module.finfo(dtype).eps)
  except (ValueError, TypeError):
    return _DEFAULT_EPSILON


@jt.jaxtyped(typechecker=typeguard.typechecked)
def safe_div(
    numerator: jt.Float[jt.Array, "..."],
    denominator: jt.Float[jt.Array, "..."],
    *,
    epsilon: float | None = None,
) -> jt.Float[jt.Array, "..."]:
  """Computes NaN-safe elementwise division with finite gradients at zero.

  Args:
    numerator: Numerator floating-point array.
    denominator: Denominator floating-point array broadcastable with
      `numerator`.
    epsilon: Optional minimum denominator magnitude. Defaults to machine epsilon
      of `numerator.dtype`.

  Returns:
    Elementwise division `numerator / safe_denominator`.
  """
  eps = jnp.finfo(numerator.dtype).eps if epsilon is None else epsilon
  safe_denominator = jnp.where(
      jnp.abs(denominator) < eps,
      jnp.where(denominator < 0, -eps, eps),
      denominator,
  )
  return numerator / safe_denominator


@jt.jaxtyped(typechecker=typeguard.typechecked)
def safe_sqrt(
    input_array: jt.Float[jt.ArrayLike, "..."],
    epsilon: float | None = None,
) -> jt.Float[jt.Array, "..."] | jt.Float[np.ndarray, "..."]:
  """Numerically safe square root with finite gradients at zero.

  Args:
    input_array: Input array-like object.
    epsilon: Optional epsilon floor. If None, dynamically computes machine
      epsilon for input_array's dtype and backend.

  Returns:
    Square root of input_array with safe gradient propagation.
  """
  machine_epsilon = get_epsilon(input_array, epsilon)
  array_module = enp.lazy.get_xnp(input_array, strict=False)
  array = array_module.asarray(input_array)
  safe_array = array_module.maximum(array, machine_epsilon)
  return array_module.where(array > 0, array_module.sqrt(safe_array), 0.0)


@jt.jaxtyped(typechecker=typeguard.typechecked)
def safe_norm(
    input_array: jt.Float[jt.ArrayLike, "..."],
    axis: int = -1,
    keepdims: bool = False,
    epsilon: float | None = None,
) -> jt.Float[jt.Array, "..."] | jt.Float[np.ndarray, "..."]:
  """Numerically safe Euclidean norm with finite gradients at zero.

  Args:
    input_array: Input array-like object.
    axis: Axis along which the norm is computed.
    keepdims: Whether to retain reduced dimensions.
    epsilon: Optional epsilon floor. If None, dynamically computes machine
      epsilon for input_array's dtype and backend.

  Returns:
    Euclidean norm of input_array with safe gradient propagation.
  """
  machine_epsilon = get_epsilon(input_array, epsilon)
  array_module = enp.lazy.get_xnp(input_array, strict=False)
  array = array_module.asarray(input_array)
  sum_of_squares = array_module.sum(array * array, axis=axis, keepdims=keepdims)
  safe_sum_of_squares = array_module.maximum(sum_of_squares, machine_epsilon**2)
  return array_module.where(
      sum_of_squares > 0, array_module.sqrt(safe_sum_of_squares), 0.0
  )


@jt.jaxtyped(typechecker=typeguard.typechecked)
def safe_normalize(
    input_array: jt.Float[jt.ArrayLike, "..."],
    axis: int = -1,
    epsilon: float | None = None,
) -> jt.Float[jt.Array, "..."] | jt.Float[np.ndarray, "..."]:
  """Normalizes vectors along `axis` to unit length with zero-safe gradients.

  Vectors with zero norm produce all-zero output vectors with finite zero
  gradients.

  Args:
    input_array: Input array of vectors.
    axis: Axis along which normalization is applied. Defaults to -1.
    epsilon: Optional epsilon floor passed to `safe_norm`.

  Returns:
    Normalized unit vectors along `axis` (or zeros where input norm is zero).
  """
  array_module = enp.lazy.get_xnp(input_array, strict=False)
  array = array_module.asarray(input_array)
  norm = safe_norm(array, axis=axis, keepdims=True, epsilon=epsilon)
  safe_divisor = array_module.where(
      norm > 0, norm, array_module.ones_like(norm)
  )
  return array_module.where(
      norm > 0, array / safe_divisor, array_module.zeros_like(array)
  )


@jt.jaxtyped(typechecker=typeguard.typechecked)
def safe_angle_between_vectors(
    vector_a: jt.Float[jt.ArrayLike, "... 3"],
    vector_b: jt.Float[jt.ArrayLike, "... 3"],
    epsilon: float | None = None,
) -> tuple[jt.Float[jt.Array, "..."], jt.Float[jt.Array, "..."]]:
  """Computes angle in radians in [0, pi] and dot product between 3D vectors.

  Normalizes inputs via `safe_normalize` and evaluates
  `atan2(safe_norm(unit_a x unit_b), unit_a . unit_b)` for scale invariance,
  numerical stability, and finite gradients at collinear or zero vectors.

  Args:
    vector_a: First array of 3D vectors of shape `(..., 3)`.
    vector_b: Second array of 3D vectors of shape `(..., 3)`.
    epsilon: Optional epsilon floor passed to `safe_normalize` and `safe_norm`.

  Returns:
    Tuple `(angle, dot_product)` of shape `(...)` containing the angle in
    radians in `[0, pi]` and the raw dot product between `vector_a` and
    `vector_b`.
  """
  vec_a = jnp.asarray(vector_a)
  vec_b = jnp.asarray(vector_b)
  dot_product = jnp.sum(vec_a * vec_b, axis=-1)

  unit_a = jnp.asarray(safe_normalize(vec_a, axis=-1, epsilon=epsilon))
  unit_b = jnp.asarray(safe_normalize(vec_b, axis=-1, epsilon=epsilon))
  unit_cross = jnp.cross(unit_a, unit_b, axis=-1)
  unit_cross_norm = jnp.asarray(safe_norm(unit_cross, axis=-1, epsilon=epsilon))
  unit_dot = jnp.sum(unit_a * unit_b, axis=-1)

  sq_norm_value = jnp.square(unit_cross_norm) + jnp.square(unit_dot)
  is_zero = sq_norm_value <= 0.0
  safe_cross = jnp.where(
      is_zero, jnp.zeros_like(unit_cross_norm), unit_cross_norm
  )
  safe_dot = jnp.where(is_zero, jnp.ones_like(unit_dot), unit_dot)
  angle = jnp.arctan2(safe_cross, safe_dot)
  return jnp.where(is_zero, jnp.zeros_like(angle), angle), dot_product


@jt.jaxtyped(typechecker=typeguard.typechecked)
def compute_vertex_normals(
    vertices: jt.Float[jt.Array, "... V 3"],
    triangles: jt.Int[jt.Array, "T 3"],
) -> jt.Float[jt.Array, "... V 3"]:
  """Computes angle-weighted unit vertex normals for a batch of triangle meshes.

  Uses Mitsuba-aligned interior angle weights at each corner vertex to weight
  incident face normals. Isolated or degenerate zero-normal vertices fall back
  to [1.0, 0.0, 0.0] with finite gradients.

  Args:
    vertices: Array of vertex positions shaped `(..., V, 3)`.
    triangles: Array of triangle vertex indices shaped `(T, 3)`.

  Returns:
    Array of unit vertex normals shaped `(..., V, 3)`.
  """
  v0 = vertices[..., triangles[:, 0], :]
  v1 = vertices[..., triangles[:, 1], :]
  v2 = vertices[..., triangles[:, 2], :]

  edge_01 = v1 - v0
  edge_02 = v2 - v0
  edge_12 = v2 - v1

  unit_face_normals = jnp.asarray(
      safe_normalize(
          jnp.cross(edge_01, edge_02, axis=-1), axis=-1, epsilon=1e-12
      )
  )

  unit_01 = jnp.asarray(safe_normalize(edge_01, axis=-1, epsilon=1e-12))
  unit_02 = jnp.asarray(safe_normalize(edge_02, axis=-1, epsilon=1e-12))
  unit_12 = jnp.asarray(safe_normalize(edge_12, axis=-1, epsilon=1e-12))

  chord_0 = jnp.asarray(safe_norm(unit_01 - unit_02, axis=-1, epsilon=1e-12))
  angle_0 = 2.0 * jnp.arcsin(jnp.clip(0.5 * chord_0, 0.0, 1.0 - 1e-7))

  chord_1 = jnp.asarray(safe_norm(-unit_01 - unit_12, axis=-1, epsilon=1e-12))
  angle_1 = 2.0 * jnp.arcsin(jnp.clip(0.5 * chord_1, 0.0, 1.0 - 1e-7))

  chord_2 = jnp.asarray(
      safe_norm(-unit_02 - (-unit_12), axis=-1, epsilon=1e-12)
  )
  angle_2 = 2.0 * jnp.arcsin(jnp.clip(0.5 * chord_2, 0.0, 1.0 - 1e-7))

  corner_angles = (angle_0, angle_1, angle_2)
  vertex_normals = jnp.zeros_like(vertices)
  for corner_index in range(3):
    weighted_normal = (
        corner_angles[corner_index][..., jnp.newaxis] * unit_face_normals
    )
    vertex_normals = vertex_normals.at[..., triangles[:, corner_index], :].add(
        weighted_normal
    )

  norms = safe_norm(vertex_normals, axis=-1, keepdims=True, epsilon=1e-12)
  unit_normals = vertex_normals / jnp.maximum(norms, 1e-12)
  fallback = jnp.broadcast_to(
      jnp.array([1.0, 0.0, 0.0], dtype=vertices.dtype), vertices.shape
  )
  return jnp.where(norms <= 1e-12, fallback, unit_normals)


@jt.jaxtyped(typechecker=typeguard.typechecked)
def point_to_plane_distance(
    points: jt.Float[jt.Array, "... 3"],
    plane_points: jt.Float[jt.Array, "... 3"],
    plane_normals: jt.Float[jt.Array, "... 3"],
) -> jt.Float[jt.Array, "..."]:
  """Computes signed point-to-plane distances `(points - plane_points) .

  plane_normals`.

  Args:
    points: Query points shaped `(..., 3)`.
    plane_points: Reference points on the plane shaped `(..., 3)`.
    plane_normals: Plane normal vectors shaped `(..., 3)`.

  Returns:
    Signed distances shaped `(...)`.
  """
  return jnp.sum((points - plane_points) * plane_normals, axis=-1)


@jt.jaxtyped(typechecker=typeguard.typechecked)
def smooth_ramp(
    input_values: jt.Float[jt.ArrayLike, "..."],
    ramp_start: float,
    ramp_width: float,
) -> jt.Float[jt.Array, "..."]:
  """Cosine ramp from 0 to 1 over `[ramp_start, ramp_start + ramp_width]`.

  Args:
    input_values: Input values array.
    ramp_start: Value where the ramp begins rising from 0.
    ramp_width: Width over which the cosine transition from 0 to 1 occurs.

  Returns:
    Smooth ramp values in `[0, 1]`.
  """
  values_arr = jnp.asarray(input_values)
  relative_position = (values_arr - ramp_start) / ramp_width
  clipped_position = jnp.clip(relative_position, 0.0, 1.0)
  return 0.5 * (1.0 - jnp.cos(jnp.pi * clipped_position))


def transform_gnm_parameters[ArrayT: (np.ndarray, jax.Array)](
    *,
    root_rotation: jt.Float[ArrayT, "... 3"],
    translation: jt.Float[ArrayT, "... 3"],
    root_joint_bind_pose: jt.Float[ArrayT, "... 3"],
    transform_rotation: jt.Float[ArrayT, "... 3 3"],
    transform_translation: jt.Float[ArrayT, "... 3"],
) -> tuple[jt.Float[ArrayT, "... 3"], jt.Float[ArrayT, "... 3"]]:
  """Transforms GNM root rotation and translation by a rigid transform.

  Applies rigid transform `(transform_rotation, transform_translation)` around
  the bind-pose root joint pivot `root_joint_bind_pose`:
    R_root_new = transform_rotation @ axis_angle_to_rotation_matrix(
        root_rotation
    )
    root_rotation_new = rotation_matrix_to_axis_angles(R_root_new)
    translation_new = (
        transform_rotation @ (translation + root_joint_bind_pose)
        - root_joint_bind_pose
        + transform_translation
    )

  Args:
    root_rotation: Root joint axis-angle rotation vector. Shape: `(..., 3)`.
    translation: Root joint translation vector. Shape: `(..., 3)`.
    root_joint_bind_pose: Bind-pose position of the root joint. Shape: `(...,
      3)`.
    transform_rotation: Rigid transform 3x3 rotation matrix. Shape: `(..., 3,
      3)`.
    transform_translation: Rigid transform translation vector. Shape: `(...,
      3)`.

  Returns:
    Tuple of `(root_rotation_new, translation_new)` with shape `(..., 3)` each.
  """
  xnp = enp.get_np_module(root_rotation)
  root_rotation_matrix = gnm_common.axis_angle_to_rotation_matrix(root_rotation)
  rotated_root_matrix = xnp.matmul(transform_rotation, root_rotation_matrix)
  new_root_rotation = gnm_common.rotation_matrix_to_axis_angles(
      rotated_root_matrix
  )
  shifted_translation = translation + root_joint_bind_pose
  rotated_translation = xnp.einsum(
      "...ij,...j->...i", transform_rotation, shifted_translation
  )
  new_translation = (
      rotated_translation - root_joint_bind_pose + transform_translation
  )
  return new_root_rotation, new_translation


@jt.jaxtyped(typechecker=typeguard.typechecked)
def average_rotations_so3(
    rotations: jt.Float[np.ndarray, "N 3"],
    weights: jt.Float[np.ndarray, "N"] | None = None,
) -> jt.Float32[np.ndarray, "3"]:
  """Computes the chordal L2 mean on SO(3) for a set of axis-angle rotations.

  Args:
    rotations: Axis-angle rotation vectors of shape `(N, 3)`.
    weights: Optional non-negative per-rotation weights of shape `(N,)`.

  Returns:
    Mean axis-angle rotation vector of shape `(3,)` and dtype `float32`.

  Raises:
    ValueError: If `rotations` is empty (`N == 0`).
  """
  if rotations.shape[0] == 0:
    raise ValueError("Cannot average an empty set of rotations (N == 0).")
  weights_f64 = (
      None if weights is None else np.asarray(weights, dtype=np.float64)
  )
  mean_rotation = transform.Rotation.from_rotvec(
      np.asarray(rotations, dtype=np.float64)
  ).mean(weights=weights_f64)
  return np.asarray(mean_rotation.as_rotvec(), dtype=np.float32)
