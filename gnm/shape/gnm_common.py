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

"""Backend-agnostic core math functions of the GNM model using etils.enp."""

from collections.abc import Sequence
import math
from typing import Any, overload
from etils import enp
import jaxtyping as jt
import numpy as np
import numpy.typing as npt

_EPSILON = 1e-8


def take[ArrayT: Any](
    array: jt.Num[ArrayT, '...'],
    indices: jt.Int[ArrayT, '...'],
    axis: int = 0,
    xnp: Any = None,
) -> jt.Num[ArrayT, '...']:
  """Extracts elements from an array along a specified axis.

  This is a backend-agnostic wrapper around backend specific operations.
  Specifically, on PyTorch it uses index_select, while on other backends it uses
  the backend's take.

  Args:
    array: The source array to select values from.
    indices: 1D or multi-dimensional array of indices to extract.
    axis: The axis along which to select values.
    xnp: Optional array module (e.g. numpy, jax.numpy, torch) to use. If not
      provided, it is auto-detected from the array argument.

  Returns:
    The array with selected indices along the specified axis.
  """
  if xnp is None:
    xnp = enp.lazy.get_xnp(array)
  if enp.lazy.is_torch_xnp(xnp):
    axis = axis % array.ndim
    indices_shape = indices.shape
    if len(indices_shape) > 1:
      indices_flat = indices.reshape(-1)
      taken = xnp.index_select(array, axis, indices_flat)
      out_shape = array.shape[:axis] + indices_shape + array.shape[axis + 1 :]
      return taken.reshape(out_shape)
    else:
      return xnp.index_select(array, axis, indices)
  else:
    return xnp.take(array, indices, axis=axis)


def eye[ArrayT: Any](
    size: int,
    dtype: Any,
    reference_array: jt.Float[ArrayT, '...'],
    xnp: Any = None,
) -> jt.Float[ArrayT, 'size size']:
  """Creates a 2D identity matrix.

  Args:
    size: The number of rows (and columns) in the output matrix.
    dtype: The data type of the output matrix.
    reference_array: An array used to determine the device (e.g. for PyTorch).
    xnp: Optional array module (e.g. numpy, jax.numpy, torch) to use. If not
      provided, it is auto-detected from reference_array.

  Returns:
    A 2D identity matrix of shape (size, size).
  """
  if xnp is None:
    xnp = enp.lazy.get_xnp(reference_array)
  # tf.experimental.numpy requires a NumPy dtype and rejects tf.dtypes.DType.
  if hasattr(dtype, 'as_numpy_dtype'):
    dtype = dtype.as_numpy_dtype
  if enp.lazy.is_torch(reference_array):
    return xnp.eye(size, dtype=dtype, device=reference_array.device)
  else:
    return xnp.eye(size, dtype=dtype)


def reshape_with_batch_dims[ArrayT: Any](
    array: jt.Float[ArrayT, '...'],
    target_suffix: tuple[int, ...],
    reference_array: jt.Float[ArrayT, '...'],
    num_reference_non_batch_dims: int,
) -> jt.Float[ArrayT, '...']:
  """Reshapes an array by prepending the batch shape of a reference array.

  This function extracts the batch dimensions of `reference_array` (all but the
  last `num_reference_non_batch_dims` dimensions) and prepends them to the
  `target_suffix` shape. The input `array` is then reshaped to this combined
  shape.

  Args:
    array: The array to reshape.
    target_suffix: The shape suffix to append after the batch dimensions.
    reference_array: The array from which to extract the batch dimensions.
    num_reference_non_batch_dims: The number of trailing dimensions in
      `reference_array` that represent non-batch dimensions.

  Returns:
    The reshaped array with shape `(*batch_shape, *target_suffix)`.
  """
  xnp = enp.lazy.get_xnp(reference_array)
  shape = _graph_shape(reference_array)
  batch_shape = shape[:-num_reference_non_batch_dims]

  if enp.lazy.is_tf(reference_array):
    output_shape = enp.lazy.tf.concat(
        [batch_shape, list(target_suffix)], axis=0
    )
  else:
    output_shape = batch_shape + target_suffix
  return xnp.reshape(array, output_shape)


def zeros_with_batch_dims[ArrayT: Any](
    reference_array: jt.Float[ArrayT, '...'],
    num_reference_non_batch_dims: int,
    suffix_shape: tuple[int, ...],
    dtype: Any,
) -> jt.Float[ArrayT, '...']:
  """Creates a zeros array with the batch shape of a reference array.

  This function extracts the batch dimensions of `reference_array` (all but the
  last `num_reference_non_batch_dims` dimensions) and creates an array of zeros
  with the combined shape `(*batch_shape, *suffix_shape)`.

  Args:
    reference_array: The array from which to extract the batch dimensions.
    num_reference_non_batch_dims: The number of trailing dimensions in
      `reference_array` that represent non-batch dimensions.
    suffix_shape: The shape suffix of the output array.
    dtype: The data type of the output array.

  Returns:
    An array of zeros of shape `(*batch_shape, *suffix_shape)` on the same
    device as `reference_array`.
  """
  xnp = enp.lazy.get_xnp(reference_array)

  shape = _graph_shape(reference_array)
  batch_shape = shape[:-num_reference_non_batch_dims]
  # tf.experimental.numpy requires a NumPy dtype and rejects tf.dtypes.DType.
  if hasattr(dtype, 'as_numpy_dtype'):
    dtype = dtype.as_numpy_dtype
  array_kwargs = dict(dtype=dtype)

  if enp.lazy.is_tf_xnp(xnp):
    full_shape = enp.lazy.tf.concat([batch_shape, list(suffix_shape)], axis=0)
  else:
    full_shape = batch_shape + suffix_shape
  if enp.lazy.is_torch(reference_array):
    array_kwargs['device'] = reference_array.device
  return xnp.zeros(full_shape, **array_kwargs)


@overload
def to_numpy[ArrayT: Any, ScalarT: np.generic](
    array: jt.Shaped[ArrayT, '...'],
    dtype: type[ScalarT] | np.dtype[ScalarT],
) -> npt.NDArray[ScalarT]:
  ...


@overload
def to_numpy[ArrayT: Any](
    array: jt.Shaped[ArrayT, '...'],
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[Any]:
  ...


def to_numpy[ArrayT: Any](
    array: jt.Shaped[ArrayT, '...'],
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[Any]:
  """Converts a backend array into an owned NumPy array.

  For an input that is not a PyTorch tensor (a NumPy array, JAX array,
  TensorFlow tensor, or `tf.Variable`), this delegates directly to
  `np.array(array, dtype=dtype, copy=True)`. For a PyTorch tensor, the tensor
  is detached and moved to the CPU before copying into a new NumPy array,
  leaving the input tensor unchanged.

  Args:
    array: A NumPy array, JAX array, TensorFlow tensor or `tf.Variable`, or
      PyTorch tensor.
    dtype: Optional NumPy dtype for the returned array. When `None`, the dtype
      of `array` is preserved.

  Returns:
    A newly allocated NumPy array that owns its memory, with the values and
    shape of `array`, and dtype `dtype` when given or the dtype of `array`
    otherwise.

  Raises:
    TypeError: If `dtype` is not a valid NumPy dtype, or if `array` cannot be
      converted to a NumPy array (for example, a PyTorch tensor whose dtype has
      no NumPy equivalent, or an invalid input for `np.array`).
    ValueError: If `array` cannot be converted to the requested `dtype`.
    OverflowError: If values in `array` overflow the requested `dtype`.
    NotImplementedError: If `array` is a symbolic TensorFlow tensor that cannot
      be materialized to NumPy.
  """
  if enp.lazy.is_torch(array):
    array = array.detach().cpu().numpy()
  return np.array(array, dtype=dtype, copy=True)


def asarray_like[ArrayT: Any](
    values: npt.ArrayLike,
    reference_array: jt.Shaped[ArrayT, '...'],
    dtype: npt.DTypeLike | None = None,
) -> jt.Shaped[ArrayT, '...']:
  """Converts NumPy data to an array matching a reference array's backend.

  Reads only the backend, dtype, and (on PyTorch) device of `reference_array`,
  never its values, so `reference_array` may be a JAX tracer or a symbolic
  TensorFlow tensor.

  On NumPy, JAX, and TensorFlow, this delegates to
  `xnp.asarray(values, dtype=target_dtype)` where
  `xnp = enp.get_np_module(reference_array)`. On PyTorch, it allocates a new
  tensor on `reference_array.device` that shares no memory with `values` and
  does not require gradients.

  Args:
    values: NumPy data to convert: a NumPy array, a NumPy or Python scalar, or a
      sequence of numbers.
    reference_array: Array of any supported backend (NumPy, JAX, TensorFlow,
      `tf.Variable`, or PyTorch) providing the target backend, default dtype,
      and (on PyTorch) target device.
    dtype: Optional NumPy dtype for the returned array. When `None`, uses the
      dtype of `reference_array`.

  Returns:
    An array of `values` on the backend of `reference_array`, with dtype
    `dtype` when given or the dtype of `reference_array` otherwise. On PyTorch,
    the returned tensor is on `reference_array.device`, shares no memory with
    `values`, and has `requires_grad=False`.

  Raises:
    TypeError: If `reference_array` is not an array of a supported backend, if
      `dtype` is not a valid NumPy dtype, or if `values` cannot be converted by
      the target backend.
    KeyError: If `reference_array` is a PyTorch tensor and `dtype` is a NumPy
      dtype without a PyTorch mapping in `etils.enp`.
    ValueError: If `values` cannot be converted to the requested shape or
      `dtype`.
  """
  xnp = enp.get_np_module(reference_array)
  if enp.lazy.is_torch_xnp(xnp):
    torch_dtype = (
        reference_array.dtype
        if dtype is None
        else enp.lazy.as_torch_dtype(np.dtype(dtype))
    )
    if isinstance(
        values, (bool, int, float, np.bool_, np.integer, np.floating)
    ):
      scalar = values.item() if isinstance(values, np.generic) else values
      return xnp.full(
          (), scalar, dtype=torch_dtype, device=reference_array.device
      )
    if isinstance(values, np.ndarray) and any(
        stride < 0 for stride in values.strides
    ):
      values = values.copy()
    return xnp.tensor(
        values,
        dtype=torch_dtype,
        device=reference_array.device,
    )
  target_dtype = (
      enp.lazy.as_np_dtype(reference_array.dtype) if dtype is None else dtype
  )
  return xnp.asarray(values, dtype=target_dtype)


def axis_angle_to_rotation_matrix[ArrayT: Any](
    axis_angle: jt.Float[ArrayT, '... 3'],
    epsilon: float = _EPSILON,
) -> jt.Float[ArrayT, '... 3 3']:
  """Builds a 3x3 rotation matrix from an axis-angle vector.

  Uses Rodrigues' rotation formula:
    R = I + sin(theta) * K + (1 - cos(theta)) * K^2
  where K is the skew-symmetric cross-product matrix of the unit rotation axis.

  Args:
    axis_angle: The rotation vector where the direction represents the rotation
      axis and the magnitude represents the rotation angle in radians. Shape:
      `(..., 3)`.
    epsilon: A small value to avoid division by zero when the axis-angle vector
      has zero magnitude.

  Returns:
    A batch of 3x3 rotation matrices. Shape: `(..., 3, 3)`.
  """
  xnp = enp.get_np_module(axis_angle)

  norm_squared = xnp.sum(xnp.square(axis_angle), axis=-1, keepdims=True)
  angle = xnp.sqrt(
      xnp.maximum(norm_squared, asarray_like(epsilon, norm_squared))
  )
  axis = axis_angle / angle

  sin_angle, cos_angle = xnp.sin(angle), xnp.cos(angle)
  sin_angle, cos_angle = sin_angle[..., None], cos_angle[..., None]

  eye_matrix = eye(3, dtype=angle.dtype, reference_array=axis_angle, xnp=xnp)
  if enp.lazy.is_tf(axis_angle):
    matrix = enp.lazy.tf.broadcast_to(
        eye_matrix,
        enp.lazy.tf.concat(
            [enp.lazy.tf.shape(axis_angle)[:-1], [3, 3]], axis=0
        ),
    )
  else:
    matrix = xnp.broadcast_to(
        eye_matrix,
        (*axis_angle.shape[:-1], 3, 3),
    )

  skew_01 = -axis[..., 2]
  skew_02 = axis[..., 1]
  skew_10 = axis[..., 2]
  skew_12 = -axis[..., 0]
  skew_20 = -axis[..., 1]
  skew_21 = axis[..., 0]
  row0 = xnp.stack([xnp.zeros_like(skew_01), skew_01, skew_02], axis=-1)
  row1 = xnp.stack([skew_10, xnp.zeros_like(skew_12), skew_12], axis=-1)
  row2 = xnp.stack([skew_20, skew_21, xnp.zeros_like(skew_21)], axis=-1)
  skew_symmetric_axis_matrix = xnp.stack([row0, row1, row2], axis=-2)

  matrix = (
      matrix
      + sin_angle * skew_symmetric_axis_matrix
      + (1.0 - cos_angle)
      * xnp.matmul(skew_symmetric_axis_matrix, skew_symmetric_axis_matrix)
  )

  return matrix


def rotation_matrix_to_axis_angles[ArrayT: Any](
    rotation_matrix: jt.Float[ArrayT, '... 3 3'],
    epsilon: float = _EPSILON,
) -> jt.Float[ArrayT, '... 3']:
  """Converts a batch of 3x3 rotation matrices into axis-angle vectors.

  Uses a numerically stable conversion through quaternions to avoid
  singularities at angle 0 and angle pi.

  Args:
    rotation_matrix: A batch of 3x3 rotation matrices. Shape: `(..., 3, 3)`.
    epsilon: A small value to avoid division by zero.

  Returns:
    A batch of axis-angle vectors where direction represents the rotation axis
    and magnitude represents the rotation angle in radians. Shape: `(..., 3)`.
  """
  xnp = enp.get_np_module(rotation_matrix)
  eps = asarray_like(epsilon, rotation_matrix)

  m00 = rotation_matrix[..., 0, 0]
  m11 = rotation_matrix[..., 1, 1]
  m22 = rotation_matrix[..., 2, 2]

  # Case 1: trace > 0
  t1 = m00 + m11 + m22
  s1 = xnp.sqrt(xnp.maximum(t1 + 1.0, eps)) * 2.0
  w1 = 0.25 * s1
  x1 = (rotation_matrix[..., 2, 1] - rotation_matrix[..., 1, 2]) / s1
  y1 = (rotation_matrix[..., 0, 2] - rotation_matrix[..., 2, 0]) / s1
  z1 = (rotation_matrix[..., 1, 0] - rotation_matrix[..., 0, 1]) / s1

  # Case 2: m00 max
  s2 = xnp.sqrt(xnp.maximum(1.0 + m00 - m11 - m22, eps)) * 2.0
  w2 = (rotation_matrix[..., 2, 1] - rotation_matrix[..., 1, 2]) / s2
  x2 = 0.25 * s2
  y2 = (rotation_matrix[..., 0, 1] + rotation_matrix[..., 1, 0]) / s2
  z2 = (rotation_matrix[..., 0, 2] + rotation_matrix[..., 2, 0]) / s2

  # Case 3: m11 max
  s3 = xnp.sqrt(xnp.maximum(1.0 + m11 - m00 - m22, eps)) * 2.0
  w3 = (rotation_matrix[..., 0, 2] - rotation_matrix[..., 2, 0]) / s3
  x3 = (rotation_matrix[..., 0, 1] + rotation_matrix[..., 1, 0]) / s3
  y3 = 0.25 * s3
  z3 = (rotation_matrix[..., 1, 2] + rotation_matrix[..., 2, 1]) / s3

  # Case 4: m22 max
  s4 = xnp.sqrt(xnp.maximum(1.0 + m22 - m00 - m11, eps)) * 2.0
  w4 = (rotation_matrix[..., 1, 0] - rotation_matrix[..., 0, 1]) / s4
  x4 = (rotation_matrix[..., 0, 2] + rotation_matrix[..., 2, 0]) / s4
  y4 = (rotation_matrix[..., 1, 2] + rotation_matrix[..., 2, 1]) / s4
  z4 = 0.25 * s4

  cond1 = t1 > 0
  cond2 = (m00 > m11) & (m00 > m22)
  cond3 = m11 > m22

  w = xnp.where(cond1, w1, xnp.where(cond2, w2, xnp.where(cond3, w3, w4)))
  x = xnp.where(cond1, x1, xnp.where(cond2, x2, xnp.where(cond3, x3, x4)))
  y = xnp.where(cond1, y1, xnp.where(cond2, y2, xnp.where(cond3, y3, y4)))
  z = xnp.where(cond1, z1, xnp.where(cond2, z2, xnp.where(cond3, z3, z4)))

  q_xyz = xnp.stack([x, y, z], axis=-1)
  w = w[..., None]

  # Enforce w >= 0 so that angle is in [0, pi], matching standard convention.
  should_flip = w < 0.0
  w = xnp.where(should_flip, -w, w)
  q_xyz = xnp.where(should_flip, -q_xyz, q_xyz)

  zero = asarray_like(0.0, rotation_matrix)
  d = xnp.sqrt(
      xnp.maximum(xnp.sum(xnp.square(q_xyz), axis=-1, keepdims=True), zero)
  )
  alpha = xnp.arctan2(d, w)

  safe_d = xnp.where(d > 0.0, d, 1.0)
  scale = xnp.where(d > 0.0, alpha / safe_d, 1.0)

  return 2.0 * scale * q_xyz


def joint_transforms_world_from_rotation_matrices[ArrayT: Any](
    joints: jt.Float[ArrayT, '... J 3'],
    rotation_matrices: jt.Float[ArrayT, '... J 3 3'],
    translation: jt.Float[ArrayT, '... 3'],
    joint_parent_indices: Sequence[int],
) -> jt.Float[ArrayT, '... J 4 4']:
  """Computes world-space joint transforms from rotation matrices.

  This function traverses the joint hierarchy and applies forward kinematics
  to compute the global/world space transforms of each joint, combining
  joint rotation matrices and joint translations.

  Args:
    joints: The bind-pose joints positions. Shape: `(..., J, 3)`.
    rotation_matrices: The joint rotation matrices. Shape: `(..., J, 3, 3)`.
    translation: The translation vector for the root joint. Shape: `(..., 3)`.
    joint_parent_indices: A sequence of parent indices for each joint. The root
      joint must have itself or a sentinel as parent (usually index 0 has parent
      0).

  Returns:
    A batch of 4x4 transformation matrices in world space for each joint.
    Shape: `(..., J, 4, 4)`.
  """
  xnp = enp.get_np_module(joints)
  num_joints = len(joint_parent_indices)

  # Gather the parent's joints position for each joint.
  # Under JAX/TF/NumPy, we can index with parents.
  # But we must exclude the root (index 0 has parent 0, but is not used).
  parent_indices_except_root = asarray_like(
      joint_parent_indices[1:], joints, dtype=np.int32
  )
  joint_parents = take(joints, parent_indices_except_root, axis=-2, xnp=xnp)

  # Construct local translations.
  root_translation = joints[..., 0, :] + translation
  non_root_translations = joints[..., 1:, :] - joint_parents
  local_translations = xnp.concatenate(
      [root_translation[..., None, :], non_root_translations], axis=-2
  )

  # Combine rotation and translation.
  # local_transforms: (..., J, 3, 4)
  local_transforms_3x4 = xnp.concatenate(
      [rotation_matrices, local_translations[..., None]], axis=-1
  )

  # Append [0, 0, 0, 1] row.
  bottom_row = zeros_with_batch_dims(
      joints, 2, (num_joints, 1, 4), dtype=joints.dtype
  )
  # Set the last element to 1.0.
  bottom_row = bottom_row + asarray_like([0.0, 0.0, 0.0, 1.0], joints)

  local_transforms = xnp.concatenate(
      [local_transforms_3x4, bottom_row], axis=-2
  )

  # Compute forward kinematics.
  # We cannot loop with direct array assignment in TF/JAX graph mode.
  # We must stack them sequentially.
  # FK: T_world[i] = T_world[parent[i]] @ T_local[i]
  # Since skeleton is a tree, we can build the list of transforms sequentially.
  world_transforms_list = [local_transforms[..., 0, :, :]]
  for joint_index in range(1, num_joints):
    parent_transform = world_transforms_list[joint_parent_indices[joint_index]]
    current_transform = (
        parent_transform @ local_transforms[..., joint_index, :, :]
    )
    world_transforms_list.append(current_transform)

  return xnp.stack(world_transforms_list, axis=-3)


def joint_transforms_world[ArrayT: Any](
    joints: jt.Float[ArrayT, '... J 3'],
    rotations: jt.Float[ArrayT, '... J 3'],
    translation: jt.Float[ArrayT, '... 3'],
    joint_parent_indices: Sequence[int],
) -> jt.Float[ArrayT, '... J 4 4']:
  """Computes the world-space transformation matrices for each joint.

  This function traverses the joint hierarchy and applies forward kinematics
  to compute the global/world space transforms of each joint, combining
  joint rotations and joint translations.

  Args:
    joints: The bind-pose joints positions. Shape: `(..., J, 3)`.
    rotations: The joint rotations as axis-angle vectors. Shape: `(..., J, 3)`.
    translation: The translation vector for the root joint. Shape: `(..., 3)`.
    joint_parent_indices: A sequence of parent indices for each joint. The root
      joint must have itself or a sentinel as parent (usually index 0 has parent
      0).

  Returns:
    A batch of 4x4 transformation matrices in world space for each joint.
    Shape: `(..., J, 4, 4)`.
  """
  rotation_matrices = axis_angle_to_rotation_matrix(rotations)
  return joint_transforms_world_from_rotation_matrices(
      joints=joints,
      rotation_matrices=rotation_matrices,
      translation=translation,
      joint_parent_indices=joint_parent_indices,
  )


def apply_linear_blend_skinning_with_transforms[ArrayT: Any](
    local_vertices: jt.Float[ArrayT, '... V 3'],
    joint_positions: jt.Float[ArrayT, '... J 3'],
    joint_transforms_world_local: jt.Float[ArrayT, '... J 4 4'],
    skinning_weights: jt.Float[ArrayT, 'J V'],
    xnp: enp.NpModule | None = None,
) -> jt.Float[ArrayT, '... V 3']:
  """Applies Linear Blend Skinning using precomputed world joint transforms.

  Args:
    local_vertices: The vertex positions in local character space, with shape
      `(..., V, 3)`.
    joint_positions: The joint positions in bind pose, with shape `(..., J, 3)`.
    joint_transforms_world_local: The local-to-world 4x4 transformation matrices
      of each joint after posing, with shape `(..., J, 4, 4)`.
    skinning_weights: Skinning weights defining joint influence per vertex, with
      shape `(J, V)`.
    xnp: Optional array module (e.g. `numpy`, `jax.numpy`, `torch`) to use. If
      None, it is inferred from `local_vertices`.

  Returns:
    The posed skinned vertices in world space, with shape `(..., V, 3)`.
  """
  if xnp is None:
    xnp = enp.get_np_module(local_vertices)

  r_world = joint_transforms_world_local[..., :3, :3]
  t_world = joint_transforms_world_local[..., :3, 3]

  deltas = (r_world @ joint_positions[..., :, None])[..., 0]
  t_bind_to_world = t_world - deltas

  per_vertex_r = xnp.einsum(
      'jv,...jmn->...vmn', skinning_weights, r_world, **_einsum_kwargs(xnp)
  )
  per_vertex_t = xnp.einsum(
      'jv,...jm->...vm',
      skinning_weights,
      t_bind_to_world,
      **_einsum_kwargs(xnp),
  )

  vertices_skinned = (per_vertex_r @ local_vertices[..., :, None])[
      ..., 0
  ] + per_vertex_t

  return vertices_skinned


def linear_blend_skinning_from_rotation_matrices[ArrayT: Any](
    local_vertices: jt.Float[ArrayT, '... V 3'],
    joint_positions: jt.Float[ArrayT, '... J 3'],
    rotation_matrices: jt.Float[ArrayT, '... J 3 3'],
    translation: jt.Float[ArrayT, '... 3'],
    skinning_weights: jt.Float[ArrayT, 'J V'],
    joint_parent_indices: Sequence[int],
) -> jt.Float[ArrayT, '... V 3']:
  """Poses GNM vertices using Linear Blend Skinning from rotation matrices.

  Linear Blend Skinning computes posed vertex positions by taking a weighted
  sum of the transformations applied to each joint, where the weights are
  defined per vertex and per joint.

  Args:
    local_vertices: The vertex positions in the local character space, with
      shape `(..., V, 3)`.
    joint_positions: The joint positions in bind pose, with shape `(..., J, 3)`.
    rotation_matrices: Joint rotation matrices, with shape `(..., J, 3, 3)`.
    translation: Translation vector for the root joint, with shape: `(..., 3)`.
    skinning_weights: Skinning weights defining joint influence per vertex with
      shape `(J, V)`.
    joint_parent_indices: Sequence of parent indices for each joint.

  Returns:
    The posed skinned vertices with shape `(..., V, 3)`.
  """
  xnp = enp.get_np_module(local_vertices)

  # The local-to-world transforms of each joint, after posing, (..., J, 4, 4).
  joint_transforms_world_local = joint_transforms_world_from_rotation_matrices(
      joint_positions, rotation_matrices, translation, joint_parent_indices
  )

  return apply_linear_blend_skinning_with_transforms(
      local_vertices=local_vertices,
      joint_positions=joint_positions,
      joint_transforms_world_local=joint_transforms_world_local,
      skinning_weights=skinning_weights,
      xnp=xnp,
  )


def linear_blend_skinning[ArrayT: Any](
    local_vertices: jt.Float[ArrayT, '... V 3'],
    joint_positions: jt.Float[ArrayT, '... J 3'],
    rotations: jt.Float[ArrayT, '... J 3'],
    translation: jt.Float[ArrayT, '... 3'],
    skinning_weights: jt.Float[ArrayT, 'J V'],
    joint_parent_indices: Sequence[int],
) -> jt.Float[ArrayT, '... V 3']:
  """Poses the GNM vertices using Linear Blend Skinning (LBS).

  Linear Blend Skinning computes posed vertex positions by taking a weighted
  sum of the transformations applied to each joint, where the weights are
  defined per vertex and per joint.

  Args:
    local_vertices: The vertex positions in the local character space, with
      shape `(..., V, 3)`.
    joint_positions: The joint positions in bind pose, with shape `(..., J, 3)`.
    rotations: Joint rotations as axis-angle vectors, with shape `(..., J, 3)`.
    translation: Translation vector for the root joint, with shape: `(..., 3)`.
    skinning_weights: Skinning weights defining joint influence per vertex with
      shape `(J, V)`.
    joint_parent_indices: Sequence of parent indices for each joint.

  Returns:
    The posed skinned vertices with shape `(..., V, 3)`.
  """
  rotation_matrices = axis_angle_to_rotation_matrix(rotations)
  return linear_blend_skinning_from_rotation_matrices(
      local_vertices=local_vertices,
      joint_positions=joint_positions,
      rotation_matrices=rotation_matrices,
      translation=translation,
      skinning_weights=skinning_weights,
      joint_parent_indices=joint_parent_indices,
  )


def vertex_positions_bind_pose[ArrayT: Any](
    identity: jt.Float[ArrayT, '... I'] | None,
    expression: jt.Float[ArrayT, '... E'] | None,
    template_vertex_positions: jt.Float[ArrayT, 'V 3'],
    vertex_identity_basis: jt.Float[ArrayT, 'I V 3'],
    expression_basis: jt.Float[ArrayT, 'E V 3'],
) -> jt.Float[ArrayT, '... V 3']:
  """Computes vertices in the bind pose, with identity and expression applied.

  This function computes the neutral shape of the model by applying the identity
  (shape) blendshapes and expression (expression) blendshapes to the template
  vertices.

  Args:
    identity: The identity parameter vector. Shape: `(..., I)`.
    expression: The expression parameter vector. Shape: `(..., E)`.
    template_vertex_positions: The base template vertices. Shape: `(V, 3)`.
    vertex_identity_basis: The identity displacement basis. Shape: `(I, V, 3)`.
    expression_basis: The expression displacement basis. Shape: `(E, V, 3)`.

  Returns:
    The template vertices with shape and expression offsets applied. Shape:
    `(..., V, 3)`.
  """
  reference_array = (
      identity
      if identity is not None
      else (expression if expression is not None else template_vertex_positions)
  )
  xnp = enp.get_np_module(reference_array)

  # Apply linear identity and expression bases.
  identity_deltas = 0.0
  if identity is not None:
    identity_deltas = _apply_linear_basis(identity, vertex_identity_basis, xnp)

  expression_deltas = 0.0
  if expression is not None:
    expression_deltas = _apply_linear_basis(expression, expression_basis, xnp)

  return template_vertex_positions + identity_deltas + expression_deltas


def joint_positions_bind_pose[ArrayT: Any](
    identity: jt.Float[ArrayT, '... I'] | None,
    template_joint_positions: jt.Float[ArrayT, 'J 3'],
    joint_identity_basis: jt.Float[ArrayT, 'I J 3'],
) -> jt.Float[ArrayT, '... J 3']:
  """Joint positions in the bind pose, with identity basis applied.

  Computes joint locations in the bind pose by applying the identity shape
  regressor basis to the base template joint positions.

  Args:
    identity: The identity parameter vector. Shape: `(..., I)`.
    template_joint_positions: Base template joint positions. Shape: `(J, 3)`.
    joint_identity_basis: Identity regressor basis for joints. Shape: `(I, J,
      3)`.

  Returns:
    The template joints with shape offsets applied. Shape: `(..., J, 3)`.
  """
  reference_array = (
      identity if identity is not None else template_joint_positions
  )
  xnp = enp.get_np_module(reference_array)
  deltas = 0.0
  if identity is not None:
    deltas = _apply_linear_basis(identity, joint_identity_basis, xnp)

  return template_joint_positions + deltas


def compute_pose_correctives_from_rotation_matrices[ArrayT: Any](
    rotation_matrices: jt.Float[ArrayT, '... J 3 3'] | None,
    pose_correctives_regressor: jt.Float[ArrayT, 'F F2'] | None,
    template_vertex_positions: jt.Float[ArrayT, 'V 3'],
    num_joints: int,
    num_vertices: int,
) -> jt.Float[ArrayT, '... V 3']:
  """Applies pose-dependent corrective vertex offsets from rotation matrices.

  Pose correctives modify the mesh vertices based on joint rotation matrices to
  fix skinning artifacts (e.g. at elbows, knees).

  Args:
    rotation_matrices: Joint rotation matrices, with shape `(..., J, 3, 3)`.
    pose_correctives_regressor: The regressor mapping pose features to vertex
      offsets, with shape `(F, F2)`.
    template_vertex_positions: The base template vertices, used as reference for
      device and shape, with shape: `(V, 3)`.
    num_joints: The total number of joints.
    num_vertices: The total number of vertices.

  Returns:
    The corrective vertex offsets. Shape: `(..., V, 3)`.
  """
  if pose_correctives_regressor is None or rotation_matrices is None:
    reference_array = (
        rotation_matrices
        if rotation_matrices is not None
        else template_vertex_positions
    )
    return zeros_with_batch_dims(
        reference_array,
        3 if rotation_matrices is not None else 2,
        (num_vertices, 3),
        dtype=reference_array.dtype,
    )

  xnp = enp.get_np_module(rotation_matrices)
  eye_matrix = eye(
      3,
      dtype=rotation_matrices.dtype,
      reference_array=rotation_matrices,
      xnp=xnp,
  )
  pose_features = rotation_matrices - eye_matrix

  pose_features = reshape_with_batch_dims(
      pose_features, (num_joints * 9,), rotation_matrices, 3
  )

  pose_deltas = xnp.einsum(
      '...f,fv->...v',
      pose_features,
      pose_correctives_regressor,
      **_einsum_kwargs(xnp),
  )
  return reshape_with_batch_dims(
      pose_deltas, (num_vertices, 3), rotation_matrices, 3
  )


def compute_pose_correctives[ArrayT: Any](
    rotations: jt.Float[ArrayT, '... J 3'] | None,
    pose_correctives_regressor: jt.Float[ArrayT, 'F F2'] | None,
    template_vertex_positions: jt.Float[ArrayT, 'V 3'],
    num_joints: int,
    num_vertices: int,
) -> jt.Float[ArrayT, '... V 3']:
  """Applies pose-dependent corrective shape offsets to vertices.

  Pose correctives modify the mesh vertices based on joint rotation angles to
  fix skinning artifacts (e.g. at elbows, knees).

  Args:
    rotations: Joint rotations as axis-angle vectors, with shape `(..., J, 3)`.
    pose_correctives_regressor: The regressor mapping pose features to vertex
      offsets, with shape `(F, F2)`.
    template_vertex_positions: The base template vertices, used as reference for
      device and shape, with shape: `(V, 3)`.
    num_joints: The total number of joints.
    num_vertices: The total number of vertices.

  Returns:
    The corrective vertex offsets. Shape: `(..., V, 3)`.
  """
  if pose_correctives_regressor is None:
    reference_array = (
        rotations if rotations is not None else template_vertex_positions
    )
    return zeros_with_batch_dims(
        reference_array, 2, (num_vertices, 3), dtype=reference_array.dtype
    )
  rotation_matrices = (
      axis_angle_to_rotation_matrix(rotations)
      if rotations is not None
      else None
  )
  return compute_pose_correctives_from_rotation_matrices(
      rotation_matrices=rotation_matrices,
      pose_correctives_regressor=pose_correctives_regressor,
      template_vertex_positions=template_vertex_positions,
      num_joints=num_joints,
      num_vertices=num_vertices,
  )


def _graph_shape[ArrayT: Any](
    array: jt.Float[ArrayT, '...'],
) -> tuple[int, ...]:
  """Returns the shape of an array, supporting graph-mode arrays."""
  if enp.lazy.is_tf(array):
    return enp.lazy.tf.shape(array)
  else:
    return array.shape


def _einsum_kwargs(xnp: enp.NpModule) -> dict[str, Any]:
  """Returns optimization kwargs for einsum if running with NumPy."""
  if enp.lazy.is_np_xnp(xnp):
    return dict(optimize=True)
  return dict()


def _is_constant_batch[ArrayT: Any](
    array: jt.Float[ArrayT, '...'], xnp: enp.NpModule
) -> bool:
  """Checks if array is constant across its batch dimension(s)."""
  batch_size = int(math.prod(array.shape[:-1]))
  if batch_size <= 1:
    return True

  has_zero_strides = all(stride == 0 for stride in array.strides[:-1])
  if has_zero_strides:
    return True

  flattened_batch = array.reshape(batch_size, array.shape[-1])
  first_frame = flattened_batch[0]
  last_frame = flattened_batch[-1]
  if not xnp.array_equal(first_frame, last_frame):
    return False
  return bool(xnp.all(flattened_batch == first_frame))


def _apply_linear_basis[ArrayT: Any](
    params: jt.Float[ArrayT, '... I'],
    basis: jt.Float[ArrayT, 'I ...'],
    xnp: enp.NpModule,
) -> jt.Float[ArrayT, '...']:
  """Applies a linear basis, optimizing constant batches via broadcasting."""
  batch_dims = params.shape[:-1]

  has_batch = batch_dims and (0 not in params.shape)
  if (
      has_batch
      and enp.lazy.is_np(params)
      and enp.lazy.is_np_xnp(xnp)
      and _is_constant_batch(params, xnp)
  ):
    single_param = params.reshape(-1, params.shape[-1])[0]
    deltas = xnp.einsum('i,ijk->jk', single_param, basis, **_einsum_kwargs(xnp))
    return xnp.broadcast_to(deltas, (*batch_dims, *deltas.shape))

  return xnp.einsum('...i,ijk->...jk', params, basis, **_einsum_kwargs(xnp))
