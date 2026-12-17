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

"""Differentiable camera model with parameters and pinhole projection."""

from collections.abc import Sequence
from typing import Self, TypeAlias

from gnm.prediction.fitter import math as fitting_math
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import pytree
from gnm.shape import gnm_common
import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np
import typeguard

ImageSizeArrayLike: TypeAlias = (
    jt.Float[jt.ArrayLike, "... 2"]
    | jt.Int[jt.ArrayLike, "... 2"]
    | Sequence[int]
    | Sequence[float]
)


@pytree.pytree_dataclass
class Camera(parameter_container.ParameterContainer):
  """Differentiable pinhole camera model.

  Encapsulates camera extrinsic and intrinsic `Parameter` leaves in a
  `ParameterContainer` PyTree, computing perspective projection and ray geometry
  natively in JAX.

  Attributes:
    rotation: World-to-camera Rodrigues axis-angle parameter of shape (..., 3).
    position: Camera center position parameter in world space of shape (..., 3).
    focal_length: Focal length [fx, fy] parameter in pixel units of shape (...,
      2).
    principal_point: Principal point [cx, cy] parameter in pixel units of shape
      (..., 2).
    image_size: Image dimensions [width, height] parameter of shape (..., 2).
    skew: Optional skew coefficient parameter in pixel units of shape (...).
    silence_nans: Static flag controlling whether safe division avoids NaNs
      during projection when points are near or behind the camera plane.
  """

  rotation: parameter_container.Parameter
  position: parameter_container.Parameter
  focal_length: parameter_container.Parameter
  principal_point: parameter_container.Parameter
  image_size: parameter_container.Parameter
  skew: parameter_container.Parameter | None = None
  silence_nans: bool = pytree.field(default=True, pytree_node=False)

  def __post_init__(self) -> None:
    """Validates trailing dimensions, person-invariance, and batch shapes."""
    expected_dims = (
        ("rotation", 3),
        ("position", 3),
        ("focal_length", 2),
        ("principal_point", 2),
        ("image_size", 2),
    )
    for field_name, expected_dim in expected_dims:
      param = getattr(self, field_name)
      if isinstance(param.value, bool) or not isinstance(
          param.value, (np.ndarray, jax.Array)
      ):
        continue
      _validate_trailing_dim(param.value, expected_dim, field_name)
      if field_name in ("rotation", "position"):
        parameter_container.validate_axis_invariance(
            param.sharing, axis=0, name=f"camera.{field_name}"
        )

    _get_camera_batch_shape(self)

  @property
  def orientation(self) -> jt.Float[jt.Array, "... 3 3"]:
    """Returns the 3x3 rotation matrix for world-to-camera transformation."""
    return gnm_common.axis_angle_to_rotation_matrix(self.rotation.value)

  @property
  def shape(self) -> tuple[int, ...]:
    """Returns the broadcasted leading batch shape across camera parameters."""
    return _get_camera_batch_shape(self)

  @property
  def world_to_camera_matrix(self) -> jt.Float[jt.Array, "... 4 4"]:
    """Returns the 4x4 OpenCV world-to-camera transformation matrix."""
    common_batch_shape = _get_camera_batch_shape(self)
    align = _needs_canonical_alignment(self)
    rotation_value = _aligned_param_value(self.rotation, align)
    position_value = _aligned_param_value(self.position, align)
    orientation = jnp.broadcast_to(
        gnm_common.axis_angle_to_rotation_matrix(rotation_value),
        (*common_batch_shape, 3, 3),
    )
    position = jnp.broadcast_to(position_value, (*common_batch_shape, 3))
    translation = -jnp.einsum("...ij,...j->...i", orientation, position)

    top_3x4 = jnp.concatenate(
        [orientation, translation[..., jnp.newaxis]], axis=-1
    )
    bottom_row = jnp.broadcast_to(
        jnp.array([0.0, 0.0, 0.0, 1.0], dtype=jnp.float32),
        (*common_batch_shape, 1, 4),
    )
    return jnp.concatenate([top_3x4, bottom_row], axis=-2)

  @property
  def intrinsic_matrix(self) -> jt.Float[jt.Array, "... 3 3"]:
    """Returns the 3x3 OpenCV camera intrinsic matrix."""
    common_batch_shape = _get_camera_batch_shape(self)
    align = _needs_canonical_alignment(self)
    focal_length_value = _aligned_param_value(self.focal_length, align)
    principal_point_value = _aligned_param_value(self.principal_point, align)
    focal_x = jnp.broadcast_to(focal_length_value[..., 0], common_batch_shape)
    focal_y = jnp.broadcast_to(focal_length_value[..., 1], common_batch_shape)
    cx = jnp.broadcast_to(principal_point_value[..., 0], common_batch_shape)
    cy = jnp.broadcast_to(principal_point_value[..., 1], common_batch_shape)
    if self.skew is not None:
      skew_value = _aligned_param_value(self.skew, align)
      skew_val = jnp.broadcast_to(
          skew_value.astype(jnp.float32), common_batch_shape
      )
    else:
      skew_val = jnp.zeros(common_batch_shape, dtype=jnp.float32)

    zeros = jnp.zeros(common_batch_shape, dtype=jnp.float32)
    ones = jnp.ones(common_batch_shape, dtype=jnp.float32)

    row_0 = jnp.stack([focal_x, skew_val, cx], axis=-1)
    row_1 = jnp.stack([zeros, focal_y, cy], axis=-1)
    row_2 = jnp.stack([zeros, zeros, ones], axis=-1)
    return jnp.stack([row_0, row_1, row_2], axis=-2)

  def validate(self) -> None:
    """Validates camera parameter shapes, sharing, and person-invariance."""
    expected_dims = (
        ("rotation", 3),
        ("position", 3),
        ("focal_length", 2),
        ("principal_point", 2),
        ("image_size", 2),
    )
    for field_name, expected_dim in expected_dims:
      param = getattr(self, field_name)
      if isinstance(param.value, bool) or not isinstance(
          param.value, (np.ndarray, jax.Array)
      ):
        continue
      _validate_trailing_dim(param.value, expected_dim, field_name)
      if field_name in ("rotation", "position"):
        parameter_container.validate_axis_invariance(
            param.sharing, axis=0, name=f"camera.{field_name}"
        )
      param.validate()

    if (
        self.skew is not None
        and not isinstance(self.skew.value, bool)
        and isinstance(self.skew.value, (np.ndarray, jax.Array))
    ):
      if self.skew.semantic_rank != 0:
        raise ValueError(
            "camera.skew must have semantic_rank 0, got"
            f" {self.skew.semantic_rank}."
        )
      self.skew.validate()

    _get_camera_batch_shape(self)

  @classmethod
  def create(
      cls,
      *,
      image_size: ImageSizeArrayLike,
      rotation: jt.Float[jt.ArrayLike, "... 3"] | None = None,
      orientation: jt.Float[jt.ArrayLike, "... 3 3"] | None = None,
      position: jt.Float[jt.ArrayLike, "... 3"] | None = None,
      focal_length: (
          jt.Float[jt.ArrayLike, "... 2"]
          | jt.Float[jt.ArrayLike, "... 1"]
          | jt.Float[jt.ArrayLike, ""]
          | float
          | tuple[float, float]
          | None
      ) = None,
      principal_point: (
          jt.Float[jt.ArrayLike, "... 2"] | tuple[float, float] | None
      ) = None,
      skew: jt.Float[jt.ArrayLike, "..."] | float | None = None,
      optimize_rotation: bool = False,
      optimize_position: bool = False,
      optimize_focal_length: bool = False,
      optimize_principal_point: bool = False,
      optimize_skew: bool = False,
      sharing: parameter_container.ParameterSharing = (
          parameter_container.ParameterSharing.GLOBAL
      ),
      intrinsics_sharing: parameter_container.ParameterSharing | None = None,
      silence_nans: bool = True,
  ) -> Self:
    """Factory method creating a Camera with wrapped Parameter leaves."""
    parameter_container.validate_axis_invariance(
        sharing, axis=0, name="camera.extrinsics"
    )
    resolved_intrinsics_sharing = (
        intrinsics_sharing if intrinsics_sharing is not None else sharing
    )

    image_dimensions = jnp.asarray(image_size, dtype=jnp.float32)
    if rotation is not None and orientation is not None:
      raise ValueError(
          "Specify at most one of 'rotation' or 'orientation', not both."
      )
    if rotation is not None:
      rotation_array = jnp.asarray(rotation, dtype=jnp.float32)
    elif orientation is not None:
      rotation_array = gnm_common.rotation_matrix_to_axis_angles(
          jnp.asarray(orientation, dtype=jnp.float32)
      )
    else:
      rotation_array = jnp.zeros((3,), dtype=jnp.float32)

    if position is None:
      position_array = jnp.zeros((3,), dtype=jnp.float32)
    else:
      position_array = jnp.asarray(position, dtype=jnp.float32)

    if principal_point is None:
      principal_point_array = image_dimensions / 2.0
    else:
      principal_point_array = jnp.asarray(principal_point, dtype=jnp.float32)

    if focal_length is None:
      focal_x = image_dimensions[..., 0]
      if focal_x.ndim == 0:
        focal_array = jnp.broadcast_to(focal_x, (2,))
      else:
        focal_array = jnp.repeat(focal_x[..., jnp.newaxis], 2, axis=-1)
    elif isinstance(focal_length, (int, float)):
      focal_array = jnp.array([focal_length, focal_length], dtype=jnp.float32)
    else:
      focal_array = jnp.asarray(focal_length, dtype=jnp.float32)
      if focal_array.ndim == 0:
        focal_array = jnp.broadcast_to(focal_array, (2,))
      elif focal_array.shape[-1] == 1:
        focal_array = jnp.repeat(focal_array, 2, axis=-1)

    rotation_param = parameter_container.Parameter.create(
        rotation_array,
        optimize=optimize_rotation,
        sharing=sharing,
        semantic_rank=1,
    )
    position_param = parameter_container.Parameter.create(
        position_array,
        optimize=optimize_position,
        sharing=sharing,
        semantic_rank=1,
    )
    focal_length_param = parameter_container.Parameter.create(
        focal_array,
        optimize=optimize_focal_length,
        sharing=resolved_intrinsics_sharing,
        semantic_rank=1,
    )
    principal_point_param = parameter_container.Parameter.create(
        principal_point_array,
        optimize=optimize_principal_point,
        sharing=resolved_intrinsics_sharing,
        semantic_rank=1,
    )
    image_size_param = parameter_container.Parameter.create(
        image_dimensions,
        optimize=False,
        sharing=resolved_intrinsics_sharing,
        semantic_rank=1,
    )

    skew_param: parameter_container.Parameter | None = None
    if skew is not None:
      skew_param = parameter_container.Parameter.create(
          skew,
          optimize=optimize_skew,
          sharing=resolved_intrinsics_sharing,
          semantic_rank=0,
      )
    elif optimize_skew:
      skew_param = parameter_container.Parameter.create(
          jnp.zeros(focal_array.shape[:-1], dtype=jnp.float32),
          optimize=True,
          sharing=resolved_intrinsics_sharing,
          semantic_rank=0,
      )

    return cls(
        rotation=rotation_param,
        position=position_param,
        focal_length=focal_length_param,
        principal_point=principal_point_param,
        image_size=image_size_param,
        skew=skew_param,
        silence_nans=silence_nans,
    )

  @classmethod
  def from_opencv(
      cls,
      *,
      intrinsic_matrix: jt.Float[jt.ArrayLike, "... 3 3"],
      world_to_camera: jt.Float[jt.ArrayLike, "... 4 4"],
      image_size: ImageSizeArrayLike,
      optimize_rotation: bool = False,
      optimize_position: bool = False,
      optimize_focal_length: bool = False,
      optimize_principal_point: bool = False,
      optimize_skew: bool = False,
      sharing: parameter_container.ParameterSharing = (
          parameter_container.ParameterSharing.GLOBAL
      ),
      intrinsics_sharing: parameter_container.ParameterSharing | None = None,
      silence_nans: bool = True,
  ) -> Self:
    """Constructs a Camera from OpenCV world-to-camera and intrinsic matrices.

    Args:
      intrinsic_matrix: Intrinsic matrix of shape `(..., 3, 3)`.
      world_to_camera: Extrinsic transformation matrix of shape `(..., 4, 4)`.
      image_size: Image dimensions `(width, height)` in pixels.
      optimize_rotation: Whether to optimize camera rotation.
      optimize_position: Whether to optimize camera position.
      optimize_focal_length: Whether to optimize focal length.
      optimize_principal_point: Whether to optimize principal point.
      optimize_skew: Whether to optimize skew.
      sharing: Parameter sharing strategy for extrinsics (and default for
        intrinsics).
      intrinsics_sharing: Optional separate sharing strategy for intrinsics.
      silence_nans: Whether `project` silences NaNs when points have zero depth.

    Returns:
      A `Camera` instance initialized from the transformation matrices.

    Raises:
      ValueError: If `world_to_camera` does not end with `(4, 4)` or
        `intrinsic_matrix` does not end with `(3, 3)`.
    """
    world_to_camera_array = jnp.asarray(world_to_camera, dtype=jnp.float32)
    intrinsic_matrix_array = jnp.asarray(intrinsic_matrix, dtype=jnp.float32)

    if world_to_camera_array.ndim < 2 or world_to_camera_array.shape[-2:] != (
        4,
        4,
    ):
      raise ValueError(
          "world_to_camera must have at least 2 dimensions ending in (4, 4),"
          f" got shape {world_to_camera_array.shape}."
      )
    if intrinsic_matrix_array.ndim < 2 or intrinsic_matrix_array.shape[-2:] != (
        3,
        3,
    ):
      raise ValueError(
          "intrinsic_matrix must have at least 2 dimensions ending in (3, 3),"
          f" got shape {intrinsic_matrix_array.shape}."
      )

    rotation_world_to_camera = world_to_camera_array[..., :3, :3]
    translation_world_to_camera = world_to_camera_array[..., :3, 3]
    position = -jnp.einsum(
        "...ji,...j->...i",
        rotation_world_to_camera,
        translation_world_to_camera,
    )
    rotation = gnm_common.rotation_matrix_to_axis_angles(
        rotation_world_to_camera
    )

    focal_length = jnp.stack(
        [intrinsic_matrix_array[..., 0, 0], intrinsic_matrix_array[..., 1, 1]],
        axis=-1,
    )
    principal_point = jnp.stack(
        [intrinsic_matrix_array[..., 0, 2], intrinsic_matrix_array[..., 1, 2]],
        axis=-1,
    )
    skew = intrinsic_matrix_array[..., 0, 1]

    return cls.create(
        image_size=image_size,
        rotation=rotation,
        position=position,
        focal_length=focal_length,
        principal_point=principal_point,
        skew=skew,
        optimize_rotation=optimize_rotation,
        optimize_position=optimize_position,
        optimize_focal_length=optimize_focal_length,
        optimize_principal_point=optimize_principal_point,
        optimize_skew=optimize_skew,
        sharing=sharing,
        intrinsics_sharing=intrinsics_sharing,
        silence_nans=silence_nans,
    )

  @jt.jaxtyped(typechecker=typeguard.typechecked)
  def project(
      self,
      points_3d: jt.Float[jt.ArrayLike, "... N 3"],
  ) -> jt.Float[jt.Array, "... N 2"]:
    """Projects 3D world-space points into 2D pixel coordinates.

    Args:
      points_3d: 3D coordinates in world space of shape `(..., N, 3)`.

    Returns:
      Projected 2D pixel coordinates of shape `(..., N, 2)`.
    """
    points_array = jnp.asarray(points_3d, dtype=jnp.float32)
    align = _needs_canonical_alignment(
        self, target_batch_ndim=len(points_array.shape[:-2])
    )
    common_batch_shape = jnp.broadcast_shapes(
        _get_camera_batch_shape(self, align=align), points_array.shape[:-2]
    )
    num_points = points_array.shape[-2]
    points_broadcasted = jnp.broadcast_to(
        points_array, (*common_batch_shape, num_points, 3)
    )
    position = jnp.broadcast_to(
        _aligned_param_value(self.position, align), (*common_batch_shape, 3)
    )
    orientation = jnp.broadcast_to(
        gnm_common.axis_angle_to_rotation_matrix(
            _aligned_param_value(self.rotation, align)
        ),
        (*common_batch_shape, 3, 3),
    )
    focal_length = jnp.broadcast_to(
        _aligned_param_value(self.focal_length, align),
        (*common_batch_shape, 2),
    )
    principal_point = jnp.broadcast_to(
        _aligned_param_value(self.principal_point, align),
        (*common_batch_shape, 2),
    )

    translated = points_broadcasted - position[..., jnp.newaxis, :]
    local_points = jnp.einsum("...ij,...nj->...ni", orientation, translated)
    local_x = local_points[..., 0]
    local_y = local_points[..., 1]
    local_z = local_points[..., 2]

    if self.silence_nans:
      norm_x = fitting_math.safe_div(local_x, local_z)
      norm_y = fitting_math.safe_div(local_y, local_z)
    else:
      norm_x = local_x / local_z
      norm_y = local_y / local_z

    fx = focal_length[..., 0][..., jnp.newaxis]
    fy = focal_length[..., 1][..., jnp.newaxis]
    cx = principal_point[..., 0][..., jnp.newaxis]
    cy = principal_point[..., 1][..., jnp.newaxis]
    if self.skew is None:
      skew_val = jnp.zeros_like(fx)
    else:
      skew_val = jnp.broadcast_to(
          _aligned_param_value(self.skew, align).astype(jnp.float32),
          common_batch_shape,
      )[..., jnp.newaxis]

    pixel_x = fx * norm_x + skew_val * norm_y + cx
    pixel_y = fy * norm_y + cy
    return jnp.stack([pixel_x, pixel_y], axis=-1)

  @jt.jaxtyped(typechecker=typeguard.typechecked)
  def unproject(
      self,
      points_2d: jt.Float[jt.ArrayLike, "... N 2"],
      depth: (
          jt.Float[jt.ArrayLike, "... N 1"]
          | jt.Float[jt.ArrayLike, "... N"]
          | float
      ) = 1.0,
  ) -> jt.Float[jt.Array, "... N 3"]:
    """Unprojects 2D pixel coordinates at `depth` to 3D world points.

    Args:
      points_2d: 2D pixel coordinates of shape `(..., N, 2)`.
      depth: Orthogonal depth (distance along optical axis) for each point.

    Returns:
      3D coordinates in world space of shape `(..., N, 3)`.
    """
    points_array = jnp.asarray(points_2d, dtype=jnp.float32)
    num_points = points_array.shape[-2]
    depth_array = jnp.asarray(depth, dtype=points_array.dtype)
    tentative_batch_ndim = max(
        len(points_array.shape[:-2]),
        max(0, depth_array.ndim - 1),
    )
    tentative_align = _needs_canonical_alignment(
        self, target_batch_ndim=tentative_batch_ndim
    )
    tentative_camera_batch = _get_camera_batch_shape(
        self, align=tentative_align
    )
    expected_unexpanded_ndim = max(
        points_array.ndim - 1, len(tentative_camera_batch) + 1
    )
    should_squeeze_depth = (
        depth_array.ndim >= 2
        and depth_array.shape[-1] == 1
        and depth_array.shape[-2] == num_points
    )
    if should_squeeze_depth and num_points == 1:
      unsqueezed_ok = _is_broadcastable(
          tentative_camera_batch,
          points_array.shape[:-2],
          depth_array.shape[:-1],
      )
      squeezed_ok = _is_broadcastable(
          tentative_camera_batch,
          points_array.shape[:-2],
          depth_array.shape[:-2],
      )
      if depth_array.ndim <= expected_unexpanded_ndim or (
          unsqueezed_ok and not squeezed_ok
      ):
        should_squeeze_depth = False
    if should_squeeze_depth:
      depth_array = jnp.squeeze(depth_array, axis=-1)

    target_batch_ndim = max(
        len(points_array.shape[:-2]), len(depth_array.shape[:-1])
    )
    align = _needs_canonical_alignment(
        self, target_batch_ndim=target_batch_ndim
    )
    camera_batch_shape = _get_camera_batch_shape(self, align=align)

    common_batch_shape = jnp.broadcast_shapes(
        camera_batch_shape,
        points_array.shape[:-2],
        depth_array.shape[:-1],
    )
    depth_values = jnp.broadcast_to(
        depth_array, (*common_batch_shape, num_points)
    )

    points_broadcasted = jnp.broadcast_to(
        points_array, (*common_batch_shape, num_points, 2)
    )
    ray_origins, ray_directions = self.rays_from_coordinates(points_broadcasted)
    optical_axis = jnp.broadcast_to(
        gnm_common.axis_angle_to_rotation_matrix(
            _aligned_param_value(self.rotation, align)
        ),
        (*common_batch_shape, 3, 3),
    )[..., jnp.newaxis, 2, :]
    cos_angle = jnp.sum(ray_directions * optical_axis, axis=-1)
    ray_depth = depth_values / cos_angle
    return ray_origins + ray_directions * ray_depth[..., jnp.newaxis]

  @jt.jaxtyped(typechecker=typeguard.typechecked)
  def rays_from_coordinates(
      self,
      points_2d: jt.Float[jt.ArrayLike, "... N 2"],
  ) -> tuple[jt.Float[jt.Array, "... N 3"], jt.Float[jt.Array, "... N 3"]]:
    """Computes ray origins and unit directions in world space for 2D pixels.

    Args:
      points_2d: 2D pixel coordinates of shape `(..., N, 2)`.

    Returns:
      A tuple of `(ray_origins, ray_directions)` each of shape `(..., N, 3)`.
    """
    points_array = jnp.asarray(points_2d, dtype=jnp.float32)
    align = _needs_canonical_alignment(
        self, target_batch_ndim=len(points_array.shape[:-2])
    )
    common_batch_shape = jnp.broadcast_shapes(
        _get_camera_batch_shape(self, align=align), points_array.shape[:-2]
    )
    num_points = points_array.shape[-2]
    points_broadcasted = jnp.broadcast_to(
        points_array, (*common_batch_shape, num_points, 2)
    )
    position = jnp.broadcast_to(
        _aligned_param_value(self.position, align), (*common_batch_shape, 3)
    )
    orientation = jnp.broadcast_to(
        gnm_common.axis_angle_to_rotation_matrix(
            _aligned_param_value(self.rotation, align)
        ),
        (*common_batch_shape, 3, 3),
    )
    focal_length = jnp.broadcast_to(
        _aligned_param_value(self.focal_length, align),
        (*common_batch_shape, 2),
    )
    principal_point = jnp.broadcast_to(
        _aligned_param_value(self.principal_point, align),
        (*common_batch_shape, 2),
    )

    fx = focal_length[..., 0][..., jnp.newaxis]
    fy = focal_length[..., 1][..., jnp.newaxis]
    cx = principal_point[..., 0][..., jnp.newaxis]
    cy = principal_point[..., 1][..., jnp.newaxis]
    if self.skew is None:
      skew_val = jnp.zeros_like(fx)
    else:
      skew_val = jnp.broadcast_to(
          _aligned_param_value(self.skew, align).astype(jnp.float32),
          common_batch_shape,
      )[..., jnp.newaxis]

    norm_y = (points_broadcasted[..., 1] - cy) / fy
    norm_x = (points_broadcasted[..., 0] - cx - skew_val * norm_y) / fx
    local_dirs = jnp.stack([norm_x, norm_y, jnp.ones_like(norm_x)], axis=-1)
    unit_local_dirs = local_dirs / jnp.linalg.norm(
        local_dirs, axis=-1, keepdims=True
    )
    ray_directions = jnp.einsum(
        "...ji,...nj->...ni", orientation, unit_local_dirs
    )
    ray_origins = jnp.broadcast_to(
        position[..., jnp.newaxis, :], (*common_batch_shape, num_points, 3)
    )
    return ray_origins, ray_directions

  @jt.jaxtyped(typechecker=typeguard.typechecked)
  def get_opencv_matrices(
      self,
  ) -> tuple[jt.Float[jt.Array, "... 4 4"], jt.Float[jt.Array, "... 3 3"]]:
    """Returns `(world_to_camera, intrinsic_matrix)` in OpenCV convention."""
    return self.world_to_camera_matrix, self.intrinsic_matrix


def resolve_image_size(
    *,
    camera: pending.Pending[Camera] | None = None,
    image_size: tuple[int, int] | None = None,
) -> tuple[int, int]:
  """Resolves `(width, height)` from `camera`, falling back to `image_size`.

  Resolution order:
  - `camera.image_size` when `camera` is populated.
  - `image_size` (typically `collection.image_size`) when provided.
  - Raises `ValueError` otherwise.

  Args:
    camera: Optional `Camera` instance or `PENDING` sentinel.
    image_size: Optional `(width, height)` fallback (e.g. from images).

  Returns:
    Resolved `(width, height)` integer tuple.

  Raises:
    ValueError: If neither `camera` nor `image_size` is available.
  """
  if isinstance(camera, Camera):
    camera_size = np.asarray(camera.image_size.value)
    return (int(camera_size[..., 0].max()), int(camera_size[..., 1].max()))
  if image_size is not None:
    return (int(image_size[0]), int(image_size[1]))
  raise ValueError(
      "Cannot resolve image_size: neither camera nor image_size is populated."
  )


def _validate_trailing_dim(
    array: jt.Shaped[jt.Array, "..."] | jt.Shaped[np.ndarray, "..."],
    expected_dim: int,
    name: str,
) -> None:
  """Validates `array` has >= 1 dim and trailing size `expected_dim`."""
  if array.ndim < 1 or array.shape[-1] != expected_dim:
    raise ValueError(
        f"Camera {name} must have trailing dimension {expected_dim}, got shape"
        f" {array.shape}."
    )


def _array_camera_params(
    camera: Camera,
) -> tuple[parameter_container.Parameter, ...]:
  """Returns array-valued camera Parameter leaves (skipping mask booleans)."""
  candidates = [
      camera.rotation,
      camera.position,
      camera.focal_length,
      camera.principal_point,
      camera.image_size,
  ]
  if camera.skew is not None:
    candidates.append(camera.skew)
  return tuple(
      param
      for param in candidates
      if not isinstance(param.value, bool)
      and isinstance(param.value, (np.ndarray, jax.Array))
  )


def _needs_canonical_alignment(
    camera: Camera,
    *,
    target_batch_ndim: int = 0,
) -> bool:
  """Returns whether unpadded camera leaves must be aligned to `(P, F, U)`."""
  array_params = _array_camera_params(camera)
  non_scalar_sharings: set[parameter_container.ParameterSharing] = set()
  has_3d = target_batch_ndim == 3
  has_unpadded = False
  for param in array_params:
    batch_ndim = param.value.ndim - param.semantic_rank
    if batch_ndim == 3:
      has_3d = True
    elif 0 < batch_ndim < 3:
      has_unpadded = True
    if batch_ndim > 0:
      non_scalar_sharings.add(param.sharing)
  return has_unpadded and (has_3d or len(non_scalar_sharings) > 1)


def _aligned_param_value(
    param: parameter_container.Parameter,
    align: bool,
) -> jt.Shaped[jt.Array, "..."]:
  """Returns `param.value`, canonicalized to `(P, F, U, *B)` if needed."""
  batch_ndim = param.value.ndim - param.semantic_rank
  if not align or batch_ndim == 3:
    return jnp.asarray(param.value)
  return parameter_container.canonicalize_parameter_value(
      param.value, param.sharing, param.semantic_rank
  )


def _get_camera_batch_shape(
    camera: Camera,
    *,
    align: bool | None = None,
) -> tuple[int, ...]:
  """Computes common broadcast batch shape across all array camera params."""
  array_params = _array_camera_params(camera)
  if not array_params:
    return ()
  should_align = _needs_canonical_alignment(camera) if align is None else align
  batch_shapes: list[tuple[int, ...]] = []
  for param in array_params:
    value = _aligned_param_value(param, should_align)
    batch_shape = (
        value.shape[: -param.semantic_rank]
        if param.semantic_rank > 0
        else value.shape
    )
    batch_shapes.append(batch_shape)
  try:
    return jnp.broadcast_shapes(*batch_shapes)
  except ValueError as err:
    raise ValueError(
        f"Incompatible batch shapes in Camera parameters: {batch_shapes}."
    ) from err


def _is_broadcastable(*shapes: tuple[int, ...]) -> bool:
  """Returns whether `shapes` are NumPy/JAX broadcast-compatible."""
  try:
    jnp.broadcast_shapes(*shapes)
    return True
  except ValueError:
    return False
