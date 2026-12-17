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

"""Initial parameters seeding processors."""

from typing import Self

from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.processors import base as base_module
from gnm.shape import gnm_numpy
import jax.numpy as jnp


@pytree.pytree_dataclass
class GNMParametersSeedProcessor(base_module.Processor):
  """Writes initial GNM parameters into `parameters`.

  Attributes:
    known_parameters: Template or known `GNMParameters` to validate and
      broadcast to `collection.batch_shape`.
    sharing: Expected sharing strategy for the seeded GNM parameters.
    gnm_key: Output routing key for `GNMParameters`.
  """

  known_parameters: param_module.GNMParameters
  sharing: param_module.GNMSharing = pytree.field(
      default_factory=param_module.GNMSharing, pytree_node=False
  )
  gnm_key: routing.Key[param_module.GNMParameters] = routing.key(
      "parameters.gnm",
      access=routing.Access.WRITE,
      payload_type=param_module.GNMParameters,
  )

  @classmethod
  def from_default(
      cls,
      gnm_np: gnm_numpy.GNM,
      *,
      sharing: param_module.GNMSharing = param_module.GNMSharing(),
      gnm_key: routing.Key[param_module.GNMParameters] = routing.Key(
          "parameters.gnm",
          access=routing.Access.WRITE,
          payload_type=param_module.GNMParameters,
      ),
  ) -> Self:
    """Creates a seed processor initialized with zero-valued GNM parameters.

    Args:
      gnm_np: NumPy GNM model supplying identity, expression, and joint
        dimensions.
      sharing: Sharing strategy applied to each seeded GNM parameter.
      gnm_key: Output routing key where seeded `GNMParameters` are written.

    Returns:
      Configured `GNMParametersSeedProcessor` instance.
    """
    default_parameters = param_module.GNMParameters(
        identity=parameter_container.Parameter.create(
            jnp.zeros((1, 1, 1, gnm_np.identity_dim), dtype=jnp.float32),
            optimize=True,
            sharing=sharing.identity,
            semantic_rank=1,
        ),
        expression=parameter_container.Parameter.create(
            jnp.zeros((1, 1, 1, gnm_np.expression_dim), dtype=jnp.float32),
            optimize=True,
            sharing=sharing.expression,
            semantic_rank=1,
        ),
        rotations=parameter_container.Parameter.create(
            jnp.zeros((1, 1, 1, gnm_np.num_joints, 3), dtype=jnp.float32),
            optimize=True,
            sharing=sharing.rotations,
            semantic_rank=2,
        ),
        translation=parameter_container.Parameter.create(
            jnp.zeros((1, 1, 1, 3), dtype=jnp.float32),
            optimize=True,
            sharing=sharing.translation,
            semantic_rank=1,
        ),
    )
    return cls(
        known_parameters=default_parameters,
        sharing=sharing,
        gnm_key=gnm_key,
    )

  @classmethod
  def from_known(
      cls,
      known_parameters: param_module.GNMParameters,
      *,
      sharing: param_module.GNMSharing = param_module.GNMSharing(),
      gnm_key: routing.Key[param_module.GNMParameters] = routing.Key(
          "parameters.gnm",
          access=routing.Access.WRITE,
          payload_type=param_module.GNMParameters,
      ),
  ) -> Self:
    """Creates a seed processor from pre-existing `GNMParameters`.

    Args:
      known_parameters: Existing `GNMParameters` to validate and broadcast.
      sharing: Expected sharing strategy for `known_parameters`.
      gnm_key: Output routing key where seeded `GNMParameters` are written.

    Returns:
      Configured `GNMParametersSeedProcessor` instance.
    """
    return cls(
        known_parameters=known_parameters,
        sharing=sharing,
        gnm_key=gnm_key,
    )

  def process(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters,
  ) -> tuple[collection_module.Collection, param_module.FittingParameters]:
    """Seeds GNM parameters in the fitting parameters container."""
    self.sharing.validate(self.known_parameters)
    seeded_gnm = _broadcast_gnm_to_sharing(
        self.known_parameters,
        collection.batch_shape,
    )
    return base_module.apply_container_write(
        collection,
        parameters,
        self.gnm_key,
        seeded_gnm,
    )


@pytree.pytree_dataclass
class CameraSeedProcessor(base_module.Processor):
  """Writes initial `Camera` parameters into `parameters`.

  Attributes:
    known_camera: Known `Camera` instance to validate and broadcast, or `None`
      to construct a default pinhole camera from `collection.image_size`.
    sharing: Expected sharing strategy for camera parameters.
    optimize_focal_length: Whether default camera focal length is optimizable.
    optimize_principal_point: Whether default principal point is optimizable.
    optimize_rotation: Whether default camera rotation is optimizable.
    optimize_position: Whether default camera position is optimizable.
    camera_key: Output routing key for `Camera`.
  """

  known_camera: camera_module.Camera | None = None
  sharing: param_module.CameraSharing = pytree.field(
      default_factory=param_module.CameraSharing, pytree_node=False
  )
  optimize_focal_length: bool = pytree.field(default=True, pytree_node=False)
  optimize_principal_point: bool = pytree.field(
      default=False, pytree_node=False
  )
  optimize_rotation: bool = pytree.field(default=False, pytree_node=False)
  optimize_position: bool = pytree.field(default=False, pytree_node=False)
  camera_key: routing.Key[camera_module.Camera] = routing.key(
      "parameters.camera",
      access=routing.Access.WRITE,
      payload_type=camera_module.Camera,
  )

  @classmethod
  def from_default(
      cls,
      *,
      sharing: param_module.CameraSharing = param_module.CameraSharing(),
      optimize_focal_length: bool = True,
      optimize_principal_point: bool = False,
      optimize_rotation: bool = False,
      optimize_position: bool = False,
      camera_key: routing.Key[camera_module.Camera] = routing.Key(
          "parameters.camera",
          access=routing.Access.WRITE,
          payload_type=camera_module.Camera,
      ),
  ) -> Self:
    """Creates a seed processor initialized with default pinhole camera."""
    return cls(
        known_camera=None,
        sharing=sharing,
        optimize_focal_length=optimize_focal_length,
        optimize_principal_point=optimize_principal_point,
        optimize_rotation=optimize_rotation,
        optimize_position=optimize_position,
        camera_key=camera_key,
    )

  @classmethod
  def from_known(
      cls,
      known_camera: camera_module.Camera,
      *,
      sharing: param_module.CameraSharing | None = None,
      camera_key: routing.Key[camera_module.Camera] = routing.Key(
          "parameters.camera",
          access=routing.Access.WRITE,
          payload_type=camera_module.Camera,
      ),
  ) -> Self:
    """Creates a seed processor from a known `Camera` instance."""
    if sharing is None:
      resolved_sharing = param_module.CameraSharing(
          extrinsics=known_camera.rotation.sharing,
          intrinsics=known_camera.focal_length.sharing,
      )
      aligned_camera = known_camera
    else:
      resolved_sharing = sharing
      aligned_skew = (
          known_camera.skew.replace(sharing=sharing.intrinsics)
          if known_camera.skew is not None
          else None
      )
      aligned_camera = known_camera.replace(
          rotation=known_camera.rotation.replace(sharing=sharing.extrinsics),
          position=known_camera.position.replace(sharing=sharing.extrinsics),
          focal_length=known_camera.focal_length.replace(
              sharing=sharing.intrinsics
          ),
          principal_point=known_camera.principal_point.replace(
              sharing=sharing.intrinsics
          ),
          image_size=known_camera.image_size.replace(
              sharing=sharing.intrinsics
          ),
          skew=aligned_skew,
      )
    return cls(
        known_camera=aligned_camera,
        sharing=resolved_sharing,
        camera_key=camera_key,
    )

  def process(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters,
  ) -> tuple[collection_module.Collection, param_module.FittingParameters]:
    """Seeds camera parameters in the fitting parameters container."""
    num_people, num_frames, num_views = collection.batch_shape

    if self.known_camera is None:
      col_image_size = collection.image_size
      if col_image_size is None:
        raise ValueError(
            "Cannot seed default camera: collection.image is PENDING or None."
        )
      resolved_width, resolved_height = col_image_size
      max_dim = float(max(resolved_width, resolved_height))
      camera_to_seed = camera_module.Camera.create(
          image_size=(resolved_width, resolved_height),
          focal_length=(max_dim, max_dim),
          principal_point=(resolved_width / 2.0, resolved_height / 2.0),
          optimize_focal_length=self.optimize_focal_length,
          optimize_principal_point=self.optimize_principal_point,
          optimize_rotation=self.optimize_rotation,
          optimize_position=self.optimize_position,
          sharing=self.sharing.extrinsics,
          intrinsics_sharing=self.sharing.intrinsics,
      )
    else:
      self.sharing.validate(self.known_camera)
      camera_to_seed = self.known_camera

    seeded_camera = _broadcast_camera_to_sharing(
        camera_to_seed, (num_people, num_frames, num_views)
    )
    return base_module.apply_container_write(
        collection,
        parameters,
        self.camera_key,
        seeded_camera,
    )


def _broadcast_gnm_to_sharing(
    gnm_params: param_module.GNMParameters,
    batch_shape: tuple[int, int, int],
) -> param_module.GNMParameters:
  """Broadcasts GNM parameter fields to target batch shape."""
  return gnm_params.replace(
      identity=_broadcast_parameter_field(gnm_params.identity, batch_shape),
      expression=_broadcast_parameter_field(gnm_params.expression, batch_shape),
      rotations=_broadcast_parameter_field(gnm_params.rotations, batch_shape),
      translation=_broadcast_parameter_field(
          gnm_params.translation, batch_shape
      ),
  )


def _broadcast_camera_to_sharing(
    camera_params: camera_module.Camera,
    batch_shape: tuple[int, int, int],
) -> camera_module.Camera:
  """Broadcasts camera parameters to active sharing axes."""
  skew_param = (
      _broadcast_parameter_field(camera_params.skew, batch_shape)
      if camera_params.skew is not None
      else None
  )
  return camera_params.replace(
      rotation=_broadcast_parameter_field(camera_params.rotation, batch_shape),
      position=_broadcast_parameter_field(camera_params.position, batch_shape),
      focal_length=_broadcast_parameter_field(
          camera_params.focal_length, batch_shape
      ),
      principal_point=_broadcast_parameter_field(
          camera_params.principal_point, batch_shape
      ),
      image_size=_broadcast_parameter_field(
          camera_params.image_size, batch_shape
      ),
      skew=skew_param,
  )


def _broadcast_parameter_field(
    parameter: parameter_container.Parameter,
    batch_shape: tuple[int, int, int],
) -> parameter_container.Parameter:
  """Broadcasts a single `Parameter` field to `batch_shape` per its sharing."""
  num_people, num_frames, num_views = batch_shape
  flags = parameter.sharing.axis_flags(3)
  target_batch = (
      num_people if flags[0] else 1,
      num_frames if flags[1] else 1,
      num_views if flags[2] else 1,
  )
  return parameter.broadcast_to(target_batch)
