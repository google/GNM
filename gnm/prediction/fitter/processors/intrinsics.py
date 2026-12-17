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

"""Camera intrinsics processors for GNM fitting pipelines."""

import dataclasses
import math

from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.processors import base as base_module
import jax.numpy as jnp
import numpy as np


@pytree.pytree_dataclass
class IntrinsicsFromImageSizeProcessor(base_module.Processor):
  """Initializes camera focal length and principal point from image dimensions.

  Attributes:
    fov_degrees: Optional field of view in degrees. When provided, focal length
      is computed as `0.5 * max(width, height) / tan(fov_degrees / 2)`.
    focal_scale: Scale factor applied to `max(width, height)` when `fov_degrees`
      is omitted.
    camera_key: Key of the camera parameters container.
  """

  fov_degrees: float | None = pytree.field(default=None, pytree_node=False)
  focal_scale: float = pytree.field(default=1.0, pytree_node=False)
  camera_key: routing.Key[camera_module.Camera] = routing.key(
      "parameters.camera",
      access=routing.Access.READ_WRITE,
      payload_type=camera_module.Camera,
  )

  def __post_init__(self) -> None:
    """Validates `fov_degrees` and `focal_scale`.

    Raises:
      ValueError: If `fov_degrees` is outside `(0, 180)` or `focal_scale <= 0`.
    """
    super().__post_init__()
    if self.fov_degrees is not None and not (0.0 < self.fov_degrees < 180.0):
      raise ValueError(
          f"fov_degrees must be in (0, 180), got {self.fov_degrees}."
      )
    if not math.isfinite(self.focal_scale) or self.focal_scale <= 0.0:
      raise ValueError(f"focal_scale must be > 0, got {self.focal_scale}.")

  def process(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters,
  ) -> tuple[collection_module.Collection, param_module.FittingParameters]:
    """Updates camera focal length and principal point from image dimensions.

    Args:
      collection: Target landmark observation collection.
      parameters: Current composite fitting parameters container.

    Returns:
      A tuple of `(collection, parameters)` with updated camera intrinsics.
    """
    camera_params = pending.require(
        base_module.resolve_container_read(
            collection, parameters, self.camera_key
        ),
        self.camera_key,
        camera_module.Camera,
    )

    canonical_image_size = parameter_container.canonicalize_parameter_value(
        camera_params.image_size.value,
        camera_params.image_size.sharing,
        semantic_rank=1,
    )
    canonical_focal = parameter_container.canonicalize_parameter_value(
        camera_params.focal_length.value,
        camera_params.focal_length.sharing,
        semantic_rank=1,
    )
    canonical_principal_point = (
        parameter_container.canonicalize_parameter_value(
            camera_params.principal_point.value,
            camera_params.principal_point.sharing,
            semantic_rank=1,
        )
    )
    image_size = np.asarray(canonical_image_size, dtype=np.float32)
    image_width = image_size[..., 0]
    image_height = image_size[..., 1]
    max_dimension = np.maximum(image_width, image_height)

    if self.fov_degrees is not None:
      half_angle_rad = math.radians(self.fov_degrees) * 0.5
      focal_val = 0.5 * max_dimension / math.tan(half_angle_rad)
    else:
      focal_val = self.focal_scale * max_dimension

    focal_values = np.stack([focal_val, focal_val], axis=-1)
    focal_array = np.broadcast_to(
        focal_values,
        np.broadcast_shapes(focal_values.shape, canonical_focal.shape),
    )
    principal_point_values = np.stack(
        [image_width / 2.0, image_height / 2.0], axis=-1
    )
    principal_point = np.broadcast_to(
        principal_point_values,
        np.broadcast_shapes(
            principal_point_values.shape,
            canonical_principal_point.shape,
        ),
    )

    updated_focal = camera_params.focal_length.update(
        jnp.asarray(focal_array, dtype=jnp.float32)
    )
    updated_principal_point = camera_params.principal_point.update(
        jnp.asarray(principal_point, dtype=jnp.float32)
    )
    updated_camera = dataclasses.replace(
        camera_params,
        focal_length=updated_focal,
        principal_point=updated_principal_point,
    )

    return base_module.apply_container_write(
        collection,
        parameters,
        self.camera_key,
        updated_camera,
    )
