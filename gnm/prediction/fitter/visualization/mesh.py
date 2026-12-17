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

"""Fitting-library adapter for the stateful 3D GNM mesh renderer."""

import dataclasses
from typing import Self

from gnm.prediction.fitter import camera as camera_module
from gnm.shape import gnm_numpy
from gnm.shape.visualization import render_common
from gnm.shape.visualization import render_gnm_mitsuba
import jaxtyping as jt
import numpy as np


@dataclasses.dataclass(frozen=True, kw_only=True)
class GNMMeshRenderer:
  """Mitsuba 3D mesh renderer accepting `fitter.camera.Camera`.

  Attributes:
    _renderer: Underlying stateful `render_gnm_mitsuba.GNMMeshRenderer`
      instance.
  """

  _renderer: render_gnm_mitsuba.GNMMeshRenderer

  @classmethod
  def from_gnm(
      cls,
      gnm_np: gnm_numpy.GNM,
      *,
      triangles: render_common.TriangleGroups = "~eye_exteriors",
      texture: render_common.Texture = render_common.DEFAULT_TEXTURE,
      multisample_antialiasing: int = 2,
      vertex_colors: jt.Float[np.ndarray, "... V 3"] | None = None,
      include_shading: bool = True,
      ambient_light: float = 0.0,
      backface_culling: bool = True,
      verbose: bool = False,
      spp: int = 4,
  ) -> Self:
    """Constructs a `GNMMeshRenderer` from a `gnm_numpy.GNM` model."""
    return cls(
        _renderer=render_gnm_mitsuba.GNMMeshRenderer.from_gnm(
            gnm_np=gnm_np,
            triangles=triangles,
            texture=texture,
            multisample_antialiasing=multisample_antialiasing,
            vertex_colors=vertex_colors,
            include_shading=include_shading,
            ambient_light=ambient_light,
            backface_culling=backface_culling,
            verbose=verbose,
            spp=spp,
        )
    )

  def render(
      self,
      vertices: jt.Float[jt.ArrayLike, "... V 3"],
      camera: camera_module.Camera,
      *,
      triangles: jt.Int[np.ndarray, "F 3"] | None = None,
      triangle_uvs: jt.Float[np.ndarray, "F 3 2"] | None = None,
      verbose: bool | None = None,
  ) -> render_common.MeshRenderOutput:
    """Renders 3D meshes using `fitter.camera.Camera`."""
    world_to_camera, intrinsic_matrix, image_size = (
        _extract_opencv_camera_parameters(camera)
    )
    return self._renderer.render(
        vertices=vertices,
        world_to_camera=world_to_camera,
        camera_to_image=intrinsic_matrix,
        image_size=image_size,
        triangles=triangles,
        triangle_uvs=triangle_uvs,
        verbose=self._renderer.verbose if verbose is None else verbose,
    )

  def update_camera(self, camera: camera_module.Camera) -> None:
    """Updates the cached Mitsuba sensor from `camera`."""
    world_to_camera, intrinsic_matrix, image_size = (
        _extract_opencv_camera_parameters(camera)
    )
    self._renderer.update_camera(world_to_camera, intrinsic_matrix, image_size)

  def update_vertices(
      self,
      vertices: jt.Float[np.ndarray, "... V 3"],
      vertex_normals: jt.Float[np.ndarray, "... V 3"] | None = None,
      *,
      max_texture_dim: int = 1024,
  ) -> None:
    """Updates cached vertex positions and normals in the Mitsuba scene."""
    self._renderer.update_vertices(
        vertices, vertex_normals, max_texture_dim=max_texture_dim
    )

  def update_triangles(
      self,
      triangles: jt.Int[np.ndarray, "F 3"],
      triangle_uvs: jt.Float[np.ndarray, "F 3 2"] | None = None,
  ) -> None:
    """Updates cached triangle topology and UVs in the Mitsuba scene."""
    self._renderer.update_triangles(triangles, triangle_uvs)

  def close(self) -> None:
    """Releases cached Mitsuba resources."""
    self._renderer.close()


def _extract_opencv_camera_parameters(
    camera: camera_module.Camera,
) -> tuple[
    jt.Float[np.ndarray, "... 4 4"],
    jt.Float[np.ndarray, "... 4 4"],
    tuple[int, int],
]:
  """Extracts `(world_to_camera, intrinsic_matrix, image_size)` from camera."""
  world_to_camera, intrinsic_matrix = camera.get_opencv_matrices()
  world_to_camera = np.asarray(world_to_camera, dtype=np.float32)
  intrinsic_matrix = np.asarray(intrinsic_matrix, dtype=np.float32)
  flat_image_size = np.asarray(camera.image_size.value, dtype=np.int32).reshape(
      -1, 2
  )[0]
  image_size = (int(flat_image_size[0]), int(flat_image_size[1]))
  return world_to_camera, intrinsic_matrix, image_size
