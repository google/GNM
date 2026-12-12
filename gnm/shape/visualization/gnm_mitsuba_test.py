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

"""Tests for GNM Mitsuba visualization."""

# pylint: disable=protected-access

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import drjit as dr
from gnm.shape import gnm_numpy
from gnm.shape import gnm_test_utils
from gnm.shape import gnm_udim
from gnm.shape.data.versions import gnm_test_catalog
from gnm.shape.visualization import gnm_mitsuba
from gnm.shape.visualization import render_common
import mitsuba as mi
import numpy as np
import numpy.typing as npt

_MAINTAINED_MAJOR_GNM_VERSIONS = gnm_test_catalog.MAINTAINED_MAJOR_VERSIONS


class GNMMitsubaTest(parameterized.TestCase):
  """Tests for GNM Mitsuba visualization."""

  gnms: dict[str, gnm_numpy.GNM]

  @classmethod
  def setUpClass(cls):
    super().setUpClass()

    if not mi.variant():
      mi.set_variant('cuda_ad_rgb', 'llvm_ad_rgb')
    cls.gnms = {
        version: gnm_test_utils.load_gnm(
            gnm_numpy.GNM, version, gnm_numpy.GNMVariant.HEAD
        )
        for version in _MAINTAINED_MAJOR_GNM_VERSIONS
    }

  def setUp(self):
    super().setUp()

    self.world_to_camera = np.eye(4, dtype=np.float32)
    self.world_to_camera[1, 3] = -0.2
    self.world_to_camera[2, 3] = 2.0

    self.camera_to_image = np.array(
        [
            [500.0, 0.0, 120.0, 0.0],
            [0.0, 500.0, 160.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )

  @parameterized.product(
      version=_MAINTAINED_MAJOR_GNM_VERSIONS,
      num_frames=(1, 3),
  )
  def test_render_basic(self, version: str, num_frames: int):
    """Tests basic rendering with Mitsuba."""
    gnm_np = self.gnms[version]
    vertices = np.broadcast_to(
        gnm_np.template_vertex_positions,
        (num_frames, 1, *gnm_np.template_vertex_positions.shape),
    )

    color = gnm_mitsuba.render(
        vertices=vertices,
        triangles=gnm_np.triangles,
        world_to_camera=np.broadcast_to(
            self.world_to_camera, (num_frames, 4, 4)
        ),
        camera_to_image=np.broadcast_to(
            self.camera_to_image, (num_frames, 4, 4)
        ),
        vertex_normals=gnm_np.compute_vertex_normals(vertices),
        triangle_uvs=gnm_np.triangle_uvs_udim,
        vertex_colors=np.ones_like(vertices),
        image_size=(240, 320),
    )
    self.assertEqual(color.shape, (num_frames, 320, 240, 3))
    self.assertTrue((color >= 0.0).all() and (color <= 1.0).all())

  def test_create_mitsuba_mesh(self):
    """Tests that a Mitsuba mesh can be created from GNM data."""
    gnm_np = self.gnms[_MAINTAINED_MAJOR_GNM_VERSIONS[0]]
    vertices = gnm_np.template_vertex_positions
    faces = gnm_np.triangles
    normals = gnm_np.compute_vertex_normals(vertices)
    uvs = gnm_np.vertex_uvs
    colors = np.ones_like(vertices, dtype=np.float32)

    mesh = gnm_mitsuba.create_mitsuba_mesh(
        vertices=vertices.astype(np.float32),
        faces=faces.astype(np.int32),
        texture_coordinates=uvs.astype(np.float32),
        vertex_normals=normals.astype(np.float32),
        vertex_colors=colors,
    )
    self.assertEqual(mesh.vertex_count(), vertices.shape[0])
    self.assertEqual(mesh.face_count(), faces.shape[0])
    if gnm_mitsuba.MITSUBA_USE_LEGACY_MESH_API:
      self.assertTrue(
          mesh.has_vertex_normals()  # pyrefly: ignore[missing-attribute]
      )
      self.assertTrue(
          mesh.has_vertex_texcoords()  # pyrefly: ignore[missing-attribute]
      )
    else:
      self.assertTrue(mesh.has_normals())
      self.assertTrue(mesh.has_texcoords())
    self.assertTrue(mesh.has_attribute('vertex_colors'))

  @absltest.skipIf(
      gnm_mitsuba.MITSUBA_USE_LEGACY_MESH_API,
      'Requires the Mitsuba 3.10 mesh API.',
  )
  def test_create_mitsuba_mesh_with_position_index(self):
    # Two triangles whose shared edge has a UV seam at position 2.
    positions = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.float32
    )
    position_index = np.array([0, 1, 2, 3, 2], dtype=np.int32)
    uvs = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [0.5, 1]], dtype=np.float32)
    faces = np.array([[0, 1, 2], [1, 3, 4]], dtype=np.int32)

    mesh = gnm_mitsuba.create_mitsuba_mesh(
        vertices=positions,
        faces=faces,
        position_index=position_index,
        texture_coordinates=uvs,
    )

    self.assertEqual(mesh.position_count(), 4)
    self.assertEqual(mesh.vertex_count(), 5)
    # Generated normals are per position, so the seam shares one normal.
    np.testing.assert_allclose(
        mesh.normals(), np.tile([0.0, 0.0, 1.0], (4, 1)), atol=1e-6
    )

  def test_create_mitsuba_mesh_legacy_api_expands_position_index(self):
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    normals = np.tile(np.array([0, 0, 1], dtype=np.float32), (3, 1))
    position_index = np.array([0, 1, 2, 2], dtype=np.int32)
    self.enter_context(
        mock.patch.object(gnm_mitsuba, 'MITSUBA_USE_LEGACY_MESH_API', True)
    )
    mock_legacy = self.enter_context(
        mock.patch.object(gnm_mitsuba, '_create_mitsuba_mesh_legacy')
    )

    gnm_mitsuba.create_mitsuba_mesh(
        vertices=positions,
        faces=np.array([[0, 1, 2], [1, 3, 0]], dtype=np.int32),
        position_index=position_index,
        vertex_normals=normals,
    )

    kwargs = mock_legacy.call_args.kwargs
    np.testing.assert_array_equal(kwargs['vertices'], positions[position_index])
    np.testing.assert_array_equal(
        kwargs['vertex_normals'], normals[position_index]
    )

  def test_create_mitsuba_mesh_rgba_colors(self):
    """Tests that a Mitsuba mesh can be created with RGBA colors."""
    gnm_np = self.gnms[_MAINTAINED_MAJOR_GNM_VERSIONS[0]]
    vertices = gnm_np.template_vertex_positions
    faces = gnm_np.triangles
    rgba_colors = np.ones((vertices.shape[0], 4), dtype=np.float32)

    mesh = gnm_mitsuba.create_mitsuba_mesh(
        vertices=vertices.astype(np.float32),
        faces=faces.astype(np.int32),
        vertex_colors=rgba_colors,
    )
    self.assertTrue(mesh.has_attribute('vertex_colors'))

  def test_create_mitsuba_mesh_no_normals(self):
    """Tests that a Mitsuba mesh can be created without vertex normals."""
    gnm_np = self.gnms[_MAINTAINED_MAJOR_GNM_VERSIONS[0]]
    vertices = gnm_np.template_vertex_positions
    faces = gnm_np.triangles

    mesh = gnm_mitsuba.create_mitsuba_mesh(
        vertices=vertices.astype(np.float32),
        faces=faces.astype(np.int32),
        vertex_normals=None,
    )
    if gnm_mitsuba.MITSUBA_USE_LEGACY_MESH_API:
      self.assertFalse(
          mesh.has_vertex_normals()  # pyrefly: ignore[missing-attribute]
      )
    else:
      self.assertTrue(mesh.has_normals())

  def test_create_mitsuba_mesh_no_colors(self):
    """Tests that a Mitsuba mesh can be created without vertex colors."""
    gnm_np = self.gnms[_MAINTAINED_MAJOR_GNM_VERSIONS[0]]
    vertices = gnm_np.template_vertex_positions
    faces = gnm_np.triangles

    mesh = gnm_mitsuba.create_mitsuba_mesh(
        vertices=vertices.astype(np.float32),
        faces=faces.astype(np.int32),
        vertex_colors=None,
    )
    self.assertFalse(mesh.has_attribute('vertex_colors'))

  def test_render_partial_texture_dict(self):
    """Tests that missing tiles in texture dict fall back to default texture."""
    gnm_np = self.gnms[_MAINTAINED_MAJOR_GNM_VERSIONS[0]]
    vertices = gnm_np.template_vertex_positions[np.newaxis, np.newaxis]
    # Only provide a texture for the skin tile, omitting the other tiles.
    partial_texture: dict[int, npt.NDArray[np.float32]] = {
        gnm_udim.UdimTile.SKIN: np.ones((1, 16, 16, 3), np.float32),
    }
    color = gnm_mitsuba.render(
        vertices=vertices,
        triangles=gnm_np.triangles,
        world_to_camera=self.world_to_camera[np.newaxis],
        camera_to_image=self.camera_to_image[np.newaxis],
        vertex_normals=gnm_np.compute_vertex_normals(vertices),
        triangle_uvs=gnm_np.triangle_uvs_udim,
        vertex_colors=np.ones_like(vertices),
        image_size=(240, 320),
        texture=partial_texture,
    )
    self.assertEqual(color.shape, (1, 320, 240, 3))

  def test_render_multi_frame_updates_in_place(self):
    """Tests that multi-frame rendering matches single-frame renders."""
    gnm_np = self.gnms[_MAINTAINED_MAJOR_GNM_VERSIONS[0]]
    base_vertices = gnm_np.template_vertex_positions
    num_frames = 3
    vertices = np.stack(
        [
            base_vertices[np.newaxis]
            + np.array(
                [0.02 * frame, -0.01 * frame, 0.0],
                dtype=np.float32,
            )
            for frame in range(num_frames)
        ],
        axis=0,
    )
    vertex_normals = gnm_np.compute_vertex_normals(vertices)

    world_to_camera = np.stack(
        [self.world_to_camera.copy() for _ in range(num_frames)],
        axis=0,
    )
    # Apply a small camera rotation on frame 1 and translation on frame 2.
    angle = 0.1
    cos_angle, sin_angle = float(np.cos(angle)), float(np.sin(angle))
    rotation_y = np.array(
        [
            [cos_angle, 0.0, sin_angle],
            [0.0, 1.0, 0.0],
            [-sin_angle, 0.0, cos_angle],
        ],
        dtype=np.float32,
    )
    world_to_camera[1, :3, :3] = rotation_y @ world_to_camera[1, :3, :3]
    world_to_camera[2, 0, 3] = 0.05

    camera_to_image = np.stack(
        [self.camera_to_image.copy() for _ in range(num_frames)],
        axis=0,
    )
    camera_to_image[2, 0, 0] = 520.0
    camera_to_image[2, 1, 1] = 520.0

    vertex_colors = np.ones_like(vertices, dtype=np.float32)
    vertex_colors[1] *= np.array([0.9, 0.8, 1.0], dtype=np.float32)
    vertex_colors[2] *= np.array([0.8, 1.0, 0.9], dtype=np.float32)

    skin_texture_first = np.full((8, 8, 3), 0.8, dtype=np.float32)
    skin_texture_last = np.full((8, 8, 3), 0.5, dtype=np.float32)
    texture: dict[int, npt.NDArray[np.float32]] = {
        # Frame 0 and Frame 1 share the same texture; Frame 2 changes texture.
        gnm_udim.UdimTile.SKIN: np.stack(
            [skin_texture_first, skin_texture_first, skin_texture_last], axis=0
        ),
    }

    batch_color = gnm_mitsuba.render(
        vertices=vertices,
        triangles=gnm_np.triangles,
        world_to_camera=world_to_camera,
        camera_to_image=camera_to_image,
        vertex_normals=vertex_normals,
        triangle_uvs=gnm_np.triangle_uvs_udim,
        vertex_colors=vertex_colors,
        image_size=(60, 80),
        texture=texture,
    )
    self.assertEqual(batch_color.shape, (num_frames, 80, 60, 3))

    for frame in range(num_frames):
      single_color = gnm_mitsuba.render(
          vertices=vertices[frame : frame + 1],
          triangles=gnm_np.triangles,
          world_to_camera=world_to_camera[frame : frame + 1],
          camera_to_image=camera_to_image[frame : frame + 1],
          vertex_normals=vertex_normals[frame : frame + 1],
          triangle_uvs=gnm_np.triangle_uvs_udim,
          vertex_colors=vertex_colors[frame : frame + 1],
          image_size=(60, 80),
          texture={
              gnm_udim.UdimTile.SKIN: texture[gnm_udim.UdimTile.SKIN][
                  frame : frame + 1
              ]
          },
      )
      np.testing.assert_allclose(
          batch_color[frame], single_color[0], rtol=1e-5, atol=1e-5
      )

  def test_non_square_pixels_raises_error(self):
    """Tests that non-square pixels raise an error."""
    gnm_np = self.gnms[_MAINTAINED_MAJOR_GNM_VERSIONS[0]]
    vertices = gnm_np.template_vertex_positions[np.newaxis, np.newaxis]
    non_square_camera_to_image = self.camera_to_image.copy()
    non_square_camera_to_image[0, 0] = 500.0
    non_square_camera_to_image[1, 1] = 600.0
    with self.assertRaisesRegex(NotImplementedError, 'square pixels'):
      gnm_mitsuba.render(
          vertices=vertices,
          triangles=gnm_np.triangles,
          world_to_camera=self.world_to_camera[np.newaxis],
          camera_to_image=non_square_camera_to_image[np.newaxis],
          vertex_normals=gnm_np.compute_vertex_normals(vertices),
          triangle_uvs=gnm_np.triangle_uvs_udim,
          vertex_colors=np.ones_like(vertices),
          image_size=(240, 320),
      )

  def test_skew_raises_error(self):
    """Tests that skew raises an error."""
    gnm_np = self.gnms[_MAINTAINED_MAJOR_GNM_VERSIONS[0]]
    vertices = gnm_np.template_vertex_positions[np.newaxis, np.newaxis]
    skew_camera_to_image = self.camera_to_image.copy()
    skew_camera_to_image[0, 1] = 10.0
    with self.assertRaisesRegex(NotImplementedError, 'zero skew'):
      gnm_mitsuba.render(
          vertices=vertices,
          triangles=gnm_np.triangles,
          world_to_camera=self.world_to_camera[np.newaxis],
          camera_to_image=skew_camera_to_image[np.newaxis],
          vertex_normals=gnm_np.compute_vertex_normals(vertices),
          triangle_uvs=gnm_np.triangle_uvs_udim,
          vertex_colors=np.ones_like(vertices),
          image_size=(240, 320),
      )

  def test_render_reuses_sensor_of_image_size(self):
    """Tests that a reused sensor renders like a newly created one."""
    self.enter_context(mock.patch.dict(gnm_mitsuba._SENSORS, clear=True))
    gnm_np = self.gnms[_MAINTAINED_MAJOR_GNM_VERSIONS[0]]
    vertices = gnm_np.template_vertex_positions[np.newaxis, np.newaxis]
    moved_world_to_camera = self.world_to_camera.copy()
    moved_world_to_camera[0, 3] = 0.05

    def render_frame(
        world_to_camera: npt.NDArray[np.float32],
    ) -> npt.NDArray[np.float32]:
      return gnm_mitsuba.render(
          vertices=vertices,
          triangles=gnm_np.triangles,
          world_to_camera=world_to_camera[np.newaxis],
          camera_to_image=self.camera_to_image[np.newaxis],
          vertex_normals=gnm_np.compute_vertex_normals(vertices),
          triangle_uvs=gnm_np.triangle_uvs_udim,
          vertex_colors=np.ones_like(vertices),
          image_size=(240, 320),
      )

    render_frame(self.world_to_camera)
    reused = render_frame(moved_world_to_camera)
    self.assertLen(gnm_mitsuba._SENSORS, 1)
    self.assertGreater(float(reused.max()), 0.0)
    gnm_mitsuba._SENSORS.clear()
    created = render_frame(moved_world_to_camera)
    np.testing.assert_allclose(reused, created, rtol=1e-5, atol=1e-5)

  def test_render_suspends_gradients(self):
    """Tests that mesh creation and rendering suspend gradient tracking."""
    gnm_np = self.gnms[_MAINTAINED_MAJOR_GNM_VERSIONS[0]]
    vertices = gnm_np.template_vertex_positions[np.newaxis, np.newaxis]
    tracked_value = mi.Float(1.0)
    dr.enable_grad(tracked_value)
    with dr.resume_grad():
      mesh = gnm_mitsuba.create_mitsuba_mesh(
          vertices=gnm_np.template_vertex_positions.astype(np.float32),
          faces=gnm_np.triangles.astype(np.int32),
      )
      mesh_parameters = mi.traverse(mesh)
      for _, parameter in mesh_parameters.items():
        self.assertFalse(dr.grad_enabled(parameter))

      color = gnm_mitsuba.render(
          vertices=vertices,
          triangles=gnm_np.triangles,
          world_to_camera=self.world_to_camera[np.newaxis],
          camera_to_image=self.camera_to_image[np.newaxis],
          vertex_normals=gnm_np.compute_vertex_normals(vertices),
          triangle_uvs=gnm_np.triangle_uvs_udim,
          vertex_colors=np.ones_like(vertices),
          image_size=(60, 80),
      )
      self.assertEqual(color.shape, (1, 80, 60, 3))
      self.assertTrue(dr.grad_enabled(tracked_value))

  def test_prepare_texture_bitmap_scales_uint8(self):
    """Tests that uint8 textures are normalized from [0, 255] to [0.0, 1.0]."""
    uint8_texture = np.full((4, 4, 3), 51, dtype=np.uint8)

    prepared = gnm_mitsuba._prepare_texture_bitmap(
        texture_frame=uint8_texture,
        max_texture_dim=16,
    )
    np.testing.assert_allclose(np.array(prepared), 0.2)

  def test_prepare_texture_bitmap_clips_float_to_unit_range(self):
    """Tests that float textures outside [0.0, 1.0] are clipped."""
    float_texture = np.broadcast_to(
        np.array([-0.5, 0.5, 1.5], dtype=np.float32),
        (2, 2, 3),
    )

    prepared = gnm_mitsuba._prepare_texture_bitmap(
        texture_frame=float_texture,
        max_texture_dim=16,
    )
    np.testing.assert_allclose(
        np.array(prepared),
        np.broadcast_to(np.array([0.0, 0.5, 1.0], dtype=np.float32), (2, 2, 3)),
    )


class GNMMeshRendererTest(parameterized.TestCase):
  """Tests for the stateful GNMMeshRenderer Mitsuba backend."""

  gnm_np: gnm_numpy.GNM

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    if not mi.variant():
      mi.set_variant('cuda_ad_rgb', 'llvm_ad_rgb')
    version = _MAINTAINED_MAJOR_GNM_VERSIONS[0]
    cls.gnm_np = gnm_test_utils.load_gnm(
        gnm_numpy.GNM, version, gnm_numpy.GNMVariant.HEAD
    )

  def setUp(self):
    super().setUp()
    self.world_to_camera = np.eye(4, dtype=np.float32)
    self.world_to_camera[1, 3] = -0.2
    self.world_to_camera[2, 3] = 2.0

    self.camera_to_image = np.array(
        [
            [500.0, 0.0, 120.0, 0.0],
            [0.0, 500.0, 160.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )

  def test_mock_scene_reuse_across_frames(self):
    """Tests that scene and sensor are reused across multiple frames."""
    self.enter_context(mock.patch.dict(gnm_mitsuba._SENSORS, clear=True))
    renderer = gnm_mitsuba.GNMMeshRenderer.from_gnm(self.gnm_np, spp=1)
    mock_loaded = mock.MagicMock()
    mock_loaded.integrator.return_value = None
    mock_params = mock.MagicMock()

    dummy_film = mi.TensorXf(np.ones((64, 64, 4), dtype=np.float32))
    num_active_tiles = sum(
        1
        for corners, _, _ in renderer._tile_geometry.values()
        if corners.size > 0
    )
    base_vertices = self.gnm_np.template_vertex_positions
    animated_vertices = base_vertices + np.arange(3, dtype=np.float32)[
        :, np.newaxis, np.newaxis
    ] * np.array([0.01, 0.0, 0.0], dtype=np.float32)

    with (
        mock.patch.object(
            mi, 'load_dict', return_value=mock_loaded
        ) as mock_load,
        mock.patch.object(
            mi, 'traverse', return_value=mock_params
        ) as mock_traverse,
        mock.patch.object(mi, 'render', return_value=dummy_film) as mock_render,
    ):
      output = renderer.render(
          vertices=animated_vertices,
          world_to_camera=np.broadcast_to(self.world_to_camera, (3, 4, 4)),
          camera_to_image=np.broadcast_to(self.camera_to_image, (3, 4, 4)),
          image_size=(64, 64),
      )
      self.assertEqual(output.image.shape, (3, 64, 64, 3))
      self.assertEqual(output.alpha.shape, (3, 64, 64, 1))

      # Sensor loaded once, BSDFs loaded once per active tile, scene loaded once
      self.assertEqual(mock_load.call_count, 1 + num_active_tiles + 1)
      self.assertEqual(mock_traverse.call_count, 1)
      self.assertEqual(mock_params.update.call_count, 2)
      self.assertEqual(mock_render.call_count, 3)

  def test_update_vertices_skips_unchanged_and_tracks_mutations(self):
    self.enter_context(mock.patch.dict(gnm_mitsuba._SENSORS, clear=True))
    renderer = gnm_mitsuba.GNMMeshRenderer.from_gnm(self.gnm_np, spp=1)
    mock_loaded = mock.MagicMock()
    mock_loaded.integrator.return_value = None
    mock_params = mock.MagicMock()
    dummy_film = mi.TensorXf(np.ones((32, 32, 4), dtype=np.float32))
    vertices = self.gnm_np.template_vertex_positions.copy()

    with (
        mock.patch.object(mi, 'load_dict', return_value=mock_loaded),
        mock.patch.object(mi, 'traverse', return_value=mock_params),
        mock.patch.object(mi, 'render', return_value=dummy_film),
    ):
      # Static vertices across 3 frames: scene built once, zero extra updates.
      renderer.render(
          vertices=np.broadcast_to(vertices, (3, *vertices.shape)),
          world_to_camera=np.broadcast_to(self.world_to_camera, (3, 4, 4)),
          camera_to_image=np.broadcast_to(self.camera_to_image, (3, 4, 4)),
          image_size=(32, 32),
      )
      self.assertEqual(mock_params.update.call_count, 0)

      # Direct call with identical vertices is also a no-op.
      renderer.update_vertices(vertices)
      self.assertEqual(mock_params.update.call_count, 0)

      # Mutating the caller buffer in-place must still trigger an update.
      vertices += 0.01
      renderer.update_vertices(vertices)
      self.assertEqual(mock_params.update.call_count, 1)

      # Passing explicit normals must also trigger an update.
      normals = gnm_numpy.compute_vertex_normals(vertices, renderer.triangles)
      renderer.update_vertices(vertices, vertex_normals=normals)
      self.assertEqual(mock_params.update.call_count, 2)

    renderer.close()

  def test_update_vertices_legacy_api_uploads_numpy_normals(self):
    renderer = gnm_mitsuba.GNMMeshRenderer.from_gnm(self.gnm_np, spp=1)
    vertices = self.gnm_np.template_vertex_positions.astype(np.float32)
    renderer.update_vertices(vertices)
    mock_scene_params = mock.MagicMock()
    renderer._scene_params = mock_scene_params
    vertices = vertices + 0.01

    with mock.patch.object(gnm_mitsuba, 'MITSUBA_USE_LEGACY_MESH_API', True):
      renderer.update_vertices(vertices)

    uploads = dict(
        call.args for call in mock_scene_params.__setitem__.call_args_list
    )
    vertex_ids = renderer._welded_tiles[renderer._active_tiles[0]].vertex_ids
    normals = gnm_numpy.compute_vertex_normals(vertices, renderer.triangles)
    np.testing.assert_allclose(
        uploads['mesh_0.vertex_positions'], np.ravel(vertices[vertex_ids])
    )
    np.testing.assert_allclose(
        uploads['mesh_0.vertex_normals'],
        np.ravel(normals[vertex_ids]),
        atol=1e-6,
    )
    mock_scene_params.update.assert_called_once()
    renderer.close()

  @absltest.skipIf(
      gnm_mitsuba.MITSUBA_USE_LEGACY_MESH_API,
      'Requires the Mitsuba 3.10 mesh API.',
  )
  def test_scene_meshes_share_positions_across_corners(self):
    renderer = gnm_mitsuba.GNMMeshRenderer.from_gnm(self.gnm_np, spp=1)
    renderer.update_vertices(self.gnm_np.template_vertex_positions)
    assert renderer._scene is not None
    meshes = renderer._scene.shapes()
    # Every rendered GNM vertex is uploaded once, and corners sharing a vertex
    # and UV share a mesh vertex.
    self.assertEqual(
        sum(mesh.position_count() for mesh in meshes),
        np.unique(renderer.triangles).size,
    )
    self.assertLess(
        sum(mesh.vertex_count() for mesh in meshes), renderer.triangles.size
    )
    renderer.close()

  def test_generated_normals_match_explicit_gnm_normals(self):
    vertices, world_to_camera, camera_to_image = (
        render_common.resolve_gnm_camera_and_vertices(
            self.gnm_np, image_size=(64, 64)
        )
    )
    renderer = gnm_mitsuba.GNMMeshRenderer.from_gnm(self.gnm_np, spp=1)
    render_kwargs = {
        'vertices': vertices,
        'world_to_camera': world_to_camera,
        'camera_to_image': camera_to_image,
        'image_size': (64, 64),
    }
    gnm_normals = gnm_numpy.compute_vertex_normals(vertices, renderer.triangles)
    flat_normals = np.broadcast_to(
        np.array([1.0, 0.0, 0.0], dtype=np.float32), vertices.shape
    )
    generated = renderer.render(**render_kwargs).image.astype(np.float32)
    explicit = renderer.render(
        **render_kwargs, vertex_normals=gnm_normals
    ).image.astype(np.float32)
    flat = renderer.render(
        **render_kwargs, vertex_normals=flat_normals
    ).image.astype(np.float32)
    # Dropping explicit normals on a reused renderer regenerates them.
    regenerated = renderer.render(**render_kwargs).image.astype(np.float32)
    self.assertLess(np.mean(np.abs(generated - explicit)) / 255.0, 0.005)
    self.assertGreater(np.mean(np.abs(generated - flat)) / 255.0, 0.01)
    np.testing.assert_array_equal(regenerated, generated)
    renderer.close()

  def test_shared_tile_vertices_fall_back_to_numpy_normals(self):
    vertices, world_to_camera, camera_to_image = (
        render_common.resolve_gnm_camera_and_vertices(
            self.gnm_np, image_size=(32, 32)
        )
    )
    renderer = gnm_mitsuba.GNMMeshRenderer.from_gnm(self.gnm_np, spp=1)
    # Move every other triangle one UDIM tile to the right, so that vertices
    # shared by neighboring triangles end up in two tiles.
    triangle_uvs = renderer.triangle_uvs.copy()
    triangle_uvs[::2, :, 0] += 1.0
    common_kwargs = {
        'world_to_camera': world_to_camera,
        'camera_to_image': camera_to_image,
        'image_size': (32, 32),
        'triangle_uvs': triangle_uvs,
    }
    for frame_vertices in (vertices, vertices + 0.01):
      explicit_normals = gnm_numpy.compute_vertex_normals(
          frame_vertices, renderer.triangles
      )
      auto_image = renderer.render(
          vertices=frame_vertices, **common_kwargs
      ).image
      explicit_image = renderer.render(
          vertices=frame_vertices,
          vertex_normals=explicit_normals,
          **common_kwargs,
      ).image
      np.testing.assert_array_equal(auto_image, explicit_image)
    renderer.close()

  def test_spp_antialiasing_preserves_fractional_alpha_without_dark_halo(self):
    vertices, world_to_camera, camera_to_image = (
        render_common.resolve_gnm_camera_and_vertices(
            self.gnm_np, image_size=(64, 64)
        )
    )
    renderer = gnm_mitsuba.GNMMeshRenderer.from_gnm(
        self.gnm_np,
        texture=None,
        multisample_antialiasing=1,
        vertex_colors=np.ones_like(vertices, dtype=np.float32),
        include_shading=False,
        spp=4,
    )
    output = renderer.render(
        vertices=vertices,
        world_to_camera=world_to_camera,
        camera_to_image=camera_to_image,
        image_size=(64, 64),
    )
    # Silhouette pixels must have fractional alpha (not binarized to {0, 1}).
    fractional_mask = (output.alpha > 0.0) & (output.alpha < 1.0)
    self.assertTrue(np.any(fractional_mask))
    # Unshaded white mesh over white background must stay white at edges.
    composited = output.composite(background=1.0, dtype=np.float32)
    np.testing.assert_allclose(composited, 1.0, atol=1e-2)
    renderer.close()

  def test_real_render_multi_frame(self):
    """Tests real Mitsuba rendering on multiple frames."""
    self.assertEqual(
        gnm_mitsuba.GNMMeshRenderer._progress_bar_desc, 'Rendering (Mitsuba)'
    )
    renderer = gnm_mitsuba.GNMMeshRenderer.from_gnm(self.gnm_np, spp=1)
    output = renderer.render(
        vertices=np.broadcast_to(
            self.gnm_np.template_vertex_positions,
            (2, *self.gnm_np.template_vertex_positions.shape),
        ),
        world_to_camera=np.broadcast_to(self.world_to_camera, (2, 4, 4)),
        camera_to_image=np.broadcast_to(self.camera_to_image, (2, 4, 4)),
        image_size=(64, 64),
    )
    self.assertIsInstance(output, render_common.MeshRenderOutput)
    self.assertEqual(output.image.shape, (2, 64, 64, 3))
    self.assertEqual(output.alpha.shape, (2, 64, 64, 1))
    self.assertEqual(output.image.dtype, np.uint8)
    self.assertEqual(output.alpha.dtype, np.float32)

  def test_update_camera_in_place_and_reload_on_resize(self):
    """Tests that update_camera updates in-place or reloads on size change."""
    self.enter_context(mock.patch.dict(gnm_mitsuba._SENSORS, clear=True))
    renderer = gnm_mitsuba.GNMMeshRenderer.from_gnm(self.gnm_np, spp=1)
    # Initial camera load at 64x64
    renderer.update_camera(
        world_to_camera=self.world_to_camera,
        camera_to_image=self.camera_to_image,
        image_size=(64, 64),
    )
    initial_sensor = renderer._sensor
    self.assertIsNotNone(initial_sensor)
    self.assertIsNone(renderer._sensor_params)

    # In-place camera update with same image size preserves sensor object
    modified_w2c = self.world_to_camera.copy()
    modified_w2c[0, 3] = 0.1
    renderer.update_camera(
        world_to_camera=modified_w2c,
        camera_to_image=self.camera_to_image,
        image_size=(64, 64),
    )
    self.assertIs(renderer._sensor, initial_sensor)
    self.assertIsNotNone(renderer._sensor_params)

    # Changing image size reloads sensor
    renderer.update_camera(
        world_to_camera=self.world_to_camera,
        camera_to_image=self.camera_to_image,
        image_size=(32, 32),
    )
    self.assertIsNot(renderer._sensor, initial_sensor)
    self.assertIsNone(renderer._sensor_params)
    self.assertEqual(renderer._cached_image_size, (32, 32))

    # Resizing back to 64x64 reuses the shared 64x64 sensor.
    renderer.update_camera(
        world_to_camera=self.world_to_camera,
        camera_to_image=self.camera_to_image,
        image_size=(64, 64),
    )
    self.assertIs(renderer._sensor, initial_sensor)
    self.assertIsNotNone(renderer._sensor_params)
    self.assertEqual(renderer._cached_image_size, (64, 64))
    renderer.close()

  def test_update_frame_appearance_in_place(self):
    """Tests that _update_frame_appearance updates scene parameters in-place."""
    renderer = gnm_mitsuba.GNMMeshRenderer.from_gnm(self.gnm_np, spp=1)
    renderer.render(
        vertices=self.gnm_np.template_vertex_positions,
        world_to_camera=self.world_to_camera,
        camera_to_image=self.camera_to_image,
        image_size=(32, 32),
        vertex_colors=np.ones_like(self.gnm_np.template_vertex_positions),
    )
    initial_scene = renderer._scene
    self.assertIsNotNone(initial_scene)

    updated_colors = np.ones_like(self.gnm_np.template_vertex_positions) * 0.5
    updated_textures = {
        int(render_common.SKIN_UDIM_TILE): np.full(
            (8, 8, 3), 128, dtype=np.uint8
        )
    }
    renderer._update_frame_appearance(
        vertex_colors=updated_colors,
        frame_textures=updated_textures,
    )
    # Scene should NOT be invalidated or reset to None
    self.assertIs(renderer._scene, initial_scene)
    self.assertIsNotNone(renderer._scene_params)
    renderer.close()

  @parameterized.named_parameters(
      ('modern_api', False),
      ('legacy_api', True),
  )
  def test_update_frame_appearance_legacy_and_modern_api(
      self, use_legacy_api: bool
  ):
    """Tests _update_frame_appearance under both modern and legacy APIs."""
    renderer = gnm_mitsuba.GNMMeshRenderer.from_gnm(self.gnm_np, spp=1)
    renderer.render(
        vertices=self.gnm_np.template_vertex_positions,
        world_to_camera=self.world_to_camera,
        camera_to_image=self.camera_to_image,
        image_size=(32, 32),
        vertex_colors=np.ones_like(self.gnm_np.template_vertex_positions),
    )
    initial_scene = renderer._scene
    updated_colors = np.ones_like(self.gnm_np.template_vertex_positions) * 0.7

    mock_scene_params = mock.MagicMock()
    renderer._scene_params = mock_scene_params
    with mock.patch.object(
        gnm_mitsuba, 'MITSUBA_USE_LEGACY_MESH_API', use_legacy_api
    ):
      renderer._update_frame_appearance(
          vertex_colors=updated_colors,
      )
    mock_scene_params.update.assert_called_once()
    # The legacy API takes flat NumPy buffers, the modern API Mitsuba tensors.
    uploaded_colors = mock_scene_params.__setitem__.call_args.args[1]
    self.assertEqual(isinstance(uploaded_colors, np.ndarray), use_legacy_api)
    vertex_ids = renderer._welded_tiles[renderer._active_tiles[-1]].vertex_ids
    np.testing.assert_allclose(
        np.ravel(np.asarray(uploaded_colors)),
        np.ravel(updated_colors[vertex_ids]),
    )
    self.assertIs(renderer._scene, initial_scene)
    renderer.close()

  def test_update_triangles(self):
    """Tests updating triangles: no-op, in-place, and invalidation."""
    renderer = gnm_mitsuba.GNMMeshRenderer.from_gnm(self.gnm_np, spp=1)
    no_eye_exteriors, no_eye_exteriors_uvs = (
        render_common.resolve_gnm_triangles(self.gnm_np, '~eye_exteriors')
    )
    no_teeth, no_teeth_uvs = render_common.resolve_gnm_triangles(
        self.gnm_np, ('~eye_exteriors', '-teeth')
    )
    # Updating triangles before scene initialization returns early cleanly.
    renderer.update_triangles(no_teeth, no_teeth_uvs)
    self.assertIsNone(renderer._scene)

    # Render once to initialize scene and sensor.
    renderer.render(
        vertices=self.gnm_np.template_vertex_positions,
        world_to_camera=self.world_to_camera,
        camera_to_image=self.camera_to_image,
        image_size=(32, 32),
        triangles=no_eye_exteriors,
        triangle_uvs=no_eye_exteriors_uvs,
    )
    initial_scene = renderer._scene
    self.assertIsNotNone(initial_scene)

    # Identical triangles should be a no-op and preserve scene.
    renderer.update_triangles(no_eye_exteriors, no_eye_exteriors_uvs)
    self.assertIs(renderer._scene, initial_scene)

    # Updating triangles invalidates the scene so it gets reconstructed.
    renderer.update_triangles(no_teeth, no_teeth_uvs)
    np.testing.assert_array_equal(renderer.triangles, no_teeth)
    np.testing.assert_array_equal(renderer.triangle_uvs, no_teeth_uvs)
    self.assertIsNone(renderer._scene)
    self.assertIsNone(renderer._scene_params)

  def test_render_uninitialized_raises_error(self):
    """Tests that _render_single_frame raises RuntimeError before init."""
    renderer = gnm_mitsuba.GNMMeshRenderer.from_gnm(self.gnm_np, spp=1)
    with self.assertRaises(RuntimeError):
      renderer._render_single_frame(width=32, height=32)

  def test_render_msaa_and_custom_textures(self):
    """Tests rendering with MSAA, no texture, and 4D texture dictionary."""
    renderer_no_texture = gnm_mitsuba.GNMMeshRenderer.from_gnm(
        self.gnm_np,
        texture=None,
        multisample_antialiasing=2,
        spp=1,
    )
    renderer_no_texture.update_vertices(self.gnm_np.template_vertex_positions)
    output_no_texture = renderer_no_texture.render(
        vertices=self.gnm_np.template_vertex_positions,
        world_to_camera=self.world_to_camera,
        camera_to_image=self.camera_to_image,
        image_size=(32, 32),
    )
    self.assertEqual(output_no_texture.image.shape, (32, 32, 3))
    renderer_no_texture.close()

    batched_texture = {
        render_common.SKIN_UDIM_TILE: np.ones((1, 8, 8, 3), dtype=np.float32)
    }
    renderer_batched_texture = gnm_mitsuba.GNMMeshRenderer.from_gnm(
        self.gnm_np,
        texture=batched_texture,
        spp=1,
    )
    output_batched_texture = renderer_batched_texture.render(
        vertices=self.gnm_np.template_vertex_positions,
        world_to_camera=self.world_to_camera,
        camera_to_image=self.camera_to_image,
        image_size=(32, 32),
    )
    self.assertEqual(output_batched_texture.image.shape, (1, 32, 32, 3))
    renderer_batched_texture.close()

  def test_per_frame_textures_replace_cached_bitmaps_with_spp(self):
    # With spp=4, bitmaps are cached at a sqrt(spp)-scaled resolution, which
    # texture updates must evict.
    vertices, world_to_camera, camera_to_image = (
        render_common.resolve_gnm_camera_and_vertices(
            self.gnm_np, image_size=(32, 32)
        )
    )
    dark_then_bright = np.stack([
        np.full((8, 8, 3), 0.1, dtype=np.float32),
        np.full((8, 8, 3), 0.9, dtype=np.float32),
    ])
    renderer = gnm_mitsuba.GNMMeshRenderer.from_gnm(
        self.gnm_np,
        texture={render_common.SKIN_UDIM_TILE: dark_then_bright},
        include_shading=False,
        spp=4,
    )

    output = renderer.render(
        vertices=vertices,
        world_to_camera=world_to_camera,
        camera_to_image=camera_to_image,
        image_size=(32, 32),
    )

    dark_frame, bright_frame = output.image.astype(np.float32)
    self.assertGreater(bright_frame.mean(), 2.0 * dark_frame.mean())
    renderer.close()

  def test_close_clears_resources(self):
    """Tests that close() clears cached scene, sensor, and params."""
    renderer = gnm_mitsuba.GNMMeshRenderer.from_gnm(self.gnm_np, spp=1)
    renderer.render(
        vertices=self.gnm_np.template_vertex_positions,
        world_to_camera=self.world_to_camera,
        camera_to_image=self.camera_to_image,
        image_size=(32, 32),
    )
    modified_w2c = self.world_to_camera.copy()
    modified_w2c[0, 3] = 0.2
    renderer.update_camera(
        world_to_camera=modified_w2c,
        camera_to_image=self.camera_to_image,
        image_size=(32, 32),
    )
    self.assertIsNotNone(renderer._scene)
    self.assertIsNotNone(renderer._sensor)
    self.assertIsNotNone(renderer._sensor_params)

    renderer.close()
    self.assertIsNone(renderer._scene)
    self.assertIsNone(renderer._scene_params)
    self.assertIsNone(renderer._sensor)
    self.assertIsNone(renderer._sensor_params)
    self.assertIsNone(renderer._light_direction)
    self.assertIsNone(renderer._cached_vertices)
    self.assertIsNone(renderer._cached_normals)
    self.assertIsNone(renderer._cached_world_to_camera)
    self.assertIsNone(renderer._cached_camera_to_image)
    self.assertIsNone(renderer._cached_image_size)
    self.assertEmpty(renderer._cached_bitmaps)
    self.assertEqual(renderer._mesh_keys, ())
    self.assertEqual(renderer._active_tiles, ())

  def test_shared_sensor_across_renderers(self):
    """Tests that alternating renderers share a sensor without stale cameras."""
    self.enter_context(mock.patch.dict(gnm_mitsuba._SENSORS, clear=True))
    renderer_a = gnm_mitsuba.GNMMeshRenderer.from_gnm(self.gnm_np, spp=1)
    renderer_b = gnm_mitsuba.GNMMeshRenderer.from_gnm(self.gnm_np, spp=1)
    camera_to_image_32 = np.array(
        [
            [60.0, 0.0, 16.0, 0.0],
            [0.0, 60.0, 16.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    moved_world_to_camera = self.world_to_camera.copy()
    moved_world_to_camera[0, 3] = 0.2
    vertices = self.gnm_np.template_vertex_positions

    first_a = renderer_a.render(
        vertices=vertices,
        world_to_camera=self.world_to_camera,
        camera_to_image=camera_to_image_32,
        image_size=(32, 32),
    )
    output_b = renderer_b.render(
        vertices=vertices,
        world_to_camera=moved_world_to_camera,
        camera_to_image=camera_to_image_32,
        image_size=(32, 32),
    )
    second_a = renderer_a.render(
        vertices=vertices,
        world_to_camera=self.world_to_camera,
        camera_to_image=camera_to_image_32,
        image_size=(32, 32),
    )
    self.assertIs(renderer_a._sensor, renderer_b._sensor)
    self.assertFalse(np.array_equal(first_a.image, output_b.image))
    np.testing.assert_array_equal(first_a.image, second_a.image)


if __name__ == '__main__':
  absltest.main()
