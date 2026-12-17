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

import unittest.mock

from absl.testing import absltest
from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter.visualization import mesh as mesh_viz
from gnm.shape.visualization import render_common
from gnm.shape.visualization import render_gnm_mitsuba
import mitsuba as mi
import numpy as np


class GNMMeshRendererTest(absltest.TestCase):

  def setUp(self) -> None:
    super().setUp()
    if not mi.variant():
      mi.set_variant("cuda_ad_rgb", "llvm_ad_rgb")
    self.enterContext(
        unittest.mock.patch.dict(
            render_gnm_mitsuba.gnm_mitsuba._SENSORS, clear=True
        )
    )
    self.canvas_height = 64
    self.canvas_width = 64
    self.base_image = np.zeros(
        (self.canvas_height, self.canvas_width, 3), dtype=np.uint8
    )
    self.camera = camera_module.Camera.create(
        image_size=(self.canvas_width, self.canvas_height),
        focal_length=(100.0, 100.0),
        principal_point=(32.0, 32.0),
    )

    self.num_vertices = 10
    self.sample_vertices = np.zeros((self.num_vertices, 3), dtype=np.float32)
    self.sample_faces = np.array([[0, 1, 2], [1, 2, 3]], dtype=np.int32)
    self.sample_triangle_uvs = np.full((2, 3, 2), 0.5, dtype=np.float32)
    self.sample_uvs = np.zeros((self.num_vertices, 2), dtype=np.float32)

    self.fake_gnm_np = unittest.mock.MagicMock()
    self.fake_gnm_np.mesh_component_names = ["head"]
    self.fake_gnm_np.triangle_indices_for_group.return_value = np.array(
        [0, 1], dtype=np.int32
    )
    self.fake_gnm_np.triangles = self.sample_faces
    self.fake_gnm_np.triangle_uvs_udim = self.sample_triangle_uvs
    self.fake_gnm_np.vertex_uvs = self.sample_uvs
    self.fake_gnm_np.compute_vertex_normals.side_effect = np.zeros_like

  def _patch_create_mitsuba_mesh(self) -> None:
    self.enterContext(
        unittest.mock.patch.object(
            render_gnm_mitsuba.gnm_mitsuba,
            "create_mitsuba_mesh",
            return_value=unittest.mock.MagicMock(),
        )
    )

  @unittest.mock.patch(
      "gnm.shape.visualization.vertex_colors.get_vertex_colors"
  )
  @unittest.mock.patch("gnm.shape.visualization.render_common.load_texture")
  @unittest.mock.patch("mitsuba.render")
  @unittest.mock.patch("mitsuba.load_dict")
  @unittest.mock.patch("mitsuba.traverse")
  def test_render_single_frame(
      self,
      mock_traverse: unittest.mock.MagicMock,
      mock_load_dict: unittest.mock.MagicMock,
      mock_render: unittest.mock.MagicMock,
      mock_load_texture: unittest.mock.MagicMock,
      mock_get_vertex_colors: unittest.mock.MagicMock,
  ) -> None:
    mock_get_vertex_colors.return_value = np.ones(
        (self.num_vertices, 3), dtype=np.float32
    )
    mock_load_texture.return_value = {
        1001: np.ones((16, 16, 3), dtype=np.uint8)
    }

    mock_scene = unittest.mock.MagicMock()
    mock_sensor = unittest.mock.MagicMock()
    mock_load_dict.side_effect = [
        mock_sensor,
        unittest.mock.MagicMock(),
        mock_scene,
    ]
    mock_scene_params = unittest.mock.MagicMock()
    mock_traverse.return_value = mock_scene_params

    self._patch_create_mitsuba_mesh()
    renderer = mesh_viz.GNMMeshRenderer.from_gnm(gnm_np=self.fake_gnm_np)

    # Default MSAA=2 RGBA film output: shape (height * 2, width * 2, 4)
    fake_film = mi.TensorXf(
        np.ones(
            (self.canvas_height * 2, self.canvas_width * 2, 4),
            dtype=np.float32,
        )
    )
    mock_render.return_value = fake_film

    rendered = renderer.render(
        vertices=self.sample_vertices,
        camera=self.camera,
        verbose=False,
    )

    self.assertIsInstance(rendered, render_common.MeshRenderOutput)
    self.assertEqual(
        rendered.image.shape, (self.canvas_height, self.canvas_width, 3)
    )
    self.assertEqual(rendered.image.dtype, np.uint8)
    self.assertEqual(
        rendered.alpha.shape, (self.canvas_height, self.canvas_width, 1)
    )
    self.assertEqual(rendered.alpha.dtype, np.float32)
    mock_render.assert_called_once()

  @unittest.mock.patch(
      "gnm.shape.visualization.vertex_colors.get_vertex_colors"
  )
  @unittest.mock.patch("gnm.shape.visualization.render_common.load_texture")
  @unittest.mock.patch("mitsuba.render")
  @unittest.mock.patch("mitsuba.load_dict")
  @unittest.mock.patch("mitsuba.traverse")
  def test_render_multi_frame_reuses_scene_and_sensor(
      self,
      mock_traverse: unittest.mock.MagicMock,
      mock_load_dict: unittest.mock.MagicMock,
      mock_render: unittest.mock.MagicMock,
      mock_load_texture: unittest.mock.MagicMock,
      mock_get_vertex_colors: unittest.mock.MagicMock,
  ) -> None:
    mock_get_vertex_colors.return_value = np.ones(
        (self.num_vertices, 3), dtype=np.float32
    )
    mock_load_texture.return_value = {
        1001: np.ones((16, 16, 3), dtype=np.uint8)
    }

    mock_scene = unittest.mock.MagicMock()
    mock_sensor = unittest.mock.MagicMock()
    mock_load_dict.side_effect = [
        mock_sensor,
        unittest.mock.MagicMock(),
        mock_scene,
    ]
    mock_scene_params = unittest.mock.MagicMock()
    mock_traverse.return_value = mock_scene_params

    self._patch_create_mitsuba_mesh()
    renderer = mesh_viz.GNMMeshRenderer.from_gnm(gnm_np=self.fake_gnm_np)

    num_frames = 3
    fake_film = mi.TensorXf(
        np.ones(
            (self.canvas_height * 2, self.canvas_width * 2, 4),
            dtype=np.float32,
        )
    )
    mock_render.return_value = fake_film

    batched_vertices = np.zeros(
        (num_frames, self.num_vertices, 3), dtype=np.float32
    )

    rendered = renderer.render(
        vertices=batched_vertices,
        camera=self.camera,
        verbose=False,
    )

    self.assertIsInstance(rendered, render_common.MeshRenderOutput)
    self.assertEqual(
        rendered.image.shape,
        (num_frames, self.canvas_height, self.canvas_width, 3),
    )
    self.assertEqual(rendered.image.dtype, np.uint8)
    self.assertEqual(
        rendered.alpha.shape,
        (num_frames, self.canvas_height, self.canvas_width, 1),
    )
    self.assertEqual(rendered.alpha.dtype, np.float32)
    # Sensor loaded once, BSDF loaded once, Scene loaded once
    self.assertEqual(mock_load_dict.call_count, 3)
    # Traverse called once during scene initialization
    mock_traverse.assert_called_once_with(mock_scene)
    # Render called once per frame
    self.assertEqual(mock_render.call_count, num_frames)
    # Parameters updated in-place across frames: 2 updates (frame 1 and frame 2)
    self.assertEqual(mock_scene_params.update.call_count, num_frames - 1)

  @unittest.mock.patch(
      "gnm.shape.visualization.vertex_colors.get_vertex_colors"
  )
  @unittest.mock.patch("gnm.shape.visualization.render_common.load_texture")
  @unittest.mock.patch("mitsuba.load_dict")
  @unittest.mock.patch("mitsuba.traverse")
  def test_update_vertices_and_update_camera(
      self,
      mock_traverse: unittest.mock.MagicMock,
      mock_load_dict: unittest.mock.MagicMock,
      mock_load_texture: unittest.mock.MagicMock,
      mock_get_vertex_colors: unittest.mock.MagicMock,
  ) -> None:
    mock_get_vertex_colors.return_value = np.ones(
        (self.num_vertices, 3), dtype=np.float32
    )
    mock_load_texture.return_value = {
        1001: np.ones((16, 16, 3), dtype=np.uint8)
    }

    mock_sensor = unittest.mock.MagicMock()
    mock_scene = unittest.mock.MagicMock()
    mock_load_dict.side_effect = [
        mock_sensor,
        unittest.mock.MagicMock(),
        mock_scene,
    ]
    mock_scene_params = unittest.mock.MagicMock()
    mock_traverse.return_value = mock_scene_params

    self._patch_create_mitsuba_mesh()
    renderer = mesh_viz.GNMMeshRenderer.from_gnm(gnm_np=self.fake_gnm_np)

    # First camera update creates sensor
    renderer.update_camera(self.camera)
    self.assertEqual(mock_load_dict.call_count, 1)

    # Calling with identical arguments reuses sensor without reloading
    renderer.update_camera(self.camera)
    self.assertEqual(mock_load_dict.call_count, 1)

    # First vertex update creates scene (loads BSDF and scene)
    renderer.update_vertices(self.sample_vertices)
    self.assertEqual(mock_load_dict.call_count, 3)
    mock_traverse.assert_called_once_with(mock_scene)
    self.assertEqual(mock_scene_params.update.call_count, 0)

    # Subsequent vertex update updates in-place via scene_params
    new_vertices = self.sample_vertices + 1.0
    renderer.update_vertices(new_vertices)
    self.assertEqual(mock_scene_params.update.call_count, 1)

  @unittest.mock.patch(
      "gnm.shape.visualization.vertex_colors.get_vertex_colors"
  )
  @unittest.mock.patch("gnm.shape.visualization.render_common.load_texture")
  def test_render_multi_frame_real_mitsuba_scene(
      self,
      mock_load_texture: unittest.mock.MagicMock,
      mock_get_vertex_colors: unittest.mock.MagicMock,
  ) -> None:
    mock_get_vertex_colors.return_value = np.ones(
        (self.num_vertices, 3), dtype=np.float32
    )
    mock_load_texture.return_value = {
        1001: np.ones((16, 16, 3), dtype=np.uint8)
    }

    prior_variant = mi.variant()
    mi.set_variant("llvm_ad_rgb")
    if prior_variant and prior_variant != "llvm_ad_rgb":
      self.addCleanup(mi.set_variant, prior_variant)

    renderer = mesh_viz.GNMMeshRenderer.from_gnm(gnm_np=self.fake_gnm_np, spp=1)
    self.addCleanup(renderer.close)

    frame_0_vertices = np.array(
        [
            [-0.1, -0.1, 1.0],
            [0.1, -0.1, 1.0],
            [0.0, 0.1, 1.0],
            [0.1, 0.1, 1.0],
            *([[0.0, 0.0, 1.0]] * (self.num_vertices - 4)),
        ],
        dtype=np.float32,
    )
    frame_1_vertices = frame_0_vertices + np.array(
        [0.05, -0.02, 0.0], dtype=np.float32
    )
    batched_vertices = np.stack([frame_0_vertices, frame_1_vertices], axis=0)

    rendered = renderer.render(
        vertices=batched_vertices,
        camera=self.camera,
        verbose=False,
    )

    self.assertIsInstance(rendered, render_common.MeshRenderOutput)
    self.assertEqual(
        rendered.image.shape, (2, self.canvas_height, self.canvas_width, 3)
    )
    self.assertEqual(rendered.image.dtype, np.uint8)
    self.assertEqual(
        rendered.alpha.shape, (2, self.canvas_height, self.canvas_width, 1)
    )
    self.assertEqual(rendered.alpha.dtype, np.float32)

  @unittest.mock.patch(
      "gnm.shape.visualization.vertex_colors.get_vertex_colors"
  )
  @unittest.mock.patch("gnm.shape.visualization.render_common.load_texture")
  @unittest.mock.patch("mitsuba.render")
  @unittest.mock.patch("mitsuba.load_dict")
  @unittest.mock.patch("mitsuba.traverse")
  def test_render_msaa_alpha_and_on_the_fly_composite(
      self,
      mock_traverse: unittest.mock.MagicMock,
      mock_load_dict: unittest.mock.MagicMock,
      mock_render: unittest.mock.MagicMock,
      mock_load_texture: unittest.mock.MagicMock,
      mock_get_vertex_colors: unittest.mock.MagicMock,
  ) -> None:
    mock_get_vertex_colors.return_value = np.ones(
        (self.num_vertices, 3), dtype=np.float32
    )
    mock_load_texture.return_value = {
        1001: np.ones((16, 16, 3), dtype=np.uint8)
    }

    mock_scene = unittest.mock.MagicMock()
    mock_sensor = unittest.mock.MagicMock()
    mock_load_dict.side_effect = [
        mock_sensor,
        unittest.mock.MagicMock(),
        mock_scene,
    ]
    mock_scene_params = unittest.mock.MagicMock()
    mock_traverse.return_value = mock_scene_params

    self._patch_create_mitsuba_mesh()
    renderer = mesh_viz.GNMMeshRenderer.from_gnm(
        gnm_np=self.fake_gnm_np, multisample_antialiasing=2
    )

    render_height = self.canvas_height * 2
    render_width = self.canvas_width * 2
    film_np = np.zeros((render_height, render_width, 4), dtype=np.float32)
    film_np[..., 1] = 1.0
    film_np[:, 0::2, 3] = 1.0
    mock_render.return_value = mi.TensorXf(film_np)

    rendered = renderer.render(
        vertices=self.sample_vertices,
        camera=self.camera,
        verbose=False,
    )

    self.assertIsInstance(rendered, render_common.MeshRenderOutput)
    self.assertEqual(
        rendered.image.shape, (self.canvas_height, self.canvas_width, 3)
    )
    self.assertEqual(
        rendered.alpha.shape, (self.canvas_height, self.canvas_width, 1)
    )
    np.testing.assert_allclose(rendered.alpha, 0.5, atol=1e-5)
    np.testing.assert_allclose(
        rendered.image,
        np.broadcast_to(
            np.array([0, 255, 0], dtype=np.uint8),
            (self.canvas_height, self.canvas_width, 3),
        ),
        atol=1,
    )

    red_background = np.broadcast_to(
        np.array([255, 0, 0], dtype=np.uint8),
        (self.canvas_height, self.canvas_width, 3),
    )
    composited_full = rendered.composite(background=red_background, alpha=1.0)
    self.assertEqual(
        composited_full.shape, (self.canvas_height, self.canvas_width, 3)
    )
    self.assertEqual(composited_full.dtype, np.uint8)
    np.testing.assert_allclose(
        composited_full[0, 0], np.array([127, 127, 0], dtype=np.uint8), atol=1
    )

    composited_half = rendered.composite(background=red_background, alpha=0.5)
    np.testing.assert_allclose(
        composited_half[0, 0], np.array([191, 63, 0], dtype=np.uint8), atol=1
    )

  def test_mesh_render_output_composite_default_background(self) -> None:
    fg_image = np.full(
        (self.canvas_height, self.canvas_width, 3), 200, dtype=np.uint8
    )
    alpha_mask = np.full(
        (self.canvas_height, self.canvas_width, 1), 0.5, dtype=np.float32
    )
    render_output = render_common.MeshRenderOutput(
        image=fg_image, alpha=alpha_mask
    )
    composited = render_output.composite(background=(0.15, 0.15, 0.15))
    self.assertEqual(
        composited.shape, (self.canvas_height, self.canvas_width, 3)
    )
    self.assertEqual(composited.dtype, np.uint8)
    expected_f32 = (200.0 / 255.0) * 0.5 + 0.15 * 0.5
    expected_uint8 = int(np.clip(expected_f32 * 255.0, 0.0, 255.0))
    np.testing.assert_allclose(composited[0, 0], expected_uint8, atol=1)

  @unittest.mock.patch(
      "gnm.shape.visualization.vertex_colors.get_vertex_colors"
  )
  @unittest.mock.patch("gnm.shape.visualization.render_common.load_texture")
  @unittest.mock.patch("mitsuba.load_dict")
  @unittest.mock.patch("mitsuba.traverse")
  def test_update_triangles_identical_is_noop(
      self,
      mock_traverse: unittest.mock.MagicMock,
      mock_load_dict: unittest.mock.MagicMock,
      mock_load_texture: unittest.mock.MagicMock,
      mock_get_vertex_colors: unittest.mock.MagicMock,
  ) -> None:
    mock_get_vertex_colors.return_value = np.ones(
        (self.num_vertices, 3), dtype=np.float32
    )
    mock_load_texture.return_value = {
        1001: np.ones((16, 16, 3), dtype=np.uint8)
    }
    mock_scene = unittest.mock.MagicMock()
    mock_load_dict.side_effect = [
        unittest.mock.MagicMock(),  # BSDF
        mock_scene,
    ]
    mock_scene_params = unittest.mock.MagicMock()
    mock_traverse.return_value = mock_scene_params

    self._patch_create_mitsuba_mesh()
    renderer = mesh_viz.GNMMeshRenderer.from_gnm(gnm_np=self.fake_gnm_np)
    renderer.update_vertices(self.sample_vertices)
    self.assertIsNotNone(renderer._renderer._scene)
    self.assertEqual(mock_scene_params.update.call_count, 0)

    # Calling update_triangles with identical triangles
    renderer.update_triangles(self.sample_faces, self.sample_triangle_uvs)
    self.assertEqual(mock_scene_params.update.call_count, 0)
    self.assertIs(renderer._renderer._scene, mock_scene)

    # Calling update_triangles with another set of triangles
    renderer.update_triangles(
        self.sample_faces[:1], self.sample_triangle_uvs[:1]
    )
    np.testing.assert_array_equal(
        renderer._renderer.triangles, self.sample_faces[:1]
    )
    np.testing.assert_array_equal(
        renderer._renderer.triangle_uvs, self.sample_triangle_uvs[:1]
    )

  @unittest.mock.patch(
      "gnm.shape.visualization.vertex_colors.get_vertex_colors"
  )
  @unittest.mock.patch("gnm.shape.visualization.render_common.load_texture")
  @unittest.mock.patch("mitsuba.load_dict")
  @unittest.mock.patch("mitsuba.traverse")
  def test_update_triangles_invalidates_and_rebuilds_scene(
      self,
      mock_traverse: unittest.mock.MagicMock,
      mock_load_dict: unittest.mock.MagicMock,
      mock_load_texture: unittest.mock.MagicMock,
      mock_get_vertex_colors: unittest.mock.MagicMock,
  ) -> None:
    mock_get_vertex_colors.return_value = np.ones(
        (self.num_vertices, 3), dtype=np.float32
    )
    mock_load_texture.return_value = {
        1001: np.ones((16, 16, 3), dtype=np.uint8),
        1002: np.ones((16, 16, 3), dtype=np.uint8),
    }

    two_tile_uvs = np.array(
        [
            [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]],
            [[1.5, 0.5], [1.5, 0.5], [1.5, 0.5]],
        ],
        dtype=np.float32,
    )
    two_tile_gnm = unittest.mock.MagicMock()
    two_tile_gnm.mesh_component_names = ["head"]
    two_tile_gnm.triangle_indices_for_group.return_value = np.array(
        [0, 1], dtype=np.int32
    )
    two_tile_gnm.triangles = self.sample_faces
    two_tile_gnm.triangle_uvs_udim = two_tile_uvs
    two_tile_gnm.compute_vertex_normals.side_effect = np.zeros_like

    mock_scene_initial = unittest.mock.MagicMock()
    mock_scene_rebuilt = unittest.mock.MagicMock()
    mock_sensor = unittest.mock.MagicMock()
    mock_load_dict.side_effect = [
        mock_sensor,
        unittest.mock.MagicMock(),  # BSDF 1001
        unittest.mock.MagicMock(),  # BSDF 1002
        mock_scene_initial,
        unittest.mock.MagicMock(),  # BSDF 1001 (rebuild)
        mock_scene_rebuilt,
    ]
    mock_scene_params_initial = unittest.mock.MagicMock()
    mock_scene_params_rebuilt = unittest.mock.MagicMock()
    mock_traverse.side_effect = [
        mock_scene_params_initial,
        mock_scene_params_rebuilt,
    ]

    self._patch_create_mitsuba_mesh()
    renderer = mesh_viz.GNMMeshRenderer.from_gnm(gnm_np=two_tile_gnm)
    renderer.update_camera(self.camera)
    renderer.update_vertices(self.sample_vertices)

    self.assertEqual(renderer._renderer._mesh_keys, ("mesh_0", "mesh_1"))
    self.assertEqual(renderer._renderer._active_tiles, (1001, 1002))
    self.assertIs(renderer._renderer._scene, mock_scene_initial)
    self.assertIs(renderer._renderer._sensor, mock_sensor)

    renderer.update_triangles(self.sample_faces[:1], two_tile_uvs[:1])

    self.assertIsNone(renderer._renderer._scene)
    self.assertIsNone(renderer._renderer._scene_params)
    self.assertEqual(renderer._renderer._mesh_keys, ())
    self.assertEqual(renderer._renderer._active_tiles, ())
    self.assertIs(renderer._renderer._sensor, mock_sensor)

    renderer.update_vertices(self.sample_vertices)
    self.assertIs(renderer._renderer._scene, mock_scene_rebuilt)
    self.assertEqual(renderer._renderer._mesh_keys, ("mesh_0",))
    self.assertEqual(renderer._renderer._active_tiles, (1001,))

  def test_close(self) -> None:
    renderer = mesh_viz.GNMMeshRenderer.from_gnm(gnm_np=self.fake_gnm_np)
    with unittest.mock.patch.object(
        render_gnm_mitsuba.GNMMeshRenderer, "close"
    ) as mock_close:
      renderer.close()
      mock_close.assert_called_once()


if __name__ == "__main__":
  absltest.main()
