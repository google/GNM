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

from typing import Any, cast
from unittest import mock
import warnings

from absl.testing import absltest
from absl.testing import parameterized
from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as parameter_module
from gnm.prediction.fitter.visualization import canvas as canvas_module
from gnm.prediction.fitter.visualization import gnm_mesh
from gnm.prediction.fitter.visualization import gnm_studio
from gnm.shape import gnm_numpy
from gnm.shape import gnm_testing_factory_mixins
import jax.numpy as jnp
import numpy as np

_TESTED_GNM_SHAPE_VERSION = gnm_numpy.GNMMajorVersion.V3


class _PlaceholderGNM(
    gnm_testing_factory_mixins.GNMTestingFactoryMethodsMixin,
    gnm_numpy.GNM,
):
  """Placeholder NumPy GNM subclass for unit tests."""


def _make_tetrahedron_placeholder_gnm() -> _PlaceholderGNM:
  """Builds a minimal 4-vertex, 4-triangle placeholder GNM facing -Z/+Z."""
  vertices = np.array(
      [
          [-0.1, -0.1, 0.0],
          [0.1, -0.1, 0.0],
          [0.0, 0.1, 0.0],
          [0.0, 0.0, 0.15],
      ],
      dtype=np.float32,
  )
  triangles = np.array(
      [[0, 1, 3], [1, 2, 3], [2, 0, 3], [0, 2, 1]],
      dtype=np.int32,
  )
  vertex_groups = np.zeros((3, 4), dtype=np.float32)
  vertex_groups[0, :] = 1.0  # skin
  vertex_groups[1, 3] = 1.0  # scleras
  vertex_groups[2, 2] = 1.0  # teeth
  skinning_weights = np.array(
      [
          [0.95, 0.0, 0.0, 0.0],
          [0.05, 1.0, 1.0, 1.0],
      ],
      dtype=np.float32,
  )
  return _PlaceholderGNM.from_placeholder(
      major_version=_TESTED_GNM_SHAPE_VERSION,
      template_vertex_positions=vertices,
      template_joint_positions=np.zeros((2, 3), dtype=np.float32),
      vertex_identity_basis=np.zeros((1, 4, 3), dtype=np.float32),
      joint_identity_basis=np.zeros((1, 2, 3), dtype=np.float32),
      expression_basis=np.zeros((1, 4, 3), dtype=np.float32),
      joint_names=["root", "head"],
      joint_parent_indices=np.array([-1, 0], dtype=np.int32),
      skinning_weights=skinning_weights,
      triangles=triangles,
      triangle_uvs=np.zeros((4, 3, 2), dtype=np.float32),
      quads=np.zeros((1, 4), dtype=np.int32),
      quad_uvs=np.zeros((1, 4, 2), dtype=np.float32),
      mirror_indices=np.arange(4, dtype=np.int32),
      joint_regressor=np.zeros((2, 4), dtype=np.float32),
      pose_correctives_regressor=np.zeros((18, 12), dtype=np.float32),
      bone_aligned_template_joint_orientations=np.broadcast_to(
          np.eye(3, dtype=np.float32), (2, 3, 3)
      ).copy(),
      vertex_groups=vertex_groups,
      vertex_group_names=["skin", "scleras", "teeth"],
  )


def _make_placeholder_gnm(
    *,
    vertices: np.ndarray,
    triangles: np.ndarray,
    vertex_groups: np.ndarray,
    vertex_group_names: list[str],
    triangle_uvs: np.ndarray | None = None,
) -> _PlaceholderGNM:
  """Builds a minimal 2-joint placeholder GNM from custom mesh geometry."""
  num_vertices = len(vertices)
  if triangle_uvs is None:
    triangle_uvs = np.zeros((len(triangles), 3, 2), dtype=np.float32)
  return _PlaceholderGNM.from_placeholder(
      major_version=_TESTED_GNM_SHAPE_VERSION,
      template_vertex_positions=vertices,
      template_joint_positions=np.zeros((2, 3), dtype=np.float32),
      vertex_identity_basis=np.zeros((1, num_vertices, 3), dtype=np.float32),
      joint_identity_basis=np.zeros((1, 2, 3), dtype=np.float32),
      expression_basis=np.zeros((1, num_vertices, 3), dtype=np.float32),
      joint_names=["root", "head"],
      joint_parent_indices=np.array([-1, 0], dtype=np.int32),
      skinning_weights=np.broadcast_to(
          np.array([[0.0], [1.0]], dtype=np.float32), (2, num_vertices)
      ).copy(),
      triangles=triangles,
      triangle_uvs=triangle_uvs,
      quads=np.zeros((1, 4), dtype=np.int32),
      quad_uvs=np.zeros((1, 4, 2), dtype=np.float32),
      mirror_indices=np.arange(num_vertices, dtype=np.int32),
      joint_regressor=np.zeros((2, num_vertices), dtype=np.float32),
      pose_correctives_regressor=np.zeros(
          (18, 3 * num_vertices), dtype=np.float32
      ),
      bone_aligned_template_joint_orientations=np.broadcast_to(
          np.eye(3, dtype=np.float32), (2, 3, 3)
      ).copy(),
      vertex_groups=vertex_groups,
      vertex_group_names=vertex_group_names,
  )


def _make_sample_inputs(
    gnm_np: gnm_numpy.GNM,
    *,
    num_frames: int = 2,
    width: int = 48,
    height: int = 48,
    mask: jnp.ndarray | None = None,
) -> tuple[collection_module.Collection, parameter_module.FittingParameters]:
  """Creates valid Collection and FittingParameters facing a centered mesh."""
  images = np.full((1, num_frames, 1, height, width, 3), 240, dtype=np.uint8)
  collection = collection_module.Collection(
      image=jnp.asarray(images),
      mask=mask,
  )
  gnm_parameters = parameter_module.GNMParameters.create(
      identity=parameter_container.Parameter.create(
          jnp.zeros((1, 1, 1, gnm_np.identity_dim), dtype=jnp.float32),
          sharing=parameter_container.ParameterSharing.GLOBAL,
          semantic_rank=1,
      ),
      expression=parameter_container.Parameter.create(
          jnp.zeros(
              (1, num_frames, 1, gnm_np.expression_dim), dtype=jnp.float32
          ),
          sharing=parameter_container.ParameterSharing.PER_FRAME,
          semantic_rank=1,
      ),
      rotations=parameter_container.Parameter.create(
          jnp.zeros(
              (1, num_frames, 1, gnm_np.num_joints, 3), dtype=jnp.float32
          ),
          sharing=parameter_container.ParameterSharing.PER_FRAME,
          semantic_rank=2,
      ),
      translation=parameter_container.Parameter.create(
          jnp.zeros((1, num_frames, 1, 3), dtype=jnp.float32),
          sharing=parameter_container.ParameterSharing.PER_FRAME,
          semantic_rank=1,
      ),
  )
  camera = camera_module.Camera.create(
      rotation=jnp.broadcast_to(
          jnp.array([np.pi, 0.0, 0.0], dtype=jnp.float32),
          (1, num_frames, 1, 3),
      ),
      position=jnp.broadcast_to(
          jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32),
          (1, num_frames, 1, 3),
      ),
      focal_length=120.0,
      principal_point=(width / 2.0, height / 2.0),
      image_size=(width, height),
      sharing=parameter_container.ParameterSharing.PER_FRAME,
  )
  return collection, parameter_module.FittingParameters(
      gnm=gnm_parameters,
      camera=camera,
  )


class GNMStudioTest(parameterized.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.gnm_np = _make_tetrahedron_placeholder_gnm()

  @parameterized.named_parameters(
      dict(
          testcase_name="zero_spp",
          kwargs={"spp": 0},
          error_re="Expected spp >= 1",
      ),
      dict(
          testcase_name="negative_denoise",
          kwargs={"denoise_strength": -1.0},
          error_re="Expected denoise_strength >= 0.0",
      ),
      dict(
          testcase_name="zero_batch_size",
          kwargs={"batch_size": 0},
          error_re="Expected batch_size >= 1",
      ),
      dict(
          testcase_name="invalid_neck_fade_range",
          kwargs={"neck_fade_min_weight": 0.3, "neck_fade_max_weight": 0.1},
          error_re="Expected neck_fade_max_weight > neck_fade_min_weight",
      ),
  )
  def test_post_init_validation(self, kwargs, error_re: str) -> None:
    with self.assertRaisesRegex(ValueError, error_re):
      gnm_studio.GNMStudioVisualizer(gnm_np=self.gnm_np, **kwargs)

  @parameterized.named_parameters(
      dict(
          testcase_name="with_neck_fade",
          enable_neck_fade=True,
          denoise_strength=0.0,
      ),
      dict(
          testcase_name="without_neck_fade",
          enable_neck_fade=False,
          denoise_strength=0.0,
      ),
      dict(
          testcase_name="with_albedo_denoise",
          enable_neck_fade=False,
          denoise_strength=4.0,
      ),
  )
  def test_visualize_renders_studio_overlay(
      self,
      enable_neck_fade: bool,
      denoise_strength: float,
  ) -> None:
    collection, parameters = _make_sample_inputs(self.gnm_np, num_frames=2)
    mask = jnp.array([[[True], [False]]])
    collection_masked = collection.replace(mask=mask)

    visualizer = gnm_studio.GNMStudioVisualizer(
        gnm_np=self.gnm_np,
        spp=2,
        denoise_strength=denoise_strength,
        enable_neck_fade=enable_neck_fade,
        device=gnm_mesh.RenderDevice.CPU,
    )
    rendered = visualizer.visualize(collection_masked, parameters)

    self.assertEqual(rendered.shape, (1, 2, 1, 48, 48, 3))
    self.assertEqual(rendered.dtype, np.uint8)
    # Valid frame center should reflect blue-tinted GNM mesh over background.
    self.assertTrue(np.any(rendered[0, 0, 0] != 240))
    # Masked frame remains untouched at the constant canvas fill value.
    np.testing.assert_array_equal(rendered[0, 1, 0], 240)

  def test_visualize_empty_mask_returns_background(self) -> None:
    collection, parameters = _make_sample_inputs(
        self.gnm_np,
        num_frames=1,
        mask=jnp.array([[[False]]]),
    )
    visualizer = gnm_studio.GNMStudioVisualizer(
        gnm_np=self.gnm_np,
        canvas_initializer=canvas_module.ConstantBackgroundInitializer(
            color=(12, 34, 56), image_size=(48, 48), per_person=False
        ),
        device=gnm_mesh.RenderDevice.CPU,
    )
    rendered = visualizer.visualize(collection, parameters)
    expected = np.broadcast_to(
        np.array([12, 34, 56], dtype=np.uint8), (1, 1, 1, 48, 48, 3)
    )
    np.testing.assert_array_equal(rendered, expected)

  def test_compute_mitsuba_sensor_parameters_rejects_nonsquare_pixels(
      self,
  ) -> None:
    extrinsics = np.eye(4, dtype=np.float32)
    intrinsics = np.array(
        [[100.0, 0.0, 24.0], [0.0, 120.0, 24.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    with self.assertRaisesRegex(NotImplementedError, r"square pixels"):
      gnm_studio.compute_mitsuba_sensor_parameters(
          extrinsics, intrinsics, (48, 48)
      )

  def test_edgeflow_overlay_and_strength_validation(self) -> None:
    with self.assertRaisesRegex(ValueError, r"edgeflow_strength"):
      gnm_studio.GNMStudioVisualizer(
          gnm_np=self.gnm_np,
          edgeflow_strength=1.5,
      )

    collection, parameters = _make_sample_inputs(self.gnm_np, num_frames=1)
    for use_edgeflow in (True, False):
      visualizer = gnm_studio.GNMStudioVisualizer(
          gnm_np=self.gnm_np,
          spp=2,
          denoise_strength=0.0,
          use_edgeflow=use_edgeflow,
          device=gnm_mesh.RenderDevice.CPU,
      )
      rendered = visualizer.visualize(collection, parameters)
      self.assertEqual(rendered.shape, (1, 1, 1, 48, 48, 3))
      self.assertTrue(np.any(rendered[0, 0, 0] != 240))

  def test_routing_keys_coerce_strings_and_include_canvas_initializer(
      self,
  ) -> None:
    visualizer = gnm_studio.GNMStudioVisualizer(
        gnm_np=self.gnm_np,
        identity_key=cast(Any, "parameters.gnm.identity"),
        camera_key=cast(Any, "parameters.camera"),
        mask_key=cast(Any, "collection.mask"),
    )
    self.assertIsNotNone(visualizer.identity_key)
    assert visualizer.identity_key is not None
    self.assertEqual(visualizer.identity_key.path, "parameters.gnm.identity")
    self.assertEqual(visualizer.camera_key.path, "parameters.camera")
    key_paths = {key.path for key in visualizer.read_keys}
    self.assertContainsSubset(
        {
            "parameters.gnm.identity",
            "parameters.gnm.expression",
            "parameters.gnm.rotations",
            "parameters.gnm.translation",
            "parameters.camera",
            "collection.mask",
            "collection.image",
        },
        key_paths,
    )

  def test_shared_background_multi_person_and_overhead_camera(self) -> None:
    num_people = 2
    width, height = 48, 48
    # Shared background has leading person dim 1 while parameters have P=2.
    collection = collection_module.Collection(
        image=jnp.full((1, 1, 1, height, width, 3), 240, dtype=jnp.uint8),
        mask=jnp.ones((num_people, 1, 1), dtype=bool),
    )
    translations = jnp.array(
        [[[[-0.12, 0.0, 0.0]]], [[[0.12, 0.0, 0.0]]]], dtype=jnp.float32
    )
    gnm_parameters = parameter_module.GNMParameters.create(
        identity=parameter_container.Parameter.create(
            jnp.zeros(
                (num_people, 1, 1, self.gnm_np.identity_dim), dtype=jnp.float32
            ),
            sharing=parameter_container.ParameterSharing.PER_PERSON,
            semantic_rank=1,
        ),
        expression=parameter_container.Parameter.create(
            jnp.zeros(
                (num_people, 1, 1, self.gnm_np.expression_dim),
                dtype=jnp.float32,
            ),
            sharing=parameter_container.ParameterSharing.PER_PERSON_FRAME,
            semantic_rank=1,
        ),
        rotations=parameter_container.Parameter.create(
            jnp.zeros(
                (num_people, 1, 1, self.gnm_np.num_joints, 3), dtype=jnp.float32
            ),
            sharing=parameter_container.ParameterSharing.PER_PERSON_FRAME,
            semantic_rank=2,
        ),
        translation=parameter_container.Parameter.create(
            translations,
            sharing=parameter_container.ParameterSharing.PER_PERSON_FRAME,
            semantic_rank=1,
        ),
    )
    # Overhead camera looking straight down -Y (collinear with world Y).
    camera = camera_module.Camera.create(
        rotation=jnp.broadcast_to(
            jnp.array([-np.pi / 2.0, 0.0, 0.0], dtype=jnp.float32),
            (1, 1, 1, 3),
        ),
        position=jnp.broadcast_to(
            jnp.array([0.0, 1.0, 0.0], dtype=jnp.float32),
            (1, 1, 1, 3),
        ),
        focal_length=120.0,
        principal_point=(width / 2.0, height / 2.0),
        image_size=(width, height),
        sharing=parameter_container.ParameterSharing.PER_FRAME,
    )
    parameters = parameter_module.FittingParameters(
        gnm=gnm_parameters, camera=camera
    )
    visualizer = gnm_studio.GNMStudioVisualizer(
        gnm_np=self.gnm_np,
        spp=2,
        denoise_strength=0.0,
        enable_neck_fade=True,
        device=gnm_mesh.RenderDevice.CPU,
    )
    rendered = visualizer.visualize(collection, parameters)
    self.assertEqual(rendered.shape, (1, 1, 1, height, width, 3))
    # Both left and right halves should contain rendered geometry.
    self.assertTrue(np.any(rendered[0, 0, 0, :, : width // 2] != 240))
    self.assertTrue(np.any(rendered[0, 0, 0, :, width // 2 :] != 240))

  def test_visualize_normalizes_nonsquare_focal_lengths(self) -> None:
    collection, parameters = _make_sample_inputs(self.gnm_np, num_frames=1)
    width, height = 48, 48
    nonsquare_camera = camera_module.Camera.create(
        rotation=jnp.broadcast_to(
            jnp.array([np.pi, 0.0, 0.0], dtype=jnp.float32), (1, 1, 1, 3)
        ),
        position=jnp.broadcast_to(
            jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32), (1, 1, 1, 3)
        ),
        focal_length=(100.0, 125.0),
        principal_point=(width / 2.0, height / 2.0),
        image_size=(width, height),
        sharing=parameter_container.ParameterSharing.PER_FRAME,
    )
    parameters_nonsquare = parameters.replace(camera=nonsquare_camera)
    visualizer = gnm_studio.GNMStudioVisualizer(
        gnm_np=self.gnm_np,
        spp=2,
        denoise_strength=0.0,
        device=gnm_mesh.RenderDevice.CPU,
    )
    rendered = visualizer.visualize(collection, parameters_nonsquare)
    self.assertEqual(rendered.shape, (1, 1, 1, height, width, 3))
    self.assertTrue(np.any(rendered[0, 0, 0] != 240))

  def test_shared_background_rejects_varying_person_cameras(self) -> None:
    num_people = 2
    width, height = 48, 48
    collection = collection_module.Collection(
        image=jnp.full((1, 1, 1, height, width, 3), 240, dtype=jnp.uint8),
        mask=jnp.ones((num_people, 1, 1), dtype=bool),
    )
    gnm_parameters = parameter_module.GNMParameters.create(
        identity=parameter_container.Parameter.create(
            jnp.zeros(
                (num_people, 1, 1, self.gnm_np.identity_dim), dtype=jnp.float32
            ),
            sharing=parameter_container.ParameterSharing.PER_PERSON,
            semantic_rank=1,
        ),
        expression=parameter_container.Parameter.create(
            jnp.zeros(
                (num_people, 1, 1, self.gnm_np.expression_dim),
                dtype=jnp.float32,
            ),
            sharing=parameter_container.ParameterSharing.PER_PERSON_FRAME,
            semantic_rank=1,
        ),
        rotations=parameter_container.Parameter.create(
            jnp.zeros(
                (num_people, 1, 1, self.gnm_np.num_joints, 3), dtype=jnp.float32
            ),
            sharing=parameter_container.ParameterSharing.PER_PERSON_FRAME,
            semantic_rank=2,
        ),
        translation=parameter_container.Parameter.create(
            jnp.zeros((num_people, 1, 1, 3), dtype=jnp.float32),
            sharing=parameter_container.ParameterSharing.PER_PERSON_FRAME,
            semantic_rank=1,
        ),
    )
    varying_camera = camera_module.Camera(
        rotation=parameter_container.Parameter.create(
            jnp.array([np.pi, 0.0, 0.0], dtype=jnp.float32),
            sharing=parameter_container.ParameterSharing.GLOBAL,
            semantic_rank=1,
        ),
        position=parameter_container.Parameter.create(
            jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32),
            sharing=parameter_container.ParameterSharing.GLOBAL,
            semantic_rank=1,
        ),
        focal_length=parameter_container.Parameter.create(
            jnp.array(
                [[[[100.0, 100.0]]], [[[140.0, 140.0]]]], dtype=jnp.float32
            ),
            sharing=parameter_container.ParameterSharing.PER_PERSON,
            semantic_rank=1,
        ),
        principal_point=parameter_container.Parameter.create(
            jnp.array([width / 2.0, height / 2.0], dtype=jnp.float32),
            sharing=parameter_container.ParameterSharing.GLOBAL,
            semantic_rank=1,
        ),
        image_size=parameter_container.Parameter.create(
            jnp.array([float(width), float(height)], dtype=jnp.float32),
            sharing=parameter_container.ParameterSharing.GLOBAL,
            semantic_rank=1,
        ),
    )
    parameters = parameter_module.FittingParameters(
        gnm=gnm_parameters, camera=varying_camera
    )
    visualizer = gnm_studio.GNMStudioVisualizer(
        gnm_np=self.gnm_np,
        spp=2,
        device=gnm_mesh.RenderDevice.CPU,
    )
    with self.assertRaisesRegex(ValueError, r"shared across people"):
      visualizer.visualize(collection, parameters)

  def test_agx_tonemap_contrast_and_saturation(self) -> None:
    sample_rgb = np.array(
        [[[0.02, 0.25, 0.80], [0.05, 0.05, 0.05], [0.90, 0.90, 0.90]]],
        dtype=np.float32,
    )
    baseline = gnm_studio.agx_tonemap(
        sample_rgb, s_curve=0.0, saturation=1.0
    )
    styled = gnm_studio.agx_tonemap(sample_rgb)
    self.assertEqual(styled.shape, sample_rgb.shape)
    self.assertEqual(styled.dtype, np.float32)
    self.assertTrue(np.all((styled >= 0.0) & (styled <= 1.0)))
    # Higher saturation widens channel spread on colored pixels.
    baseline_chroma = float(np.ptp(baseline[0, 0]))
    styled_chroma = float(np.ptp(styled[0, 0]))
    self.assertGreater(styled_chroma, baseline_chroma)
    # S-curve preserves dark-to-bright ordering while boosting separation.
    self.assertGreater(
        float(styled[0, 2, 0] - styled[0, 1, 0]),
        float(baseline[0, 2, 0] - baseline[0, 1, 0]),
    )

  def test_visualize_renders_cornea_specular_pass_and_uv_iris(self) -> None:
    vertices = np.array(
        [
            [-0.1, -0.1, 0.0],
            [0.1, -0.1, 0.0],
            [0.0, 0.1, 0.0],
            [-0.05, -0.05, 0.05],
            [0.05, -0.05, 0.05],
            [0.0, 0.05, 0.05],
            [-0.06, -0.06, 0.08],
            [0.06, -0.06, 0.08],
            [0.0, 0.06, 0.08],
        ],
        dtype=np.float32,
    )
    triangles = np.array(
        [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
        dtype=np.int32,
    )
    triangle_uvs = np.array(
        [
            [[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]],
            [[0.42, 0.42], [0.58, 0.42], [0.50, 0.58]],
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        ],
        dtype=np.float32,
    )
    vertex_groups = np.zeros((3, 9), dtype=np.float32)
    vertex_groups[0, 0:3] = 1.0  # skin
    vertex_groups[1, 3:6] = 1.0  # irises
    vertex_groups[2, 6:9] = 1.0  # eye_exteriors
    gnm_with_eyes = _make_placeholder_gnm(
        vertices=vertices,
        triangles=triangles,
        triangle_uvs=triangle_uvs,
        vertex_groups=vertex_groups,
        vertex_group_names=["skin", "irises", "eye_exteriors"],
    )
    parts, visible_triangles, cornea_triangles = (
        gnm_studio._build_studio_part_geometries(gnm_with_eyes)
    )
    parts_by_name = {part.name: part for part in parts}
    self.assertIn("iris", parts_by_name)
    self.assertNotIn("cornea", parts_by_name)
    self.assertNotIn("clearcoat", parts_by_name["iris"].bsdf_dict)
    self.assertIsNotNone(parts_by_name["iris"].texture_rgb)
    self.assertLen(visible_triangles, 2)
    self.assertLen(cornea_triangles, 1)

    collection, parameters = _make_sample_inputs(gnm_with_eyes, num_frames=1)
    for denoise_strength, enable_neck_fade, expected_calls in (
        (0.0, False, 2),
        (4.0, True, 3),
    ):
      with self.subTest(
          denoise_strength=denoise_strength, enable_neck_fade=enable_neck_fade
      ):
        visualizer = gnm_studio.GNMStudioVisualizer(
            gnm_np=gnm_with_eyes,
            spp=2,
            denoise_strength=denoise_strength,
            enable_neck_fade=enable_neck_fade,
            device=gnm_mesh.RenderDevice.CPU,
        )
        with mock.patch.object(
            gnm_studio.mi, "render", wraps=gnm_studio.mi.render
        ) as mock_render:
          rendered = visualizer.visualize(collection, parameters)
        self.assertEqual(mock_render.call_count, expected_calls)
        self.assertEqual(rendered.shape, (1, 1, 1, 48, 48, 3))
        self.assertTrue(np.any(rendered[0, 0, 0] != 240))

    with self.subTest("sanitizes_non_finite_cornea_pixels"):
      primary_rgba = np.full(
          (48, 48, 4), [0.2, 0.4, 0.6, 1.0], dtype=np.float32
      )
      crop_sizes: list[tuple[int, int]] = []

      def _fake_render(scene: Any, *, sensor: Any, spp: int) -> np.ndarray:
        del scene, spp
        crop_width, crop_height = (int(v) for v in sensor.film().crop_size())
        crop_sizes.append((crop_width, crop_height))
        if (crop_width, crop_height) == (48, 48):
          return primary_rgba
        cornea_rgba = np.zeros((crop_height, crop_width, 4), dtype=np.float32)
        cornea_rgba[0, 0] = [np.nan, np.inf, -np.inf, 1.0]
        return cornea_rgba

      visualizer = gnm_studio.GNMStudioVisualizer(
          gnm_np=gnm_with_eyes,
          spp=1,
          denoise_strength=0.0,
          enable_neck_fade=False,
          device=gnm_mesh.RenderDevice.CPU,
      )
      with (
          mock.patch.object(gnm_studio.mi, "render", side_effect=_fake_render),
          warnings.catch_warnings(),
      ):
        warnings.simplefilter("error", RuntimeWarning)
        rendered = visualizer.visualize(collection, parameters)
      self.assertEqual(crop_sizes[0], (48, 48))
      self.assertLess(crop_sizes[1][0] * crop_sizes[1][1], 48 * 48)
      self.assertEqual(rendered.shape, (1, 1, 1, 48, 48, 3))

    # Without eye_exteriors, iris keeps clearcoat and skips the cornea pass.
    gnm_without_cornea = _make_placeholder_gnm(
        vertices=vertices[:6],
        triangles=triangles[:2],
        triangle_uvs=triangle_uvs[:2],
        vertex_groups=vertex_groups[:2, :6],
        vertex_group_names=["skin", "irises"],
    )
    fallback_parts, _, fallback_cornea = (
        gnm_studio._build_studio_part_geometries(gnm_without_cornea)
    )
    self.assertIn(
        "clearcoat", {p.name: p for p in fallback_parts}["iris"].bsdf_dict
    )
    self.assertEmpty(fallback_cornea)
    fallback_collection, fallback_parameters = _make_sample_inputs(
        gnm_without_cornea, num_frames=1
    )
    fallback_visualizer = gnm_studio.GNMStudioVisualizer(
        gnm_np=gnm_without_cornea,
        spp=2,
        denoise_strength=0.0,
        enable_neck_fade=False,
        device=gnm_mesh.RenderDevice.CPU,
    )
    with mock.patch.object(
        gnm_studio.mi, "render", wraps=gnm_studio.mi.render
    ) as mock_render:
      fallback_visualizer.visualize(fallback_collection, fallback_parameters)
    self.assertEqual(mock_render.call_count, 1)

  def test_camera_front_facing_mask(self) -> None:
    vertices = np.array(
        [[-0.1, -0.1, 0.0], [0.1, -0.1, 0.0], [0.0, 0.1, 0.0]], dtype=np.float32
    )
    triangles = np.array([[0, 1, 2], [0, 2, 1]], dtype=np.int32)
    np.testing.assert_array_equal(
        gnm_studio._camera_front_facing_mask(
            vertices, triangles, np.array([0.0, 0.0, 1.0], dtype=np.float32)
        ),
        [True, False],
    )

  def test_compute_cornea_crop_window(self) -> None:
    world_to_camera = np.eye(4, dtype=np.float32)
    camera_to_image = np.array(
        [[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    cases = (
        (
            "in_frame",
            [[-0.05, -0.02, 1.0], [0.05, 0.02, 1.0]],
            (41, 44, 18, 12),
        ),
        ("behind_camera", [[0.0, 0.0, -1.0]], None),
        (
            "straddling_near_plane",
            [[0.0, 0.0, -0.1], [0.0, 0.0, 1.0]],
            (0, 0, 100, 100),
        ),
        ("offscreen", [[5.0, 0.0, 1.0]], None),
    )
    for name, points, expected in cases:
      with self.subTest(name):
        actual = gnm_studio._compute_cornea_crop_window(
            np.array(points, dtype=np.float32),
            world_to_camera,
            camera_to_image,
            (100, 100),
        )
        self.assertEqual(actual, expected)

  @parameterized.named_parameters(
      dict(testcase_name="with_neck_fade", enable_neck_fade=True),
      dict(testcase_name="without_neck_fade", enable_neck_fade=False),
  )
  def test_visualize_culls_backfacing_self_intersection_groups(
      self, enable_neck_fade: bool
  ) -> None:
    # Place a back-facing ear triangle in front of a front-facing skin triangle
    # at image center; culling prevents it from punching a background cutout.
    vertices = np.array(
        [
            [-0.18, -0.18, 0.0],
            [0.18, -0.18, 0.0],
            [0.0, 0.22, 0.0],
            [-0.12, -0.12, 0.08],
            [0.12, -0.12, 0.08],
            [0.0, 0.16, 0.08],
        ],
        dtype=np.float32,
    )
    triangles = np.array([[0, 1, 2], [3, 5, 4]], dtype=np.int32)
    vertex_groups = np.zeros((2, 6), dtype=np.float32)
    vertex_groups[0, 0:3] = 1.0  # skin
    vertex_groups[1, 3:6] = 1.0  # ears (in _BACKFACE_CULL_VERTEX_GROUPS)
    gnm_self_intersecting = _make_placeholder_gnm(
        vertices=vertices,
        triangles=triangles,
        vertex_groups=vertex_groups,
        vertex_group_names=["skin", "ears"],
    )
    parts, _, _ = gnm_studio._build_studio_part_geometries(
        gnm_self_intersecting
    )
    parts_by_name = {part.name: part for part in parts}
    np.testing.assert_array_equal(
        parts_by_name["skin"].backface_cull_mask, [False, True]
    )

    collection, parameters = _make_sample_inputs(
        gnm_self_intersecting, num_frames=1
    )
    visualizer = gnm_studio.GNMStudioVisualizer(
        gnm_np=gnm_self_intersecting,
        spp=2,
        denoise_strength=4.0,
        enable_neck_fade=enable_neck_fade,
        device=gnm_mesh.RenderDevice.CPU,
    )
    rendered = visualizer.visualize(collection, parameters)
    center_pixel = rendered[0, 0, 0, 24, 24]
    self.assertFalse(np.all(center_pixel == [240, 240, 240]))
    self.assertGreater(int(center_pixel[2]), int(center_pixel[0]))

  def test_edgeflow_skin_texture_respects_strength(self) -> None:
    edgeflow = np.ones((16, 16), dtype=np.float32)
    edgeflow[8, :] = 0.5  # Maps to black line in raw [0, 255] space.
    base_color = np.array([0.1, 0.4, 0.8], dtype=np.float32)

    flat_texture = gnm_studio._build_edgeflow_skin_texture(
        edgeflow, base_color, strength=0.0
    )
    lined_texture = gnm_studio._build_edgeflow_skin_texture(
        edgeflow, base_color, strength=0.62
    )
    np.testing.assert_allclose(
        flat_texture,
        np.broadcast_to(base_color, (16, 16, 3)),
        atol=1e-6,
    )
    self.assertLess(
        float(lined_texture[8, 8, 2]), float(lined_texture[2, 2, 2])
    )

  def test_visualize_sanitizes_non_finite_rendered_pixels(self) -> None:
    collection, parameters = _make_sample_inputs(self.gnm_np, num_frames=1)
    rendered_rgba = np.zeros((48, 48, 4), dtype=np.float32)
    rendered_rgba[1, 1] = [np.nan, 0.2, 0.3, 1.0]
    rendered_rgba[2, 2] = [np.inf, -np.inf, 0.4, np.nan]
    rendered_rgba[3, 3] = [0.5, 0.5, 0.5, np.inf]
    rendered_rgba[4, 4] = [3e38, 0.5, 0.5, 1.0]

    visualizer = gnm_studio.GNMStudioVisualizer(
        gnm_np=self.gnm_np,
        spp=1,
        denoise_strength=0.0,
        enable_neck_fade=False,
        device=gnm_mesh.RenderDevice.CPU,
    )
    with mock.patch.object(gnm_studio.mi, "render", return_value=rendered_rgba):
      with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        output = visualizer.visualize(collection, parameters)

    self.assertEqual(output.dtype, np.uint8)
    self.assertEqual(output.shape, (1, 1, 1, 48, 48, 3))
    np.testing.assert_array_equal(output[0, 0, 0, 2, 2], [240, 240, 240])

  def test_visualize_denoise_path_sanitizes_non_finite_aov_pixels(self) -> None:
    collection, parameters = _make_sample_inputs(self.gnm_np, num_frames=1)
    rendered_rgba = np.zeros((48, 48, 4), dtype=np.float32)
    albedo_rgba = np.zeros((48, 48, 4), dtype=np.float32)
    rendered_rgba[8:24, 8:24] = [0.6, 0.4, 0.2, 1.0]
    albedo_rgba[8:24, 8:24] = [0.5, 0.5, 0.5, 1.0]
    rendered_rgba[10, 10] = [np.nan, 0.2, 0.3, 1.0]
    rendered_rgba[11, 11] = [np.inf, -np.inf, 0.4, 1.0]
    albedo_rgba[12, 12] = [np.nan, np.inf, 0.5, 1.0]
    albedo_rgba[13, 13] = [np.nan, np.nan, np.nan, 1.0]

    fake_sensor = mock.MagicMock()
    fake_sensor.film.return_value.bitmap.return_value.split.return_value = [
        ("<root>", rendered_rgba),
        ("albedo", albedo_rgba),
    ]

    def _fake_load_dict(spec: Any) -> Any:
      if isinstance(spec, dict) and spec.get("type") == "perspective":
        return fake_sensor
      return mock.MagicMock()

    visualizer = gnm_studio.GNMStudioVisualizer(
        gnm_np=self.gnm_np,
        spp=1,
        denoise_strength=4.0,
        enable_neck_fade=False,
        device=gnm_mesh.RenderDevice.CPU,
    )
    with (
        mock.patch.object(
            gnm_studio.mi, "load_dict", side_effect=_fake_load_dict
        ),
        mock.patch.object(gnm_studio.mi, "render"),
        warnings.catch_warnings(),
    ):
      warnings.simplefilter("error", RuntimeWarning)
      output = visualizer.visualize(collection, parameters)

    self.assertEqual(output.dtype, np.uint8)
    self.assertTrue(np.any(output[0, 0, 0, 16, 16] > 0))
    self.assertFalse(np.all(output[0, 0, 0, 16, 16] == [240, 240, 240]))
    # +inf pixel must not bypass denoising as a white spike.
    self.assertLess(int(output[0, 0, 0, 11, 11, 0]), 240)
    # Non-finite albedo must not drop foreground coverage as an emitter hit.
    self.assertFalse(np.all(output[0, 0, 0, 13, 13] == [240, 240, 240]))

  def test_denoise_irradiance_with_albedo_ignores_non_finite_pixels(
      self,
  ) -> None:
    linear_rgb = np.full((16, 16, 3), 0.5, dtype=np.float32)
    albedo = np.full((16, 16, 3), 0.5, dtype=np.float32)
    coverage = np.ones((16, 16, 1), dtype=np.float32)
    linear_rgb[1, 1] = [np.nan, np.inf, -np.inf]
    albedo[2, 2] = [np.nan, 0.5, np.inf]

    with warnings.catch_warnings():
      warnings.simplefilter("error", RuntimeWarning)
      denoised = gnm_studio._denoise_irradiance_with_albedo(
          linear_rgb, albedo, coverage, filter_strength=4.0
      )

    self.assertTrue(np.all(np.isfinite(denoised)))
    np.testing.assert_allclose(denoised[8, 8], [0.5, 0.5, 0.5], atol=0.05)

    # Near-FLT_MAX finite radiance divided by small albedo must not overflow
    # percentile scaling or trigger RuntimeWarning.
    extreme_rgb = linear_rgb.copy()
    extreme_albedo = albedo.copy()
    extreme_rgb[3, 3] = [1e38, 0.5, 0.5]
    extreme_albedo[3, 3] = [0.0, 0.0, 0.0]
    with warnings.catch_warnings():
      warnings.simplefilter("error", RuntimeWarning)
      denoised_extreme = gnm_studio._denoise_irradiance_with_albedo(
          extreme_rgb, extreme_albedo, coverage, filter_strength=4.0
      )
    self.assertTrue(np.all(np.isfinite(denoised_extreme)))


if __name__ == "__main__":
  absltest.main()
