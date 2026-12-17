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

import itertools
from typing import Self
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from gnm.prediction.fitter import bounding_box as bounding_box_module
from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import correspondences as correspondences_module
from gnm.prediction.fitter import landmarks as landmarks_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.visualization import canvas as canvas_module
from gnm.prediction.fitter.visualization import gnm_mesh
from gnm.shape import gnm_numpy
from gnm.shape import gnm_test_utils
from gnm.shape.visualization import render_common
from gnm.shape.visualization import render_gnm_mitsuba
import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np


class GNMMeshVisualizerTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls) -> None:
    super().setUpClass()
    cls.gnm_np = gnm_test_utils.load_gnm(gnm_numpy.GNM, "v3", "head")

  def setUp(self) -> None:
    super().setUp()
    self.num_landmarks = 68
    indices = jnp.arange(self.num_landmarks)[:, jnp.newaxis]
    self.correspondences = (
        correspondences_module.LandmarkCorrespondences.create(
            indices=indices,
            weights=jnp.ones((self.num_landmarks, 1)),
        )
    )

  def test_gnm_mesh_visualizer_post_init_validation(self) -> None:
    with self.assertRaisesRegex(ValueError, r"Expected spin_period >= 1"):
      gnm_mesh.GNMMeshVisualizer(gnm_np=self.gnm_np, spin_period=0)
    with self.assertRaisesRegex(ValueError, r"Expected batch_size >= 1"):
      gnm_mesh.GNMMeshVisualizer(gnm_np=self.gnm_np, batch_size=0)
    with self.assertRaisesRegex(
        ValueError, r"Expected canonical_image_size width and height >= 1"
    ):
      gnm_mesh.GNMMeshVisualizer(
          gnm_np=self.gnm_np, canonical_image_size=(0, 64)
      )
    with self.assertRaisesRegex(
        ValueError, r"Expected canonical_image_size width and height >= 1"
    ):
      gnm_mesh.GNMMeshVisualizer(
          gnm_np=self.gnm_np, canonical_image_size=(64, 0)
      )

  def test_gnm_mesh_visualizer_multi_view_observed(self) -> None:
    collection, parameters = self._create_sample_parameters(
        num_people=1, num_frames=2, num_views=2, width=64, height=64
    )
    visualizer = gnm_mesh.GNMMeshVisualizer(
        gnm_np=self.gnm_np,
        batch_size=2,
    )
    renders = visualizer.visualize(collection, parameters)
    self.assertEqual(renders.shape, (1, 2, 2, 64, 64, 3))
    self.assertEqual(renders.dtype, np.uint8)

    mask = jnp.array([[[True, False], [True, True]]])
    collection_masked = collection.replace(mask=mask)
    renders_masked = visualizer.visualize(collection_masked, parameters)
    self.assertEqual(renders_masked.shape, (1, 2, 2, 64, 64, 3))
    self.assertEqual(renders_masked.dtype, np.uint8)

  def test_gnm_mesh_visualizer_with_and_without_canvas_and_batch_size(
      self,
  ) -> None:
    collection, parameters = self._create_sample_parameters(
        num_people=1, num_frames=2, num_views=1, width=64, height=64
    )

    visualizer_default = gnm_mesh.GNMMeshVisualizer(
        gnm_np=self.gnm_np,
        batch_size=2,
    )
    render_default = visualizer_default.visualize(collection, parameters)
    self.assertEqual(render_default.shape, (1, 2, 1, 64, 64, 3))
    self.assertEqual(render_default.dtype, np.uint8)

    constant_canvas_initializer = canvas_module.ConstantBackgroundInitializer(
        color=(128, 128, 128), image_size=(64, 64), per_person=False
    )
    visualizer_constant = gnm_mesh.GNMMeshVisualizer(
        gnm_np=self.gnm_np,
        batch_size=1,
        canvas_initializer=constant_canvas_initializer,
    )
    render_constant = visualizer_constant.visualize(collection, parameters)
    self.assertEqual(render_constant.shape, (1, 2, 1, 64, 64, 3))
    self.assertEqual(render_constant.dtype, np.uint8)

  def test_gnm_mesh_visualizer_with_vertex_colors(self) -> None:
    collection, parameters = self._create_sample_parameters(
        num_people=1, num_frames=2, num_views=1, width=64, height=64
    )
    vertex_colors = np.ones(
        (1, 2, 1, self.gnm_np.num_vertices, 3), dtype=np.float32
    )

    visualizer = gnm_mesh.GNMMeshVisualizer(
        gnm_np=self.gnm_np,
        canvas_initializer=canvas_module.ConstantBackgroundInitializer(
            color=(128, 128, 128), image_size=(64, 64)
        ),
    )
    with (
        mock.patch.object(
            render_gnm_mitsuba.GNMMeshRenderer,
            "from_gnm",
            wraps=render_gnm_mitsuba.GNMMeshRenderer.from_gnm,
        ) as mock_from_gnm,
        mock.patch.object(
            render_gnm_mitsuba.GNMMeshRenderer,
            "render",
            autospec=True,
            side_effect=render_gnm_mitsuba.GNMMeshRenderer.render,
        ) as mock_render,
    ):
      renders = visualizer.visualize(
          collection, parameters, vertex_colors=vertex_colors
      )

    self.assertEqual(renders.shape, (1, 2, 1, 64, 64, 3))
    self.assertEqual(renders.dtype, np.uint8)
    self.assertEqual(mock_from_gnm.call_count, 1)
    self.assertIsNone(mock_from_gnm.call_args.kwargs["texture"])
    self.assertEqual(mock_render.call_count, 1)
    call_kwargs = mock_render.call_args.kwargs
    self.assertIn("vertex_colors", call_kwargs)
    passed_colors = call_kwargs["vertex_colors"]
    self.assertEqual(passed_colors.shape, (2, self.gnm_np.num_vertices, 3))

  def test_gnm_mesh_visualizer_multi_person_shared_scene(self) -> None:
    collection, parameters = self._create_sample_parameters(
        num_people=2, num_frames=1, num_views=1, width=64, height=64
    )
    visualizer = gnm_mesh.GNMMeshVisualizer(
        gnm_np=self.gnm_np,
    )
    with mock.patch.object(
        render_gnm_mitsuba.GNMMeshRenderer,
        "render",
        autospec=True,
        side_effect=render_gnm_mitsuba.GNMMeshRenderer.render,
    ) as mock_render:
      renders = visualizer.visualize(collection, parameters)

    self.assertEqual(renders.shape, (1, 1, 1, 64, 64, 3))
    self.assertEqual(renders.dtype, np.uint8)
    self.assertEqual(mock_render.call_count, 1)
    self.assertTrue(mock_render.call_args.kwargs["multiple_gnms"])
    self.assertEqual(
        mock_render.call_args.kwargs["vertices"].shape,
        (1, 2, self.gnm_np.num_vertices, 3),
    )

    mask = jnp.array([[[True]], [[False]]])
    collection_masked = collection.replace(mask=mask)
    with mock.patch.object(
        render_gnm_mitsuba.GNMMeshRenderer,
        "render",
        autospec=True,
        side_effect=render_gnm_mitsuba.GNMMeshRenderer.render,
    ) as mock_render_masked:
      renders_masked = visualizer.visualize(collection_masked, parameters)

    self.assertEqual(renders_masked.shape, (1, 1, 1, 64, 64, 3))
    self.assertEqual(mock_render_masked.call_count, 1)
    self.assertEqual(
        mock_render_masked.call_args.kwargs["vertices"].shape,
        (1, 1, self.gnm_np.num_vertices, 3),
    )

    unshared_camera = camera_module.Camera(
        rotation=parameter_container.Parameter.create(
            jnp.zeros((1, 3)),
            sharing=parameter_container.ParameterSharing.GLOBAL,
            semantic_rank=1,
        ),
        position=parameter_container.Parameter.create(
            jnp.array([0.0, 0.0, 2.0]),
            sharing=parameter_container.ParameterSharing.GLOBAL,
            semantic_rank=1,
        ),
        focal_length=parameter_container.Parameter.create(
            jnp.array([[[[500.0, 500.0]]], [[[600.0, 600.0]]]]),
            sharing=parameter_container.ParameterSharing.PER_PERSON,
            semantic_rank=1,
        ),
        principal_point=parameter_container.Parameter.create(
            jnp.array([32.0, 32.0]),
            sharing=parameter_container.ParameterSharing.GLOBAL,
            semantic_rank=1,
        ),
        image_size=parameter_container.Parameter.create(
            jnp.array([64.0, 64.0]),
            sharing=parameter_container.ParameterSharing.GLOBAL,
            semantic_rank=1,
        ),
    )
    unshared_parameters = parameters.replace(camera=unshared_camera)
    with self.assertRaisesRegex(
        ValueError,
        r"Shared-scene rendering \(canvas\.shape\[0\] == 1 with num_people"
        r" > 1\)"
        r" requires camera parameters to be shared across people\.",
    ):
      visualizer.visualize(collection, unshared_parameters)

  def test_gnm_mesh_visualizer_per_person(self) -> None:
    collection, parameters = self._create_sample_parameters(
        num_people=2, num_frames=1, num_views=1, width=64, height=64
    )
    per_person_canvas = canvas_module.ConstantBackgroundInitializer(
        color=(128, 128, 128),
        image_size=(64, 64),
        per_person=True,
    )
    visualizer = gnm_mesh.GNMMeshVisualizer(
        gnm_np=self.gnm_np,
        canvas_initializer=per_person_canvas,
    )
    with mock.patch.object(
        render_gnm_mitsuba.GNMMeshRenderer,
        "render",
        autospec=True,
        side_effect=render_gnm_mitsuba.GNMMeshRenderer.render,
    ) as mock_render:
      renders = visualizer.visualize(collection, parameters)

    self.assertEqual(renders.shape, (2, 1, 1, 64, 64, 3))
    self.assertEqual(renders.dtype, np.uint8)
    self.assertEqual(mock_render.call_count, 1)
    for call_object in mock_render.call_args_list:
      self.assertFalse(call_object.kwargs.get("multiple_gnms", False))

  def test_gnm_mesh_visualizer_for_identity_look_at_and_spin(self) -> None:
    collection, parameters = self._create_sample_parameters(
        num_people=2, num_frames=1, num_views=1, width=48, height=64
    )
    visualizer_look_at = gnm_mesh.GNMMeshVisualizer.for_identity(
        self.gnm_np,
        camera_mode=gnm_mesh.CameraMode.LOOK_AT,
        canonical_image_size=(48, 64),
    )
    self.assertEqual(
        set(visualizer_look_at.input_keys),
        {"parameters.gnm.identity", "collection.mask"},
    )
    parameters_no_camera = parameters.replace(camera=None)
    render_look_at = visualizer_look_at.visualize(
        collection, parameters_no_camera
    )
    self.assertEqual(render_look_at.shape, (2, 1, 1, 64, 48, 3))
    self.assertEqual(render_look_at.dtype, np.uint8)

    visualizer_spin = gnm_mesh.GNMMeshVisualizer.for_identity(
        self.gnm_np,
        camera_mode=gnm_mesh.CameraMode.SPIN,
        spin_period=6,
        canonical_image_size=(48, 64),
    )
    render_spin = visualizer_spin.visualize(collection, parameters_no_camera)
    self.assertEqual(render_spin.shape, (2, 6, 1, 64, 48, 3))
    self.assertEqual(render_spin.dtype, np.uint8)

    collection_video, parameters_video = self._create_sample_parameters(
        num_people=2, num_frames=3, num_views=1, width=48, height=64
    )
    parameters_video_no_camera = parameters_video.replace(camera=None)
    render_spin_video = visualizer_spin.visualize(
        collection_video, parameters_video_no_camera
    )
    self.assertEqual(render_spin_video.shape, (2, 6, 1, 64, 48, 3))
    self.assertEqual(render_spin_video.dtype, np.uint8)

  def test_gnm_mesh_visualizer_for_expression_and_for_pose(self) -> None:
    collection, parameters = self._create_sample_parameters(
        num_people=1, num_frames=2, num_views=1, width=48, height=64
    )
    rotations_values = jnp.full(
        (1, 2, 1, self.gnm_np.num_joints, 3), 0.2, dtype=jnp.float32
    )
    rotations_parameter = parameter_container.Parameter.create(
        rotations_values,
        sharing=parameter_container.ParameterSharing.PER_PERSON_FRAME,
        semantic_rank=2,
    )
    self.assertIsInstance(parameters.gnm, param_module.GNMParameters)
    gnm_parameters = parameters.gnm.replace(rotations=rotations_parameter)
    parameters_with_rotations = parameters.replace(
        gnm=gnm_parameters, camera=None
    )

    visualizer_expression = gnm_mesh.GNMMeshVisualizer.for_expression(
        self.gnm_np,
        canonical_image_size=(48, 64),
    )
    expected_non_eye = gnm_mesh.get_non_eye_joint_indices(self.gnm_np)
    self.assertEqual(
        visualizer_expression.zero_rotation_joint_indices,
        expected_non_eye,
    )

    visualizer_custom_zero = gnm_mesh.GNMMeshVisualizer.for_expression(
        self.gnm_np,
        zero_rotation_joint_indices=(0,),
        canonical_image_size=(48, 64),
    )
    self.assertEqual(
        visualizer_custom_zero.zero_rotation_joint_indices,
        (0,),
    )

    with mock.patch.object(
        render_gnm_mitsuba.GNMMeshRenderer,
        "render",
        autospec=True,
        side_effect=render_gnm_mitsuba.GNMMeshRenderer.render,
    ) as mock_render:
      render_expression = visualizer_expression.visualize(
          collection, parameters_with_rotations
      )
    self.assertEqual(render_expression.shape, (1, 2, 1, 64, 48, 3))
    self.assertEqual(render_expression.dtype, np.uint8)
    self.assertEqual(mock_render.call_count, 1)

    visualizer_pose_spin = gnm_mesh.GNMMeshVisualizer.for_pose(
        self.gnm_np,
        camera_mode=gnm_mesh.CameraMode.SPIN,
        spin_period=4,
        canonical_image_size=(48, 64),
    )
    render_pose = visualizer_pose_spin.visualize(
        collection, parameters_with_rotations
    )
    self.assertEqual(render_pose.shape, (1, 2, 1, 64, 48, 3))
    self.assertEqual(render_pose.dtype, np.uint8)

  def test_compute_canonical_camera(self) -> None:
    num_frames = 4
    num_vertices = self.gnm_np.num_vertices
    person_vertices = np.zeros((num_frames, num_vertices, 3), dtype=np.float32)

    world_to_camera_look_at, camera_to_image_look_at = (
        gnm_mesh._compute_canonical_camera(
            gnm_np=self.gnm_np,
            person_vertices=person_vertices,
            camera_mode=gnm_mesh.CameraMode.LOOK_AT,
            image_size=(48, 64),
            share_camera=True,
            spin_period=10,
            is_static_mesh=False,
        )
    )
    self.assertEqual(world_to_camera_look_at.shape, (num_frames, 4, 4))
    self.assertEqual(camera_to_image_look_at.shape, (num_frames, 4, 4))

    world_to_camera_spin_static, camera_to_image_spin_static = (
        gnm_mesh._compute_canonical_camera(
            gnm_np=self.gnm_np,
            person_vertices=person_vertices,
            camera_mode=gnm_mesh.CameraMode.SPIN,
            image_size=(48, 64),
            share_camera=True,
            spin_period=8,
            is_static_mesh=True,
        )
    )
    self.assertEqual(world_to_camera_spin_static.shape, (8, 4, 4))
    self.assertEqual(camera_to_image_spin_static.shape, (4, 4))

    world_to_camera_spin_dynamic, camera_to_image_spin_dynamic = (
        gnm_mesh._compute_canonical_camera(
            gnm_np=self.gnm_np,
            person_vertices=person_vertices,
            camera_mode=gnm_mesh.CameraMode.SPIN,
            image_size=(48, 64),
            share_camera=True,
            spin_period=8,
            is_static_mesh=False,
        )
    )
    self.assertEqual(world_to_camera_spin_dynamic.shape, (num_frames, 4, 4))
    self.assertEqual(camera_to_image_spin_dynamic.shape, (num_frames, 4, 4))

  def test_gnm_mesh_visualizer_canonical_with_canvas_raises_value_error(
      self,
  ) -> None:
    collection, parameters = self._create_sample_parameters(
        num_people=1, num_frames=1, num_views=1, width=48, height=64
    )
    parameters_no_camera = parameters.replace(camera=None)
    visualizer = gnm_mesh.GNMMeshVisualizer.for_identity(
        self.gnm_np,
        camera_mode=gnm_mesh.CameraMode.LOOK_AT,
        canonical_image_size=(48, 64),
    )
    sample_canvas = np.zeros((1, 1, 1, 64, 48, 3), dtype=np.uint8)
    with self.assertRaisesRegex(ValueError, r"does not accept an input canvas"):
      visualizer.visualize(
          collection, parameters_no_camera, canvas=sample_canvas
      )

  def test_gnm_mesh_visualizer_canonical_vertex_colors(self) -> None:
    collection, parameters = self._create_sample_parameters(
        num_people=1, num_frames=2, num_views=1, width=48, height=64
    )
    parameters_no_camera = parameters.replace(camera=None)
    vertex_colors = np.ones(
        (1, 2, 1, self.gnm_np.num_vertices, 3), dtype=np.float32
    )

    visualizer = gnm_mesh.GNMMeshVisualizer.for_identity(
        self.gnm_np,
        camera_mode=gnm_mesh.CameraMode.LOOK_AT,
        canonical_image_size=(48, 64),
    )
    with (
        mock.patch.object(
            render_gnm_mitsuba.GNMMeshRenderer,
            "from_gnm",
            wraps=render_gnm_mitsuba.GNMMeshRenderer.from_gnm,
        ) as mock_from_gnm,
        mock.patch.object(
            render_gnm_mitsuba.GNMMeshRenderer,
            "render",
            autospec=True,
            side_effect=render_gnm_mitsuba.GNMMeshRenderer.render,
        ) as mock_render,
    ):
      renders = visualizer.visualize(
          collection, parameters_no_camera, vertex_colors=vertex_colors
      )
    self.assertEqual(renders.shape, (1, 2, 1, 64, 48, 3))
    self.assertEqual(mock_from_gnm.call_count, 1)
    self.assertIsNone(mock_from_gnm.call_args.kwargs["texture"])
    self.assertEqual(mock_render.call_count, 1)
    call_kwargs = mock_render.call_args.kwargs
    self.assertIn("vertex_colors", call_kwargs)

  def test_gnm_mesh_visualizer_canonical_mask_handling(self) -> None:
    collection, parameters = self._create_sample_parameters(
        num_people=2, num_frames=2, num_views=1, width=48, height=64
    )
    mask = np.array([[[True], [False]], [[False], [False]]], dtype=bool)
    collection = collection.replace(mask=jnp.asarray(mask))
    parameters_no_camera = parameters.replace(camera=None)

    visualizer = gnm_mesh.GNMMeshVisualizer.for_identity(
        self.gnm_np,
        camera_mode=gnm_mesh.CameraMode.LOOK_AT,
        canonical_image_size=(48, 64),
    )
    with mock.patch.object(
        render_gnm_mitsuba.GNMMeshRenderer,
        "render",
        autospec=True,
        side_effect=render_gnm_mitsuba.GNMMeshRenderer.render,
    ) as mock_render:
      renders = visualizer.visualize(collection, parameters_no_camera)

    self.assertEqual(renders.shape, (2, 2, 1, 64, 48, 3))
    self.assertEqual(mock_render.call_count, 1)
    background_color = np.array(
        visualizer.canonical_background_color, dtype=np.uint8
    )
    np.testing.assert_array_equal(renders[0, 1, 0, 0, 0], background_color)
    np.testing.assert_array_equal(renders[1, 0, 0, 0, 0], background_color)
    np.testing.assert_array_equal(renders[1, 1, 0, 0, 0], background_color)

  def test_gnm_mesh_visualizer_input_keys(self) -> None:
    identity_visualizer = gnm_mesh.GNMMeshVisualizer.for_identity(self.gnm_np)
    self.assertNotIn("collection.image", identity_visualizer.input_keys)
    self.assertIn("parameters.gnm.identity", identity_visualizer.input_keys)
    self.assertNotIn("canvas_initializer", identity_visualizer.routing_keys)
    self.assertNotIn("camera_key", identity_visualizer.routing_keys)

    observed_visualizer = gnm_mesh.GNMMeshVisualizer(gnm_np=self.gnm_np)
    self.assertIn("collection.image", observed_visualizer.input_keys)
    self.assertIn("canvas_initializer", observed_visualizer.routing_keys)
    self.assertIn("camera_key", observed_visualizer.routing_keys)

  def test_gnm_mesh_visualizer_wrong_key_root_raises_value_error(
      self,
  ) -> None:
    collection, parameters = self._create_sample_parameters()
    visualizer_bad_identity = gnm_mesh.GNMMeshVisualizer(
        gnm_np=self.gnm_np,
        identity_key=routing.Key[parameter_container.Parameter](
            "collection.identity"
        ),
    )
    with self.assertRaisesRegex(
        ValueError, r"Expected routing key with root 'parameters'"
    ):
      visualizer_bad_identity.visualize(collection, parameters)

    visualizer_bad_mask = gnm_mesh.GNMMeshVisualizer(
        gnm_np=self.gnm_np,
        mask_key=routing.Key[jt.Bool[jt.ArrayLike, "..."]]("parameters.mask"),
    )
    with self.assertRaisesRegex(
        ValueError, r"Expected routing key with root 'collection'"
    ):
      visualizer_bad_mask.visualize(collection, parameters)

  def test_gnm_mesh_visualizer_device_configuration(self) -> None:
    visualizer_default = gnm_mesh.GNMMeshVisualizer(gnm_np=self.gnm_np)
    self.assertEqual(visualizer_default.device, gnm_mesh.RenderDevice.CPU)
    self.assertEqual(visualizer_default.multisample_antialiasing, 2)
    self.assertEmpty(jax.tree.leaves(visualizer_default))

    visualizer_identity = gnm_mesh.GNMMeshVisualizer.for_identity(self.gnm_np)
    self.assertEqual(visualizer_identity.device, gnm_mesh.RenderDevice.CPU)
    self.assertEqual(visualizer_identity.multisample_antialiasing, 2)

    visualizer_expression = gnm_mesh.GNMMeshVisualizer.for_expression(
        self.gnm_np
    )
    self.assertEqual(visualizer_expression.device, gnm_mesh.RenderDevice.CPU)
    self.assertEqual(visualizer_expression.multisample_antialiasing, 2)

    visualizer_pose = gnm_mesh.GNMMeshVisualizer.for_pose(self.gnm_np)
    self.assertEqual(visualizer_pose.device, gnm_mesh.RenderDevice.CPU)
    self.assertEqual(visualizer_pose.multisample_antialiasing, 2)

  def test_canonical_factories_reject_observed_camera_mode(self) -> None:
    with self.assertRaises(ValueError):
      gnm_mesh.GNMMeshVisualizer.for_identity(
          self.gnm_np, camera_mode=gnm_mesh.CameraMode.OBSERVED
      )
    with self.assertRaises(ValueError):
      gnm_mesh.GNMMeshVisualizer.for_expression(
          self.gnm_np, camera_mode=gnm_mesh.CameraMode.OBSERVED
      )
    with self.assertRaises(ValueError):
      gnm_mesh.GNMMeshVisualizer.for_pose(
          self.gnm_np, camera_mode=gnm_mesh.CameraMode.OBSERVED
      )

  def test_visualize_device_switching_and_restoration(self) -> None:
    visualizer = gnm_mesh.GNMMeshVisualizer(
        gnm_np=self.gnm_np,
        device=gnm_mesh.RenderDevice.CPU,
    )
    collection, parameters = self._create_sample_parameters(
        num_people=1, num_frames=1, num_views=1, width=64, height=64
    )
    state = _VariantState("cuda_ad_rgb")
    stub_renderer = _StubRenderer(state)

    with (
        mock.patch.object(gnm_mesh.integrators, "register") as mock_register,
        mock.patch.object(gnm_mesh.mi, "variant", side_effect=state.variant),
        mock.patch.object(
            gnm_mesh.mi, "set_variant", side_effect=state.set_variant
        ),
        mock.patch.object(
            render_gnm_mitsuba.GNMMeshRenderer,
            "from_gnm",
            side_effect=stub_renderer.from_gnm,
        ),
    ):
      visualizer.visualize(collection, parameters)
      mock_register.assert_called_once()
      self.assertEqual(
          stub_renderer.variants_during_calls, ["llvm_ad_rgb", "llvm_ad_rgb"]
      )
      self.assertEqual(state.current, "cuda_ad_rgb")
      visualizer.close()
      self.assertEqual(
          stub_renderer.variants_during_calls,
          ["llvm_ad_rgb", "llvm_ad_rgb", "llvm_ad_rgb"],
      )
      self.assertEqual(state.current, "cuda_ad_rgb")

  def test_renderer_persistence_across_visualize_calls_and_close(
      self,
  ) -> None:
    collection, parameters = self._create_sample_parameters(
        num_people=1, num_frames=2, num_views=1, width=64, height=64
    )
    visualizer = gnm_mesh.GNMMeshVisualizer(
        gnm_np=self.gnm_np,
        batch_size=1,
    )
    with (
        mock.patch.object(
            render_gnm_mitsuba.GNMMeshRenderer,
            "from_gnm",
            wraps=render_gnm_mitsuba.GNMMeshRenderer.from_gnm,
        ) as mock_from_gnm,
        mock.patch.object(
            render_gnm_mitsuba.GNMMeshRenderer,
            "render",
            autospec=True,
            side_effect=render_gnm_mitsuba.GNMMeshRenderer.render,
        ) as mock_render,
        mock.patch.object(
            render_gnm_mitsuba.GNMMeshRenderer,
            "close",
            autospec=True,
            side_effect=render_gnm_mitsuba.GNMMeshRenderer.close,
        ) as mock_close,
    ):
      visualizer.visualize(collection, parameters)
      visualizer.visualize(collection, parameters)
      self.assertEqual(mock_from_gnm.call_count, 1)
      self.assertEqual(mock_render.call_count, 4)
      mock_close.assert_not_called()
      self.assertEqual(
          visualizer._renderer_state,
          gnm_mesh._RendererState(
              variant="llvm_ad_rgb",
              use_null_texture=False,
              num_meshes=1,
          ),
      )
      self.assertNotIn("_renderer", repr(visualizer))
      self.assertNotIn("_renderer_state", repr(visualizer))
      self.assertEqual(
          visualizer,
          gnm_mesh.GNMMeshVisualizer(gnm_np=self.gnm_np, batch_size=1),
      )
      replaced = visualizer.replace(batch_size=2)
      self.assertIsNone(replaced._renderer)
      self.assertIsNone(replaced._renderer_state)

      visualizer.close()
      self.assertEqual(mock_close.call_count, 1)
      self.assertIsNone(visualizer._renderer)
      self.assertIsNone(visualizer._renderer_state)

      visualizer.visualize(collection, parameters)
      self.assertEqual(mock_from_gnm.call_count, 2)
      self.assertEqual(mock_render.call_count, 6)

  def test_canonical_spin_static_mesh_multi_frame_vertex_colors_and_batching(
      self,
  ) -> None:
    collection, parameters = self._create_sample_parameters(
        num_people=1, num_frames=3, num_views=1, width=48, height=64
    )
    parameters_no_camera = parameters.replace(camera=None)
    visualizer = gnm_mesh.GNMMeshVisualizer.for_identity(
        self.gnm_np,
        camera_mode=gnm_mesh.CameraMode.SPIN,
        spin_period=4,
        batch_size=2,
        canonical_image_size=(48, 64),
    )
    vertex_colors = np.ones(
        (1, 3, 1, self.gnm_np.num_vertices, 3), dtype=np.float32
    )
    with mock.patch.object(
        render_gnm_mitsuba.GNMMeshRenderer,
        "render",
        autospec=True,
        side_effect=render_gnm_mitsuba.GNMMeshRenderer.render,
    ) as mock_render:
      renders = visualizer.visualize(
          collection, parameters_no_camera, vertex_colors=vertex_colors
      )
    self.assertEqual(renders.shape, (1, 4, 1, 64, 48, 3))
    self.assertEqual(renders.dtype, np.uint8)
    self.assertEqual(mock_render.call_count, 2)

  def test_rendering_kwargs_fallback_vertex_colors_preserved_across_calls(
      self,
  ) -> None:
    collection, parameters = self._create_sample_parameters(
        num_people=1, num_frames=1, num_views=1, width=64, height=64
    )
    parameters_no_camera = parameters.replace(camera=None)
    fallback_colors = np.full(
        (self.gnm_np.num_vertices, 3), [1.0, 0.0, 0.0], dtype=np.float32
    )
    override_colors = np.full(
        (1, 1, 1, self.gnm_np.num_vertices, 3),
        [0.0, 1.0, 0.0],
        dtype=np.float32,
    )
    visualizer = gnm_mesh.GNMMeshVisualizer.for_identity(
        self.gnm_np,
        camera_mode=gnm_mesh.CameraMode.LOOK_AT,
        canonical_image_size=(64, 64),
        rendering_kwargs={"vertex_colors": fallback_colors, "texture": None},
    )
    with mock.patch.object(
        render_gnm_mitsuba.GNMMeshRenderer,
        "from_gnm",
        wraps=render_gnm_mitsuba.GNMMeshRenderer.from_gnm,
    ) as mock_from_gnm:
      render_override = visualizer.visualize(
          collection, parameters_no_camera, vertex_colors=override_colors
      )
      render_fallback = visualizer.visualize(collection, parameters_no_camera)
    self.assertEqual(mock_from_gnm.call_count, 1)
    self.assertIsNotNone(visualizer._renderer)
    np.testing.assert_allclose(
        visualizer._renderer.vertex_colors, fallback_colors
    )
    self.assertFalse(np.array_equal(render_override, render_fallback))

  def test_multisample_antialiasing_forwarding(self) -> None:
    collection, parameters = self._create_sample_parameters(
        num_people=1, num_frames=1, num_views=1, width=64, height=64
    )
    visualizer = gnm_mesh.GNMMeshVisualizer(
        gnm_np=self.gnm_np,
        multisample_antialiasing=4,
    )
    with mock.patch.object(
        render_gnm_mitsuba.GNMMeshRenderer,
        "from_gnm",
        wraps=render_gnm_mitsuba.GNMMeshRenderer.from_gnm,
    ) as mock_from_gnm:
      visualizer.visualize(collection, parameters)
    self.assertEqual(mock_from_gnm.call_count, 1)
    self.assertEqual(
        mock_from_gnm.call_args.kwargs["multisample_antialiasing"], 4
    )

  def test_rendering_kwargs_spp_and_alpha_forwarding(self) -> None:
    collection, parameters = self._create_sample_parameters(
        num_people=1, num_frames=1, num_views=1, width=64, height=64
    )
    visualizer = gnm_mesh.GNMMeshVisualizer(
        gnm_np=self.gnm_np,
        rendering_kwargs={"alpha": 0.5, "spp": 1},
    )
    with (
        mock.patch.object(
            render_gnm_mitsuba.GNMMeshRenderer,
            "from_gnm",
            wraps=render_gnm_mitsuba.GNMMeshRenderer.from_gnm,
        ) as mock_from_gnm,
        mock.patch.object(
            render_common.MeshRenderOutput,
            "composite",
            autospec=True,
            side_effect=render_common.MeshRenderOutput.composite,
        ) as mock_composite,
    ):
      visualizer.visualize(collection, parameters)
    self.assertEqual(mock_from_gnm.call_count, 1)
    self.assertEqual(mock_from_gnm.call_args.kwargs["spp"], 1)
    self.assertNotIn("alpha", mock_from_gnm.call_args.kwargs)
    self.assertEqual(mock_composite.call_count, 1)
    self.assertEqual(mock_composite.call_args.kwargs["alpha"], 0.5)

  def test_alternating_vertex_colors_closes_and_recreates_renderer(
      self,
  ) -> None:
    collection, parameters = self._create_sample_parameters(
        num_people=1, num_frames=1, num_views=1, width=64, height=64
    )
    vertex_colors = np.ones(
        (1, 1, 1, self.gnm_np.num_vertices, 3), dtype=np.float32
    )
    visualizer = gnm_mesh.GNMMeshVisualizer(
        gnm_np=self.gnm_np,
    )
    with (
        mock.patch.object(
            render_gnm_mitsuba.GNMMeshRenderer,
            "from_gnm",
            wraps=render_gnm_mitsuba.GNMMeshRenderer.from_gnm,
        ) as mock_from_gnm,
        mock.patch.object(
            render_gnm_mitsuba.GNMMeshRenderer,
            "close",
            autospec=True,
            side_effect=render_gnm_mitsuba.GNMMeshRenderer.close,
        ) as mock_close,
    ):
      visualizer.visualize(collection, parameters)
      self.assertEqual(mock_from_gnm.call_count, 1)
      self.assertNotIn("texture", mock_from_gnm.call_args.kwargs)
      self.assertEqual(
          visualizer._renderer_state,
          gnm_mesh._RendererState(
              variant="llvm_ad_rgb",
              use_null_texture=False,
              num_meshes=1,
          ),
      )

      visualizer.visualize(collection, parameters, vertex_colors=vertex_colors)
      self.assertEqual(mock_from_gnm.call_count, 2)
      self.assertIsNone(mock_from_gnm.call_args.kwargs["texture"])
      self.assertEqual(mock_close.call_count, 1)
      self.assertEqual(
          visualizer._renderer_state,
          gnm_mesh._RendererState(
              variant="llvm_ad_rgb",
              use_null_texture=True,
              num_meshes=1,
          ),
      )

  def test_multi_person_shared_scene_varying_active_count_and_colors(
      self,
  ) -> None:
    collection, parameters = self._create_sample_parameters(
        num_people=3, num_frames=3, num_views=1, width=64, height=64
    )
    mask = np.array(
        [
            [[True], [True], [True]],
            [[True], [True], [True]],
            [[True], [False], [True]],
        ],
        dtype=bool,
    )
    collection = collection.replace(mask=jnp.asarray(mask))
    vertex_colors = np.ones(
        (3, 3, 1, self.gnm_np.num_vertices, 3), dtype=np.float32
    )
    visualizer = gnm_mesh.GNMMeshVisualizer(
        gnm_np=self.gnm_np,
    )
    with (
        mock.patch.object(
            render_gnm_mitsuba.GNMMeshRenderer,
            "render",
            autospec=True,
            side_effect=render_gnm_mitsuba.GNMMeshRenderer.render,
        ) as mock_render,
        mock.patch.object(
            render_gnm_mitsuba.GNMMeshRenderer,
            "close",
            autospec=True,
            side_effect=render_gnm_mitsuba.GNMMeshRenderer.close,
        ) as mock_close,
    ):
      renders = visualizer.visualize(
          collection, parameters, vertex_colors=vertex_colors
      )

    self.assertEqual(renders.shape, (1, 3, 1, 64, 64, 3))
    self.assertEqual(renders.dtype, np.uint8)
    self.assertEqual(mock_render.call_count, 2)
    render_shapes = []
    for call_object in mock_render.call_args_list:
      render_shapes.append(call_object.kwargs["vertices"].shape)
    self.assertIn((2, 3, self.gnm_np.num_vertices, 3), render_shapes)
    self.assertIn((1, 2, self.gnm_np.num_vertices, 3), render_shapes)
    self.assertEqual(mock_close.call_count, 1)

  def test_all_false_mask_skips_renderer_creation(self) -> None:
    collection, parameters = self._create_sample_parameters(
        num_people=1, num_frames=2, num_views=1, width=64, height=64
    )
    mask = np.zeros((1, 2, 1), dtype=bool)
    collection_masked = collection.replace(mask=jnp.asarray(mask))

    observed_visualizer = gnm_mesh.GNMMeshVisualizer(
        gnm_np=self.gnm_np,
        canvas_initializer=canvas_module.ConstantBackgroundInitializer(
            color=(50, 50, 50), image_size=(64, 64)
        ),
    )
    with mock.patch.object(
        render_gnm_mitsuba.GNMMeshRenderer,
        "from_gnm",
        wraps=render_gnm_mitsuba.GNMMeshRenderer.from_gnm,
    ) as mock_observed_from_gnm:
      observed_renders = observed_visualizer.visualize(
          collection_masked, parameters
      )
    self.assertEqual(observed_renders.shape, (1, 2, 1, 64, 64, 3))
    mock_observed_from_gnm.assert_not_called()

    parameters_no_camera = parameters.replace(camera=None)
    look_at_visualizer = gnm_mesh.GNMMeshVisualizer.for_identity(
        self.gnm_np,
        camera_mode=gnm_mesh.CameraMode.LOOK_AT,
        canonical_image_size=(64, 64),
    )
    with mock.patch.object(
        render_gnm_mitsuba.GNMMeshRenderer,
        "from_gnm",
        wraps=render_gnm_mitsuba.GNMMeshRenderer.from_gnm,
    ) as mock_look_at_from_gnm:
      canonical_renders = look_at_visualizer.visualize(
          collection_masked, parameters_no_camera
      )
    self.assertEqual(canonical_renders.shape, (1, 2, 1, 64, 64, 3))
    mock_look_at_from_gnm.assert_not_called()

    spin_visualizer = gnm_mesh.GNMMeshVisualizer.for_identity(
        self.gnm_np,
        camera_mode=gnm_mesh.CameraMode.SPIN,
        spin_period=4,
        canonical_image_size=(64, 64),
    )
    with mock.patch.object(
        render_gnm_mitsuba.GNMMeshRenderer,
        "from_gnm",
        wraps=render_gnm_mitsuba.GNMMeshRenderer.from_gnm,
    ) as mock_spin_from_gnm:
      spin_renders = spin_visualizer.visualize(
          collection_masked, parameters_no_camera
      )
    self.assertEqual(spin_renders.shape, (1, 4, 1, 64, 64, 3))
    mock_spin_from_gnm.assert_not_called()

  def test_set_render_device_when_no_prior_variant(self) -> None:
    device_cases = (
        (gnm_mesh.RenderDevice.CPU, ("llvm_ad_rgb",)),
        (gnm_mesh.RenderDevice.GPU, ("cuda_ad_rgb",)),
        (gnm_mesh.RenderDevice.AUTO, ("cuda_ad_rgb", "llvm_ad_rgb")),
    )
    for initial_variant, (device, expected_args) in itertools.product(
        (None, ""), device_cases
    ):
      state = _VariantState(initial_variant)
      with (
          mock.patch.object(gnm_mesh.integrators, "register"),
          mock.patch.object(gnm_mesh.mi, "variant", side_effect=state.variant),
          mock.patch.object(
              gnm_mesh.mi, "set_variant", side_effect=state.set_variant
          ) as mock_set_variant,
      ):
        with gnm_mesh.set_render_device(device):
          self.assertEqual(mock_set_variant.call_count, 1)
          self.assertEqual(mock_set_variant.call_args.args, expected_args)
        self.assertEqual(mock_set_variant.call_count, 1)

  def test_set_render_device_switches_and_restores_different_variant(
      self,
  ) -> None:
    cases = (
        (gnm_mesh.RenderDevice.CPU, "cuda_ad_rgb", ("llvm_ad_rgb",)),
        (gnm_mesh.RenderDevice.GPU, "llvm_ad_rgb", ("cuda_ad_rgb",)),
        (
            gnm_mesh.RenderDevice.AUTO,
            "scalar_rgb",
            ("cuda_ad_rgb", "llvm_ad_rgb"),
        ),
    )
    for device, prior_variant, entry_args in cases:
      state = _VariantState(prior_variant)
      with (
          mock.patch.object(gnm_mesh.integrators, "register"),
          mock.patch.object(gnm_mesh.mi, "variant", side_effect=state.variant),
          mock.patch.object(
              gnm_mesh.mi, "set_variant", side_effect=state.set_variant
          ) as mock_set_variant,
      ):
        with gnm_mesh.set_render_device(device):
          self.assertEqual(mock_set_variant.call_count, 1)
          self.assertEqual(mock_set_variant.call_args.args, entry_args)
        self.assertEqual(mock_set_variant.call_count, 2)
        self.assertEqual(mock_set_variant.call_args.args, (prior_variant,))
        self.assertEqual(state.current, prior_variant)

  def test_set_render_device_no_op_when_matching_variant_active(self) -> None:
    cases = (
        (gnm_mesh.RenderDevice.CPU, "llvm_ad_rgb"),
        (gnm_mesh.RenderDevice.GPU, "cuda_ad_rgb"),
        (gnm_mesh.RenderDevice.AUTO, "cuda_ad_rgb"),
        (gnm_mesh.RenderDevice.AUTO, "llvm_ad_rgb"),
    )
    for device, active_variant in cases:
      with (
          mock.patch.object(gnm_mesh.integrators, "register"),
          mock.patch.object(
              gnm_mesh.mi, "variant", return_value=active_variant
          ),
          mock.patch.object(gnm_mesh.mi, "set_variant") as mock_set_variant,
      ):
        with gnm_mesh.set_render_device(device):
          pass
        mock_set_variant.assert_not_called()

  def test_set_render_device_restores_on_exception(self) -> None:
    state = _VariantState("cuda_ad_rgb")
    variant_inside_context: str | None = None

    with (
        mock.patch.object(gnm_mesh.integrators, "register"),
        mock.patch.object(gnm_mesh.mi, "variant", side_effect=state.variant),
        mock.patch.object(
            gnm_mesh.mi, "set_variant", side_effect=state.set_variant
        ) as mock_set_variant,
    ):
      with self.assertRaisesRegex(RuntimeError, "boom"):
        with gnm_mesh.set_render_device(gnm_mesh.RenderDevice.CPU):
          variant_inside_context = state.current
          raise RuntimeError("boom")
      self.assertEqual(variant_inside_context, "llvm_ad_rgb")
      self.assertEqual(mock_set_variant.call_count, 2)
      self.assertEqual(mock_set_variant.call_args.args, ("cuda_ad_rgb",))
      self.assertEqual(state.current, "cuda_ad_rgb")

  def test_visualize_none_parameters_raises_value_error_without_setting_variant(
      self,
  ) -> None:
    visualizer = gnm_mesh.GNMMeshVisualizer(gnm_np=self.gnm_np)
    collection, _ = self._create_sample_parameters()
    with (
        mock.patch.object(gnm_mesh.mi, "set_variant") as mock_set_variant,
        self.assertRaisesRegex(
            ValueError, r"GNMMeshVisualizer requires non-None parameters\."
        ),
    ):
      visualizer.visualize(collection, None)
    mock_set_variant.assert_not_called()

  def test_visualize_raw_camera_instance_in_camera_key(self) -> None:
    collection, parameters = self._create_sample_parameters(
        num_people=1, num_frames=1, num_views=1, width=64, height=64
    )
    raw_camera = camera_module.Camera.create(
        position=jnp.array([0.0, 0.0, 2.0]),
        focal_length=(500.0, 500.0),
        principal_point=(32.0, 32.0),
        image_size=(64, 64),
    )
    parameters_with_raw_camera = parameters.replace(camera=raw_camera)
    visualizer = gnm_mesh.GNMMeshVisualizer(gnm_np=self.gnm_np)
    with mock.patch.object(
        render_gnm_mitsuba.GNMMeshRenderer,
        "render",
        autospec=True,
        side_effect=render_gnm_mitsuba.GNMMeshRenderer.render,
    ) as mock_render:
      renders = visualizer.visualize(collection, parameters_with_raw_camera)
    self.assertEqual(renders.shape, (1, 1, 1, 64, 64, 3))
    self.assertEqual(renders.dtype, np.uint8)
    self.assertEqual(mock_render.call_count, 1)

  def test_get_non_eye_joint_indices(self) -> None:
    non_eye_indices = gnm_mesh.get_non_eye_joint_indices(self.gnm_np)
    self.assertIsInstance(non_eye_indices, tuple)
    eye_names = {name.lower() for name in gnm_mesh.DEFAULT_EYE_JOINT_NAMES}
    for joint_index in non_eye_indices:
      self.assertNotIn(self.gnm_np.joint_names[joint_index].lower(), eye_names)

  def _create_sample_parameters(
      self,
      *,
      num_people: int = 1,
      num_frames: int = 2,
      num_views: int = 1,
      width: int = 64,
      height: int = 64,
  ) -> tuple[
      collection_module.Collection,
      param_module.FittingParameters,
  ]:
    coordinates = jnp.zeros(
        (num_people, num_frames, num_views, self.num_landmarks, 2)
    )
    landmarks_data = landmarks_module.Landmarks.create(
        points=coordinates,
        correspondences=self.correspondences,
    )

    gnm_parameters = param_module.GNMParameters.create(
        identity=parameter_container.Parameter.create(
            jnp.zeros((num_people, 1, 1, self.gnm_np.identity_dim)),
            sharing=parameter_container.ParameterSharing.PER_PERSON,
            semantic_rank=1,
        ),
        expression=parameter_container.Parameter.create(
            jnp.zeros((num_people, num_frames, 1, self.gnm_np.expression_dim)),
            sharing=parameter_container.ParameterSharing.PER_PERSON_FRAME,
            semantic_rank=1,
        ),
        rotations=parameter_container.Parameter.create(
            jnp.zeros((num_people, num_frames, 1, self.gnm_np.num_joints, 3)),
            sharing=parameter_container.ParameterSharing.PER_PERSON_FRAME,
            semantic_rank=2,
        ),
        translation=parameter_container.Parameter.create(
            jnp.zeros((num_people, num_frames, 1, 3)),
            sharing=parameter_container.ParameterSharing.PER_PERSON_FRAME,
            semantic_rank=1,
        ),
    )

    camera_instance = camera_module.Camera.create(
        position=jnp.array([0.0, 0.0, 2.0]),
        focal_length=(500.0, 500.0),
        principal_point=(float(width) / 2.0, float(height) / 2.0),
        image_size=(width, height),
    )
    camera_parameters = camera_instance

    boxes = bounding_box_module.BoundingBox.create(
        xyxy=jnp.broadcast_to(
            jnp.array([10.0, 10.0, 30.0, 30.0]),
            (num_people, num_frames, num_views, 4),
        ),
        confidence=jnp.ones((num_people, num_frames, num_views)),
    )

    image_data = jnp.full(
        (1, num_frames, num_views, height, width, 3),
        100,
        dtype=jnp.uint8,
    )

    collection = collection_module.Collection.create(
        landmarks=landmarks_data,
        boxes=boxes,
        image=image_data,
        mask=jnp.ones((num_people, num_frames, num_views), dtype=jnp.bool_),
    )
    parameters = param_module.FittingParameters(
        gnm=gnm_parameters,
        camera=camera_parameters,
    )
    return collection, parameters


class _VariantState:
  """Mutable Mitsuba variant state stub for unit tests.

  Attributes:
    current: Currently active Mitsuba variant name, or `None` before
      initialization.
  """

  def __init__(self, initial_variant: str | None = None) -> None:
    self.current = initial_variant

  def variant(self) -> str | None:
    return self.current

  def set_variant(self, variant: str, *unused_variants: str) -> None:
    self.current = variant


class _StubRenderer:
  """Mitsuba renderer test double recording active variants across calls.

  Attributes:
    variant_state: Mutable `_VariantState` tracking the active Mitsuba variant.
    variants_during_calls: Variant names recorded during `from_gnm`, `render`,
      and `close` calls.
  """

  def __init__(self, variant_state: _VariantState) -> None:
    self.variant_state = variant_state
    self.variants_during_calls: list[str | None] = []

  def from_gnm(
      self,
      gnm_np: gnm_numpy.GNM,
      *,
      triangles: render_common.TriangleGroups = "~eye_exteriors",
      texture: render_common.Texture = render_common.DEFAULT_TEXTURE,
      multisample_antialiasing: int = 1,
      vertex_colors: jt.Float[np.ndarray, "... V 3"] | None = None,
      include_shading: bool = True,
      ambient_light: float = 0.0,
      backface_culling: bool = True,
      verbose: bool = False,
      spp: int = 4,
  ) -> Self:
    del gnm_np, triangles, texture, multisample_antialiasing
    del vertex_colors, include_shading, ambient_light, backface_culling
    del verbose, spp
    self.variants_during_calls.append(self.variant_state.current)
    return self

  def render(
      self,
      *,
      vertices: jt.Float[np.ndarray, "N *M V 3"],
      world_to_camera: jt.Float[np.ndarray, "*B 4 4"],
      camera_to_image: (
          jt.Float[np.ndarray, "*B 4 4"] | jt.Float[np.ndarray, "*B 3 3"]
      ),
      image_size: tuple[int, int],
      vertex_colors: jt.Float[np.ndarray, "N *M V 3"] | None = None,
      multiple_gnms: bool = False,
  ) -> render_common.MeshRenderOutput:
    del vertices, world_to_camera, camera_to_image
    del vertex_colors, multiple_gnms
    self.variants_during_calls.append(self.variant_state.current)
    width, height = image_size
    return render_common.MeshRenderOutput(
        image=np.zeros((1, height, width, 3), dtype=np.uint8),
        alpha=np.ones((1, height, width, 1), dtype=np.float32),
    )

  def close(self) -> None:
    self.variants_during_calls.append(self.variant_state.current)


if __name__ == "__main__":
  absltest.main()
