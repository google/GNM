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

from absl.testing import absltest
from absl.testing import parameterized
from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import correspondences as correspondences_module
from gnm.prediction.fitter import forward as forward_module
from gnm.prediction.fitter import landmarks as landmarks_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter.visualization import canvas as canvas_module
from gnm.prediction.fitter.visualization import landmarks as landmark_visualization
from gnm.shape import gnm_jax
from gnm.shape import gnm_numpy
from gnm.shape import gnm_testing_factory_mixins
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np

_TESTED_GNM_SHAPE_VERSION = gnm_numpy.GNMMajorVersion.V3


class PlaceholderGNM(
    gnm_numpy.GNM,
    gnm_testing_factory_mixins.GNMTestingFactoryMethodsMixin,
):
  """Concrete NumPy GNM subclass with testing factory methods."""


class _CustomCorrespondences:
  """Minimal CorrespondencesProtocol implementation for fallback testing."""

  def __init__(self, vertex_indices: jt.Int[np.ndarray, "L"]) -> None:
    self._vertex_indices = np.asarray(vertex_indices, dtype=np.int32)

  @property
  def num_points(self) -> int:
    return int(self._vertex_indices.shape[0])

  def apply(
      self, vertices: jt.Float[jt.Array, "... V 3"]
  ) -> jt.Float[jt.Array, "... L 3"]:
    return vertices[..., self._vertex_indices, :]


class LandmarkVisualizationTest(parameterized.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.canvas_height = 120
    self.canvas_width = 120
    self.base_image = np.zeros(
        (self.canvas_height, self.canvas_width, 3), dtype=np.uint8
    )
    self.sample_coordinates = np.array(
        [
            [20.0, 20.0],
            [40.0, 30.0],
            [60.0, 60.0],
            [80.0, 70.0],
            [100.0, 100.0],
        ],
        dtype=np.float32,
    )
    self.sample_connectivity = np.array(
        [[0, 1], [1, 2], [2, 3], [3, 4]], dtype=np.int32
    )

  def test_image_with_landmarks_basic(self) -> None:
    rendered_image = landmark_visualization.image_with_landmarks(
        image=self.base_image,
        coordinates=self.sample_coordinates,
        connectivity=self.sample_connectivity,
        circle_radius=2.0,
        line_thickness=1.0,
    )
    self.assertEqual(rendered_image.shape, self.base_image.shape)
    self.assertEqual(rendered_image.dtype, np.uint8)
    self.assertGreater(np.sum(rendered_image), 0)

  def test_out_of_bounds_and_nan_landmarks(self) -> None:
    corrupted_coordinates = np.array(
        [
            [-50.0, 50.0],
            [150.0, 50.0],
            [np.nan, np.nan],
            [50.0, np.nan],
            [60.0, 60.0],
        ],
        dtype=np.float32,
    )
    connectivity_with_nans = np.array(
        [[0, 1], [1, 2], [2, 3], [3, 4]], dtype=np.int32
    )

    rendered_image = landmark_visualization.image_with_landmarks(
        image=self.base_image,
        coordinates=corrupted_coordinates,
        connectivity=connectivity_with_nans,
    )
    self.assertEqual(rendered_image.shape, self.base_image.shape)
    self.assertGreater(np.sum(rendered_image), 0)

  def test_subpixel_upscaling_shape_preservation(self) -> None:
    rendered_copy = landmark_visualization.image_with_landmarks(
        image=self.base_image,
        coordinates=self.sample_coordinates,
        connectivity=self.sample_connectivity,
        circle_radius=0.5,
        line_thickness=0.5,
        circle_thickness=0.5,
        copy=True,
    )
    self.assertEqual(rendered_copy.shape, self.base_image.shape)

    image_for_inplace = self.base_image.copy()
    rendered_inplace = landmark_visualization.image_with_landmarks(
        image=image_for_inplace,
        coordinates=self.sample_coordinates,
        connectivity=self.sample_connectivity,
        circle_radius=0.5,
        line_thickness=0.5,
        circle_thickness=0.5,
        copy=False,
    )
    self.assertEqual(rendered_inplace.shape, self.base_image.shape)
    self.assertEqual(image_for_inplace.shape, self.base_image.shape)

  def test_line_color_none_defaults_to_connected_landmark_colors_mean(
      self,
  ) -> None:
    two_point_coordinates = np.array(
        [[20.0, 20.0], [60.0, 20.0]], dtype=np.float32
    )
    single_edge_connectivity = np.array([[0, 1]], dtype=np.int32)
    custom_landmark_colors = np.array(
        [[100, 0, 0], [200, 0, 0]], dtype=np.uint8
    )

    rendered_image = landmark_visualization.image_with_landmarks(
        image=self.base_image,
        coordinates=two_point_coordinates,
        connectivity=single_edge_connectivity,
        landmark_colors=custom_landmark_colors,
        line_color=None,
        line_thickness=1.0,
    )
    expected_mean_edge_color = (150, 0, 0)
    self.assertTrue(
        np.any(np.all(rendered_image == expected_mean_edge_color, axis=-1))
    )

  def test_line_color_overrides_connected_mean(self) -> None:
    two_point_coordinates = np.array(
        [[20.0, 20.0], [60.0, 20.0]], dtype=np.float32
    )
    single_edge_connectivity = np.array([[0, 1]], dtype=np.int32)
    custom_landmark_colors = np.array(
        [[100, 0, 0], [200, 0, 0]], dtype=np.uint8
    )
    custom_line_color = (0, 255, 0)

    rendered_image = landmark_visualization.image_with_landmarks(
        image=self.base_image,
        coordinates=two_point_coordinates,
        connectivity=single_edge_connectivity,
        landmark_colors=custom_landmark_colors,
        line_color=custom_line_color,
        line_thickness=1.0,
    )
    expected_mean_edge_color = (150, 0, 0)
    self.assertTrue(
        np.any(np.all(rendered_image == custom_line_color, axis=-1))
    )
    self.assertFalse(
        np.any(np.all(rendered_image == expected_mean_edge_color, axis=-1))
    )

  def test_line_colors_has_highest_precedence(self) -> None:
    two_point_coordinates = np.array(
        [[20.0, 20.0], [60.0, 20.0]], dtype=np.float32
    )
    single_edge_connectivity = np.array([[0, 1]], dtype=np.int32)
    custom_landmark_colors = np.array(
        [[100, 0, 0], [200, 0, 0]], dtype=np.uint8
    )
    custom_line_color = (0, 255, 0)
    override_line_colors = np.array([[0, 0, 255]], dtype=np.uint8)

    rendered_image = landmark_visualization.image_with_landmarks(
        image=self.base_image,
        coordinates=two_point_coordinates,
        connectivity=single_edge_connectivity,
        landmark_colors=custom_landmark_colors,
        line_color=custom_line_color,
        line_colors=override_line_colors,
        line_thickness=1.0,
    )
    expected_line_color = (0, 0, 255)
    self.assertTrue(
        np.any(np.all(rendered_image == expected_line_color, axis=-1))
    )
    self.assertFalse(
        np.any(np.all(rendered_image == custom_line_color, axis=-1))
    )

  def test_invalid_landmarks_and_hiding(self) -> None:
    validity_mask = np.array([True, True, False, False, True], dtype=bool)

    hidden_rendered = landmark_visualization.image_with_landmarks(
        image=self.base_image,
        coordinates=self.sample_coordinates,
        is_valid=validity_mask,
        hide_invalid_landmarks=True,
    )

    shown_rendered = landmark_visualization.image_with_landmarks(
        image=self.base_image,
        coordinates=self.sample_coordinates,
        is_valid=validity_mask,
        hide_invalid_landmarks=False,
    )

    self.assertGreater(np.sum(shown_rendered), np.sum(hidden_rendered))

  def test_invalid_edge_mask_sets_invalid_color(self) -> None:
    two_point_coordinates = np.array(
        [[20.0, 20.0], [60.0, 20.0]], dtype=np.float32
    )
    single_edge_connectivity = np.array([[0, 1]], dtype=np.int32)
    validity_mask = np.array([True, False], dtype=bool)
    invalid_indicator_color = (255, 0, 0)

    rendered_image = landmark_visualization.image_with_landmarks(
        image=self.base_image,
        coordinates=two_point_coordinates,
        connectivity=single_edge_connectivity,
        is_valid=validity_mask,
        invalid_color=invalid_indicator_color,
        line_color=(0, 255, 0),
    )
    self.assertTrue(
        np.any(np.all(rendered_image == invalid_indicator_color, axis=-1))
    )

  def test_draw_multi_person_landmarks(self) -> None:
    coords_2p = np.stack(
        [self.sample_coordinates, self.sample_coordinates + 10.0], axis=0
    )
    rendered = landmark_visualization.draw_multi_person_landmarks(
        image=self.base_image,
        coordinates=coords_2p,
        connectivity=self.sample_connectivity,
        circle_radius=2.0,
        line_thickness=1.0,
    )
    self.assertEqual(rendered.shape, self.base_image.shape)
    self.assertEqual(rendered.dtype, np.uint8)
    self.assertGreater(np.sum(rendered), 0)

  def test_draw_landmarks_overlay(self) -> None:
    fitted_coordinates = self.sample_coordinates + 2.0
    overlay = landmark_visualization.draw_landmarks_overlay(
        image=self.base_image,
        target_landmarks=self.sample_coordinates,
        fitted_landmarks=fitted_coordinates,
        connectivity=self.sample_connectivity,
        landmark_radius=2,
        line_thickness=1,
    )
    self.assertEqual(overlay.shape, self.base_image.shape)
    self.assertEqual(overlay.dtype, np.uint8)
    self.assertGreater(np.sum(overlay), 0)

  def test_landmark_visualizer_single_person(self) -> None:
    image = np.zeros((1, 1, 1, 120, 120, 3), dtype=np.uint8)
    collection = collection_module.Collection.from_single_image(
        points=self.sample_coordinates, image=image
    )
    visualizer = landmark_visualization.LandmarkVisualizer()
    canvas = visualizer.visualize(collection)
    self.assertEqual(canvas.shape, (1, 1, 1, 120, 120, 3))
    self.assertGreater(np.sum(canvas), 0)

  def test_landmark_visualizer_multi_person(self) -> None:
    coords_2p = np.stack(
        [self.sample_coordinates, self.sample_coordinates + 10.0]
    )
    image = np.zeros((2, 1, 1, 120, 120, 3), dtype=np.uint8)
    collection = collection_module.Collection.from_multi_person_images(
        points=coords_2p, image=image
    )
    visualizer = landmark_visualization.LandmarkVisualizer()
    canvas = visualizer.visualize(collection)
    self.assertEqual(canvas.shape, (2, 1, 1, 120, 120, 3))
    self.assertGreater(np.sum(canvas[0]), 0)
    self.assertGreater(np.sum(canvas[1]), 0)

  def test_landmark_visualizer_mask_filtering(self) -> None:
    coords_2p = np.stack(
        [self.sample_coordinates, self.sample_coordinates + 10.0]
    )
    image = np.zeros((2, 1, 1, 120, 120, 3), dtype=np.uint8)
    mask = np.array([[[True]], [[False]]], dtype=bool)
    collection = collection_module.Collection.from_multi_person_images(
        points=coords_2p, image=image, mask=mask
    )
    initializer = canvas_module.ConstantBackgroundInitializer(
        color=(0, 0, 0), image_size=(120, 120), per_person=True
    )
    visualizer = landmark_visualization.LandmarkVisualizer(
        canvas_initializer=initializer
    )
    canvas = visualizer.visualize(collection)
    self.assertEqual(canvas.shape, (2, 1, 1, 120, 120, 3))
    self.assertGreater(np.sum(canvas[0]), 0)
    self.assertEqual(np.sum(canvas[1]), 0)

  def test_draw_landmarks_overlay_residual_lines_and_copy(self) -> None:
    target = np.array([[20.0, 60.0], [100.0, 60.0]], dtype=np.float32)
    fitted = np.array([[20.0, 20.0], [100.0, 20.0]], dtype=np.float32)
    base_copy = self.base_image.copy()

    no_residuals = landmark_visualization.draw_landmarks_overlay(
        image=base_copy,
        target_landmarks=target,
        fitted_landmarks=fitted,
        landmark_radius=2,
        show_residual_lines=False,
        copy=True,
    )
    self.assertEqual(np.sum(base_copy), 0)
    self.assertEqual(tuple(no_residuals[40, 20]), (0, 0, 0))
    self.assertEqual(tuple(no_residuals[60, 20]), (0, 255, 255))
    self.assertEqual(tuple(no_residuals[20, 20]), (255, 127, 80))

    with_residuals = landmark_visualization.draw_landmarks_overlay(
        image=base_copy,
        target_landmarks=target,
        fitted_landmarks=fitted,
        landmark_radius=2,
        show_residual_lines=True,
        copy=False,
    )
    self.assertIs(with_residuals, base_copy)
    for row, col in ((40, 20), (40, 100)):
      pixel = with_residuals[row, col]
      self.assertGreater(int(pixel[0]), 200)
      self.assertEqual(int(pixel[0]), int(pixel[1]))
      self.assertEqual(int(pixel[2]), 0)
    self.assertEqual(tuple(with_residuals[60, 20]), (0, 255, 255))
    self.assertEqual(tuple(with_residuals[20, 20]), (255, 127, 80))

  def test_draw_landmarks_overlay_residual_lines_respects_validity_and_nan(
      self,
  ) -> None:
    target = np.array(
        [[20.0, 60.0], [60.0, 60.0], [100.0, 60.0]], dtype=np.float32
    )
    fitted = np.array(
        [[20.0, 20.0], [60.0, 20.0], [100.0, np.nan]], dtype=np.float32
    )
    is_valid = np.array([True, False, True], dtype=bool)
    overlay = landmark_visualization.draw_landmarks_overlay(
        image=self.base_image,
        target_landmarks=target,
        fitted_landmarks=fitted,
        is_valid=is_valid,
        hide_invalid_landmarks=True,
        show_residual_lines=True,
    )
    valid_residual_pixel = overlay[40, 20]
    self.assertGreater(int(valid_residual_pixel[0]), 200)
    self.assertEqual(int(valid_residual_pixel[0]), int(valid_residual_pixel[1]))
    self.assertEqual(int(valid_residual_pixel[2]), 0)
    self.assertEqual(tuple(overlay[40, 60]), (0, 0, 0))
    self.assertEqual(tuple(overlay[40, 100]), (0, 0, 0))

  def _make_placeholder_scene(
      self,
      *,
      num_people: int = 1,
      num_frames: int = 1,
      num_views: int = 1,
      with_correspondences: bool = True,
      use_camera_parameters: bool = True,
      skew: float = 0.0,
      focal_length: tuple[float, float] = (100.0, 120.0),
      camera_position: tuple[float, float, float] = (0.0, 0.0, -2.0),
  ) -> tuple[
      PlaceholderGNM,
      collection_module.Collection,
      param_module.FittingParameters,
  ]:
    num_vertices = 5
    template_vertices = np.array(
        [
            [-0.15, -0.15, 0.0],
            [0.15, -0.15, 0.0],
            [0.0, 0.0, 0.0],
            [-0.15, 0.15, 0.0],
            [0.15, 0.15, 0.0],
        ],
        dtype=np.float32,
    )
    gnm_np = PlaceholderGNM.from_placeholder(
        major_version=_TESTED_GNM_SHAPE_VERSION,
        template_vertex_positions=template_vertices,
        vertex_identity_basis=np.zeros((1, num_vertices, 3), dtype=np.float32),
        expression_basis=np.zeros((1, num_vertices, 3), dtype=np.float32),
        skinning_weights=np.ones((1, num_vertices), dtype=np.float32),
        mirror_indices=np.arange(num_vertices, dtype=np.int32),
        joint_regressor=np.zeros((1, num_vertices), dtype=np.float32),
        pose_correctives_regressor=np.zeros(
            (9, num_vertices * 3), dtype=np.float32
        ),
        vertex_groups=np.zeros((1, num_vertices), dtype=np.float32),
    )
    landmark_indices = np.arange(num_vertices, dtype=np.int32)
    if with_correspondences:
      correspondences = correspondences_module.LandmarkCorrespondences.create(
          indices=landmark_indices
      )
    else:
      correspondences = None
    num_landmarks = int(landmark_indices.shape[0])
    target_points = np.broadcast_to(
        self.sample_coordinates[:num_landmarks],
        (num_people, num_frames, num_views, num_landmarks, 2),
    ).copy()
    landmarks_obj = landmarks_module.Landmarks.create(
        points=target_points,
        correspondences=correspondences,
        connectivity=self.sample_connectivity[: num_landmarks - 1],
    )
    image = np.zeros(
        (num_people, num_frames, num_views, 120, 120, 3), dtype=np.uint8
    )
    collection = collection_module.Collection.create(
        image=image, landmarks=landmarks_obj
    )
    camera_batch_shape = (1, num_frames, num_views)
    if num_frames == 1 and num_views == 1:
      camera_sharing = parameter_container.ParameterSharing.GLOBAL
    else:
      camera_sharing = parameter_container.ParameterSharing.PER_FRAME_VIEW
    camera = camera_module.Camera.create(
        rotation=np.zeros((*camera_batch_shape, 3), dtype=np.float32),
        position=np.broadcast_to(
            np.asarray(camera_position, dtype=np.float32),
            (*camera_batch_shape, 3),
        ),
        focal_length=np.broadcast_to(
            np.asarray(focal_length, dtype=np.float32),
            (*camera_batch_shape, 2),
        ),
        principal_point=np.broadcast_to(
            np.asarray([60.0, 60.0], dtype=np.float32),
            (*camera_batch_shape, 2),
        ),
        image_size=(120, 120),
        skew=np.full(camera_batch_shape, skew, dtype=np.float32),
        sharing=camera_sharing,
    )
    gnm_parameters = param_module.GNMParameters.create(
        identity=parameter_container.Parameter.create(
            jnp.zeros(
                (num_people, 1, 1, gnm_np.identity_dim), dtype=jnp.float32
            ),
            sharing=parameter_container.ParameterSharing.PER_PERSON,
            semantic_rank=1,
        ),
        expression=parameter_container.Parameter.create(
            jnp.zeros(
                (num_people, num_frames, 1, gnm_np.expression_dim),
                dtype=jnp.float32,
            ),
            sharing=parameter_container.ParameterSharing.PER_PERSON_FRAME,
            semantic_rank=1,
        ),
        rotations=parameter_container.Parameter.create(
            jnp.zeros(
                (num_people, num_frames, 1, gnm_np.num_joints, 3),
                dtype=jnp.float32,
            ),
            sharing=parameter_container.ParameterSharing.PER_PERSON_FRAME,
            semantic_rank=2,
        ),
        translation=parameter_container.Parameter.create(
            jnp.zeros((num_people, num_frames, 1, 3), dtype=np.float32),
            sharing=parameter_container.ParameterSharing.PER_PERSON_FRAME,
            semantic_rank=1,
        ),
    )
    if use_camera_parameters:
      parameters = param_module.FittingParameters.create(
          gnm=gnm_parameters,
          camera=camera,
      )
    else:
      parameters = param_module.FittingParameters.create(
          gnm=gnm_parameters
      ).replace(camera=camera)
    return gnm_np, collection, parameters

  def test_reprojected_landmark_visualizer_renders_projected_points(
      self,
  ) -> None:
    gnm_np, collection, parameters = self._make_placeholder_scene(
        num_people=2,
        num_frames=3,
        num_views=2,
        use_camera_parameters=False,
        skew=12.5,
        focal_length=(105.0, 135.0),
    )
    gnm_jnp = gnm_jax.GNM.from_gnm(gnm_np)
    visualizer = landmark_visualization.ReprojectedLandmarkVisualizer.from_gnm(
        gnm_jnp=gnm_jnp
    )
    baseline_canvas = visualizer.canvas_initializer.visualize(
        collection, parameters
    )
    canvas = visualizer.visualize(collection, parameters)
    self.assertEqual(canvas.shape, (2, 3, 2, 120, 120, 3))
    self.assertFalse(np.array_equal(canvas, baseline_canvas))

  def test_reprojected_landmark_visualizer_nan_coordinates_renders_empty(
      self,
  ) -> None:
    gnm_np, collection, parameters = self._make_placeholder_scene()
    gnm_jnp = gnm_jax.GNM.from_gnm(gnm_np)

    def _nan_forward(
        parameters: param_module.FittingParameters,
        collection: collection_module.Collection,
    ) -> forward_module.ForwardOutput:
      output = forward_module.landmark_fitting_forward(
          gnm_jnp=gnm_jnp, parameters=parameters, collection=collection
      )
      assert output.landmarks_2d is not None
      return output.replace(
          landmarks_2d=jnp.full_like(output.landmarks_2d, jnp.nan)
      )

    visualizer = landmark_visualization.ReprojectedLandmarkVisualizer(
        forward_fn=_nan_forward
    )
    expected_canvas = visualizer.canvas_initializer.visualize(
        collection, parameters
    )
    canvas = visualizer.visualize(collection, parameters)
    np.testing.assert_array_equal(canvas, expected_canvas)

  def test_reprojected_landmark_custom_correspondences_and_all_masked(
      self,
  ) -> None:
    gnm_np, collection, parameters = self._make_placeholder_scene()
    gnm_jnp = gnm_jax.GNM.from_gnm(gnm_np)
    custom_corr = _CustomCorrespondences(np.array([0, 1, 2], dtype=np.int32))
    assert isinstance(collection.landmarks, landmarks_module.Landmarks)
    custom_landmarks = landmarks_module.Landmarks.create(
        points=collection.landmarks.points[:, :, :, :3, :],
        correspondences=custom_corr,
    )
    unmasked_collection = collection_module.Collection.create(
        image=collection.image,
        landmarks=custom_landmarks,
    )
    visualizer = landmark_visualization.ReprojectedLandmarkVisualizer.from_gnm(
        gnm_jnp=gnm_jnp
    )
    unmasked_baseline = visualizer.canvas_initializer.visualize(
        unmasked_collection, parameters
    )
    unmasked_canvas = visualizer.visualize(unmasked_collection, parameters)
    self.assertFalse(np.array_equal(unmasked_canvas, unmasked_baseline))

    masked_collection = collection_module.Collection.create(
        image=collection.image,
        landmarks=custom_landmarks,
        mask=np.zeros((1, 1, 1), dtype=bool),
    )
    masked_baseline = visualizer.canvas_initializer.visualize(
        masked_collection, parameters
    )
    masked_canvas = visualizer.visualize(masked_collection, parameters)
    np.testing.assert_array_equal(masked_canvas, masked_baseline)

  def test_reprojected_landmark_visualizer_errors(self) -> None:
    gnm_np, collection, parameters = self._make_placeholder_scene(
        with_correspondences=False
    )
    gnm_jnp = gnm_jax.GNM.from_gnm(gnm_np)
    visualizer = landmark_visualization.ReprojectedLandmarkVisualizer.from_gnm(
        gnm_jnp=gnm_jnp
    )
    with self.assertRaises(ValueError):
      visualizer.visualize(collection, None)
    with self.assertRaises(ValueError):
      visualizer.visualize(collection, parameters)

  def test_landmark_overlay_visualizer_residuals_and_overrides(self) -> None:
    gnm_np, collection, parameters = self._make_placeholder_scene()
    gnm_jnp = gnm_jax.GNM.from_gnm(gnm_np)
    with self.assertRaises(ValueError):
      landmark_visualization.LandmarkOverlayVisualizer(
          forward_fn=lambda parameters, collection: (
              forward_module.landmark_fitting_forward(
                  gnm_jnp=gnm_jnp, parameters=parameters, collection=collection
              )
          ),
          residual_line_thickness=0,
      )

    visualizer_no_lines = (
        landmark_visualization.LandmarkOverlayVisualizer.from_gnm(
            gnm_jnp=gnm_jnp,
            show_residual_lines=False,
        )
    )
    canvas_no_lines = visualizer_no_lines.visualize(collection, parameters)
    has_yellow_no_lines = np.any(
        (canvas_no_lines[..., 0] > 200)
        & (canvas_no_lines[..., 1] > 200)
        & (canvas_no_lines[..., 2] < 30)
    )
    self.assertFalse(has_yellow_no_lines)

    visualizer_with_lines = visualizer_no_lines.with_overrides(
        show_residual_lines=True
    )
    canvas_with_lines = visualizer_with_lines.visualize(collection, parameters)
    has_yellow_with_lines = np.any(
        (canvas_with_lines[..., 0] > 200)
        & (canvas_with_lines[..., 1] > 200)
        & (canvas_with_lines[..., 2] < 30)
    )
    self.assertTrue(has_yellow_with_lines)


if __name__ == "__main__":
  absltest.main()
