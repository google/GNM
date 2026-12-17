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

import io
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from gnm.prediction.fitter import loggers
from gnm.prediction.fitter.visualization import bounding_box as bbox_viz
from gnm.prediction.fitter.visualization import canvas as canvas_viz
from gnm.prediction.fitter.visualization import coefficient_chart as coefficient_chart_viz
from gnm.prediction.fitter.visualization import composite as composite_viz
from gnm.prediction.fitter.visualization import display
from gnm.prediction.fitter.visualization import gnm_mesh as gnm_mesh_viz
from gnm.prediction.fitter.visualization import gnm_studio as gnm_studio_viz
from gnm.prediction.fitter.visualization import landmarks as landmarks_viz
from gnm.prediction.fitter.visualization import stabilized as stabilized_viz
from gnm.shape import gnm_jax
from gnm.shape import gnm_numpy
import mediapy as media
import numpy as np


class DisplayTest(parameterized.TestCase):

  def test_summarize_fitting_history_multi_stage(self) -> None:
    history = loggers.History(
        stage_loss_histories=[
            {"loss_a": [1.0, 0.5]},
            {"loss_a": [0.4, 0.1234567], "loss_b": [2.0, 1.9999999]},
        ],
        stage_metric_histories=[
            {"metric_x": [10.0, 5.1234567]},
        ],
    )
    summary = display.summarize_fitting_history(history, ndigits=4)
    self.assertEqual(summary.final_losses["loss_a"], 0.1235)
    self.assertEqual(summary.final_losses["loss_b"], 2.0)
    self.assertEqual(summary.final_metrics["metric_x"], 5.1235)

  def test_summarize_fitting_history_fallback_single_stage(self) -> None:
    history = loggers.History(
        loss_history={"loss_a": [0.8, 0.2345678]},
        metric_history={"metric_y": [1.2345678]},
    )
    summary = display.summarize_fitting_history(history, ndigits=3)
    self.assertEqual(summary.final_losses["loss_a"], 0.235)
    self.assertEqual(summary.final_metrics["metric_y"], 1.235)

  def test_summarize_fitting_history_empty_entries_skipped(self) -> None:
    history = loggers.History(
        loss_history={"loss_a": [], "loss_b": [0.5]},
        metric_history={"metric_x": []},
    )
    summary = display.summarize_fitting_history(history)
    self.assertNotIn("loss_a", summary.final_losses)
    self.assertEqual(summary.final_losses["loss_b"], 0.5)
    self.assertEmpty(summary.final_metrics)

  def test_print_fitting_summary_with_metrics(self) -> None:
    history = loggers.History(
        loss_history={"total_loss": [1.0, 0.25]},
        metric_history={"reprojection": [2.5, 0.5]},
    )
    with mock.patch("sys.stdout", new_callable=io.StringIO) as mock_stdout:
      display.print_fitting_summary(history)
    output = mock_stdout.getvalue()
    self.assertIn("Final Losses:", output)
    self.assertIn("'total_loss': 0.25", output)
    self.assertIn("Final Metrics:", output)
    self.assertIn("'reprojection': 0.5", output)

  def test_print_fitting_summary_without_metrics(self) -> None:
    history = loggers.History(loss_history={"total_loss": [1.0, 0.25]})
    with mock.patch("sys.stdout", new_callable=io.StringIO) as mock_stdout:
      display.print_fitting_summary(history)
    output = mock_stdout.getvalue()
    self.assertIn("Final Losses:", output)
    self.assertNotIn("Final Metrics:", output)

  def test_build_demo_visualizer_default_branches(self) -> None:
    mock_gnm = mock.create_autospec(gnm_numpy.GNM, instance=True)
    mock_gnm.joint_names = ("neck", "jaw", "left_eye", "right_eye")
    mock_gnm_jnp = mock.create_autospec(gnm_jax.GNM, instance=True)

    with mock.patch.object(gnm_jax.GNM, "from_gnm", return_value=mock_gnm_jnp):
      multi_viz = display.build_demo_visualizer(mock_gnm)
    self.assertIsInstance(multi_viz, composite_viz.MultiVisualizer)
    self.assertIn("strip", multi_viz.visualizers)
    self.assertIn("reprojected_landmarks", multi_viz.visualizers)
    self.assertIn("landmark_overlay", multi_viz.visualizers)
    self.assertIn("canonical", multi_viz.visualizers)
    self.assertNotIn("expression_chart", multi_viz.visualizers)
    self.assertNotIn("stabilized", multi_viz.visualizers)

    strip = multi_viz.visualizers["strip"]
    self.assertIsInstance(strip, composite_viz.ConcatVisualizer)
    self.assertLen(strip.visualizers, 3)
    self.assertIsInstance(
        strip.visualizers[0], canvas_viz.ImageCanvasInitializer
    )
    self.assertIsInstance(strip.visualizers[1], composite_viz.OverlayVisualizer)
    overlay = strip.visualizers[1]
    assert isinstance(overlay, composite_viz.OverlayVisualizer)
    self.assertLen(overlay.visualizers, 2)
    self.assertIsInstance(
        overlay.visualizers[0], landmarks_viz.LandmarkVisualizer
    )
    self.assertIsInstance(
        overlay.visualizers[1], bbox_viz.BoundingBoxVisualizer
    )
    self.assertIsInstance(strip.visualizers[2], gnm_mesh_viz.GNMMeshVisualizer)

    reprojected_landmarks = multi_viz.visualizers["reprojected_landmarks"]
    self.assertIsInstance(
        reprojected_landmarks, landmarks_viz.ReprojectedLandmarkVisualizer
    )

    landmark_overlay = multi_viz.visualizers["landmark_overlay"]
    self.assertIsInstance(
        landmark_overlay, landmarks_viz.LandmarkOverlayVisualizer
    )
    assert isinstance(landmark_overlay, landmarks_viz.LandmarkOverlayVisualizer)
    self.assertFalse(landmark_overlay.show_residual_lines)

    canonical = multi_viz.visualizers["canonical"]
    self.assertIsInstance(canonical, composite_viz.ConcatVisualizer)
    self.assertLen(canonical.visualizers, 2)
    self.assertIsInstance(
        canonical.visualizers[0], gnm_mesh_viz.GNMMeshVisualizer
    )
    self.assertIsInstance(
        canonical.visualizers[1], gnm_mesh_viz.GNMMeshVisualizer
    )
    self.assertEqual(canonical.visualizers[0].canonical_image_size, (256, 256))
    self.assertEqual(canonical.visualizers[1].canonical_image_size, (256, 256))

  def test_build_demo_visualizer_show_residual_lines(self) -> None:
    mock_gnm = mock.create_autospec(gnm_numpy.GNM, instance=True)
    mock_gnm.joint_names = ("neck", "jaw", "left_eye", "right_eye")
    mock_gnm_jnp = mock.create_autospec(gnm_jax.GNM, instance=True)

    with mock.patch.object(gnm_jax.GNM, "from_gnm", return_value=mock_gnm_jnp):
      multi_viz = display.build_demo_visualizer(
          mock_gnm, show_residual_lines=True
      )
    landmark_overlay = multi_viz.visualizers["landmark_overlay"]
    assert isinstance(landmark_overlay, landmarks_viz.LandmarkOverlayVisualizer)
    self.assertTrue(landmark_overlay.show_residual_lines)

  def test_build_demo_visualizer_with_optional_branches(self) -> None:
    mock_gnm = mock.create_autospec(gnm_numpy.GNM, instance=True)
    mock_gnm.joint_names = ("neck", "jaw", "left_eye", "right_eye")
    mock_gnm_jnp = mock.create_autospec(gnm_jax.GNM, instance=True)

    with mock.patch.object(gnm_jax.GNM, "from_gnm", return_value=mock_gnm_jnp):
      multi_viz = display.build_demo_visualizer(
          mock_gnm,
          include_expression_chart=True,
          include_stabilized=True,
      )
    self.assertIn("expression_chart", multi_viz.visualizers)
    self.assertIn("stabilized", multi_viz.visualizers)

    chart = multi_viz.visualizers["expression_chart"]
    self.assertIsInstance(
        chart, coefficient_chart_viz.CoefficientChartVisualizer
    )

    stabilized_branch = multi_viz.visualizers["stabilized"]
    self.assertIsInstance(
        stabilized_branch, stabilized_viz.StabilizedVisualizer
    )
    self.assertEqual(stabilized_branch.roi_size, (384, 384))
    self.assertIsInstance(
        stabilized_branch.visualizer, gnm_mesh_viz.GNMMeshVisualizer
    )

  def test_build_demo_visualizer_rendering_kwargs_override(self) -> None:
    mock_gnm = mock.create_autospec(gnm_numpy.GNM, instance=True)
    mock_gnm.joint_names = ("neck", "jaw", "left_eye", "right_eye")
    mock_gnm_jnp = mock.create_autospec(gnm_jax.GNM, instance=True)

    with mock.patch.object(gnm_jax.GNM, "from_gnm", return_value=mock_gnm_jnp):
      multi_visualizer = display.build_demo_visualizer(
          mock_gnm, include_stabilized=True
      )
    overridden = multi_visualizer.with_overrides({
        "visualizers.strip.visualizers.2.rendering_kwargs": {"alpha": 0.5},
        "visualizers.stabilized.visualizer.rendering_kwargs": {"alpha": 0.5},
        "visualizers.landmark_overlay.show_residual_lines": True,
    })
    strip = overridden.visualizers["strip"]
    assert isinstance(strip, composite_viz.ConcatVisualizer)
    strip_mesh = strip.visualizers[2]
    assert isinstance(strip_mesh, gnm_mesh_viz.GNMMeshVisualizer)
    self.assertEqual(dict(strip_mesh.rendering_kwargs), {"alpha": 0.5})

    stabilized = overridden.visualizers["stabilized"]
    assert isinstance(stabilized, stabilized_viz.StabilizedVisualizer)
    stabilized_mesh = stabilized.visualizer
    assert isinstance(stabilized_mesh, gnm_mesh_viz.GNMMeshVisualizer)
    self.assertEqual(dict(stabilized_mesh.rendering_kwargs), {"alpha": 0.5})

    landmark_overlay = overridden.visualizers["landmark_overlay"]
    assert isinstance(landmark_overlay, landmarks_viz.LandmarkOverlayVisualizer)
    self.assertTrue(landmark_overlay.show_residual_lines)

  def test_build_demo_visualizer_uses_studio_visualizers(self) -> None:
    mock_gnm = mock.create_autospec(gnm_numpy.GNM, instance=True)
    mock_gnm.joint_names = ("neck", "jaw", "left_eye", "right_eye")
    mock_gnm_jnp = mock.create_autospec(gnm_jax.GNM, instance=True)

    with mock.patch.object(gnm_jax.GNM, "from_gnm", return_value=mock_gnm_jnp):
      multi_viz = display.build_demo_visualizer(
          mock_gnm,
          include_stabilized=True,
          use_studio_beauty=True,
      )

    strip = multi_viz.visualizers["strip"]
    assert isinstance(strip, composite_viz.ConcatVisualizer)
    self.assertIsInstance(
        strip.visualizers[2], gnm_studio_viz.GNMStudioVisualizer
    )
    stabilized = multi_viz.visualizers["stabilized"]
    assert isinstance(stabilized, stabilized_viz.StabilizedVisualizer)
    self.assertIsInstance(
        stabilized.visualizer, gnm_studio_viz.GNMStudioVisualizer
    )

  def test_build_fitting_panels_single_image_single_person(self) -> None:
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    mesh = np.zeros((48, 64, 3), dtype=np.uint8)
    landmarks = np.zeros((5, 2), dtype=np.float32)

    panels = display.build_fitting_panels(
        image=image,
        target_landmarks=landmarks,
        fitted_landmarks=landmarks,
        rendered_mesh=mesh,
        build_toggle_frames=True,
        desired_height=320,
    )
    self.assertEqual(panels.images.shape, (1, 48, 64, 3))
    self.assertEqual(panels.landmark_overlays.shape, (1, 48, 64, 3))
    self.assertEqual(panels.rendered_meshes.shape, (1, 48, 64, 3))
    self.assertLen(panels.toggle_frames, 3)
    self.assertEqual(panels.toggle_frames[0].shape[0], 320)

  def test_build_fitting_panels_toggle_selection_flags(self) -> None:
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    mesh = np.zeros((48, 64, 3), dtype=np.uint8)
    landmarks = np.zeros((5, 2), dtype=np.float32)

    panels_no_rgb = display.build_fitting_panels(
        image=image,
        target_landmarks=landmarks,
        fitted_landmarks=landmarks,
        rendered_mesh=mesh,
        build_toggle_frames=True,
        toggle_rgb=False,
    )
    self.assertLen(panels_no_rgb.toggle_frames, 2)

    panels_no_toggle = display.build_fitting_panels(
        image=image,
        target_landmarks=landmarks,
        fitted_landmarks=landmarks,
        rendered_mesh=mesh,
        build_toggle_frames=False,
    )
    self.assertEmpty(panels_no_toggle.toggle_frames)

  def test_build_fitting_panels_multi_frame_with_connectivity(self) -> None:
    num_frames = 3
    image = np.zeros((num_frames, 48, 64, 3), dtype=np.uint8)
    mesh = np.zeros((num_frames, 48, 64, 3), dtype=np.uint8)
    landmarks = np.zeros((num_frames, 5, 2), dtype=np.float32)
    connectivity = np.array([[0, 1], [1, 2]], dtype=np.int32)

    panels = display.build_fitting_panels(
        image=image,
        target_landmarks=landmarks,
        fitted_landmarks=landmarks,
        rendered_mesh=mesh,
        connectivity=connectivity,
    )
    self.assertEqual(panels.images.shape, (num_frames, 48, 64, 3))
    self.assertEqual(panels.landmark_overlays.shape, (num_frames, 48, 64, 3))
    self.assertEqual(panels.rendered_meshes.shape, (num_frames, 48, 64, 3))

  def test_build_fitting_panels_multi_person_single_image(self) -> None:
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    mesh = np.zeros((48, 64, 3), dtype=np.uint8)
    num_people = 2
    num_landmarks = 4
    landmarks = np.zeros((num_people, num_landmarks, 2), dtype=np.float32)
    connectivity = np.array([[0, 1], [2, 3]], dtype=np.int32)

    panels = display.build_fitting_panels(
        image=image,
        target_landmarks=landmarks,
        fitted_landmarks=landmarks,
        rendered_mesh=mesh,
        connectivity=connectivity,
    )
    self.assertEqual(panels.images.shape, (1, 48, 64, 3))
    self.assertEqual(panels.landmark_overlays.shape, (1, 48, 64, 3))

  def test_build_fitting_panels_4d_landmarks(self) -> None:
    num_people = 2
    num_frames = 3
    num_landmarks = 4
    image = np.zeros((num_frames, 48, 64, 3), dtype=np.uint8)
    mesh = np.zeros((num_frames, 48, 64, 3), dtype=np.uint8)
    landmarks = np.zeros(
        (num_people, num_frames, num_landmarks, 2), dtype=np.float32
    )

    panels = display.build_fitting_panels(
        image=image,
        target_landmarks=landmarks,
        fitted_landmarks=landmarks,
        rendered_mesh=mesh,
    )
    self.assertEqual(panels.images.shape, (num_frames, 48, 64, 3))
    self.assertEqual(panels.landmark_overlays.shape, (num_frames, 48, 64, 3))

  @parameterized.named_parameters(
      (
          "mesh_shape_mismatch",
          np.zeros((48, 64, 3), dtype=np.uint8),
          np.zeros((5, 2), dtype=np.float32),
          np.zeros((5, 2), dtype=np.float32),
          np.zeros((32, 32, 3), dtype=np.uint8),
          None,
      ),
      (
          "invalid_image_rank",
          np.zeros((64, 3), dtype=np.uint8),
          np.zeros((5, 2), dtype=np.float32),
          np.zeros((5, 2), dtype=np.float32),
          np.zeros((64, 3), dtype=np.uint8),
          None,
      ),
      (
          "landmarks_shape_mismatch",
          np.zeros((48, 64, 3), dtype=np.uint8),
          np.zeros((5, 2), dtype=np.float32),
          np.zeros((6, 2), dtype=np.float32),
          np.zeros((48, 64, 3), dtype=np.uint8),
          None,
      ),
      (
          "invalid_connectivity_shape",
          np.zeros((48, 64, 3), dtype=np.uint8),
          np.zeros((5, 2), dtype=np.float32),
          np.zeros((5, 2), dtype=np.float32),
          np.zeros((48, 64, 3), dtype=np.uint8),
          np.zeros((3, 3), dtype=np.int32),
      ),
      (
          "2d_landmarks_with_multiframe",
          np.zeros((2, 48, 64, 3), dtype=np.uint8),
          np.zeros((5, 2), dtype=np.float32),
          np.zeros((5, 2), dtype=np.float32),
          np.zeros((2, 48, 64, 3), dtype=np.uint8),
          None,
      ),
      (
          "3d_landmarks_frame_mismatch",
          np.zeros((2, 48, 64, 3), dtype=np.uint8),
          np.zeros((3, 5, 2), dtype=np.float32),
          np.zeros((3, 5, 2), dtype=np.float32),
          np.zeros((2, 48, 64, 3), dtype=np.uint8),
          None,
      ),
      (
          "4d_landmarks_frame_mismatch",
          np.zeros((2, 48, 64, 3), dtype=np.uint8),
          np.zeros((1, 3, 5, 2), dtype=np.float32),
          np.zeros((1, 3, 5, 2), dtype=np.float32),
          np.zeros((2, 48, 64, 3), dtype=np.uint8),
          None,
      ),
  )
  def test_build_fitting_panels_invalid_shapes_raise_value_error(
      self,
      image: np.ndarray,
      target_landmarks: np.ndarray,
      fitted_landmarks: np.ndarray,
      rendered_mesh: np.ndarray,
      connectivity: np.ndarray | None,
  ) -> None:
    with self.assertRaises(ValueError):
      display.build_fitting_panels(
          image=image,
          target_landmarks=target_landmarks,
          fitted_landmarks=fitted_landmarks,
          rendered_mesh=rendered_mesh,
          connectivity=connectivity,
      )

  def test_show_fitting_panels(self) -> None:
    num_frames = 2
    image = np.zeros((num_frames, 48, 64, 3), dtype=np.uint8)
    mesh = np.zeros((num_frames, 48, 64, 3), dtype=np.uint8)
    landmarks = np.zeros((num_frames, 5, 2), dtype=np.float32)

    with (
        mock.patch.object(media, "show_images") as mock_show_images,
        mock.patch.object(media, "show_video") as mock_show_video,
    ):
      panels = display.show_fitting_panels(
          image=image,
          target_landmarks=landmarks,
          fitted_landmarks=landmarks,
          rendered_mesh=mesh,
          show_toggle_gif=True,
          desired_height=320,
      )
      self.assertIsInstance(panels, display.FittingPanels)
      self.assertEqual(mock_show_images.call_count, num_frames)
      mock_show_video.assert_called_once()

    with (
        mock.patch.object(media, "show_images") as mock_show_images,
        mock.patch.object(media, "show_video") as mock_show_video,
    ):
      display.show_fitting_panels(
          image=image,
          target_landmarks=landmarks,
          fitted_landmarks=landmarks,
          rendered_mesh=mesh,
          show_toggle_gif=False,
      )
      self.assertEqual(mock_show_images.call_count, num_frames)
      mock_show_video.assert_not_called()

  def test_build_fitting_panels_show_residual_lines(self) -> None:
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    mesh = np.zeros((48, 64, 3), dtype=np.uint8)
    target_landmarks = np.array([[10.0, 24.0]], dtype=np.float32)
    fitted_landmarks = np.array([[50.0, 24.0]], dtype=np.float32)

    panels_without_lines = display.build_fitting_panels(
        image=image,
        target_landmarks=target_landmarks,
        fitted_landmarks=fitted_landmarks,
        rendered_mesh=mesh,
        show_residual_lines=False,
    )
    panels_with_lines = display.build_fitting_panels(
        image=image,
        target_landmarks=target_landmarks,
        fitted_landmarks=fitted_landmarks,
        rendered_mesh=mesh,
        show_residual_lines=True,
    )
    np.testing.assert_array_equal(
        panels_without_lines.landmark_overlays[0, 24, 30], [0, 0, 0]
    )
    residual_pixel = panels_with_lines.landmark_overlays[0, 24, 30]
    self.assertGreater(int(residual_pixel[0]), 200)
    self.assertEqual(int(residual_pixel[0]), int(residual_pixel[1]))
    self.assertEqual(int(residual_pixel[2]), 0)

  def test_show_fitting_panels_show_residual_lines(self) -> None:
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    mesh = np.zeros((48, 64, 3), dtype=np.uint8)
    target_landmarks = np.array([[10.0, 24.0]], dtype=np.float32)
    fitted_landmarks = np.array([[50.0, 24.0]], dtype=np.float32)

    with mock.patch.object(media, "show_images"):
      panels = display.show_fitting_panels(
          image=image,
          target_landmarks=target_landmarks,
          fitted_landmarks=fitted_landmarks,
          rendered_mesh=mesh,
          show_residual_lines=True,
      )
    residual_pixel = panels.landmark_overlays[0, 24, 30]
    self.assertGreater(int(residual_pixel[0]), 200)
    self.assertEqual(int(residual_pixel[0]), int(residual_pixel[1]))
    self.assertEqual(int(residual_pixel[2]), 0)


if __name__ == "__main__":
  absltest.main()
