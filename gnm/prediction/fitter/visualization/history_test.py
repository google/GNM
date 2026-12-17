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

from typing import Self, cast
import unittest.mock

from absl.testing import absltest
from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import loggers as loggers_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import slicing
from gnm.prediction.fitter.visualization import history as history_viz
from gnm.prediction.fitter.visualization import mesh as mesh_viz
from gnm.prediction.fitter.visualization import text as text_viz
from gnm.shape import gnm_numpy
from gnm.shape.visualization import render_common
import jaxtyping as jt
import numpy as np


class HistoryVisualizationTest(absltest.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.canvas_height = 64
    self.canvas_width = 64
    self.camera = camera_module.Camera.create(
        image_size=(self.canvas_width, self.canvas_height)
    )
    self.fake_gnm_np = unittest.mock.create_autospec(
        gnm_numpy.GNM, instance=True
    )
    self.fake_gnm_np.return_value = np.zeros((2, 10, 3), dtype=np.float32)

  def test_render_parameter_history_batches_steps(self) -> None:
    mock_renderer = unittest.mock.create_autospec(
        mesh_viz.GNMMeshRenderer, instance=True
    )
    mock_renderer.render.return_value = render_common.MeshRenderOutput(
        image=np.full(
            (2, self.canvas_height, self.canvas_width, 3), 128, dtype=np.uint8
        ),
        alpha=np.ones(
            (2, self.canvas_height, self.canvas_width, 1), dtype=np.float32
        ),
    )

    camera_params = self.camera
    history_entries = [
        (
            0,
            cast(
                param_module.FittingParameters,
                _FakeFittingParameters(
                    {"expression": np.zeros(10, dtype=np.float32)},
                    camera=camera_params,
                ),
            ),
        ),
        (
            5,
            cast(
                param_module.FittingParameters,
                _FakeFittingParameters(
                    {"expression": np.ones(10, dtype=np.float32)},
                    camera=camera_params,
                ),
            ),
        ),
    ]
    history = loggers_module.History(parameter_history=history_entries)

    frames = history_viz.render_parameter_history(
        history=history,
        gnm_np=self.fake_gnm_np,
        renderer=mock_renderer,
        slice_key=None,
    )
    self.assertLen(frames, 2)
    self.assertEqual(
        frames[0].shape, (self.canvas_height, self.canvas_width, 3)
    )
    self.assertEqual(frames[0].dtype, np.uint8)
    self.assertEqual(
        frames[1].shape, (self.canvas_height, self.canvas_width, 3)
    )
    self.assertEqual(frames[1].dtype, np.uint8)
    self.fake_gnm_np.assert_called_once()
    mock_renderer.render.assert_called_once()
    _, render_kwargs = mock_renderer.render.call_args
    self.assertEqual(render_kwargs["vertices"].shape, (2, 10, 3))
    world_to_camera, intrinsic_matrix = render_kwargs[
        "camera"
    ].get_opencv_matrices()
    self.assertEqual(np.asarray(world_to_camera).shape, (2, 4, 4))
    self.assertEqual(np.asarray(intrinsic_matrix).shape, (2, 3, 3))

  def test_render_parameter_history_coerces_nonsquare_focal_length(
      self,
  ) -> None:
    mock_renderer = unittest.mock.create_autospec(
        mesh_viz.GNMMeshRenderer, instance=True
    )
    mock_renderer.render.return_value = render_common.MeshRenderOutput(
        image=np.full(
            (1, self.canvas_height, self.canvas_width, 3), 128, dtype=np.uint8
        ),
        alpha=np.ones(
            (1, self.canvas_height, self.canvas_width, 1), dtype=np.float32
        ),
    )
    nonsquare_camera = camera_module.Camera.create(
        focal_length=(478.0, 482.0),
        image_size=(self.canvas_width, self.canvas_height),
    )
    fake_gnm_np = unittest.mock.create_autospec(gnm_numpy.GNM, instance=True)
    fake_gnm_np.return_value = np.zeros((1, 10, 3), dtype=np.float32)
    history = loggers_module.History(
        parameter_history=[(
            0,
            cast(
                param_module.FittingParameters,
                _FakeFittingParameters(
                    {"expression": np.zeros(10, dtype=np.float32)},
                    camera=nonsquare_camera,
                ),
            ),
        )]
    )

    history_viz.render_parameter_history(
        history=history,
        gnm_np=fake_gnm_np,
        renderer=mock_renderer,
        slice_key=None,
    )

    mock_renderer.render.assert_called_once()
    _, render_kwargs = mock_renderer.render.call_args
    _, intrinsic_matrix = render_kwargs["camera"].get_opencv_matrices()
    np.testing.assert_allclose(intrinsic_matrix[0, 0, 0], 480.0)
    np.testing.assert_allclose(intrinsic_matrix[0, 1, 1], 480.0)

  def test_render_parameter_history_custom_text_parameters(self) -> None:
    mock_renderer = unittest.mock.create_autospec(
        mesh_viz.GNMMeshRenderer, instance=True
    )
    mock_renderer.render.return_value = render_common.MeshRenderOutput(
        image=np.full(
            (1, self.canvas_height, self.canvas_width, 3), 128, dtype=np.uint8
        ),
        alpha=np.ones(
            (1, self.canvas_height, self.canvas_width, 1), dtype=np.float32
        ),
    )
    camera_params = self.camera
    history = loggers_module.History(
        parameter_history=[(
            0,
            cast(
                param_module.FittingParameters,
                _FakeFittingParameters(
                    {"expression": np.zeros(10, dtype=np.float32)},
                    camera=camera_params,
                ),
            ),
        )]
    )

    with unittest.mock.patch.object(
        history_viz.text_viz,
        "image_with_text",
        wraps=history_viz.text_viz.image_with_text,
    ) as mock_image_with_text:
      fake_gnm_np = unittest.mock.create_autospec(gnm_numpy.GNM, instance=True)
      fake_gnm_np.return_value = np.zeros((1, 10, 3), dtype=np.float32)
      custom_style = text_viz.TextStyle(
          font_scale=1.5,
          thickness=3,
          color=(255, 0, 0),
          outline_thickness=4,
          outline_color=(0, 255, 0),
      )
      frames = history_viz.render_parameter_history(
          history=history,
          gnm_np=fake_gnm_np,
          renderer=mock_renderer,
          text_style=custom_style,
      )
      self.assertLen(frames, 1)
      self.assertEqual(
          frames[0].shape, (self.canvas_height, self.canvas_width, 3)
      )
      mock_image_with_text.assert_called_once()
      _, text_kwargs = mock_image_with_text.call_args
      self.assertEqual(text_kwargs["style"], custom_style)

  def test_render_parameter_history_with_slice_keys(self) -> None:
    mock_renderer = unittest.mock.create_autospec(
        mesh_viz.GNMMeshRenderer, instance=True
    )
    mock_renderer.render.return_value = render_common.MeshRenderOutput(
        image=np.full(
            (2, self.canvas_height, self.canvas_width, 3), 128, dtype=np.uint8
        ),
        alpha=np.ones(
            (2, self.canvas_height, self.canvas_width, 1), dtype=np.float32
        ),
    )
    camera_params = self.camera.replace(
        rotation=self.camera.rotation.replace(
            sharing=parameter_container.ParameterSharing.PER_VIEW
        ),
        position=self.camera.position.replace(
            sharing=parameter_container.ParameterSharing.PER_VIEW
        ),
        focal_length=self.camera.focal_length.replace(
            sharing=parameter_container.ParameterSharing.PER_VIEW
        ),
        principal_point=self.camera.principal_point.replace(
            sharing=parameter_container.ParameterSharing.PER_VIEW
        ),
        image_size=self.camera.image_size.replace(
            sharing=parameter_container.ParameterSharing.PER_VIEW
        ),
    )
    expr_1 = np.zeros((1, 2, 5), dtype=np.float32)
    expr_1[:, 1, :] = 2.0
    expr_2 = np.ones((1, 2, 5), dtype=np.float32)
    expr_2[:, 1, :] = 3.0
    fitting_params_1 = param_module.FittingParameters.create(
        gnm=param_module.GNMParameters.create(
            identity=np.zeros((1, 10), dtype=np.float32),
            expression=expr_1,
            rotations=np.zeros((1, 2, 4, 3), dtype=np.float32),
            translation=np.zeros((1, 2, 3), dtype=np.float32),
        ),
        camera=camera_params,
    )
    fitting_params_2 = param_module.FittingParameters.create(
        gnm=param_module.GNMParameters.create(
            identity=np.ones((1, 10), dtype=np.float32),
            expression=expr_2,
            rotations=np.ones((1, 2, 4, 3), dtype=np.float32),
            translation=np.ones((1, 2, 3), dtype=np.float32),
        ),
        camera=camera_params,
    )
    history_entries = [
        (0, fitting_params_1),
        (1, fitting_params_2),
    ]
    history = loggers_module.History(
        parameter_history=history_entries,
        stage_parameter_histories=[history_entries],
    )

    for slice_key in ((0, 1, 0), (slice(0, 1), 1, 0)):
      fake_gnm_np = unittest.mock.create_autospec(gnm_numpy.GNM, instance=True)
      fake_gnm_np.return_value = np.zeros((2, 10, 3), dtype=np.float32)
      frames = history_viz.render_parameter_history(
          history=history,
          gnm_np=fake_gnm_np,
          renderer=mock_renderer,
          slice_key=slice_key,
          stage_index=0,
      )
      self.assertLen(frames, 2)
      self.assertEqual(
          frames[0].shape, (self.canvas_height, self.canvas_width, 3)
      )
      self.assertEqual(frames[0].dtype, np.uint8)
      fake_gnm_np.assert_called_once()
      _, gnm_kwargs = fake_gnm_np.call_args
      np.testing.assert_allclose(
          gnm_kwargs["expression"],
          np.array([np.full((5,), 2.0), np.full((5,), 3.0)], dtype=np.float32),
      )

  def test_render_parameter_history_multi_view_per_view_camera(self) -> None:
    mock_renderer = unittest.mock.create_autospec(
        mesh_viz.GNMMeshRenderer, instance=True
    )
    mock_renderer.render.return_value = render_common.MeshRenderOutput(
        image=np.full(
            (2, self.canvas_height, self.canvas_width, 3), 128, dtype=np.uint8
        ),
        alpha=np.ones(
            (2, self.canvas_height, self.canvas_width, 1), dtype=np.float32
        ),
    )
    positions = np.array(
        [[[[0.0, 0.0, 2.0], [1.0, 0.0, 3.0]]]], dtype=np.float32
    )
    positions_param = parameter_container.Parameter.create(
        positions,
        sharing=parameter_container.ParameterSharing.PER_VIEW,
        semantic_rank=1,
    )
    camera_base = self.camera.replace(
        rotation=self.camera.rotation.replace(
            sharing=parameter_container.ParameterSharing.PER_VIEW
        ),
        focal_length=self.camera.focal_length.replace(
            sharing=parameter_container.ParameterSharing.PER_VIEW
        ),
        principal_point=self.camera.principal_point.replace(
            sharing=parameter_container.ParameterSharing.PER_VIEW
        ),
        image_size=self.camera.image_size.replace(
            sharing=parameter_container.ParameterSharing.PER_VIEW
        ),
    )
    camera_params = camera_base.replace(position=positions_param)
    fitting_params_1 = param_module.FittingParameters.create(
        gnm=param_module.GNMParameters.create(
            identity=np.zeros((1, 10), dtype=np.float32),
            expression=np.zeros((1, 1, 5), dtype=np.float32),
            rotations=np.zeros((1, 1, 4, 3), dtype=np.float32),
            translation=np.zeros((1, 1, 3), dtype=np.float32),
        ),
        camera=camera_params,
    )
    fitting_params_2 = param_module.FittingParameters.create(
        gnm=param_module.GNMParameters.create(
            identity=np.ones((1, 10), dtype=np.float32),
            expression=np.ones((1, 1, 5), dtype=np.float32),
            rotations=np.ones((1, 1, 4, 3), dtype=np.float32),
            translation=np.ones((1, 1, 3), dtype=np.float32),
        ),
        camera=camera_params,
    )
    history = loggers_module.History(
        parameter_history=[(0, fitting_params_1), (1, fitting_params_2)]
    )
    fake_gnm_np = unittest.mock.create_autospec(gnm_numpy.GNM, instance=True)
    fake_gnm_np.return_value = np.zeros((2, 10, 3), dtype=np.float32)
    frames = history_viz.render_parameter_history(
        history=history,
        gnm_np=fake_gnm_np,
        renderer=mock_renderer,
        slice_key=(0, 0, 1),
    )
    self.assertLen(frames, 2)
    _, render_kwargs = mock_renderer.render.call_args
    passed_camera = render_kwargs["camera"]
    np.testing.assert_allclose(
        passed_camera.position.value,
        np.array([[1.0, 0.0, 3.0], [1.0, 0.0, 3.0]], dtype=np.float32),
    )

  def test_render_parameter_history_empty(self) -> None:
    mock_renderer = unittest.mock.create_autospec(
        mesh_viz.GNMMeshRenderer, instance=True
    )
    history = loggers_module.History(parameter_history=[])
    frames = history_viz.render_parameter_history(
        history=history,
        gnm_np=self.fake_gnm_np,
        renderer=mock_renderer,
    )
    self.assertEmpty(frames)
    mock_renderer.render.assert_not_called()


class _FakeFittingParameters:

  def __init__(
      self,
      gnm_dict: dict[str, jt.Float[np.ndarray, "..."]],
      camera: camera_module.Camera,
  ) -> None:
    self._gnm_dict = gnm_dict
    self.camera = camera

  @property
  def gnm(self) -> Self:
    return self

  def __getitem__(self, key: slicing.IndexKey) -> Self:
    del key
    sliced_dict = {
        name: value[np.newaxis, np.newaxis, np.newaxis]
        for name, value in self._gnm_dict.items()
    }
    return type(self)(sliced_dict, camera=self.camera)

  def as_dict(self) -> dict[str, jt.Float[np.ndarray, "..."]]:
    return self._gnm_dict


if __name__ == "__main__":
  absltest.main()
