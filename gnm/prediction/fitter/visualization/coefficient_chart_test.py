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
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter.visualization import coefficient_chart
import jax.numpy as jnp
import numpy as np


class CoefficientChartVisualizerTest(parameterized.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.num_people = 2
    self.num_frames = 3
    self.num_views = 2
    self.expression_dim = 10
    self.identity_dim = 8
    self.collection = collection_module.Collection.create(
        image=jnp.zeros(
            (self.num_people, self.num_frames, self.num_views, 64, 64, 3),
            dtype=jnp.uint8,
        )
    )
    expr_values = jnp.ones(
        (self.num_people, self.num_frames, 1, self.expression_dim),
        dtype=jnp.float32,
    )
    id_values = (
        jnp.ones(
            (self.num_people, 1, 1, self.identity_dim),
            dtype=jnp.float32,
        )
        * 2.0
    )
    self.expression_param = parameter_container.Parameter.create(
        expr_values,
        sharing=parameter_container.ParameterSharing.PER_PERSON_FRAME,
        semantic_rank=1,
    )
    self.identity_param = parameter_container.Parameter.create(
        id_values,
        sharing=parameter_container.ParameterSharing.PER_PERSON,
        semantic_rank=1,
    )
    self.parameters = param_module.FittingParameters(
        gnm=param_module.GNMParameters(
            identity=self.identity_param,
            expression=self.expression_param,
            rotations=parameter_container.Parameter.create(
                jnp.zeros((1, 1, 1, 1, 3), dtype=jnp.float32),
                sharing=parameter_container.ParameterSharing.GLOBAL,
                semantic_rank=2,
            ),
            translation=parameter_container.Parameter.create(
                jnp.zeros((1, 1, 1, 3), dtype=jnp.float32),
                sharing=parameter_container.ParameterSharing.GLOBAL,
                semantic_rank=1,
            ),
        )
    )

  def test_output_shape_and_dtype_expression(self) -> None:
    visualizer = coefficient_chart.CoefficientChartVisualizer.from_expression(
        height=50, bar_width=3, show_magnitude=False
    )
    self.assertEqual(
        str(visualizer.coefficient_key), "parameters.gnm.expression"
    )
    self.assertEqual(visualizer.colormap, "Reds")
    chart = visualizer.visualize(self.collection, self.parameters)
    expected_height = 50 + 2
    expected_width = self.expression_dim * 3 + 18
    expected_shape = (
        self.num_people,
        self.num_frames,
        self.num_views,
        expected_height,
        expected_width,
        3,
    )
    self.assertEqual(chart.shape, expected_shape)
    self.assertEqual(chart.dtype, np.uint8)

  def test_output_shape_and_dtype_identity(self) -> None:
    visualizer = coefficient_chart.CoefficientChartVisualizer.from_identity(
        height=40, bar_width=2, show_magnitude=False
    )
    self.assertEqual(str(visualizer.coefficient_key), "parameters.gnm.identity")
    self.assertEqual(visualizer.colormap, "Blues")
    chart = visualizer.visualize(self.collection, self.parameters)
    expected_height = 40 + 2
    expected_width = self.identity_dim * 2 + 18
    expected_shape = (
        self.num_people,
        self.num_frames,
        self.num_views,
        expected_height,
        expected_width,
        3,
    )
    self.assertEqual(chart.shape, expected_shape)
    self.assertEqual(chart.dtype, np.uint8)

  def test_show_magnitude_effect(self) -> None:
    vis_with_text = (
        coefficient_chart.CoefficientChartVisualizer.from_expression(
            height=50, bar_width=3, show_magnitude=True
        )
    )
    vis_without_text = (
        coefficient_chart.CoefficientChartVisualizer.from_expression(
            height=50, bar_width=3, show_magnitude=False
        )
    )
    chart_with_text = vis_with_text.visualize(self.collection, self.parameters)
    chart_without_text = vis_without_text.visualize(
        self.collection, self.parameters
    )
    self.assertFalse(np.array_equal(chart_with_text, chart_without_text))

  def test_masked_out_frames(self) -> None:
    mask = np.ones(
        (self.num_people, self.num_frames, self.num_views), dtype=bool
    )
    mask[0, 1, :] = False
    collection_with_mask = collection_module.Collection.create(
        image=self.collection.image,
        mask=mask,
    )
    visualizer = coefficient_chart.CoefficientChartVisualizer.from_expression(
        height=50, bar_width=2, show_magnitude=False
    )
    chart = visualizer.visualize(collection_with_mask, self.parameters)
    valid_frame = chart[0, 0, 0]
    masked_frame = chart[0, 1, 0]
    self.assertFalse(np.array_equal(valid_frame, masked_frame))

  def test_routing_keys(self) -> None:
    visualizer = coefficient_chart.CoefficientChartVisualizer()
    keys = visualizer.routing_keys
    self.assertIn("coefficient_key", keys)
    self.assertIn("mask_key", keys)

  def test_invalid_parameters(self) -> None:
    with self.assertRaises(ValueError):
      coefficient_chart.CoefficientChartVisualizer(height=1)
    with self.assertRaises(ValueError):
      coefficient_chart.CoefficientChartVisualizer(limit=0.0)
    with self.assertRaises(ValueError):
      coefficient_chart.CoefficientChartVisualizer(limit=-1.0)
    with self.assertRaises(ValueError):
      coefficient_chart.CoefficientChartVisualizer(bar_width=0)

  def test_visualize_disallows_canvas(self) -> None:
    visualizer = coefficient_chart.CoefficientChartVisualizer()
    sample_canvas = np.zeros(
        (self.num_people, self.num_frames, self.num_views, 64, 64, 3),
        dtype=np.uint8,
    )
    with self.assertRaises(ValueError):
      visualizer.visualize(
          self.collection, self.parameters, canvas=sample_canvas
      )

  def test_visualize_requires_parameters(self) -> None:
    visualizer = coefficient_chart.CoefficientChartVisualizer()
    with self.assertRaises(ValueError):
      visualizer.visualize(self.collection, None)


if __name__ == "__main__":
  absltest.main()
