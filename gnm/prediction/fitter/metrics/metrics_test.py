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
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.losses import base as loss_base
from gnm.prediction.fitter.losses import composite
from gnm.prediction.fitter.losses import context as losses_context
from gnm.prediction.fitter.metrics import base
from gnm.prediction.fitter.metrics import parameters as parameters_metric
from gnm.prediction.fitter.metrics import pixel_reprojection
import jax
import jax.numpy as jnp
import jaxtyping as jt


class FakeMetric(base.Metric):
  name: str = "fake"
  value: float = 1.0

  def evaluate(
      self,
      parameters: param_module.FittingParameters,
      context: losses_context.FittingContext,
  ) -> jt.Float[jt.Array, ""]:
    del parameters, context
    return jnp.array(self.value, dtype=jnp.float32)


class MetricsTest(parameterized.TestCase):

  @parameterized.parameters("mask", "weights", "all_masked")
  def test_excluded_nonfinite_coordinates_preserve_reprojection_gradients(
      self, gate
  ):
    predicted = jnp.array([[[1.0, 2.0], [3.0, 4.0]]])
    target = jnp.array([[[2.0, 2.0], [5.0, 6.0]]])
    if gate == "all_masked":
      kwargs = {"mask": jnp.array([False])}
    elif gate == "mask":
      kwargs = {"mask": jnp.array([[True, False]])}
    else:
      kwargs = {"weights": jnp.array([[1.0, 0.0]])}

    def metric(p, t):
      return pixel_reprojection.compute_reprojection_error_px(p, t, **kwargs)

    evaluate = jax.jit(jax.value_and_grad(metric, argnums=(0, 1)))
    expected_value, expected_grads = evaluate(predicted, target)
    for invalid in (jnp.nan, jnp.inf, -jnp.inf):
      for invalid_operand in ("prediction", "target", "both"):
        with self.subTest(invalid=invalid, operand=invalid_operand):
          bad_prediction, bad_target = predicted, target
          if invalid_operand in ("prediction", "both"):
            bad_prediction = predicted.at[:, 1, :].set(invalid)
          if invalid_operand in ("target", "both"):
            bad_target = target.at[:, 1, :].set(invalid)
          value, grads = evaluate(bad_prediction, bad_target)
          self.assertEqual(float(value), float(expected_value))
          for grad, expected_grad in zip(grads, expected_grads, strict=True):
            self.assertTrue(jnp.all(jnp.isfinite(grad)))
            self.assertTrue(jnp.array_equal(grad, expected_grad))
            self.assertTrue(jnp.all(grad[:, 1, :] == 0.0))

  def test_base_metric_enabled_and_disabled(self):
    parameters = _create_test_parameters()
    forward_output = _create_forward_output(
        vertices=jnp.zeros((1, 1, 1, 10, 3)),
        landmarks_3d=jnp.zeros((1, 1, 1, 2, 3)),
        landmarks_2d=jnp.zeros((1, 1, 1, 2, 2)),
    )
    context = losses_context.FittingContext(
        collection=collection_module.Collection.create(
            landmarks=landmarks_module.Landmarks.create(
                points=jnp.zeros((1, 1, 2, 2)),
            )
        ),
        parameters=parameters,
        forward_output=forward_output,
    )

    enabled_metric = FakeMetric(value=3.5, enabled=True)
    self.assertAlmostEqual(float(enabled_metric(parameters, context)), 3.5)

    disabled_metric = FakeMetric(value=3.5, enabled=False)
    self.assertAlmostEqual(float(disabled_metric(parameters, context)), 0.0)

  def test_compute_reprojection_error_px(self):
    pred_2d = jnp.array([[[[0.0, 0.0], [3.0, 4.0]]]], dtype=jnp.float32)
    target_2d = jnp.array([[[[0.0, 0.0], [0.0, 0.0]]]], dtype=jnp.float32)
    weights = jnp.array([[[1.0, 1.0]]], dtype=jnp.float32)

    error = pixel_reprojection.compute_reprojection_error_px(
        pred_2d, target_2d, weights=weights
    )
    self.assertAlmostEqual(float(error), 2.5, places=5)

    error_no_weights = pixel_reprojection.compute_reprojection_error_px(
        pred_2d, target_2d, weights=None
    )
    self.assertAlmostEqual(float(error_no_weights), 2.5, places=5)

  def test_pixel_reprojection_metric_with_explicit_correspondences(self):
    pred_2d = jnp.array([[[[0.0, 0.0], [3.0, 4.0]]]], dtype=jnp.float32)
    target_2d = jnp.array([[[[0.0, 0.0], [0.0, 0.0]]]], dtype=jnp.float32)
    weights = jnp.array([[[1.0, 1.0]]], dtype=jnp.float32)
    indices = jnp.array([0, 1], dtype=jnp.int32)
    correspondences = correspondences_module.LandmarkCorrespondences.create(
        indices=indices
    )
    target_observations = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(
            points=target_2d,
            weights=weights,
            correspondences=correspondences,
        )
    )
    parameters = _create_test_parameters()
    forward_output = _create_forward_output(
        vertices=jnp.zeros((1, 1, 1, 10, 3)),
        landmarks_3d=jnp.zeros((1, 1, 1, 2, 3)),
        landmarks_2d=pred_2d,
    )

    context = losses_context.FittingContext(
        collection=target_observations,
        parameters=parameters,
        forward_output=forward_output,
    )

    metric = pixel_reprojection.PixelReprojectionMetric()
    self.assertEqual(metric.name, "pixel_reprojection_error")

    error_value = metric(parameters, context)
    self.assertAlmostEqual(float(error_value), 2.5, places=5)

  def test_pixel_reprojection_metric_with_collection_correspondences(self):
    indices = jnp.array([0, 1], dtype=jnp.int32)
    correspondences = correspondences_module.LandmarkCorrespondences.create(
        indices=indices
    )

    target_2d = jnp.array([[[[0.0, 0.0], [0.0, 0.0]]]], dtype=jnp.float32)
    weights = jnp.array([[[1.0, 1.0]]], dtype=jnp.float32)
    target_observations = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(
            points=target_2d,
            weights=weights,
            correspondences=correspondences,
        )
    )
    parameters = _create_test_parameters()

    # 3D vertices: vertex 0 at (0, 0, 5), vertex 1 at (3, 4, 5)
    vertices_3d = jnp.zeros((1, 1, 2, 3), dtype=jnp.float32)
    vertices_3d = vertices_3d.at[0, 0, 0].set(jnp.array([0.0, 0.0, 5.0]))
    vertices_3d = vertices_3d.at[0, 0, 1].set(jnp.array([3.0, 4.0, 5.0]))

    cam = camera_module.Camera.create(
        image_size=(100, 100),
        focal_length=1.0,
        principal_point=(0.0, 0.0),
    )

    forward_output = _create_forward_output(
        vertices=vertices_3d,
        landmarks_3d=jnp.zeros((1, 1, 1, 2, 3)),
        landmarks_2d=None,
        camera=cam,
    )

    context = losses_context.FittingContext(
        collection=target_observations,
        parameters=parameters,
        forward_output=forward_output,
    )

    metric = pixel_reprojection.PixelReprojectionMetric()
    error_value = metric(parameters, context)
    # Projected coordinates:
    # Point 0: (0 / 5, 0 / 5) = (0.0, 0.0) -> dist to (0,0) = 0.0
    # Point 1: (3 / 5, 4 / 5) = (0.6, 0.8) -> dist to (0,0) = 1.0
    # Mean error: (0.0 + 1.0) / 2 = 0.5
    self.assertAlmostEqual(float(error_value), 0.5, places=5)

  def test_pixel_reprojection_metric_respects_landmark_and_collection_masks(
      self,
  ):
    pred_2d = jnp.array(
        [[[[[0.0, 0.0], [3.0, 4.0]]], [[[6.0, 8.0], [3.0, 4.0]]]]],
        dtype=jnp.float32,
    )
    target_2d = jnp.zeros((1, 2, 1, 2, 2), dtype=jnp.float32)
    landmark_mask = jnp.array(
        [[[[True, False]], [[True, True]]]], dtype=jnp.bool_
    )
    collection_mask = jnp.array([[[True], [False]]], dtype=jnp.bool_)
    correspondences = correspondences_module.LandmarkCorrespondences.create(
        indices=jnp.array([0, 1], dtype=jnp.int32)
    )
    collection = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(
            points=target_2d,
            weights=jnp.ones((1, 2, 1, 2), dtype=jnp.float32),
            mask=landmark_mask,
            correspondences=correspondences,
        ),
        mask=collection_mask,
    )
    parameters = _create_test_parameters()
    forward_output = _create_forward_output(
        vertices=jnp.zeros((1, 2, 1, 10, 3), dtype=jnp.float32),
        landmarks_3d=jnp.zeros((1, 2, 1, 2, 3), dtype=jnp.float32),
        landmarks_2d=pred_2d,
    )
    context = losses_context.FittingContext(
        collection=collection,
        parameters=parameters,
        forward_output=forward_output,
    )
    metric = pixel_reprojection.PixelReprojectionMetric()
    error_value = metric(parameters, context)
    self.assertAlmostEqual(float(error_value), 0.0, places=5)

  def test_parameter_norm_unmasked_and_masked(self) -> None:
    parameters = _create_test_parameters()
    gnm_params = pending.require(parameters.gnm, "gnm")
    new_expr = gnm_params.expression.replace(
        value=jnp.array([[[[3.0, 4.0, 0.0, 0.0, 0.0]]]], dtype=jnp.float32)
    )
    parameters = parameters.replace(gnm=gnm_params.replace(expression=new_expr))
    forward_output = _create_forward_output(
        vertices=jnp.zeros((1, 1, 1, 10, 3)),
        landmarks_3d=jnp.zeros((1, 1, 1, 2, 3)),
        landmarks_2d=jnp.zeros((1, 1, 1, 2, 2)),
    )
    context = losses_context.FittingContext(
        collection=collection_module.Collection.create(
            landmarks=landmarks_module.Landmarks.create(
                points=jnp.zeros((1, 1, 1, 2, 2)),
            ),
            mask=jnp.array([[[True]]], dtype=jnp.bool_),
        ),
        parameters=parameters,
        forward_output=forward_output,
    )
    metric = parameters_metric.ParameterNorm(
        param_key=routing.Key("parameters.gnm.expression.value")
    )
    self.assertEmpty(jax.tree.leaves(metric))
    norm_val = metric(parameters, context)
    self.assertAlmostEqual(float(norm_val), 5.0, places=5)

    false_context = losses_context.FittingContext(
        collection=collection_module.Collection.create(
            landmarks=landmarks_module.Landmarks.create(
                points=jnp.zeros((1, 1, 1, 2, 2)),
            ),
            mask=jnp.array([[[False]]], dtype=jnp.bool_),
        ),
        parameters=parameters,
        forward_output=forward_output,
    )
    masked_norm = metric(parameters, false_context)
    self.assertAlmostEqual(float(masked_norm), 0.0, places=5)

  def test_build_default_parameter_metrics(self) -> None:
    metrics = parameters_metric.build_default_parameter_metrics()
    self.assertLen(metrics, 4)
    metric_names = [metric_entry.name for metric_entry in metrics]
    self.assertIn("identity_norm", metric_names)
    self.assertIn("expression_norm", metric_names)
    self.assertIn("rotations_norm", metric_names)
    self.assertIn("translation_norm", metric_names)

  def test_configure_loss_terms(self) -> None:
    class MockTerm(loss_base.LossTerm):

      def __call__(
          self,
          context: losses_context.FittingContext,
      ) -> jt.Float[jt.Array, ""]:
        del context
        return jnp.array(0.0)

      def evaluate(
          self,
          parameters: param_module.FittingParameters | None,
          context: losses_context.FittingContext,
      ) -> jt.Float[jt.Array, ""]:
        del parameters, context
        return jnp.array(0.0)

    term_one = MockTerm(name="term1", weight=1.0, weight_name="group_a")
    term_two = MockTerm(name="term2", weight=2.0, weight_name="group_a")
    term_three = MockTerm(name="term3", weight=3.0, weight_name="group_b")

    configured = composite.configure_loss_terms(
        [term_one, term_two, term_three],
        term_overrides={"group_a": 5.0},
    )
    self.assertEqual(configured[0].weight, 5.0)
    self.assertEqual(configured[1].weight, 5.0)
    self.assertEqual(configured[2].weight, 3.0)

    precedence = composite.configure_loss_terms(
        [term_one, term_two, term_three],
        term_overrides={"group_a": 5.0, "term1": 10.0},
    )
    self.assertEqual(precedence[0].weight, 10.0)
    self.assertEqual(precedence[1].weight, 5.0)

    disabled = composite.configure_loss_terms(
        [term_one, term_two, term_three],
        disabled_terms=["group_a"],
    )
    self.assertLen(disabled, 1)
    self.assertEqual(disabled[0].name, "term3")

    with self.assertRaisesRegex(
        ValueError, "Conflicting loss term configuration"
    ):
      composite.configure_loss_terms(
          [term_one, term_two, term_three],
          disabled_terms=["term1"],
          term_overrides={"term1": 5.0},
      )

  def test_pixel_reprojection_metric_custom_routing_keys(self) -> None:
    pred_2d = jnp.array([[[[0.0, 0.0], [3.0, 4.0]]]], dtype=jnp.float32)
    target_2d = jnp.array([[[[0.0, 0.0], [0.0, 0.0]]]], dtype=jnp.float32)
    parameters = _create_test_parameters()
    forward_output = _create_forward_output(
        vertices=jnp.zeros((1, 1, 1, 10, 3)),
        landmarks_3d=jnp.zeros((1, 1, 1, 2, 3)),
        landmarks_2d=pred_2d,
    )
    context = losses_context.FittingContext(
        collection=collection_module.Collection.create(
            landmarks=landmarks_module.Landmarks.create(
                points=target_2d,
            )
        ),
        parameters=parameters,
        forward_output=forward_output,
    )
    metric = pixel_reprojection.PixelReprojectionMetric(
        landmarks_2d=routing.Key("forward_output.landmarks_2d"),
        target_landmarks=routing.Key("collection.landmarks.points"),
    )
    error_val = metric(parameters, context)
    self.assertAlmostEqual(float(error_val), 2.5, places=5)

  def test_pixel_reprojection_nan_under_mask_produces_finite_error_and_grad(
      self,
  ) -> None:
    pred = jnp.array([[[[1.0, 2.0], [3.0, 4.0]]]], dtype=jnp.float32)
    target = jnp.array([[[[1.0, 2.0], [jnp.nan, jnp.nan]]]], dtype=jnp.float32)
    mask = jnp.array([[[True, False]]], dtype=jnp.bool_)
    weights = jnp.array([[[1.0, 1.0]]], dtype=jnp.float32)

    error = pixel_reprojection.compute_reprojection_error_px(
        pred, target, weights=weights, mask=mask
    )
    self.assertTrue(jnp.isfinite(error))
    self.assertAlmostEqual(float(error), 0.0, places=5)

    def loss_wrapper(p: jt.Float[jt.Array, "..."]) -> jt.Float[jt.Array, ""]:
      return pixel_reprojection.compute_reprojection_error_px(
          p, target, weights=weights, mask=mask
      )

    grad = jax.grad(loss_wrapper)(pred)
    self.assertTrue(jnp.all(jnp.isfinite(grad)))

    context = losses_context.FittingContext(
        collection=collection_module.Collection.create(
            landmarks=landmarks_module.Landmarks.create(
                points=target,
                mask=jnp.array([[[True, False]]], dtype=jnp.bool_),
            )
        ),
        parameters=_create_test_parameters(),
        forward_output=_create_forward_output(
            vertices=jnp.zeros((1, 1, 1, 10, 3)),
            landmarks_3d=jnp.zeros((1, 1, 1, 2, 3)),
            landmarks_2d=pred,
        ),
    )
    metric = pixel_reprojection.PixelReprojectionMetric()
    metric_val = metric(context.parameters, context)
    self.assertTrue(jnp.isfinite(metric_val))
    self.assertAlmostEqual(float(metric_val), 0.0, places=5)


def _create_forward_output(
    *,
    vertices: jt.Float[jt.Array, "... V 3"],
    landmarks_3d: jt.Float[jt.Array, "... L 3"],
    landmarks_2d: jt.Float[jt.Array, "... L 2"] | None,
    camera: camera_module.Camera | None = None,
) -> forward_module.ForwardOutput:
  if vertices.ndim == 4:
    vertices = vertices[:, :, jnp.newaxis, :, :]
  if landmarks_3d.ndim == 4:
    landmarks_3d = landmarks_3d[:, :, jnp.newaxis, :, :]
  if landmarks_2d is not None and landmarks_2d.ndim == 4:
    landmarks_2d = landmarks_2d[:, :, jnp.newaxis, :, :]
  p, f, u, v, _ = vertices.shape
  gnm_output = forward_module.GNMForwardOutput(
      vertices=vertices,
      joint_transforms=jnp.zeros((p, f, u, 1, 4, 4), dtype=jnp.float32),
      neutral_vertices=jnp.zeros((p, f, u, v, 3), dtype=jnp.float32),
      just_expression_vertices=jnp.zeros((p, f, u, v, 3), dtype=jnp.float32),
  )
  resolved_camera = (
      camera_module.Camera.create(image_size=(512, 512))
      if camera is None
      else camera
  )
  return forward_module.ForwardOutput(
      gnm_output=gnm_output,
      landmarks_3d=landmarks_3d,
      landmarks_2d=landmarks_2d,
      camera=resolved_camera,
  )


def _create_test_parameters() -> param_module.FittingParameters:
  return param_module.FittingParameters.create(
      gnm=param_module.GNMParameters.create(
          identity=jnp.zeros((1, 10)),
          expression=jnp.zeros((1, 1, 5)),
          rotations=jnp.zeros((1, 1, 4, 3)),
          translation=jnp.zeros((1, 1, 3)),
      ),
      camera=camera_module.Camera.create(
          position=jnp.zeros(3),
          rotation=jnp.zeros(3),
          focal_length=500.0,
          principal_point=(256.0, 256.0),
          image_size=(512, 512),
      ),
  )


if __name__ == "__main__":
  absltest.main()
