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
from gnm.prediction.fitter import reduce as reduce_module
from gnm.prediction.fitter.losses import base
from gnm.prediction.fitter.losses import composite
from gnm.prediction.fitter.losses import kernels
from gnm.prediction.fitter.losses import landmark
import jax
import jax.numpy as jnp
import jaxtyping as jt


class LandmarkTest(parameterized.TestCase):

  @parameterized.product(
      invalid_operand=("prediction", "target", "both"),
      gate=("mask", "weights", "collection_mask"),
      normalize_weights=(True, False),
  )
  def test_nonfinite_excluded_coordinates_have_zero_gradients(
      self, invalid_operand, gate, normalize_weights
  ) -> None:
    predicted = jnp.array([[[1.0, 2.0], [3.0, 4.0]]])
    target = jnp.array([[[2.0, 2.0], [5.0, 6.0]]])
    # A false collection mask excludes an entire observation; the other gates
    # exclude only the second landmark and retain a nonzero active residual.
    if gate == "collection_mask":
      kwargs = {gate: jnp.array(False)}
    elif gate == "mask":
      kwargs = {gate: jnp.array([[True, False]])}
    else:
      kwargs = {gate: jnp.array([[1.0, 0.0]])}

    def loss(p, t):
      return landmark.landmark_reprojection_loss(
          p, t, normalize_weights=normalize_weights, **kwargs
      )

    evaluate = jax.jit(jax.value_and_grad(loss, argnums=(0, 1)))
    expected_value, expected_grads = evaluate(predicted, target)
    for invalid in (jnp.nan, jnp.inf, -jnp.inf):
      with self.subTest(invalid=invalid):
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

  def test_l2_landmark_reprojection_loss(self) -> None:
    predicted_2d = jnp.zeros((1, 2, 5, 2), dtype=jnp.float32)
    target_2d = jnp.ones((1, 2, 5, 2), dtype=jnp.float32)
    weights = jnp.ones((1, 2, 5), dtype=jnp.float32)

    loss_value = landmark.landmark_reprojection_loss(
        predicted_2d,
        target_2d,
        weights,
        robustifier=kernels.L2Robustifier(),
    )
    self.assertAlmostEqual(float(loss_value), 2.0, places=5)

  def test_unweighted_landmark_reprojection_loss(self) -> None:
    predicted_2d = jnp.zeros((1, 2, 5, 2), dtype=jnp.float32)
    target_2d = jnp.ones((1, 2, 5, 2), dtype=jnp.float32)

    loss_value = landmark.landmark_reprojection_loss(
        predicted_2d,
        target_2d,
        weights=None,
        robustifier=kernels.L2Robustifier(),
    )
    self.assertAlmostEqual(float(loss_value), 2.0, places=5)

  def test_landmark_reprojection_loss_reduction(self) -> None:
    predicted_2d = jnp.zeros((1, 2, 5, 2), dtype=jnp.float32)
    target_2d = jnp.ones((1, 2, 5, 2), dtype=jnp.float32)
    weights = jnp.ones((1, 2, 5), dtype=jnp.float32)

    sum_loss = landmark.landmark_reprojection_loss(
        predicted_2d,
        target_2d,
        weights,
        robustifier=kernels.L2Robustifier(),
        reduction=reduce_module.Reduction.SUM,
    )
    # 10 landmarks each with error 2.0 gives sum = 20.0.
    self.assertAlmostEqual(float(sum_loss), 20.0, places=5)

    none_loss = landmark.landmark_reprojection_loss(
        predicted_2d,
        target_2d,
        weights,
        robustifier=kernels.L2Robustifier(),
        reduction=reduce_module.Reduction.NONE,
    )
    self.assertEqual(none_loss.shape, (1, 2, 5))
    self.assertTrue(jnp.allclose(none_loss, 2.0))

  @parameterized.parameters(
      (kernels.L1Robustifier(),),
      (kernels.L2Robustifier(),),
  )
  def test_robust_kernels_landmark_reprojection_loss(
      self, robustifier: kernels.Robustifier
  ) -> None:
    predicted_2d = jnp.zeros((1, 2, 3, 2), dtype=jnp.float32)
    target_2d = jnp.ones((1, 2, 3, 2), dtype=jnp.float32)
    weights = jnp.ones((1, 2, 3), dtype=jnp.float32)

    loss_value = landmark.landmark_reprojection_loss(
        predicted_2d,
        target_2d,
        weights,
        robustifier=robustifier,
    )
    self.assertGreater(float(loss_value), 0.0)

  def test_landmark_loss_term(self) -> None:
    loss_term = landmark.LandmarkReprojectionLoss(
        weight=3.0,
        robustifier=kernels.L1Robustifier(),
    )
    self.assertIsInstance(loss_term.robustifier, kernels.L1Robustifier)
    self.assertEqual(loss_term.weight, 3.0)
    self.assertEqual(loss_term.weight_name, "landmark")
    self.assertEqual(loss_term.reduction, reduce_module.Reduction.MEAN)
    self.assertFalse(loss_term.normalize_weights)

    default_term = landmark.LandmarkReprojectionLoss()
    self.assertEqual(default_term.weight, 2.0)

    correspondences = correspondences_module.LandmarkCorrespondences.create(
        indices=jnp.arange(5, dtype=jnp.int32)
    )
    collection = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(
            points=jnp.ones((1, 2, 5, 2)),
            weights=jnp.ones((1, 2, 5)),
            correspondences=correspondences,
        ),
    )
    parameters = _create_test_parameters()
    forward_output = _make_forward_output(
        num_frames=2,
        landmarks_3d=jnp.zeros((1, 2, 5, 3)),
        landmarks_2d=jnp.zeros((1, 2, 5, 2)),
    )
    context = base.FittingContext(
        collection=collection,
        parameters=parameters,
        forward_output=forward_output,
    )
    evaluated_loss = composite.compute_total_loss(
        (loss_term,), context
    ).total_loss
    self.assertGreater(float(evaluated_loss), 0.0)

  def test_landmark_loss_direct_landmarks_2d(self) -> None:
    correspondences = correspondences_module.LandmarkCorrespondences.create(
        indices=jnp.arange(5, dtype=jnp.int32)
    )
    collection = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(
            points=jnp.zeros((1, 1, 5, 2), dtype=jnp.float32),
            weights=jnp.ones((1, 1, 5), dtype=jnp.float32),
            correspondences=correspondences,
        ),
    )
    parameters = _create_test_parameters()
    forward_output = _make_forward_output(
        landmarks_3d=jnp.zeros((1, 1, 5, 3), dtype=jnp.float32),
        landmarks_2d=jnp.ones((1, 1, 5, 2), dtype=jnp.float32),
    )
    context = base.FittingContext(
        collection=collection,
        parameters=parameters,
        forward_output=forward_output,
    )
    loss_term = landmark.LandmarkReprojectionLoss(weight=1.0)
    evaluated_loss = composite.compute_total_loss(
        (loss_term,), context
    ).total_loss
    self.assertAlmostEqual(float(evaluated_loss), 1.0, places=5)

  def test_zero_weight_returns_zero(self) -> None:
    loss_term = landmark.LandmarkReprojectionLoss(weight=0.0)
    collection = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(
            points=jnp.ones((1, 2, 5, 2)),
            weights=jnp.ones((1, 2, 5)),
        ),
    )
    parameters = _create_test_parameters()
    forward_output = _make_forward_output(
        num_frames=2,
        landmarks_3d=jnp.zeros((1, 2, 5, 3)),
        landmarks_2d=jnp.zeros((1, 2, 5, 2)),
    )
    context = base.FittingContext(
        collection=collection,
        parameters=parameters,
        forward_output=forward_output,
    )
    output = composite.compute_total_loss((loss_term,), context)
    self.assertEqual(float(output.total_loss), 0.0)
    self.assertEmpty(output.loss_terms)

  def test_landmark_reprojection_loss_respects_landmark_and_collection_masks(
      self,
  ) -> None:
    correspondences = correspondences_module.LandmarkCorrespondences.create(
        indices=jnp.arange(2, dtype=jnp.int32)
    )
    target_2d = jnp.zeros((1, 2, 1, 2, 2), dtype=jnp.float32)
    predicted_2d = jnp.array(
        [[[[[0.0, 0.0], [3.0, 4.0]]], [[[6.0, 8.0], [3.0, 4.0]]]]],
        dtype=jnp.float32,
    )
    landmark_mask = jnp.array(
        [[[[True, False]], [[True, True]]]], dtype=jnp.bool_
    )
    collection_mask = jnp.array([[[True], [False]]], dtype=jnp.bool_)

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
    forward_output = _make_forward_output(
        num_frames=2,
        landmarks_3d=jnp.zeros((1, 2, 1, 2, 3), dtype=jnp.float32),
        landmarks_2d=predicted_2d,
    )
    context = base.FittingContext(
        collection=collection,
        parameters=parameters,
        forward_output=forward_output,
    )
    loss_term = landmark.LandmarkReprojectionLoss(
        weight=1.0, robustifier=kernels.L1Robustifier()
    )
    evaluated_loss = composite.compute_total_loss(
        (loss_term,), context
    ).total_loss
    self.assertAlmostEqual(float(evaluated_loss), 0.0, places=5)

  def test_inverse_variance_resolution_invariance(self) -> None:
    loss_term = landmark.LandmarkReprojectionLoss(weight=1.0)
    target_1 = jnp.array(
        [[[[[0.0, 0.0], [100.0, 0.0], [0.0, 100.0], [100.0, 100.0]]]]],
        dtype=jnp.float32,
    )
    predicted_1 = target_1 + 10.0
    weights_1 = jnp.full((1, 1, 1, 4), 0.5, dtype=jnp.float32)
    context_1 = base.FittingContext(
        collection=collection_module.Collection.create(
            landmarks=landmarks_module.Landmarks.create(
                points=target_1, weights=weights_1
            ),
        ),
        parameters=_create_test_parameters(),
        forward_output=_make_forward_output(
            landmarks_2d=predicted_1,
            image_size=(500, 500),
        ),
    )
    target_2 = target_1 * 2.0
    predicted_2 = predicted_1 * 2.0
    weights_2 = weights_1 / 4.0
    context_2 = base.FittingContext(
        collection=collection_module.Collection.create(
            landmarks=landmarks_module.Landmarks.create(
                points=target_2, weights=weights_2
            ),
        ),
        parameters=_create_test_parameters(),
        forward_output=_make_forward_output(
            landmarks_2d=predicted_2,
            image_size=(1000, 1000),
        ),
    )
    loss_1 = composite.compute_total_loss((loss_term,), context_1).total_loss
    loss_2 = composite.compute_total_loss((loss_term,), context_2).total_loss
    self.assertTrue(jnp.allclose(loss_1, loss_2, rtol=1e-6))

  def test_precision_weight_scaling(self) -> None:
    loss_term = landmark.LandmarkReprojectionLoss(weight=1.0)
    target = jnp.array(
        [[[[[0.0, 0.0], [100.0, 0.0], [0.0, 100.0], [100.0, 100.0]]]]],
        dtype=jnp.float32,
    )
    predicted = target + 5.0
    weights_base = jnp.ones((1, 1, 1, 4), dtype=jnp.float32)
    weights_doubled = 2.0 * weights_base

    context_base = base.FittingContext(
        collection=collection_module.Collection.create(
            landmarks=landmarks_module.Landmarks.create(
                points=target, weights=weights_base
            ),
        ),
        parameters=_create_test_parameters(),
        forward_output=_make_forward_output(landmarks_2d=predicted),
    )
    context_doubled = base.FittingContext(
        collection=collection_module.Collection.create(
            landmarks=landmarks_module.Landmarks.create(
                points=target, weights=weights_doubled
            ),
        ),
        parameters=_create_test_parameters(),
        forward_output=_make_forward_output(landmarks_2d=predicted),
    )
    loss_base = float(
        composite.compute_total_loss((loss_term,), context_base).total_loss
    )
    loss_doubled = float(
        composite.compute_total_loss((loss_term,), context_doubled).total_loss
    )
    self.assertAlmostEqual(loss_doubled, 2.0 * loss_base, places=5)

  def test_degenerate_constant_target_landmarks(self) -> None:
    loss_term = landmark.LandmarkReprojectionLoss(weight=1.0)
    target = jnp.ones((1, 1, 1, 5, 2), dtype=jnp.float32) * 50.0
    predicted = jnp.zeros((1, 1, 1, 5, 2), dtype=jnp.float32)

    def compute_loss(pred_arr: jax.Array) -> jax.Array:
      ctx = base.FittingContext(
          collection=collection_module.Collection.create(
              landmarks=landmarks_module.Landmarks.create(points=target),
          ),
          parameters=_create_test_parameters(),
          forward_output=_make_forward_output(landmarks_2d=pred_arr),
      )
      return composite.compute_total_loss((loss_term,), ctx).total_loss

    loss_val, grad_val = jax.value_and_grad(compute_loss)(predicted)
    self.assertTrue(jnp.isfinite(loss_val))
    self.assertFalse(jnp.isnan(loss_val))
    self.assertTrue(jnp.all(jnp.isfinite(grad_val)))

  def test_masked_frames_and_landmarks(self) -> None:
    loss_term = landmark.LandmarkReprojectionLoss(weight=1.0)
    target = jnp.array(
        [[[[[0.0, 0.0], [50.0, 50.0]]], [[[0.0, 0.0], [50.0, 50.0]]]]],
        dtype=jnp.float32,
    )
    predicted = jnp.array(
        [[
            [[[10.0, 10.0], [999.0, 999.0]]],
            [[[888.0, 888.0], [777.0, 777.0]]],
        ]],
        dtype=jnp.float32,
    )
    landmark_mask = jnp.array(
        [[[[True, False]], [[True, True]]]], dtype=jnp.bool_
    )
    collection_mask = jnp.array([[[True], [False]]], dtype=jnp.bool_)

    context = base.FittingContext(
        collection=collection_module.Collection.create(
            landmarks=landmarks_module.Landmarks.create(
                points=target,
                mask=landmark_mask,
            ),
            mask=collection_mask,
        ),
        parameters=_create_test_parameters(),
        forward_output=_make_forward_output(
            num_frames=2,
            landmarks_2d=predicted,
        ),
    )
    loss = float(composite.compute_total_loss((loss_term,), context).total_loss)
    self.assertTrue(jnp.isfinite(loss))
    self.assertFalse(jnp.isnan(loss))
    self.assertAlmostEqual(loss, 100.0, places=5)

  def test_unnormalized_mean_excludes_masked_and_zero_weight_landmarks(
      self,
  ) -> None:
    predicted_2d = jnp.array(
        [[[[[10.0, 10.0], [999.0, 999.0], [888.0, 888.0]]]]],
        dtype=jnp.float32,
    )
    target_2d = jnp.zeros_like(predicted_2d)
    weights = jnp.array([[[[1.0, 1.0, 0.0]]]], dtype=jnp.float32)
    mask = jnp.array([[[[True, False, True]]]], dtype=jnp.bool_)

    loss_val = landmark.landmark_reprojection_loss(
        predicted_2d,
        target_2d,
        weights=weights,
        mask=mask,
        normalize_weights=False,
        reduction=reduce_module.Reduction.MEAN,
    )
    self.assertAlmostEqual(float(loss_val), 100.0, places=5)

    all_masked = jnp.zeros_like(mask)
    all_zero_weights = jnp.zeros_like(weights)

    def masked_loss_fn(
        pred: jt.Float[jt.Array, "1 1 1 3 2"],
    ) -> jt.Float[jt.Array, ""]:
      return landmark.landmark_reprojection_loss(
          pred,
          target_2d,
          weights=weights,
          mask=all_masked,
          normalize_weights=False,
          reduction=reduce_module.Reduction.MEAN,
      )

    def zero_weight_loss_fn(
        pred: jt.Float[jt.Array, "1 1 1 3 2"],
    ) -> jt.Float[jt.Array, ""]:
      return landmark.landmark_reprojection_loss(
          pred,
          target_2d,
          weights=all_zero_weights,
          normalize_weights=False,
          reduction=reduce_module.Reduction.MEAN,
      )

    masked_loss, masked_grad = jax.value_and_grad(masked_loss_fn)(predicted_2d)
    zero_w_loss, zero_w_grad = jax.value_and_grad(zero_weight_loss_fn)(
        predicted_2d
    )
    self.assertEqual(float(masked_loss), 0.0)
    self.assertTrue(jnp.all(jnp.isfinite(masked_grad)))
    self.assertEqual(float(zero_w_loss), 0.0)
    self.assertTrue(jnp.all(jnp.isfinite(zero_w_grad)))

  def test_nan_target_under_mask_produces_finite_loss_and_grad(self) -> None:
    predicted_2d = jnp.zeros((1, 1, 3, 2), dtype=jnp.float32)
    target_2d = jnp.array(
        [[[[1.0, 1.0], [jnp.nan, jnp.nan], [2.0, 2.0]]]], dtype=jnp.float32
    )
    mask = jnp.array([[[True, False, True]]], dtype=jnp.bool_)

    def loss_fn(
        pred: jt.Float[jt.Array, "1 1 3 2"],
    ) -> jt.Float[jt.Array, ""]:
      return landmark.landmark_reprojection_loss(
          predicted_2d=pred,
          target_2d=target_2d,
          mask=mask,
      )

    loss_val = loss_fn(predicted_2d)
    self.assertTrue(jnp.isfinite(loss_val))
    grad = jax.grad(loss_fn)(predicted_2d)
    self.assertTrue(jnp.all(jnp.isfinite(grad)))


def _make_forward_output(
    *,
    num_people: int = 1,
    num_frames: int = 1,
    num_views: int = 1,
    landmarks_3d: jt.Float[jt.Array, "..."] | None = None,
    landmarks_2d: jt.Float[jt.Array, "..."] | None = None,
    image_size: tuple[int, int] = (512, 512),
) -> forward_module.ForwardOutput:
  vertices = jnp.zeros(
      (num_people, num_frames, num_views, 10, 3), dtype=jnp.float32
  )
  gnm_output = forward_module.GNMForwardOutput(
      vertices=vertices,
      joint_transforms=jnp.broadcast_to(
          jnp.eye(4, dtype=jnp.float32),
          (num_people, num_frames, num_views, 4, 4, 4),
      ),
      neutral_vertices=vertices,
      just_expression_vertices=vertices,
  )
  return forward_module.ForwardOutput(
      gnm_output=gnm_output,
      camera=camera_module.Camera.create(image_size=image_size),
      landmarks_3d=landmarks_3d,
      landmarks_2d=landmarks_2d,
  )


def _create_test_parameters() -> param_module.FittingParameters:
  return param_module.FittingParameters.create(
      gnm=param_module.GNMParameters.create(
          identity=jnp.zeros((1, 10)),
          expression=jnp.zeros((1, 1, 5)),
          rotations=jnp.zeros((1, 1, 4, 3)),
          translation=jnp.zeros((1, 1, 3)),
      ),
      camera=camera_module.Camera.create(image_size=(512, 512)),
  )


if __name__ == "__main__":
  absltest.main()
