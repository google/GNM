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

from collections.abc import Callable
from typing import cast

from absl.testing import absltest
from absl.testing import parameterized
from gnm.prediction import gnm_loader
from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import correspondences as correspondences_module
from gnm.prediction.fitter import forward as forward_module
from gnm.prediction.fitter import landmarks as landmarks_module
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import reduce as reduce_module
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.losses import base
from gnm.prediction.fitter.losses import composite
from gnm.prediction.fitter.losses import context as losses_context
from gnm.prediction.fitter.losses import face_losses
from gnm.prediction.fitter.losses import kernels
from gnm.prediction.fitter.losses import landmark
from gnm.prediction.fitter.losses import priors
from gnm.prediction.fitter.losses import temporal
from gnm.shape import gnm_numpy
from gnm.shape import gnm_test_utils
import jax
import jax.numpy as jnp
import jaxtyping as jt


class LossesTest(parameterized.TestCase):

  def test_kernels(self) -> None:
    residuals = jnp.array([0.5, 1.0, 2.0], dtype=jnp.float32)

    l1_result = kernels.L1Robustifier()(residuals)
    self.assertTrue(jnp.allclose(l1_result, residuals))

    l2_result = kernels.L2Robustifier()(residuals)
    self.assertTrue(jnp.allclose(l2_result, jnp.square(residuals)))

  def test_landmark_reprojection_loss(self) -> None:
    predicted_2d = jnp.zeros((1, 2, 1, 5, 2), dtype=jnp.float32)
    target_2d = jnp.broadcast_to(
        jnp.arange(10, dtype=jnp.float32).reshape((1, 1, 1, 5, 2)),
        (1, 2, 1, 5, 2),
    )
    weights = jnp.ones((1, 2, 1, 5), dtype=jnp.float32)

    loss_value = landmark.landmark_reprojection_loss(
        predicted_2d,
        target_2d,
        weights,
        robustifier=kernels.L2Robustifier(),
        normalize_weights=False,
    )
    self.assertGreater(float(loss_value), 0.0)

    correspondences = correspondences_module.LandmarkCorrespondences.create(
        indices=jnp.arange(5, dtype=jnp.int32)
    )
    collection = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(
            points=target_2d,
            weights=weights,
            correspondences=correspondences,
        ),
    )

    forward_output = _make_forward_output(
        num_people=1,
        num_frames=2,
        num_vertices=100,
        landmarks_3d=jnp.zeros((1, 2, 1, 5, 3)),
        landmarks_2d=predicted_2d,
    )
    context = base.FittingContext(
        collection=collection,
        parameters=_create_test_parameters(num_people=1, num_frames=2),
        forward_output=forward_output,
    )

    loss_term = landmark.LandmarkReprojectionLoss(weight=2.0)
    weighted_loss = composite.compute_total_loss(
        (loss_term,), context
    ).total_loss
    self.assertAlmostEqual(
        float(weighted_loss), float(2.0 * loss_value), places=5
    )

  def test_loss_term_with_overrides(self) -> None:
    loss_term = landmark.LandmarkReprojectionLoss(
        weight=1.0, robustifier=kernels.L2Robustifier()
    )

    scalar_overridden = loss_term.with_overrides(2.5)
    self.assertEqual(scalar_overridden.weight, 2.5)
    self.assertIsInstance(scalar_overridden.robustifier, kernels.L2Robustifier)

    dict_overridden = loss_term.with_overrides({
        "weight": 0.5,
        "robustifier": kernels.L1Robustifier(),
    })
    self.assertEqual(dict_overridden.weight, 0.5)
    self.assertIsInstance(dict_overridden.robustifier, kernels.L1Robustifier)

  def test_priors(self) -> None:
    identity_tensor = jnp.ones((2, 10), dtype=jnp.float32)
    expression_tensor = jnp.ones((2, 3, 20), dtype=jnp.float32) * 2.0
    rotations_tensor = jnp.ones((2, 3, 4, 3), dtype=jnp.float32)

    collection = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(
            points=jnp.zeros((2, 3, 5, 2)),
            weights=jnp.zeros((2, 3, 5)),
        ),
    )
    forward_output = _make_forward_output(
        num_people=2,
        num_frames=3,
        num_vertices=100,
        landmarks_3d=jnp.zeros((2, 3, 1, 5, 3)),
        landmarks_2d=jnp.zeros((2, 3, 1, 5, 2)),
    )
    context = base.FittingContext(
        collection=collection,
        parameters=_create_test_parameters(
            identity=identity_tensor,
            expression=expression_tensor,
            rotations=rotations_tensor,
            num_people=2,
            num_frames=3,
            identity_dim=10,
            expression_dim=20,
            num_joints=4,
        ),
        forward_output=forward_output,
    )

    id_loss = composite.compute_total_loss(
        (priors.IdentityPriorLoss(weight=1.0),), context
    ).total_loss
    exp_loss = composite.compute_total_loss(
        (priors.ExpressionPriorLoss(weight=1.0),), context
    ).total_loss
    pose_loss = composite.compute_total_loss(
        (priors.JointPosePriorLoss(weight=1.0),), context
    ).total_loss

    self.assertAlmostEqual(float(id_loss), 1.0, places=4)
    self.assertAlmostEqual(float(exp_loss), 4.0, places=4)
    self.assertAlmostEqual(float(pose_loss), 1.0, places=4)

  def test_pose_prior_loss_shape_validation(self) -> None:
    # Valid shape (1, 4, 3) should pass
    valid_rotations = jnp.zeros((1, 4, 3), dtype=jnp.float32)
    self.assertAlmostEqual(
        float(priors.pose_prior_loss(valid_rotations)), 0.0, places=5
    )

    # 1D tensor should raise ValueError or TypeCheckError
    invalid_1d = jnp.zeros((3,), dtype=jnp.float32)
    with self.assertRaises((ValueError, jt.TypeCheckError)):
      priors.pose_prior_loss(invalid_1d)

    # Last dimension not equal to 3 should raise ValueError or TypeCheckError
    invalid_last_dim = jnp.zeros((1, 4, 4), dtype=jnp.float32)
    with self.assertRaises((ValueError, jt.TypeCheckError)):
      priors.pose_prior_loss(invalid_last_dim)

  def test_temporal_losses(self) -> None:
    single_frame = jnp.ones((1, 1, 5), dtype=jnp.float32)
    self.assertEqual(
        float(temporal.temporal_difference_loss(single_frame, order=1)), 0.0
    )
    self.assertEqual(
        float(temporal.temporal_difference_loss(single_frame, order=2)), 0.0
    )

    linear_seq = jnp.stack(
        [jnp.zeros((1, 5)), jnp.ones((1, 5)), 2.0 * jnp.ones((1, 5))], axis=1
    )
    self.assertAlmostEqual(
        float(temporal.temporal_difference_loss(linear_seq, order=1)),
        1.0,
        places=4,
    )
    self.assertAlmostEqual(
        float(temporal.temporal_difference_loss(linear_seq, order=2)),
        0.0,
        places=4,
    )

  def test_temporal_losses_collapse_singleton_view_axis_in_mask(self) -> None:
    seq = jnp.stack(
        [
            jnp.zeros((1, 1, 4), dtype=jnp.float32),
            jnp.ones((1, 1, 4), dtype=jnp.float32),
            2.0 * jnp.ones((1, 1, 4), dtype=jnp.float32),
        ],
        axis=1,
    )
    multiview_mask = jnp.array(
        [[[True, False], [True, True], [False, True]]], dtype=jnp.bool_
    )
    diff_loss = temporal.temporal_difference_loss(seq, mask=multiview_mask)
    self.assertAlmostEqual(float(diff_loss), 1.0, places=5)

    frame_0 = jnp.eye(4, dtype=jnp.float32)
    frame_1 = frame_0.at[:3, :3].set(
        jnp.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    )
    frame_2 = frame_0.at[:3, :3].set(
        jnp.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
    )
    joint_transforms = jnp.broadcast_to(
        jnp.stack([frame_0, frame_1, frame_2], axis=0)[
            jnp.newaxis, :, jnp.newaxis, jnp.newaxis, :, :
        ],
        (1, 3, 1, 2, 4, 4),
    )
    rot_loss = temporal.temporal_rotation_loss(
        joint_transforms, mask=multiview_mask
    )
    self.assertGreater(float(rot_loss), 0.0)

  @parameterized.parameters(3, 5)
  def test_temporal_window_ignores_masked_frames(
      self, window_length: int
  ) -> None:
    valid_frames = jax.random.normal(jax.random.PRNGKey(0), (1, 7, 1, 4, 3))
    padded_frames = jnp.concatenate(
        [valid_frames, jnp.full((1, 2, 1, 4, 3), 1000.0)], axis=1
    )
    mask = (jnp.arange(9) < 7)[jnp.newaxis, :, jnp.newaxis]

    def evaluate(
        loss_term: base.LossTerm,
        argument: str,
        frames: jt.Float[jt.Array, "..."],
        frame_mask: jt.Bool[jt.Array, "..."] | None,
    ) -> tuple[jt.Float[jt.Array, ""], jt.Float[jt.Array, "..."]]:
      return jax.value_and_grad(
          lambda value: loss_term(**{argument: value}, mask=frame_mask)
      )(frames)

    for loss_term, argument in (
        (temporal.TemporalLoss(window_length=window_length), "sequence"),
        (
            temporal.TemporalVertexVelocityLoss(
                weight=1.0, window_length=window_length
            ),
            "vertices",
        ),
        (
            temporal.TemporalVertexAccelerationLoss(
                weight=1.0, window_length=window_length
            ),
            "vertices",
        ),
    ):
      with self.subTest(loss_term.name):
        expected_loss, expected_grad = evaluate(
            loss_term, argument, valid_frames, None
        )
        loss, grad = evaluate(loss_term, argument, padded_frames, mask)
        self.assertAlmostEqual(float(loss), float(expected_loss), places=4)
        self.assertTrue(jnp.allclose(grad[:, :7], expected_grad, atol=1e-6))
        self.assertTrue(jnp.all(grad[:, 7:] == 0.0))

  def test_temporal_window_filters_runs_of_valid_frames_separately(
      self,
  ) -> None:
    frames = jax.random.normal(jax.random.PRNGKey(0), (1, 12, 1, 3))
    mask = jnp.ones((1, 12, 1), dtype=jnp.bool_).at[:, 5:7].set(False)

    def sum_loss(
        sequence: jt.Float[jt.Array, "..."],
        sequence_mask: jt.Bool[jt.Array, "..."] | None = None,
    ) -> float:
      return float(
          temporal.temporal_difference_loss(
              sequence,
              window_length=5,
              mask=sequence_mask,
              reduction=reduce_module.Reduction.SUM,
          )
      )

    self.assertAlmostEqual(
        sum_loss(frames.at[:, 5:7].set(1000.0), mask),
        sum_loss(frames[:, :5]) + sum_loss(frames[:, 7:]),
        places=3,
    )

  def test_temporal_vertex_loss_terms(self) -> None:
    single_frame_vertices = jnp.zeros((1, 1, 10, 3), dtype=jnp.float32)
    single_frame_gnm = forward_module.GNMForwardOutput(
        vertices=single_frame_vertices,
        joint_transforms=jnp.broadcast_to(
            jnp.eye(4, dtype=jnp.float32), (1, 1, 1, 4, 4, 4)
        ),
        neutral_vertices=single_frame_vertices,
        just_expression_vertices=single_frame_vertices,
    )
    ctx_single = losses_context.FittingContext(
        collection=collection_module.Collection.create(),
        parameters=_create_test_parameters(num_frames=1),
        forward_output=forward_module.ForwardOutput(
            gnm_output=single_frame_gnm,
            camera=camera_module.Camera.create(image_size=(512, 512)),
        ),
    )
    vel_loss = temporal.TemporalVertexVelocityLoss(weight=1.0)
    acc_loss = temporal.TemporalVertexAccelerationLoss(weight=1.0)

    self.assertEqual(
        float(composite.compute_total_loss((vel_loss,), ctx_single).total_loss),
        0.0,
    )
    self.assertEqual(
        float(composite.compute_total_loss((acc_loss,), ctx_single).total_loss),
        0.0,
    )

    frame_0 = jnp.zeros((1, 10, 3), dtype=jnp.float32)
    frame_1 = jnp.ones((1, 10, 3), dtype=jnp.float32)
    frame_2 = 2.0 * jnp.ones((1, 10, 3), dtype=jnp.float32)
    vertices_linear = jnp.stack([frame_0, frame_1, frame_2], axis=1)

    linear_gnm = forward_module.GNMForwardOutput(
        vertices=vertices_linear,
        joint_transforms=jnp.broadcast_to(
            jnp.eye(4, dtype=jnp.float32), (1, 3, 1, 4, 4, 4)
        ),
        neutral_vertices=vertices_linear,
        just_expression_vertices=vertices_linear,
    )
    ctx_linear = losses_context.FittingContext(
        collection=collection_module.Collection.create(),
        parameters=_create_test_parameters(num_frames=3),
        forward_output=forward_module.ForwardOutput(
            gnm_output=linear_gnm,
            camera=camera_module.Camera.create(image_size=(512, 512)),
        ),
    )
    self.assertAlmostEqual(
        float(composite.compute_total_loss((vel_loss,), ctx_linear).total_loss),
        1.0,
        places=4,
    )
    self.assertAlmostEqual(
        float(composite.compute_total_loss((acc_loss,), ctx_linear).total_loss),
        0.0,
        places=4,
    )

    # Test temporal_rotation_loss on single-frame (returns 0.0)
    single_transform = jnp.broadcast_to(
        jnp.eye(4, dtype=jnp.float32), (1, 1, 4, 4, 4)
    )
    self.assertEqual(
        float(temporal.temporal_rotation_loss(single_transform)), 0.0
    )

    # Multi-frame (1, 3, 4, 4, 4) joint_transforms with changing rotation blocks
    frame_0 = jnp.eye(4, dtype=jnp.float32)
    frame_1 = frame_0.at[:3, :3].set(
        jnp.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    )
    frame_2 = frame_0.at[:3, :3].set(
        jnp.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
    )
    time_transforms = jnp.stack([frame_0, frame_1, frame_2], axis=0)
    joint_transforms = jnp.broadcast_to(
        time_transforms[jnp.newaxis, :, jnp.newaxis, :, :], (1, 3, 4, 4, 4)
    )

    # Test multi-frame 4x4 transforms
    rot_loss = temporal.temporal_rotation_loss(joint_transforms)
    self.assertGreater(float(rot_loss), 0.0)

    # Test 3x3 rotation matrices
    rotation_matrices = joint_transforms[..., :3, :3]
    rot_loss_3x3 = temporal.temporal_rotation_loss(rotation_matrices)
    self.assertAlmostEqual(float(rot_loss), float(rot_loss_3x3), places=5)

    # Test per_joint_weights
    joint_weights = (1.0, 0.0, 0.0, 0.0)
    weighted_rot_loss = temporal.temporal_rotation_loss(
        joint_transforms, per_joint_weights=joint_weights
    )
    self.assertGreater(float(weighted_rot_loss), 0.0)
    self.assertAlmostEqual(
        float(weighted_rot_loss), float(rot_loss) * 0.25, places=5
    )

    # Test reduction and mask options
    rot_loss_none = temporal.temporal_rotation_loss(
        joint_transforms, reduction=temporal.reduce_module.Reduction.NONE
    )
    self.assertEqual(rot_loss_none.shape, (1, 2))
    rot_mask = jnp.array([[True, True, False]])
    rot_loss_masked = temporal.temporal_rotation_loss(
        joint_transforms, mask=rot_mask
    )
    self.assertGreater(float(rot_loss_masked), 0.0)

    # Test TemporalVertexAccelerationLoss instantiation
    acc_loss = temporal.TemporalVertexAccelerationLoss()
    self.assertEqual(acc_loss.weight, 5e4)
    self.assertEqual(acc_loss.order, 2)
    self.assertEqual(acc_loss.name, "temporal_vertex_acceleration")
    self.assertEqual(acc_loss.weight_name, "temporal_vertices")

    # Test invalid shapes (ValueError)
    with self.assertRaises(ValueError):
      temporal.temporal_rotation_loss(jnp.zeros((4, 4), dtype=jnp.float32))
    with self.assertRaises(ValueError):
      temporal.temporal_rotation_loss(
          jnp.zeros((1, 3, 4, 5, 5), dtype=jnp.float32)
      )

    collection = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(
            points=jnp.zeros((1, 3, 5, 2)),
            weights=jnp.zeros((1, 3, 5)),
        ),
    )
    gnm_output = forward_module.GNMForwardOutput(
        vertices=jnp.zeros((1, 3, 1, 10, 3)),
        joint_transforms=joint_transforms,
        neutral_vertices=jnp.zeros((1, 3, 1, 10, 3)),
        just_expression_vertices=jnp.zeros((1, 3, 1, 10, 3)),
    )
    forward_output = forward_module.ForwardOutput(
        gnm_output=gnm_output,
        camera=camera_module.Camera.create(image_size=(512, 512)),
        landmarks_3d=jnp.zeros((1, 3, 1, 5, 3)),
        landmarks_2d=jnp.zeros((1, 3, 1, 5, 2)),
    )
    exp_seq = jnp.stack(
        [jnp.zeros((1, 5)), jnp.ones((1, 5)), 2.0 * jnp.ones((1, 5))], axis=1
    )
    trans_seq = exp_seq[..., :3]
    context = base.FittingContext(
        collection=collection,
        parameters=_create_test_parameters(
            expression=exp_seq,
            translation=trans_seq,
            num_people=1,
            num_frames=3,
            expression_dim=5,
        ),
        forward_output=forward_output,
    )

    exp_loss = composite.compute_total_loss(
        (
            temporal.TemporalLoss(
                sequence=routing.Key("parameters.gnm.expression.value"),
                name="expression_temporal",
            ),
        ),
        context,
    ).total_loss
    pose_loss = composite.compute_total_loss(
        (temporal.TemporalRotationLoss(name="pose_temporal"),),
        context,
    ).total_loss
    trans_loss = composite.compute_total_loss(
        (
            temporal.TemporalLoss(
                sequence=routing.Key("parameters.gnm.translation.value"),
                name="translation_temporal",
            ),
        ),
        context,
    ).total_loss

    self.assertGreater(float(exp_loss), 0.0)
    self.assertGreater(float(pose_loss), 0.0)
    self.assertGreater(float(trans_loss), 0.0)

  def test_compute_total_loss_and_configure_loss_terms(self) -> None:
    landmark_term = landmark.LandmarkReprojectionLoss(weight=1.0)
    identity_term = priors.IdentityPriorLoss(weight=1e-2)
    expression_term = priors.ExpressionPriorLoss(weight=1e-2)
    loss_terms = (landmark_term, identity_term, expression_term)

    overridden = composite.configure_loss_terms(
        loss_terms,
        term_overrides={
            "landmark_reprojection": 5.0,
            "expression_prior": {"weight": 2.0},
        },
    )
    overridden_by_name = {term.name: term for term in overridden}
    self.assertEqual(overridden_by_name["landmark_reprojection"].weight, 5.0)
    self.assertEqual(overridden_by_name["expression_prior"].weight, 2.0)

    parameters = param_module.FittingParameters.create(
        gnm=param_module.GNMParameters.create(
            identity=jnp.zeros((1, 10)),
            expression=jnp.zeros((1, 2, 5)),
            rotations=jnp.zeros((1, 2, 4, 3)),
            translation=jnp.zeros((1, 2, 3)),
        ),
        camera=camera_module.Camera.create(
            position=jnp.zeros(3),
            rotation=jnp.zeros(3),
            focal_length=500.0,
            principal_point=(256.0, 256.0),
            image_size=(512, 512),
        ),
    )

    correspondences = correspondences_module.LandmarkCorrespondences.create(
        indices=jnp.arange(5, dtype=jnp.int32)
    )
    collection = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(
            points=jnp.zeros((1, 2, 5, 2)),
            weights=jnp.ones((1, 2, 5)),
            correspondences=correspondences,
        ),
    )
    forward_output = _make_forward_output(
        num_people=1,
        num_frames=2,
        num_vertices=10,
        landmarks_3d=jnp.zeros((1, 2, 1, 5, 3)),
        landmarks_2d=jnp.ones((1, 2, 1, 5, 2)),
    )
    context = base.FittingContext(
        collection=collection,
        parameters=parameters,
        forward_output=forward_output,
    )

    @jax.jit
    def evaluate_loss_jit(
        context_node: base.FittingContext,
    ) -> composite.LossOutput:
      return composite.compute_total_loss(loss_terms, context_node)

    loss_output = evaluate_loss_jit(context)
    self.assertIn("landmark_reprojection", loss_output.loss_terms)
    self.assertIn("identity_prior", loss_output.loss_terms)
    self.assertIn("expression_prior", loss_output.loss_terms)
    self.assertGreater(float(loss_output.total_loss), 0.0)

    # Duplicate names raise ValueError.
    with self.assertRaisesRegex(ValueError, "Duplicate loss term name"):
      composite.compute_total_loss((identity_term, identity_term), context)

  def test_configure_loss_terms_ignores_non_loss_keys(
      self,
  ) -> None:
    pose_term = priors.JointPosePriorLoss(weight=1.0)
    overridden = composite.configure_loss_terms(
        (pose_term,),
        term_overrides={
            "pose_prior.weight": 0.5,
            "gnm.identity.optimize": False,
        },
    )
    self.assertLen(overridden, 1)
    self.assertEqual(overridden[0].weight, 0.5)

  def test_temporal_vertices_group_override_and_disable(self) -> None:
    vel_loss = temporal.TemporalVertexVelocityLoss(weight=1.0)
    acc_loss = temporal.TemporalVertexAccelerationLoss(weight=2.0)

    overridden = composite.configure_loss_terms(
        (vel_loss, acc_loss),
        term_overrides={"temporal_vertices": 5.0},
    )
    self.assertLen(overridden, 2)
    self.assertEqual(overridden[0].weight, 5.0)
    self.assertEqual(overridden[1].weight, 5.0)

    disabled = composite.configure_loss_terms(
        (vel_loss, acc_loss),
        disabled_terms=("temporal_vertices",),
    )
    self.assertEmpty(disabled)

  def test_matched_loss_override_keys(self) -> None:
    terms = (
        temporal.TemporalVertexVelocityLoss(weight=1.0),
        priors.ExpressionPriorLoss(weight=1.0),
    )
    matched = composite.matched_loss_override_keys(
        terms,
        {
            "expression_prior": 2.0,
            "expression_prior.weight": 3.0,
            "expression_prior.": 3.5,
            "expression_prior.weigth": 3.5,
            "temporal_vertices": 4.0,
            "temporal_vertices.weight": 5.0,
            "temporal_vertices.": 5.5,
            "temporal_vertices.nonexistent": 5.5,
            "unknown_term": 6.0,
            "gnm.identity.optimize": False,
        },
    )
    self.assertEqual(
        matched,
        frozenset({
            "expression_prior",
            "expression_prior.weight",
            "temporal_vertices",
            "temporal_vertices.weight",
        }),
    )
    self.assertEmpty(
        composite.matched_loss_override_keys(
            terms,
            {
                "expression_prior": {"weigth": 2.0},
                "temporal_vertices": {"": 2.0},
            },
        )
    )

  def test_find_unknown_disabled_terms(self) -> None:
    terms = (
        temporal.TemporalVertexVelocityLoss(weight=1.0),
        priors.ExpressionPriorLoss(weight=1.0),
    )
    unknown = composite.find_unknown_disabled_terms(
        terms,
        (
            "temporal_vertices",
            "expression_prior",
            "missing_b",
            "missing_a",
            "missing_b",
        ),
    )
    self.assertEqual(unknown, ("missing_a", "missing_b"))

  def test_configure_loss_terms_dotted_group_override_and_precedence(
      self,
  ) -> None:
    vel_loss = temporal.TemporalVertexVelocityLoss(weight=1.0)
    acc_loss = temporal.TemporalVertexAccelerationLoss(weight=2.0)
    configured = composite.configure_loss_terms(
        (vel_loss, acc_loss),
        term_overrides={
            "temporal_vertices.weight": 10.0,
            "temporal_vertex_acceleration.weight": 20.0,
        },
    )
    by_name = {term.name: term for term in configured}
    self.assertEqual(by_name["temporal_vertex_velocity"].weight, 10.0)
    self.assertEqual(by_name["temporal_vertex_acceleration"].weight, 20.0)

    with self.assertRaisesRegex(ValueError, "temporal_vertices"):
      composite.configure_loss_terms(
          (vel_loss, acc_loss),
          disabled_terms=("temporal_vertices",),
          term_overrides={"temporal_vertices.weight": 10.0},
      )
    with self.assertRaisesRegex(ValueError, "temporal_vertices"):
      composite.configure_loss_terms(
          (vel_loss, acc_loss),
          disabled_terms=("temporal_vertex_velocity",),
          term_overrides={"temporal_vertices.weight": 10.0},
      )

  def test_configure_loss_terms_strict_validation(self) -> None:
    terms = (priors.ExpressionPriorLoss(weight=1.0),)
    for invalid_overrides in (
        {"unknown_term.weight": 1.0},
        {"expression_prior.": 1.0},
        {"expression_prior.weigth": 1.0},
        {"expression_prior": {"weigth": 1.0}},
        {"expression_prior": {"": 1.0}},
    ):
      with self.assertRaisesRegex(ValueError, "Unknown loss term overrides"):
        composite.configure_loss_terms(
            terms,
            term_overrides=invalid_overrides,
            strict_overrides=True,
        )
    with self.assertRaisesRegex(ValueError, "Empty field path"):
      composite.configure_loss_terms(
          terms,
          term_overrides={"expression_prior.": 1.0},
          strict_overrides=False,
      )
    with self.assertRaisesRegex(ValueError, "Empty field path"):
      composite.configure_loss_terms(
          terms,
          term_overrides={"expression_prior": {"": 1.0}},
          strict_overrides=False,
      )
    with self.assertRaisesRegex(ValueError, "Unknown disabled loss terms"):
      composite.configure_loss_terms(
          terms,
          disabled_terms=("unknown_term",),
          strict_disabled_terms=True,
      )


class FaceLossesGNMIntegrationTest(parameterized.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.gnm_np = gnm_test_utils.load_gnm(gnm_numpy.GNM, "v3", "head")
    gnm_loader.register_fitter_vertex_groups(self.gnm_np)

  def test_build_face_loss_requires_gnm_np(self) -> None:
    with self.assertRaises(TypeError):
      cast(Callable[..., object], face_losses.build_face_loss)()

  def test_build_face_loss(self) -> None:
    terms = face_losses.build_face_loss(
        self.gnm_np,
        include_anatomical_terms=False,
        overrides={
            "landmark_reprojection.weight": 2.5,
            "expression_temporal.weight": 10.0,
        },
    )
    face_loss = {term.name: term for term in terms}
    self.assertIn("landmark_reprojection", face_loss)
    self.assertIn("identity_prior", face_loss)
    self.assertIn("expression_prior", face_loss)
    self.assertIn("pose_prior", face_loss)
    self.assertIn("expression_temporal", face_loss)
    self.assertIn("pose_temporal", face_loss)
    self.assertIn("translation_temporal", face_loss)
    self.assertIn("temporal_vertex_velocity", face_loss)
    self.assertIn("temporal_vertex_acceleration", face_loss)
    self.assertNotIn("temporal_landmark_acceleration", face_loss)

    self.assertEqual(face_loss["landmark_reprojection"].weight, 2.5)
    self.assertEqual(face_loss["expression_temporal"].weight, 10.0)
    self.assertEqual(face_loss["pose_temporal"].weight, 1.0)
    self.assertEqual(face_loss["translation_temporal"].weight, 1e4)
    self.assertEqual(face_loss["identity_prior"].weight, 1e-3)
    self.assertEqual(face_loss["expression_prior"].weight, 5e-2)
    self.assertEqual(face_loss["pose_prior"].weight, 1e-1)
    self.assertIsInstance(
        face_loss["pose_temporal"], temporal.TemporalRotationLoss
    )

  def test_build_face_loss_default_temporal_weights(self) -> None:
    terms = face_losses.build_face_loss(
        self.gnm_np, include_anatomical_terms=False
    )
    face_loss = {term.name: term for term in terms}
    self.assertEqual(face_loss["landmark_reprojection"].weight, 2.0)
    self.assertEqual(face_loss["expression_temporal"].weight, 0.0)
    self.assertEqual(face_loss["pose_temporal"].weight, 1.0)
    self.assertEqual(face_loss["translation_temporal"].weight, 1e4)

  def test_build_face_loss_without_anatomical_terms(self) -> None:
    terms = face_losses.build_face_loss(
        gnm_np=self.gnm_np, include_anatomical_terms=False
    )
    face_loss = {term.name: term for term in terms}
    expected_terms = (
        "landmark_reprojection",
        "identity_prior",
        "expression_prior",
        "pose_prior",
        "expression_temporal",
        "pose_temporal",
        "translation_temporal",
        "temporal_vertex_velocity",
        "temporal_vertex_acceleration",
    )
    for term_name in expected_terms:
      self.assertIn(term_name, face_loss)
    self.assertEqual(face_loss["landmark_reprojection"].weight, 2.0)
    self.assertEqual(face_loss["identity_prior"].weight, 1e-3)
    self.assertEqual(face_loss["expression_prior"].weight, 5e-2)
    self.assertEqual(face_loss["pose_prior"].weight, 1e-1)
    self.assertEqual(face_loss["temporal_vertex_velocity"].weight, 5e4)
    self.assertEqual(face_loss["temporal_vertex_acceleration"].weight, 5e4)

    pose_temporal = face_loss["pose_temporal"]
    self.assertIsInstance(pose_temporal, temporal.TemporalRotationLoss)
    self.assertIsNotNone(pose_temporal.per_joint_weights)
    for weight_val, joint_name in zip(
        pose_temporal.per_joint_weights, self.gnm_np.joint_names
    ):
      if "eye" in joint_name.lower():
        self.assertEqual(weight_val, 0.1)
      elif "jaw" in joint_name.lower():
        self.assertEqual(weight_val, 1.0)
      else:
        self.assertEqual(weight_val, 10.0)

    self.assertNotIn("sticky_lips", face_loss)
    self.assertNotIn("eyeball_contact", face_loss)
    self.assertNotIn("eyeball_intersection", face_loss)

  def test_build_face_loss_with_anatomical_terms(self) -> None:
    terms = face_losses.build_face_loss(
        gnm_np=self.gnm_np, include_anatomical_terms=True
    )
    face_loss = {term.name: term for term in terms}
    anatomical_terms = (
        "sticky_lips",
        "eyeball_contact",
        "eyeball_intersection",
        "lower_teeth_intersection",
        "upper_teeth_intersection",
        "tongue_tip_intersection",
        "tongue_middle_intersection",
        "tongue_back_intersection",
    )
    for term_name in anatomical_terms:
      self.assertIn(term_name, face_loss)
    self.assertEqual(face_loss["lower_teeth_intersection"].weight, 1e8)
    self.assertEqual(face_loss["upper_teeth_intersection"].weight, 1e8)
    self.assertEqual(face_loss["tongue_tip_intersection"].weight, 1e5)
    self.assertEqual(face_loss["tongue_middle_intersection"].weight, 1e5)
    self.assertEqual(face_loss["tongue_back_intersection"].weight, 1e5)
    self.assertEqual(face_loss["eyeball_contact"].weight, 1e5)
    self.assertEqual(face_loss["eyeball_intersection"].weight, 1e5)
    self.assertEqual(face_loss["sticky_lips"].weight, 1e-3)

  def test_build_face_loss_with_overrides_and_disabled_terms(self) -> None:
    terms = face_losses.build_face_loss(
        gnm_np=self.gnm_np,
        include_anatomical_terms=True,
        overrides={
            "sticky_lips": 0.05,
            "teeth_intersection": 2e5,
            "tongue_intersection": 3e5,
        },
        disabled_terms=("eyeball_contact",),
    )
    face_loss = {term.name: term for term in terms}
    self.assertEqual(face_loss["sticky_lips"].weight, 0.05)
    self.assertEqual(face_loss["lower_teeth_intersection"].weight, 2e5)
    self.assertEqual(face_loss["upper_teeth_intersection"].weight, 2e5)
    self.assertEqual(face_loss["tongue_tip_intersection"].weight, 3e5)
    self.assertEqual(face_loss["tongue_middle_intersection"].weight, 3e5)
    self.assertEqual(face_loss["tongue_back_intersection"].weight, 3e5)
    self.assertNotIn("eyeball_contact", face_loss)

  def test_build_face_loss_default_eye_and_landmark_weights_and_override(
      self,
  ) -> None:
    default_terms = face_losses.build_face_loss(self.gnm_np)
    default_loss = {term.name: term for term in default_terms}
    self.assertEqual(default_loss["eyeball_contact"].weight, 1e5)
    self.assertEqual(default_loss["eyeball_intersection"].weight, 1e5)
    self.assertEqual(default_loss["landmark_reprojection"].weight, 2.0)

    scalar_overridden_terms = face_losses.build_face_loss(
        self.gnm_np,
        overrides={"landmark_reprojection": 100.0},
    )
    scalar_overridden_loss = {
        term.name: term for term in scalar_overridden_terms
    }
    self.assertEqual(
        scalar_overridden_loss["landmark_reprojection"].weight, 100.0
    )

    mapping_overridden_terms = face_losses.build_face_loss(
        self.gnm_np,
        overrides={"landmark_reprojection": {"weight": 1000.0}},
    )
    mapping_overridden_loss = {
        term.name: term for term in mapping_overridden_terms
    }
    self.assertEqual(
        mapping_overridden_loss["landmark_reprojection"].weight, 1000.0
    )

  def test_jax_jit_pytree_compatibility(self) -> None:
    terms = face_losses.build_face_loss(
        gnm_np=self.gnm_np, include_anatomical_terms=True
    )
    gnm_vertices = jnp.zeros(
        (1, 1, 1, self.gnm_np.num_vertices, 3), dtype=jnp.float32
    )
    landmarks_3d = jnp.zeros((1, 1, 68, 3), dtype=jnp.float32)
    landmarks_2d = jnp.zeros((1, 1, 1, 68, 2), dtype=jnp.float32)
    joint_transforms = jnp.broadcast_to(
        jnp.eye(4, dtype=jnp.float32),
        (1, 1, 1, self.gnm_np.num_joints, 4, 4),
    )
    gnm_output = forward_module.GNMForwardOutput(
        vertices=gnm_vertices,
        joint_transforms=joint_transforms,
        neutral_vertices=gnm_vertices,
        just_expression_vertices=gnm_vertices,
    )
    context = losses_context.FittingContext(
        collection=collection_module.Collection.create(
            landmarks=landmarks_module.Landmarks.create(
                points=jnp.zeros((1, 1, 1, 68, 2), dtype=jnp.float32),
            )
        ),
        parameters=_create_test_parameters(
            num_people=1,
            num_frames=1,
            identity_dim=self.gnm_np.identity_dim,
            expression_dim=self.gnm_np.expression_dim,
            num_joints=self.gnm_np.num_joints,
        ),
        forward_output=forward_module.ForwardOutput(
            gnm_output=gnm_output,
            camera=camera_module.Camera.create(image_size=(512, 512)),
            landmarks_3d=landmarks_3d,
            landmarks_2d=landmarks_2d,
        ),
    )

    @jax.jit
    def evaluate_loss_jit(
        context_node: losses_context.FittingContext,
    ) -> composite.LossOutput:
      return composite.compute_total_loss(terms, context_node)

    loss_output = evaluate_loss_jit(context)
    self.assertTrue(jnp.isfinite(loss_output.total_loss))
    for term_value in loss_output.loss_terms.values():
      self.assertTrue(jnp.isfinite(term_value))

  def test_configure_loss_terms_dotted_override_conflict(self) -> None:
    terms = (
        temporal.TemporalVertexVelocityLoss(weight=1.0),
        priors.ExpressionPriorLoss(weight=1.0),
    )
    with self.assertRaisesRegex(ValueError, "expression_prior"):
      composite.configure_loss_terms(
          terms,
          disabled_terms=("expression_prior",),
          term_overrides={"expression_prior.weight": 2.0},
      )
    with self.assertRaisesRegex(ValueError, "temporal_vertices"):
      composite.configure_loss_terms(
          terms,
          disabled_terms=("temporal_vertices",),
          term_overrides={"temporal_vertex_velocity.weight": 2.0},
      )

  def test_build_face_loss_robustifier_override(self) -> None:
    terms = face_losses.build_face_loss(
        gnm_np=self.gnm_np,
        include_anatomical_terms=False,
        overrides={
            "landmark_reprojection.robustifier": kernels.L1Robustifier()
        },
    )
    terms_by_name = {term.name: term for term in terms}
    landmark_term = cast(
        landmark.LandmarkReprojectionLoss,
        terms_by_name["landmark_reprojection"],
    )
    self.assertIsInstance(landmark_term.robustifier, kernels.L1Robustifier)

  def test_build_face_loss_dotted_group_override_and_strict_validation(
      self,
  ) -> None:
    terms = face_losses.build_face_loss(
        gnm_np=self.gnm_np,
        include_anatomical_terms=True,
        overrides={
            "tongue_intersection.weight": 4e5,
            "tongue_tip_intersection.weight": 9e5,
        },
    )
    face_loss = {term.name: term for term in terms}
    self.assertEqual(face_loss["tongue_tip_intersection"].weight, 9e5)
    self.assertEqual(face_loss["tongue_middle_intersection"].weight, 4e5)
    self.assertEqual(face_loss["tongue_back_intersection"].weight, 4e5)

    with self.assertRaisesRegex(ValueError, "Unknown loss term overrides"):
      face_losses.build_face_loss(
          gnm_np=self.gnm_np,
          overrides={"nonexistent_term.weight": 1.0},
      )
    with self.assertRaisesRegex(ValueError, "Unknown disabled loss terms"):
      face_losses.build_face_loss(
          gnm_np=self.gnm_np,
          disabled_terms=("nonexistent_term",),
      )


def _make_forward_output(
    *,
    num_people: int = 1,
    num_frames: int = 1,
    num_views: int = 1,
    num_vertices: int = 10,
    landmarks_3d: jt.Float[jt.Array, "..."] | None = None,
    landmarks_2d: jt.Float[jt.Array, "..."] | None = None,
    image_size: tuple[int, int] = (512, 512),
) -> forward_module.ForwardOutput:
  vertices = jnp.zeros(
      (num_people, num_frames, num_views, num_vertices, 3), dtype=jnp.float32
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


def _create_test_parameters(
    identity: jt.Float[jt.Array, "..."] | None = None,
    expression: jt.Float[jt.Array, "..."] | None = None,
    rotations: jt.Float[jt.Array, "..."] | None = None,
    translation: jt.Float[jt.Array, "..."] | None = None,
    num_people: int = 1,
    num_frames: int = 1,
    identity_dim: int = 10,
    expression_dim: int = 10,
    num_joints: int = 4,
) -> param_module.FittingParameters:
  if identity is None:
    identity = jnp.zeros((num_people, identity_dim), dtype=jnp.float32)
  if expression is None:
    expression = jnp.zeros(
        (num_people, num_frames, expression_dim), dtype=jnp.float32
    )
  if rotations is None:
    rotations = jnp.zeros(
        (num_people, num_frames, num_joints, 3), dtype=jnp.float32
    )
  if translation is None:
    translation = jnp.zeros((num_people, num_frames, 3), dtype=jnp.float32)

  return param_module.FittingParameters.create(
      gnm=param_module.GNMParameters.create(
          identity=identity,
          expression=expression,
          rotations=rotations,
          translation=translation,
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
