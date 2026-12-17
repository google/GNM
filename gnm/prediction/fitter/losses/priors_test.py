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
from gnm.prediction.fitter import forward as forward_module
from gnm.prediction.fitter import landmarks as landmarks_module
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import reduce as reduce_module
from gnm.prediction.fitter.losses import base
from gnm.prediction.fitter.losses import composite
from gnm.prediction.fitter.losses import priors
from gnm.shape import gnm_numpy
from gnm.shape import gnm_test_utils
import jax.numpy as jnp
import jaxtyping as jt


class PriorsTest(parameterized.TestCase):

  def test_l2_prior_loss(self) -> None:
    parameter_tensor = jnp.ones((2, 4), dtype=jnp.float32) * 2.0
    loss_value = priors.l2_prior_loss(parameter_tensor)
    self.assertAlmostEqual(float(loss_value), 4.0, places=5)

  def test_l2_prior_loss_with_mask_and_reduction(self) -> None:
    parameter_tensor = jnp.ones((2, 4), dtype=jnp.float32) * 2.0
    mask = jnp.array([True, False], dtype=jnp.bool_)

    mean_loss = priors.l2_prior_loss(
        parameter_tensor, mask=mask, reduction=reduce_module.Reduction.MEAN
    )
    self.assertAlmostEqual(float(mean_loss), 4.0, places=5)

    sum_loss = priors.l2_prior_loss(
        parameter_tensor, mask=mask, reduction=reduce_module.Reduction.SUM
    )
    self.assertAlmostEqual(float(sum_loss), 16.0, places=5)

    none_loss = priors.l2_prior_loss(
        parameter_tensor, mask=mask, reduction=reduce_module.Reduction.NONE
    )
    self.assertTrue(
        jnp.allclose(none_loss, jnp.array([4.0, 0.0], dtype=jnp.float32))
    )

  def test_l2_prior_loss_elementwise(self) -> None:
    parameter_tensor = jnp.array([[1.0, 2.0]], dtype=jnp.float32)
    mean_val = priors.l2_prior_loss(
        parameter_tensor, reduction=reduce_module.Reduction.MEAN
    )
    self.assertAlmostEqual(float(mean_val), 2.5, places=5)

    sum_val = priors.l2_prior_loss(
        parameter_tensor, reduction=reduce_module.Reduction.SUM
    )
    self.assertAlmostEqual(float(sum_val), 5.0, places=5)

    none_val = priors.l2_prior_loss(
        parameter_tensor, reduction=reduce_module.Reduction.NONE
    )
    self.assertEqual(none_val.shape, (1,))
    self.assertAlmostEqual(float(none_val[0]), 2.5, places=5)

  def test_pose_prior_loss_per_joint_weights(self) -> None:
    rotations = jnp.zeros((1, 1, 5, 3), dtype=jnp.float32)
    rotations = rotations.at[0, 0, 0].set(10.0)
    rotations = rotations.at[0, 0, 1].set(1.0)
    rotations = rotations.at[0, 0, 2].set(2.0)
    rotations = rotations.at[0, 0, 3].set(3.0)
    rotations = rotations.at[0, 0, 4].set(4.0)

    loss_default = priors.pose_prior_loss(
        rotations,
        joint_weights=(0.0, 1.0, 1.0, 1.0, 1.0),
    )
    self.assertAlmostEqual(float(loss_default), 7.5, places=4)

    loss_custom = priors.pose_prior_loss(
        rotations,
        joint_weights=(0.0, 2.0, 0.5, 0.0, 0.0),
    )
    self.assertAlmostEqual(float(loss_custom), 2.0, places=4)

  def test_pose_prior_loss_shape_validation(self) -> None:
    valid_rotations = jnp.zeros((1, 1, 5, 3), dtype=jnp.float32)
    loss_val = priors.pose_prior_loss(valid_rotations)
    self.assertAlmostEqual(float(loss_val), 0.0, places=5)

    invalid_1d = jnp.zeros((3,), dtype=jnp.float32)
    with self.assertRaises((ValueError, jt.TypeCheckError)):
      priors.pose_prior_loss(invalid_1d)

    invalid_last_dim = jnp.zeros((1, 1, 5, 4), dtype=jnp.float32)
    with self.assertRaises((ValueError, jt.TypeCheckError)):
      priors.pose_prior_loss(invalid_last_dim)

  def test_joint_pose_prior_loss_term(self) -> None:
    pose_loss_term = priors.JointPosePriorLoss(
        weight=2.0,
        joint_weights=(0.0, 1.0, 0.5, 0.25, 0.25),
    )
    self.assertEqual(pose_loss_term.weight, 2.0)
    self.assertEqual(pose_loss_term.joint_weights, (0.0, 1.0, 0.5, 0.25, 0.25))

    fitting_params = _create_test_parameters(
        rotations=jnp.ones((1, 1, 1, 5, 3), dtype=jnp.float32)
    )
    context = _create_test_context(fitting_params)
    evaluated_loss = composite.compute_total_loss((pose_loss_term,), context)
    self.assertAlmostEqual(float(evaluated_loss.total_loss), 1.0, places=4)

  def test_expression_prior_loss_defaults(self) -> None:
    loss_term = priors.ExpressionPriorLoss()
    self.assertAlmostEqual(loss_term.weight, 5e-2, places=6)

  def test_identity_prior_component_weights_caps_to_num_components(
      self,
  ) -> None:
    loss_term = priors.IdentityPriorLoss(
        num_identity_components=2,
        identity_names=("comp_0", "teeth_1", "teeth_2"),
        region_weights={"teeth": 50.0},
    )
    weights = loss_term.component_weights
    self.assertEqual(weights.shape, (2,))
    self.assertAlmostEqual(float(weights[0]), 1.0, places=5)
    self.assertAlmostEqual(float(weights[1]), 50.0, places=5)

  def test_prior_losses_collapse_singleton_batch_axes_in_mask(self) -> None:
    mask = jnp.array(
        [[[True, False], [False, False], [True, True]]], dtype=jnp.bool_
    )
    identity = jnp.ones((1, 1, 1, 4), dtype=jnp.float32) * 2.0
    id_loss = priors.IdentityPriorLoss(weight=1.0)(identity=identity, mask=mask)
    self.assertAlmostEqual(float(id_loss), 4.0, places=5)

    l2_loss = priors.l2_prior_loss(identity, mask=mask)
    self.assertAlmostEqual(float(l2_loss), 4.0, places=5)

    rotations = jnp.ones((1, 1, 1, 4, 3), dtype=jnp.float32)
    pose_loss = priors.pose_prior_loss(rotations, mask=mask)
    self.assertAlmostEqual(float(pose_loss), 1.0, places=5)


class PriorsGNMIntegrationTest(parameterized.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.gnm_np = gnm_test_utils.load_gnm(gnm_numpy.GNM, "v3", "head")

  def test_identity_prior_loss_from_gnm(self) -> None:
    loss_term = priors.IdentityPriorLoss.from_gnm(
        self.gnm_np,
        weight=1.0,
        num_identity_components=60,
        region_weights={"teeth": 50.0},
    )
    self.assertEqual(loss_term.weight, 1.0)
    self.assertEqual(loss_term.num_identity_components, 60)
    self.assertIsNotNone(loss_term.component_weights)
    assert loss_term.component_weights is not None
    self.assertEqual(loss_term.component_weights.shape, (60,))

    identity_tensor = jnp.ones((1, 60), dtype=jnp.float32)
    fitting_params = _create_test_parameters(identity=identity_tensor)
    context = _create_test_context(fitting_params)
    evaluated = composite.compute_total_loss((loss_term,), context).total_loss
    self.assertAlmostEqual(
        float(evaluated),
        float(jnp.mean(loss_term.component_weights)),
        places=4,
    )

  def test_identity_prior_loss_from_gnm_full_basis_defaults(self) -> None:
    loss_term = priors.IdentityPriorLoss.from_gnm(self.gnm_np)
    self.assertAlmostEqual(loss_term.weight, 1e-3, places=6)
    self.assertIsNone(loss_term.num_identity_components)
    self.assertIsNotNone(loss_term.component_weights)
    assert loss_term.component_weights is not None
    self.assertEqual(
        loss_term.component_weights.shape, (self.gnm_np.identity_dim,)
    )

    teeth_indices = [
        i
        for i, name in enumerate(self.gnm_np.identity_names)
        if "teeth" in name.lower()
    ]
    if teeth_indices:
      for index in teeth_indices:
        self.assertAlmostEqual(
            float(loss_term.component_weights[index]), 100.0, places=4
        )

  def test_joint_pose_prior_loss_from_names(self) -> None:
    num_joints = self.gnm_np.num_joints
    first_non_root = self.gnm_np.joint_names[1]
    loss_term = priors.JointPosePriorLoss.from_names(
        self.gnm_np,
        weight=1.0,
        joint_weights={first_non_root: 4.0},
        default_weight=1.0,
        exclude_root=True,
    )
    self.assertEqual(loss_term.weight, 1.0)
    self.assertIsNotNone(loss_term.joint_indices)
    self.assertIsNotNone(loss_term.joint_weights)
    assert loss_term.joint_indices is not None
    assert loss_term.joint_weights is not None
    self.assertEqual(loss_term.joint_indices, tuple(range(1, num_joints)))
    self.assertEqual(loss_term.joint_weights[0], 4.0)

    rotations_tensor = jnp.ones((1, 1, 1, num_joints, 3), dtype=jnp.float32)
    fitting_params = _create_test_parameters(rotations=rotations_tensor)
    context = _create_test_context(fitting_params)
    evaluated = composite.compute_total_loss((loss_term,), context).total_loss
    expected_loss = (4.0 + float(num_joints - 2) * 1.0) / float(num_joints - 1)
    self.assertAlmostEqual(float(evaluated), expected_loss, places=4)

  def test_joint_pose_prior_head_only_defaults(self) -> None:
    default_term = priors.JointPosePriorLoss()
    named_term = priors.JointPosePriorLoss.from_names(self.gnm_np)

    self.assertAlmostEqual(default_term.weight, 1e-1, places=5)
    self.assertAlmostEqual(named_term.weight, 1e-1, places=5)

    num_joints = self.gnm_np.num_joints
    rotations_jaw_eye = jnp.zeros((1, 1, 1, num_joints, 3), dtype=jnp.float32)
    if num_joints > 2:
      rotations_jaw_eye = rotations_jaw_eye.at[..., 2, :].set(2.0)
    if num_joints > 3:
      rotations_jaw_eye = rotations_jaw_eye.at[..., 3, :].set(1.5)
    if num_joints > 4:
      rotations_jaw_eye = rotations_jaw_eye.at[..., 4, :].set(1.5)

    params_jaw_eye = _create_test_parameters(rotations=rotations_jaw_eye)
    context_jaw_eye = _create_test_context(params_jaw_eye)
    self.assertAlmostEqual(
        float(
            composite.compute_total_loss(
                (default_term,), context_jaw_eye
            ).total_loss
        ),
        0.0,
        places=5,
    )
    self.assertAlmostEqual(
        float(
            composite.compute_total_loss(
                (named_term,), context_jaw_eye
            ).total_loss
        ),
        0.0,
        places=5,
    )

    rotations_head = jnp.zeros((1, 1, 1, num_joints, 3), dtype=jnp.float32)
    rotations_head = rotations_head.at[..., 1, :].set(1.0)
    params_head = _create_test_parameters(rotations=rotations_head)
    context_head = _create_test_context(params_head)

    loss_default = float(
        composite.compute_total_loss((default_term,), context_head).total_loss
    )
    loss_named = float(
        composite.compute_total_loss((named_term,), context_head).total_loss
    )
    self.assertAlmostEqual(loss_default, 0.1, places=5)
    self.assertAlmostEqual(loss_named, 0.1, places=5)

  def test_joint_pose_prior_joint_names_without_weights(self) -> None:
    first_non_root = self.gnm_np.joint_names[1]
    loss_term = priors.JointPosePriorLoss.from_names(
        self.gnm_np,
        weight=1.0,
        joint_names=(first_non_root,),
    )
    self.assertEqual(loss_term.joint_indices, (1,))
    self.assertEqual(loss_term.joint_weights, (1.0,))

  def test_joint_pose_prior_indices_without_weights(self) -> None:
    num_joints = self.gnm_np.num_joints
    loss_term = priors.JointPosePriorLoss(
        weight=1.0,
        joint_indices=(2,),
        joint_weights=None,
    )
    rotations = jnp.zeros((1, 1, 1, num_joints, 3), dtype=jnp.float32)
    rotations = rotations.at[..., 2, :].set(1.0)
    context = _create_test_context(_create_test_parameters(rotations=rotations))
    evaluated = float(
        composite.compute_total_loss((loss_term,), context).total_loss
    )
    self.assertAlmostEqual(evaluated, 1.0, places=5)


def _create_test_parameters(
    identity: jt.Float[jt.Array, "..."] | None = None,
    expression: jt.Float[jt.Array, "..."] | None = None,
    rotations: jt.Float[jt.Array, "..."] | None = None,
) -> param_module.FittingParameters:
  return param_module.FittingParameters.create(
      gnm=param_module.GNMParameters.create(
          identity=(
              jnp.zeros((1, 10), dtype=jnp.float32)
              if identity is None
              else identity
          ),
          expression=(
              jnp.zeros((1, 1, 10), dtype=jnp.float32)
              if expression is None
              else expression
          ),
          rotations=(
              jnp.zeros((1, 1, 1, 5, 3), dtype=jnp.float32)
              if rotations is None
              else rotations
          ),
          translation=jnp.zeros((1, 1, 1, 3), dtype=jnp.float32),
      ),
      camera=camera_module.Camera.create(image_size=(512, 512)),
  )


def _create_test_context(
    parameters: param_module.FittingParameters,
    mask: jt.Bool[jt.Array, "..."] | None = None,
) -> base.FittingContext:
  num_people, num_frames, num_views = parameters.batch_shape
  vertices = jnp.zeros((num_people, num_frames, num_views, 10, 3))
  gnm_output = forward_module.GNMForwardOutput(
      vertices=vertices,
      joint_transforms=jnp.broadcast_to(
          jnp.eye(4, dtype=jnp.float32),
          (num_people, num_frames, num_views, 5, 4, 4),
      ),
      neutral_vertices=vertices,
      just_expression_vertices=vertices,
  )
  return base.FittingContext(
      collection=collection_module.Collection.create(
          landmarks=landmarks_module.Landmarks.create(
              points=jnp.zeros((num_people, num_frames, num_views, 5, 2)),
              weights=jnp.zeros((num_people, num_frames, num_views, 5)),
          ),
          mask=mask,
      ),
      parameters=parameters,
      forward_output=forward_module.ForwardOutput(
          gnm_output=gnm_output,
          camera=camera_module.Camera.create(image_size=(512, 512)),
          landmarks_3d=jnp.zeros((num_people, num_frames, num_views, 5, 3)),
          landmarks_2d=jnp.zeros((num_people, num_frames, num_views, 5, 2)),
      ),
  )


if __name__ == "__main__":
  absltest.main()
