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
from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import forward as forward_module
from gnm.prediction.fitter import landmarks as landmarks_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import sampling as sampling_module
from gnm.prediction.fitter import test_fixtures
from gnm.shape import gnm_jax
from gnm.shape import gnm_test_utils
import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np


class ParametersTest(absltest.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.gnm_jnp = gnm_test_utils.load_gnm(gnm_jax.GNM, "v3", "head")
    self.camera_instance = camera_module.Camera.create(
        orientation=jnp.eye(3),
        position=jnp.array([0.0, 0.0, -1.0]),
        focal_length=(500.0, 500.0),
        principal_point=(256.0, 256.0),
        image_size=(512, 512),
    )
    self.correspondences = test_fixtures.MockCorrespondences()
    self.collection = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(
            points=jnp.zeros((1, 2, 1, 10, 2)),
            correspondences=self.correspondences,
        ),
    )

  def test_parameter_sharing_active_and_reduction_axes(self) -> None:
    self.assertEqual(
        parameter_container.ParameterSharing.GLOBAL.active_axes, ()
    )
    self.assertEqual(
        parameter_container.ParameterSharing.GLOBAL.reduction_axes, (0, 1, 2)
    )
    self.assertEqual(
        parameter_container.ParameterSharing.PER_PERSON.active_axes, (0,)
    )
    self.assertEqual(
        parameter_container.ParameterSharing.PER_PERSON.reduction_axes, (1, 2)
    )
    self.assertEqual(
        parameter_container.ParameterSharing.PER_FRAME.active_axes, (1,)
    )
    self.assertEqual(
        parameter_container.ParameterSharing.PER_FRAME.reduction_axes, (0, 2)
    )
    self.assertEqual(
        parameter_container.ParameterSharing.PER_VIEW.active_axes, (2,)
    )
    self.assertEqual(
        parameter_container.ParameterSharing.PER_VIEW.reduction_axes, (0, 1)
    )
    self.assertEqual(
        parameter_container.ParameterSharing.PER_PERSON_FRAME.active_axes,
        (0, 1),
    )
    self.assertEqual(
        parameter_container.ParameterSharing.PER_PERSON_FRAME.reduction_axes,
        (2,),
    )
    self.assertEqual(
        parameter_container.ParameterSharing.PER_PERSON_VIEW.active_axes, (0, 2)
    )
    self.assertEqual(
        parameter_container.ParameterSharing.PER_PERSON_VIEW.reduction_axes,
        (1,),
    )
    self.assertEqual(
        parameter_container.ParameterSharing.PER_FRAME_VIEW.active_axes, (1, 2)
    )
    self.assertEqual(
        parameter_container.ParameterSharing.PER_FRAME_VIEW.reduction_axes, (0,)
    )
    self.assertEqual(
        parameter_container.ParameterSharing.UNIQUE.active_axes, (0, 1, 2)
    )
    self.assertEqual(
        parameter_container.ParameterSharing.UNIQUE.reduction_axes, ()
    )

  def test_parameter_sharing_axis_flags(self) -> None:
    # 2D batch (P, F)
    self.assertEqual(
        parameter_container.ParameterSharing.GLOBAL.axis_flags(2),
        (False, False),
    )
    self.assertEqual(
        parameter_container.ParameterSharing.PER_PERSON.axis_flags(2),
        (True, False),
    )
    self.assertEqual(
        parameter_container.ParameterSharing.PER_FRAME.axis_flags(2),
        (False, True),
    )
    self.assertEqual(
        parameter_container.ParameterSharing.PER_VIEW.axis_flags(2),
        (False, False),
    )
    self.assertEqual(
        parameter_container.ParameterSharing.PER_PERSON_FRAME.axis_flags(2),
        (True, True),
    )
    self.assertEqual(
        parameter_container.ParameterSharing.PER_PERSON_VIEW.axis_flags(2),
        (True, False),
    )
    self.assertEqual(
        parameter_container.ParameterSharing.PER_FRAME_VIEW.axis_flags(2),
        (False, True),
    )
    self.assertEqual(
        parameter_container.ParameterSharing.UNIQUE.axis_flags(2), (True, True)
    )

    # 3D batch (P, F, V)
    self.assertEqual(
        parameter_container.ParameterSharing.GLOBAL.axis_flags(3),
        (False, False, False),
    )
    self.assertEqual(
        parameter_container.ParameterSharing.PER_PERSON.axis_flags(3),
        (True, False, False),
    )
    self.assertEqual(
        parameter_container.ParameterSharing.PER_FRAME.axis_flags(3),
        (False, True, False),
    )
    self.assertEqual(
        parameter_container.ParameterSharing.PER_VIEW.axis_flags(3),
        (False, False, True),
    )
    self.assertEqual(
        parameter_container.ParameterSharing.PER_PERSON_FRAME.axis_flags(3),
        (True, True, False),
    )
    self.assertEqual(
        parameter_container.ParameterSharing.PER_PERSON_VIEW.axis_flags(3),
        (True, False, True),
    )
    self.assertEqual(
        parameter_container.ParameterSharing.PER_FRAME_VIEW.axis_flags(3),
        (False, True, True),
    )
    self.assertEqual(
        parameter_container.ParameterSharing.UNIQUE.axis_flags(3),
        (True, True, True),
    )

    with self.assertRaises(ValueError):
      parameter_container.ParameterSharing.GLOBAL.axis_flags(4)

  def test_canonicalize_parameter_value(self) -> None:
    # 0D batch scalar
    raw_scalar = jnp.ones((4,))
    canonical_0d = parameter_container.canonicalize_parameter_value(
        raw_scalar,
        sharing=parameter_container.ParameterSharing.GLOBAL,
        semantic_rank=1,
    )
    self.assertEqual(canonical_0d.shape, (1, 1, 1, 4))

    # Active axes matching length
    raw_person = jnp.ones((2, 4))
    canonical_person = parameter_container.canonicalize_parameter_value(
        raw_person,
        sharing=parameter_container.ParameterSharing.PER_PERSON,
        semantic_rank=1,
    )
    self.assertEqual(canonical_person.shape, (2, 1, 1, 4))

    raw_frame = jnp.ones((3, 4))
    canonical_frame = parameter_container.canonicalize_parameter_value(
        raw_frame,
        sharing=parameter_container.ParameterSharing.PER_FRAME,
        semantic_rank=1,
    )
    self.assertEqual(canonical_frame.shape, (1, 3, 1, 4))

    # 3D batch shape with invalid shared dimension
    with self.assertRaises(ValueError):
      parameter_container.canonicalize_parameter_value(
          jnp.ones((2, 3, 1, 4)),
          sharing=parameter_container.ParameterSharing.PER_PERSON,
          semantic_rank=1,
      )

  def test_domain_invariance_validation(self) -> None:
    # GNMParameters rejects view-varying sharing (UNIQUE, PER_VIEW)
    with self.assertRaises(ValueError):
      param_module.GNMParameters.default(
          gnm_jnp=self.gnm_jnp,
          identity_sharing=parameter_container.ParameterSharing.UNIQUE,
      )

    with self.assertRaises(ValueError):
      param_module.GNMParameters.default(
          gnm_jnp=self.gnm_jnp,
          expression_sharing=parameter_container.ParameterSharing.PER_VIEW,
      )

    # Camera rejects person-varying extrinsics
    with self.assertRaises(ValueError):
      camera_module.Camera.create(
          image_size=(512, 512),
          sharing=parameter_container.ParameterSharing.PER_PERSON,
      )

    with self.assertRaises(ValueError):
      camera_module.Camera.create(
          image_size=(512, 512),
          sharing=parameter_container.ParameterSharing.UNIQUE,
      )

  def test_parameter_create_and_validation(self) -> None:
    # ndim < semantic_rank raises ValueError
    with self.assertRaises(ValueError):
      parameter_container.Parameter.create(
          jnp.zeros((10,)),
          semantic_rank=2,
      )

    # Valid creation
    param = parameter_container.Parameter.create(
        jnp.zeros((2, 1, 1, 80)),
        sharing=parameter_container.ParameterSharing.PER_PERSON,
        semantic_rank=1,
    )
    self.assertEqual(param.value.shape, (2, 1, 1, 80))
    self.assertEqual(
        param.sharing, parameter_container.ParameterSharing.PER_PERSON
    )
    self.assertEqual(param.semantic_rank, 1)
    self.assertTrue(param.optimize)

    # Shared axis violation raises ValueError (frame dim > 1 for PER_PERSON).
    with self.assertRaises(ValueError):
      parameter_container.Parameter.create(
          jnp.zeros((2, 3, 1, 80)),
          sharing=parameter_container.ParameterSharing.PER_PERSON,
          semantic_rank=1,
      )

  def test_parameter_broadcast_to(self) -> None:
    # Broadcast from (2, 1, 1, 80) to (2, 4, 3, 80)
    param = parameter_container.Parameter.create(
        jnp.ones((2, 1, 1, 80)),
        sharing=parameter_container.ParameterSharing.PER_PERSON,
        semantic_rank=1,
    )
    broadcasted = param.broadcast_to((2, 4, 3))
    self.assertEqual(broadcasted.value.shape, (2, 4, 3, 80))
    self.assertTrue(jnp.allclose(broadcasted.value, 1.0))

    # Broadcast with canonicalize from 1D batch (2, 80) to (2, 4, 3, 80)
    # for PER_PERSON
    param_1d = parameter_container.Parameter.create(
        jnp.ones((2, 80)),
        sharing=parameter_container.ParameterSharing.PER_PERSON,
        semantic_rank=1,
        canonicalize=True,
    )
    broadcasted_1d = param_1d.broadcast_to((2, 4, 3))
    self.assertEqual(broadcasted_1d.value.shape, (2, 4, 3, 80))

    # Broadcast from GLOBAL (1, 1, 1, 80) to (2, 4, 3, 80)
    param_global = parameter_container.Parameter.create(
        jnp.ones((80,)),
        sharing=parameter_container.ParameterSharing.GLOBAL,
        semantic_rank=1,
        canonicalize=True,
    )
    broadcasted_global = param_global.broadcast_to((2, 4, 3))
    self.assertEqual(broadcasted_global.value.shape, (2, 4, 3, 80))

  def test_parameter_update_and_reduction(self) -> None:
    param = parameter_container.Parameter.create(
        jnp.zeros((2, 1, 1, 4)),
        sharing=parameter_container.ParameterSharing.PER_PERSON,
        semantic_rank=1,
    )
    new_val = jnp.broadcast_to(
        jnp.array([[[[2.0]], [[4.0]]], [[[10.0]], [[20.0]]]]), (2, 2, 1, 4)
    )
    updated = param.update(new_val)
    self.assertEqual(updated.value.shape, (2, 1, 1, 4))
    np.testing.assert_allclose(updated.value[0, 0, 0], np.full((4,), 3.0))
    np.testing.assert_allclose(updated.value[1, 0, 0], np.full((4,), 15.0))

    mask = jnp.array([[[True], [False]], [[False], [True]]])
    masked_updated = param.update(new_val, mask=mask)
    np.testing.assert_allclose(
        masked_updated.value[0, 0, 0], np.full((4,), 2.0)
    )
    np.testing.assert_allclose(
        masked_updated.value[1, 0, 0], np.full((4,), 20.0)
    )

  def test_parameter_getitem_slicing(self) -> None:
    param = parameter_container.Parameter.create(
        jnp.arange(2 * 3 * 2 * 4, dtype=jnp.float32).reshape(2, 3, 2, 4),
        sharing=parameter_container.ParameterSharing.UNIQUE,
        semantic_rank=1,
    )
    sliced = param[0, 1:3, 1]
    self.assertEqual(sliced.value.shape, (1, 2, 1, 4))

  def test_fitting_parameters_default(self) -> None:
    parameters = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera_instance,
        num_people=2,
        num_frames=3,
    )

    self.assertIsInstance(parameters, param_module.FittingParameters)
    self.assertIsInstance(parameters.gnm, param_module.GNMParameters)
    self.assertIsInstance(parameters.camera, camera_module.Camera)

    # Test 3D (P, F, U=1, ...) shapes
    self.assertEqual(
        parameters.gnm.identity.value.shape,
        (2, 1, 1, self.gnm_jnp.identity_dim),
    )
    self.assertEqual(
        parameters.gnm.expression.value.shape,
        (2, 3, 1, self.gnm_jnp.expression_dim),
    )
    self.assertEqual(
        parameters.gnm.rotations.value.shape,
        (2, 3, 1, self.gnm_jnp.num_joints, 3),
    )
    self.assertEqual(parameters.gnm.translation.value.shape, (2, 3, 1, 3))
    self.assertEqual(parameters.camera.position.value.shape, (3,))
    self.assertEqual(parameters.camera.rotation.value.shape, (3,))

    # Test mask extraction
    mask = param_module.optimize_mask_from_parameter_tree(parameters)
    self.assertTrue(mask.gnm.identity.value)
    self.assertTrue(mask.gnm.expression.value)
    self.assertTrue(mask.camera.position.value)

  def test_gnm_parameters_default_with_sharing(self) -> None:
    # PER_PERSON (default)
    gnm_parameters = param_module.GNMParameters.default(
        gnm_jnp=self.gnm_jnp,
        num_people=2,
        num_frames=3,
        optimize_identity=False,
        optimize_expression=True,
        identity_sharing=parameter_container.ParameterSharing.PER_PERSON,
    )
    self.assertEqual(
        gnm_parameters.identity.value.shape,
        (2, 1, 1, self.gnm_jnp.identity_dim),
    )
    self.assertEqual(
        gnm_parameters.expression.value.shape,
        (2, 3, 1, self.gnm_jnp.expression_dim),
    )
    self.assertFalse(gnm_parameters.identity.optimize)
    self.assertTrue(gnm_parameters.expression.optimize)

    # GLOBAL
    gnm_global = param_module.GNMParameters.default(
        gnm_jnp=self.gnm_jnp,
        num_people=2,
        num_frames=3,
        identity_sharing=parameter_container.ParameterSharing.GLOBAL,
    )
    self.assertEqual(
        gnm_global.identity.value.shape,
        (1, 1, 1, self.gnm_jnp.identity_dim),
    )

    # PER_PERSON_FRAME
    gnm_ppf = param_module.GNMParameters.default(
        gnm_jnp=self.gnm_jnp,
        num_people=2,
        num_frames=3,
        identity_sharing=parameter_container.ParameterSharing.PER_PERSON_FRAME,
    )
    self.assertEqual(
        gnm_ppf.identity.value.shape,
        (2, 3, 1, self.gnm_jnp.identity_dim),
    )

  def test_gnm_parameters_create(self) -> None:
    custom_identity = jnp.ones((1, 1, 1, self.gnm_jnp.identity_dim))
    custom_expression = jnp.zeros((1, 2, 1, self.gnm_jnp.expression_dim))
    custom_rotations = jnp.zeros((1, 2, 1, self.gnm_jnp.num_joints, 3))
    custom_translation = jnp.zeros((1, 2, 1, 3))

    gnm_parameters = param_module.GNMParameters.create(
        identity=custom_identity,
        expression=custom_expression,
        rotations=custom_rotations,
        translation=custom_translation,
    )
    self.assertEqual(
        gnm_parameters.identity.value.shape,
        (1, 1, 1, self.gnm_jnp.identity_dim),
    )
    self.assertTrue(jnp.allclose(gnm_parameters.identity.value, 1.0))
    self.assertEqual(
        gnm_parameters.expression.value.shape,
        (1, 2, 1, self.gnm_jnp.expression_dim),
    )
    self.assertTrue(jnp.allclose(gnm_parameters.expression.value, 0.0))

  def test_gnm_parameters_as_dict(self) -> None:
    num_people = 2
    num_frames = 3
    identity_dim = self.gnm_jnp.identity_dim
    expression_dim = self.gnm_jnp.expression_dim
    num_joints = self.gnm_jnp.num_joints

    gnm_parameters = param_module.GNMParameters.default(
        gnm_jnp=self.gnm_jnp,
        num_people=num_people,
        num_frames=num_frames,
    )

    parameters_dict = gnm_parameters.as_dict()
    self.assertEqual(
        set(parameters_dict.keys()),
        {"identity", "expression", "rotations", "translation"},
    )
    self.assertEqual(
        parameters_dict["identity"].shape,
        (num_people, num_frames, 1, identity_dim),
    )
    self.assertEqual(
        parameters_dict["expression"].shape,
        (num_people, num_frames, 1, expression_dim),
    )
    self.assertEqual(
        parameters_dict["rotations"].shape,
        (num_people, num_frames, 1, num_joints, 3),
    )
    self.assertEqual(
        parameters_dict["translation"].shape,
        (num_people, num_frames, 1, 3),
    )

  def test_gnm_parameters_slicing(self) -> None:
    gnm_parameters = param_module.GNMParameters.default(
        gnm_jnp=self.gnm_jnp,
        num_people=2,
        num_frames=4,
    )
    sliced = gnm_parameters[1, 2:4, 0]
    self.assertEqual(
        sliced.identity.value.shape, (1, 1, 1, self.gnm_jnp.identity_dim)
    )
    self.assertEqual(
        sliced.expression.value.shape, (1, 2, 1, self.gnm_jnp.expression_dim)
    )

  def test_landmark_fitting_forward_and_gradient(self) -> None:
    parameters = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera_instance,
        num_people=1,
        num_frames=2,
    )

    output = forward_module.landmark_fitting_forward(
        gnm_jnp=self.gnm_jnp,
        parameters=parameters,
        collection=self.collection,
    )
    self.assertIsInstance(output, forward_module.ForwardOutput)
    self.assertEqual(output.vertices.shape[-2:], (self.gnm_jnp.num_vertices, 3))
    assert output.landmarks_3d is not None
    self.assertEqual(output.landmarks_3d.shape[-2:], (10, 3))
    assert output.landmarks_2d is not None
    self.assertEqual(output.landmarks_2d.shape[-2:], (10, 2))

    def landmark_fitting_forward_loss(
        params: param_module.FittingParameters,
    ) -> jt.Float[jt.Array, ""]:
      forward_output = forward_module.landmark_fitting_forward(
          gnm_jnp=self.gnm_jnp,
          parameters=params,
          collection=self.collection,
      )
      assert forward_output.landmarks_2d is not None
      return jnp.sum(forward_output.landmarks_2d)

    gradient_parameters = jax.grad(landmark_fitting_forward_loss)(parameters)
    grad_gnm = pending.require(gradient_parameters.gnm, "gradient_gnm")
    param_gnm = pending.require(parameters.gnm, "param_gnm")
    self.assertEqual(
        grad_gnm.identity.value.shape,
        param_gnm.identity.value.shape,
    )
    self.assertEqual(
        grad_gnm.expression.value.shape,
        param_gnm.expression.value.shape,
    )
    self.assertEqual(
        grad_gnm.rotations.value.shape,
        param_gnm.rotations.value.shape,
    )
    self.assertEqual(
        grad_gnm.translation.value.shape,
        param_gnm.translation.value.shape,
    )
    self.assertFalse(jnp.isnan(grad_gnm.identity.value).any())

  def test_iter_parameter_batches(self) -> None:
    gnm_params = param_module.GNMParameters.default(
        gnm_jnp=self.gnm_jnp,
        num_people=2,
        num_frames=3,
    )

    # Test batch_size=None (yields all P * F = 6 in 1 batch)
    batches_all = list(
        param_module.iter_parameter_batches(gnm_params, batch_size=None)
    )
    self.assertLen(batches_all, 1)
    self.assertEqual(batches_all[0]["start_index"], 0)
    self.assertEqual(batches_all[0]["end_index"], 6)
    self.assertEqual(batches_all[0]["identity"].shape[0], 6)
    self.assertEqual(batches_all[0]["expression"].shape[0], 6)
    self.assertEqual(batches_all[0]["rotations"].shape[0], 6)
    self.assertEqual(batches_all[0]["translation"].shape[0], 6)

    # Test batch_size=2 on (P=2, F=3) -> 3 batches
    batches_chunked = list(
        param_module.iter_parameter_batches(gnm_params, batch_size=2)
    )
    self.assertLen(batches_chunked, 3)
    expected_indices = [(0, 2), (2, 4), (4, 6)]
    for batch_dict, (expected_start, expected_end) in zip(
        batches_chunked, expected_indices
    ):
      self.assertEqual(batch_dict["start_index"], expected_start)
      self.assertEqual(batch_dict["end_index"], expected_end)
      self.assertEqual(batch_dict["identity"].shape[0], 2)
      self.assertEqual(batch_dict["expression"].shape[0], 2)
      self.assertEqual(batch_dict["rotations"].shape[0], 2)
      self.assertEqual(batch_dict["translation"].shape[0], 2)

    # Test ValueError when batch_size <= 0
    with self.assertRaises(ValueError):
      list(param_module.iter_parameter_batches(gnm_params, batch_size=0))
    with self.assertRaises(ValueError):
      list(param_module.iter_parameter_batches(gnm_params, batch_size=-1))

  def test_gnm_sharing_validation(self) -> None:
    gnm_sharing = param_module.GNMSharing()
    gnm_params = param_module.GNMParameters.default(gnm_jnp=self.gnm_jnp)
    gnm_sharing.validate(gnm_params)

    with self.assertRaises(ValueError):
      param_module.GNMSharing(
          identity=parameter_container.ParameterSharing.PER_VIEW
      )

    gnm_sharing_custom = param_module.GNMSharing(
        identity=parameter_container.ParameterSharing.GLOBAL
    )
    with self.assertRaises(ValueError):
      gnm_sharing_custom.validate(gnm_params)

  def test_camera_sharing_validation(self) -> None:
    cam_sharing = param_module.CameraSharing(
        extrinsics=parameter_container.ParameterSharing.GLOBAL,
        intrinsics=parameter_container.ParameterSharing.GLOBAL,
    )
    cam_params = camera_module.Camera.create(
        image_size=(512, 512),
        sharing=parameter_container.ParameterSharing.GLOBAL,
    )
    cam_sharing.validate(cam_params)

    with self.assertRaises(ValueError):
      param_module.CameraSharing(
          extrinsics=parameter_container.ParameterSharing.PER_PERSON
      )

    cam_sharing_mismatch = param_module.CameraSharing(
        extrinsics=parameter_container.ParameterSharing.PER_VIEW
    )
    with self.assertRaises(ValueError):
      cam_sharing_mismatch.validate(cam_params)

  def test_fitting_parameters_pending_construction(self) -> None:
    empty_params = param_module.FittingParameters()
    empty_params.validate()
    self.assertIs(empty_params.gnm, pending.PENDING)
    self.assertIs(empty_params.camera, pending.PENDING)
    with self.assertRaises(ValueError):
      _ = empty_params.num_people
    with self.assertRaises(ValueError):
      _ = empty_params.num_frames
    with self.assertRaises(ValueError):
      _ = empty_params.num_views

  def test_parameter_trainable_mask_gradient_freezing(self) -> None:
    param = parameter_container.Parameter.create(
        jnp.array([[[1.0], [2.0]]]),
        sharing=parameter_container.ParameterSharing.PER_PERSON_FRAME,
        semantic_rank=1,
    )
    sampled = sampling_module.SampledIndices.create(
        frames=[0, 1],
        trainable_mask=jnp.array([[[True], [False]]], dtype=jnp.bool_),
    )

    def loss_fn(p: parameter_container.Parameter) -> jt.Float[jt.Array, ""]:
      return jnp.sum(p[sampled].value)

    grads = jax.grad(loss_fn)(param)
    np.testing.assert_array_equal(
        grads.value, jnp.array([[[1.0], [0.0]]], dtype=jnp.float32)
    )

  def test_fitting_parameters_num_views_with_per_view_intrinsics(self) -> None:
    cam_params = camera_module.Camera.create(
        orientation=jnp.eye(3),
        position=jnp.array([0.0, 0.0, -1.0]),
        focal_length=(500.0, 500.0),
        principal_point=(256.0, 256.0),
        image_size=(512, 512),
        sharing=parameter_container.ParameterSharing.GLOBAL,
        intrinsics_sharing=parameter_container.ParameterSharing.PER_VIEW,
    )
    cam_params_3view = cam_params.broadcast_to((1, 1, 3))
    global_extrinsic_cam = cam_params_3view.replace(
        rotation=parameter_container.Parameter.create(
            jnp.zeros((1, 1, 1, 3)),
            sharing=parameter_container.ParameterSharing.GLOBAL,
            semantic_rank=1,
        ),
        position=parameter_container.Parameter.create(
            jnp.zeros((1, 1, 1, 3)),
            sharing=parameter_container.ParameterSharing.GLOBAL,
            semantic_rank=1,
        ),
    )
    self.assertEqual(global_extrinsic_cam.rotation.value.shape, (1, 1, 1, 3))
    self.assertEqual(
        global_extrinsic_cam.focal_length.value.shape, (1, 1, 3, 2)
    )
    fitting_params = param_module.FittingParameters(
        camera=global_extrinsic_cam,
    )
    self.assertEqual(fitting_params.num_views, 3)

  def test_uncanonicalized_parameter_batch_dimensions(self) -> None:
    gnm_params = param_module.GNMParameters(
        identity=parameter_container.Parameter.create(
            jnp.zeros((self.gnm_jnp.identity_dim,), dtype=jnp.float32),
            sharing=parameter_container.ParameterSharing.GLOBAL,
            semantic_rank=1,
        ),
        expression=parameter_container.Parameter.create(
            jnp.zeros((5, self.gnm_jnp.expression_dim), dtype=jnp.float32),
            sharing=parameter_container.ParameterSharing.PER_FRAME,
            semantic_rank=1,
        ),
        rotations=parameter_container.Parameter.create(
            jnp.zeros((5, self.gnm_jnp.num_joints, 3), dtype=jnp.float32),
            sharing=parameter_container.ParameterSharing.PER_FRAME,
            semantic_rank=2,
        ),
        translation=parameter_container.Parameter.create(
            jnp.zeros((5, 3), dtype=jnp.float32),
            sharing=parameter_container.ParameterSharing.PER_FRAME,
            semantic_rank=1,
        ),
    )
    self.assertEqual(gnm_params.num_people, 1)
    self.assertEqual(gnm_params.num_frames, 5)
    self.assertEqual(gnm_params.num_views, 1)

    per_view_cam = camera_module.Camera.create(
        rotation=jnp.zeros((3, 3), dtype=jnp.float32),
        position=jnp.zeros((3, 3), dtype=jnp.float32),
        focal_length=jnp.full((3, 2), 500.0, dtype=jnp.float32),
        principal_point=jnp.full((3, 2), 256.0, dtype=jnp.float32),
        image_size=jnp.tile(jnp.array([512, 512], dtype=jnp.int32), (3, 1)),
        sharing=parameter_container.ParameterSharing.PER_VIEW,
    )
    fitting_params = param_module.FittingParameters(
        gnm=gnm_params,
        camera=per_view_cam,
    )
    self.assertEqual(fitting_params.num_views, 3)

  def test_fitting_parameters_default_preserves_camera_sharing(self) -> None:
    per_view_cam = camera_module.Camera.create(
        rotation=jnp.zeros((3, 3), dtype=jnp.float32),
        position=jnp.zeros((3, 3), dtype=jnp.float32),
        focal_length=jnp.full((3, 2), 500.0, dtype=jnp.float32),
        principal_point=jnp.full((3, 2), 256.0, dtype=jnp.float32),
        image_size=jnp.tile(jnp.array([512, 512], dtype=jnp.int32), (3, 1)),
        sharing=parameter_container.ParameterSharing.PER_VIEW,
    )
    preserved = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=per_view_cam,
    )
    preserved_cam = pending.require(preserved.camera, "camera")
    self.assertEqual(
        preserved_cam.rotation.sharing,
        parameter_container.ParameterSharing.PER_VIEW,
    )
    self.assertEqual(
        preserved_cam.position.sharing,
        parameter_container.ParameterSharing.PER_VIEW,
    )

    overridden = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera_instance,
        camera_sharing=parameter_container.ParameterSharing.PER_FRAME,
    )
    overridden_cam = pending.require(overridden.camera, "camera")
    self.assertEqual(
        overridden_cam.rotation.sharing,
        parameter_container.ParameterSharing.PER_FRAME,
    )
    self.assertEqual(
        overridden_cam.position.sharing,
        parameter_container.ParameterSharing.PER_FRAME,
    )

  def test_optimize_mask_from_parameter_tree_with_non_parameter_leaves(
      self,
  ) -> None:
    tree = {
        "active": parameter_container.Parameter.create(
            jnp.ones((3,), dtype=jnp.float32), optimize=True
        ),
        "frozen": parameter_container.Parameter.create(
            jnp.ones((3,), dtype=jnp.float32), optimize=False
        ),
        "aux": jnp.array([1.0, 2.0], dtype=jnp.float32),
        "pending_field": pending.PENDING,
    }
    mask_tree = param_module.optimize_mask_from_parameter_tree(tree)
    self.assertTrue(mask_tree["active"].value)
    self.assertFalse(mask_tree["frozen"].value)
    np.testing.assert_allclose(mask_tree["aux"], np.array([1.0, 2.0]))
    self.assertIs(mask_tree["pending_field"], pending.PENDING)

  def test_gnm_and_fitting_parameters_broadcast_to(self) -> None:
    gnm_params = param_module.GNMParameters.default(
        gnm_jnp=self.gnm_jnp,
        num_people=1,
        num_frames=1,
    )
    broadcasted_2d = gnm_params.broadcast_to((2, 3))
    self.assertEqual(broadcasted_2d.batch_shape, (2, 3, 1))

    fitting_params = param_module.FittingParameters(
        gnm=gnm_params,
        camera=self.camera_instance,
    )
    broadcasted_fitting = fitting_params.broadcast_to((2, 3, 4))
    broadcasted_gnm = pending.require(broadcasted_fitting.gnm, "gnm")
    broadcasted_cam = pending.require(broadcasted_fitting.camera, "camera")
    self.assertEqual(broadcasted_gnm.batch_shape, (2, 3, 1))
    self.assertEqual(broadcasted_cam.shape, (2, 3, 4))


if __name__ == "__main__":
  absltest.main()
