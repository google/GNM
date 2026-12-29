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
import functools

from absl.testing import absltest
from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import correspondences as correspondences_module
from gnm.prediction.fitter import forward as forward_module
from gnm.prediction.fitter import landmarks as landmarks_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import test_fixtures
from gnm.shape import gnm_jax
from gnm.shape import gnm_test_utils
import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np


class ForwardTest(absltest.TestCase):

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

  def test_landmark_fitting_forward_with_collection(self) -> None:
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
    self.assertEqual(
        output.vertices.shape, (1, 2, 1, self.gnm_jnp.num_vertices, 3)
    )
    assert output.landmarks_3d is not None
    self.assertEqual(output.landmarks_3d.shape, (1, 2, 1, 10, 3))
    assert output.landmarks_2d is not None
    self.assertEqual(output.landmarks_2d.shape, (1, 2, 1, 10, 2))
    self.assertIsNone(output.vertices_2d)
    self.assertIsNone(output.neutral_vertices)
    self.assertIsNotNone(output.joint_transforms)
    assert output.joint_transforms is not None
    self.assertEqual(
        output.joint_transforms.shape,
        (1, 2, 1, self.gnm_jnp.num_joints, 4, 4),
    )

  def test_landmark_fitting_forward_without_correspondences_raises(
      self,
  ) -> None:
    parameters = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera_instance,
        num_people=1,
        num_frames=1,
    )
    collection_no_corr = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(
            points=jnp.zeros((1, 1, 1, 10, 2)),
            correspondences=None,
        ),
    )

    with self.assertRaises(ValueError):
      forward_module.landmark_fitting_forward(
          gnm_jnp=self.gnm_jnp,
          parameters=parameters,
          collection=collection_no_corr,
      )

  def test_landmark_fitting_forward_partial_satisfies_forward_fn(self) -> None:
    parameters = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera_instance,
        num_people=1,
        num_frames=2,
    )
    forward_fn: forward_module.ForwardFn = functools.partial(
        forward_module.landmark_fitting_forward, gnm_jnp=self.gnm_jnp
    )
    output = forward_fn(parameters, self.collection)
    self.assertEqual(
        output.vertices.shape, (1, 2, 1, self.gnm_jnp.num_vertices, 3)
    )
    eval_fn: Callable[..., object] = forward_module.landmark_fitting_forward
    with self.assertRaises(TypeError):
      eval_fn(parameters, self.collection, self.gnm_jnp)

  def test_landmark_fitting_forward_broadcasts_to_collection_shape(
      self,
  ) -> None:
    global_gnm = param_module.GNMParameters.default(
        gnm_jnp=self.gnm_jnp,
        num_people=1,
        num_frames=1,
        identity_sharing=parameter_container.ParameterSharing.GLOBAL,
        expression_sharing=parameter_container.ParameterSharing.GLOBAL,
        pose_sharing=parameter_container.ParameterSharing.GLOBAL,
    )
    parameters = param_module.FittingParameters(
        gnm=global_gnm,
        camera=self.camera_instance,
    )
    multi_view_collection = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(
            points=jnp.zeros((2, 3, 2, 10, 2)),
            correspondences=self.correspondences,
        ),
    )
    output = forward_module.landmark_fitting_forward(
        parameters, multi_view_collection, gnm_jnp=self.gnm_jnp
    )
    self.assertEqual(
        output.vertices.shape, (2, 3, 1, self.gnm_jnp.num_vertices, 3)
    )
    assert output.landmarks_2d is not None
    self.assertEqual(output.landmarks_2d.shape, (2, 3, 2, 10, 2))

  def test_landmark_fitting_forward_gradient(self) -> None:
    parameters = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera_instance,
        num_people=1,
        num_frames=2,
    )

    def evaluate_loss(
        params: param_module.FittingParameters,
    ) -> jt.Float[jt.Array, ""]:
      output = forward_module.landmark_fitting_forward(
          gnm_jnp=self.gnm_jnp,
          parameters=params,
          collection=self.collection,
      )
      assert output.landmarks_2d is not None
      assert output.joint_transforms is not None
      return jnp.sum(output.landmarks_2d) + jnp.sum(output.joint_transforms)

    gradients = jax.grad(evaluate_loss)(parameters)
    grad_gnm = pending.require(gradients.gnm, "gradients.gnm")
    param_gnm = pending.require(parameters.gnm, "parameters.gnm")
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

  def test_forward_output_slicing(self) -> None:
    batched_camera = camera_module.Camera.create(
        position=jnp.zeros((1, 2, 1, 3), dtype=jnp.float32),
        rotation=jnp.zeros((1, 2, 1, 3), dtype=jnp.float32),
        focal_length=500.0,
        principal_point=(256.0, 256.0),
        image_size=(512, 512),
        sharing=parameter_container.ParameterSharing.PER_FRAME,
    )
    parameters = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=batched_camera,
        num_people=1,
        num_frames=2,
        camera_sharing=parameter_container.ParameterSharing.PER_FRAME,
    )
    output = forward_module.landmark_fitting_forward(
        gnm_jnp=self.gnm_jnp,
        parameters=parameters,
        collection=self.collection,
    )
    sliced = output[0, 1, 0]
    self.assertEqual(
        sliced.vertices.shape, (1, 1, 1, self.gnm_jnp.num_vertices, 3)
    )
    assert sliced.landmarks_2d is not None
    self.assertEqual(sliced.landmarks_2d.shape, (1, 1, 1, 10, 2))
    self.assertEqual(sliced.camera.position.value.shape, (1, 1, 1, 3))

  def test_forward_output_contains_gnm_outputs(self) -> None:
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

    self.assertIsNotNone(output.gnm_output)
    self.assertIsNone(output.neutral_vertices)
    self.assertEqual(
        output.just_expression_vertices.shape,
        (1, 2, 1, self.gnm_jnp.num_vertices, 3),
    )
    self.assertEqual(
        output.gnm_output.joints.shape,
        output.gnm_output.joint_transforms[..., :3, 3].shape,
    )

  def test_gnm_forward_output_joints_property(self) -> None:
    sample_vertices = jnp.zeros((1, 1, 1, 10, 3))
    joint_transforms = jnp.zeros((1, 1, 1, 4, 4, 4))
    translation = jnp.array([1.0, 2.0, 3.0])
    joint_transforms = joint_transforms.at[..., :3, 3].set(translation)

    gnm_out = forward_module.GNMForwardOutput(
        vertices=sample_vertices,
        joint_transforms=joint_transforms,
        neutral_vertices=sample_vertices,
        just_expression_vertices=sample_vertices,
    )
    np.testing.assert_allclose(
        gnm_out.joints,
        jnp.broadcast_to(translation, (1, 1, 1, 4, 3)),
    )

  def test_subset_forward_matches_full_mesh_values_and_gradients(self) -> None:
    parameters = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera_instance,
        num_people=1,
        num_frames=2,
    )
    gnm_params = pending.require(parameters.gnm, "parameters.gnm")
    rng = np.random.RandomState(0)
    parameters = parameters.replace(
        gnm=gnm_params.replace(
            identity=gnm_params.identity.replace(
                value=jnp.asarray(
                    rng.randn(*gnm_params.identity.value.shape) * 0.2,
                    dtype=jnp.float32,
                )
            ),
            expression=gnm_params.expression.replace(
                value=jnp.asarray(
                    rng.randn(*gnm_params.expression.value.shape) * 0.2,
                    dtype=jnp.float32,
                )
            ),
            rotations=gnm_params.rotations.replace(
                value=jnp.asarray(
                    rng.randn(*gnm_params.rotations.value.shape) * 0.1,
                    dtype=jnp.float32,
                )
            ),
            translation=gnm_params.translation.replace(
                value=jnp.asarray(
                    rng.randn(*gnm_params.translation.value.shape) * 0.02,
                    dtype=jnp.float32,
                )
            ),
        )
    )
    lm_indices = np.array([5, 17, 42, 100, 250, 500, 1200, 3000], np.int32)
    extra_indices = np.array([1, 200, 3000, 4096], np.int32)
    keep = np.unique(np.concatenate([lm_indices, extra_indices]))
    corr = correspondences_module.LandmarkCorrespondences.create(
        indices=lm_indices
    )
    col = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(
            points=jnp.zeros((1, 2, 1, len(lm_indices), 2)),
            correspondences=corr,
        ),
    )

    orig_num_vertices = self.gnm_jnp.num_vertices
    subset_forward = forward_module.make_landmark_fitting_forward(
        gnm_jnp=self.gnm_jnp,
        active_vertex_indices=keep,
    )
    self.assertEqual(self.gnm_jnp.num_vertices, orig_num_vertices)

    full_out = forward_module.landmark_fitting_forward(
        parameters, col, gnm_jnp=self.gnm_jnp
    )
    sub_out = subset_forward(parameters, col)

    self.assertEqual(sub_out.vertices.shape, full_out.vertices.shape)
    np.testing.assert_allclose(
        sub_out.vertices[..., keep, :],
        full_out.vertices[..., keep, :],
        rtol=1e-5,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        sub_out.just_expression_vertices[..., keep, :],
        full_out.just_expression_vertices[..., keep, :],
        rtol=1e-5,
        atol=1e-6,
    )
    unreferenced = np.setdiff1d(np.arange(orig_num_vertices), keep)
    np.testing.assert_array_equal(
        np.asarray(sub_out.vertices[..., unreferenced, :]),
        0.0,
    )
    assert full_out.landmarks_2d is not None
    assert sub_out.landmarks_2d is not None
    assert full_out.landmarks_3d is not None
    assert sub_out.landmarks_3d is not None
    np.testing.assert_allclose(
        sub_out.landmarks_3d, full_out.landmarks_3d, rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        sub_out.landmarks_2d, full_out.landmarks_2d, rtol=1e-4, atol=1e-4
    )
    np.testing.assert_allclose(
        sub_out.joint_transforms,
        full_out.joint_transforms,
        rtol=1e-5,
        atol=1e-6,
    )

    def make_loss(fwd_fn: forward_module.ForwardFn):
      def loss(p: param_module.FittingParameters) -> jt.Float[jt.Array, ""]:
        out = fwd_fn(p, col)
        assert out.landmarks_2d is not None
        return jnp.sum(jnp.square(out.landmarks_2d)) + jnp.sum(
            jnp.square(out.vertices[..., extra_indices, :])
        )

      return loss

    full_grad = jax.grad(
        make_loss(
            functools.partial(
                forward_module.landmark_fitting_forward, gnm_jnp=self.gnm_jnp
            )
        )
    )(parameters)
    sub_grad = jax.grad(make_loss(subset_forward))(parameters)
    fg = pending.require(full_grad.gnm, "full_grad.gnm")
    sg = pending.require(sub_grad.gnm, "sub_grad.gnm")
    for name in ("identity", "expression", "rotations", "translation"):
      np.testing.assert_allclose(
          np.asarray(getattr(sg, name).value),
          np.asarray(getattr(fg, name).value),
          rtol=1e-4,
          atol=1e-4,
      )

  def test_subset_forward_validates_indices(self) -> None:
    num_vertices = self.gnm_jnp.num_vertices
    for bad_indices in (
        np.array([[0, 1]], dtype=np.int32),
        np.array([], dtype=np.int32),
        np.array([0.0, 1.0], dtype=np.float32),
        np.array([-1, 0], dtype=np.int32),
        np.array([0, num_vertices], dtype=np.int32),
    ):
      with self.assertRaises(ValueError):
        forward_module.make_landmark_fitting_forward(
            gnm_jnp=self.gnm_jnp,
            active_vertex_indices=bad_indices,
        )

  def test_subset_forward_full_index_range_matches_full_mesh(self) -> None:
    parameters = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera_instance,
        num_people=1,
        num_frames=1,
    )
    all_indices = np.arange(self.gnm_jnp.num_vertices, dtype=np.int32)
    full_out = forward_module.landmark_fitting_forward(
        parameters, self.collection, gnm_jnp=self.gnm_jnp
    )
    sub_forward = forward_module.make_landmark_fitting_forward(
        gnm_jnp=self.gnm_jnp,
        active_vertex_indices=all_indices,
    )
    sub_out = sub_forward(parameters, self.collection)
    np.testing.assert_array_equal(
        np.asarray(sub_out.vertices), np.asarray(full_out.vertices)
    )


if __name__ == "__main__":
  absltest.main()
