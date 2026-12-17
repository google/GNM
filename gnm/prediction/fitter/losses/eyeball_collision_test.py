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
from gnm.prediction import gnm_loader
from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import correspondences as correspondences_module
from gnm.prediction.fitter import forward as forward_module
from gnm.prediction.fitter import landmarks as landmarks_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import reduce as reduce_module
from gnm.prediction.fitter.losses import eyeball_collision
from gnm.shape import gnm_jax
from gnm.shape import gnm_numpy
from gnm.shape import gnm_test_utils
from gnm.shape import gnm_testing_factory_mixins
import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np

_TESTED_GNM_SHAPE_VERSION = gnm_numpy.GNMMajorVersion.V3


class PlaceholderGNM(
    gnm_numpy.GNM,
    gnm_testing_factory_mixins.GNMTestingFactoryMethodsMixin,
):
  pass


class EyeballSurfaceDistanceDataTest(parameterized.TestCase):

  def test_create_left_and_right(self):
    data_left = eyeball_collision.EyeballSurfaceDistanceData.create(
        eye_name="left",
        collision_kind=eyeball_collision.CollisionKind.CONTACT,
        check_indices=[10, 20, 30],
    )
    self.assertEqual(
        data_left.collision_kind, eyeball_collision.CollisionKind.CONTACT
    )
    self.assertEqual(data_left.sclera_side_indices.shape, (2,))
    np.testing.assert_array_equal(
        data_left.sclera_side_indices,
        eyeball_collision.SCLERA_SIDE_INDICES["left"],
    )
    self.assertEqual(
        int(data_left.corneal_apex_index),
        eyeball_collision.CORNEAL_APEX_INDEX["left"],
    )
    self.assertEqual(
        int(data_left.limbus_point_index),
        eyeball_collision.LIMBUS_POINT_INDEX["left"],
    )
    self.assertEqual(data_left.check_indices.shape, (3,))
    self.assertAlmostEqual(
        float(data_left.offset),
        eyeball_collision.DEFAULT_OFFSET[
            eyeball_collision.CollisionKind.CONTACT
        ],
        places=6,
    )

    data_right = eyeball_collision.EyeballSurfaceDistanceData.create(
        eye_name="right",
        collision_kind=eyeball_collision.CollisionKind.INTERSECTION,
        check_indices=[40, 50],
        offset=0.005,
    )
    self.assertEqual(
        data_right.collision_kind,
        eyeball_collision.CollisionKind.INTERSECTION,
    )
    np.testing.assert_array_equal(
        data_right.sclera_side_indices,
        eyeball_collision.SCLERA_SIDE_INDICES["right"],
    )
    self.assertEqual(
        int(data_right.corneal_apex_index),
        eyeball_collision.CORNEAL_APEX_INDEX["right"],
    )
    self.assertEqual(
        int(data_right.limbus_point_index),
        eyeball_collision.LIMBUS_POINT_INDEX["right"],
    )
    self.assertAlmostEqual(float(data_right.offset), 0.005, places=6)

  def test_create_invalid_eye_name(self):
    with self.assertRaisesRegex(ValueError, "Invalid eye_name: 'middle'"):
      eyeball_collision.EyeballSurfaceDistanceData.create(
          eye_name="middle",
          collision_kind=eyeball_collision.CollisionKind.CONTACT,
          check_indices=[1, 2],
      )

  def test_post_init_validation(self):
    with self.assertRaisesRegex(
        ValueError, "sclera_side_indices must have dtype jnp.int32"
    ):
      eyeball_collision.EyeballSurfaceDistanceData(
          sclera_side_indices=jnp.array([1.0, 2.0], dtype=jnp.float32),
          corneal_apex_index=jnp.array(3, dtype=jnp.int32),
          limbus_point_index=jnp.array(4, dtype=jnp.int32),
          check_indices=jnp.array([5], dtype=jnp.int32),
          collision_kind=eyeball_collision.CollisionKind.CONTACT,
          offset=jnp.array(0.0, dtype=jnp.float32),
      )

    with self.assertRaisesRegex(
        ValueError, "sclera_side_indices must have shape"
    ):
      eyeball_collision.EyeballSurfaceDistanceData(
          sclera_side_indices=jnp.array([1, 2, 3], dtype=jnp.int32),
          corneal_apex_index=jnp.array(3, dtype=jnp.int32),
          limbus_point_index=jnp.array(4, dtype=jnp.int32),
          check_indices=jnp.array([5], dtype=jnp.int32),
          collision_kind=eyeball_collision.CollisionKind.CONTACT,
          offset=jnp.array(0.0, dtype=jnp.float32),
      )

    with self.assertRaisesRegex(ValueError, "check_indices must be 1D"):
      eyeball_collision.EyeballSurfaceDistanceData(
          sclera_side_indices=jnp.array([1, 2], dtype=jnp.int32),
          corneal_apex_index=jnp.array(3, dtype=jnp.int32),
          limbus_point_index=jnp.array(4, dtype=jnp.int32),
          check_indices=jnp.zeros((2, 2), dtype=jnp.int32),
          collision_kind=eyeball_collision.CollisionKind.CONTACT,
          offset=jnp.array(0.0, dtype=jnp.float32),
      )


class EyeballSurfaceDistanceErrorsTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    # 0, 1: sclera sides at [-1, 0, 0] and [1, 0, 0] (center [0, 0, 0], r=1.0)
    # 2: corneal apex at [0, 0, 1.2] (cornea_vector = [0, 0, 1.2], bulge = 0.2)
    # 3: limbus point at [0, 0.6, 0.8] (limbus_vector = [0, 0.6, 0.8])
    # Check vertices:
    # 4: inside eyeball sphere at [0, -0.5, 0] (distance 0.5 < 1.0)
    # 5: on eyeball sphere at [0, -1.0, 0] (distance 1.0 == 1.0)
    # 6: outside eyeball sphere at [0, -1.5, 0] (distance 1.5 > 1.0)
    self.vertices = jnp.array(
        [
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.2],
            [0.0, 0.6, 0.8],
            [0.0, -0.5, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, -1.5, 0.0],
        ],
        dtype=jnp.float32,
    )

  def test_empty_eyeball_surface_data_raises(self):
    with self.assertRaisesRegex(
        ValueError, "eyeball_surface_data must not be empty"
    ):
      eyeball_collision.eyeball_surface_distance_errors(
          self.vertices,
          (),
      )

  @parameterized.named_parameters(
      ("contact", eyeball_collision.CollisionKind.CONTACT),
      ("intersection", eyeball_collision.CollisionKind.INTERSECTION),
      ("thickness", eyeball_collision.CollisionKind.THICKNESS),
  )
  def test_collision_kinds_evaluation(self, collision_kind):
    data = eyeball_collision.EyeballSurfaceDistanceData(
        sclera_side_indices=jnp.array([0, 1], dtype=jnp.int32),
        corneal_apex_index=jnp.array(2, dtype=jnp.int32),
        limbus_point_index=jnp.array(3, dtype=jnp.int32),
        check_indices=jnp.array([4, 5, 6], dtype=jnp.int32),
        collision_kind=collision_kind,
        offset=jnp.array(0.0, dtype=jnp.float32),
    )
    errors = eyeball_collision.eyeball_surface_distance_errors(
        self.vertices, (data,)
    )
    self.assertEqual(errors.shape, (3,))
    if collision_kind == eyeball_collision.CollisionKind.CONTACT:
      np.testing.assert_allclose(errors, [0.25, 0.0, 0.25], atol=1e-5)
    elif collision_kind == eyeball_collision.CollisionKind.INTERSECTION:
      np.testing.assert_allclose(errors, [0.25, 0.0, 0.0], atol=1e-5)
    elif collision_kind == eyeball_collision.CollisionKind.THICKNESS:
      np.testing.assert_allclose(errors, [0.0, 0.0, 0.25], atol=1e-5)

  def test_masked_loss(self):
    data = eyeball_collision.EyeballSurfaceDistanceData(
        sclera_side_indices=jnp.array([0, 1], dtype=jnp.int32),
        corneal_apex_index=jnp.array(2, dtype=jnp.int32),
        limbus_point_index=jnp.array(3, dtype=jnp.int32),
        check_indices=jnp.array([4, 5, 6], dtype=jnp.int32),
        collision_kind=eyeball_collision.CollisionKind.CONTACT,
        offset=jnp.array(0.0, dtype=jnp.float32),
    )
    # Batch shape (P=2, F=2, U=1)
    batch_vertices = jnp.broadcast_to(
        self.vertices, (2, 2, 1) + self.vertices.shape
    )
    mask = jnp.array([[[True], [False]], [[True], [True]]], dtype=jnp.bool_)
    loss_val = eyeball_collision.eyeball_surface_distance_loss(
        batch_vertices, (data,), mask=mask
    )
    self.assertTrue(jnp.isfinite(loss_val))
    np.testing.assert_allclose(loss_val, 0.5 / 3.0, atol=1e-5)

  def test_reduction_modes(self):
    data = eyeball_collision.EyeballSurfaceDistanceData(
        sclera_side_indices=jnp.array([0, 1], dtype=jnp.int32),
        corneal_apex_index=jnp.array(2, dtype=jnp.int32),
        limbus_point_index=jnp.array(3, dtype=jnp.int32),
        check_indices=jnp.array([4, 5, 6], dtype=jnp.int32),
        collision_kind=eyeball_collision.CollisionKind.CONTACT,
        offset=jnp.array(0.0, dtype=jnp.float32),
    )
    # Unreduced errors are [0.25, 0.0, 0.25], sum = 0.5, mean = 0.5/3
    loss_mean = eyeball_collision.eyeball_surface_distance_loss(
        self.vertices, (data,), reduction=reduce_module.Reduction.MEAN
    )
    loss_sum = eyeball_collision.eyeball_surface_distance_loss(
        self.vertices, (data,), reduction=reduce_module.Reduction.SUM
    )
    loss_none = eyeball_collision.eyeball_surface_distance_loss(
        self.vertices, (data,), reduction=reduce_module.Reduction.NONE
    )
    self.assertAlmostEqual(float(loss_mean), 0.5 / 3.0, places=5)
    self.assertAlmostEqual(float(loss_sum), 0.5, places=5)
    self.assertEqual(loss_none.shape, (3,))
    np.testing.assert_allclose(loss_none, [0.25, 0.0, 0.25], atol=1e-5)

    # Test reduction with mask.
    batch_vertices = self.vertices[jnp.newaxis, ...]
    mask = jnp.array([True], dtype=jnp.bool_)
    masked_sum = eyeball_collision.eyeball_surface_distance_loss(
        batch_vertices,
        (data,),
        mask=mask,
        reduction=reduce_module.Reduction.SUM,
    )
    self.assertAlmostEqual(float(masked_sum), 0.5, places=5)

  def test_degenerate_zero_vertices_and_gradients(self):
    zero_vertices = jnp.zeros((7, 3), dtype=jnp.float32)
    data = eyeball_collision.EyeballSurfaceDistanceData(
        sclera_side_indices=jnp.array([0, 1], dtype=jnp.int32),
        corneal_apex_index=jnp.array(2, dtype=jnp.int32),
        limbus_point_index=jnp.array(3, dtype=jnp.int32),
        check_indices=jnp.array([4, 5, 6], dtype=jnp.int32),
        collision_kind=eyeball_collision.CollisionKind.CONTACT,
        offset=jnp.array(0.0, dtype=jnp.float32),
    )
    loss_fn = lambda verts: eyeball_collision.eyeball_surface_distance_loss(
        verts, (data,)
    )
    loss_val = loss_fn(zero_vertices)
    self.assertTrue(jnp.isfinite(loss_val))

    grad_fn = jax.grad(loss_fn)
    grads = grad_fn(zero_vertices)
    self.assertTrue(jnp.all(jnp.isfinite(grads)))


class EyeballCollisionLossIntegrationTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.gnm_np = gnm_test_utils.load_gnm(gnm_numpy.GNM, "v3", "head")
    gnm_loader.register_fitter_vertex_groups(self.gnm_np)
    self.gnm_jnp = gnm_test_utils.load_gnm(gnm_jax.GNM, "v3", "head")

  @parameterized.named_parameters(
      ("contact", eyeball_collision.CollisionKind.CONTACT),
      ("intersection", eyeball_collision.CollisionKind.INTERSECTION),
      ("thickness", eyeball_collision.CollisionKind.THICKNESS),
  )
  def test_make_eyeball_data_and_loss_from_gnm(self, collision_kind):
    surface_data = eyeball_collision.make_eyeball_data(
        self.gnm_np, collision_kind=collision_kind
    )
    self.assertLen(surface_data, 2)
    for data in surface_data:
      self.assertEqual(data.collision_kind, collision_kind)
      self.assertNotEmpty(data.check_indices)

    loss_term = eyeball_collision.EyeballCollisionLoss.from_gnm(
        self.gnm_np,
        collision_kind=collision_kind,
        weight=2.0,
    )
    self.assertLen(loss_term.eyeball_surface_data, 2)
    self.assertEqual(loss_term.weight, 2.0)

    num_vertices = self.gnm_np.num_vertices
    fake_vertices = jnp.zeros((1, 1, 1, num_vertices, 3), dtype=jnp.float32)
    collection = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(
            points=jnp.zeros((1, 1, 1, 5, 2), dtype=jnp.float32),
        ),
        mask=jnp.ones((1, 1, 1), dtype=jnp.bool_),
    )
    evaluated_loss = loss_term(vertices=fake_vertices, mask=collection.mask)
    self.assertEqual(evaluated_loss.shape, ())
    self.assertTrue(jnp.isfinite(evaluated_loss))

  def test_eyeball_collision_loss_reduction_with_context(self):
    loss_term_sum = eyeball_collision.EyeballCollisionLoss.from_gnm(
        self.gnm_np,
        collision_kind=eyeball_collision.CollisionKind.CONTACT,
        weight=1.0,
        reduction=reduce_module.Reduction.SUM,
    )
    loss_term_mean = eyeball_collision.EyeballCollisionLoss.from_gnm(
        self.gnm_np,
        collision_kind=eyeball_collision.CollisionKind.CONTACT,
        weight=1.0,
        reduction=reduce_module.Reduction.MEAN,
    )
    num_vertices = self.gnm_np.num_vertices
    fake_vertices = jnp.zeros((1, 1, 1, num_vertices, 3), dtype=jnp.float32)
    mask = jnp.ones((1, 1, 1), dtype=jnp.bool_)
    sum_val = loss_term_sum(vertices=fake_vertices, mask=mask)
    mean_val = loss_term_mean(vertices=fake_vertices, mask=mask)
    self.assertTrue(jnp.isfinite(sum_val))
    self.assertTrue(jnp.isfinite(mean_val))
    self.assertGreater(float(sum_val), float(mean_val))

  def test_make_eyeball_data_v3_head_counts_and_markers(self) -> None:
    gnm_np = gnm_test_utils.load_gnm(gnm_numpy.GNM, "v3", "head")
    gnm_loader.register_fitter_vertex_groups(gnm_np)
    expected_counts = {
        eyeball_collision.CollisionKind.CONTACT: 40,
        eyeball_collision.CollisionKind.INTERSECTION: 346,
        eyeball_collision.CollisionKind.THICKNESS: 31,
    }
    for kind, expected_count in expected_counts.items():
      surface_data = eyeball_collision.make_eyeball_data(gnm_np, kind)
      self.assertLen(surface_data, 2)
      for side, data in zip(("left", "right"), surface_data, strict=True):
        self.assertEqual(data.check_indices.shape, (expected_count,))
        self.assertEqual(
            tuple(data.sclera_side_indices.tolist()),
            eyeball_collision.SCLERA_SIDE_INDICES[side],
        )

  def test_neutral_v3_head_loss_near_zero(self) -> None:
    gnm_np = gnm_test_utils.load_gnm(gnm_numpy.GNM, "v3", "head")
    gnm_loader.register_fitter_vertex_groups(gnm_np)
    gnm_jnp = gnm_test_utils.load_gnm(gnm_jax.GNM, "v3", "head")
    camera = camera_module.Camera.create(image_size=(512, 512))
    params = param_module.FittingParameters.default(
        gnm_jnp=gnm_jnp,
        camera=camera,
        num_people=1,
        num_frames=1,
    )
    correspondences = correspondences_module.LandmarkCorrespondences.create(
        indices=jnp.arange(5, dtype=jnp.int32)
    )
    collection = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(
            points=jnp.zeros((1, 1, 1, 5, 2), dtype=jnp.float32),
            correspondences=correspondences,
        ),
        mask=jnp.ones((1, 1, 1), dtype=jnp.bool_),
    )
    forward_output = forward_module.landmark_fitting_forward(
        gnm_jnp=gnm_jnp,
        parameters=params,
        collection=collection,
    )
    contact_loss = eyeball_collision.EyeballCollisionLoss.from_gnm(
        gnm_np,
        collision_kind=eyeball_collision.CollisionKind.CONTACT,
        weight=1e5,
        name="eyeball_contact",
    )
    intersection_loss = eyeball_collision.EyeballCollisionLoss.from_gnm(
        gnm_np,
        collision_kind=eyeball_collision.CollisionKind.INTERSECTION,
        weight=1e5,
        name="eyeball_intersection",
    )
    self.assertLess(
        float(
            contact_loss(vertices=forward_output.vertices, mask=collection.mask)
        ),
        2e-3,
    )
    self.assertLess(
        float(
            intersection_loss(
                vertices=forward_output.vertices, mask=collection.mask
            )
        ),
        1e-4,
    )

  def test_make_eyeball_data_rejects_inner_shell_and_cross_eye_markers(
      self,
  ) -> None:
    # Inner-shell sclera indices (12470, 12497) lie outside eye_exteriors.
    with self.assertRaisesRegex(ValueError, "outside outer-shell group"):
      eyeball_collision.make_eyeball_data(
          self.gnm_np,
          eyeball_collision.CollisionKind.CONTACT,
          sclera_side_indices={
              "left": (12470, 12497),
              "right": eyeball_collision.SCLERA_SIDE_INDICES["right"],
          },
      )

    # Corneal apex index in sclera_side_indices lies outside sclera_exteriors.
    with self.assertRaisesRegex(ValueError, "sclera_exteriors"):
      eyeball_collision.make_eyeball_data(
          self.gnm_np,
          eyeball_collision.CollisionKind.CONTACT,
          sclera_side_indices={
              "left": (
                  eyeball_collision.CORNEAL_APEX_INDEX["left"],
                  eyeball_collision.SCLERA_SIDE_INDICES["left"][1],
              ),
              "right": eyeball_collision.SCLERA_SIDE_INDICES["right"],
          },
      )

    # Sclera pole index as limbus_point_index lies outside corneas.
    with self.assertRaisesRegex(ValueError, "corneas"):
      eyeball_collision.make_eyeball_data(
          self.gnm_np,
          eyeball_collision.CollisionKind.CONTACT,
          limbus_point_index={
              "left": eyeball_collision.SCLERA_SIDE_INDICES["left"][0],
              "right": eyeball_collision.LIMBUS_POINT_INDEX["right"],
          },
      )

    # Right-eye marker passed for left eye lies outside left_eye.
    with self.assertRaisesRegex(ValueError, "left_eye"):
      eyeball_collision.make_eyeball_data(
          self.gnm_np,
          eyeball_collision.CollisionKind.CONTACT,
          sclera_side_indices={
              "left": eyeball_collision.SCLERA_SIDE_INDICES["right"],
              "right": eyeball_collision.SCLERA_SIDE_INDICES["right"],
          },
      )

  def test_eyeball_surface_distance_loss_se3_gradient_invariance(
      self,
  ) -> None:
    vertices = jnp.array(
        [
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.2],
            [0.0, 0.6, 0.8],
            [0.0, -0.5, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, -1.5, 0.0],
        ],
        dtype=jnp.float32,
    )
    data = eyeball_collision.EyeballSurfaceDistanceData(
        sclera_side_indices=jnp.array([0, 1], dtype=jnp.int32),
        corneal_apex_index=jnp.array(2, dtype=jnp.int32),
        limbus_point_index=jnp.array(3, dtype=jnp.int32),
        check_indices=jnp.array([4, 5, 6], dtype=jnp.int32),
        collision_kind=eyeball_collision.CollisionKind.CONTACT,
        offset=jnp.array(0.0, dtype=jnp.float32),
    )

    grad_points = jax.grad(
        lambda points: eyeball_collision.eyeball_surface_distance_loss(
            points, (data,)
        )
    )(vertices)
    self.assertTrue(jnp.all(jnp.isfinite(grad_points)))
    self.assertTrue(np.any(np.abs(grad_points[:4]) > 0.0))
    self.assertTrue(np.any(np.abs(grad_points[4:]) > 0.0))
    np.testing.assert_allclose(
        jnp.sum(grad_points, axis=0),
        jnp.zeros((3,), dtype=jnp.float32),
        atol=1e-5,
    )

    camera = camera_module.Camera.create(image_size=(512, 512))
    parameters = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=camera,
        num_people=1,
        num_frames=1,
    )
    gnm_parameters = pending.require(
        parameters.gnm, "gnm", param_module.GNMParameters
    )
    rotations_parameter = pending.require(
        gnm_parameters.rotations, "rotations", parameter_container.Parameter
    )
    translation_parameter = pending.require(
        gnm_parameters.translation, "translation", parameter_container.Parameter
    )
    expression_parameter = pending.require(
        gnm_parameters.expression, "expression", parameter_container.Parameter
    )
    initial_rotations = rotations_parameter.value.at[..., 0, :].set(
        jnp.array([0.2, -0.3, 0.1], dtype=jnp.float32)
    )
    initial_translation = translation_parameter.value
    initial_expression = jnp.full_like(expression_parameter.value, 0.5)

    correspondences = correspondences_module.LandmarkCorrespondences.create(
        indices=jnp.arange(5, dtype=jnp.int32)
    )
    collection = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(
            points=jnp.zeros((1, 1, 1, 5, 2), dtype=jnp.float32),
            correspondences=correspondences,
        ),
        mask=jnp.ones((1, 1, 1), dtype=jnp.bool_),
    )
    contact_loss = eyeball_collision.EyeballCollisionLoss.from_gnm(
        self.gnm_np,
        collision_kind=eyeball_collision.CollisionKind.CONTACT,
        weight=1e5,
    )

    def loss_fn(
        rotations: jt.Float[jt.Array, "... J R"],
        translation: jt.Float[jt.Array, "... 3"],
        expression: jt.Float[jt.Array, "... E"],
    ) -> jt.Float[jt.Array, ""]:
      updated_gnm = gnm_parameters.replace(
          rotations=rotations_parameter.replace(value=rotations),
          translation=translation_parameter.replace(value=translation),
          expression=expression_parameter.replace(value=expression),
      )
      updated_parameters = parameters.replace(gnm=updated_gnm)
      forward_output = forward_module.landmark_fitting_forward(
          gnm_jnp=self.gnm_jnp,
          parameters=updated_parameters,
          collection=collection,
      )
      return contact_loss(
          vertices=forward_output.vertices, mask=collection.mask
      )

    loss_value = loss_fn(
        initial_rotations, initial_translation, initial_expression
    )
    self.assertTrue(jnp.isfinite(loss_value))
    self.assertGreater(float(loss_value), 0.0)

    grad_rotations, grad_translation, grad_expression = jax.grad(
        loss_fn, argnums=(0, 1, 2)
    )(initial_rotations, initial_translation, initial_expression)
    np.testing.assert_allclose(grad_translation, 0.0, atol=1e-4)
    np.testing.assert_allclose(grad_rotations[..., 0, :], 0.0, atol=1e-4)
    self.assertTrue(jnp.all(jnp.isfinite(grad_expression)))
    self.assertTrue(np.any(np.abs(grad_expression) > 0.0))

  def test_unsupported_topology_raises_value_error(self) -> None:
    placeholder_gnm = PlaceholderGNM.from_placeholder(
        major_version=_TESTED_GNM_SHAPE_VERSION,
    )
    with self.assertRaisesRegex(ValueError, "gnm_loader"):
      eyeball_collision.make_eyeball_data(
          placeholder_gnm, eyeball_collision.CollisionKind.CONTACT
      )
    with self.assertRaisesRegex(ValueError, "gnm_loader"):
      eyeball_collision.make_eyeball_data(
          placeholder_gnm, eyeball_collision.CollisionKind.THICKNESS
      )

  def test_make_eyeball_data_unregistered_v3_head_raises_value_error(
      self,
  ) -> None:
    unregistered_gnm = gnm_test_utils.load_gnm(gnm_numpy.GNM, "v3", "head")
    with self.assertRaisesRegex(ValueError, "gnm_loader"):
      eyeball_collision.make_eyeball_data(
          unregistered_gnm, eyeball_collision.CollisionKind.CONTACT
      )


if __name__ == "__main__":
  absltest.main()
