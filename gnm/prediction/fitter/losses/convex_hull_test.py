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

import json
import subprocess
import sys
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import correspondences as correspondences_module
from gnm.prediction.fitter import landmarks as landmarks_module
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import reduce as reduce_module
from gnm.prediction.fitter.losses import convex_hull
from gnm.shape import gnm_numpy
from gnm.shape import gnm_test_utils
import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np


class ConvexHullTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('line', np.array([[0., 0., 0.], [1., 0., 0.],
                         [2., 0., 0.], [3., 0., 0.]]), 3, [0, 3, 1]),
      ('cube', np.array(list(np.ndindex(2, 2, 2))), 4, [0, 7, 1, 2]),
      ('large_tied_cube', np.tile(list(np.ndindex(2, 2, 2)), (129, 1)),
       4, [0, 7, 1, 2]),
      ('large_coincident', np.zeros((1025, 3)), 4, [0, 0, 0, 0]),
      ('all_points', np.eye(3), 3, [0, 1, 2]),
      ('one_point', np.zeros((1025, 3)), 1, [0]),
  )
  def test_furthest_point_sample_preserves_greedy_tie_order(
      self, points, count, expected
  ):
    selected = convex_hull._furthest_point_sample(points, count)
    self.assertEqual(selected.dtype, np.int32)
    np.testing.assert_array_equal(selected, expected)

  def test_furthest_point_sample_bounds_distance_allocations(self):
    points = np.random.default_rng(0).normal(size=(2048, 3)).astype(np.float32)
    with mock.patch.object(
        convex_hull.spatial.distance, 'cdist',
        wraps=convex_hull.spatial.distance.cdist,
    ) as observed_cdist:
      selected = convex_hull._furthest_point_sample(points, 400)
    self.assertEqual(selected.shape, (400,))
    self.assertTrue(np.all((selected >= 0) & (selected < len(points))))
    # Observe real SciPy calls: a full 2048x2048 float64 matrix is 32 MiB.
    for call in observed_cdist.call_args_list:
      rows, columns = len(call.args[0]), len(call.args[1])
      self.assertLessEqual(rows * columns * 8, 8 * 1024**2)

  def test_furthest_point_sample_peak_memory_in_fresh_process(self):
    script = """
import json
import tracemalloc
import numpy as np
from gnm.prediction.fitter.losses import convex_hull
points = np.random.default_rng(0).normal(size=(2048, 3)).astype(np.float32)
tracemalloc.start()
selected = convex_hull._furthest_point_sample(points, 400)
peak = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
print(json.dumps({'peak': peak, 'count': len(selected)}))
"""
    completed = subprocess.run(
        [sys.executable, '-c', script], check=True, capture_output=True,
        text=True, timeout=30,
    )
    result = json.loads(completed.stdout)
    self.assertEqual(result['count'], 400)
    self.assertLess(result['peak'], 8 * 1024**2)

  def setUp(self) -> None:
    super().setUp()
    # Define a unit cube centered at origin [-1, 1]^3.
    self.cube_vertices = jnp.array(
        [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ],
        dtype=jnp.float32,
    )
    group_indices = np.arange(8, dtype=np.int32)
    self.hull_triangles = jnp.asarray(
        convex_hull._compute_outward_convex_hull_triangles(
            np.asarray(self.cube_vertices), group_indices
        ),
        dtype=jnp.int32,
    )
    self.hull_vertex_indices = jnp.asarray(
        np.unique(np.asarray(self.hull_triangles)), dtype=jnp.int32
    )

  def test_convex_hull_signed_distance_centroid_inside(self) -> None:
    query_inside = jnp.array([[0.0, 0.0, 0.0]], dtype=jnp.float32)
    signed_distance = convex_hull.convex_hull_signed_distance(
        self.cube_vertices,
        self.hull_triangles,
        query_inside,
        self.hull_vertex_indices,
    )
    self.assertEqual(signed_distance.shape, (1,))
    self.assertLess(float(signed_distance[0]), 0.0)
    self.assertAlmostEqual(float(signed_distance[0]), -1.0, places=5)

  def test_convex_hull_signed_distance_outside(self) -> None:
    query_outside = jnp.array([[2.0, 0.0, 0.0]], dtype=jnp.float32)
    signed_distance = convex_hull.convex_hull_signed_distance(
        self.cube_vertices,
        self.hull_triangles,
        query_outside,
        self.hull_vertex_indices,
    )
    self.assertEqual(signed_distance.shape, (1,))
    self.assertGreater(float(signed_distance[0]), 0.0)
    self.assertAlmostEqual(float(signed_distance[0]), 1.0, places=5)

  def test_convex_hull_signed_distance_on_face(self) -> None:
    query_on_face = jnp.array([[1.0, 0.0, 0.0]], dtype=jnp.float32)
    signed_distance = convex_hull.convex_hull_signed_distance(
        self.cube_vertices,
        self.hull_triangles,
        query_on_face,
        self.hull_vertex_indices,
    )
    self.assertEqual(signed_distance.shape, (1,))
    self.assertAlmostEqual(float(signed_distance[0]), 0.0, places=5)

  def test_convex_hull_intersection_loss_outside_padding(self) -> None:
    # 8 cube vertices plus 1 query point at index 8 outside padding.
    vertices = jnp.concatenate(
        [
            self.cube_vertices,
            jnp.array([[1.5, 0.0, 0.0]], dtype=jnp.float32),
        ],
        axis=0,
    )
    correspondences = correspondences_module.LandmarkCorrespondences.create(
        indices=jnp.array([[8]], dtype=jnp.int32),
        weights=jnp.ones((1, 1), dtype=jnp.float32),
    )
    test_spec = convex_hull.ConvexHullTest(
        hull_triangles=self.hull_triangles,
        hull_vertex_indices=self.hull_vertex_indices,
        correspondences=correspondences,
        padding=0.1,
    )
    loss_value = convex_hull.convex_hull_intersection_loss(
        vertices, [test_spec]
    )
    self.assertAlmostEqual(float(loss_value), 0.0, places=6)

  def test_convex_hull_intersection_loss_penetrating_and_gradients(
      self,
  ) -> None:
    query_x = 0.9
    padding = 0.1
    expected_loss = (query_x - 1.0 - padding) ** 2

    initial_vertices = jnp.concatenate(
        [
            self.cube_vertices,
            jnp.array([[query_x, 0.0, 0.0]], dtype=jnp.float32),
        ],
        axis=0,
    )
    correspondences = correspondences_module.LandmarkCorrespondences.create(
        indices=jnp.array([[8]], dtype=jnp.int32),
        weights=jnp.ones((1, 1), dtype=jnp.float32),
    )
    test_spec = convex_hull.ConvexHullTest(
        hull_triangles=self.hull_triangles,
        hull_vertex_indices=self.hull_vertex_indices,
        correspondences=correspondences,
        padding=padding,
    )
    loss_value = convex_hull.convex_hull_intersection_loss(
        initial_vertices, [test_spec]
    )
    self.assertAlmostEqual(float(loss_value), expected_loss, places=5)
    self.assertGreater(float(loss_value), 0.0)

    def compute_loss(
        mesh_vertices: jt.Float[jt.Array, "9 3"],
    ) -> jt.Float[jt.Array, ""]:
      return convex_hull.convex_hull_intersection_loss(
          mesh_vertices, [test_spec]
      )

    grad_vertices = jax.grad(compute_loss)(initial_vertices)
    self.assertTrue(jnp.all(jnp.isfinite(grad_vertices)))
    self.assertLess(float(grad_vertices[8, 0]), 0.0)

  def test_convex_hull_intersection_loss_empty_tests_raises(self) -> None:
    with self.assertRaises(ValueError):
      convex_hull.convex_hull_intersection_loss(self.cube_vertices, [])

  def test_batch_mask_handling(self) -> None:
    # Build batch with shape (P=2, F=2, U=1, V=9, 3).
    penetrating_point = jnp.array([[0.9, 0.0, 0.0]], dtype=jnp.float32)
    outside_point = jnp.array([[2.0, 0.0, 0.0]], dtype=jnp.float32)

    penetrating_mesh = jnp.concatenate(
        [self.cube_vertices, penetrating_point], axis=0
    )
    outside_mesh = jnp.concatenate([self.cube_vertices, outside_point], axis=0)

    person_0_mesh = jnp.stack([penetrating_mesh, outside_mesh], axis=0)
    person_1_mesh = jnp.stack([penetrating_mesh, penetrating_mesh], axis=0)
    batch_vertices = jnp.stack([person_0_mesh, person_1_mesh], axis=0)[
        :, :, jnp.newaxis, :, :
    ]

    correspondences = correspondences_module.LandmarkCorrespondences.create(
        indices=jnp.array([[8]], dtype=jnp.int32),
        weights=jnp.ones((1, 1), dtype=jnp.float32),
    )
    test_spec = convex_hull.ConvexHullTest(
        hull_triangles=self.hull_triangles,
        hull_vertex_indices=self.hull_vertex_indices,
        correspondences=correspondences,
        padding=0.1,
    )

    # Mask includes only person 0.
    mask = jnp.array([[[True], [True]], [[False], [False]]], dtype=jnp.bool_)
    masked_loss = convex_hull.convex_hull_intersection_loss(
        batch_vertices, [test_spec], mask=mask
    )
    self.assertAlmostEqual(float(masked_loss), 0.02, places=5)

    # Mask with U=3 broadcast-aligned to U=1.
    mask_multi_view = jnp.repeat(mask, repeats=3, axis=2)
    multi_view_loss = convex_hull.convex_hull_intersection_loss(
        batch_vertices, [test_spec], mask=mask_multi_view
    )
    self.assertAlmostEqual(float(multi_view_loss), 0.02, places=5)

  def test_reduction_modes(self) -> None:
    query_x = 0.9
    padding = 0.1
    expected_pen_sq = (query_x - 1.0 - padding) ** 2  # 0.04

    initial_vertices = jnp.concatenate(
        [
            self.cube_vertices,
            jnp.array([[query_x, 0.0, 0.0]], dtype=jnp.float32),
        ],
        axis=0,
    )
    correspondences = correspondences_module.LandmarkCorrespondences.create(
        indices=jnp.array([[8]], dtype=jnp.int32),
        weights=jnp.ones((1, 1), dtype=jnp.float32),
    )
    test_spec = convex_hull.ConvexHullTest(
        hull_triangles=self.hull_triangles,
        hull_vertex_indices=self.hull_vertex_indices,
        correspondences=correspondences,
        padding=padding,
    )

    loss_mean = convex_hull.convex_hull_intersection_loss(
        initial_vertices, [test_spec], reduction=reduce_module.Reduction.MEAN
    )
    loss_sum = convex_hull.convex_hull_intersection_loss(
        initial_vertices, [test_spec], reduction=reduce_module.Reduction.SUM
    )
    loss_none = convex_hull.convex_hull_intersection_loss(
        initial_vertices, [test_spec], reduction=reduce_module.Reduction.NONE
    )
    self.assertAlmostEqual(float(loss_mean), expected_pen_sq, places=5)
    self.assertAlmostEqual(float(loss_sum), expected_pen_sq, places=5)
    self.assertEqual(loss_none.shape, (1,))
    self.assertAlmostEqual(float(loss_none[0]), expected_pen_sq, places=5)

  def test_inverted_winding_and_degenerate_face_remain_valid_with_finite_grads(
      self,
  ) -> None:
    # Flip winding of the first hull triangle (simulating deformed sliver flip)
    # and append a zero-area degenerate triangle.
    flipped_triangles = (
        self.hull_triangles.at[0, 1]
        .set(self.hull_triangles[0, 2])
        .at[0, 2]
        .set(self.hull_triangles[0, 1])
    )
    degenerate_triangle = jnp.array([[0, 0, 1]], dtype=jnp.int32)
    corrupted_triangles = jnp.concatenate(
        [flipped_triangles, degenerate_triangle], axis=0
    )

    query_inside = jnp.array([[0.0, 0.0, 0.0]], dtype=jnp.float32)
    signed_distance = convex_hull.convex_hull_signed_distance(
        self.cube_vertices,
        corrupted_triangles,
        query_inside,
        self.hull_vertex_indices,
    )
    self.assertAlmostEqual(float(signed_distance[0]), -1.0, places=5)

    initial_vertices = jnp.concatenate(
        [
            self.cube_vertices,
            jnp.array([[0.9, 0.0, 0.0]], dtype=jnp.float32),
        ],
        axis=0,
    )
    correspondences = correspondences_module.LandmarkCorrespondences.create(
        indices=jnp.array([[8]], dtype=jnp.int32),
        weights=jnp.ones((1, 1), dtype=jnp.float32),
    )
    test_spec = convex_hull.ConvexHullTest(
        hull_triangles=corrupted_triangles,
        hull_vertex_indices=self.hull_vertex_indices,
        correspondences=correspondences,
        padding=0.1,
    )
    loss_value, grad_vertices = jax.value_and_grad(
        lambda mesh_vertices: convex_hull.convex_hull_intersection_loss(
            mesh_vertices, [test_spec]
        )
    )(initial_vertices)
    self.assertAlmostEqual(float(loss_value), 0.04, places=5)
    self.assertTrue(jnp.all(jnp.isfinite(grad_vertices)))
    self.assertLess(float(grad_vertices[8, 0]), 0.0)

    # All-degenerate hull must not report spurious -1e9 interior distance.
    degenerate_vertex_indices = jnp.array([0, 1], dtype=jnp.int32)
    all_degenerate_distance = convex_hull.convex_hull_signed_distance(
        self.cube_vertices,
        degenerate_triangle,
        query_inside,
        degenerate_vertex_indices,
    )
    self.assertAlmostEqual(float(all_degenerate_distance[0]), 0.0, places=6)

  def test_submillimeter_hull_preserves_unit_normal_scale(self) -> None:
    # 0.2 mm edges yield unnormalized ||e1 x e2||^2 = 1.6e-15 in float32, which
    # sits below float32_eps**2 (~1.42e-14).
    half_extent = 1e-4
    small_cube = self.cube_vertices * half_extent
    queries = jnp.array(
        [[0.0, 0.0, 0.0], [2.0 * half_extent, 0.0, 0.0]], dtype=jnp.float32
    )
    distances = convex_hull.convex_hull_signed_distance(
        small_cube, self.hull_triangles, queries, self.hull_vertex_indices
    )
    np.testing.assert_allclose(
        np.asarray(distances),
        np.array([-half_extent, half_extent], dtype=np.float32),
        rtol=1e-5,
    )

    grad_vertices = jax.grad(
        lambda mesh_vertices: jnp.sum(
            convex_hull.convex_hull_signed_distance(
                mesh_vertices,
                self.hull_triangles,
                queries,
                self.hull_vertex_indices,
            )
        )
    )(small_cube)
    self.assertTrue(jnp.all(jnp.isfinite(grad_vertices)))

  @parameterized.named_parameters(
      dict(
          testcase_name="both_edges_sub_epsilon",
          triangle_vertices=(
              (0.0, 0.0, 0.0),
              (1e-9, 0.0, 0.0),
              (0.0, 1e-9, 0.0),
          ),
      ),
      dict(
          testcase_name="only_edge_1_sub_epsilon",
          triangle_vertices=(
              (0.0, 0.0, 0.0),
              (1e-9, 0.0, 0.0),
              (0.0, 1e-3, 0.0),
          ),
      ),
      dict(
          testcase_name="only_edge_2_sub_epsilon",
          triangle_vertices=(
              (0.0, 0.0, 0.0),
              (1e-3, 0.0, 0.0),
              (0.0, 1e-9, 0.0),
          ),
      ),
      dict(
          testcase_name="collinear_nonzero_edges",
          triangle_vertices=(
              (0.0, 0.0, 0.0),
              (1e-3, 2e-3, 3e-3),
              (3e-3, 6e-3, 9e-3),
          ),
      ),
  )
  def test_degenerate_triangle_is_masked_with_finite_grads(
      self,
      triangle_vertices: tuple[tuple[float, float, float], ...],
  ) -> None:
    vertices = jnp.array(triangle_vertices, dtype=jnp.float32)
    triangle = jnp.array([[0, 1, 2]], dtype=jnp.int32)
    vertex_indices = jnp.array([0, 1, 2], dtype=jnp.int32)
    query = jnp.array([[0.0, 0.0, 1.0]], dtype=jnp.float32)

    distance, grad_vertices = jax.jit(
        jax.value_and_grad(
            lambda mesh_vertices: convex_hull.convex_hull_signed_distance(
                mesh_vertices, triangle, query, vertex_indices
            )[0]
        )
    )(vertices)
    self.assertAlmostEqual(float(distance), 0.0, places=6)
    self.assertTrue(jnp.all(jnp.isfinite(grad_vertices)))


class ConvexHullIntegrationTest(parameterized.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.gnm_np = gnm_test_utils.load_gnm(gnm_numpy.GNM, "v3", "head")

  def test_build_convex_hull_test_and_evaluate_context(self) -> None:
    builder = convex_hull.VertexGroupConvexHullTest(
        hull_group="lower_teeth_and_gums",
        query_groups=("lower_lip_region",),
        query_point_count=32,
        padding=0.002,
    )
    hull_test = builder.build_convex_hull_test(self.gnm_np)
    self.assertIsInstance(hull_test, convex_hull.ConvexHullTest)
    self.assertEqual(hull_test.padding, 0.002)
    self.assertGreater(hull_test.hull_triangles.shape[0], 0)
    self.assertEqual(hull_test.hull_triangles.shape[1], 3)
    np.testing.assert_array_equal(
        np.asarray(hull_test.hull_vertex_indices),
        np.unique(np.asarray(hull_test.hull_triangles)),
    )
    self.assertLess(
        hull_test.hull_vertex_indices.shape[0], hull_test.hull_triangles.size
    )
    self.assertEqual(hull_test.correspondences.num_points, 32)

    loss_term = convex_hull.ConvexHullIntersectionLoss.from_vertex_groups(
        self.gnm_np,
        hull_group="lower_teeth_and_gums",
        query_groups=("lower_lip_region",),
        query_point_count=32,
        padding=0.002,
        weight=2.5,
    )
    self.assertEqual(loss_term.weight, 2.5)
    self.assertEqual(loss_term.name, "convex_hull_intersection")
    self.assertLen(loss_term.intersection_tests, 1)

    template_vertices = jnp.asarray(
        self.gnm_np.template_vertex_positions, dtype=jnp.float32
    )
    batch_vertices = template_vertices[
        jnp.newaxis, jnp.newaxis, jnp.newaxis, :, :
    ]
    collection = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(
            points=jnp.zeros((1, 1, 1, 5, 2), dtype=jnp.float32),
        ),
        mask=jnp.ones((1, 1, 1), dtype=jnp.bool_),
    )
    loss_value = loss_term(vertices=batch_vertices, mask=collection.mask)
    self.assertEqual(loss_value.shape, ())
    self.assertTrue(jnp.isfinite(loss_value))
    self.assertGreaterEqual(float(loss_value), 0.0)


def _create_test_parameters(
    num_people: int = 1,
    num_frames: int = 1,
) -> param_module.FittingParameters:
  """Creates sample fitting parameters for testing."""
  return param_module.FittingParameters.create(
      gnm=param_module.GNMParameters.create(
          identity=jnp.zeros((num_people, 10), dtype=jnp.float32),
          expression=jnp.zeros((num_people, num_frames, 10), dtype=jnp.float32),
          rotations=jnp.zeros(
              (num_people, num_frames, 4, 3), dtype=jnp.float32
          ),
          translation=jnp.zeros((num_people, num_frames, 3), dtype=jnp.float32),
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
