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
from gnm.prediction.fitter import landmarks as landmarks_module
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import reduce as reduce_module
from gnm.prediction.fitter.losses import composite
from gnm.prediction.fitter.losses import sticky_lips
from gnm.shape import gnm_numpy
from gnm.shape import gnm_test_utils
import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np


class StickyLipsTest(parameterized.TestCase):
  """Unit tests for sticky lips loss function and precomputed indices."""

  def test_contour_array_shapes(self) -> None:
    self.assertEqual(sticky_lips.LIP_EDGE_LOOPS.shape, (8, 58))
    self.assertEqual(sticky_lips.UPPER_LIP_CONTOURS.shape, (8, 29))
    self.assertEqual(sticky_lips.LOWER_LIP_CONTOURS.shape, (8, 29))
    self.assertEqual(sticky_lips.DEFAULT_UPPER_LIP_GRID_INDICES.shape, (5, 19))
    self.assertEqual(sticky_lips.DEFAULT_LOWER_LIP_GRID_INDICES.shape, (5, 19))

  def test_synthetic_planar_lips_closed(self) -> None:
    vertices, triangles, upper_indices, lower_indices = (
        _create_synthetic_planar_mesh(separation=-0.002)
    )
    loss_val = sticky_lips.sticky_lips_loss(
        vertices,
        triangles,
        upper_lip_indices=upper_indices,
        lower_lip_indices=lower_indices,
        gap_size=0.002,
    )
    self.assertAlmostEqual(float(loss_val), 0.0, places=6)

  def test_synthetic_planar_lips_slightly_separated(self) -> None:
    vertices, triangles, upper_indices, lower_indices = (
        _create_synthetic_planar_mesh(separation=0.001)
    )
    loss_val = sticky_lips.sticky_lips_loss(
        vertices,
        triangles,
        upper_lip_indices=upper_indices,
        lower_lip_indices=lower_indices,
        gap_size=0.002,
    )
    loss_float = float(loss_val)
    self.assertGreater(loss_float, 0.0)
    self.assertLess(loss_float, 2.0)

  def test_synthetic_planar_lips_widely_open(self) -> None:
    vertices, triangles, upper_indices, lower_indices = (
        _create_synthetic_planar_mesh(separation=0.005)
    )
    loss_val = sticky_lips.sticky_lips_loss(
        vertices,
        triangles,
        upper_lip_indices=upper_indices,
        lower_lip_indices=lower_indices,
        gap_size=0.002,
    )
    # The 2.0 * scaling produces 2.0 when widely open.
    self.assertAlmostEqual(float(loss_val), 2.0, places=6)

    def separation_loss_fn(
        sep: jt.Float[jt.Array, ""],
    ) -> jt.Float[jt.Array, ""]:
      mesh_vertices, mesh_triangles, upper_index, lower_index = (
          _create_synthetic_planar_mesh(separation=sep)
      )
      return sticky_lips.sticky_lips_loss(
          mesh_vertices,
          mesh_triangles,
          upper_lip_indices=upper_index,
          lower_lip_indices=lower_index,
          gap_size=0.002,
      )

    grad_fn = jax.grad(separation_loss_fn)
    grad_at_wide = grad_fn(jnp.array(0.005, dtype=jnp.float32))
    self.assertAlmostEqual(float(grad_at_wide), 0.0, places=6)

  def test_gradient_finiteness(self) -> None:
    vertices, triangles, upper_indices, lower_indices = (
        _create_synthetic_planar_mesh(separation=0.001)
    )
    loss_fn = lambda vert: sticky_lips.sticky_lips_loss(
        vert,
        triangles,
        upper_lip_indices=upper_indices,
        lower_lip_indices=lower_indices,
        gap_size=0.002,
    )
    grad_val = jax.grad(loss_fn)(vertices)
    self.assertTrue(jnp.all(jnp.isfinite(grad_val)))

  def test_batch_and_mask_handling(self) -> None:
    vertices, triangles, upper_indices, lower_indices = (
        _create_synthetic_planar_mesh(separation=0.001)
    )
    batched_vertices = jnp.stack([vertices, vertices * 2.0], axis=1)
    mask = jnp.array([[[True, True], [False, False]]], dtype=jnp.bool_)
    loss_val = sticky_lips.sticky_lips_loss(
        batched_vertices,
        triangles,
        upper_lip_indices=upper_indices,
        lower_lip_indices=lower_indices,
        gap_size=0.002,
        mask=mask,
    )
    self.assertTrue(jnp.isfinite(loss_val))
    self.assertGreater(float(loss_val), 0.0)

  def test_reduction_modes(self) -> None:
    vertices, triangles, upper_indices, lower_indices = (
        _create_synthetic_planar_mesh(separation=0.005)
    )
    # Width is 2, stack has 2 entries (upper and lower), so total elements = 4.
    mean_val = sticky_lips.sticky_lips_loss(
        vertices,
        triangles,
        upper_lip_indices=upper_indices,
        lower_lip_indices=lower_indices,
        gap_size=0.002,
        reduction=reduce_module.Reduction.MEAN,
    )
    sum_val = sticky_lips.sticky_lips_loss(
        vertices,
        triangles,
        upper_lip_indices=upper_indices,
        lower_lip_indices=lower_indices,
        gap_size=0.002,
        reduction=reduce_module.Reduction.SUM,
    )
    none_val = sticky_lips.sticky_lips_loss(
        vertices,
        triangles,
        upper_lip_indices=upper_indices,
        lower_lip_indices=lower_indices,
        gap_size=0.002,
        reduction=reduce_module.Reduction.NONE,
    )
    self.assertAlmostEqual(float(mean_val), 2.0, places=5)
    # 2.0 * sum of 4 entries each equal to 1.0 gives sum_val = 8.0.
    self.assertAlmostEqual(float(sum_val), 8.0, places=5)
    self.assertEqual(none_val.shape, (1, 1, 1, 2, 2))
    np.testing.assert_allclose(none_val, 2.0, atol=1e-5)


class StickyLipsLossIntegrationTest(parameterized.TestCase):
  """Integration tests with the GNM head model and mouth-openness gating."""

  def setUp(self) -> None:
    super().setUp()
    self.gnm_np = gnm_test_utils.load_gnm(gnm_numpy.GNM, "v3", "head")

  @parameterized.named_parameters(
      ("v3", "v3"),
      ("v4", "v4"),
  )
  def test_from_gnm_and_evaluation(self, version: str) -> None:
    if version == "v3":
      gnm_model = self.gnm_np
    else:
      gnm_model = gnm_test_utils.load_gnm(gnm_numpy.GNM, version, "head")
    loss_term = sticky_lips.StickyLipsLoss.from_gnm(
        gnm_model,
        gap_size=0.002,
        weight=0.5,
    )
    self.assertEqual(loss_term.weight, 0.5)
    self.assertEqual(loss_term.gap_size, 0.002)
    self.assertGreater(loss_term.triangles.shape[0], 0)
    self.assertLess(loss_term.triangles.shape[0], gnm_model.triangles.shape[0])
    self.assertEqual(loss_term.triangles.shape[1], 3)

    neutral_vertices = jnp.asarray(gnm_model(), dtype=jnp.float32)[
        jnp.newaxis, jnp.newaxis, jnp.newaxis, :, :
    ]
    collection = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(
            points=jnp.zeros((1, 1, 1, 5, 2), dtype=jnp.float32),
        ),
        mask=jnp.ones((1, 1, 1), dtype=jnp.bool_),
    )
    evaluated_loss = loss_term(vertices=neutral_vertices, mask=collection.mask)
    self.assertEqual(evaluated_loss.shape, ())
    self.assertTrue(jnp.isfinite(evaluated_loss))

    full_mesh_term = loss_term.replace(
        triangles=jnp.asarray(gnm_model.triangles, dtype=jnp.int32)
    )
    full_mesh_loss = full_mesh_term(
        vertices=neutral_vertices, mask=collection.mask
    )
    np.testing.assert_allclose(evaluated_loss, full_mesh_loss, atol=1e-6)

  def test_configure_loss_terms_overrides_and_disabled(self) -> None:
    loss_term = sticky_lips.StickyLipsLoss.from_gnm(
        self.gnm_np,
        gap_size=0.002,
        weight=1.0,
    )
    overridden = composite.configure_loss_terms(
        (loss_term,), term_overrides={"sticky_lips.weight": 2.5}
    )
    self.assertLen(overridden, 1)
    self.assertEqual(overridden[0].weight, 2.5)

    disabled = composite.configure_loss_terms(
        (loss_term,), disabled_terms=("sticky_lips",)
    )
    self.assertEmpty(disabled)

  def test_from_gnm_validation_errors(self) -> None:
    too_few_vertices_gnm = gnm_numpy.GNM.from_gnm(self.gnm_np)
    too_few_vertices_gnm.template_vertex_positions = (
        self.gnm_np.template_vertex_positions[:10]
    )
    with self.assertRaisesRegex(ValueError, "num_vertices"):
      sticky_lips.StickyLipsLoss.from_gnm(too_few_vertices_gnm)


def _create_synthetic_planar_mesh(
    separation: float | jt.Float[jt.Array, ""],
) -> tuple[
    jt.Float[jt.Array, "1 1 1 8 3"],
    jt.Int[jt.Array, "4 3"],
    jt.Int[jt.Array, "2 2"],
    jt.Int[jt.Array, "2 2"],
]:
  """Creates a synthetic mesh with opposing planar upper/lower lip patches."""
  y_offset = separation * 0.5
  upper_verts = jnp.array(
      [
          [-1.0, y_offset, -1.0],
          [1.0, y_offset, -1.0],
          [-1.0, y_offset, 1.0],
          [1.0, y_offset, 1.0],
      ],
      dtype=jnp.float32,
  )
  lower_verts = jnp.array(
      [
          [-1.0, -y_offset, -1.0],
          [-1.0, -y_offset, 1.0],
          [1.0, -y_offset, -1.0],
          [1.0, -y_offset, 1.0],
      ],
      dtype=jnp.float32,
  )
  vertices = jnp.concatenate([upper_verts, lower_verts], axis=0)
  batched_vertices = vertices.reshape((1, 1, 1, 8, 3))

  triangles = jnp.array(
      [
          [0, 1, 2],
          [2, 1, 3],
          [4, 5, 6],
          [6, 5, 7],
      ],
      dtype=jnp.int32,
  )
  upper_indices = jnp.array([[0, 1], [2, 3]], dtype=jnp.int32)
  lower_indices = jnp.array([[4, 5], [6, 7]], dtype=jnp.int32)
  return batched_vertices, triangles, upper_indices, lower_indices


def _create_test_parameters(
    num_people: int = 1,
    num_frames: int = 1,
    identity_dim: int = 10,
    expression_dim: int = 10,
    num_joints: int = 4,
) -> param_module.FittingParameters:
  """Creates minimal mock fitting parameters for test context construction."""
  identity = jnp.zeros((num_people, identity_dim), dtype=jnp.float32)
  expression = jnp.zeros(
      (num_people, num_frames, expression_dim), dtype=jnp.float32
  )
  rotations = jnp.zeros(
      (num_people, num_frames, num_joints, 3), dtype=jnp.float32
  )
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
