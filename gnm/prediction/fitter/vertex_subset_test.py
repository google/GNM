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

import dataclasses

from absl.testing import absltest
from gnm.prediction import gnm_loader
from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import correspondences as correspondences_module
from gnm.prediction.fitter import first_order_fitter
from gnm.prediction.fitter import forward as forward_module
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import routing
from gnm.prediction.fitter import test_fixtures
from gnm.prediction.fitter import vertex_subset
from gnm.prediction.fitter.losses import base as base_losses
from gnm.prediction.fitter.losses import composite
from gnm.prediction.fitter.losses import face_losses
from gnm.prediction.fitter.losses import temporal
from gnm.prediction.fitter.scenarios import presets
from gnm.shape import gnm_jax
from gnm.shape import gnm_landmarks
from gnm.shape import gnm_numpy
from gnm.shape import gnm_test_utils
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np


@pytree.pytree_dataclass
class _CustomVertexLoss(base_losses.LossTerm):
  """Test loss reading full posed mesh vertices."""

  name: str = pytree.field(default="custom_vertex_loss", pytree_node=False)
  vertices: routing.Key[jt.Float[jt.Array, "... V 3"]] = routing.key(
      "forward_output.gnm_output.vertices"
  )

  def __call__(
      self, *, vertices: jt.Float[jt.Array, "... V 3"]
  ) -> jt.Float[jt.Array, ""]:
    return self.weight * jnp.mean(jnp.square(vertices))


class VertexSubsetTest(absltest.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.gnm_np = gnm_test_utils.load_gnm(gnm_numpy.GNM, "v3", "head")
    gnm_loader.register_fitter_vertex_groups(self.gnm_np)
    self.gnm_jnp = gnm_jax.GNM.from_gnm(self.gnm_np)
    self.corr = correspondences_module.LandmarkCorrespondences.from_gnm(
        gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68
    )
    self.full_losses = face_losses.build_face_loss(
        gnm_np=self.gnm_np, include_anatomical_terms=True
    )
    self.camera = camera_module.Camera.create(
        position=jnp.array([0.0, 0.0, -1.0]),
        focal_length=500.0,
        principal_point=(256.0, 256.0),
        image_size=(512, 512),
    )

  def test_collect_returns_none_for_full_mesh_losses_and_unknown_corr(
      self,
  ) -> None:
    self.assertIsNone(
        vertex_subset.collect_required_vertex_indices(
            self.full_losses, self.corr
        )
    )
    self.assertIsNone(
        vertex_subset.collect_required_vertex_indices(
            (temporal.TemporalVertexVelocityLoss(weight=1.0),), self.corr
        )
    )
    self.assertIsNone(
        vertex_subset.collect_required_vertex_indices(
            (temporal.TemporalVertexAccelerationLoss(weight=1.0),), self.corr
        )
    )
    self.assertIsNone(
        vertex_subset.collect_required_vertex_indices(
            (_CustomVertexLoss(weight=1.0),), self.corr
        )
    )
    no_temporal = composite.configure_loss_terms(
        self.full_losses, disabled_terms=presets.TEMPORAL_TERM_NAMES
    )
    self.assertIsNone(
        vertex_subset.collect_required_vertex_indices(
            no_temporal, test_fixtures.MockCorrespondences(num_landmarks=68)
        )
    )

  def test_collect_skips_zero_weight_full_mesh_loss(self) -> None:
    no_temporal = composite.configure_loss_terms(
        self.full_losses, disabled_terms=presets.TEMPORAL_TERM_NAMES
    )
    keep_without = vertex_subset.collect_required_vertex_indices(
        no_temporal, self.corr
    )
    keep_with_zero = vertex_subset.collect_required_vertex_indices(
        (*no_temporal, temporal.TemporalVertexVelocityLoss(weight=0.0)),
        self.corr,
    )
    assert keep_without is not None and keep_with_zero is not None
    np.testing.assert_array_equal(keep_without, keep_with_zero)
    self.assertLess(keep_without.size, self.gnm_np.num_vertices)

  def test_subset_forward_matches_full_fit_with_anatomical_losses(self) -> None:
    stage = dataclasses.replace(
        presets.single_image_preset()[0],
        num_steps=3,
        learning_rate=presets.warmup_cosine_schedule(3),
    )
    active_losses = composite.configure_loss_terms(
        self.full_losses,
        disabled_terms=stage.disabled_terms,
        term_overrides=stage.overrides,
    )
    keep = vertex_subset.collect_required_vertex_indices(
        active_losses, self.corr
    )
    assert keep is not None
    self.assertLess(keep.size, self.gnm_np.num_vertices)

    obs = collection_module.Collection.from_single_image(
        jnp.array(
            np.random.RandomState(7).uniform(150, 350, (68, 2)),
            dtype=jnp.float32,
        ),
        correspondences=self.corr,
    )
    init_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=self.camera,
    )

    full_fitter = first_order_fitter.FirstOrderFitter(
        stages=(stage,),
        forward_fn=lambda p, c: forward_module.landmark_fitting_forward(
            gnm_jnp=self.gnm_jnp, parameters=p, collection=c
        ),
        losses=self.full_losses,
    )
    subset_fitter = first_order_fitter.FirstOrderFitter(
        stages=(stage,),
        forward_fn=forward_module.make_landmark_fitting_forward(
            gnm_jnp=self.gnm_jnp, active_vertex_indices=keep
        ),
        losses=self.full_losses,
    )

    full_res = full_fitter.fit(collection=obs, parameters=init_params)
    sub_res = subset_fitter.fit(collection=obs, parameters=init_params)

    np.testing.assert_allclose(
        sub_res.final_loss, full_res.final_loss, rtol=1e-4, atol=1e-4
    )
    self.assertEqual(
        set(sub_res.final_losses.keys()), set(full_res.final_losses.keys())
    )
    for term_name in full_res.final_losses:
      np.testing.assert_allclose(
          sub_res.final_losses[term_name],
          full_res.final_losses[term_name],
          rtol=1e-4,
          atol=1e-4,
      )
    fg = pending.require(full_res.parameters.gnm, "full_res.gnm")
    sg = pending.require(sub_res.parameters.gnm, "sub_res.gnm")
    for field_name in ("identity", "expression", "rotations", "translation"):
      np.testing.assert_allclose(
          np.asarray(getattr(sg, field_name).value),
          np.asarray(getattr(fg, field_name).value),
          rtol=1e-4,
          atol=1e-4,
      )


if __name__ == "__main__":
  absltest.main()
