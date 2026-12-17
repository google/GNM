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
from etils import epath
from gnm.prediction import gnm_loader
from gnm.shape import gnm_jax
from gnm.shape import gnm_numpy
from gnm.shape import gnm_test_utils
from gnm.shape import gnm_testing_factory_mixins
from gnm.shape import gnm_xnp
import numpy as np

_TESTED_GNM_SHAPE_VERSION = gnm_numpy.GNMMajorVersion.V3

_EXPECTED_HEAD_NONZERO_COUNTS: tuple[tuple[str, int], ...] = (
    ("eyelid_shrinkwrap", 80),
    ("eyelid_keepabove", 692),
    ("eyelid_thickness", 62),
    ("sclera_exteriors", 590),
    ("corneas", 182),
    ("tongue_tip", 143),
    ("tongue_middle", 140),
    ("tongue_back", 180),
)


class _PlaceholderGNM(
    gnm_testing_factory_mixins.GNMTestingFactoryMethodsMixin,
    gnm_numpy.GNM,
):
  """Concrete GNM subclass with testing factory methods."""


class GNMLoaderTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("v3_numpy", "v3", gnm_numpy.GNM),
      ("v3_jax", "v3", gnm_jax.GNM),
      ("v4_numpy", "v4", gnm_numpy.GNM),
      ("v4_jax", "v4", gnm_jax.GNM),
  )
  def test_register_fitter_vertex_groups_head(
      self, version: str, gnm_cls: type[gnm_xnp.GNM]
  ):
    gnm_model = gnm_test_utils.load_gnm(gnm_cls, version, "head")
    gnm_loader.register_fitter_vertex_groups(gnm_model)

    for group_name, expected_nonzero in _EXPECTED_HEAD_NONZERO_COUNTS:
      self.assertIn(group_name, gnm_model.vertex_group_names)
      weights = np.asarray(gnm_model.vertex_group(group_name))
      self.assertEqual(weights.shape, (17821,))
      self.assertEqual(weights.dtype, np.float32)
      self.assertEqual(np.count_nonzero(weights > 0), expected_nonzero)

    sclera = np.asarray(gnm_model.vertex_group("sclera_exteriors"))
    corneas = np.asarray(gnm_model.vertex_group("corneas"))
    eye_exteriors = np.asarray(gnm_model.vertex_group("eye_exteriors"))
    self.assertEqual(np.count_nonzero((sclera > 0) & (corneas > 0)), 0)
    self.assertTrue(
        np.array_equal((sclera > 0) | (corneas > 0), eye_exteriors > 0)
    )

  def test_register_fitter_vertex_groups_idempotent(self):
    gnm_model = gnm_test_utils.load_gnm(gnm_numpy.GNM, "v3", "head")
    gnm_loader.register_fitter_vertex_groups(gnm_model)
    num_groups = len(gnm_model.vertex_group_names)
    gnm_loader.register_fitter_vertex_groups(gnm_model)
    self.assertLen(gnm_model.vertex_group_names, num_groups)

  def test_register_fitter_vertex_groups_missing_group_raises(self):
    gnm_model = gnm_test_utils.load_gnm(gnm_numpy.GNM, "v3", "head")
    with self.assertRaisesRegex(FileNotFoundError, "nonexistent.npz"):
      gnm_loader.register_fitter_vertex_groups(
          gnm_model, group_names=("nonexistent",)
      )

  def test_register_fitter_vertex_groups_missing_dir_raises(self):
    gnm_model = gnm_test_utils.load_gnm(gnm_numpy.GNM, "v3", "head")
    missing_dir = epath.Path(self.create_tempdir().full_path) / "missing"
    with self.assertRaises(FileNotFoundError):
      gnm_loader.register_fitter_vertex_groups(
          gnm_model, vertex_groups_dir=missing_dir
      )

  def test_register_fitter_vertex_groups_wrong_num_vertices_raises(self):
    gnm_model = _PlaceholderGNM.from_placeholder(
        major_version=_TESTED_GNM_SHAPE_VERSION,
    )
    with self.assertRaisesRegex(ValueError, "expected 1D array of length 1"):
      gnm_loader.register_fitter_vertex_groups(gnm_model)


if __name__ == "__main__":
  absltest.main()
