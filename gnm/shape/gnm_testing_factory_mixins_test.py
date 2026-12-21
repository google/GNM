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

"""Unit tests for GNM testing factory methods mixin."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self

from absl.testing import absltest
from gnm.shape import gnm_data_loader
from gnm.shape import gnm_data_schema
from gnm.shape import gnm_testing_factory_mixins
from gnm.shape.data.versions import gnm_specs
from gnm.shape.data.versions import gnm_test_catalog
import numpy as np


class _PlaceholderGNM(gnm_testing_factory_mixins.GNMTestingFactoryMethodsMixin):
  """Placeholder GNM class for testing factory mixin methods."""

  def __init__(self, model_data: Mapping[str, Any]):
    self.model_data = model_data

  @classmethod
  def _from_model_data(
      cls,
      model_data: Mapping[str, Any],
  ) -> Self:
    return cls(model_data=model_data)


class GNMTestingFactoryMethodsMixinTest(absltest.TestCase):

  def test_from_placeholder_populates_default_model_data(self):
    gnm = _PlaceholderGNM.from_placeholder()
    expected_version = gnm_data_loader.major_to_newest_full_version(
        gnm_specs.GNMMajorVersion.V3
    )
    self.assertIsInstance(gnm, _PlaceholderGNM)
    self.assertEqual(
        set(gnm.model_data.keys()),
        set(gnm_data_schema.GNM_DATA_ATTRIBUTES),
    )
    self.assertEqual(gnm.model_data['version'], expected_version)
    self.assertEqual(gnm.model_data['variant'], gnm_specs.GNMVariant.HEAD)
    self.assertIs(
        gnm.model_data['rotation_frame'],
        gnm_data_schema.JointRotationFrame.WORLD_ALIGNED,
    )

  def test_from_placeholder_uses_explicit_major_version(self):
    for major_version_str in gnm_test_catalog.MAINTAINED_MAJOR_VERSIONS:
      major_version = gnm_specs.GNMMajorVersion(
          major_version_str.removeprefix('v')
      )
      with self.subTest(major_version=major_version):
        gnm = _PlaceholderGNM.from_placeholder(major_version=major_version)
        expected_version = gnm_data_loader.major_to_newest_full_version(
            major_version
        )
        self.assertEqual(gnm.model_data['version'], expected_version)

  def test_from_placeholder_overrides_default_fields_with_kwargs(self):
    custom_vertices = np.ones((2, 3), dtype=np.float32)
    major_version = gnm_specs.GNMMajorVersion(
        gnm_test_catalog.MAINTAINED_MAJOR_VERSIONS[-1].removeprefix('v')
    )
    gnm = _PlaceholderGNM.from_placeholder(
        major_version=major_version,
        identity_names=['custom_id'],
        template_vertex_positions=custom_vertices,
        rotation_frame=gnm_data_schema.JointRotationFrame.BONE_ALIGNED,
    )
    self.assertEqual(gnm.model_data['variant'], gnm_specs.GNMVariant.HEAD)
    self.assertEqual(gnm.model_data['identity_names'], ['custom_id'])
    np.testing.assert_array_equal(
        gnm.model_data['template_vertex_positions'],
        custom_vertices,
    )
    self.assertIs(
        gnm.model_data['rotation_frame'],
        gnm_data_schema.JointRotationFrame.BONE_ALIGNED,
    )
    self.assertEqual(gnm.model_data['joint_names'], ['joint1'])

  def test_from_placeholder_defaults_orientations_to_identity(self):
    major_version = gnm_specs.GNMMajorVersion(
        gnm_test_catalog.MAINTAINED_MAJOR_VERSIONS[-1].removeprefix('v')
    )
    gnm = _PlaceholderGNM.from_placeholder(major_version=major_version)
    orientations = gnm.model_data['bone_aligned_template_joint_orientations']
    expected = np.eye(3, dtype=np.float32)[None]

    self.assertEqual(orientations.shape, (1, 3, 3))
    self.assertEqual(orientations.dtype, np.float32)
    np.testing.assert_array_equal(orientations, expected)

    orientations[0, 0, 0] = 42.0
    other_gnm = _PlaceholderGNM.from_placeholder(major_version=major_version)
    np.testing.assert_array_equal(
        other_gnm.model_data['bone_aligned_template_joint_orientations'],
        expected,
    )


if __name__ == '__main__':
  absltest.main()
