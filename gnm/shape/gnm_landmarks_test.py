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

"""Tests for validating and loading GNM landmarks configurations."""

from absl.testing import absltest
from absl.testing import parameterized

from gnm.shape import gnm_landmarks
from gnm.shape import gnm_numpy
from gnm.shape.data.versions import gnm_specs
from gnm.shape.data.versions import gnm_test_catalog
import numpy as np

# Open curves of the 300-W iBUG-68 markup (0-indexed), each listed in the order
# the markup defines: jaw (right to left of the subject), eyebrows, nose bridge.
_IBUG68_OPEN_CURVES = {
    'jaw': list(range(0, 17)),
    'right_eyebrow': list(range(17, 22)),
    'left_eyebrow': list(range(22, 27)),
    'nose_bridge': list(range(27, 31)),
}
# Left/right counterparts in the iBUG-68 markup (subject's right first).
_IBUG68_MIRROR_PAIRS = (
    [(i, 16 - i) for i in range(8)]  # Jaw.
    + [(17 + i, 26 - i) for i in range(5)]  # Eyebrows.
    + [(31, 35), (32, 34)]  # Nose bottom.
    + [(36, 45), (37, 44), (38, 43), (39, 42), (40, 47), (41, 46)]  # Eyes.
    + [(48, 54), (49, 53), (50, 52), (59, 55), (58, 56)]  # Outer lips.
)
# A step more than this many times the median step means the curve jumps.
_MAX_STEP_TO_MEDIAN_RATIO = 2.0
# Allowed asymmetry between mirrored landmarks, as a fraction of face width.
_MIRROR_TOLERANCE = 0.05


class GNMLandmarksTest(absltest.TestCase):

  def test_load_landmarks_successful(self):
    config = gnm_landmarks.load_landmarks(
        gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68
    )
    self.assertIsInstance(config, gnm_landmarks.LandmarksConfiguration)
    self.assertEqual(config.indices.shape, (68, 3))
    self.assertEqual(config.weights.shape, (68, 3))
    self.assertEqual(config.indices.dtype, np.int32)
    self.assertEqual(config.weights.dtype, np.float32)
    np.testing.assert_allclose(np.sum(config.weights, axis=1), 1.0, atol=1e-3)

  def test_check_body_part_compatibility(self):
    # Compatible with HEAD
    gnm_landmarks.check_body_part_compatibility(
        gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68,
        gnm_specs.GNMBodyPart.HEAD,
    )



def _head_versions() -> list[str]:
  return [
      version
      for version in gnm_test_catalog.MAINTAINED_MAJOR_VERSIONS
      if 'head' in gnm_test_catalog.MAJOR_VERSION_TO_VARIANTS_MAP[version]
  ]


class GNMHeadSparse68GeometryTest(parameterized.TestCase):
  """Checks that HEAD_SPARSE_68 follows the iBUG-68 order on the template.

  Shape and weight checks cannot see a block of landmarks in the wrong order,
  as happened with jaw anchors 2-6 (fixed in 0ae8cc7). These checks can.
  """

  @parameterized.parameters(_head_versions())
  def test_open_curves_are_contiguous(self, version):
    landmarks = self._template_landmarks(version)
    for name, curve in _IBUG68_OPEN_CURVES.items():
      steps = np.linalg.norm(np.diff(landmarks[curve], axis=0), axis=-1)
      ratio = steps.max() / np.median(steps)
      self.assertLess(
          ratio,
          _MAX_STEP_TO_MEDIAN_RATIO,
          msg=f'{version} {name}: steps {np.round(steps, 4).tolist()}',
      )

  @parameterized.parameters(_head_versions())
  def test_mirror_pairs_are_symmetric(self, version):
    landmarks = self._template_landmarks(version)
    face_width = np.ptp(landmarks[:17, 0])
    for right, left in _IBUG68_MIRROR_PAIRS:
      mirrored = landmarks[left] * np.array([-1.0, 1.0, 1.0])
      distance = np.linalg.norm(landmarks[right] - mirrored)
      self.assertLess(
          distance / face_width,
          _MIRROR_TOLERANCE,
          msg=f'{version}: landmarks {right} and {left} are not mirrored',
      )

  @parameterized.parameters(_head_versions())
  def test_landmark_zero_is_on_subject_right(self, version):
    # The markup starts the jaw on the subject's right, which is -x for GNM.
    landmarks = self._template_landmarks(version)
    self.assertLess(landmarks[0, 0], 0.0)
    self.assertGreater(landmarks[16, 0], 0.0)

  def _template_landmarks(self, version: str) -> np.ndarray:
    model = gnm_numpy.GNM.from_remote(
        gnm_numpy.GNMMajorVersion(version[1:]), gnm_numpy.GNMVariant('head')
    )
    _, landmarks = model.vertices_and_landmarks(
        gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68
    )
    return np.asarray(landmarks)


if __name__ == '__main__':
  absltest.main()
