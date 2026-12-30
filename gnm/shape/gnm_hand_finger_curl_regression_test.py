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

"""Tests for the GNM Body v4 isolated finger curl self-intersection.

Reproduces GitHub issue #437: rotating only `left_hand_index_2` by 75
degrees about its bone-local Y axis folds the index finger skin through
itself at the proximal interphalangeal (PIP) joint. This is a reproducible
test case for the v4 preview limitation of shipping without trained pose
correctives.
"""

from gnm.shape import gnm_hand_finger_curl_regression
from gnm.shape import gnm_numpy
from absl.testing import absltest


class FingerCurlRegressionTest(absltest.TestCase):
  """Reproduces issue #437 using the v4 body model."""

  def setUp(self):
    """Loads the v4 body model."""
    self.gn = gnm_numpy.GNM.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.BODY,
    )

  def test_finger_curl_edge_face_hit(self):
    """Checks the tracked edge/triangle pair against each tested angle."""
    # Documented current behavior (issue #437):
    #  - 0°, 45°, 60°: no edge/face intersection.
    #  - 75°, 90°: the tracked edge crosses the tracked triangle strictly
    #    inside.
    expected_hits = {0: False, 45: False, 60: False, 75: True, 90: True}

    for deg in sorted(expected_hits):
      hit, barycentric = (
          gnm_hand_finger_curl_regression.finger_curl_edge_face_hit(
              self.gn, deg
          )
      )
      print(f"{deg}°: hit={hit}, barycentric={barycentric}")
      self.assertEqual(hit, expected_hits[deg])


if __name__ == '__main__':
  absltest.main()
