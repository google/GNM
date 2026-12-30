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

"""Helpers reproducing the GNM Body v4 finger curl self-intersection.

Implements the minimal reproduction from GitHub issue #437: rotating only
`left_hand_index_2` about its bone-local Y axis folds the index finger skin
through itself at the proximal interphalangeal (PIP) joint. The edge-vs-triangle
interior test below matches the one in the issue, so the reported behavior can
be checked from a test without a renderer, external rig, or motion data.

Example usage:
  ```
  gnm = gnm_numpy.GNM.from_remote(
      version=gnm_numpy.GNMMajorVersion.V4,
      variant=gnm_numpy.GNMVariant.BODY,
  )
  for degrees in (0, 45, 60, 75, 90):
    hit, barycentric = finger_curl_edge_face_hit(gnm, degrees)
    print(degrees, hit, barycentric)
  ```
"""

import numpy as np

# Zero-based vertex IDs of the edge (first two) and triangle (last three) that
# intersect once `left_hand_index_2` is curled past ~60 degrees.
_EDGE_TRIANGLE_VERTEX_IDS = (7559, 8645, 7522, 7523, 7525)

# Index of the bone-local Y rotation axis within each joint's axis-angle.
_LOCAL_Y_AXIS = 1


def finger_curl_rotations(
    gnm, joint_name: str = 'left_hand_index_2', degrees: float = 0.0
) -> np.ndarray:
  """Builds zero rotations with one joint curled about its bone-local Y axis.

  Args:
    gnm: A GNM body model.
    joint_name: Name of the joint to curl.
    degrees: Bone-local Y rotation angle in degrees, relative to the shipped
      rest pose.

  Returns:
    A float32 rotations array of shape `(gnm.num_joints, 3)`.

  Raises:
    ValueError: If `joint_name` is not a joint of `gnm`.
  """
  joint_names = list(gnm.joint_names)
  if joint_name not in joint_names:
    raise ValueError(
        f'Joint {joint_name!r} not found; the model has {joint_names}.'
    )
  rotations = np.zeros((gnm.num_joints, 3), dtype=np.float32)
  rotations[joint_names.index(joint_name), _LOCAL_Y_AXIS] = np.deg2rad(degrees)
  return rotations


def edge_face_interior_hit(
    vertices: np.ndarray,
    edge_vertex_ids: tuple[int, int],
    triangle_vertex_ids: tuple[int, int, int],
    epsilon: float = 1e-5,
) -> tuple[bool, np.ndarray]:
  """Checks whether an edge crosses a triangle with strictly interior hit.

  Solves `p + t * (q - p) = a + u * (b - a) + v * (c - a)` for the fraction
  `t` along the edge and the barycentric coordinates `(1 - u - v, u, v)` of
  the triangle. The intersection counts only when every coordinate lies
  strictly inside, matching the interior test in issue #437.

  Args:
    vertices: Mesh vertex positions of shape `(V, 3)`.
    edge_vertex_ids: The two vertex IDs of the undirected edge.
    triangle_vertex_ids: The three vertex IDs of the triangle.
    epsilon: Slack for the strict interior test.

  Returns:
    A `(hit, barycentric)` tuple, where `hit` is whether the edge crosses the
    triangle strictly inside, and `barycentric` is `(t, 1 - u - v, u, v)`.
    When the 3x3 solve is singular, returns `(False, zeros(4))`.
  """
  p, q = vertices[list(edge_vertex_ids)].astype(np.float64)
  a, b, c = vertices[list(triangle_vertex_ids)].astype(np.float64)

  # p + t*(q-p) = a + u*(b-a) + v*(c-a)  <=>  t*(q-p) + u*(a-b) + v*(a-c) = a-p
  system = np.column_stack((q - p, a - b, a - c))
  try:
    t, u, v = np.linalg.solve(system, a - p)
  except np.linalg.LinAlgError:
    return False, np.zeros(4)

  barycentric = np.array([t, 1 - u - v, u, v])
  hit = bool(np.min([t, 1 - t, u, v, 1 - u - v]) > epsilon)
  return hit, barycentric


def finger_curl_edge_face_hit(
    gnm, degrees: float, epsilon: float = 1e-5
) -> tuple[bool, np.ndarray]:
  """Poses `gnm` with an isolated index-finger curl and tests the issue pair.

  Evaluates the model with zero identity, expression, and translation, and
  only `left_hand_index_2` rotated by `degrees` about its bone-local Y axis,
  then applies the edge-vs-triangle interior test of issue #437 to the
  reported edge/triangle pair on the index finger.

  Args:
    gnm: A GNM body model.
    degrees: Bone-local Y rotation angle in degrees, relative to the shipped
      rest pose.
    epsilon: Slack for the strict interior test.

  Returns:
    A `(hit, barycentric)` tuple as returned by `edge_face_interior_hit`.
  """
  rotations = finger_curl_rotations(gnm, degrees=degrees)
  vertices = np.asarray(gnm(rotations=rotations))
  return edge_face_interior_hit(
      vertices=vertices,
      edge_vertex_ids=_EDGE_TRIANGLE_VERTEX_IDS[:2],
      triangle_vertex_ids=_EDGE_TRIANGLE_VERTEX_IDS[2:],
      epsilon=epsilon,
  )
