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

"""Helpers for collecting the mesh vertex subset read by active losses."""

from collections.abc import Sequence

from gnm.prediction.fitter import correspondences as correspondences_module
from gnm.prediction.fitter.losses import base as base_losses
from gnm.prediction.fitter.losses import convex_hull
from gnm.prediction.fitter.losses import eyeball_collision
from gnm.prediction.fitter.losses import sticky_lips
import numpy as np

_VERTEX_ROUTING_PATHS: frozenset[str] = frozenset((
    "forward_output.vertices",
    "forward_output.gnm_output.vertices",
    "forward_output.just_expression_vertices",
    "forward_output.gnm_output.just_expression_vertices",
))
_CONTAINER_ROUTING_PATHS: frozenset[str] = frozenset((
    "forward_output",
    "forward_output.gnm_output",
))


def _reads_vertex_tensor(
    term: base_losses.LossTerm,
    *,
    skip_field: str | None = None,
) -> bool:
  """Returns True if any read key of `term` accesses mesh vertices."""
  for read_key in term.read_keys:
    if skip_field is not None and read_key.name == skip_field:
      continue
    path = str(read_key)
    if path in _VERTEX_ROUTING_PATHS or path in _CONTAINER_ROUTING_PATHS:
      return True
  return False


def collect_required_vertex_indices(
    losses: Sequence[base_losses.LossTerm],
    correspondences: correspondences_module.CorrespondencesProtocol | None,
) -> np.ndarray | None:
  """Returns sorted unique vertex indices needed by `losses`/`correspondences`.

  Returns `None` whenever a full-mesh evaluation is required, including when:
  - `correspondences` is not a `LandmarkCorrespondences` instance,
  - any active (`weight != 0.0`) loss reads mesh vertices outside the known
    sparse-index loss types (such as `TemporalVertexVelocityLoss`,
    `TemporalVertexAccelerationLoss`, or custom vertex-reading losses), or
  - no vertex indices are referenced.

  Args:
    losses: Active (already filtered/overridden) loss terms for the stage.
    correspondences: Landmark correspondences mapping mesh vertices to
      landmarks.

  Returns:
    Sorted unique 1D `int32` NumPy array of required vertex indices, or `None`
    if the full mesh must be evaluated.
  """
  if not isinstance(
      correspondences, correspondences_module.LandmarkCorrespondences
  ):
    return None

  index_chunks: list[np.ndarray] = [
      np.asarray(correspondences.indices, dtype=np.int32).ravel()
  ]

  for term in losses:
    if term.weight == 0.0:
      continue

    if isinstance(term, sticky_lips.StickyLipsLoss):
      if term.vertices.path not in _VERTEX_ROUTING_PATHS or (
          _reads_vertex_tensor(term, skip_field="vertices")
      ):
        return None
      if term.triangles.shape[0] == 0:
        continue
      index_chunks.append(np.asarray(term.triangles, dtype=np.int32).ravel())
      index_chunks.append(
          np.asarray(term.upper_lip_indices, dtype=np.int32).ravel()
      )
      index_chunks.append(
          np.asarray(term.lower_lip_indices, dtype=np.int32).ravel()
      )
      continue

    if isinstance(term, eyeball_collision.EyeballCollisionLoss):
      if term.vertices.path not in _VERTEX_ROUTING_PATHS or (
          _reads_vertex_tensor(term, skip_field="vertices")
      ):
        return None
      for data in term.eyeball_surface_data:
        index_chunks.append(
            np.asarray(data.sclera_side_indices, dtype=np.int32).ravel()
        )
        index_chunks.append(
            np.asarray([int(data.corneal_apex_index)], dtype=np.int32)
        )
        index_chunks.append(
            np.asarray([int(data.limbus_point_index)], dtype=np.int32)
        )
        index_chunks.append(
            np.asarray(data.check_indices, dtype=np.int32).ravel()
        )
      continue

    if isinstance(term, convex_hull.ConvexHullIntersectionLoss):
      if term.vertices.path not in _VERTEX_ROUTING_PATHS or (
          _reads_vertex_tensor(term, skip_field="vertices")
      ):
        return None
      for test_spec in term.intersection_tests:
        if not isinstance(
            test_spec.correspondences,
            correspondences_module.LandmarkCorrespondences,
        ):
          return None
        index_chunks.append(
            np.asarray(test_spec.hull_vertex_indices, dtype=np.int32).ravel()
        )
        index_chunks.append(
            np.asarray(test_spec.hull_triangles, dtype=np.int32).ravel()
        )
        index_chunks.append(
            np.asarray(
                test_spec.correspondences.indices, dtype=np.int32
            ).ravel()
        )
      continue

    if _reads_vertex_tensor(term):
      return None

  combined = np.concatenate(index_chunks, axis=0)
  if combined.size == 0:
    return None
  return np.unique(combined)
