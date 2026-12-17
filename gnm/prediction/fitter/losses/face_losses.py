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

"""Default face fitting loss terms and builder for GNM face fitting."""

from collections.abc import Mapping, Sequence

from gnm.prediction.fitter import routing
from gnm.prediction.fitter.losses import base
from gnm.prediction.fitter.losses import composite
from gnm.prediction.fitter.losses import convex_hull
from gnm.prediction.fitter.losses import eyeball_collision
from gnm.prediction.fitter.losses import landmark
from gnm.prediction.fitter.losses import priors
from gnm.prediction.fitter.losses import sticky_lips
from gnm.prediction.fitter.losses import temporal
from gnm.shape import gnm_numpy

_DEFAULT_TEETH_QUERY_POINT_COUNT: int = 192
_DEFAULT_TONGUE_QUERY_POINT_COUNT: int = 400


def build_face_loss(
    gnm_np: gnm_numpy.GNM,
    *,
    include_anatomical_terms: bool = True,
    overrides: Mapping[str, composite.LossOverrideValue] | None = None,
    disabled_terms: Sequence[str] = (),
) -> tuple[base.LossTerm, ...]:
  """Builds the canonical GNM face fitting loss terms.

  Args:
    gnm_np: NumPy GNM model instance providing mesh topology, joint names, and
      prior metadata.
    include_anatomical_terms: Whether to include anatomical collision and sticky
      lips terms.
    overrides: Optional mapping of loss term parameter overrides.
    disabled_terms: Optional sequence of loss term names to disable.

  Returns:
    Tuple of configured `LossTerm` instances.

  Raises:
    ValueError: If `overrides` or `disabled_terms` contains unknown loss term
      identifiers, or if a term is both overridden and disabled.
  """
  per_joint_weights = _default_temporal_joint_weights(gnm_np)
  terms: list[base.LossTerm] = [
      landmark.LandmarkReprojectionLoss(
          name="landmark_reprojection", weight=2.0
      ),
      priors.IdentityPriorLoss.from_gnm(
          gnm_np, weight=1e-3, name="identity_prior"
      ),
      priors.ExpressionPriorLoss(name="expression_prior", weight=5e-2),
      priors.JointPosePriorLoss.from_names(
          gnm_np, weight=1e-1, name="pose_prior"
      ),
      temporal.TemporalLoss(
          sequence=routing.Key("parameters.gnm.expression.value"),
          name="expression_temporal",
          weight=0.0,
      ),
      temporal.TemporalRotationLoss(
          joint_transforms=routing.Key(
              "forward_output.gnm_output.joint_transforms"
          ),
          name="pose_temporal",
          weight=1.0,
          per_joint_weights=per_joint_weights,
      ),
      temporal.TemporalLoss(
          sequence=routing.Key("parameters.gnm.translation.value"),
          name="translation_temporal",
          weight=1e4,
      ),
      temporal.TemporalVertexVelocityLoss(
          name="temporal_vertex_velocity", weight=5e4
      ),
      temporal.TemporalVertexAccelerationLoss(
          name="temporal_vertex_acceleration", weight=5e4
      ),
  ]
  if include_anatomical_terms:
    terms.append(
        sticky_lips.StickyLipsLoss.from_gnm(
            gnm_np, weight=1e-3, name="sticky_lips"
        )
    )
    terms.append(
        eyeball_collision.EyeballCollisionLoss.from_gnm(
            gnm_np,
            collision_kind=eyeball_collision.CollisionKind.CONTACT,
            weight=1e5,
            name="eyeball_contact",
        )
    )
    terms.append(
        eyeball_collision.EyeballCollisionLoss.from_gnm(
            gnm_np,
            collision_kind=eyeball_collision.CollisionKind.INTERSECTION,
            weight=1e5,
            name="eyeball_intersection",
        )
    )
    mouth_query_groups = (
        "upper_lip_region",
        "lower_lip_region",
        "left_cheek_region",
        "right_cheek_region",
    )
    available_groups = set(gnm_np.vertex_group_names) | set(
        gnm_np.mesh_component_names
    )
    teeth_groups = (
        (
            ("lower_teeth_and_gums", "lower_teeth"),
            "lower_teeth_intersection",
        ),
        (
            ("upper_teeth_and_gums", "upper_teeth"),
            "upper_teeth_intersection",
        ),
    )
    for candidate_groups, term_name in teeth_groups:
      resolved_group = _resolve_first_group(candidate_groups, available_groups)
      if resolved_group is not None:
        terms.append(
            convex_hull.ConvexHullIntersectionLoss.from_vertex_groups(
                gnm_np,
                hull_group=resolved_group,
                query_groups=mouth_query_groups,
                query_point_count=_DEFAULT_TEETH_QUERY_POINT_COUNT,
                weight=1e8,
                weight_name="teeth_intersection",
                name=term_name,
            )
        )
    present_tongue_groups: list[str] = []
    for group in ("tongue_tip", "tongue_middle", "tongue_back"):
      if group in available_groups:
        present_tongue_groups.append(group)
    if not present_tongue_groups and "tongue" in available_groups:
      present_tongue_groups.append("tongue")
    for group in present_tongue_groups:
      term_name = f"{group}_intersection"
      terms.append(
          convex_hull.ConvexHullIntersectionLoss.from_vertex_groups(
              gnm_np,
              hull_group=group,
              query_groups=mouth_query_groups,
              query_point_count=_DEFAULT_TONGUE_QUERY_POINT_COUNT,
              weight=1e5,
              weight_name="tongue_intersection",
              name=term_name,
          )
      )

  return composite.configure_loss_terms(
      terms,
      disabled_terms=disabled_terms,
      term_overrides=overrides,
      strict_overrides=True,
      strict_disabled_terms=True,
  )


def _default_temporal_joint_weights(
    gnm_np: gnm_numpy.GNM,
) -> tuple[float, ...]:
  """Computes default temporal rotation loss weights per joint."""
  joint_weights: list[float] = []
  for joint_name in gnm_np.joint_names:
    lowered_name = joint_name.lower()
    if "eye" in lowered_name:
      joint_weights.append(0.1)
    elif "jaw" in lowered_name:
      joint_weights.append(1.0)
    else:
      joint_weights.append(10.0)
  return tuple(joint_weights)


def _resolve_first_group(
    candidate_groups: Sequence[str],
    available_groups: set[str],
) -> str | None:
  """Returns the first group from `candidate_groups` in `available_groups`."""
  for group in candidate_groups:
    if group in available_groups:
      return group
  return None
