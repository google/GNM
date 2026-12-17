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

"""Metadata definitions for 3D GNM Mesh Regression (GMR) heads."""

import dataclasses
import enum

from gnm import gnm_specs as gnm_specs_lib
from gnm.prediction.predictors.metadata import metadata_base
from gnm.shape import gnm_shape_specs
from gnm.shape import gnm_shape_specs_utils


class RotationRepresentation(enum.StrEnum):
  """3D rotation representation produced by a GMR model head."""

  ROTMATS = 'ROTMATS'
  SIXD = 'SIXD'
  AXIS_ANGLE = 'AXIS_ANGLE'


@dataclasses.dataclass(frozen=True, kw_only=True)
class GMRMetadata(metadata_base.MetadataBase):
  """Metadata for a 3D GNM Mesh Regression (GMR) head.

  Attributes:
    gnm_shape_version: Full `major.minor` target GNM Shape version (required).
    gnm_shape_variant: Target GNM Shape variant (required).
    rotation_representation: 3D rotation encoding produced by the model head.
    head_name: Name of the prediction head.
    image_key: Input image tensor key (required).
    identity_key: Output tensor key for identity parameters.
    rotations_key: Output tensor key for joint rotation parameters.
    translation_key: Output tensor key for root translation parameters.
    expression_key: Output tensor key for expression parameters.
  """

  gnm_shape_version: gnm_shape_specs.GNMShapeVersion
  gnm_shape_variant: gnm_shape_specs.GNMShapeVariant
  rotation_representation: RotationRepresentation | None = None
  head_name: str | None = None
  image_key: str
  identity_key: str = 'identity'
  rotations_key: str = 'rotations'
  translation_key: str = 'translation'
  expression_key: str = 'expression'

  @property
  def gnm_major_version(self) -> gnm_specs_lib.GNMMajorVersion:
    """Major version of the target GNM model."""
    return gnm_shape_specs_utils.full_version_to_major(self.gnm_shape_version)
