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

"""Root inference metadata manifest and task routing definitions."""

import dataclasses
import enum
from typing import ClassVar

from gnm.prediction.predictors.metadata import gmr_metadata
from gnm.prediction.predictors.metadata import landmark_metadata

from gnm.prediction.predictors.metadata import metadata_base
from gnm.prediction.predictors.metadata import roi_info as roi_info_lib


class Task(enum.StrEnum):
  """Supported prediction task types (`TaskMetadata` oneof JSON keys)."""

  LANDMARKS = 'landmarks'
  GMR = 'gmr'


@dataclasses.dataclass(frozen=True, kw_only=True)
class TaskMetadata(metadata_base.MetadataBase):
  """Named task entry wrapping at most one concrete task metadata config."""

  TASK_ONEOF_FIELDS: ClassVar[tuple[str, ...]] = (
      'landmarks',
      'gmr',
  )

  name: str | None = None
  landmarks: landmark_metadata.LandmarkMetadata | None = None
  gmr: gmr_metadata.GMRMetadata | None = None

  def __post_init__(self) -> None:
    if (
        sum(
            1
            for field_name in self.TASK_ONEOF_FIELDS
            if getattr(self, field_name) is not None
        )
        > 1
    ):
      raise ValueError('TaskMetadata may set at most one task field.')


@dataclasses.dataclass(frozen=True, kw_only=True)
class SignatureGroup(metadata_base.MetadataBase):
  """Metadata for one serving signature and its associated task heads."""

  signature_name: str
  required_arguments: tuple[str, ...] = ()
  tasks: tuple[TaskMetadata, ...] = ()


@dataclasses.dataclass(frozen=True, kw_only=True)
class InferenceMetadata(metadata_base.MetadataBase):
  """Root inference metadata manifest for an exported model checkpoint."""

  roi_info: roi_info_lib.ROIInfo
  signatures: tuple[SignatureGroup, ...] = ()
  default_signature: str | None = None
