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

"""Metadata definitions for 2D landmark regression heads."""

import dataclasses

from gnm.prediction.predictors.metadata import metadata_base


@dataclasses.dataclass(frozen=True, kw_only=True)
class LandmarkLink(metadata_base.MetadataBase):
  """Undirected edge connecting two landmark indices."""

  first: int
  second: int

  def __post_init__(self) -> None:
    if self.first < 0 or self.second < 0 or self.first == self.second:
      raise ValueError(
          'LandmarkLink indices must be non-negative and distinct, got'
          f' ({self.first}, {self.second}).'
      )


@dataclasses.dataclass(frozen=True, kw_only=True)
class LandmarkMetadata(metadata_base.MetadataBase):
  """Metadata for a landmark regression head.

  Attributes:
    image_key: The input image key.
    coordinates_key: The key of the landmark coordinates in the model output.
    variances_key: The key of the landmark variances in the model output.
    head_name: The name of the head.
    landmark_indices: The indices of the landmarks predicted by the model in
      dense GNM.
    connectivity: The connectivity of the landmarks predicted by the model.
  """

  image_key: str
  coordinates_key: str
  variances_key: str
  head_name: str | None = None
  landmark_indices: tuple[int, ...] = ()
  connectivity: tuple[LandmarkLink, ...] = ()
