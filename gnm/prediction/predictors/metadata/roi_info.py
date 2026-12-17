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

"""Metadata definitions for Region of Interest (ROI) crop extraction."""

import dataclasses
import math

from gnm.prediction.predictors.metadata import metadata_base


@dataclasses.dataclass(frozen=True, kw_only=True)
class ROISize(metadata_base.MetadataBase):
  """Pixel dimensions `(width, height)` of an input ROI."""

  width: int
  height: int

  def __post_init__(self) -> None:
    if self.width <= 0 or self.height <= 0:
      raise ValueError(
          'ROISize dimensions must be positive, got'
          f' ({self.width}, {self.height}).'
      )


@dataclasses.dataclass(frozen=True, kw_only=True)
class ROIInfo(metadata_base.MetadataBase):
  """Configuration for Region of Interest (ROI) crop extraction."""

  roi_size: ROISize | None = None
  landmark_definition_for_crop: str | None = None
  expansion_factor: float = 0.0
  use_full_image: bool = False
  crop_to_image: bool = False
  padding_mode: str | None = None

  def __post_init__(self) -> None:
    # Rectangle dimensions scale by `(1.0 + expansion_factor)`, so values
    # `<= -1.0` collapse or invert the crop.
    if (
        not math.isfinite(self.expansion_factor)
        or self.expansion_factor <= -1.0
    ):
      raise ValueError(
          'ROIInfo.expansion_factor must be finite and greater than -1.0,'
          f' got {self.expansion_factor!r}.'
      )
