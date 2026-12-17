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

"""Base tracker definitions and track tube containers."""

import abc
from collections.abc import Sequence
import dataclasses
import enum
import functools
from typing import Self, TypeAlias

from gnm.prediction.predictors.core import npz_io
from gnm.prediction.predictors.detectors import detector as detector_module
import jaxtyping as jt
import numpy as np

BoxSequence: TypeAlias = Sequence[detector_module.BoundingBox | None]


class TrackingTubeOrder(enum.Enum):
  """Ordering policy for returned `TrackTube` sequences.

  Attributes:
    NONE: Preserve original tube order.
    LENGTH: Sort descending by count of non-`None` frame boxes.
    CONFIDENCE: Sort descending by mean valid-box confidence.
  """

  NONE = enum.auto()
  LENGTH = enum.auto()
  CONFIDENCE = enum.auto()


@dataclasses.dataclass(frozen=True, kw_only=True)
class TrackTube:
  """Temporal sequence of per-frame bounding boxes for one tracked target.

  Attributes:
    id: Integer identifier of the tracked target.
    boxes: Per-frame `BoundingBox` or `None` when absent in a frame.
    confidence: Mean confidence over non-`None` boxes (`0.0` if none).
    boxes_xyxy: Float32 array of shape `(T, 4)` (`[0, 0, 0, 0]` when `None`).
    per_box_confidence: Float32 array of shape `(T,)` (`0.0` when `None`).
  """

  id: int
  boxes: BoxSequence

  def __len__(self) -> int:
    return len(self.boxes)

  def to_npz(self, destination: npz_io.NpzDestination) -> None:
    """Serializes `id`, `boxes_xyxy`, `per_box_confidence`, `is_valid`."""
    is_valid = np.asarray([box is not None for box in self.boxes], dtype=bool)
    npz_io.save_npz(
        destination,
        {
            "id": np.asarray(self.id, dtype=np.int32),
            "boxes_xyxy": self.boxes_xyxy,
            "per_box_confidence": self.per_box_confidence,
            "is_valid": is_valid,
        },
    )

  @classmethod
  def from_npz(cls, source: npz_io.NpzSource) -> Self:
    """Deserializes a `TrackTube` from an NPZ source."""
    data = npz_io.load_npz(source)
    tube_id = int(data["id"]) if "id" in data else 0
    boxes_xyxy = np.asarray(data["boxes_xyxy"], dtype=np.float32)
    per_box_confidence = np.asarray(
        data["per_box_confidence"], dtype=np.float32
    )
    if "is_valid" in data:
      is_valid = np.asarray(data["is_valid"], dtype=bool)
    else:
      is_valid = per_box_confidence > 0.0

    boxes: list[detector_module.BoundingBox | None] = []
    for xyxy, box_confidence, valid in zip(
        boxes_xyxy, per_box_confidence, is_valid, strict=True
    ):
      if valid:
        boxes.append(
            detector_module.BoundingBox(
                top_left=xyxy[:2],
                size=xyxy[2:] - xyxy[:2],
                confidence=float(box_confidence),
            )
        )
      else:
        boxes.append(None)
    return cls(id=tube_id, boxes=boxes)

  @property
  def confidence(self) -> float:
    valid_confidences = [
        box.confidence for box in self.boxes if box is not None
    ]
    if not valid_confidences:
      return 0.0
    return float(np.mean(valid_confidences))

  @functools.cached_property
  def boxes_xyxy(self) -> jt.Float32[np.ndarray, "T 4"]:
    output_boxes = np.zeros((len(self), 4), dtype=np.float32)
    for i, box in enumerate(self.boxes):
      if box is not None:
        output_boxes[i] = box.xyxy
    return output_boxes

  @functools.cached_property
  def per_box_confidence(self) -> jt.Float32[np.ndarray, "T"]:
    output_confidences = np.zeros((len(self),), dtype=np.float32)
    for i, box in enumerate(self.boxes):
      if box is not None:
        output_confidences[i] = box.confidence
    return output_confidences


@dataclasses.dataclass(frozen=True, kw_only=True)
class Tracker(abc.ABC):
  """Abstract base class for multi-frame video bounding-box trackers.

  Attributes:
    tracking_tube_order: Ordering applied to returned `TrackTube` objects.
    verbose: Whether to display a `tqdm` progress bar over video frames.
  """

  tracking_tube_order: TrackingTubeOrder = TrackingTubeOrder.CONFIDENCE
  verbose: bool = False

  @abc.abstractmethod
  def track_in_video(
      self,
      video: detector_module.RGBVideo,
      boxes_per_frame: Sequence[BoxSequence] | None = None,
  ) -> list[TrackTube]:
    """Tracks target bounding boxes across `video` frames."""


def sort_track_tubes(
    track_tubes: Sequence[TrackTube],
    tracking_tube_order: TrackingTubeOrder,
) -> list[TrackTube]:
  """Returns `track_tubes` ordered according to `tracking_tube_order`."""
  if tracking_tube_order == TrackingTubeOrder.NONE:
    return list(track_tubes)
  if tracking_tube_order == TrackingTubeOrder.LENGTH:
    return sorted(
        track_tubes,
        key=lambda tube: sum(box is not None for box in tube.boxes),
        reverse=True,
    )
  if tracking_tube_order == TrackingTubeOrder.CONFIDENCE:
    return sorted(
        track_tubes,
        key=lambda tube: tube.confidence,
        reverse=True,
    )
  raise ValueError(f"Unsupported TrackingTubeOrder: {tracking_tube_order}")
