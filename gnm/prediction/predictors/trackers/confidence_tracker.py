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

"""Confidence-based tracker selecting highest confidence detections."""

from collections.abc import Sequence
import dataclasses

from gnm.prediction.predictors.detectors import detector as detector_module
from gnm.prediction.predictors.trackers import tracker


@dataclasses.dataclass(frozen=True, kw_only=True)
class ConfidenceTracker(tracker.Tracker):
  """Single-track tube builder selecting the highest-confidence box per frame.

  Attributes:
    detector: Optional fallback `Detector` used when `boxes_per_frame` is
      `None`.
    tracking_tube_order: Ordering applied to returned `TrackTube` objects.
    verbose: Whether to display a `tqdm` progress bar over video frames.
  """

  detector: detector_module.Detector | None = None

  def track_in_video(
      self,
      video: detector_module.RGBVideo,
      boxes_per_frame: Sequence[tracker.BoxSequence] | None = None,
  ) -> list[tracker.TrackTube]:
    """Builds a single `TrackTube` from top-confidence per-frame boxes.

    Args:
      video: Input RGB video frames.
      boxes_per_frame: Optional precomputed bounding boxes per frame.

    Returns:
      A list containing the ordered `TrackTube`.

    Raises:
      ValueError: If both `boxes_per_frame` and `self.detector` are `None`,
        or if `boxes_per_frame` length does not match `len(video)`.
    """
    if boxes_per_frame is not None and len(boxes_per_frame) != len(video):
      raise ValueError(
          f"Length of boxes_per_frame ({len(boxes_per_frame)}) must match"
          f" video length ({len(video)})."
      )
    if boxes_per_frame is None:
      if self.detector is None:
        raise ValueError("Either boxes_per_frame or detector must be provided.")
      if len(video) == 0:
        return []
      boxes_per_frame = self.detector.predict_from_video(video)
    elif len(video) == 0:
      return []

    selected_boxes: list[detector_module.BoundingBox | None] = []
    for boxes in boxes_per_frame:
      valid_boxes = [box for box in boxes if box is not None]
      selected_boxes.append(
          max(valid_boxes, key=lambda box: box.confidence)
          if valid_boxes
          else None
      )
    tube = tracker.TrackTube(id=0, boxes=selected_boxes)
    return tracker.sort_track_tubes([tube], self.tracking_tube_order)
