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

"""Non-maximum suppression for 2D bounding boxes."""

from collections.abc import Sequence
import enum

from gnm.prediction.predictors.detectors import detector


class NMSMetric(enum.Enum):
  """Overlap metric used for non-maximum suppression.

  Attributes:
    IOU: Symmetric intersection-over-union (`box.iou(selected_box)`).
    IOS: One-way intersection-over-self (`box.ios(selected_box)`).
  """

  IOU = "iou"
  IOS = "ios"


def nms(
    bounding_boxes: Sequence[detector.BoundingBox],
    threshold: float = 0.1,
    metric: NMSMetric = NMSMetric.IOU,
) -> list[detector.BoundingBox]:
  """Suppresses overlapping boxes, returning survivors by confidence desc.

  Args:
    bounding_boxes: Sequence of bounding boxes to suppress.
    threshold: Overlap threshold above which boxes are suppressed.
    metric: Overlap metric to use (IOU or IOS).

  Returns:
    List of non-overlapping bounding boxes ordered by confidence descending.

  Raises:
    ValueError: If `metric` is not a supported `NMSMetric`.
  """
  match metric:
    case NMSMetric.IOU:
      overlap_fn = detector.BoundingBox.iou
    case NMSMetric.IOS:
      overlap_fn = detector.BoundingBox.ios
    case _:
      raise ValueError(f"Unsupported overlap metric: {metric!r}")

  if not bounding_boxes:
    return []

  sorted_boxes = sorted(bounding_boxes, key=lambda box: box.confidence)
  picked_boxes: list[detector.BoundingBox] = []
  while sorted_boxes:
    selected_box = sorted_boxes.pop(-1)
    picked_boxes.append(selected_box)
    sorted_boxes = [
        box for box in sorted_boxes if overlap_fn(box, selected_box) < threshold
    ]
  return picked_boxes
