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

"""Multi-scale sliding-window bounding-box detector."""

from collections.abc import Sequence
import dataclasses

from gnm.prediction.predictors import landmarks
from gnm.prediction.predictors.core import rectangle
from gnm.prediction.predictors.core import sliding_window
from gnm.prediction.predictors.detectors import detector
from gnm.prediction.predictors.detectors import nms
import numpy as np


@dataclasses.dataclass(frozen=True, kw_only=True)
class SlidingWindowDetector(detector.Detector):
  """Multi-scale sliding-window detector backed by a `LandmarkModel`.

  Attributes:
    model: Probabilistic `LandmarkModel` whose uncertainty scores windows.
    roi_size_ratios: Scales relative to `min(height, width)` for windows.
    overlap: Fractional overlap in `[0.0, 1.0)` between adjacent windows.
    padding: Fractional out-of-frame padding around the image bounds.
    chunk_size: Batch size passed to `model.predict_from_rois`. When `None`,
      uses `model.batch_size` if static or `DEFAULT_ROI_BATCH_SIZE` otherwise.
    nms_threshold: IoU threshold for non-maximum suppression.
    min_confidence: Minimum confidence threshold for returned boxes.
    top_k: Maximum detections returned per image, or `None` for all.
    verbose: Whether to display a `tqdm` progress bar over image sequences.
  """

  model: landmarks.LandmarkModel
  roi_size_ratios: Sequence[float] = (0.75, 1.0, 1.25)
  overlap: float = 0.8
  padding: float = 0.2
  chunk_size: int | None = None
  nms_threshold: float = 0.1
  min_confidence: float = 0.0
  top_k: int | None = 1

  def __post_init__(self) -> None:
    """Validates `top_k` and normalizes `roi_size_ratios`.

    Raises:
      ValueError: If `top_k` is provided and non-positive.
    """
    if self.top_k is not None and self.top_k <= 0:
      raise ValueError(
          f'top_k must be positive when provided, got {self.top_k}.'
      )
    object.__setattr__(self, 'roi_size_ratios', tuple(self.roi_size_ratios))

  def predict_from_image(
      self, image: detector.RGBImage
  ) -> list[detector.BoundingBox]:
    """Detects bounding boxes in `image` sorted by confidence descending."""
    image_rectangle = rectangle.Rectangle.from_image(image)
    rois = sliding_window.prepare_multiscale_sliding_window_rois(
        search_rectangle=image_rectangle,
        destination_size=self.model.roi_size,
        roi_size_ratios=self.roi_size_ratios,
        overlap=self.overlap,
        padding=self.padding,
    )
    rois = [
        roi
        for roi in rois
        if not roi.will_trigger_opencv_error(image.shape[:2])
    ]
    if not rois:
      return []

    batched_images = np.broadcast_to(image, (len(rois), *image.shape))
    predictions = self.model.predict_from_rois(
        batched_images,
        rois,
        batch_size=self.chunk_size,
    )
    # Score windows using ROI-normalized sigmas so confidence is invariant to
    # window scale, image resolution, and model input ROI size.
    normalized_sigmas = predictions.normalized_sigmas
    if normalized_sigmas is None:
      raise ValueError('Model predictions must include normalized_sigmas.')

    should_crop = self.model.crop_to_image

    boxes: list[detector.BoundingBox] = []
    for roi, window_coordinates, window_sigmas in zip(
        rois, predictions.image_coordinates, normalized_sigmas, strict=True
    ):
      if should_crop:
        in_image = image_rectangle.contains(window_coordinates)
        mean_sigma = (
            float(np.mean(window_sigmas[in_image]))
            if np.any(in_image)
            else float('inf')
        )
      else:
        mean_sigma = float(np.mean(window_sigmas))

      if not np.isfinite(mean_sigma):
        mean_sigma = float('inf')

      confidence = 1.0 / (1.0 + max(mean_sigma, 0.0))
      boxes.append(
          detector.BoundingBox(
              top_left=roi.source_rectangle.top_left,
              size=roi.source_rectangle.size,
              confidence=confidence,
          )
      )

    boxes = [box for box in boxes if box.confidence >= self.min_confidence]
    boxes = nms.nms(boxes, threshold=self.nms_threshold)
    if self.top_k is not None:
      boxes = boxes[: self.top_k]
    return boxes
