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

"""Uncertainty-guided video landmark tracker."""

from collections.abc import Sequence
import dataclasses
import logging

from gnm.prediction.predictors import landmarks
from gnm.prediction.predictors.core import rectangle
from gnm.prediction.predictors.core import region_of_interest
from gnm.prediction.predictors.detectors import detector as detector_module
from gnm.prediction.predictors.trackers import tracker
import jaxtyping as jt
import numpy as np
import tqdm.autonotebook as tqdm


@dataclasses.dataclass(frozen=True, kw_only=True)
class LandmarkTracker(tracker.Tracker):
  """Tracks bounding boxes across video frames via landmark uncertainty.

  Attributes:
    model: Probabilistic `LandmarkModel` used for ROI refinement and sigma spike
      filtering.
    detector: `Detector` used to initialize or re-acquire bounding boxes when
      `track_in_video` is not given `boxes_per_frame`.
    refinement_steps: Iterative ROI refinement passes per frame.
    tracking: Whether each frame's landmark ROI seeds the next frame.
    percentile: Sigma percentile monitored for distribution shifts.
    percentile_change_threshold: Relative percentage jump in `percentile` that
      invalidates a frame and resets tracking.
    num_frames_for_past_percentile: Sliding window size of past frames, or
      `None` to include all prior frames.
    num_frames_for_future_percentile: Sliding window size of future frames in
      the backward pass, or `None` to include all subsequent frames.
    tracking_tube_order: Ordering applied to returned `TrackTube` objects.
    verbose: Whether to display a `tqdm` progress bar over video frames.
  """

  model: landmarks.LandmarkModel
  detector: detector_module.Detector
  refinement_steps: int = 2
  tracking: bool = True
  percentile: float = 50.0
  percentile_change_threshold: float = 100.0
  num_frames_for_past_percentile: int | None = None
  num_frames_for_future_percentile: int | None = None

  def track_in_video(
      self,
      video: detector_module.RGBVideo,
      boxes_per_frame: Sequence[tracker.BoxSequence] | None = None,
  ) -> list[tracker.TrackTube]:
    """Tracks bounding boxes across `video` with forward/backward filtering.

    Args:
      video: Input RGB video frames.
      boxes_per_frame: Optional precomputed bounding boxes per frame. When
        given, `detector` is not run, and a frame with no boxes has no
        detection to start tracking from. When `None`, `detector` finds the
        boxes.

    Returns:
      A list containing the ordered `TrackTube`.

    Raises:
      ValueError: If `boxes_per_frame` is provided and its length does not
        equal `len(video)`, or if `model` returns `None` sigmas.
    """
    num_frames = len(video)
    if boxes_per_frame is not None and len(boxes_per_frame) != num_frames:
      raise ValueError(
          f"Length of boxes_per_frame ({len(boxes_per_frame)}) must match"
          f" video length ({num_frames})."
      )
    if num_frames == 0:
      return []

    height, width = video[0].shape[:2]
    tracked_boxes: list[detector_module.BoundingBox | None] = [
        None
    ] * num_frames
    roi: region_of_interest.ROI | None = None
    video_coordinates: np.ndarray | None = None
    video_sigmas: np.ndarray | None = None

    for i, frame in enumerate(
        tqdm.tqdm(
            video,
            disable=not self.verbose,
            desc=f"Tracking across {num_frames} frames",
        )
    ):
      if roi is None:
        # An empty list of precomputed boxes means none were kept for this
        # frame (for example after confidence filtering), so the detector only
        # runs when no boxes were given at all.
        raw_boxes = (
            boxes_per_frame[i]
            if boxes_per_frame is not None
            else self.detector.predict_from_image(frame)
        )
        valid_boxes = [box for box in raw_boxes if box is not None]
        if valid_boxes:
          best_box = max(valid_boxes, key=lambda box: box.confidence)
          roi = self.model.roi_from_box(best_box)
        else:
          logging.warning("No bounding box detected in frame %d", i)
          continue

      if roi.is_source_empty or roi.will_trigger_opencv_error((height, width)):
        roi = None

      predictions = self.model.predict_from_image(
          frame, roi=roi, refinement_steps=self.refinement_steps
      )
      if predictions.normalized_sigmas is None:
        raise ValueError("Model predictions must include normalized_sigmas.")

      frame_coordinates = np.array(
          predictions.image_coordinates[0], dtype=np.float32, copy=True
      )
      # Use ROI-normalized sigmas so confidence and spike checks are invariant
      # to subject scale, image resolution, and model input ROI size.
      frame_sigmas = np.array(
          predictions.normalized_sigmas[0], dtype=np.float32, copy=True
      )

      if video_coordinates is None or video_sigmas is None:
        num_landmarks = frame_coordinates.shape[0]
        sigma_channels = frame_sigmas.shape[1]
        video_coordinates = np.zeros(
            (num_frames, num_landmarks, 2), dtype=np.float32
        )
        video_sigmas = np.full(
            (num_frames, num_landmarks, sigma_channels),
            np.inf,
            dtype=np.float32,
        )

      in_frame = (
          np.all(np.isfinite(frame_coordinates), axis=-1)
          & (frame_coordinates[:, 0] >= 0)
          & (frame_coordinates[:, 0] <= width)
          & (frame_coordinates[:, 1] >= 0)
          & (frame_coordinates[:, 1] <= height)
      )
      start_frame = (
          0
          if self.num_frames_for_past_percentile is None
          else max(0, i - self.num_frames_for_past_percentile)
      )
      previous_sigmas = video_sigmas[start_frame:i]
      percentile_value = (
          float(np.percentile(frame_sigmas[in_frame], self.percentile))
          if np.any(in_frame)
          else float("inf")
      )

      if not np.any(in_frame) or not np.isfinite(percentile_value):
        roi = None
        frame_sigmas[:] = np.inf
        box = None
      else:
        try:
          next_roi = self.model.roi_from_points(
              frame_coordinates,
              image_size=(width, height),
              clip_to_image=self.model.crop_to_image,
          )
        except ValueError:
          roi = None
          frame_sigmas[:] = np.inf
          box = None
        else:
          should_drop_frame = False
          if previous_sigmas.size > 0:
            valid_previous = previous_sigmas[np.isfinite(previous_sigmas)]
            previous_percentile = (
                float(np.percentile(valid_previous, self.percentile))
                if valid_previous.size > 0
                else float("inf")
            )
            should_drop_frame = np.isfinite(previous_percentile) and (
                _sigma_increase_percent(percentile_value, previous_percentile)
                >= self.percentile_change_threshold
            )
          if should_drop_frame:
            roi = None
            frame_sigmas[:] = np.inf
            box = None
          else:
            finite_mask = np.all(np.isfinite(frame_coordinates), axis=-1)
            tight_rectangle = rectangle.Rectangle.from_points(
                frame_coordinates[finite_mask]
            )
            roi = next_roi
            box = bounding_box_from_rectangle_and_sigmas(
                tight_rectangle, frame_sigmas[in_frame]
            )

      frame_sigmas[~in_frame] = np.inf
      tracked_boxes[i] = box
      video_coordinates[i] = frame_coordinates
      video_sigmas[i] = frame_sigmas
      if not self.tracking:
        roi = None

    if video_coordinates is not None and video_sigmas is not None:
      num_future_frames = (
          self.num_frames_for_future_percentile
          if self.num_frames_for_future_percentile is not None
          else num_frames
      )
      for i in range(num_frames - 2, -1, -1):
        end_frame = min(num_frames, i + num_future_frames + 1)
        future_sigmas = video_sigmas[i + 1 : end_frame]
        if not np.any(np.isfinite(future_sigmas)) or not np.any(
            np.isfinite(video_sigmas[i])
        ):
          continue
        future_coordinates = video_coordinates[i + 1 : end_frame]
        future_in_frame = (
            np.all(np.isfinite(future_coordinates), axis=-1)
            & (future_coordinates[..., 0] >= 0)
            & (future_coordinates[..., 0] <= width)
            & (future_coordinates[..., 1] >= 0)
            & (future_coordinates[..., 1] <= height)
        )
        future_valid = (
            np.all(np.isfinite(future_sigmas), axis=-1) & future_in_frame
        )
        if not np.any(future_valid):
          continue
        current_coordinates = video_coordinates[i]
        current_in_frame = (
            np.all(np.isfinite(current_coordinates), axis=-1)
            & (current_coordinates[:, 0] >= 0)
            & (current_coordinates[:, 0] <= width)
            & (current_coordinates[:, 1] >= 0)
            & (current_coordinates[:, 1] <= height)
        )
        current_valid = (
            np.all(np.isfinite(video_sigmas[i]), axis=-1) & current_in_frame
        )
        if not np.any(current_valid):
          continue
        future_percentile = float(
            np.percentile(future_sigmas[future_valid], self.percentile)
        )
        percentile_value = float(
            np.percentile(video_sigmas[i][current_valid], self.percentile)
        )
        if np.isfinite(future_percentile) and (
            _sigma_increase_percent(percentile_value, future_percentile)
            >= self.percentile_change_threshold
        ):
          video_sigmas[i] = np.inf
          tracked_boxes[i] = None

    tube = tracker.TrackTube(id=0, boxes=tracked_boxes)
    return tracker.sort_track_tubes([tube], self.tracking_tube_order)


def bounding_box_from_rectangle_and_sigmas(
    region: rectangle.Rectangle | region_of_interest.ROI,
    sigmas: jt.Float[np.ndarray, "M ..."],
) -> detector_module.BoundingBox:
  """Builds a `BoundingBox` from `region` scored by `1 / (1 + mean_sigma)`."""
  mean_sigma = float(np.mean(sigmas)) if sigmas.size > 0 else float("inf")
  if np.isnan(mean_sigma):
    mean_sigma = float("inf")
  confidence = 1.0 / (1.0 + max(0.0, mean_sigma))
  source_rectangle = (
      region.source_rectangle
      if isinstance(region, region_of_interest.ROI)
      else region
  )
  return detector_module.BoundingBox(
      top_left=source_rectangle.top_left,
      size=source_rectangle.size,
      confidence=confidence,
  )


def _sigma_increase_percent(actual: float, reference: float) -> float:
  """Returns one-sided percentage increase of `actual` above `reference`.

  Returns `0.0` when `actual <= reference`, `float("inf")` when
  `actual > reference` and `reference <= 0.0`, and
  `(actual - reference) / reference * 100.0` otherwise.

  Args:
    actual: Current sigma percentile value.
    reference: Baseline sigma percentile value to compare against.
  """
  if actual <= reference:
    return 0.0
  if reference <= 0.0:
    return float("inf")
  return float((actual - reference) / reference * 100.0)
