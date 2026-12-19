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

"""Single-subject detector that zooms from a full image to a tight box."""

import dataclasses
import logging
import math
from typing import override

from gnm.prediction.predictors import landmarks
from gnm.prediction.predictors.core import rectangle
from gnm.prediction.predictors.core import region_of_interest
from gnm.prediction.predictors.detectors import detector
import numpy as np

_MIN_LANDMARKS_FOR_BOX = 2
_INITIAL_EXPANSION_FACTOR = 0.0
_MIN_BOX_SIZE = 1.0


@dataclasses.dataclass(frozen=True, kw_only=True)
class IterativeDetector(detector.Detector):
  """Single-subject detector that refines a bounding box in repeated passes.

  Detection starts from an unexpanded ROI over the full image. On each pass,
  the detector runs `model` to predict 2D landmarks and wraps them in a tight
  `BoundingBox`. It then expands that box by `model.roi_expansion_factor` to
  build the next ROI.

  Iteration stops after `max_prediction_steps` passes, or once consecutive
  boxes reach `convergence_iou` IoU.

  Attributes:
    model: `LandmarkModel` used to predict 2D landmarks and uncertainties.
    max_prediction_steps: Maximum passes to run per image (`>= 1`). Defaults to
      `3`.
    convergence_iou: IoU threshold in `(0.0, 1.0]` for stopping early. Set to
      `None` to always run `max_prediction_steps` passes. Defaults to `0.95`.
    verbose: Whether to display a `tqdm` progress bar over image sequences.
      Defaults to `False`.
  """

  model: landmarks.LandmarkModel
  max_prediction_steps: int = 3
  convergence_iou: float | None = 0.95

  def __post_init__(self) -> None:
    """Validates `max_prediction_steps` and `convergence_iou`.

    Raises:
      ValueError: If `max_prediction_steps` or `convergence_iou` is outside its
        valid range.
    """
    if (
        isinstance(self.max_prediction_steps, bool)
        or not isinstance(self.max_prediction_steps, int)
        or self.max_prediction_steps < 1
    ):
      raise ValueError(
          'max_prediction_steps must be an integer >= 1, got'
          f' {self.max_prediction_steps!r}.'
      )
    if self.convergence_iou is not None and (
        isinstance(self.convergence_iou, (bool, np.bool_))
        or not math.isfinite(self.convergence_iou)
        or not (0.0 < self.convergence_iou <= 1.0)
    ):
      raise ValueError(
          'convergence_iou must be finite and in (0.0, 1.0] when provided, got'
          f' {self.convergence_iou!r}.'
      )

  @override
  def predict_from_image(
      self, image: detector.RGBImage
  ) -> list[detector.BoundingBox]:
    """Detects at most one bounding box in `image`.

    Args:
      image: Non-empty uint8 RGB image with shape `(H, W, 3)`.

    Returns:
      A list with one tight `BoundingBox`, or an empty list when detection
      fails. The box is clipped to `image` when `model.crop_to_image` is
      `True`. Detection returns an empty list if landmarks collapse below 1
      pixel, fall outside `image`, have `NaN` sigmas, or produce a box with an
      invalid ROI.

    Raises:
      ValueError: If `image` is empty or does not have uint8 shape `(H, W, 3)`,
        or if `normalized_sigmas` are missing or negative.
      region_of_interest.OpenCVImageSizeTooLargeError: If the image or a
        predicted box's ROI exceeds OpenCV size limits.
    """
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
      raise ValueError(
          'Expected uint8 RGB image with shape (H, W, 3), got shape'
          f' {image.shape} and dtype {image.dtype}.'
      )
    if image.shape[0] == 0 or image.shape[1] == 0:
      raise ValueError(f'Expected non-empty image, got shape {image.shape}.')

    image_rectangle = rectangle.Rectangle.from_image(image)

    current_roi = region_of_interest.ROI.from_image(
        image,
        self.model.roi_size,
        _INITIAL_EXPANSION_FACTOR,
        framing_policy=self.model.roi_framing_policy,
    )
    image_height_width = (int(image.shape[0]), int(image.shape[1]))
    if current_roi.will_trigger_opencv_error(image_height_width):
      raise region_of_interest.OpenCVImageSizeTooLargeError(
          'Initial ROI exceeds OpenCV size limits: image (H, W) ='
          f' {image_height_width}, source rectangle ='
          f' {current_roi.source_rectangle}, destination size ='
          f' {current_roi.destination_rectangle.size}.'
      )

    previous_box: detector.BoundingBox | None = None

    for step in range(self.max_prediction_steps):
      predictions = self.model.predict_from_rois(
          [image],
          [current_roi],
          refinement_steps=0,
      )
      normalized_sigmas = predictions.normalized_sigmas
      if normalized_sigmas is None:
        raise ValueError('Model predictions must include normalized_sigmas.')

      current_box = _extract_tight_box(
          image_coordinates=predictions.image_coordinates[0],
          normalized_sigmas=normalized_sigmas[0],
          image_rectangle=image_rectangle,
          crop_to_image=self.model.crop_to_image,
      )
      if current_box is None:
        logging.debug(
            'IterativeDetector step %d produced degenerate, NaN-sigma, or'
            ' off-image landmarks.',
            step,
        )
        return []

      # Expanding a finite box can overflow float32. Let the ROI validity
      # check below reject it even when callers enable NumPy exceptions.
      with np.errstate(over='ignore', invalid='ignore'):
        next_roi = self.model.roi_from_box(current_box)
      if not _is_valid_refinement_roi(next_roi, image_height_width):
        logging.warning(
            'IterativeDetector stopping at step %d: invalid or oversized ROI'
            ' %s.',
            step,
            next_roi.source_rectangle,
        )
        return []

      if previous_box is not None and self.convergence_iou is not None:
        box_iou = previous_box.iou(current_box)
        if box_iou >= self.convergence_iou:
          logging.debug(
              'IterativeDetector converged at step %d (IoU=%.4f >= %.4f,'
              ' confidence=%.4f).',
              step,
              box_iou,
              self.convergence_iou,
              current_box.confidence,
          )
          previous_box = current_box
          break

      previous_box = current_box
      current_roi = next_roi

    assert previous_box is not None
    logging.debug(
        'IterativeDetector returning box (size=(%.1f, %.1f), confidence=%.4f).',
        previous_box.width,
        previous_box.height,
        previous_box.confidence,
    )
    return [previous_box]


def _is_valid_refinement_roi(
    roi: region_of_interest.ROI,
    image_height_width: tuple[int, int],
) -> bool:
  """Returns whether a refinement ROI can be extracted from the image.

  Args:
    roi: Candidate `ROI` derived from a predicted bounding box.
    image_height_width: Source image `(height, width)` in pixels.

  Returns:
    `True` if `roi` is valid, has finite transforms, and passes OpenCV size
    checks; `False` if `roi` fails validation, has non-finite transforms, or
    collapses to zero or fewer pixels when prescaled.

  Raises:
    region_of_interest.OpenCVImageSizeTooLargeError: If `roi` exceeds OpenCV
      size limits without collapsing to an empty image during prescaling.
  """
  try:
    roi.validate()
  except ValueError:
    return False
  with np.errstate(over='ignore', invalid='ignore'):
    transforms_finite = bool(
        math.isfinite(roi.roi_scale)
        and np.all(np.isfinite(roi.source_to_roi_transform))
        and np.all(np.isfinite(roi.roi_to_source_transform))
    )
  if not transforms_finite:
    return False
  if not roi.will_trigger_opencv_error(image_height_width):
    return True

  # Prescale collapse (<= 0 px) reflects a divergent model prediction, whereas
  # image dimensions >= SHRT_MAX are caller input errors and must fail fast.
  if roi.will_prescale_to_empty(image_height_width):
    return False
  raise region_of_interest.OpenCVImageSizeTooLargeError(
      'Refinement ROI exceeds OpenCV size limits: image (H, W) ='
      f' {image_height_width}, source rectangle = {roi.source_rectangle},'
      f' destination size = {roi.destination_rectangle.size}.'
  )


def _extract_tight_box(
    *,
    image_coordinates: np.ndarray,
    normalized_sigmas: np.ndarray,
    image_rectangle: rectangle.Rectangle,
    crop_to_image: bool,
) -> detector.BoundingBox | None:
  """Computes a validated tight `BoundingBox` from image-space landmarks.

  Args:
    image_coordinates: Predicted 2D `(x, y)` landmarks with shape `(N, 2)`.
    normalized_sigmas: Per-landmark uncertainties aligned with
      `image_coordinates`.
    image_rectangle: Bounds of the source image.
    crop_to_image: Whether to clip landmarks to `image_rectangle` and score only
      in-frame landmarks.

  Returns:
    A tight `BoundingBox`, or `None` if fewer than two landmarks are finite, no
    finite landmark lies inside `image_rectangle` when `crop_to_image` is
    `True`, any scored sigma is `NaN`, or the resulting box has non-finite
    coordinates or size, is smaller than 1 pixel on either side, or does not
    intersect `image_rectangle`.

  Raises:
    ValueError: If any entry in `normalized_sigmas` is negative.
  """
  # Negative sigmas (including -inf) violate the non-negative uncertainty
  # contract anywhere in the prediction tensor and fail fast.
  if np.any(normalized_sigmas < 0.0):
    raise ValueError(
        'normalized_sigmas must be non-negative, got minimum value'
        f' {float(np.nanmin(normalized_sigmas))!r}.'
    )

  finite_coordinates = np.all(np.isfinite(image_coordinates), axis=-1)
  if int(np.count_nonzero(finite_coordinates)) < _MIN_LANDMARKS_FOR_BOX:
    return None

  valid_coordinates = image_coordinates[finite_coordinates]
  valid_sigmas = normalized_sigmas[finite_coordinates]

  if crop_to_image:
    in_image = image_rectangle.contains(valid_coordinates)
    # Require at least one in-frame landmark before clipping so landmarks on
    # opposite sides outside the image cannot collapse into a phantom
    # full-image box.
    if not np.any(in_image):
      return None
    box_points = np.clip(
        valid_coordinates,
        (0.0, 0.0),
        (image_rectangle.width, image_rectangle.height),
    )
    scored_sigmas = valid_sigmas[in_image]
  else:
    box_points = valid_coordinates
    scored_sigmas = valid_sigmas

  # NaN sigmas among scored landmarks drop the detection; +inf naturally maps
  # to confidence 0.0. Accumulate in float64 to avoid float32 sum overflow.
  if np.any(np.isnan(scored_sigmas)):
    return None
  confidence = 1.0 / (1.0 + float(np.mean(scored_sigmas, dtype=np.float64)))

  box = detector.BoundingBox.from_points(box_points, confidence=confidence)
  if (
      not np.all(np.isfinite(box.top_left))
      or not np.all(np.isfinite(box.size))
      or box.width < _MIN_BOX_SIZE
      or box.height < _MIN_BOX_SIZE
      or image_rectangle.intersection(box).is_empty
  ):
    return None
  return box
