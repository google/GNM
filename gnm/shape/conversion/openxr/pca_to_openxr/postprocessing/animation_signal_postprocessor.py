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

"""Postprocessors for OpenXR blendshape animation signals."""

import abc
import collections
import enum
import statistics
from typing import override

import numpy as np


class _OpenXRIndex(enum.IntEnum):
  """Khronos `XR_ANDROID_face_tracking` parameter indices used here."""

  EYES_CLOSED_L = 12
  EYES_CLOSED_R = 13
  JAW_DROP = 24
  LID_TIGHTENER_L = 28
  LID_TIGHTENER_R = 29
  LIPS_TOWARD = 50
  TONGUE_OUT = 63
  TONGUE_UP = 66
  TONGUE_DOWN = 67


_MIN_EXPRESSION_DIMENSION = max(_OpenXRIndex) + 1


def _validate_single_frame(expression_parameters: np.ndarray) -> None:
  """Raises a ValueError unless the input is a single frame of OpenXR weights.

  The postprocessors are stateful per-frame filters, so batched inputs would
  index frames instead of channels.

  Args:
    expression_parameters: The OpenXR animation signals to validate.

  Raises:
    ValueError: If the input is not a 1D array with at least
      `_MIN_EXPRESSION_DIMENSION` entries.
  """
  shape = np.shape(expression_parameters)
  if len(shape) != 1 or shape[0] < _MIN_EXPRESSION_DIMENSION:
    raise ValueError(
        'expression_parameters must be a 1D array with at least'
        f' {_MIN_EXPRESSION_DIMENSION} entries (one frame), got shape {shape}.'
    )


class AnimationSignalPostprocessor(abc.ABC):
  """Interface for postprocessing animation signals."""

  @abc.abstractmethod
  def postprocess(self, expression_parameters: np.ndarray) -> np.ndarray:
    """Post-processes the animation signals according to the implementation.

    Args:
      expression_parameters: The OpenXR animation signals of one frame.

    Returns:
      The postprocessed animation signals.
    """
    raise NotImplementedError


def _open_mouth_for_tongue(
    *,
    output: np.ndarray,
    expression_index: int,
    min_jaw_drop: float,
    low_threshold: float,
    high_threshold: float,
) -> None:
  """Opens the mouth for tongue up or down to avoid lip collisions."""
  if output[_OpenXRIndex.JAW_DROP] < min_jaw_drop and (
      output[_OpenXRIndex.TONGUE_OUT] > low_threshold
      or output[expression_index] > low_threshold
  ):
    t = (
        max(output[expression_index], output[_OpenXRIndex.TONGUE_OUT])
        - low_threshold
    ) / (high_threshold - low_threshold)
    t = np.clip(t, 0.0, 1.0)
    output[_OpenXRIndex.JAW_DROP] = max(
        output[_OpenXRIndex.JAW_DROP],
        t * min_jaw_drop + (1.0 - t) * output[_OpenXRIndex.JAW_DROP],
    )


def _apply_openxr_tongue_rules(input_params: np.ndarray) -> np.ndarray:
  """Applies the advanced OpenXR tongue rules."""
  modified_params = input_params.copy()
  k_max_tongue_out_for_lips_toward = 0.5
  k_min_jaw_drop_for_tongue_out = 0.3
  k_min_jaw_drop_for_tongue_down = 0.45
  k_min_jaw_drop_for_tongue_up = 0.55
  k_min_tongue_down_low_threshold = 0.15
  k_min_tongue_down_high_threshold = 0.3
  k_min_tongue_up_low_threshold = 0.1
  k_min_tongue_up_high_threshold = 0.25

  # The following helper function modifies the array in-place.
  _open_mouth_for_tongue(
      output=modified_params,
      expression_index=_OpenXRIndex.TONGUE_DOWN,
      min_jaw_drop=k_min_jaw_drop_for_tongue_down,
      low_threshold=k_min_tongue_down_low_threshold,
      high_threshold=k_min_tongue_down_high_threshold,
  )
  _open_mouth_for_tongue(
      output=modified_params,
      expression_index=_OpenXRIndex.TONGUE_UP,
      min_jaw_drop=k_min_jaw_drop_for_tongue_up,
      low_threshold=k_min_tongue_up_low_threshold,
      high_threshold=k_min_tongue_up_high_threshold,
  )

  # Indices for clarity.
  tongue_out_idx = _OpenXRIndex.TONGUE_OUT
  jaw_drop_idx = _OpenXRIndex.JAW_DROP
  tongue_down_idx = _OpenXRIndex.TONGUE_DOWN
  tongue_up_idx = _OpenXRIndex.TONGUE_UP
  lips_toward_idx = _OpenXRIndex.LIPS_TOWARD

  # Calculate new values based on modified_params.
  current_tongue_out = modified_params[tongue_out_idx]
  current_jaw_drop = modified_params[jaw_drop_idx]
  current_tongue_down = modified_params[tongue_down_idx]
  current_tongue_up = modified_params[tongue_up_idx]
  current_lips_toward = modified_params[lips_toward_idx]

  # Step 1: Clamp TONGUE_OUT based on JAW_DROP.
  new_tongue_out = min(
      current_jaw_drop / k_min_jaw_drop_for_tongue_out,
      current_tongue_out,
  )

  # Step 2: Clamp TONGUE_DOWN based on the new TONGUE_OUT.
  new_tongue_down = min(
      current_tongue_down,
      new_tongue_out * new_tongue_out,
  )

  # Step 3: Clamp TONGUE_UP based on the new TONGUE_OUT.
  new_tongue_up = min(
      current_tongue_up,
      new_tongue_out * new_tongue_out,
  )

  # Step 4: Clamp LIPS_TOWARD based on the new TONGUE_OUT.
  new_lips_toward = min(
      current_lips_toward,
      max(
          0.0,
          1.0 - new_tongue_out / k_max_tongue_out_for_lips_toward,
      ),
  )

  # Create the final output array, applying all calculated new values.
  output = modified_params.copy()
  output[tongue_out_idx] = new_tongue_out
  output[tongue_down_idx] = new_tongue_down
  output[tongue_up_idx] = new_tongue_up
  output[lips_toward_idx] = new_lips_toward

  return output


def _interpolate_eye_close(
    *,
    eye_closed: float,
    lid_tightener: float,
    eye_close_threshold: float,
    eye_start_closing_threshold: float,
) -> float:
  """Interpolates the eye close value towards the fully closed value."""
  eye_wink = min(1.0, eye_closed + lid_tightener * 0.5)
  if eye_wink > eye_close_threshold:
    return 1.0 - lid_tightener * 0.5
  elif eye_wink > eye_start_closing_threshold:
    interpolating_factor = (eye_wink - eye_start_closing_threshold) / (
        eye_close_threshold - eye_start_closing_threshold
    )
    fully_closed_value = 1.0 - lid_tightener * 0.5
    return eye_closed * (1.0 - interpolating_factor) + (
        fully_closed_value * interpolating_factor
    )
  return eye_closed


def _apply_eye_wink_rules(
    *,
    input_params: np.ndarray,
    eye_close_threshold: float,
    eye_start_closing_threshold: float,
) -> np.ndarray:
  """Applies the eye wink closing rules."""
  eye_closed_left = input_params[_OpenXRIndex.EYES_CLOSED_L]
  eye_closed_right = input_params[_OpenXRIndex.EYES_CLOSED_R]
  lid_tightener_left = input_params[_OpenXRIndex.LID_TIGHTENER_L]
  lid_tightener_right = input_params[_OpenXRIndex.LID_TIGHTENER_R]

  new_eye_closed_left = _interpolate_eye_close(
      eye_closed=eye_closed_left,
      lid_tightener=lid_tightener_left,
      eye_close_threshold=eye_close_threshold,
      eye_start_closing_threshold=eye_start_closing_threshold,
  )
  new_eye_closed_right = _interpolate_eye_close(
      eye_closed=eye_closed_right,
      lid_tightener=lid_tightener_right,
      eye_close_threshold=eye_close_threshold,
      eye_start_closing_threshold=eye_start_closing_threshold,
  )

  output_parameters = input_params.copy()
  output_parameters[_OpenXRIndex.EYES_CLOSED_L] = new_eye_closed_left
  output_parameters[_OpenXRIndex.EYES_CLOSED_R] = new_eye_closed_right
  return output_parameters


_TONGUE_OUT_MEDIAN_FILTER_SIZE = 9


class TonguePostprocessor(AnimationSignalPostprocessor):
  """A postprocessor for fixing tongue interactions in animation signals."""

  def __init__(self) -> None:
    self._previous_tongue_out = collections.deque(
        maxlen=_TONGUE_OUT_MEDIAN_FILTER_SIZE
    )

  def __repr__(self) -> str:
    return f'{self.__class__.__name__}()'

  @override
  def postprocess(self, expression_parameters: np.ndarray) -> np.ndarray:
    _validate_single_frame(expression_parameters)
    output = expression_parameters.copy()
    self._previous_tongue_out.append(
        expression_parameters[_OpenXRIndex.TONGUE_OUT]
    )

    if len(self._previous_tongue_out) >= 3:
      output[_OpenXRIndex.TONGUE_OUT] = statistics.median(
          self._previous_tongue_out
      )

    return _apply_openxr_tongue_rules(output)


class SelectiveSmoothingPostprocessor(AnimationSignalPostprocessor):
  """A postprocessor for smoothing out selected jittery expressions."""

  def __init__(self) -> None:
    self._previous_expression_parameters: np.ndarray | None = None

  @override
  def postprocess(self, expression_parameters: np.ndarray) -> np.ndarray:
    _validate_single_frame(expression_parameters)
    if self._previous_expression_parameters is None:
      self._previous_expression_parameters = expression_parameters.copy()
      return expression_parameters.copy()

    # A list (not a tuple) so NumPy treats it as fancy indexing on axis 0.
    mid_range_smoothing_indices = [
        _OpenXRIndex.JAW_DROP,
        _OpenXRIndex.TONGUE_OUT,
    ]
    max_smoothing_factor = 0.8
    momentum_factor = 0.75

    curr = expression_parameters[mid_range_smoothing_indices]
    prev = self._previous_expression_parameters[mid_range_smoothing_indices]

    term1 = np.abs(0.5 - curr)
    term2 = np.abs(0.5 - prev)
    term3 = momentum_factor * np.abs(0.5 - (prev + curr) / 2.0)

    inner_max = np.maximum(term1, np.maximum(term2, term3))
    clamped_inner_max = np.clip(2.0 * inner_max, 0.0, 1.0)
    weight = (1.0 - clamped_inner_max) ** 2

    smooth_factor = weight * max_smoothing_factor
    smoothed_values = prev * smooth_factor + curr * (1.0 - smooth_factor)

    output_parameters = expression_parameters.copy()
    output_parameters[mid_range_smoothing_indices] = smoothed_values

    self._previous_expression_parameters = output_parameters.copy()
    return output_parameters

  def __repr__(self) -> str:
    return f'{self.__class__.__name__}()'


class EyeWinkPostprocessor(AnimationSignalPostprocessor):
  """A postprocessor for adjusting eye wink to ensure full closure."""

  def __init__(
      self,
      *,
      eye_close_threshold: float = 0.80,
      eye_start_closing_threshold: float = 0.70,
  ) -> None:
    if eye_close_threshold <= eye_start_closing_threshold:
      raise ValueError(
          f'{eye_close_threshold=} must be greater than '
          f'{eye_start_closing_threshold=}'
      )
    self._eye_close_threshold = eye_close_threshold
    self._eye_start_closing_threshold = eye_start_closing_threshold

  @override
  def postprocess(self, expression_parameters: np.ndarray) -> np.ndarray:
    _validate_single_frame(expression_parameters)
    return _apply_eye_wink_rules(
        input_params=expression_parameters,
        eye_close_threshold=self._eye_close_threshold,
        eye_start_closing_threshold=self._eye_start_closing_threshold,
    )

  def __repr__(self) -> str:
    return (
        f'{self.__class__.__name__}(eye_close_threshold='
        f'{self._eye_close_threshold},'
        f' eye_start_closing_threshold={self._eye_start_closing_threshold})'
    )
