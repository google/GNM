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

"""Unit tests for animation_signal_postprocessor."""

# pylint: disable=protected-access

from absl.testing import absltest
from absl.testing import parameterized
from gnm.shape.conversion.openxr.pca_to_openxr.postprocessing import animation_signal_postprocessor as asp
import numpy as np

_OpenXRIndex = asp._OpenXRIndex
_NUM_OPENXR_PARAMETERS = asp._MIN_EXPRESSION_DIMENSION
_EYES_CLOSED_L_INDEX = _OpenXRIndex.EYES_CLOSED_L
_EYES_CLOSED_R_INDEX = _OpenXRIndex.EYES_CLOSED_R
_JAW_DROP_INDEX = _OpenXRIndex.JAW_DROP
_LID_TIGHTENER_L_INDEX = _OpenXRIndex.LID_TIGHTENER_L
_LID_TIGHTENER_R_INDEX = _OpenXRIndex.LID_TIGHTENER_R
_LIPS_TOWARD_INDEX = _OpenXRIndex.LIPS_TOWARD
_TONGUE_OUT_INDEX = _OpenXRIndex.TONGUE_OUT
_TONGUE_UP_INDEX = _OpenXRIndex.TONGUE_UP
_TONGUE_DOWN_INDEX = _OpenXRIndex.TONGUE_DOWN


class EyeWinkPostprocessorTest(parameterized.TestCase):

  def test_eye_wink_postprocessor_closes_eyes_no_squint(self):
    postprocessor = asp.EyeWinkPostprocessor()
    expected_eyes_closed_parameters = np.zeros(_NUM_OPENXR_PARAMETERS)
    expected_eyes_closed_parameters[_EYES_CLOSED_R_INDEX] = 1.0
    expected_eyes_closed_parameters[_EYES_CLOSED_L_INDEX] = 1.0

    eyes_closed_parameters = np.zeros(_NUM_OPENXR_PARAMETERS)
    eyes_closed_parameters[_EYES_CLOSED_R_INDEX] = 0.9
    eyes_closed_parameters[_EYES_CLOSED_L_INDEX] = 0.9
    postprocessed_parameter = postprocessor.postprocess(eyes_closed_parameters)

    np.testing.assert_allclose(
        postprocessed_parameter, expected_eyes_closed_parameters, atol=1e-7
    )

  @parameterized.named_parameters(
      dict(testcase_name=f'_iteration_{i}', i=i) for i in range(1, 100)
  )
  def test_eye_wink_postprocessor_closes_eyes_smoothly(self, i):
    postprocessor = asp.EyeWinkPostprocessor(
        eye_close_threshold=0.8, eye_start_closing_threshold=0.7
    )
    num_iterations = 100
    previous_factor = (i - 1) / num_iterations
    factor = i / num_iterations

    eyes_closed_parameters = np.zeros(_NUM_OPENXR_PARAMETERS)
    eyes_closed_parameters[_EYES_CLOSED_R_INDEX] = factor
    eyes_closed_parameters[_EYES_CLOSED_L_INDEX] = factor
    eyes_closed_parameters[_LID_TIGHTENER_R_INDEX] = 1.0
    eyes_closed_parameters[_LID_TIGHTENER_L_INDEX] = 1.0

    previous_eyes_closed_parameters = np.zeros(_NUM_OPENXR_PARAMETERS)
    previous_eyes_closed_parameters[_EYES_CLOSED_R_INDEX] = previous_factor
    previous_eyes_closed_parameters[_EYES_CLOSED_L_INDEX] = previous_factor
    previous_eyes_closed_parameters[_LID_TIGHTENER_R_INDEX] = 1.0
    previous_eyes_closed_parameters[_LID_TIGHTENER_L_INDEX] = 1.0

    previous_postprocessed_parameter = postprocessor.postprocess(
        previous_eyes_closed_parameters
    )
    postprocessed_parameter = postprocessor.postprocess(eyes_closed_parameters)

    with self.subTest('Test right eye close'):
      self.assertGreaterEqual(
          postprocessed_parameter[_EYES_CLOSED_R_INDEX],
          previous_postprocessed_parameter[_EYES_CLOSED_R_INDEX],
      )
    with self.subTest('Test left eye close'):
      self.assertGreaterEqual(
          postprocessed_parameter[_EYES_CLOSED_L_INDEX],
          previous_postprocessed_parameter[_EYES_CLOSED_L_INDEX],
      )

  def test_eye_wink_postprocessor_smoothly_closes_eyes(self):
    postprocessor = asp.EyeWinkPostprocessor(
        eye_close_threshold=0.85, eye_start_closing_threshold=0.75
    )
    eyes_closed_parameters = np.zeros(_NUM_OPENXR_PARAMETERS)
    eyes_closed_parameters[_EYES_CLOSED_R_INDEX] = 0.8
    eyes_closed_parameters[_EYES_CLOSED_L_INDEX] = 0.8
    postprocessed_parameter = postprocessor.postprocess(eyes_closed_parameters)
    with self.subTest('Test right eye value'):
      self.assertGreater(
          postprocessed_parameter[_EYES_CLOSED_R_INDEX],
          eyes_closed_parameters[_EYES_CLOSED_R_INDEX],
      )
    with self.subTest('Test left eye value'):
      self.assertGreater(
          postprocessed_parameter[_EYES_CLOSED_L_INDEX],
          eyes_closed_parameters[_EYES_CLOSED_L_INDEX],
      )

  def test_eye_wink_postprocessor_does_not_affect_small_lid_movement(self):
    postprocessor = asp.EyeWinkPostprocessor(
        eye_close_threshold=0.85, eye_start_closing_threshold=0.75
    )
    eyes_closed_parameters = np.zeros(_NUM_OPENXR_PARAMETERS)
    eyes_closed_parameters[_EYES_CLOSED_R_INDEX] = 0.7
    eyes_closed_parameters[_EYES_CLOSED_L_INDEX] = 0.7
    postprocessed_parameters = postprocessor.postprocess(eyes_closed_parameters)
    np.testing.assert_allclose(
        postprocessed_parameters, eyes_closed_parameters, atol=1e-5
    )

  @parameterized.named_parameters(
      dict(testcase_name=f'_iteration_{i}', i=i) for i in range(11)
  )
  def test_eye_wink_postprocessor_closes_eyes_with_squint(self, i):
    postprocessor = asp.EyeWinkPostprocessor()
    intermediate_steps = 10
    # Linearly interpolate between upper and lower eye lid close combinations.
    factor = i / intermediate_steps
    expected_eye_closed_value = factor + (1.0 - factor) * 0.5
    expected_lid_tightener_value = 1.0 - factor

    expected_eyes_closed_parameters = np.zeros(_NUM_OPENXR_PARAMETERS)
    expected_eyes_closed_parameters[_EYES_CLOSED_R_INDEX] = (
        expected_eye_closed_value
    )
    expected_eyes_closed_parameters[_EYES_CLOSED_L_INDEX] = (
        expected_eye_closed_value
    )
    expected_eyes_closed_parameters[_LID_TIGHTENER_R_INDEX] = (
        expected_lid_tightener_value
    )
    expected_eyes_closed_parameters[_LID_TIGHTENER_L_INDEX] = (
        expected_lid_tightener_value
    )

    # Same expression but with a slightly open eye (eye close reduced to 90 %).
    eyes_almost_closed_parameters = np.zeros(_NUM_OPENXR_PARAMETERS)
    eyes_almost_closed_parameters[_EYES_CLOSED_R_INDEX] = (
        expected_eye_closed_value * 0.9
    )
    eyes_almost_closed_parameters[_EYES_CLOSED_L_INDEX] = (
        expected_eye_closed_value * 0.9
    )
    eyes_almost_closed_parameters[_LID_TIGHTENER_R_INDEX] = (
        expected_lid_tightener_value
    )
    eyes_almost_closed_parameters[_LID_TIGHTENER_L_INDEX] = (
        expected_lid_tightener_value
    )

    postprocessed_parameters = postprocessor.postprocess(
        eyes_almost_closed_parameters
    )
    np.testing.assert_allclose(
        postprocessed_parameters, expected_eyes_closed_parameters, atol=1e-5
    )

  def test_invalid_thresholds_raise_value_error(self):
    with self.assertRaisesRegex(ValueError, 'must be greater than'):
      asp.EyeWinkPostprocessor(
          eye_close_threshold=0.7, eye_start_closing_threshold=0.8
      )


class TonguePostprocessorTest(parameterized.TestCase):

  def test_tongue_postprocessor_jaw_drop_increased_by_tongue_up(self):
    postprocessor = asp.TonguePostprocessor()
    expression_parameters = np.zeros(_NUM_OPENXR_PARAMETERS)
    expression_parameters[_TONGUE_UP_INDEX] = 0.2
    expression_parameters[_JAW_DROP_INDEX] = 0.0
    postprocessed_parameters = postprocessor.postprocess(expression_parameters)
    self.assertGreater(postprocessed_parameters[_JAW_DROP_INDEX], 0.0)

  def test_tongue_postprocessor_tongue_out_reduced_by_low_jaw_drop(self):
    postprocessor = asp.TonguePostprocessor()
    expression_parameters = np.zeros(_NUM_OPENXR_PARAMETERS)
    expression_parameters[_TONGUE_OUT_INDEX] = 0.09
    postprocessed_parameters = postprocessor.postprocess(expression_parameters)
    self.assertAlmostEqual(
        postprocessed_parameters[_TONGUE_OUT_INDEX], 0.0, delta=1e-6
    )

  def test_tongue_postprocessor_tongue_down_reduced_by_low_tongue_out(self):
    postprocessor = asp.TonguePostprocessor()
    expression_parameters = np.zeros(_NUM_OPENXR_PARAMETERS)
    expression_parameters[_TONGUE_DOWN_INDEX] = 0.8
    expression_parameters[_TONGUE_OUT_INDEX] = 0.1
    postprocessed_parameters = postprocessor.postprocess(expression_parameters)
    self.assertLess(postprocessed_parameters[_TONGUE_DOWN_INDEX], 0.1)

  def test_tongue_postprocessor_lips_toward_reduced_by_tongue_out(self):
    postprocessor = asp.TonguePostprocessor()
    expression_parameters = np.zeros(_NUM_OPENXR_PARAMETERS)
    expression_parameters[_JAW_DROP_INDEX] = 0.6
    expression_parameters[_TONGUE_OUT_INDEX] = 0.25
    expression_parameters[_LIPS_TOWARD_INDEX] = 0.9
    postprocessed_parameters = postprocessor.postprocess(expression_parameters)
    self.assertAlmostEqual(
        postprocessed_parameters[_LIPS_TOWARD_INDEX], 0.5, delta=1e-6
    )

  def test_tongue_postprocessor_median_filter(self):
    postprocessor = asp.TonguePostprocessor()
    expression_parameters = np.zeros(_NUM_OPENXR_PARAMETERS)
    # The postprocessor is stateful, so frames are fed in sequence.
    for i in range(8):
      expression_parameters[_TONGUE_OUT_INDEX] = 1.0
      postprocessed_parameters = postprocessor.postprocess(
          expression_parameters
      )
      self.assertAlmostEqual(
          postprocessed_parameters[_TONGUE_OUT_INDEX],
          1.0,
          delta=1e-5,
          msg=f'Iteration {i}',
      )
    # A single 0.0 frame is removed by the median filter.
    expression_parameters[_TONGUE_OUT_INDEX] = 0.0
    postprocessed_parameters = postprocessor.postprocess(expression_parameters)
    self.assertAlmostEqual(
        postprocessed_parameters[_TONGUE_OUT_INDEX], 1.0, delta=1e-5
    )
    expression_parameters[_TONGUE_OUT_INDEX] = 1.0
    postprocessed_parameters = postprocessor.postprocess(expression_parameters)
    self.assertAlmostEqual(
        postprocessed_parameters[_TONGUE_OUT_INDEX], 1.0, delta=1e-5
    )


class SelectiveSmoothingPostprocessorTest(parameterized.TestCase):

  def test_first_frame_is_unchanged(self):
    postprocessor = asp.SelectiveSmoothingPostprocessor()
    expression_parameters = np.linspace(0.0, 1.0, _NUM_OPENXR_PARAMETERS)
    np.testing.assert_array_equal(
        postprocessor.postprocess(expression_parameters),
        expression_parameters,
    )

  def test_smooths_only_mid_range_jaw_drop_and_tongue_out(self):
    postprocessor = asp.SelectiveSmoothingPostprocessor()
    first = np.full(_NUM_OPENXR_PARAMETERS, 0.5)
    second = np.full(_NUM_OPENXR_PARAMETERS, 0.6)
    postprocessor.postprocess(first)

    output = postprocessor.postprocess(second)

    smoothed = [_JAW_DROP_INDEX, _TONGUE_OUT_INDEX]
    others = np.setdiff1d(np.arange(_NUM_OPENXR_PARAMETERS), smoothed)
    np.testing.assert_array_equal(output[others], second[others])
    self.assertTrue(np.all(output[smoothed] > first[smoothed]))
    self.assertTrue(np.all(output[smoothed] < second[smoothed]))

  def test_editing_output_does_not_change_smoothing_history(self):
    postprocessor = asp.SelectiveSmoothingPostprocessor()
    frame = np.full(_NUM_OPENXR_PARAMETERS, 0.5)
    postprocessor.postprocess(frame)
    output = postprocessor.postprocess(frame)

    # Override the jaw for this frame only.
    output[_JAW_DROP_INDEX] = 0.25

    np.testing.assert_allclose(postprocessor.postprocess(frame), frame)

  def test_does_not_smooth_extreme_values(self):
    postprocessor = asp.SelectiveSmoothingPostprocessor()
    first = np.zeros(_NUM_OPENXR_PARAMETERS)
    second = np.ones(_NUM_OPENXR_PARAMETERS)
    postprocessor.postprocess(first)

    np.testing.assert_allclose(postprocessor.postprocess(second), second)


class SingleFrameValidationTest(parameterized.TestCase):

  @parameterized.product(
      postprocessor_cls=(
          asp.EyeWinkPostprocessor,
          asp.TonguePostprocessor,
          asp.SelectiveSmoothingPostprocessor,
      ),
      shape=((64, _NUM_OPENXR_PARAMETERS), (_NUM_OPENXR_PARAMETERS - 1,), ()),
  )
  def test_non_single_frame_input_raises_value_error(
      self, postprocessor_cls, shape
  ):
    postprocessor = postprocessor_cls()

    with self.assertRaisesRegex(ValueError, 'one frame'):
      postprocessor.postprocess(np.zeros(shape))


if __name__ == '__main__':
  absltest.main()
