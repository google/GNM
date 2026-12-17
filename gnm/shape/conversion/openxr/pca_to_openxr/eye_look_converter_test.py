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

from absl.testing import absltest
from absl.testing import parameterized
from gnm.shape.conversion.openxr.pca_to_openxr import eye_look_converter
import numpy as np

# OpenXR expression names in a non-Khronos order with extra names, so the tests
# check that `EyeLookConverter` finds the eye parameters by name.
_EXPRESSION_NAMES = (
    'jaw_drop',
    'eyes_look_up_r',
    'eyes_closed_l',
    'cheek_raiser_l',
    'eyes_look_right_l',
    'eyes_look_down_r',
    'eyes_look_left_l',
    'eyes_closed_r',
    'eyes_look_up_l',
    'mouth_left',
    'eyes_look_left_r',
    'eyes_look_down_l',
    'eyes_look_right_r',
    'tongue_out',
)
_EYE_EXPRESSION_NAMES = (
    'eyes_closed_l',
    'eyes_closed_r',
    'eyes_look_down_l',
    'eyes_look_down_r',
    'eyes_look_left_l',
    'eyes_look_left_r',
    'eyes_look_right_l',
    'eyes_look_right_r',
    'eyes_look_up_l',
    'eyes_look_up_r',
)
_OPENXR_DIMENSION = len(_EXPRESSION_NAMES)
_EYES_CLOSED_L = _EXPRESSION_NAMES.index('eyes_closed_l')
_EYES_CLOSED_R = _EXPRESSION_NAMES.index('eyes_closed_r')
# Output channel order of `_REFERENCE_CASES` expectations.
_CHECKED_INDICES = tuple(
    _EXPRESSION_NAMES.index(name)
    for name in (
        'eyes_look_down_l',
        'eyes_look_up_l',
        'eyes_look_left_l',
        'eyes_look_right_l',
        'eyes_look_down_r',
        'eyes_look_up_r',
        'eyes_look_left_r',
        'eyes_look_right_r',
        'eyes_closed_l',
        'eyes_closed_r',
    )
)
_REFERENCE_CONFIG = dict(
    up_angle_max_deg=20.0,
    down_angle_max_deg=30.0,
    in_angle_max_deg=30.0,
    out_angle_max_deg=40.0,
    eye_close_cutoff=0.5,
)
# (name, left axis-angle degrees, right axis-angle degrees, input eyes closed
# (left, right), expected values at `_CHECKED_INDICES`).
_REFERENCE_CASES = (
    (
        'NoRotationEyesOpen',
        (0, 0, 0),
        (0, 0, 0),
        (0.0, 0.0),
        (0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0.0),
    ),
    (
        'NoRotationEyesClosedUnaffected',
        (0, 0, 0),
        (0, 0, 0),
        (0.5, 0.3),
        (0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0.3),
    ),
    (
        'LookLeftHalfEyesOpen',
        (0, 20, 0),
        (0, 15, 0),
        (0.0, 0.0),
        (0, 0, 0.5, 0, 0, 0, 0.5, 0, 0.0, 0.0),
    ),
    (
        'LookLeftHalfEyesClosed',
        (0, 20, 0),
        (0, 15, 0),
        (1.0, 1.0),
        (0, 0, 0, 0, 0, 0, 0, 0, 1.0, 1.0),
    ),
    (
        'LookLeftFullEyesOpen',
        (0, 40, 0),
        (0, 30, 0),
        (0.0, 0.0),
        (0, 0, 1, 0, 0, 0, 1, 0, 0.0, 0.0),
    ),
    (
        'LookLeftFullEyesOpen075',
        (0, 40, 0),
        (0, 30, 0),
        (0.75, 0.75),
        (0, 0, 0.5, 0, 0, 0, 0.5, 0, 0.75, 0.75),
    ),
    (
        'LookLeftClippedEyesOpen',
        (0, 50, 0),
        (0, 40, 0),
        (0.0, 0.0),
        (0, 0, 1, 0, 0, 0, 1, 0, 0.0, 0.0),
    ),
    (
        'LookRightHalfEyesOpen',
        (0, -15, 0),
        (0, -20, 0),
        (0.0, 0.0),
        (0, 0, 0, 0.5, 0, 0, 0, 0.5, 0.0, 0.0),
    ),
    (
        'LookRightHalfEyesClosed',
        (0, -15, 0),
        (0, -20, 0),
        (1.0, 1.0),
        (0, 0, 0, 0, 0, 0, 0, 0, 1.0, 1.0),
    ),
    (
        'LookRightFullEyesOpen',
        (0, -30, 0),
        (0, -40, 0),
        (0.0, 0.0),
        (0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0),
    ),
    (
        'LookRightFullEyesOpen075',
        (0, -30, 0),
        (0, -40, 0),
        (0.75, 0.75),
        (0, 0, 0, 0.5, 0, 0, 0, 0.5, 0.75, 0.75),
    ),
    (
        'LookRightClippedEyesOpen',
        (0, -40, 0),
        (0, -50, 0),
        (0.0, 0.0),
        (0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0),
    ),
    (
        'LookUpFullHalfEyesOpen',
        (-20, 0, 0),
        (-10, 0, 0),
        (0.0, 0.0),
        (0, 1, 0, 0, 0, 0.5, 0, 0, 0.0, 0.0),
    ),
    (
        'LookUpHalfFullEyesOpen',
        (-10, 0, 0),
        (-20, 0, 0),
        (0.0, 0.0),
        (0, 0.5, 0, 0, 0, 1, 0, 0, 0.0, 0.0),
    ),
    (
        'LookUpClippedEyesOpen',
        (-30, 0, 0),
        (-30, 0, 0),
        (0.0, 0.0),
        (0, 1, 0, 0, 0, 1, 0, 0, 0.0, 0.0),
    ),
    (
        'LookUpFullHalfEyesClosed075Full',
        (-20, 0, 0),
        (-10, 0, 0),
        (0.75, 1.0),
        (0, 0.5, 0, 0, 0, 0, 0, 0, 0.75, 1.0),
    ),
    (
        'LookUpHalfFullEyesClosed05075',
        (-10, 0, 0),
        (-20, 0, 0),
        (0.5, 0.75),
        (0, 0.5, 0, 0, 0, 0.5, 0, 0, 0.5, 0.75),
    ),
    (
        'LookDownFullHalfEyesOpen',
        (30, 0, 0),
        (15, 0, 0),
        (0.0, 0.0),
        (1, 0, 0, 0, 0.5, 0, 0, 0, 0.0, 0.0),
    ),
    (
        'LookDownHalfFullEyesOpen',
        (15, 0, 0),
        (30, 0, 0),
        (0.0, 0.0),
        (0.5, 0, 0, 0, 1, 0, 0, 0, 0.0, 0.0),
    ),
    (
        'LookDownClippedEyesOpen',
        (40, 0, 0),
        (40, 0, 0),
        (0.0, 0.0),
        (1, 0, 0, 0, 1, 0, 0, 0, 0.0, 0.0),
    ),
    (
        'LookDownFullEyesOpenHalf',
        (30, 0, 0),
        (30, 0, 0),
        (0.5, 0.5),
        (1, 0, 0, 0, 1, 0, 0, 0, 0.0, 0.0),
    ),
    (
        'LookDownFullEyesOpen075',
        (30, 0, 0),
        (30, 0, 0),
        (0.75, 0.75),
        (0.5, 0, 0, 0, 0.5, 0, 0, 0, 0.5, 0.5),
    ),
)


def _base_parameters(
    eyes_closed_left: float, eyes_closed_right: float
) -> np.ndarray:
  parameters = np.linspace(0.0, 1.0, num=_OPENXR_DIMENSION, dtype=np.float32)
  parameters[_EYES_CLOSED_L] = eyes_closed_left
  parameters[_EYES_CLOSED_R] = eyes_closed_right
  return parameters


class EyeLookConverterTest(parameterized.TestCase):

  @parameterized.named_parameters(*_REFERENCE_CASES)
  def test_matches_reference_vectors(
      self,
      left_degrees,
      right_degrees,
      eyes_closed,
      expected_values,
  ):
    converter = eye_look_converter.EyeLookConverter(
        _EXPRESSION_NAMES, **_REFERENCE_CONFIG
    )
    parameters = _base_parameters(*eyes_closed)

    result = converter(
        parameters,
        np.deg2rad(left_degrees),
        np.deg2rad(right_degrees),
    )

    self.assertEqual(result.dtype, np.float32)
    np.testing.assert_allclose(
        result[list(_CHECKED_INDICES)], expected_values, atol=1e-6
    )
    unchanged_mask = np.ones(_OPENXR_DIMENSION, dtype=bool)
    unchanged_mask[list(_CHECKED_INDICES)] = False
    np.testing.assert_array_equal(
        result[unchanged_mask], parameters[unchanged_mask]
    )

  @parameterized.named_parameters(
      # Half of each default maximum angle (up 15, down 30, in 30, out 35).
      ('left_up', (-7.5, 0.0, 0.0), (0.0, 0.0, 0.0), 'eyes_look_up_l'),
      ('left_down', (15.0, 0.0, 0.0), (0.0, 0.0, 0.0), 'eyes_look_down_l'),
      ('left_out', (0.0, 17.5, 0.0), (0.0, 0.0, 0.0), 'eyes_look_left_l'),
      ('left_in', (0.0, -15.0, 0.0), (0.0, 0.0, 0.0), 'eyes_look_right_l'),
      ('right_up', (0.0, 0.0, 0.0), (-7.5, 0.0, 0.0), 'eyes_look_up_r'),
      ('right_down', (0.0, 0.0, 0.0), (15.0, 0.0, 0.0), 'eyes_look_down_r'),
      ('right_in', (0.0, 0.0, 0.0), (0.0, 15.0, 0.0), 'eyes_look_left_r'),
      ('right_out', (0.0, 0.0, 0.0), (0.0, -17.5, 0.0), 'eyes_look_right_r'),
  )
  def test_default_parameters(self, left_degrees, right_degrees, name):
    converter = eye_look_converter.EyeLookConverter(_EXPRESSION_NAMES)
    result = converter(
        np.zeros(_OPENXR_DIMENSION, dtype=np.float32),
        np.deg2rad(left_degrees),
        np.deg2rad(right_degrees),
    )
    expected = np.zeros(_OPENXR_DIMENSION)
    expected[_EXPRESSION_NAMES.index(name)] = 0.5
    np.testing.assert_allclose(result, expected, atol=1e-6)

  def test_eyes_closed_reduced_when_looking_down(self):
    converter = eye_look_converter.EyeLookConverter(
        _EXPRESSION_NAMES, eye_close_cutoff=0.4
    )
    result = converter(
        _base_parameters(0.3, 0.6),
        np.deg2rad((15.0, 0.0, 0.0)),
        np.deg2rad((30.0, 0.0, 0.0)),
    )
    # Left: look down 0.5, closed 0.3 - 0.4 * 0.5 = 0.1.
    self.assertAlmostEqual(
        result[_EXPRESSION_NAMES.index('eyes_look_down_l')], 0.5, delta=1e-6
    )
    self.assertAlmostEqual(result[_EYES_CLOSED_L], 0.1, delta=1e-6)
    # Right: damping 1 - 0.2 / 0.6, look down 2 / 3, closed 0.6 - 0.4 * 2 / 3.
    self.assertAlmostEqual(
        result[_EXPRESSION_NAMES.index('eyes_look_down_r')],
        2.0 / 3.0,
        delta=1e-6,
    )
    self.assertAlmostEqual(
        result[_EYES_CLOSED_R], 0.6 - 0.4 * 2.0 / 3.0, delta=1e-6
    )

  def test_eyes_closed_above_one_does_not_invert_look(self):
    converter = eye_look_converter.EyeLookConverter(_EXPRESSION_NAMES)
    parameters = _base_parameters(1.5, 1.5)
    result = converter(
        parameters,
        np.deg2rad((20.0, 20.0, 0.0)),
        np.deg2rad((-10.0, -20.0, 0.0)),
    )
    for side in ('l', 'r'):
      for direction in ('down', 'up', 'left', 'right'):
        name = f'eyes_look_{direction}_{side}'
        self.assertEqual(result[_EXPRESSION_NAMES.index(name)], 0.0, name)
    self.assertAlmostEqual(result[_EYES_CLOSED_L], 1.5, delta=1e-6)
    self.assertAlmostEqual(result[_EYES_CLOSED_R], 1.5, delta=1e-6)

  def test_batched_matches_per_frame(self):
    converter = eye_look_converter.EyeLookConverter(
        _EXPRESSION_NAMES, **_REFERENCE_CONFIG
    )
    random_generator = np.random.default_rng(seed=3)
    parameters = random_generator.uniform(
        size=(2, 3, _OPENXR_DIMENSION)
    ).astype(np.float32)
    left_rotations = random_generator.uniform(-0.6, 0.6, size=(2, 3, 3))
    right_rotations = random_generator.uniform(-0.6, 0.6, size=(2, 3, 3))

    result = converter(parameters, left_rotations, right_rotations)

    self.assertEqual(result.shape, (2, 3, _OPENXR_DIMENSION))
    self.assertEqual(result.dtype, np.float32)
    for index in np.ndindex(2, 3):
      np.testing.assert_allclose(
          result[index],
          converter(
              parameters[index], left_rotations[index], right_rotations[index]
          ),
          atol=1e-7,
      )
    self.assertFalse(np.allclose(result, parameters))

  def test_empty_batch(self):
    converter = eye_look_converter.EyeLookConverter(_EXPRESSION_NAMES)
    result = converter(
        np.zeros((0, _OPENXR_DIMENSION)), np.zeros((0, 3)), np.zeros((0, 3))
    )
    self.assertEqual(result.shape, (0, _OPENXR_DIMENSION))
    self.assertEqual(result.dtype, np.float32)

  def test_input_not_mutated(self):
    converter = eye_look_converter.EyeLookConverter(_EXPRESSION_NAMES)
    parameters = _base_parameters(0.8, 0.2)
    original = parameters.copy()
    left_rotation = np.deg2rad([10.0, -5.0, 0.0])
    right_rotation = np.deg2rad([-5.0, 10.0, 0.0])

    result = converter(parameters, left_rotation, right_rotation)

    np.testing.assert_array_equal(parameters, original)
    self.assertIsNot(result, parameters)
    self.assertFalse(np.array_equal(result, parameters))

  @parameterized.named_parameters(
      ('scalar_parameters', (), (3,), (3,), 'openxr_parameters must have'),
      (
          'too_few_parameters',
          (13,),
          (3,),
          (3,),
          r'\(\*batch_shape, 14\).*\(13,\)',
      ),
      (
          'too_many_parameters',
          (15,),
          (3,),
          (3,),
          r'\(\*batch_shape, 14\).*\(15,\)',
      ),
      ('left_trailing', (14,), (4,), (3,), 'left_eye_rotation must have'),
      ('right_trailing', (14,), (3,), (2,), 'right_eye_rotation must have'),
      ('left_batch', (2, 14), (3,), (2, 3), 'left_eye_rotation must have'),
      ('right_batch', (2, 14), (2, 3), (3, 3), 'right_eye_rotation must have'),
      ('broadcast', (2, 14), (1, 3), (1, 3), r'shape \(2, 3\)'),
  )
  def test_invalid_shapes_raise(
      self, parameters_shape, left_shape, right_shape, message
  ):
    converter = eye_look_converter.EyeLookConverter(_EXPRESSION_NAMES)
    with self.assertRaisesRegex(ValueError, message):
      converter(
          np.zeros(parameters_shape),
          np.zeros(left_shape),
          np.zeros(right_shape),
      )

  @parameterized.parameters(*_EYE_EXPRESSION_NAMES)
  def test_missing_eye_expression_name_raises(self, missing_name):
    expression_names = [
        name for name in _EXPRESSION_NAMES if name != missing_name
    ]
    with self.assertRaisesRegex(
        ValueError, f"missing OpenXR eye expressions: \\['{missing_name}'\\]"
    ):
      eye_look_converter.EyeLookConverter(expression_names)

  def test_missing_names_reported_together(self):
    with self.assertRaisesRegex(
        ValueError, r"\['eyes_closed_l', 'eyes_look_up_r'\]"
    ):
      eye_look_converter.EyeLookConverter(
          ['eyes_closed_r'] + list(_EYE_EXPRESSION_NAMES[2:-1])
      )

  @parameterized.parameters(-0.1, 1.0, 1.5)
  def test_invalid_eye_close_cutoff_raises(self, eye_close_cutoff):
    with self.assertRaisesRegex(ValueError, r'must be in \[0.0, 1.0\)'):
      eye_look_converter.EyeLookConverter(
          _EXPRESSION_NAMES, eye_close_cutoff=eye_close_cutoff
      )

  def test_zero_eye_close_cutoff_accepted(self):
    converter = eye_look_converter.EyeLookConverter(
        _EXPRESSION_NAMES, eye_close_cutoff=0.0
    )
    result = converter(
        _base_parameters(0.5, 0.0),
        np.deg2rad([15.0, 0.0, 0.0]),
        np.zeros(3),
    )
    # Damping 1 - 0.5 / 1, look down 0.5 * 0.5, closed unchanged.
    self.assertAlmostEqual(
        result[_EXPRESSION_NAMES.index('eyes_look_down_l')], 0.25, delta=1e-6
    )
    self.assertAlmostEqual(result[_EYES_CLOSED_L], 0.5, delta=1e-6)

  def test_repr(self):
    self.assertEqual(
        repr(
            eye_look_converter.EyeLookConverter(
                _EXPRESSION_NAMES, down_angle_max_deg=65.0
            )
        ),
        'EyeLookConverter(up_angle_max_deg=15.0, down_angle_max_deg=65.0,'
        ' in_angle_max_deg=30.0, out_angle_max_deg=35.0,'
        ' eye_close_cutoff=0.5)',
    )


if __name__ == '__main__':
  absltest.main()
