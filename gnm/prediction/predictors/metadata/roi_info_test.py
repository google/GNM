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

from collections.abc import Mapping

from absl.testing import absltest
from absl.testing import parameterized
from gnm.prediction.predictors.metadata import roi_info


class ROISizeTest(parameterized.TestCase):

  def test_init_accepts_positive_dimensions(self) -> None:
    roi_size = roi_info.ROISize(width=256, height=320)

    self.assertEqual(roi_size.width, 256)
    self.assertEqual(roi_size.height, 320)
    self.assertIs(type(roi_size.width), int)
    self.assertIs(type(roi_size.height), int)

  @parameterized.named_parameters(
      dict(
          testcase_name='missing_both',
          kwargs={},
          expected_error_regex='width.*height',
      ),
      dict(
          testcase_name='missing_height',
          kwargs={'width': 256},
          expected_error_regex='height',
      ),
      dict(
          testcase_name='missing_width',
          kwargs={'height': 320},
          expected_error_regex='width',
      ),
  )
  def test_init_requires_width_and_height(
      self,
      kwargs: Mapping[str, int],
      expected_error_regex: str,
  ) -> None:
    with self.assertRaisesRegex(TypeError, expected_error_regex):
      roi_info.ROISize(**kwargs)

  @parameterized.named_parameters(
      ('zero_width', {'width': 0, 'height': 256}),
      ('zero_height', {'width': 256, 'height': 0}),
      ('zero_both', {'width': 0, 'height': 0}),
      ('negative_width', {'width': -64, 'height': 256}),
      ('negative_height', {'width': 256, 'height': -64}),
  )
  def test_init_rejects_non_positive_dimensions(
      self, kwargs: Mapping[str, int]
  ) -> None:
    with self.assertRaisesRegex(ValueError, 'must be positive'):
      roi_info.ROISize(**kwargs)


class ROIInfoTest(parameterized.TestCase):

  def test_default_init_populates_non_optional_scalar_defaults(self) -> None:
    info = roi_info.ROIInfo()

    self.assertIsNone(info.roi_size)
    self.assertIsNone(info.landmark_definition_for_crop)
    self.assertEqual(info.expansion_factor, 0.0)
    self.assertIs(type(info.expansion_factor), float)
    self.assertIs(info.use_full_image, False)
    self.assertIs(info.crop_to_image, False)
    self.assertIsNone(info.padding_mode)
    self.assertEqual(
        info.to_proto_json_dict(),
        {
            'expansion_factor': 0.0,
            'use_full_image': False,
            'crop_to_image': False,
        },
    )

  @parameterized.named_parameters(
      ('zero', 0.0),
      ('positive', 0.25),
      ('negative_shrink', -0.2),
      ('near_lower_bound', -0.99),
  )
  def test_init_accepts_valid_expansion_factor(
      self, expansion_factor: float
  ) -> None:
    info = roi_info.ROIInfo(expansion_factor=expansion_factor)

    self.assertEqual(info.expansion_factor, expansion_factor)

  @parameterized.named_parameters(
      ('exact_minus_one', -1.0),
      ('below_minus_one', -2.5),
      ('nan', float('nan')),
      ('positive_inf', float('inf')),
      ('negative_inf', float('-inf')),
  )
  def test_init_rejects_invalid_expansion_factor(
      self, expansion_factor: float
  ) -> None:
    with self.assertRaisesRegex(ValueError, 'finite and greater than -1.0'):
      roi_info.ROIInfo(expansion_factor=expansion_factor)


if __name__ == '__main__':
  absltest.main()
