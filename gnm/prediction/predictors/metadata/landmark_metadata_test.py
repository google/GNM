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
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
from gnm.prediction.predictors.metadata import landmark_metadata


class LandmarkLinkTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='distinct_positive_indices',
          kwargs={'first': 12, 'second': 34},
          expected=(12, 34),
      ),
      dict(
          testcase_name='zero_first_index',
          kwargs={'first': 0, 'second': 1},
          expected=(0, 1),
      ),
      dict(
          testcase_name='zero_second_index',
          kwargs={'first': 3, 'second': 0},
          expected=(3, 0),
      ),
  )
  def test_init_accepts_non_negative_distinct_indices(
      self,
      kwargs: Mapping[str, int],
      expected: tuple[int, int],
  ) -> None:
    link = landmark_metadata.LandmarkLink(**kwargs)

    self.assertEqual((link.first, link.second), expected)
    self.assertIs(type(link.first), int)
    self.assertIs(type(link.second), int)

  @parameterized.named_parameters(
      dict(
          testcase_name='missing_both',
          kwargs={},
          expected_error_regex='first.*second',
      ),
      dict(
          testcase_name='missing_second_with_zero_first',
          kwargs={'first': 0},
          expected_error_regex='second',
      ),
      dict(
          testcase_name='missing_first_with_zero_second',
          kwargs={'second': 0},
          expected_error_regex='first',
      ),
      dict(
          testcase_name='missing_second_with_positive_first',
          kwargs={'first': 12},
          expected_error_regex='second',
      ),
      dict(
          testcase_name='missing_first_with_positive_second',
          kwargs={'second': 17},
          expected_error_regex='first',
      ),
  )
  def test_init_requires_first_and_second(
      self,
      kwargs: Mapping[str, int],
      expected_error_regex: str,
  ) -> None:
    with self.assertRaisesRegex(TypeError, expected_error_regex):
      landmark_metadata.LandmarkLink(**kwargs)

  @parameterized.named_parameters(
      dict(testcase_name='self_loop_zero', kwargs={'first': 0, 'second': 0}),
      dict(
          testcase_name='self_loop_positive',
          kwargs={'first': 5, 'second': 5},
      ),
      dict(
          testcase_name='negative_first',
          kwargs={'first': -1, 'second': 5},
      ),
      dict(
          testcase_name='negative_second',
          kwargs={'first': 5, 'second': -1},
      ),
      dict(
          testcase_name='negative_both_distinct',
          kwargs={'first': -2, 'second': -1},
      ),
      dict(
          testcase_name='negative_both_equal',
          kwargs={'first': -1, 'second': -1},
      ),
  )
  def test_init_rejects_invalid_indices(
      self,
      kwargs: Mapping[str, int],
  ) -> None:
    with self.assertRaisesRegex(ValueError, 'non-negative and distinct'):
      landmark_metadata.LandmarkLink(**kwargs)


class LandmarkMetadataTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='missing_all',
          kwargs={},
          expected_error_regex='image_key.*coordinates_key.*variances_key',
      ),
      dict(
          testcase_name='missing_image_key',
          kwargs={
              'coordinates_key': 'landmarks.coordinates',
              'variances_key': 'landmarks.variances',
          },
          expected_error_regex='image_key',
      ),
      dict(
          testcase_name='missing_coordinates_key',
          kwargs={
              'image_key': 'color_image',
              'variances_key': 'landmarks.variances',
          },
          expected_error_regex='coordinates_key',
      ),
      dict(
          testcase_name='missing_variances_key',
          kwargs={
              'image_key': 'color_image',
              'coordinates_key': 'landmarks.coordinates',
          },
          expected_error_regex='variances_key',
      ),
  )
  def test_init_requires_image_key_coordinates_key_and_variances_key(
      self,
      kwargs: Mapping[str, Any],
      expected_error_regex: str,
  ) -> None:
    with self.assertRaisesRegex(TypeError, expected_error_regex):
      landmark_metadata.LandmarkMetadata(**kwargs)

  def test_init_defaults_optional_fields_and_preserves_native_int_indices(
      self,
  ) -> None:
    minimal = landmark_metadata.LandmarkMetadata(
        image_key='color_image',
        coordinates_key='landmarks.coordinates',
        variances_key='landmarks.variances',
    )
    populated = landmark_metadata.LandmarkMetadata(
        image_key='color_image',
        coordinates_key='landmarks.coordinates',
        variances_key='landmarks.variances',
        landmark_indices=(0, 5, 17),
        connectivity=(landmark_metadata.LandmarkLink(first=0, second=5),),
    )

    self.assertIsNone(minimal.head_name)
    self.assertEqual(minimal.landmark_indices, ())
    self.assertEqual(minimal.connectivity, ())
    self.assertEqual(
        minimal.to_proto_json_dict(),
        {
            'image_key': 'color_image',
            'coordinates_key': 'landmarks.coordinates',
            'variances_key': 'landmarks.variances',
        },
    )
    self.assertEqual(populated.landmark_indices, (0, 5, 17))
    for index in populated.landmark_indices:
      self.assertIs(type(index), int)


if __name__ == '__main__':
  absltest.main()
