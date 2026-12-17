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
from gnm.prediction.predictors.core import camera
from gnm.prediction.predictors.core import rectangle
from gnm.prediction.predictors.core import region_of_interest
import numpy as np


def _make_roi(
    top_left: tuple[float, float],
    size: tuple[float, float],
    roi_size: tuple[int, int] = (100, 200),
) -> region_of_interest.ROI:
  return region_of_interest.ROI(
      source_rectangle=rectangle.Rectangle(top_left=top_left, size=size),
      destination_rectangle=rectangle.Rectangle(size=roi_size),
  )


class PinholeIntrinsicsTest(parameterized.TestCase):

  def test_from_image_sizes_and_crop_match_expected_intrinsics(self):
    # 400x300 (W x H) image -> diagonal = hypot(400, 300) = 500.0,
    # focal_length = 500.0 / (2 * tan(30 deg)), center = (200, 150).
    intrinsics = camera.PinholeIntrinsics.from_image_sizes([(400, 300)] * 2)
    self.assertEqual(intrinsics.camera_to_image.shape, (2, 3, 3))
    self.assertEqual(intrinsics.camera_to_image.dtype, np.float32)

    focal_length = float(500.0 / (2.0 * np.tan(np.deg2rad(30.0))))
    expected_camera_to_image = np.array(
        [
            [focal_length, 0.0, 200.0],
            [0.0, focal_length, 150.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(
        intrinsics.camera_to_image[0], expected_camera_to_image
    )
    np.testing.assert_allclose(
        intrinsics.camera_to_image[1], expected_camera_to_image
    )

    # ROI 1: top_left (50, 25), 200x200 -> ROI (100, 200), scale = (0.5, 1.0)
    # ROI 2: top_left (0, 0), 400x300 -> ROI (100, 200)
    rois = [
        _make_roi(top_left=(50.0, 25.0), size=(200.0, 200.0)),
        _make_roi(top_left=(0.0, 0.0), size=(400.0, 300.0)),
    ]
    cropped = intrinsics.crop(rois)
    self.assertEqual(cropped.camera_to_image.shape, (2, 3, 3))
    self.assertEqual(cropped.camera_to_image.dtype, np.float32)

    # For ROI 1: fx' = 0.5*f, cx' = 0.5*(200 - 50) = 75
    #            fy' = 1.0*f, cy' = 1.0*(150 - 25) = 125
    # For ROI 2: scale = (100/400, 200/300) -> fx' = 0.25*f, cx' = 50
    #            fy' = (2/3)*f, cy' = 100
    expected_cropped_camera_to_image = np.array(
        [
            [
                [0.5 * focal_length, 0.0, 75.0],
                [0.0, focal_length, 125.0],
                [0.0, 0.0, 1.0],
            ],
            [
                [0.25 * focal_length, 0.0, 50.0],
                [0.0, (2.0 / 3.0) * focal_length, 100.0],
                [0.0, 0.0, 1.0],
            ],
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(
        cropped.camera_to_image, expected_cropped_camera_to_image, rtol=1e-5
    )

  def test_from_image_sizes_per_item(self):
    intrinsics = camera.PinholeIntrinsics.from_image_sizes(
        [(400, 300), (60, 80)]
    )
    self.assertEqual(intrinsics.camera_to_image.dtype, np.float32)
    # Diagonals are 500 and 100; f = diagonal / (2 * tan(30 deg)).
    f1, f2 = np.array([500.0, 100.0]) / (2.0 * np.tan(np.deg2rad(30.0)))
    np.testing.assert_allclose(
        intrinsics.camera_to_image,
        [
            [[f1, 0.0, 200.0], [0.0, f1, 150.0], [0.0, 0.0, 1.0]],
            [[f2, 0.0, 30.0], [0.0, f2, 40.0], [0.0, 0.0, 1.0]],
        ],
        rtol=1e-6,
    )

  @parameterized.named_parameters(
      ('empty', []),
      ('wrong_tuple_length', [(400, 300, 3), (400, 300, 3)]),
      ('zero_width', [(0, 100)]),
      ('zero_height', [(100, 0)]),
  )
  def test_from_image_sizes_invalid_raises(self, image_sizes):
    with self.assertRaisesRegex(ValueError, 'image_sizes must be'):
      camera.PinholeIntrinsics.from_image_sizes(image_sizes)

  @parameterized.named_parameters(
      ('wrong_shape', np.zeros((2, 2, 2), dtype=np.float32)),
      ('wrong_dtype', np.zeros((2, 3, 3), dtype=np.float64)),
  )
  def test_invalid_camera_to_image_raises(self, camera_to_image: np.ndarray):
    with self.assertRaisesRegex(
        ValueError, 'Expected float32 camera_to_image of shape'
    ):
      camera.PinholeIntrinsics(camera_to_image=camera_to_image)

  @parameterized.named_parameters(
      (
          'wrong_number_of_rois',
          [_make_roi(top_left=(0.0, 0.0), size=(10.0, 10.0))],
          'Expected 2 rois',
      ),
      (
          'empty_roi',
          [
              _make_roi(top_left=(0.0, 0.0), size=(10.0, 10.0)),
              _make_roi(top_left=(0.0, 0.0), size=(0.0, 10.0)),
          ],
          'non-empty source rectangles',
      ),
  )
  def test_crop_invalid_rois_raise_value_error(
      self, rois: list[region_of_interest.ROI], expected_regex: str
  ):
    intrinsics = camera.PinholeIntrinsics.from_image_sizes([(400, 300)] * 2)
    with self.assertRaisesRegex(ValueError, expected_regex):
      intrinsics.crop(rois)


if __name__ == '__main__':
  absltest.main()
