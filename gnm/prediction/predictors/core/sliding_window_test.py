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

from collections.abc import Sequence
from typing import cast

from absl.testing import absltest
from absl.testing import parameterized
from gnm.prediction.predictors.core import rectangle
from gnm.prediction.predictors.core import sliding_window
import numpy as np


class SlidingWindowTest(parameterized.TestCase):

  def test_multiscale_coverage(self) -> None:
    search_rectangle = rectangle.Rectangle(
        top_left=(0.0, 0.0), size=(100.0, 100.0)
    )
    destination_size = (64, 64)
    ratios = (0.5, 1.0)
    rois = sliding_window.prepare_multiscale_sliding_window_rois(
        search_rectangle=search_rectangle,
        destination_size=destination_size,
        roi_size_ratios=ratios,
        overlap=0.5,
        padding=0.1,
    )
    self.assertNotEmpty(rois)
    for roi in rois:
      np.testing.assert_array_equal(
          roi.destination_rectangle.size, [64.0, 64.0]
      )

    # Check distinct scales are present.
    unique_heights = {roi.source_rectangle.height for roi in rois}
    self.assertLen(unique_heights, 2)
    self.assertIn(50.0, unique_heights)
    self.assertIn(100.0, unique_heights)

    for expected_size, expected_padding in ((50.0, 5.0), (100.0, 10.0)):
      scale_rois = [
          roi for roi in rois if roi.source_rectangle.height == expected_size
      ]
      self.assertAlmostEqual(
          min(roi.source_rectangle.left for roi in scale_rois),
          -expected_padding,
          places=5,
      )
      self.assertAlmostEqual(
          min(roi.source_rectangle.top for roi in scale_rois),
          -expected_padding,
          places=5,
      )
      self.assertAlmostEqual(
          max(roi.source_rectangle.right for roi in scale_rois),
          100.0 + expected_padding,
          places=5,
      )
      self.assertAlmostEqual(
          max(roi.source_rectangle.bottom for roi in scale_rois),
          100.0 + expected_padding,
          places=5,
      )

  def test_boundary_coverage(self) -> None:
    search_rectangle = rectangle.Rectangle(
        top_left=(10.0, 20.0), size=(100.0, 150.0)
    )
    rois = sliding_window.prepare_multiscale_sliding_window_rois(
        search_rectangle=search_rectangle,
        destination_size=(64, 64),
        roi_size_ratios=(0.5,),
        overlap=0.5,
        padding=0.1,
    )
    self.assertNotEmpty(rois)
    self.assertAlmostEqual(rois[0].source_rectangle.left, 5.0, places=5)
    self.assertAlmostEqual(rois[0].source_rectangle.top, 15.0, places=5)
    self.assertAlmostEqual(
        max(roi.source_rectangle.right for roi in rois), 115.0, places=5
    )
    self.assertAlmostEqual(
        max(roi.source_rectangle.bottom for roi in rois), 175.0, places=5
    )

  def test_nonzero_search_rectangle_offset(self) -> None:
    search_rectangle_origin = rectangle.Rectangle(
        top_left=(0.0, 0.0), size=(100.0, 100.0)
    )
    search_rectangle_offset = rectangle.Rectangle(
        top_left=(50.0, 75.0), size=(100.0, 100.0)
    )
    destination_size = (32, 32)
    rois_origin = sliding_window.prepare_multiscale_sliding_window_rois(
        search_rectangle=search_rectangle_origin,
        destination_size=destination_size,
        roi_size_ratios=(1.0,),
        overlap=0.5,
        padding=0.0,
    )
    rois_offset = sliding_window.prepare_multiscale_sliding_window_rois(
        search_rectangle=search_rectangle_offset,
        destination_size=destination_size,
        roi_size_ratios=(1.0,),
        overlap=0.5,
        padding=0.0,
    )
    self.assertLen(rois_origin, len(rois_offset))
    for roi_origin, roi_offset in zip(rois_origin, rois_offset):
      np.testing.assert_allclose(
          roi_offset.source_rectangle.top_left,
          roi_origin.source_rectangle.top_left + np.array([50.0, 75.0]),
      )

  def test_destination_aspect_ratio(self) -> None:
    search_rectangle = rectangle.Rectangle(
        top_left=(0.0, 0.0), size=(200.0, 100.0)
    )
    destination_size = (128, 64)  # aspect ratio 2.0
    rois = sliding_window.prepare_multiscale_sliding_window_rois(
        search_rectangle=search_rectangle,
        destination_size=destination_size,
        roi_size_ratios=(1.0,),
    )
    self.assertNotEmpty(rois)
    for roi in rois:
      self.assertAlmostEqual(
          roi.source_rectangle.width / roi.source_rectangle.height, 2.0
      )

  @parameterized.parameters(
      (0.0, 100.0),
      (100.0, 0.0),
      (-10.0, 100.0),
      (100.0, -10.0),
  )
  def test_empty_search_rectangle(self, width: float, height: float) -> None:
    search_rectangle = rectangle.Rectangle(size=(width, height))
    with self.assertRaisesRegex(
        ValueError, 'search_rectangle must be non-empty'
    ):
      sliding_window.prepare_multiscale_sliding_window_rois(
          search_rectangle=search_rectangle,
          destination_size=(64, 64),
      )

  @parameterized.parameters(
      (0, 64),
      (64, 0),
      (-10, 64),
      (64, -10),
  )
  def test_invalid_destination_size(self, width: int, height: int) -> None:
    search_rectangle = rectangle.Rectangle(size=(100.0, 100.0))
    with self.assertRaisesRegex(
        ValueError, 'both be positive values greater than 0'
    ):
      sliding_window.prepare_multiscale_sliding_window_rois(
          search_rectangle=search_rectangle,
          destination_size=(width, height),
      )

  @parameterized.parameters(
      ((0.0,),),
      ((-0.5,),),
      ((0.5, 0.0),),
      ((0.5, -0.25),),
  )
  def test_non_positive_roi_size_ratios(
      self, roi_size_ratios: tuple[float, ...]
  ) -> None:
    search_rectangle = rectangle.Rectangle(size=(100.0, 100.0))
    with self.assertRaises(ValueError):
      sliding_window.prepare_multiscale_sliding_window_rois(
          search_rectangle=search_rectangle,
          destination_size=(64, 64),
          roi_size_ratios=roi_size_ratios,
      )

  def test_empty_roi_size_ratios_returns_empty(self) -> None:
    search_rectangle = rectangle.Rectangle(size=(100.0, 100.0))
    rois = sliding_window.prepare_multiscale_sliding_window_rois(
        search_rectangle=search_rectangle,
        destination_size=(64, 64),
        roi_size_ratios=(),
    )
    self.assertEqual(rois, ())

  @parameterized.parameters(-0.1, 1.0, 1.5)
  def test_invalid_overlap(self, overlap: float) -> None:
    search_rectangle = rectangle.Rectangle(size=(100.0, 100.0))
    with self.assertRaises(ValueError):
      sliding_window.prepare_multiscale_sliding_window_rois(
          search_rectangle=search_rectangle,
          destination_size=(64, 64),
          overlap=overlap,
      )

  def test_negative_padding(self) -> None:
    search_rectangle = rectangle.Rectangle(size=(100.0, 100.0))
    with self.assertRaises(ValueError):
      sliding_window.prepare_multiscale_sliding_window_rois(
          search_rectangle=search_rectangle,
          destination_size=(64, 64),
          padding=-0.1,
      )

  def test_generate_1d_coordinates(self) -> None:
    coordinates = sliding_window._generate_1d_coordinates(0.0, 10.0, 5.0)
    np.testing.assert_allclose(coordinates, [0.0, 5.0, 10.0])
    self.assertEqual(coordinates.dtype, np.float32)

  def test_generate_1d_coordinates_avoids_ieee754_overshoot(self) -> None:
    # 1024.0 * (1.0 - 0.8) = 204.79999999999995, so (204.8 - (-204.8)) / stride
    # evaluates to 2.0000000000000004 instead of exact 2.0.
    stride = 1024.0 * (1.0 - 0.8)
    coordinates = sliding_window._generate_1d_coordinates(-204.8, 204.8, stride)
    np.testing.assert_allclose(coordinates, [-204.8, 0.0, 204.8])

  def test_generate_1d_coordinates_rounds_up_genuinely_fractional_ratio(
      self,
  ) -> None:
    coordinates = sliding_window._generate_1d_coordinates(0.0, 10.001, 5.0)
    self.assertLen(coordinates, 4)
    np.testing.assert_allclose(coordinates[[0, -1]], [0.0, 10.001])

  def test_generate_1d_coordinates_centers_window_wider_than_span(
      self,
  ) -> None:
    # A negative span means the window is wider than the padded search range.
    coordinates = sliding_window._generate_1d_coordinates(-10.0, -30.0, 5.0)
    np.testing.assert_allclose(coordinates, [-20.0])

  def test_window_larger_than_search_rectangle_is_centered(self) -> None:
    search_rectangle = rectangle.Rectangle(
        top_left=(10.0, 20.0), size=(100.0, 100.0)
    )
    rois = sliding_window.prepare_multiscale_sliding_window_rois(
        search_rectangle=search_rectangle,
        destination_size=(64, 64),
        roi_size_ratios=(1.25,),
        overlap=0.5,
        padding=0.0,
    )
    self.assertLen(rois, 1)
    np.testing.assert_allclose(rois[0].source_rectangle.size, [125.0, 125.0])
    np.testing.assert_allclose(
        rois[0].source_rectangle.center, search_rectangle.center
    )

  @parameterized.named_parameters(
      ('portrait_2_3', (1920.0, 2880.0), 66),
      ('square_1024', (1024.0, 1024.0), 38),
      ('portrait_4_5', (384.0, 480.0), 56),
      ('landscape_16_9', (1920.0, 1080.0), 83),
  )
  def test_exact_rational_window_counts(
      self,
      image_size: tuple[float, float],
      expected_count: int,
  ) -> None:
    rois = sliding_window.prepare_multiscale_sliding_window_rois(
        search_rectangle=rectangle.Rectangle(size=image_size),
        destination_size=(448, 448),
    )
    self.assertLen(rois, expected_count)

  def test_exact_rational_window_counts_with_float32_ratios(self) -> None:
    ratios = cast(
        Sequence[float],
        (np.float32(0.75), np.float32(1.0), np.float32(1.25)),
    )
    rois = sliding_window.prepare_multiscale_sliding_window_rois(
        search_rectangle=rectangle.Rectangle(size=(1024.0, 1024.0)),
        destination_size=(448, 448),
        roi_size_ratios=ratios,
    )
    self.assertLen(rois, 38)


if __name__ == '__main__':
  absltest.main()
