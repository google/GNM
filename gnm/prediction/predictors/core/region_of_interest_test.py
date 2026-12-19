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

from typing import cast

from absl.testing import absltest
from absl.testing import parameterized
import cv2
from gnm.prediction.predictors.core import rectangle
from gnm.prediction.predictors.core import region_of_interest
import numpy as np


class RegionOfInterestTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(
            top_left=(2.0, 2.0), size=(4.0, 4.0)
        ),
        destination_rectangle=rectangle.Rectangle(size=np.array((3.0, 3.0))),
    )
    self.source_points = np.array([[2.0, 2.0], [4.0, 2.0], [6.0, 4.0]])
    self.roi_points = np.array([[0.0, 0.0], [1.5, 0.0], [3.0, 1.5]])

  def test_map_roi_points_to_source(self):
    """Tests mapping ROI-space points back into the full source space."""
    actual_points = self.roi.map_roi_points_to_source(self.roi_points)
    np.testing.assert_allclose(actual_points, self.source_points)

  def test_map_source_points_to_roi(self):
    """Tests mapping source points to ROI space."""
    actual_points = self.roi.map_source_points_to_roi(self.source_points)
    np.testing.assert_allclose(actual_points, self.roi_points)

  def test_roi_scale(self):
    """Tests the scale of the original region to the ROI."""
    self.assertEqual(self.roi.roi_scale, 0.75)

  def test_percent_outside_image(self):
    image = np.zeros((4, 4), dtype=np.uint8)
    self.assertAlmostEqual(self.roi.percent_outside_image(image), 0.75)

  def test_extract(self):
    """Exercises extract_image()."""
    image = np.zeros((128, 128), dtype=np.uint8)
    roi_image = self.roi.extract_image(image)
    roi_rect = self.roi.destination_rectangle
    roi_height_width = (int(roi_rect.height), int(roi_rect.width))
    np.testing.assert_allclose(roi_image, np.zeros(roi_height_width))

  @parameterized.parameters(
      # (top_left, source size, destination size); all prescale the image.
      ((0.0, 0.0), 1024.0, 128.0),
      ((0.0, 0.0), 1024.0, 256.0),
      ((100.0, 150.0), 700.0, 64.0),
      ((100.0, 150.0), 700.0, 128.0),
      ((100.0, 150.0), 700.0, 256.0),
  )
  def test_extract_prescaled_matches_direct_warp(
      self, top_left: tuple[float, float], source_size: float, size: float
  ):
    """Tests that prescaling does not shift the extracted ROI."""
    # Channel 0 is the x coordinate and channel 1 the y coordinate. Area and
    # bilinear resampling reproduce a linear ramp, so the difference from a
    # direct warp of the full image is the shift of the prescaled ROI, in
    # source pixels.
    y, x = np.mgrid[:1024, :1024].astype(np.float32)
    image = np.stack([x, y], axis=-1)
    roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(
            top_left=top_left, size=(source_size, source_size)
        ),
        destination_rectangle=rectangle.Rectangle(size=np.array((size, size))),
    )
    self.assertLess(roi.roi_scale * 2.0, 1.0)

    actual = roi.extract_image(image)
    expected = cv2.warpAffine(
        image,
        roi.source_to_roi_transform,
        roi.destination_size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    # Away from the border, the prescaled ROI is not shifted along either axis.
    # Per pixel, area resampling at a fractional scale still differs from the
    # direct warp by up to about a quarter of a pixel.
    shift = (actual - expected)[4:-4, 4:-4]
    np.testing.assert_allclose(shift.mean(axis=(0, 1)), 0.0, atol=0.1)
    np.testing.assert_allclose(shift, 0.0, atol=0.3)

  def test_extract_raises_error(self):
    invalid_size = np.iinfo(np.short).max + 1
    image = np.zeros((invalid_size, invalid_size), dtype=np.uint8)
    with self.assertRaisesRegex(
        region_of_interest.OpenCVImageSizeTooLargeError,
        "Image or ROI size too large for OpenCV warpAffine",
    ):
      self.roi.extract_image(image)

  def test_extract_large_scale_success(self):
    # ROI that results in a large scale, which would exceed SHRT_MAX if
    # pre-resized.
    # roi_scale = 200 / 10 = 20
    # scale = 40
    # image size = 1000x1000
    # scale * image size = 40000 > 32767
    roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(
            top_left=(10.0, 10.0), size=(10.0, 10.0)
        ),
        destination_rectangle=rectangle.Rectangle(
            size=np.array((200.0, 200.0))
        ),
    )
    image = np.zeros((1000, 1000), dtype=np.uint8)
    # This should not raise an error
    self.assertFalse(roi.will_trigger_opencv_error(image.shape[:2]))
    roi_image = roi.extract_image(image)
    self.assertEqual(roi_image.shape, (200, 200))

  def test_will_trigger_opencv_error(self):
    normal_image = np.zeros((256, 256), dtype=np.uint8)
    self.assertFalse(self.roi.will_trigger_opencv_error(normal_image.shape[:2]))
    self.assertFalse(self.roi.will_trigger_opencv_error((256, 256)))

    invalid_size = np.iinfo(np.short).max + 1
    self.assertTrue(self.roi.will_trigger_opencv_error((invalid_size, 256)))
    self.assertTrue(self.roi.will_trigger_opencv_error((256, invalid_size)))

  def test_will_trigger_opencv_error_non_positive_scaled_size(self) -> None:
    """Tests that non-positive scaled image dimensions trigger OpenCV error."""
    tiny_scale_roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(
            top_left=(0.0, 0.0), size=(10000.0, 10000.0)
        ),
        destination_rectangle=rectangle.Rectangle(size=np.array((2.0, 2.0))),
    )
    self.assertTrue(tiny_scale_roi.will_trigger_opencv_error((100, 100)))

  @parameterized.named_parameters(
      dict(
          testcase_name="scale_one_zero_height",
          source_size=(128.0, 128.0),
          destination_size=(64.0, 64.0),
          height_width=(0, 100),
          expected=False,
      ),
      dict(
          testcase_name="scale_gt_one_zero_height",
          source_size=(64.0, 64.0),
          destination_size=(64.0, 64.0),
          height_width=(0, 100),
          expected=False,
      ),
      dict(
          testcase_name="nan_roi_scale",
          source_size=(np.nan, 64.0),
          destination_size=(64.0, 64.0),
          height_width=(100, 100),
          expected=False,
      ),
      dict(
          testcase_name="round_half_height_to_zero",
          source_size=(256.0, 256.0),
          destination_size=(1.0, 1.0),
          height_width=(64, 256),
          expected=True,
      ),
      dict(
          testcase_name="round_half_width_to_zero",
          source_size=(256.0, 256.0),
          destination_size=(1.0, 1.0),
          height_width=(256, 64),
          expected=True,
      ),
      dict(
          testcase_name="nonzero_scaled_dimensions",
          source_size=(256.0, 256.0),
          destination_size=(1.0, 1.0),
          height_width=(65, 65),
          expected=False,
      ),
  )
  def test_will_prescale_to_empty(
      self,
      source_size: tuple[float, float],
      destination_size: tuple[float, float],
      height_width: tuple[int, int],
      expected: bool,
  ) -> None:
    roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(
            top_left=(0.0, 0.0), size=source_size
        ),
        destination_rectangle=rectangle.Rectangle(size=destination_size),
    )
    self.assertEqual(roi.will_prescale_to_empty(height_width), expected)

  def test_exceeds_opencv_max_size(self):
    self.assertFalse(self.roi.exceeds_opencv_max_size)

    invalid_size = np.iinfo(np.short).max + 1
    large_dest_roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(top_left=(0, 0), size=(100, 100)),
        destination_rectangle=rectangle.Rectangle(
            size=np.array((invalid_size, 100))
        ),
    )
    self.assertTrue(large_dest_roi.exceeds_opencv_max_size)
    self.assertTrue(large_dest_roi.will_trigger_opencv_error((100, 100)))

  def test_is_source_empty(self):
    self.assertFalse(self.roi.is_source_empty)

    zero_width_roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(top_left=(0, 0), size=(0, 100)),
        destination_rectangle=rectangle.Rectangle(size=(100, 100)),
    )
    self.assertTrue(zero_width_roi.is_source_empty)

    zero_height_roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(top_left=(0, 0), size=(100, 0)),
        destination_rectangle=rectangle.Rectangle(size=(100, 100)),
    )
    self.assertTrue(zero_height_roi.is_source_empty)

    negative_dim_roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(top_left=(0, 0), size=(-10, 100)),
        destination_rectangle=rectangle.Rectangle(size=(100, 100)),
    )
    self.assertTrue(negative_dim_roi.is_source_empty)

  def test_from_box(self):
    box = rectangle.Rectangle(top_left=(10.0, 20.0), size=(100.0, 200.0))
    roi = region_of_interest.ROI.from_box(
        box, roi_size=(50, 50), expansion_factor=1.0
    )
    np.testing.assert_array_equal(
        roi.source_rectangle.top_left, [-140.0, -80.0]
    )
    np.testing.assert_array_equal(roi.source_rectangle.size, [400.0, 400.0])
    np.testing.assert_array_equal(roi.destination_rectangle.size, [50.0, 50.0])

  @parameterized.parameters(
      ("", region_of_interest.PaddingMode.REPLICATE),
      ("replicate", region_of_interest.PaddingMode.REPLICATE),
      ("REPLICATE", region_of_interest.PaddingMode.REPLICATE),
      ("  replicate  ", region_of_interest.PaddingMode.REPLICATE),
      ("constant", region_of_interest.PaddingMode.CONSTANT),
      ("CONSTANT", region_of_interest.PaddingMode.CONSTANT),
      ("reflect", region_of_interest.PaddingMode.REFLECT),
      ("REFLECT", region_of_interest.PaddingMode.REFLECT),
  )
  def test_padding_mode_from_string(
      self,
      padding_mode_str: str,
      expected_padding_mode: region_of_interest.PaddingMode,
  ) -> None:
    self.assertEqual(
        region_of_interest.PaddingMode.from_string(padding_mode_str),
        expected_padding_mode,
    )

  def test_padding_mode_from_string_unsupported(self) -> None:
    with self.assertRaises(ValueError):
      region_of_interest.PaddingMode.from_string("unsupported_mode")

  @parameterized.parameters(
      (region_of_interest.PaddingMode.REPLICATE, cv2.BORDER_REPLICATE),
      (region_of_interest.PaddingMode.CONSTANT, cv2.BORDER_CONSTANT),
      (region_of_interest.PaddingMode.REFLECT, cv2.BORDER_REFLECT),
  )
  def test_padding_mode_border_mode(
      self,
      padding_mode: region_of_interest.PaddingMode,
      expected_border_mode: int,
  ) -> None:
    self.assertEqual(padding_mode.border_mode, expected_border_mode)

  @parameterized.parameters(
      (region_of_interest.PaddingMode.REPLICATE, cv2.BORDER_REPLICATE),
      (region_of_interest.PaddingMode.CONSTANT, cv2.BORDER_CONSTANT),
      (region_of_interest.PaddingMode.REFLECT, cv2.BORDER_REFLECT),
      ("", cv2.BORDER_REPLICATE),
      ("replicate", cv2.BORDER_REPLICATE),
      ("REPLICATE", cv2.BORDER_REPLICATE),
      ("  replicate  ", cv2.BORDER_REPLICATE),
      ("constant", cv2.BORDER_CONSTANT),
      ("CONSTANT", cv2.BORDER_CONSTANT),
      ("reflect", cv2.BORDER_REFLECT),
      ("REFLECT", cv2.BORDER_REFLECT),
  )
  def test_padding_mode_to_border_mode(
      self,
      padding_mode: region_of_interest.PaddingMode | str,
      expected_border_mode: int,
  ) -> None:
    self.assertEqual(
        region_of_interest.padding_mode_to_border_mode(padding_mode),
        expected_border_mode,
    )

  def test_padding_mode_to_border_mode_unsupported(self) -> None:
    with self.assertRaises(ValueError):
      region_of_interest.padding_mode_to_border_mode("unsupported_mode")

  def test_from_box_direct_resize(self) -> None:
    box = rectangle.Rectangle(top_left=(10.0, 20.0), size=(100.0, 200.0))
    roi = region_of_interest.ROI.from_box(
        box,
        roi_size=(50, 50),
        expansion_factor=1.0,
        framing_policy=region_of_interest.ROIFramingPolicy.DIRECT_RESIZE,
    )
    np.testing.assert_array_equal(roi.source_rectangle.top_left, [-40.0, -80.0])
    np.testing.assert_array_equal(roi.source_rectangle.size, [200.0, 400.0])
    np.testing.assert_array_equal(roi.destination_rectangle.size, [50.0, 50.0])

  def test_from_box_fit_aspect_ratio_explicit(self) -> None:
    box = rectangle.Rectangle(top_left=(10.0, 20.0), size=(100.0, 200.0))
    roi = region_of_interest.ROI.from_box(
        box,
        roi_size=(50, 50),
        expansion_factor=1.0,
        framing_policy=region_of_interest.ROIFramingPolicy.FIT_ASPECT_RATIO,
    )
    np.testing.assert_array_equal(
        roi.source_rectangle.top_left, [-140.0, -80.0]
    )
    np.testing.assert_array_equal(roi.source_rectangle.size, [400.0, 400.0])
    np.testing.assert_array_equal(roi.destination_rectangle.size, [50.0, 50.0])

  def test_from_box_unsupported_framing_policy(self) -> None:
    box = rectangle.Rectangle(top_left=(10.0, 20.0), size=(100.0, 200.0))
    with self.assertRaisesRegex(ValueError, "Unsupported framing_policy"):
      region_of_interest.ROI.from_box(
          box,
          roi_size=(50, 50),
          framing_policy=cast(region_of_interest.ROIFramingPolicy, "invalid"),
      )

  def test_from_points_default_clipping_with_image_size(self) -> None:
    points = np.array([[-10.0, 10.0], [120.0, 90.0]], dtype=np.float32)
    roi = region_of_interest.ROI.from_points(
        points,
        roi_size=(100, 50),
        image_size=(100, 80),
        framing_policy=region_of_interest.ROIFramingPolicy.DIRECT_RESIZE,
    )
    np.testing.assert_allclose(roi.source_rectangle.top_left, [0.0, 10.0])
    np.testing.assert_allclose(roi.source_rectangle.size, [100.0, 70.0])
    np.testing.assert_allclose(roi.destination_rectangle.size, [100.0, 50.0])

  def test_from_points_no_clipping(self) -> None:
    points = np.array([[-10.0, 10.0], [120.0, 90.0]], dtype=np.float32)
    roi_no_image_size = region_of_interest.ROI.from_points(
        points,
        roi_size=(100, 50),
        framing_policy=region_of_interest.ROIFramingPolicy.DIRECT_RESIZE,
    )
    np.testing.assert_allclose(
        roi_no_image_size.source_rectangle.top_left, [-10.0, 10.0]
    )
    np.testing.assert_allclose(
        roi_no_image_size.source_rectangle.size, [130.0, 80.0]
    )

    roi_clip_false = region_of_interest.ROI.from_points(
        points,
        roi_size=(100, 50),
        image_size=(100, 80),
        clip_to_image=False,
        framing_policy=region_of_interest.ROIFramingPolicy.DIRECT_RESIZE,
    )
    np.testing.assert_allclose(
        roi_clip_false.source_rectangle.top_left, [-10.0, 10.0]
    )
    np.testing.assert_allclose(
        roi_clip_false.source_rectangle.size, [130.0, 80.0]
    )

  def test_from_points_fit_aspect_ratio_and_expansion(self) -> None:
    points = np.array([[10.0, 20.0], [110.0, 220.0]], dtype=np.float32)
    roi = region_of_interest.ROI.from_points(
        points,
        roi_size=(50, 50),
        expansion_factor=1.0,
        framing_policy=region_of_interest.ROIFramingPolicy.FIT_ASPECT_RATIO,
    )
    np.testing.assert_allclose(roi.source_rectangle.top_left, [-140.0, -80.0])
    np.testing.assert_allclose(roi.source_rectangle.size, [400.0, 400.0])
    np.testing.assert_allclose(roi.destination_rectangle.size, [50.0, 50.0])

  def test_from_points_filtering(self) -> None:
    points = np.array(
        [
            [np.nan, 10.0],
            [10.0, 20.0],
            [50.0, 60.0],
            [80.0, 90.0],
            [90.0, 110.0],
            [100.0, 110.0],
            [120.0, 130.0],
        ],
        dtype=np.float32,
    )
    weights = np.array(
        [1.0, 0.0, np.inf, 2.0, 3.0, 1.0, -1.0], dtype=np.float32
    )
    mask = np.array([True, True, True, True, True, False, True], dtype=bool)
    roi = region_of_interest.ROI.from_points(
        points,
        roi_size=(64, 64),
        weights=weights,
        mask=mask,
        framing_policy=region_of_interest.ROIFramingPolicy.DIRECT_RESIZE,
    )
    np.testing.assert_allclose(roi.source_rectangle.top_left, [80.0, 90.0])
    np.testing.assert_allclose(roi.source_rectangle.size, [10.0, 20.0])

  @parameterized.named_parameters(
      dict(
          testcase_name="single_point",
          points=[[10.0, 20.0]],
          image_size=None,
      ),
      dict(
          testcase_name="horizontally_collinear",
          points=[[10.0, 20.0], [50.0, 20.0]],
          image_size=None,
      ),
      dict(
          testcase_name="vertically_collinear",
          points=[[10.0, 20.0], [10.0, 80.0]],
          image_size=None,
      ),
      dict(
          testcase_name="clipped_onto_image_border",
          points=[[-10.0, 20.0], [-5.0, 60.0]],
          image_size=(100, 80),
      ),
  )
  def test_from_points_degenerate_zero_area_box_raises(
      self,
      points: list[list[float]],
      image_size: tuple[int, int] | None,
  ) -> None:
    with self.assertRaisesRegex(
        ValueError, "degenerate zero-area bounding box"
    ):
      region_of_interest.ROI.from_points(
          np.array(points, dtype=np.float32),
          roi_size=(64, 64),
          image_size=image_size,
      )

  def test_from_points_errors(self) -> None:
    points = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
    with self.assertRaisesRegex(
        ValueError, "image_size must be provided when clip_to_image is True"
    ):
      region_of_interest.ROI.from_points(
          points, roi_size=(64, 64), clip_to_image=True
      )

    all_nan = np.full((2, 2), np.nan, dtype=np.float32)
    with self.assertRaisesRegex(
        ValueError, "At least one finite valid point is required"
    ):
      region_of_interest.ROI.from_points(all_nan, roi_size=(64, 64))

    all_zero_weights = np.zeros((2,), dtype=np.float32)
    with self.assertRaisesRegex(
        ValueError, "At least one finite valid point is required"
    ):
      region_of_interest.ROI.from_points(
          points, roi_size=(64, 64), weights=all_zero_weights
      )

    all_false_mask = np.zeros((2,), dtype=bool)
    with self.assertRaisesRegex(
        ValueError, "At least one finite valid point is required"
    ):
      region_of_interest.ROI.from_points(
          points, roi_size=(64, 64), mask=all_false_mask
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="1d_points",
          points_shape=(2,),
          weights_shape=None,
          mask_shape=None,
          error_regex="Expected points of shape",
      ),
      dict(
          testcase_name="3d_points",
          points_shape=(2, 3, 2),
          weights_shape=None,
          mask_shape=None,
          error_regex="Expected points of shape",
      ),
      dict(
          testcase_name="wrong_last_dim_points",
          points_shape=(3, 3),
          weights_shape=None,
          mask_shape=None,
          error_regex="Expected points of shape",
      ),
      dict(
          testcase_name="2d_weights",
          points_shape=(2, 2),
          weights_shape=(2, 1),
          mask_shape=None,
          error_regex="Expected weights of shape",
      ),
      dict(
          testcase_name="shorter_weights",
          points_shape=(2, 2),
          weights_shape=(1,),
          mask_shape=None,
          error_regex="Expected weights of shape",
      ),
      dict(
          testcase_name="longer_weights",
          points_shape=(2, 2),
          weights_shape=(3,),
          mask_shape=None,
          error_regex="Expected weights of shape",
      ),
      dict(
          testcase_name="2d_mask",
          points_shape=(2, 2),
          weights_shape=None,
          mask_shape=(2, 1),
          error_regex="Expected mask of shape",
      ),
      dict(
          testcase_name="shorter_mask",
          points_shape=(2, 2),
          weights_shape=None,
          mask_shape=(1,),
          error_regex="Expected mask of shape",
      ),
      dict(
          testcase_name="longer_mask",
          points_shape=(2, 2),
          weights_shape=None,
          mask_shape=(3,),
          error_regex="Expected mask of shape",
      ),
  )
  def test_from_points_invalid_shapes(
      self,
      points_shape: tuple[int, ...],
      weights_shape: tuple[int, ...] | None,
      mask_shape: tuple[int, ...] | None,
      error_regex: str,
  ) -> None:
    points = np.ones(points_shape, dtype=np.float32)
    weights = (
        None if weights_shape is None else np.ones(weights_shape, np.float32)
    )
    mask = None if mask_shape is None else np.ones(mask_shape, dtype=bool)
    with self.assertRaisesRegex(ValueError, error_regex):
      region_of_interest.ROI.from_points(
          points,
          roi_size=(64, 64),
          weights=weights,
          mask=mask,
      )

  @parameterized.parameters(
      (
          region_of_interest.ROIFramingPolicy.FIT_ASPECT_RATIO,
          [-50.0, 0.0],
          [200.0, 200.0],
      ),
      (
          region_of_interest.ROIFramingPolicy.DIRECT_RESIZE,
          [0.0, 0.0],
          [100.0, 200.0],
      ),
  )
  def test_from_image(
      self,
      framing_policy: region_of_interest.ROIFramingPolicy,
      expected_top_left: list[float],
      expected_size: list[float],
  ) -> None:
    image = np.zeros((200, 100, 3), dtype=np.uint8)
    roi = region_of_interest.ROI.from_image(
        image,
        roi_size=(64, 64),
        framing_policy=framing_policy,
    )
    np.testing.assert_allclose(roi.source_rectangle.top_left, expected_top_left)
    np.testing.assert_allclose(roi.source_rectangle.size, expected_size)
    np.testing.assert_allclose(roi.destination_rectangle.size, [64.0, 64.0])

  def test_destination_size_and_validate_success(self) -> None:
    roi = region_of_interest.ROI(
        source_rectangle=rectangle.Rectangle(
            top_left=(1.0, 2.0), size=(30.0, 40.0)
        ),
        destination_rectangle=rectangle.Rectangle(size=(64.0, 32.0)),
    )
    self.assertEqual(roi.destination_size, (64, 32))
    roi.validate()

  @parameterized.named_parameters(
      (
          "empty_source",
          rectangle.Rectangle(top_left=(0.0, 0.0), size=(0.0, 10.0)),
          rectangle.Rectangle(size=(16.0, 16.0)),
          "source rectangle",
      ),
      (
          "nan_source",
          rectangle.Rectangle(top_left=(np.nan, 0.0), size=(10.0, 10.0)),
          rectangle.Rectangle(size=(16.0, 16.0)),
          "source rectangle",
      ),
      (
          "inf_source_size",
          rectangle.Rectangle(top_left=(0.0, 0.0), size=(np.inf, 10.0)),
          rectangle.Rectangle(size=(16.0, 16.0)),
          "source rectangle",
      ),
      (
          "empty_destination",
          rectangle.Rectangle(top_left=(0.0, 0.0), size=(10.0, 10.0)),
          rectangle.Rectangle(size=(16.0, 0.0)),
          "destination rectangle",
      ),
      (
          "nan_destination",
          rectangle.Rectangle(top_left=(0.0, 0.0), size=(10.0, 10.0)),
          rectangle.Rectangle(top_left=(0.0, 0.0), size=(np.nan, 16.0)),
          "destination rectangle",
      ),
      (
          "subpixel_destination",
          rectangle.Rectangle(top_left=(0.0, 0.0), size=(10.0, 10.0)),
          rectangle.Rectangle(size=(0.5, 16.0)),
          "at least 1x1 pixels",
      ),
  )
  def test_validate_rejects_invalid_roi(
      self,
      source_rectangle: rectangle.Rectangle,
      destination_rectangle: rectangle.Rectangle,
      error_regex: str,
  ) -> None:
    roi = region_of_interest.ROI(
        source_rectangle=source_rectangle,
        destination_rectangle=destination_rectangle,
    )
    with self.assertRaisesRegex(ValueError, error_regex):
      roi.validate()


if __name__ == "__main__":
  absltest.main()
