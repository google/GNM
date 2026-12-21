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

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
from gnm.prediction.fitter import sample_data_loader
from gnm.prediction.fitter.processors import image_io
from gnm.prediction.fitter.scenarios import scenario as scenario_module
import numpy as np
import PIL.Image


def _write_test_image(
    path: epath.Path, size: tuple[int, int] = (32, 24)
) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  image = PIL.Image.fromarray(
      np.full((size[1], size[0], 3), 128, dtype=np.uint8)
  )
  with path.open("wb") as f:
    image.save(f, format="JPEG")


class SampleDataLoaderTest(parameterized.TestCase):

  @parameterized.parameters(
      "single_image/image_01.jpg",
      "single_image/image_02.jpg",
      "single_image/image_03.jpg",
      "single_image/image_04.jpg",
  )
  def test_load_bundled_single_image(self, sample_name: str) -> None:
    sample = sample_data_loader.load_sample(sample_name)
    self.assertEqual(
        sample.scenario, scenario_module.Scenario.SINGLE_PERSON_IMAGE
    )
    self.assertLen(sample.media_paths, 1)
    self.assertEqual(sample.images.ndim, 3)
    self.assertEqual(sample.images.dtype, np.uint8)

  @parameterized.parameters(
      "same_person_images/set_01",
      "same_person_images/set_02",
  )
  def test_load_bundled_same_person_images(self, sample_name: str) -> None:
    sample = sample_data_loader.load_sample(sample_name, scale=0.25)
    self.assertEqual(
        sample.scenario, scenario_module.Scenario.SINGLE_PERSON_IMAGES
    )
    self.assertLen(sample.media_paths, 4)
    self.assertEqual(sample.images.ndim, 4)
    self.assertEqual(sample.images.shape[0], 4)
    self.assertEqual(sample.images.dtype, np.uint8)

  @parameterized.parameters(
      "video/set_01/clip_01.mp4",
      "video/set_02/clip_01.mp4",
      "video/set_03/clip_01.mp4",
      "video/set_04/clip_01.mp4",
  )
  def test_load_bundled_video_with_max_frames_and_scale(
      self, sample_name: str
  ) -> None:
    sample = sample_data_loader.load_sample(
        sample_name, scale=0.25, max_frames=3
    )
    self.assertEqual(
        sample.scenario, scenario_module.Scenario.SINGLE_PERSON_VIDEO
    )
    self.assertLen(sample.media_paths, 1)
    self.assertEqual(sample.images.shape[0], 3)
    self.assertEqual(sample.images.dtype, np.uint8)

  def test_load_local_directory_and_single_image(self) -> None:
    temp_dir = epath.Path(self.create_tempdir().full_path)
    img1 = temp_dir / "set" / "a.jpg"
    img2 = temp_dir / "set" / "b.jpg"
    _write_test_image(img1, size=(40, 20))
    _write_test_image(img2, size=(40, 20))

    single = sample_data_loader.load_sample(img1, scale=0.5)
    self.assertEqual(
        single.scenario, scenario_module.Scenario.SINGLE_PERSON_IMAGE
    )
    self.assertEqual(single.images.shape, (10, 20, 3))

    multi = sample_data_loader.load_sample(temp_dir / "set", scale=0.5)
    self.assertEqual(
        multi.scenario, scenario_module.Scenario.SINGLE_PERSON_IMAGES
    )
    self.assertEqual(multi.images.shape, (2, 10, 20, 3))

  def test_max_frames_does_not_decode_unused_directory_images(self) -> None:
    temp_dir = epath.Path(self.create_tempdir().full_path)
    first_image = temp_dir / "a.jpg"
    unused_image = temp_dir / "b.jpg"
    _write_test_image(first_image, size=(40, 20))
    unused_image.write_bytes(b"not an image")

    sample = sample_data_loader.load_sample(
        temp_dir, max_frames=1, scale=0.5
    )
    self.assertEqual(sample.images.shape, (1, 10, 20, 3))
    self.assertEqual(
        sample.scenario, scenario_module.Scenario.SINGLE_PERSON_IMAGES
    )
    self.assertEqual(sample.media_paths, (first_image, unused_image))
    with self.assertRaises(PIL.Image.UnidentifiedImageError):
      sample_data_loader.load_sample(temp_dir)

  def test_invalid_inputs_raise(self) -> None:
    with self.assertRaisesRegex(ValueError, "scale must be > 0"):
      sample_data_loader.load_sample("single_image/image_01.jpg", scale=0.0)
    with self.assertRaisesRegex(ValueError, "max_frames must be > 0"):
      sample_data_loader.load_sample("single_image/image_01.jpg", max_frames=0)
    with self.assertRaisesRegex(ValueError, "max_frames must be > 0"):
      sample_data_loader.load_sample("single_image/image_01.jpg", max_frames=-1)
    with self.assertRaisesRegex(ValueError, "max_frames must be > 0"):
      sample_data_loader.read_and_scale_video_frames(
          "/unused/video.mp4", max_frames=0
      )
    with self.assertRaisesRegex(ValueError, "scale must be > 0"):
      sample_data_loader.read_and_scale_video_frames(
          "/unused/video.mp4", scale=0.0
      )
    with self.assertRaisesRegex(ValueError, "Invalid relative sample path"):
      sample_data_loader.resolve_media_paths("../escape.jpg")
    with self.assertRaisesRegex(FileNotFoundError, "not found"):
      sample_data_loader.resolve_media_paths("unknown/sample.jpg")
    missing_path = (
        epath.Path(self.create_tempdir().full_path)
        / "nonexistent"
        / "path"
        / "image.jpg"
    )
    with self.assertRaisesRegex(FileNotFoundError, "Media path not found"):
      sample_data_loader.resolve_media_paths(missing_path)

  def test_read_and_scale_video_frames_empty_video_raises(self) -> None:
    with mock.patch.object(
        image_io, "iter_video_rgb_frames", return_value=iter(()), autospec=True
    ):
      with self.assertRaisesRegex(ValueError, "contains no frames"):
        sample_data_loader.read_and_scale_video_frames("/unused/empty.mp4")

  def test_read_and_scale_video_frames_missing_file_raises(self) -> None:
    temp_dir = epath.Path(self.create_tempdir().full_path)
    with self.assertRaises(FileNotFoundError):
      sample_data_loader.read_and_scale_video_frames(temp_dir / "missing.mp4")

  def test_load_sample_honors_exif_orientation_tag(self) -> None:
    temp_dir = epath.Path(self.create_tempdir().full_path)
    image_path = temp_dir / "rotated.jpg"
    exif = PIL.Image.Exif()
    exif[274] = 6
    raw_image = PIL.Image.fromarray(np.full((20, 40, 3), 128, dtype=np.uint8))
    with image_path.open("wb") as f:
      raw_image.save(f, format="JPEG", exif=exif.tobytes())

    sample = sample_data_loader.load_sample(image_path)
    self.assertEqual(sample.images.shape, (40, 20, 3))


if __name__ == "__main__":
  absltest.main()
