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

import io
import os
import pathlib
import shutil
import struct
import tempfile
from unittest import mock

from absl.testing import absltest
import cv2
from etils import epath
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter.processors import image_io
import mediapy as media
import numpy as np
import PIL.Image


def _write_rgb_video(
    video_path: pathlib.Path,
    frames: np.ndarray,
    *,
    fps: float,
) -> None:
  """Writes `(N, H, W, 3)` uint8 RGB frames to `video_path` via OpenCV."""
  height, width = frames.shape[1:3]
  fourcc = cv2.VideoWriter_fourcc(*"mp4v")
  writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
  if not writer.isOpened():
    raise RuntimeError(f"Failed to open cv2.VideoWriter for {video_path}.")
  try:
    for frame in frames:
      writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
  finally:
    writer.release()


class ImageIOTest(absltest.TestCase):

  def test_image_list_source_in_memory_arrays(self) -> None:
    frame1 = np.full((32, 32, 3), 10, dtype=np.uint8)
    frame2 = np.full((32, 32, 3), 20, dtype=np.uint8)
    source = image_io.ImageListSource.create([frame1, frame2])

    all_frames = source.read_all()
    self.assertEqual(all_frames.shape, (2, 32, 32, 3))
    self.assertEqual(all_frames[0, 0, 0, 0], 10)
    self.assertEqual(all_frames[1, 0, 0, 0], 20)

  def test_image_list_source_from_files(self) -> None:
    temp_dir = pathlib.Path(self.create_tempdir().full_path)
    img_path1 = temp_dir / "frame1.png"
    img_path2 = temp_dir / "frame2.png"

    rgb = np.zeros((16, 24, 3), dtype=np.uint8)
    rgb[:, :, 2] = 255
    media.write_image(str(img_path1), rgb)
    rgb[:, :, 0] = 255
    media.write_image(str(img_path2), rgb)

    source = image_io.ImageListSource.create([img_path1, img_path2])
    frames = list(source.iter_frames())
    self.assertLen(frames, 2)
    self.assertEqual(frames[0].shape, (16, 24, 3))
    self.assertEqual(frames[0][0, 0, 2], 255)
    self.assertEqual(frames[1][0, 0, 0], 255)

  def test_video_source(self) -> None:
    temp_dir = pathlib.Path(self.create_tempdir().full_path)
    video_path = temp_dir / "test_video.mp4"

    raw_frames = np.stack(
        [np.full((24, 32, 3), i * 40, dtype=np.uint8) for i in range(5)],
        axis=0,
    )
    _write_rgb_video(video_path, raw_frames, fps=10)

    source = image_io.VideoSource(path=video_path)
    self.assertEqual(source.read_all().shape, (5, 24, 32, 3))

    capped_source = image_io.FramesFromVideoSource(
        path=video_path, max_num_frames=3
    )
    frames = capped_source.read_all()
    self.assertEqual(frames.shape, (3, 24, 32, 3))

    # Test frame indices
    sub_source = image_io.FramesFromVideoSource(
        path=video_path, frame_indices=(0, 2)
    )
    sub_frames = sub_source.read_all()
    self.assertEqual(sub_frames.shape, (2, 24, 32, 3))

    proc_all = image_io.ImageProcessor.from_video(video_path)
    self.assertIsInstance(proc_all.views[0], image_io.VideoSource)
    proc_sub = image_io.ImageProcessor.from_video(
        video_path, frame_indices=(0, 2)
    )
    self.assertIsInstance(proc_sub.views[0], image_io.FramesFromVideoSource)

  def test_frames_from_video_source_empty_frame_indices_raises(self) -> None:
    with self.assertRaises(ValueError):
      image_io.FramesFromVideoSource(path="sample.mp4", frame_indices=())

  def test_image_processor_stack_axis_frame(self) -> None:
    frame1 = np.zeros((20, 30, 3), dtype=np.uint8)
    frame2 = np.zeros((20, 30, 3), dtype=np.uint8)
    proc = image_io.ImageProcessor.from_images([frame1, frame2])

    col = collection_module.Collection.create()
    params = param_module.FittingParameters.create()

    out_col, out_params = proc.process(col, params)
    self.assertIs(out_params, params)
    self.assertEqual(
        pending.require(out_col.image, "image").shape, (1, 2, 1, 20, 30, 3)
    )

  def test_image_processor_stack_axis_person(self) -> None:
    frame1 = np.zeros((20, 30, 3), dtype=np.uint8)
    frame2 = np.zeros((20, 30, 3), dtype=np.uint8)
    proc = image_io.ImageProcessor.from_independent_images([frame1, frame2])

    col = collection_module.Collection.create()
    params = param_module.FittingParameters.create()

    out_col, _ = proc.process(col, params)
    self.assertEqual(
        pending.require(out_col.image, "image").shape, (2, 1, 1, 20, 30, 3)
    )

  def test_image_processor_mismatched_views_raises(self) -> None:
    view0 = [np.zeros((10, 10, 3), dtype=np.uint8)]
    view1 = [np.zeros((10, 12, 3), dtype=np.uint8)]
    proc = image_io.ImageProcessor(
        views=(
            image_io.ImageListSource.create(view0),
            image_io.ImageListSource.create(view1),
        )
    )

    col = collection_module.Collection.create()
    params = param_module.FittingParameters.create()

    with self.assertRaises(ValueError):
      proc.process(col, params)

  def test_image_list_source_and_processor_epath_mock(self) -> None:
    virtual_path = epath.Path("/virtual/ws/sample.png")
    rgb_source = np.zeros((10, 14, 3), dtype=np.uint8)
    rgb_source[:, :, 0] = 210
    rgb_source[:, :, 1] = 120
    rgb_source[:, :, 2] = 30
    png_bytes = media.compress_image(rgb_source, fmt="png")

    def fake_exists(original_fn, path):
      if str(path) == str(virtual_path):
        return True
      return original_fn(path)

    def fake_open(original_fn, path, mode):
      if str(path) == str(virtual_path):
        return io.BytesIO(png_bytes)
      return original_fn(path, mode)

    with epath.testing.mock_epath(exists=fake_exists, open=fake_open):
      source = image_io.ImageListSource.create(
          [virtual_path, str(virtual_path)]
      )
      decoded_frames = source.read_all()
      self.assertEqual(decoded_frames.shape, (2, 10, 14, 3))
      self.assertEqual(decoded_frames[0, 0, 0, 0], 210)
      self.assertEqual(decoded_frames[0, 0, 0, 1], 120)
      self.assertEqual(decoded_frames[0, 0, 0, 2], 30)
      np.testing.assert_array_equal(decoded_frames[0], decoded_frames[1])

      processor = image_io.ImageProcessor.from_images([virtual_path])
      out_col, _ = processor.process(
          collection_module.Collection.create(),
          param_module.FittingParameters.create(),
      )
      out_image = pending.require(out_col.image, "image")
      self.assertEqual(out_image.shape, (1, 1, 1, 10, 14, 3))
      self.assertEqual(int(out_image[0, 0, 0, 0, 0, 0]), 210)
      self.assertEqual(int(out_image[0, 0, 0, 0, 0, 1]), 120)
      self.assertEqual(int(out_image[0, 0, 0, 0, 0, 2]), 30)

  def test_empty_image_file_raises_value_error(self) -> None:
    temp_dir = pathlib.Path(self.create_tempdir().full_path)
    empty_path = temp_dir / "empty.png"
    empty_path.write_bytes(b"")
    source = image_io.ImageListSource.create([empty_path])
    with self.assertRaisesRegex(ValueError, "is empty"):
      source.read_all()

  def test_corrupt_image_file_raises_value_error(self) -> None:
    temp_dir = pathlib.Path(self.create_tempdir().full_path)
    corrupt_path = temp_dir / "corrupt.png"
    corrupt_path.write_bytes(b"not-a-valid-image")
    source = image_io.ImageListSource.create([corrupt_path])
    with self.assertRaisesRegex(ValueError, "Failed to decode image file"):
      source.read_all()

  def test_palette_png_decodes_to_rgb_colors(self) -> None:
    temp_dir = pathlib.Path(self.create_tempdir().full_path)
    palette_path = temp_dir / "palette.png"

    indices = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    palette_img = PIL.Image.fromarray(indices, mode="P")
    palette_img.putpalette([10, 200, 40, 250, 15, 90])
    palette_img.save(palette_path, format="PNG")

    decoded = image_io.ImageListSource.create([palette_path]).read_all()
    expected = np.array(
        [[
            [[10, 200, 40], [250, 15, 90]],
            [[250, 15, 90], [10, 200, 40]],
        ]],
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(decoded, expected)

  def test_rgba_and_grayscale_png_decode_to_rgb(self) -> None:
    temp_dir = pathlib.Path(self.create_tempdir().full_path)
    rgba_path = temp_dir / "rgba.png"
    gray_path = temp_dir / "gray.png"

    rgba = np.full((6, 8, 4), (12, 34, 56, 128), dtype=np.uint8)
    PIL.Image.fromarray(rgba, mode="RGBA").save(rgba_path, format="PNG")
    gray = np.full((6, 8), 77, dtype=np.uint8)
    PIL.Image.fromarray(gray, mode="L").save(gray_path, format="PNG")

    decoded = image_io.ImageListSource.create(
        [rgba_path, gray_path]
    ).read_all()
    self.assertEqual(decoded.shape, (2, 6, 8, 3))
    np.testing.assert_array_equal(
        decoded[0], np.full((6, 8, 3), (12, 34, 56), dtype=np.uint8)
    )
    np.testing.assert_array_equal(
        decoded[1], np.full((6, 8, 3), 77, dtype=np.uint8)
    )

  def test_exif_orientation_transposes_on_decode(self) -> None:
    temp_dir = pathlib.Path(self.create_tempdir().full_path)
    exif_path = temp_dir / "oriented.jpg"

    # Stored as 6x10 (H=6, W=10) with EXIF Orientation=6 (90 CW in viewer ->
    # exif_transpose rotates 270 CW / 90 CCW, yielding (10, 6, 3)).
    raw = np.zeros((6, 10, 3), dtype=np.uint8)
    raw[0, 0] = (200, 50, 25)
    img = PIL.Image.fromarray(raw, mode="RGB")
    exif = img.getexif()
    exif[0x0112] = 6  # Orientation tag: Rotate 90 CW
    img.save(exif_path, format="JPEG", exif=exif.tobytes(), quality=95)

    decoded = image_io.ImageListSource.create([exif_path]).read_all()
    self.assertEqual(decoded.shape, (1, 10, 6, 3))

  def test_decode_normalizes_pillow_parse_and_bomb_errors(self) -> None:
    temp_dir = pathlib.Path(self.create_tempdir().full_path)
    img_path = temp_dir / "sample.png"
    PIL.Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(
        img_path, format="PNG"
    )
    for exc in (
        SyntaxError("corrupt PNG chunk"),
        struct.error("bad EXIF IFD"),
        PIL.Image.DecompressionBombError("oversized image"),
    ):
      with mock.patch.object(PIL.Image, "open", side_effect=exc):
        with self.assertRaisesRegex(ValueError, "Failed to decode image file"):
          image_io.ImageListSource.create([img_path]).read_all()

  def test_frames_from_video_source_validates_bounds_and_slices_before_decode(
      self,
  ) -> None:
    temp_dir = pathlib.Path(self.create_tempdir().full_path)
    video_path = temp_dir / "clip.mp4"
    frames = np.stack(
        [
            np.full((16, 16, 3), index * 40, dtype=np.uint8)
            for index in range(4)
        ],
        axis=0,
    )
    _write_rgb_video(video_path, frames, fps=10)

    with self.assertRaisesRegex(ValueError, "max_num_frames"):
      image_io.FramesFromVideoSource(path=video_path, max_num_frames=0)
    with self.assertRaisesRegex(ValueError, "max_num_frames"):
      image_io.FramesFromVideoSource(path=video_path, max_num_frames=-2)
    with self.assertRaisesRegex(ValueError, "non-negative"):
      image_io.FramesFromVideoSource(path=video_path, frame_indices=(-1, 0))

    # Index 99 is out of range, but max_num_frames=2 slices before decoding so
    # only indices (0, 2) are decoded and yielded.
    source = image_io.FramesFromVideoSource(
        path=video_path, frame_indices=(0, 2, 99), max_num_frames=2
    )
    decoded = source.read_all()
    self.assertEqual(decoded.shape, (2, 16, 16, 3))

  def test_video_source_decodes_rgb_channel_order(self) -> None:
    temp_dir = pathlib.Path(self.create_tempdir().full_path)
    video_path = temp_dir / "red.mp4"
    frames = np.zeros((2, 16, 16, 3), dtype=np.uint8)
    frames[:, :, :, 0] = 220
    _write_rgb_video(video_path, frames, fps=10)

    decoded = image_io.VideoSource(path=video_path).read_all()
    self.assertEqual(decoded.shape, (2, 16, 16, 3))
    self.assertGreater(int(decoded[0, 8, 8, 0]), 150)
    self.assertLess(int(decoded[0, 8, 8, 2]), 50)

  def test_video_source_unopenable_file_raises_value_error(self) -> None:
    temp_dir = pathlib.Path(self.create_tempdir().full_path)
    bad_path = temp_dir / "corrupt.mp4"
    bad_path.write_bytes(b"not a video")
    with self.assertRaisesRegex(ValueError, "Unable to open video file"):
      image_io.VideoSource(path=bad_path).read_all()

  def test_iter_video_rgb_frames_missing_file_raises_file_not_found(
      self,
  ) -> None:
    temp_dir = pathlib.Path(self.create_tempdir().full_path)
    missing_path = temp_dir / "missing.mp4"
    with self.assertRaises(FileNotFoundError):
      list(image_io.iter_video_rgb_frames(missing_path))

  def test_count_video_frames_counts_local_and_raises_on_invalid(self) -> None:
    temp_dir = pathlib.Path(self.create_tempdir().full_path)
    video_path = temp_dir / "five_frames.mp4"
    raw_frames = np.stack(
        [
            np.full((16, 16, 3), index * 40, dtype=np.uint8)
            for index in range(5)
        ],
        axis=0,
    )
    _write_rgb_video(video_path, raw_frames, fps=10)
    self.assertEqual(image_io.count_video_frames(video_path), 5)

    with self.assertRaises(FileNotFoundError):
      image_io.count_video_frames(temp_dir / "missing.mp4")

    corrupt_path = temp_dir / "corrupt.mp4"
    corrupt_path.write_bytes(b"not a video")
    with self.assertRaisesRegex(ValueError, "Unable to open video file"):
      image_io.count_video_frames(corrupt_path)

  def test_bgr_frame_to_rgb_converts_formats_and_rejects_bad_shape(
      self,
  ) -> None:
    bgr_frame = np.zeros((4, 5, 3), dtype=np.uint8)
    bgr_frame[:, :, 0] = 30
    bgr_frame[:, :, 1] = 120
    bgr_frame[:, :, 2] = 210
    rgb_from_bgr = image_io._bgr_frame_to_rgb(bgr_frame)
    self.assertEqual(rgb_from_bgr.shape, (4, 5, 3))
    np.testing.assert_array_equal(rgb_from_bgr[0, 0], [210, 120, 30])

    gray_frame = np.full((4, 5), 128, dtype=np.uint8)
    rgb_from_gray = image_io._bgr_frame_to_rgb(gray_frame)
    self.assertEqual(rgb_from_gray.shape, (4, 5, 3))
    np.testing.assert_array_equal(rgb_from_gray[0, 0], [128, 128, 128])

    bgra_frame = np.zeros((4, 5, 4), dtype=np.uint8)
    bgra_frame[:, :, 0] = 30
    bgra_frame[:, :, 1] = 120
    bgra_frame[:, :, 2] = 210
    bgra_frame[:, :, 3] = 255
    rgb_from_bgra = image_io._bgr_frame_to_rgb(bgra_frame)
    self.assertEqual(rgb_from_bgra.shape, (4, 5, 3))
    np.testing.assert_array_equal(rgb_from_bgra[0, 0], [210, 120, 30])

    with self.assertRaisesRegex(ValueError, "Expected decoded video frame"):
      image_io._bgr_frame_to_rgb(np.zeros((5,), dtype=np.uint8))
    with self.assertRaisesRegex(ValueError, "Expected decoded video frame"):
      image_io._bgr_frame_to_rgb(np.zeros((4, 5, 5), dtype=np.uint8))

  def test_frames_from_video_source_decodes_rgb_indices_or_raises(
      self,
  ) -> None:
    temp_dir = pathlib.Path(self.create_tempdir().full_path)
    video_path = temp_dir / "rgb_sequence.mp4"
    red_frame = np.zeros((16, 16, 3), dtype=np.uint8)
    red_frame[:, :, 0] = 220
    green_frame = np.zeros((16, 16, 3), dtype=np.uint8)
    green_frame[:, :, 1] = 220
    blue_frame = np.zeros((16, 16, 3), dtype=np.uint8)
    blue_frame[:, :, 2] = 220
    _write_rgb_video(
        video_path,
        np.stack([red_frame, green_frame, blue_frame], axis=0),
        fps=10,
    )

    source = image_io.FramesFromVideoSource(
        path=video_path, frame_indices=(2, 0)
    )
    decoded = source.read_all()
    self.assertEqual(decoded.shape, (2, 16, 16, 3))
    self.assertGreater(int(decoded[0, 8, 8, 2]), 150)
    self.assertLess(int(decoded[0, 8, 8, 0]), 50)
    self.assertGreater(int(decoded[1, 8, 8, 0]), 150)
    self.assertLess(int(decoded[1, 8, 8, 2]), 50)

    out_of_range_source = image_io.FramesFromVideoSource(
        path=video_path, frame_indices=(0, 10)
    )
    with self.assertRaisesRegex(ValueError, "out of range"):
      out_of_range_source.read_all()

  def test_remote_epath_video_helpers_stage_and_delete_temp_files(
      self,
  ) -> None:
    temp_dir = pathlib.Path(self.create_tempdir().full_path)
    source_video = temp_dir / "source.mp4"
    frames = np.zeros((2, 16, 16, 3), dtype=np.uint8)
    frames[:, :, :, 0] = 220
    _write_rgb_video(source_video, frames, fps=10)
    video_bytes = source_video.read_bytes()

    virtual_path = epath.Path("/virtual/ws/sample.mp4")
    corrupt_virtual_path = epath.Path("/virtual/ws/corrupt.mp4")

    def fake_exists(original_fn, path):
      if str(path) in (str(virtual_path), str(corrupt_virtual_path)):
        return True
      return original_fn(path)

    def fake_open(original_fn, path, mode):
      if str(path) == str(virtual_path):
        return io.BytesIO(video_bytes)
      if str(path) == str(corrupt_virtual_path):
        return io.BytesIO(b"not a video")
      return original_fn(path, mode)

    staged_paths: list[str] = []
    real_named_temp_file = tempfile.NamedTemporaryFile

    def spy_named_temp_file(*args, **kwargs):
      handle = real_named_temp_file(*args, **kwargs)
      staged_paths.append(handle.name)
      return handle

    with (
        epath.testing.mock_epath(exists=fake_exists, open=fake_open),
        mock.patch.object(
            tempfile, "NamedTemporaryFile", side_effect=spy_named_temp_file
        ),
    ):
      decoded = image_io.VideoSource(path=virtual_path).read_all()
      self.assertEqual(decoded.shape, (2, 16, 16, 3))
      self.assertGreater(int(decoded[0, 8, 8, 0]), 150)

      indexed = image_io.FramesFromVideoSource(
          path=virtual_path, frame_indices=(1, 0)
      ).read_all()
      self.assertEqual(indexed.shape, (2, 16, 16, 3))

      self.assertEqual(image_io.count_video_frames(virtual_path), 2)
      self.assertAlmostEqual(
          image_io.get_video_fps(virtual_path, default_fps=25.0), 10.0, places=1
      )

      with self.assertRaisesRegex(ValueError, "Unable to open video file"):
        image_io.VideoSource(path=corrupt_virtual_path).read_all()

    self.assertLen(staged_paths, 5)
    for staged_path in staged_paths:
      self.assertTrue(staged_path.endswith(".mp4"))
      self.assertFalse(os.path.exists(staged_path))

  def test_get_video_fps_returns_fps_or_default_and_raises_invalid(
      self,
  ) -> None:
    temp_dir = pathlib.Path(self.create_tempdir().full_path)
    video_path = temp_dir / "ten_fps.mp4"
    frames = np.zeros((2, 16, 16, 3), dtype=np.uint8)
    _write_rgb_video(video_path, frames, fps=10)
    self.assertAlmostEqual(
        image_io.get_video_fps(video_path, default_fps=25.0), 10.0, places=1
    )

    for bad_fps in (0.0, -5.0, float("nan"), float("inf")):
      fake_capture = mock.MagicMock()
      fake_capture.get.return_value = bad_fps
      with mock.patch.object(image_io, "_open_video_capture") as mock_open:
        mock_open.return_value.__enter__.return_value = fake_capture
        self.assertEqual(
            image_io.get_video_fps(video_path, default_fps=25.0), 25.0
        )

    with self.assertRaises(FileNotFoundError):
      image_io.get_video_fps(temp_dir / "missing.mp4")

    corrupt_path = temp_dir / "corrupt.mp4"
    corrupt_path.write_bytes(b"not a video")
    with self.assertRaisesRegex(ValueError, "Unable to open video file"):
      image_io.get_video_fps(corrupt_path)

  def test_managed_video_capture_unlinks_temp_file_on_errors(self) -> None:
    virtual_path = epath.Path("/virtual/ws/error_case.mp4")

    def fake_exists(original_fn, path):
      if str(path) == str(virtual_path):
        return True
      return original_fn(path)

    staged_paths: list[str] = []
    real_named_temp_file = tempfile.NamedTemporaryFile

    def spy_named_temp_file(*args, **kwargs):
      handle = real_named_temp_file(*args, **kwargs)
      staged_paths.append(handle.name)
      return handle

    def failing_open(original_fn, path, mode):
      if str(path) == str(virtual_path):
        raise OSError("remote open failed")
      return original_fn(path, mode)

    def working_open(original_fn, path, mode):
      if str(path) == str(virtual_path):
        return io.BytesIO(b"video bytes")
      return original_fn(path, mode)

    with mock.patch.object(
        tempfile, "NamedTemporaryFile", side_effect=spy_named_temp_file
    ):
      with epath.testing.mock_epath(exists=fake_exists, open=failing_open):
        with self.assertRaisesRegex(OSError, "remote open failed"):
          with image_io._open_video_capture(virtual_path):
            pass

      with (
          epath.testing.mock_epath(exists=fake_exists, open=working_open),
          mock.patch.object(
              shutil, "copyfileobj", side_effect=KeyboardInterrupt
          ),
      ):
        with self.assertRaises(KeyboardInterrupt):
          with image_io._open_video_capture(virtual_path):
            pass

      with (
          epath.testing.mock_epath(exists=fake_exists, open=working_open),
          mock.patch.object(
              cv2, "VideoCapture", side_effect=cv2.error("sandbox open error")
          ),
      ):
        with self.assertRaises(cv2.error):
          with image_io._open_video_capture(virtual_path):
            pass

      fake_capture = mock.MagicMock()
      fake_capture.isOpened.return_value = True
      fake_capture.release.side_effect = cv2.error("sandbox release error")
      with (
          epath.testing.mock_epath(exists=fake_exists, open=working_open),
          mock.patch.object(cv2, "VideoCapture", return_value=fake_capture),
      ):
        with self.assertRaises(cv2.error):
          with image_io._open_video_capture(virtual_path):
            pass

    self.assertLen(staged_paths, 4)
    for staged_path in staged_paths:
      self.assertFalse(os.path.exists(staged_path))

  def test_open_video_capture_directory_raises_without_staging(self) -> None:
    temp_dir = epath.Path(self.create_tempdir().full_path)
    with mock.patch.object(tempfile, "NamedTemporaryFile") as mock_temp_file:
      with self.assertRaises(IsADirectoryError):
        with image_io._open_video_capture(temp_dir):
          pass
    mock_temp_file.assert_not_called()


if __name__ == "__main__":
  absltest.main()
