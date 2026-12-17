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

"""Loaders for facial fitting sample media (images and videos)."""

import dataclasses

from etils import epath
from gnm.prediction.fitter.processors import image_io
from gnm.prediction.fitter.scenarios import scenario as scenario_module
import jaxtyping as jt
import numpy as np
import PIL.Image
import PIL.ImageOps

_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
)
_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mov", ".avi", ".mkv"})

_PACKAGE_NAME = __package__ or "gnm.prediction.fitter"
_SAMPLE_DATA_DIR = epath.resource_path(_PACKAGE_NAME) / "sample_data"
_MISSING_SAMPLE_DATA_MESSAGE = (
    "Bundled GNM fitting sample data directory not found: {sample_data_dir}."
)


class GNMSampleDataNotFoundError(FileNotFoundError):
  """Raised when bundled GNM fitting sample data is unavailable."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class LoadedSample:
  """Loaded fitting sample media ready for a live precompute pipeline.

  Attributes:
    scenario: Resolved fitting `Scenario` enum member.
    media_paths: Tuple of filesystem paths to the resolved media files.
    images: Loaded RGB image `(H, W, 3)` for single-image scenarios or stacked
      RGB frames `(N, H, W, 3)` for multi-image/video scenarios.
    image_processor: `ImageProcessor` configured with `images`.
  """

  scenario: scenario_module.Scenario
  media_paths: tuple[epath.Path, ...]
  images: jt.UInt8[np.ndarray, "H W 3"] | jt.UInt8[np.ndarray, "N H W 3"]
  image_processor: image_io.ImageProcessor


def resolve_media_paths(
    path_or_name: epath.PathLike,
) -> tuple[epath.Path, ...]:
  """Resolves a local file/directory or bundled sample media path.

  Args:
    path_or_name: Local file/directory path or relative bundled sample name (for
      example, `"single_image/image_01.jpg"`, `"same_person_images/set_01"`, or
      `"video/set_01/clip_01.mp4"`).

  Returns:
    Ordered tuple of resolved media file paths.

  Raises:
    FileNotFoundError: If the target path or bundled sample does not exist, or
      if a directory contains no image files.
    ValueError: If a relative sample name attempts parent-directory traversal.
  """
  candidate = epath.Path(path_or_name)
  if candidate.exists():
    return _collect_paths(candidate)

  if candidate.is_absolute():
    raise FileNotFoundError(f"Media path not found: {candidate}")

  normalized_name = _normalize_relative_sample_name(str(path_or_name))
  return _resolve_bundled_sample_media_paths(normalized_name)


def load_sample(
    path_or_name: epath.PathLike,
    *,
    scale: float = 1.0,
    max_frames: int | None = None,
) -> LoadedSample:
  """Loads sample images or video frames into a `LoadedSample` bundle.

  Args:
    path_or_name: Local image/video/directory path or relative sample name (for
      example, `"single_image/image_01.jpg"`, `"same_person_images/set_01"`, or
      `"video/set_01/clip_01.mp4"`).
    scale: Spatial scaling factor applied to loaded frames (default `1.0`).
    max_frames: Optional maximum number of frames to read from video or
      multi-image inputs.

  Returns:
    `LoadedSample` containing the resolved scenario, media paths, RGB array, and
    configured `ImageProcessor`.

  Raises:
    ValueError: If `scale <= 0`, `max_frames <= 0`, or a video contains zero
      frames.
    FileNotFoundError: If the target path or sample name does not exist.
  """
  if scale <= 0.0:
    raise ValueError(f"scale must be > 0, got {scale}.")
  if max_frames is not None and max_frames <= 0:
    raise ValueError(f"max_frames must be > 0, got {max_frames}.")

  media_paths = resolve_media_paths(path_or_name)

  if (
      len(media_paths) == 1
      and media_paths[0].suffix.lower() in _VIDEO_EXTENSIONS
  ):
    images = read_and_scale_video_frames(
        media_paths[0],
        max_frames=max_frames,
        scale=scale,
    )
    scenario = scenario_module.Scenario.SINGLE_PERSON_VIDEO
    image_processor = image_io.ImageProcessor.from_images(list(images))
  elif len(media_paths) == 1:
    images = _read_and_scale_rgb_image(media_paths[0], scale=scale)
    scenario = scenario_module.Scenario.SINGLE_PERSON_IMAGE
    image_processor = image_io.ImageProcessor.from_images([images])
  else:
    loaded_frames = [
        _read_and_scale_rgb_image(path, scale=scale) for path in media_paths
    ]
    if max_frames is not None:
      loaded_frames = loaded_frames[:max_frames]
    images = np.stack(loaded_frames, axis=0)
    scenario = scenario_module.Scenario.SINGLE_PERSON_IMAGES
    image_processor = image_io.ImageProcessor.from_images(loaded_frames)

  return LoadedSample(
      scenario=scenario,
      media_paths=media_paths,
      images=images,
      image_processor=image_processor,
  )


def read_and_scale_video_frames(
    video_path: epath.PathLike,
    *,
    max_frames: int | None = None,
    scale: float = 1.0,
) -> jt.UInt8[np.ndarray, "F H W 3"]:
  """Reads RGB frames from a video file and optionally resizes them.

  Args:
    video_path: Filesystem path to the video file.
    max_frames: Optional maximum number of frames to read.
    scale: Spatial scaling factor applied to each frame (default `1.0`).

  Returns:
    Stacked uint8 RGB frames array of shape `(F, H, W, 3)`.

  Raises:
    FileNotFoundError: If `video_path` does not exist.
    ValueError: If `scale <= 0`, `max_frames <= 0`, or `video_path` yields zero
      frames.
  """
  if scale <= 0.0:
    raise ValueError(f"scale must be > 0, got {scale}.")
  if max_frames is not None and max_frames <= 0:
    raise ValueError(f"max_frames must be > 0, got {max_frames}.")
  frames: list[jt.UInt8[np.ndarray, "H W 3"]] = []
  for frame in image_io.iter_video_rgb_frames(video_path):
    if scale != 1.0:
      new_height = max(1, int(round(frame.shape[0] * scale)))
      new_width = max(1, int(round(frame.shape[1] * scale)))
      frame = PIL.Image.fromarray(frame).resize(
          (new_width, new_height), PIL.Image.Resampling.LANCZOS
      )
    frames.append(np.asarray(frame, dtype=np.uint8))
    if max_frames is not None and len(frames) >= max_frames:
      break
  if not frames:
    raise ValueError(f"Video {video_path} contains no frames.")
  return np.stack(frames, axis=0)


def _read_and_scale_rgb_image(
    image_path: epath.Path,
    *,
    scale: float = 1.0,
) -> jt.UInt8[np.ndarray, "H W 3"]:
  """Reads an EXIF-oriented RGB image and optionally resizes it."""
  with image_path.open("rb") as f:
    with PIL.Image.open(f) as raw_image:
      image = PIL.ImageOps.exif_transpose(raw_image).convert("RGB")
  if scale != 1.0:
    resized_width = max(1, int(round(image.width * scale)))
    resized_height = max(1, int(round(image.height * scale)))
    image = image.resize(
        (resized_width, resized_height), PIL.Image.Resampling.BILINEAR
    )
  return np.asarray(image, dtype=np.uint8)


def _collect_paths(candidate: epath.Path) -> tuple[epath.Path, ...]:
  """Returns sorted image paths from a directory or a single-element tuple."""
  if candidate.is_dir():
    image_paths = tuple(
        sorted(
            path
            for path in candidate.iterdir()
            if path.suffix.lower() in _IMAGE_EXTENSIONS
        )
    )
    if not image_paths:
      raise FileNotFoundError(f"No image files found in {candidate}.")
    return image_paths
  return (candidate,)


def _resolve_bundled_sample_media_paths(
    sample_name: str,
) -> tuple[epath.Path, ...]:
  """Resolves relative sample media paths from the bundled `sample_data` dir."""
  if not _SAMPLE_DATA_DIR.exists():
    raise GNMSampleDataNotFoundError(
        _MISSING_SAMPLE_DATA_MESSAGE.format(sample_data_dir=_SAMPLE_DATA_DIR)
    )
  candidate = _SAMPLE_DATA_DIR / sample_name
  if not candidate.exists():
    raise FileNotFoundError(
        f"Sample media {sample_name!r} not found in {_SAMPLE_DATA_DIR}."
    )
  return _collect_paths(candidate)


def _normalize_relative_sample_name(sample_name: str) -> str:
  """Normalizes and validates a relative sample path string."""
  raw_parts = sample_name.replace("\\", "/").split("/")
  parts = [part for part in raw_parts if part and part != "."]
  if not parts or any(part == ".." for part in raw_parts):
    raise ValueError(f"Invalid relative sample path: {sample_name!r}")
  return "/".join(parts)
