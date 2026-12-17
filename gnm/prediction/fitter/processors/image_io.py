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

"""Image and video IO processors for GNM fitting pipelines."""

import abc
from collections.abc import Generator, Iterator, Sequence
import contextlib
import dataclasses
import enum
import io
import math
import os
import shutil
import struct
import tempfile
from typing import Self, TypeAlias

import cv2
from etils import epath
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.processors import base as base_module
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np
import PIL.Image
import PIL.ImageOps

PathOrStr: TypeAlias = epath.PathLike
ImageInput: TypeAlias = PathOrStr | jt.UInt8[np.ndarray, "H W 3"]


class StackAxis(enum.StrEnum):
  """Batch axis that the per-view frame sequence is placed on."""

  FRAME = "frame"
  PERSON = "person"

  def __str__(self) -> str:
    return f"StackAxis.{self.name}"


class FrameSource(abc.ABC):
  """Abstract source yielding `(H, W, 3)` uint8 RGB frames."""

  @abc.abstractmethod
  def iter_frames(self) -> Iterator[jt.UInt8[np.ndarray, "H W 3"]]:
    """Yields RGB frames one at a time."""

  def read_all(self) -> jt.UInt8[np.ndarray, "N H W 3"]:
    """Decodes and returns all frames as a stacked NumPy array."""
    frames = list(self.iter_frames())
    if not frames:
      raise ValueError("FrameSource produced 0 frames.")
    first_shape = frames[0].shape
    for index, frame in enumerate(frames):
      if frame.shape != first_shape:
        raise ValueError(
            f"Frame {index} shape {frame.shape} differs from first frame shape"
            f" {first_shape}."
        )
    return np.stack(frames, axis=0)


@dataclasses.dataclass(frozen=True, kw_only=True)
class ImageListSource(FrameSource):
  """Frames read from an in-memory sequence of image arrays or paths.

  Attributes:
    images: Ordered tuple of file paths or uint8 RGB arrays.
  """

  images: tuple[ImageInput, ...]

  @classmethod
  def create(cls, images: Sequence[ImageInput]) -> Self:
    """Creates an ImageListSource from an image sequence."""
    tuple_images = tuple(images)
    if not tuple_images:
      raise ValueError("ImageListSource requires at least one image.")
    return cls(images=tuple_images)

  def iter_frames(self) -> Iterator[jt.UInt8[np.ndarray, "H W 3"]]:
    """Yields decoded RGB images in order."""
    for image_input in self.images:
      yield _decode_image_input(image_input)


@dataclasses.dataclass(frozen=True, kw_only=True)
class VideoSource(FrameSource):
  """Frames decoded from a single video file.

  Attributes:
    path: Filesystem path to the video file.
  """

  path: PathOrStr

  def iter_frames(self) -> Iterator[jt.UInt8[np.ndarray, "H W 3"]]:
    """Checks `epath.Path(self.path).exists()` and yields all RGB frames."""
    video_path = epath.Path(self.path)
    has_frames = False
    for rgb_frame in iter_video_rgb_frames(video_path):
      yield rgb_frame
      has_frames = True
    if not has_frames:
      raise ValueError(f"Video at {video_path} yielded 0 frames.")


@dataclasses.dataclass(frozen=True, kw_only=True)
class FramesFromVideoSource(FrameSource):
  """Subset of frames decoded from a single video file.

  Attributes:
    path: Filesystem path to the video file.
    frame_indices: Optional explicit tuple of 0-based frame indices to read.
    max_num_frames: Optional cap on the total number of yielded frames.

  Raises:
    ValueError: If frame_indices is provided and empty.
  """

  path: PathOrStr
  frame_indices: tuple[int, ...] | None = None
  max_num_frames: int | None = None

  def __post_init__(self) -> None:
    if self.max_num_frames is not None and self.max_num_frames <= 0:
      raise ValueError(
          "FramesFromVideoSource max_num_frames must be > 0 when provided,"
          f" got {self.max_num_frames}."
      )
    if self.frame_indices is not None:
      object.__setattr__(self, "frame_indices", tuple(self.frame_indices))
      if not self.frame_indices:
        raise ValueError(
            "FramesFromVideoSource frame_indices must be non-empty when"
            " provided."
        )
      if any(index < 0 for index in self.frame_indices):
        raise ValueError(
            "FramesFromVideoSource frame_indices must be non-negative, got"
            f" {self.frame_indices}."
        )

  def iter_frames(self) -> Iterator[jt.UInt8[np.ndarray, "H W 3"]]:
    """Checks `epath.Path(self.path).exists()` and yields RGB frames."""
    video_path = epath.Path(self.path)
    if self.frame_indices is not None:
      target_indices = self.frame_indices[: self.max_num_frames]
      needed_indices = set(target_indices)
      max_needed = max(needed_indices)
      stored_frames: dict[int, jt.UInt8[np.ndarray, "H W 3"]] = {}
      with _open_video_capture(video_path) as capture:
        for frame_index in range(max_needed + 1):
          if not capture.grab():
            break
          if frame_index in needed_indices:
            has_frame, raw_frame = capture.retrieve()
            if not has_frame or raw_frame is None:
              break
            stored_frames[frame_index] = _bgr_frame_to_rgb(raw_frame)
      for index in target_indices:
        if index not in stored_frames:
          raise ValueError(
              f"Frame index {index} out of range for video {video_path}."
          )
        yield stored_frames[index]
    else:
      yielded_count = 0
      with contextlib.closing(iter_video_rgb_frames(video_path)) as frames:
        for rgb in frames:
          yield rgb
          yielded_count += 1
          if (
              self.max_num_frames is not None
              and yielded_count >= self.max_num_frames
          ):
            break
      if yielded_count == 0:
        raise ValueError(f"Video at {video_path} yielded 0 frames.")


@pytree.pytree_dataclass
class ImageProcessor(base_module.Processor):
  """Loads per-view frames and writes a 6D image tensor into `collection`.

  Attributes:
    views: Tuple of `FrameSource` instances, one per synchronized camera view.
    stack_axis: Batch axis (`FRAME` or `PERSON`) along which frames stack.
    image_key: Output routing key for `collection.image`.
  """

  views: tuple[FrameSource, ...] = pytree.field(pytree_node=False)
  stack_axis: StackAxis = pytree.field(
      default=StackAxis.FRAME, pytree_node=False
  )
  image_key: routing.Key[object] = routing.key(
      "collection.image", access=routing.Access.WRITE
  )

  def __post_init__(self) -> None:
    super().__post_init__()
    if not self.views:
      raise ValueError("ImageProcessor requires at least one view in `views`.")
    object.__setattr__(self, "views", tuple(self.views))

  @classmethod
  def from_image(cls, image: ImageInput) -> Self:
    """Creates a single-view processor from one image."""
    source = ImageListSource.create((image,))
    return cls(views=(source,), stack_axis=StackAxis.FRAME)

  @classmethod
  def from_images(cls, images: Sequence[ImageInput]) -> Self:
    """Creates a single-view processor from an image sequence."""
    source = ImageListSource.create(images)
    return cls(views=(source,), stack_axis=StackAxis.FRAME)

  @classmethod
  def from_independent_images(cls, images: Sequence[ImageInput]) -> Self:
    """Creates a multi-person processor stacked along the person axis."""
    source = ImageListSource.create(images)
    return cls(views=(source,), stack_axis=StackAxis.PERSON)

  @classmethod
  def from_video(
      cls,
      path: PathOrStr,
      *,
      frame_indices: Sequence[int] | None = None,
      max_num_frames: int | None = None,
  ) -> Self:
    """Creates a single-view processor from a video file."""
    if frame_indices is None and max_num_frames is None:
      source: FrameSource = VideoSource(path=path)
    else:
      source = FramesFromVideoSource(
          path=path,
          frame_indices=tuple(frame_indices)
          if frame_indices is not None
          else None,
          max_num_frames=max_num_frames,
      )
    return cls(views=(source,), stack_axis=StackAxis.FRAME)

  def process(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters,
  ) -> tuple[collection_module.Collection, param_module.FittingParameters]:
    """Reads all views, stacks them, and writes to collection.image."""
    if not self.views:
      raise ValueError("ImageProcessor requires at least one view in `views`.")
    per_view_frames = [view.read_all() for view in self.views]
    first_view_shape = per_view_frames[0].shape
    for view_index, view_frames in enumerate(per_view_frames):
      if view_frames.shape != first_view_shape:
        raise ValueError(
            "All views must have the same frame count and dimensions, got"
            f" view 0 shape {first_view_shape} vs view {view_index} shape"
            f" {view_frames.shape}."
        )

    # Stack per-view (N, H, W, 3) arrays along view axis to (N, U, H, W, 3).
    stacked_views = np.stack(per_view_frames, axis=1)

    if self.stack_axis == StackAxis.FRAME:
      # (1, N, U, H, W, 3)
      output_tensor = stacked_views[np.newaxis, ...]
    elif self.stack_axis == StackAxis.PERSON:
      # (N, 1, U, H, W, 3)
      output_tensor = stacked_views[:, np.newaxis, ...]
    else:
      raise ValueError(f"Unsupported stack_axis: {self.stack_axis!r}.")

    image_array = jnp.asarray(output_tensor, dtype=jnp.uint8)
    return base_module.apply_container_write(
        collection,
        parameters,
        self.image_key,
        image_array,
    )


def _decode_image_input(
    image_input: ImageInput,
) -> jt.UInt8[np.ndarray, "H W 3"]:
  """Decodes an `epath.PathLike` image or validates an RGB array.

  Args:
    image_input: File path (`epath.PathLike`) or in-memory RGB array.

  Returns:
    Decoded `(H, W, 3)` `uint8` RGB image array.

  Raises:
    FileNotFoundError: If `image_input` is a path that does not exist.
    ValueError: If the image file is empty, decoding fails, or an array input
      does not have shape `(H, W, 3)`.
  """
  if isinstance(image_input, np.ndarray):
    image_array = np.asarray(image_input, dtype=np.uint8)
    if image_array.ndim != 3 or image_array.shape[-1] != 3:
      raise ValueError(
          "Expected 3-channel RGB image (H, W, 3), got shape"
          f" {image_array.shape}."
      )
    return image_array
  image_path = epath.Path(image_input)
  if not image_path.exists():
    raise FileNotFoundError(f"Image file not found: {image_path}")
  raw_bytes = image_path.read_bytes()
  if not raw_bytes:
    raise ValueError(f"Image file at {image_path} is empty.")
  try:
    with PIL.Image.open(
        io.BytesIO(raw_bytes),
        formats=("PNG", "JPEG", "WEBP", "BMP", "TIFF", "GIF"),
    ) as raw_image:
      transposed_image = PIL.ImageOps.exif_transpose(raw_image)
      try:
        rgb_image = np.asarray(
            transposed_image.convert("RGB"),
            dtype=np.uint8,
        )
      finally:
        if transposed_image is not raw_image:
          transposed_image.close()
  except (
      EOFError,
      OSError,
      ValueError,
      SyntaxError,
      struct.error,
      PIL.Image.DecompressionBombError,
  ) as error:
    raise ValueError(
        f"Failed to decode image file at {image_path}: {error}"
    ) from error
  if rgb_image.ndim != 3 or rgb_image.shape[-1] != 3:
    raise ValueError(
        f"Expected decoded RGB image (H, W, 3), got shape {rgb_image.shape}."
    )
  return rgb_image


class _ManagedVideoCapture:
  """Context manager wrapping `cv2.VideoCapture` with remote `epath` staging."""

  def __init__(self, video_path: epath.Path) -> None:
    self._video_path = video_path
    self._capture: cv2.VideoCapture | None = None
    self._temp_file_path: str | None = None

  def _cleanup(self) -> None:
    """Releases the video capture handle and removes any staged temp file."""
    capture = self._capture
    self._capture = None
    temp_file_path = self._temp_file_path
    self._temp_file_path = None
    try:
      if capture is not None:
        capture.release()
    finally:
      if temp_file_path is not None:
        try:
          os.unlink(temp_file_path)
        except FileNotFoundError:
          pass

  def __enter__(self) -> cv2.VideoCapture:
    if not self._video_path.exists():
      raise FileNotFoundError(f"Video file not found: {self._video_path}")
    if self._video_path.is_dir():
      raise IsADirectoryError(
          f"Expected video file, got directory: {self._video_path}"
      )
    raw_path = os.fspath(self._video_path)
    local_path = raw_path
    try:
      if not os.path.isfile(raw_path):
        temp_file = tempfile.NamedTemporaryFile(
            suffix=self._video_path.suffix, delete=False
        )
        self._temp_file_path = temp_file.name
        with temp_file, self._video_path.open("rb") as source_file:
          shutil.copyfileobj(source_file, temp_file)
        local_path = self._temp_file_path
      capture = cv2.VideoCapture(local_path)
      self._capture = capture
      if not capture.isOpened():
        raise ValueError(f"Unable to open video file: {self._video_path}")
      return capture
    except BaseException:
      self._cleanup()
      raise

  def __exit__(self, *unused_args: object) -> None:
    self._cleanup()


def _open_video_capture(video_path: epath.Path) -> _ManagedVideoCapture:
  """Opens `video_path` with OpenCV inside a release-safe context manager."""
  return _ManagedVideoCapture(video_path)


def _bgr_frame_to_rgb(
    raw_frame: np.ndarray,
) -> jt.UInt8[np.ndarray, "H W 3"]:
  """Converts a decoded OpenCV frame to `(H, W, 3)` `uint8` RGB."""
  if raw_frame.ndim == 2:
    rgb = cv2.cvtColor(raw_frame, cv2.COLOR_GRAY2RGB)
  elif raw_frame.ndim == 3 and raw_frame.shape[-1] == 4:
    rgb = cv2.cvtColor(raw_frame, cv2.COLOR_BGRA2RGB)
  elif raw_frame.ndim == 3 and raw_frame.shape[-1] == 3:
    rgb = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB)
  else:
    raise ValueError(
        f"Expected decoded video frame (H, W, 3), got shape {raw_frame.shape}."
    )
  return np.asarray(rgb, dtype=np.uint8)


def iter_video_rgb_frames(
    video_path: PathOrStr,
) -> Generator[jt.UInt8[np.ndarray, "H W 3"], None, None]:
  """Yields decoded `(H, W, 3)` `uint8` RGB frames via `cv2.VideoCapture`."""
  path = epath.Path(video_path)
  with _open_video_capture(path) as capture:
    while True:
      has_frame, raw_frame = capture.read()
      if not has_frame or raw_frame is None:
        break
      yield _bgr_frame_to_rgb(raw_frame)


def count_video_frames(video_path: PathOrStr) -> int:
  """Returns the exact number of decodable frames in `video_path`."""
  path = epath.Path(video_path)
  with _open_video_capture(path) as capture:
    count = 0
    while capture.grab():
      count += 1
    return count


def get_video_fps(video_path: PathOrStr, *, default_fps: float = 0.0) -> float:
  """Returns the positive finite FPS of `video_path`, or `default_fps`."""
  path = epath.Path(video_path)
  with _open_video_capture(path) as capture:
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if math.isfinite(fps) and fps > 0.0:
      return fps
    return default_fps
