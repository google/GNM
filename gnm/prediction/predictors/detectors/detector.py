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

"""2D bounding-box detector interface and bounding-box representation."""

import abc
from collections.abc import Sequence
import dataclasses
from typing import Self, TypeAlias

from gnm.prediction.predictors.core import npz_io
from gnm.prediction.predictors.core import rectangle
import jaxtyping as jt
import numpy as np
import tqdm.autonotebook as tqdm

RGBImage: TypeAlias = jt.UInt8[np.ndarray, "H W 3"]
RGBVideo: TypeAlias = jt.UInt8[np.ndarray, "T H W 3"]


@dataclasses.dataclass(frozen=True, kw_only=True)
class BoundingBox(rectangle.Rectangle):
  """Detected 2D bounding box with a scalar confidence score.

  Attributes:
    top_left: 2D coordinates `(x, y)` of the top-left corner.
    size: Box dimensions `(width, height)`.
    confidence: Detection confidence score.
  """

  confidence: float = 0.0

  def to_npz(self, destination: npz_io.NpzDestination) -> None:
    """Serializes `top_left`, `size`, and `confidence` to NPZ format."""
    npz_io.save_npz(
        destination,
        {
            "top_left": np.asarray(self.top_left, dtype=np.float32),
            "size": np.asarray(self.size, dtype=np.float32),
            "confidence": np.asarray(self.confidence, dtype=np.float32),
        },
    )

  @classmethod
  def from_npz(cls, source: npz_io.NpzSource) -> Self:
    """Deserializes a `BoundingBox` from an NPZ source."""
    arrays = npz_io.load_npz(source)
    return cls(
        top_left=np.asarray(arrays["top_left"], dtype=np.float32),
        size=np.asarray(arrays["size"], dtype=np.float32),
        confidence=float(arrays["confidence"]),
    )

  @classmethod
  def from_points(
      cls,
      points: jt.Real[np.ndarray, "N 2"],
      confidence: float = 0.0,
  ) -> Self:
    """Creates a `BoundingBox` bounding `points` with `confidence`."""
    base_box = super().from_points(points)
    return dataclasses.replace(base_box, confidence=confidence)


@dataclasses.dataclass(frozen=True, kw_only=True)
class Detector(abc.ABC):
  """Abstract base class for 2D bounding-box detectors.

  Attributes:
    verbose: Whether to display a `tqdm` progress bar over image sequences.
  """

  verbose: bool = False

  @abc.abstractmethod
  def predict_from_image(self, image: RGBImage) -> Sequence[BoundingBox]:
    """Detects bounding boxes in a single RGB uint8 image."""

  def predict_from_images(
      self,
      images: jt.UInt8[np.ndarray, "B H W 3"] | Sequence[RGBImage],
  ) -> list[Sequence[BoundingBox]]:
    """Detects bounding boxes sequentially across `images`."""
    return [
        self.predict_from_image(image)
        for image in tqdm.tqdm(
            images,
            disable=not self.verbose,
            desc="Detecting bounding boxes",
        )
    ]

  def predict_from_video(self, video: RGBVideo) -> list[Sequence[BoundingBox]]:
    """Detects bounding boxes across frames of an RGB uint8 `video`."""
    return self.predict_from_images(video)
