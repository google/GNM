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

"""2D bounding-box detection, tracking, and constant processors."""

import itertools
from typing import Self

from gnm.prediction.fitter import bounding_box
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.processors import base as base_module
from gnm.prediction.predictors.detectors import detector as detector_module
from gnm.prediction.predictors.trackers import tracker as tracker_module
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np


@pytree.pytree_dataclass
class DetectorTrackerBoxProcessor(base_module.Processor):
  """Detects and tracks 2D bounding boxes across video frames.

  Attributes:
    tracker: Multi-frame bounding-box tracker (`ConfidenceTracker` or
      `LandmarkTracker`).
    detector: Optional per-frame bounding-box detector. When `None`, passes
      `boxes_per_frame=None` to `tracker.track_in_video` so trackers owning an
      internal detector (such as `LandmarkTracker`) run detection only when
      needed.
    confidence_threshold: Minimum per-box confidence retained before tracking
      (when `detector` is set) and when writing output boxes.
    image_key: Input routing key reading RGB uint8 images of shape `(P, F, U, H,
      W, 3)` from `collection.image`.
    boxes_key: Output routing key writing `bounding_box.BoundingBox` to
      `collection.boxes`.
  """

  tracker: tracker_module.Tracker = pytree.field(pytree_node=False)
  detector: detector_module.Detector | None = pytree.field(
      default=None, pytree_node=False
  )
  confidence_threshold: float = pytree.field(default=0.0, pytree_node=False)
  image_key: routing.Key[object] = routing.key(
      "collection.image",
      access=routing.Access.READ,
  )
  boxes_key: routing.Key[bounding_box.BoundingBox] = routing.key(
      "collection.boxes",
      access=routing.Access.WRITE,
      payload_type=bounding_box.BoundingBox,
  )

  def process(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters,
  ) -> tuple[collection_module.Collection, param_module.FittingParameters]:
    """Detects and tracks the top-1 bounding box tube per person and view.

    Args:
      collection: Observation container with populated `image`.
      parameters: Fitting parameter container (passed through unchanged).

    Returns:
      Updated `(collection, parameters)` with `BoundingBox` at `boxes_key`.

    Raises:
      ValueError: If `collection.image` is `PENDING`/`None`.
    """
    raw_image = pending.require(
        self.read_from(collection, parameters, self.image_key),
        self.image_key,
    )
    image_uint8 = np.asarray(raw_image, dtype=np.uint8)
    num_image_people, num_frames, num_views = image_uint8.shape[:3]

    xyxy = np.full(
        (num_image_people, num_frames, num_views, 4), np.nan, dtype=np.float32
    )
    confidence = np.zeros(
        (num_image_people, num_frames, num_views), dtype=np.float32
    )
    mask = np.zeros((num_image_people, num_frames, num_views), dtype=bool)

    for person_index, view_index in itertools.product(
        range(num_image_people), range(num_views)
    ):
      video_rgb = image_uint8[person_index, :, view_index]
      boxes_per_frame = _detect_and_filter_video(
          self.detector, video_rgb, self.confidence_threshold
      )
      tubes = self.tracker.track_in_video(
          video_rgb, boxes_per_frame=boxes_per_frame
      )
      if tubes:
        for frame_index, det_box in enumerate(tubes[0].boxes[:num_frames]):
          if (
              det_box is not None
              and det_box.confidence >= self.confidence_threshold
          ):
            xyxy[person_index, frame_index, view_index] = det_box.xyxy
            confidence[person_index, frame_index, view_index] = float(
                det_box.confidence
            )
            mask[person_index, frame_index, view_index] = True

    output_boxes = bounding_box.BoundingBox.create(
        xyxy=jnp.asarray(xyxy),
        confidence=jnp.asarray(confidence),
        mask=jnp.asarray(mask),
    )
    return self.write_to(
        collection,
        parameters,
        self.boxes_key,
        output_boxes,
    )


@pytree.pytree_dataclass
class IndependentImageBoxProcessor(base_module.Processor):
  """Detects the top-1 2D bounding box independently per frame without tracking.

  Attributes:
    detector: Per-frame 2D bounding-box detector.
    confidence_threshold: Minimum detection confidence score to keep.
    image_key: Input routing key reading RGB uint8 images of shape `(P, F, U, H,
      W, 3)` from `collection.image`.
    boxes_key: Output routing key writing `bounding_box.BoundingBox` to
      `collection.boxes`.
  """

  detector: detector_module.Detector = pytree.field(pytree_node=False)
  confidence_threshold: float = pytree.field(default=0.0, pytree_node=False)
  image_key: routing.Key[object] = routing.key(
      "collection.image",
      access=routing.Access.READ,
  )
  boxes_key: routing.Key[bounding_box.BoundingBox] = routing.key(
      "collection.boxes",
      access=routing.Access.WRITE,
      payload_type=bounding_box.BoundingBox,
  )

  def process(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters,
  ) -> tuple[collection_module.Collection, param_module.FittingParameters]:
    """Detects the highest-confidence bounding box per person, frame, and view.

    Args:
      collection: Observation container with populated `image`.
      parameters: Fitting parameter container (passed through unchanged).

    Returns:
      Updated `(collection, parameters)` with `BoundingBox` at `boxes_key`.

    Raises:
      ValueError: If `collection.image` is `PENDING`/`None`.
    """
    raw_image = pending.require(
        self.read_from(collection, parameters, self.image_key),
        self.image_key,
    )
    image_uint8 = np.asarray(raw_image, dtype=np.uint8)
    num_image_people, num_frames, num_views = image_uint8.shape[:3]

    xyxy = np.full(
        (num_image_people, num_frames, num_views, 4), np.nan, dtype=np.float32
    )
    confidence = np.zeros(
        (num_image_people, num_frames, num_views), dtype=np.float32
    )
    mask = np.zeros((num_image_people, num_frames, num_views), dtype=bool)

    for person_index, view_index in itertools.product(
        range(num_image_people), range(num_views)
    ):
      detected_per_frame = self.detector.predict_from_images(
          image_uint8[person_index, :, view_index]
      )
      for frame_index, frame_boxes in enumerate(
          detected_per_frame[:num_frames]
      ):
        kept = [
            box
            for box in frame_boxes
            if box.confidence >= self.confidence_threshold
        ]
        if kept:
          det_box = max(kept, key=lambda box: box.confidence)
          xyxy[person_index, frame_index, view_index] = det_box.xyxy
          confidence[person_index, frame_index, view_index] = float(
              det_box.confidence
          )
          mask[person_index, frame_index, view_index] = True

    output_boxes = bounding_box.BoundingBox.create(
        xyxy=jnp.asarray(xyxy),
        confidence=jnp.asarray(confidence),
        mask=jnp.asarray(mask),
    )
    return self.write_to(
        collection,
        parameters,
        self.boxes_key,
        output_boxes,
    )


@pytree.pytree_dataclass
class ConstantBoxProcessor(base_module.Processor):
  """Writes a constant `BoundingBox` (or `xyxy` array) into `collection.boxes`.

  Attributes:
    boxes: Precomputed `BoundingBox` container or `[..., 4]` `xyxy` array.
    boxes_key: Output routing key writing `bounding_box.BoundingBox` to
      `collection.boxes`.
  """

  boxes: bounding_box.BoundingBox | jt.Float[jt.ArrayLike, "*batch 4"]
  boxes_key: routing.Key[bounding_box.BoundingBox] = routing.key(
      "collection.boxes",
      access=routing.Access.WRITE,
      payload_type=bounding_box.BoundingBox,
  )

  def __post_init__(self) -> None:
    """Validates raw `boxes` array rank and trailing dimension 4.

    Raises:
      ValueError: If `boxes` is not a `BoundingBox` and does not have
        `1 <= ndim <= 4` with trailing dimension `4`.
    """
    super().__post_init__()
    if not isinstance(self.boxes, bounding_box.BoundingBox):
      boxes_array = jnp.asarray(self.boxes, dtype=jnp.float32)
      if (
          boxes_array.ndim < 1
          or boxes_array.ndim > 4
          or boxes_array.shape[-1] != 4
      ):
        raise ValueError(
            "Expected boxes array to have 1 to 4 dimensions with trailing"
            f" dimension 4, got shape {boxes_array.shape}."
        )

  @classmethod
  def create(
      cls,
      boxes: bounding_box.BoundingBox | jt.Float[jt.ArrayLike, "*batch 4"],
      *,
      name: str = "",
  ) -> Self:
    """Creates a `ConstantBoxProcessor` instance."""
    return cls(boxes=boxes, name=name)

  def process(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters,
  ) -> tuple[collection_module.Collection, param_module.FittingParameters]:
    """Writes normalized `BoundingBox` into `boxes_key`."""
    if isinstance(self.boxes, bounding_box.BoundingBox):
      normalized_boxes = self.boxes
    else:
      normalized_boxes = bounding_box.BoundingBox.create(xyxy=self.boxes)
    return self.write_to(
        collection,
        parameters,
        self.boxes_key,
        normalized_boxes,
    )


def _detect_and_filter_video(
    detector: detector_module.Detector | None,
    video_rgb: detector_module.RGBVideo,
    confidence_threshold: float,
) -> list[tracker_module.BoxSequence] | None:
  """Runs optional `detector` on `video_rgb` and filters by confidence."""
  if detector is None:
    return None
  detected_per_frame = detector.predict_from_video(video_rgb)
  return [
      [
          det_box
          for det_box in frame_boxes
          if det_box.confidence >= confidence_threshold
      ]
      for frame_boxes in detected_per_frame
  ]
