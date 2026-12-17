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

"""Landmark processors for GNM fitting."""

import itertools
from typing import Final, Self

from gnm.prediction.fitter import bounding_box
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import correspondences as correspondences_module
from gnm.prediction.fitter import landmarks as landmarks_module
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.processors import base as base_module
from gnm.prediction.predictors import landmarks as landmarks_pred
from gnm.prediction.predictors.core import rectangle
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np

_SIGMA_FLOOR: Final[float] = 1e-3


@pytree.pytree_dataclass
class ConstantLandmarksProcessor(base_module.Processor):
  """Writes constant landmarks into collection.

  Attributes:
    landmarks: Constant landmark observations to seed.
    landmark_key: Output routing key for collection.landmarks.
  """

  landmarks: landmarks_module.Landmarks
  landmark_key: routing.Key[landmarks_module.Landmarks] = routing.key(
      "collection.landmarks",
      access=routing.Access.WRITE,
      payload_type=landmarks_module.Landmarks,
  )

  @classmethod
  def create(
      cls,
      landmarks: landmarks_module.Landmarks,
      *,
      name: str = "",
  ) -> Self:
    """Creates a ConstantLandmarksProcessor instance."""
    return cls(landmarks=landmarks, name=name)

  def process(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters,
  ) -> tuple[collection_module.Collection, param_module.FittingParameters]:
    """Writes constant landmarks to collection."""
    return self.write_to(
        collection, parameters, self.landmark_key, self.landmarks
    )


@pytree.pytree_dataclass
class DenseLandmarksProcessor(base_module.Processor):
  """Predicts dense 2D landmarks and precision weights with `LandmarkModel`.

  Requires `collection.boxes` to be populated, gathers active `(P, F, U)`
  entries where `boxes.mask` is `True`, frames initial ROIs via
  `model.roi_from_box`, and runs batched `model.predict_from_rois` with
  `refinement_steps` iterative ROI updates.

  Converts `Dense2DLandmarks.image_sigmas` into precision weights
  `0.5 / mean(max(sigma, 1e-3) ** 2)` (or `1.0` when the bound model
  signature does not output `sigmas`), zeroing invalid or masked-out entries.

  Attributes:
    model: Bound `LandmarkModel` instance.
    batch_size: Optional chunk size for `model.predict_from_rois`. When `None`,
      resolves to `model.batch_size` if static, else `32`.
    refinement_steps: Number of iterative ROI refinement passes (`>= 0`).
    image_key: Input routing key reading RGB uint8 images from
      `collection.image`.
    boxes_key: Input routing key reading `bounding_box.BoundingBox` from
      `collection.boxes`.
    landmark_key: Output routing key writing `landmarks_module.Landmarks` to
      `collection.landmarks`.
  """

  model: landmarks_pred.LandmarkModel = pytree.field(pytree_node=False)
  batch_size: int | None = pytree.field(default=None, pytree_node=False)
  refinement_steps: int = pytree.field(default=2, pytree_node=False)
  image_key: routing.Key[object] = routing.key(
      "collection.image",
      access=routing.Access.READ,
  )
  boxes_key: routing.Key[bounding_box.BoundingBox] = routing.key(
      "collection.boxes",
      access=routing.Access.READ,
      payload_type=bounding_box.BoundingBox,
  )
  landmark_key: routing.Key[landmarks_module.Landmarks] = routing.key(
      "collection.landmarks",
      access=routing.Access.WRITE,
      payload_type=landmarks_module.Landmarks,
  )

  def __post_init__(self) -> None:
    """Validates hyperparameters.

    Raises:
      ValueError: If `batch_size is not None and batch_size <= 0`, or if
        `refinement_steps < 0`.
    """
    super().__post_init__()
    if self.batch_size is not None and self.batch_size <= 0:
      raise ValueError(
          f"batch_size must be positive when set, got {self.batch_size}."
      )
    if self.refinement_steps < 0:
      raise ValueError(
          f"refinement_steps must be non-negative, got {self.refinement_steps}."
      )

  @property
  def correspondences(self) -> correspondences_module.CorrespondencesProtocol:
    """Mesh-to-landmark correspondence mapping built from `self.model`."""
    landmark_indices = self.model.decoder.metadata.landmark_indices
    return correspondences_module.LandmarkCorrespondences.create(
        indices=np.asarray(landmark_indices, dtype=np.int32)
    )

  @property
  def connectivity(self) -> jt.Int[jt.Array, "E 2"] | None:
    """Optional landmark edge connectivity `(E, 2)` built from `self.model`."""
    links = self.model.decoder.metadata.connectivity
    if not links:
      return None
    return jnp.asarray(
        [[link.first, link.second] for link in links], dtype=jnp.int32
    )

  def process(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters,
  ) -> tuple[collection_module.Collection, param_module.FittingParameters]:
    """Runs landmark inference and writes `Landmarks` to `landmark_key`.

    Args:
      collection: Observation container with populated `image` and `boxes`.
      parameters: Fitting parameter container (passed through unchanged).

    Returns:
      Updated `(collection, parameters)` with `Landmarks` at `landmark_key`.

    Raises:
      ValueError: If `collection.image` or `collection.boxes` is
        `PENDING`/`None`, if `boxes` batch `(F, U)` or `P_img` is incompatible
        with `image`, if all `boxes.mask` entries are `False`, or if
        `correspondences` landmark count disagrees with predicted landmark
        count.
    """
    raw_image = pending.require(
        self.read_from(collection, parameters, self.image_key),
        self.image_key,
    )
    image_uint8 = np.asarray(raw_image, dtype=np.uint8)
    boxes = pending.require(
        self.read_from(collection, parameters, self.boxes_key),
        "collection.boxes",
        bounding_box.BoundingBox,
    )
    if self.model.batch_size is not None:
      resolved_batch_size = self.model.batch_size
    elif self.batch_size is not None:
      resolved_batch_size = self.batch_size
    else:
      resolved_batch_size = 32

    num_people, num_frames, num_views = boxes.batch_shape
    active_indices, active_coords, active_sigmas = _predict_boxed_landmarks(
        model=self.model,
        image_uint8=image_uint8,
        boxes=boxes,
        batch_size=resolved_batch_size,
        refinement_steps=self.refinement_steps,
    )

    num_landmarks = int(active_coords.shape[1])
    correspondences = self.correspondences
    if correspondences.num_points != num_landmarks:
      raise ValueError(
          "Correspondence landmark count does not match predicted landmark"
          f" count ({correspondences.num_points} vs {num_landmarks})."
      )

    points_pfu, weights_pfu, mask_pfu = _scatter_landmark_predictions(
        active_indices=active_indices,
        active_coords=active_coords,
        active_sigmas=active_sigmas,
        batch_shape=(num_people, num_frames, num_views),
    )
    landmarks_obj = landmarks_module.Landmarks.create(
        points=jnp.asarray(points_pfu, dtype=jnp.float32),
        correspondences=correspondences,
        weights=jnp.asarray(weights_pfu, dtype=jnp.float32),
        mask=jnp.asarray(mask_pfu, dtype=bool),
        connectivity=self.connectivity,
    )
    return self.write_to(
        collection, parameters, self.landmark_key, landmarks_obj
    )


def _predict_boxed_landmarks(
    *,
    model: landmarks_pred.LandmarkModel,
    image_uint8: jt.UInt8[np.ndarray, "P_img F U H W 3"],
    boxes: bounding_box.BoundingBox,
    batch_size: int,
    refinement_steps: int,
) -> tuple[
    list[tuple[int, int, int]],
    jt.Float[np.ndarray, "N L 2"],
    jt.Float[np.ndarray, "N L D"] | None,
]:
  """Runs batched ROI landmark prediction and refinement for active boxes."""
  num_image_people, num_frames, num_views, height, width, _ = image_uint8.shape
  if boxes.num_frames != num_frames or boxes.num_views != num_views:
    raise ValueError(
        "BoundingBox (F, U) dimensions"
        f" ({boxes.num_frames}, {boxes.num_views}) do not match image (F, U)"
        f" dimensions ({num_frames}, {num_views})."
    )
  num_people = boxes.num_people
  if num_image_people not in (1, num_people):
    raise ValueError(
        f"Image person dimension {num_image_people} is incompatible with"
        f" BoundingBox person dimension {num_people}."
    )
  if num_image_people == 1 and num_people > 1:
    image_uint8 = np.broadcast_to(
        image_uint8, (num_people, num_frames, num_views, height, width, 3)
    )

  xyxy_np = np.broadcast_to(
      np.asarray(boxes.xyxy, dtype=np.float32),
      (num_people, num_frames, num_views, 4),
  )
  if boxes.mask is None:
    boxes_mask_np = np.ones((num_people, num_frames, num_views), dtype=bool)
  else:
    boxes_mask_np = np.broadcast_to(
        np.asarray(boxes.mask, dtype=bool),
        (num_people, num_frames, num_views),
    )

  active_indices: list[tuple[int, int, int]] = []
  active_images: list[jt.UInt8[np.ndarray, "H W 3"]] = []
  active_rects: list[rectangle.Rectangle] = []
  for person_index, frame_index, view_index in itertools.product(
      range(num_people), range(num_frames), range(num_views)
  ):
    if not boxes_mask_np[person_index, frame_index, view_index]:
      continue
    box_xyxy = xyxy_np[person_index, frame_index, view_index]
    if not np.all(np.isfinite(box_xyxy)):
      continue
    rect = rectangle.Rectangle(
        top_left=box_xyxy[:2],
        size=box_xyxy[2:] - box_xyxy[:2],
    )
    if model.crop_to_image:
      rect = rect.clip_to_image(float(width), float(height))
    if rect.is_empty:
      continue
    active_indices.append((person_index, frame_index, view_index))
    active_images.append(image_uint8[person_index, frame_index, view_index])
    active_rects.append(rect)

  if not active_indices:
    raise ValueError(
        "All bounding boxes are masked out or empty; cannot run"
        " DenseLandmarksProcessor."
    )

  rois = [model.roi_from_box(rect) for rect in active_rects]
  predictions = model.predict_from_rois(
      active_images,
      rois,
      batch_size=batch_size,
      refinement_steps=refinement_steps,
  )

  active_coords = np.asarray(predictions.image_coordinates, dtype=np.float32)
  active_sigmas = (
      np.asarray(predictions.image_sigmas, dtype=np.float32)
      if predictions.image_sigmas is not None
      else None
  )
  return active_indices, active_coords, active_sigmas


def _scatter_landmark_predictions(
    *,
    active_indices: list[tuple[int, int, int]],
    active_coords: jt.Float[np.ndarray, "N L 2"],
    active_sigmas: jt.Float[np.ndarray, "N L D"] | None,
    batch_shape: tuple[int, int, int],
) -> tuple[
    jt.Float[np.ndarray, "P F U L 2"],
    jt.Float[np.ndarray, "P F U L"],
    jt.Bool[np.ndarray, "P F U L"],
]:
  """Computes weights and scatters active predictions into `(P, F, U)`."""
  num_people, num_frames, num_views = batch_shape
  num_landmarks = int(active_coords.shape[1])

  finite_coords = np.isfinite(active_coords).all(axis=-1)
  if active_sigmas is not None:
    finite_sigmas = np.isfinite(active_sigmas).all(axis=-1)
    safe_sigmas = np.maximum(
        np.where(np.isfinite(active_sigmas), active_sigmas, _SIGMA_FLOOR),
        _SIGMA_FLOOR,
    )
    mean_variance = np.mean(np.square(safe_sigmas), axis=-1)
    valid_landmarks = finite_coords & finite_sigmas
    active_weights = np.where(valid_landmarks, 0.5 / mean_variance, 0.0).astype(
        np.float32
    )
  else:
    valid_landmarks = finite_coords
    active_weights = np.where(valid_landmarks, 1.0, 0.0).astype(np.float32)

  points_pfu = np.zeros(
      (num_people, num_frames, num_views, num_landmarks, 2), dtype=np.float32
  )
  weights_pfu = np.zeros(
      (num_people, num_frames, num_views, num_landmarks), dtype=np.float32
  )
  mask_pfu = np.zeros(
      (num_people, num_frames, num_views, num_landmarks), dtype=bool
  )

  clean_coords = np.where(
      valid_landmarks[..., np.newaxis], active_coords, 0.0
  ).astype(np.float32)
  for index, (person_index, frame_index, view_index) in enumerate(
      active_indices
  ):
    points_pfu[person_index, frame_index, view_index] = clean_coords[index]
    weights_pfu[person_index, frame_index, view_index] = active_weights[index]
    mask_pfu[person_index, frame_index, view_index] = valid_landmarks[index]

  return points_pfu, weights_pfu, mask_pfu
