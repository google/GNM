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

"""Dense 2D landmark output container, decoder, and inference model."""

from collections.abc import Mapping, Sequence
import dataclasses
import functools

from gnm.prediction.predictors import roi_inference_model
from gnm.prediction.predictors.core import rectangle
from gnm.prediction.predictors.core import region_of_interest
from gnm.prediction.predictors.core import sliding_window
from gnm.prediction.predictors.metadata import landmark_metadata
import jaxtyping as jt
import numpy as np
import typeguard

from gnm.prediction.predictors import factory_mixins


@dataclasses.dataclass(frozen=True, kw_only=True)
class Dense2DLandmarks:
  """Predicted 2D landmarks with optional spatial uncertainties.

  Attributes:
    coordinates: Landmark coordinates in ROI pixel units, shape `[B, N, 2]`.
    sigmas: Optional spatial uncertainties in ROI pixel units, shape `[B, N,
      #D]` with `#D` in `{1, 2}`.
    rois: Optional crop ROIs, one per batch item, used to extract the input
      images.
    normalized_coordinates: `coordinates` normalized to `[0, 1]` per batch item
      by each `rois[i].destination_rectangle.size` (`coordinates / [width,
      height]`), shape `[B, N, 2]`.
    normalized_sigmas: `sigmas` normalized per batch item by each
      `rois[i].destination_rectangle.size` (`sigmas / ((width + height) * 0.5)`
      for `#D == 1`, or `sigmas / [width, height]` for `#D == 2`), shape `[B, N,
      #D]`, or `None` if `sigmas` is `None`.
    roi_to_source_transforms: ROI-to-source 2x3 affine transforms stacked over
      the batch, shape `[B, 2, 3]`.
    source_to_roi_transforms: Source-to-ROI 2x3 affine transforms stacked over
      the batch, shape `[B, 2, 3]`.
    image_coordinates: `coordinates` mapped to full-image pixel units through
      `rois`, shape `[B, N, 2]`.
    image_sigmas: `sigmas` mapped to full-image pixel units via `ROI.roi_scale`
      (`sigmas / roi_scale`), shape `[B, N, #D]`, or `None` if `sigmas` is
      `None`.
  """

  coordinates: jt.Float[np.ndarray, 'B N 2']
  sigmas: jt.Float[np.ndarray, 'B N #D'] | None = None
  rois: Sequence[region_of_interest.ROI] | None = None

  def __post_init__(self) -> None:
    if (
        self.coordinates.ndim != 3
        or self.coordinates.shape[-1] != 2
        or self.coordinates.size == 0
    ):
      raise ValueError(
          'Expected non-empty coordinates of shape (B, N, 2), got'
          f' {self.coordinates.shape}.'
      )
    batch_size, num_landmarks, _ = self.coordinates.shape
    if self.sigmas is not None and (
        self.sigmas.ndim != 3
        or self.sigmas.shape[:2] != (batch_size, num_landmarks)
        or self.sigmas.shape[2] not in (1, 2)
    ):
      raise ValueError(
          f'Expected sigmas of shape ({batch_size}, {num_landmarks}, 1 or 2),'
          f' got {self.sigmas.shape}.'
      )
    if self.rois is not None:
      if len(self.rois) != batch_size:
        raise ValueError(f'Expected {batch_size} rois, got {len(self.rois)}.')
      if any(
          roi.is_source_empty or roi.destination_rectangle.is_empty
          for roi in self.rois
      ):
        raise ValueError(
            'rois must have non-empty source and destination rectangles.'
        )

  @functools.cached_property
  def normalized_coordinates(self) -> jt.Float[np.ndarray, 'B N 2']:
    """`coordinates` normalized to `[0, 1]` by each ROI destination size."""
    roi_sizes = np.asarray(
        [roi.destination_rectangle.size for roi in self._require_rois()],
        dtype=np.float32,
    )
    return np.asarray(
        self.coordinates / roi_sizes[:, np.newaxis, :], dtype=np.float32
    )

  @functools.cached_property
  def normalized_sigmas(self) -> jt.Float[np.ndarray, 'B N #D'] | None:
    """`sigmas` normalized by each ROI destination size, or `None`."""
    rois = self._require_rois()
    if self.sigmas is None:
      return None
    roi_sizes = np.asarray(
        [roi.destination_rectangle.size for roi in rois], dtype=np.float32
    )
    if self.sigmas.shape[-1] == 2:
      scale = roi_sizes[:, np.newaxis, :]
    else:
      scale = np.mean(roi_sizes, axis=-1)[:, np.newaxis, np.newaxis]
    return np.asarray(self.sigmas / scale, dtype=np.float32)

  @functools.cached_property
  def roi_to_source_transforms(self) -> jt.Float[np.ndarray, 'B 2 3']:
    """ROI-to-source 2x3 affine transforms stacked over the batch."""
    return np.asarray(
        [roi.roi_to_source_transform for roi in self._require_rois()],
        dtype=np.float32,
    )

  @functools.cached_property
  def source_to_roi_transforms(self) -> jt.Float[np.ndarray, 'B 2 3']:
    """Source-to-ROI 2x3 affine transforms stacked over the batch."""
    return np.asarray(
        [roi.source_to_roi_transform for roi in self._require_rois()],
        dtype=np.float32,
    )

  @functools.cached_property
  def image_coordinates(self) -> jt.Float[np.ndarray, 'B N 2']:
    """`coordinates` mapped to full-image pixel units via `rois`."""
    transforms = self.roi_to_source_transforms
    return np.asarray(
        np.einsum('bij,bnj->bni', transforms[..., :2], self.coordinates)
        + transforms[:, np.newaxis, :, 2],
        dtype=np.float32,
    )

  @functools.cached_property
  def image_sigmas(self) -> jt.Float[np.ndarray, 'B N #D'] | None:
    """`sigmas` mapped to full-image pixel units via `ROI.roi_scale`."""
    rois = self._require_rois()
    if self.sigmas is None:
      return None
    scales = np.array([roi.roi_scale for roi in rois])
    return np.asarray(
        self.sigmas / scales[:, np.newaxis, np.newaxis], dtype=np.float32
    )

  def _require_rois(self) -> Sequence[region_of_interest.ROI]:
    if self.rois is None:
      raise ValueError('rois must be set to access ROI-dependent properties.')
    return self.rois


@dataclasses.dataclass(frozen=True, kw_only=True)
class LandmarkDecoder:
  """Decodes raw dictionary outputs into `Dense2DLandmarks`.

  Populates `sigmas` as
  `np.sqrt(np.maximum(raw_outputs[metadata.variances_key], np.float32(0.0)))`
  from required `metadata.variances_key`. `[B, N]` sigmas are expanded to
  `[B, N, 1]`.

  Attributes:
    metadata: Parsed `LandmarkMetadata` configuration.
  """

  metadata: landmark_metadata.LandmarkMetadata

  def __post_init__(self) -> None:
    if not self.metadata.coordinates_key:
      raise ValueError('LandmarkMetadata.coordinates_key must not be empty.')
    if not self.metadata.variances_key:
      raise ValueError('LandmarkMetadata.variances_key must not be empty.')

  def __call__(self, raw_outputs: Mapping[str, np.ndarray]) -> Dense2DLandmarks:
    """Decodes raw landmark outputs into `Dense2DLandmarks`."""
    coordinates = np.asarray(
        raw_outputs[self.metadata.coordinates_key], dtype=np.float32
    )
    variances = np.asarray(
        raw_outputs[self.metadata.variances_key], dtype=np.float32
    )
    sigmas = np.sqrt(np.maximum(variances, np.float32(0.0)))
    if sigmas.ndim == 2:
      sigmas = sigmas[..., np.newaxis]

    return Dense2DLandmarks(coordinates=coordinates, sigmas=sigmas)


@dataclasses.dataclass(frozen=True, kw_only=True)
class LandmarkModel(
    factory_mixins.LandmarkModelFactoryMixin,
    roi_inference_model.ROIInferenceModel[Dense2DLandmarks],
):
  """High-level dense landmark predictor bound to one signature.

  Runs landmark prediction on cropped regions of interest (ROIs) extracted
  from full-resolution images, with support for multiscale sliding-window ROI
  initialization and iterative ROI refinement.

  Attributes:
    backend: The inference backend executing raw model graphs.
    metadata: Parsed inference metadata describing signatures and tasks.
    signature: The active model signature name.
    roi_framing_policy: Strategy for constructing an `ROI` from a source
      bounding rectangle, inherited from `ROIInferenceModel`.
    decoder: Landmark decoder built from the current signature's landmark task.
    image_key: Input image tensor name from task metadata, or the base default.
    roi_size: Model input `(width, height)` inherited from `ROIInferenceModel`.
    roi_expansion_factor: ROI expansion factor inherited from
      `ROIInferenceModel`.
    crop_to_image: Whether ROI cropping is enabled, inherited from
      `ROIInferenceModel`.
    padding_mode: ROI padding mode inherited from `ROIInferenceModel`.
    border_mode: OpenCV border mode inherited from `ROIInferenceModel`.
  """

  @functools.cached_property
  def decoder(self) -> LandmarkDecoder:
    """Built from the landmark task of the current signature."""
    tasks = [
        task.landmarks
        for task in self._signature_group.tasks
        if task.landmarks is not None
    ]
    if len(tasks) != 1:
      raise ValueError(
          f'Expected exactly 1 landmarks task in signature {self.signature!r},'
          f' found {len(tasks)}.'
      )
    return LandmarkDecoder(metadata=tasks[0])

  @property
  def image_key(self) -> str:
    """Task metadata `image_key`, or `super().image_key` ('image') if unset."""

    return self.decoder.metadata.image_key or super().image_key

  @property
  def num_landmarks(self) -> int | None:
    """Number of landmarks for the active signature, or `None` if unknown.

    Returns `len(metadata.landmark_indices)` when populated, falling back to
    the static `-2` dimension of `coordinates_key` in `output_spec`, or `None`
    if neither specifies a fixed landmark count.
    """
    indices = self.decoder.metadata.landmark_indices
    if indices:
      return len(indices)
    coordinates_spec = self.output_spec.get(
        self.decoder.metadata.coordinates_key
    )
    if (
        coordinates_spec is not None
        and len(coordinates_spec.shape) >= 2
        and coordinates_spec.shape[-2] is not None
    ):
      return int(coordinates_spec.shape[-2])
    return None

  @jt.jaxtyped(typechecker=typeguard.typechecked)
  def predict(
      self,
      images: jt.UInt8[np.ndarray, 'B H W 3'],
      **kwargs: object,
  ) -> Dense2DLandmarks:
    """Runs landmark inference on pre-cropped `[B, H, W, 3]` RGB images.

    Attaches identity `ROI`s spanning `(W, H)` for each batch element so
    ROI-dependent and `[0, 1]` normalized properties are always available.

    Args:
      images: Batch of RGB images as a 4D uint8 NumPy array of shape `(B, H, W,
        3)`.
      **kwargs: Additional named NumPy array inputs required by the bound
        signature (e.g., `queries`).

    Returns:
      Decoded `Dense2DLandmarks` with identity `rois` attached.
    """
    prediction = super().predict(images, **kwargs)
    batch_size, height, width = images.shape[:3]
    # Attach identity ROIs matching the input image dimensions so callers of
    # `predict` can access `normalized_coordinates`, `normalized_sigmas`, and
    # `image_coordinates` directly without manually constructing `rois`.
    identity_rect = rectangle.Rectangle(size=(float(width), float(height)))
    identity_roi = region_of_interest.ROI(
        source_rectangle=identity_rect,
        destination_rectangle=identity_rect,
    )
    return dataclasses.replace(prediction, rois=(identity_roi,) * batch_size)

  def predict_from_rois(
      self,
      images: (
          jt.UInt8[np.ndarray, 'B H W 3']
          | Sequence[jt.UInt8[np.ndarray, 'H W 3']]
      ),
      rois: Sequence[region_of_interest.ROI],
      *,
      batch_size: int | None = None,
      refinement_steps: int = 0,
      **kwargs: object,
  ) -> Dense2DLandmarks:
    """Extracts `rois` from `images` and runs chunked landmark inference.

    Args:
      images: Batched or sequential input images to extract ROIs from.
      rois: Sequence of ROIs defining crop regions for each image.
      batch_size: Maximum batch size per chunk during inference. Defaults to
        `self.batch_size` when static, otherwise `32`.
      refinement_steps: Number of subsequent ROI refinement iterations.
      **kwargs: Additional model inputs batched along the first dimension.

    Returns:
      `Dense2DLandmarks` containing predicted coordinates, optional sigmas, and
      the final `rois`.

    Raises:
      ValueError: If `rois` is empty, if `len(rois) != len(images)`, if
        `batch_size <= 0`, or if `refinement_steps < 0`.
    """
    if refinement_steps < 0:
      raise ValueError(
          f'refinement_steps must be non-negative, got {refinement_steps}.'
      )
    current_rois: Sequence[region_of_interest.ROI] = rois
    predictions = dataclasses.replace(
        super().predict_from_rois(
            images,
            current_rois,
            batch_size=batch_size,
            **kwargs,
        ),
        rois=tuple(current_rois),
    )
    for _ in range(refinement_steps):
      refined_rois: list[region_of_interest.ROI] = []
      for image, frame_coordinates, previous_roi in zip(
          images, predictions.image_coordinates, current_rois, strict=True
      ):
        height, width = image.shape[:2]
        try:
          # A divergent prediction can overflow float32 when framed as an ROI.
          with np.errstate(over='ignore', invalid='ignore'):
            candidate_roi = self.roi_from_points(
                frame_coordinates,
                image_size=(width, height),
                clip_to_image=self.crop_to_image,
            )
            candidate_roi.validate()
            if not np.all(
                np.isfinite(candidate_roi.source_to_roi_transform)
            ) or candidate_roi.will_prescale_to_empty((height, width)):
              raise ValueError('Refined ROI cannot be extracted.')
        except ValueError:
          candidate_roi = previous_roi
        refined_rois.append(candidate_roi)
      current_rois = refined_rois
      predictions = dataclasses.replace(
          super().predict_from_rois(
              images,
              current_rois,
              batch_size=batch_size,
              **kwargs,
          ),
          rois=tuple(current_rois),
      )
    return predictions

  def find_initial_roi(
      self,
      image: jt.UInt8[np.ndarray, 'H W 3'],
      *,
      chunk_size: int | None = None,
      search_rectangle: rectangle.Rectangle | None = None,
      roi_size_ratios: Sequence[float] = (0.75, 1.0, 1.25),
      overlap: float = 0.8,
      padding: float = 0.2,
      **kwargs: jt.Shaped[np.ndarray, '1 ...'],
  ) -> region_of_interest.ROI:
    """Finds the lowest-uncertainty sliding-window `ROI` in `image`.

    Args:
      image: Full-resolution input image.
      chunk_size: Batch size used for evaluating sliding-window candidates.
        Defaults to `self.batch_size` if static, otherwise `32`.
      search_rectangle: Optional bounding rectangle within which to slide.
        Defaults to the full image.
      roi_size_ratios: Ratios scaling the search rectangle's smallest dimension.
      overlap: Fractional overlap between adjacent sliding windows.
      padding: Fractional padding around the search region.
      **kwargs: Additional model inputs with leading batch dimension of 1.

    Returns:
      The candidate `ROI` yielding the minimum average landmark uncertainty.

    Raises:
      ValueError: If no sliding-window ROIs fit within OpenCV size limits or if
        any `**kwargs` input does not have leading batch dimension `1`.
    """
    target_rectangle = (
        search_rectangle
        if search_rectangle is not None
        else rectangle.Rectangle.from_image(image)
    )
    rois = sliding_window.prepare_multiscale_sliding_window_rois(
        search_rectangle=target_rectangle,
        destination_size=self.roi_size,
        roi_size_ratios=roi_size_ratios,
        overlap=overlap,
        padding=padding,
    )
    rois = [
        roi
        for roi in rois
        if not roi.will_trigger_opencv_error(image.shape[:2])
    ]
    if not rois:
      raise ValueError('No sliding-window ROIs fit within OpenCV size limits.')

    broadcasted_kwargs: dict[str, np.ndarray] = {}
    for key, value in kwargs.items():
      array = np.asarray(value)
      if array.ndim < 1 or array.shape[0] != 1:
        raise ValueError(
            f'Expected {key!r} to have leading batch dimension 1, got shape'
            f' {array.shape}.'
        )
      broadcasted_kwargs[key] = np.broadcast_to(
          array, (len(rois), *array.shape[1:])
      )

    batched_images = np.broadcast_to(image, (len(rois), *image.shape))
    predictions = self.predict_from_rois(
        batched_images,
        rois,
        batch_size=chunk_size,
        refinement_steps=0,
        **broadcasted_kwargs,
    )
    assert predictions.sigmas is not None

    roi_width, roi_height = self.roi_size
    scores: list[float] = []
    for window_coordinates, window_sigmas in zip(
        predictions.coordinates, predictions.sigmas, strict=True
    ):
      if self.crop_to_image:
        in_roi = (
            (window_coordinates[:, 0] >= 0)
            & (window_coordinates[:, 0] <= roi_width)
            & (window_coordinates[:, 1] >= 0)
            & (window_coordinates[:, 1] <= roi_height)
        )
        score = (
            float(np.mean(window_sigmas[in_roi]))
            if np.any(in_roi)
            else float('inf')
        )
      else:
        score = float(np.mean(window_sigmas))

      if not np.isfinite(score):
        score = float('inf')
      scores.append(score)

    return rois[int(np.argmin(scores))]

  def predict_from_image(
      self,
      image: jt.UInt8[np.ndarray, 'H W 3'],
      *,
      roi: region_of_interest.ROI | None = None,
      refinement_steps: int | None = None,
      **kwargs: jt.Shaped[np.ndarray, '1 ...'],
  ) -> Dense2DLandmarks:
    """Predicts landmarks on a single RGB `image` with ROI refinement.

    Args:
      image: Input RGB image.
      roi: Optional initial ROI crop. If `None`, initialized via full-image ROI
        or sliding-window search depending on metadata.
      refinement_steps: Number of subsequent ROI refinement iterations. When
        `None`, defaults to `0` if `roi is not None` and `2` if `roi is None`.
      **kwargs: Additional model inputs with leading batch dimension of 1.

    Returns:
      Refined `Dense2DLandmarks` predictions.

    Raises:
      ValueError: If resolved `refinement_steps < 0`.
    """
    if refinement_steps is None:
      refinement_steps = 0 if roi is not None else 2
    if refinement_steps < 0:
      raise ValueError(
          f'refinement_steps must be non-negative, got {refinement_steps}.'
      )
    if roi is None:
      if self.metadata.roi_info.use_full_image:
        roi = self.full_image_roi(image)
      else:
        roi = self.find_initial_roi(
            image,
            chunk_size=None,
            search_rectangle=None,
            roi_size_ratios=(0.75, 1.0, 1.25),
            overlap=0.8,
            padding=0.2,
            **kwargs,
        )

    return self.predict_from_rois(
        [image],
        [roi],
        batch_size=None,
        refinement_steps=refinement_steps,
        **kwargs,
    )
