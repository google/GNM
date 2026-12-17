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

from collections.abc import Mapping, Sequence
import dataclasses
import os
from typing import Self
from unittest import mock

from absl.testing import absltest
from gnm.prediction.fitter import bounding_box
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import landmarks as landmarks_module
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter.processors import landmarks as landmarks_proc
from gnm.prediction.predictors import landmarks as landmarks_pred
from gnm.prediction.predictors.backends import base as backends_base
from gnm.prediction.predictors.metadata import inference_metadata
from gnm.prediction.predictors.metadata import landmark_metadata
from gnm.prediction.predictors.metadata import roi_info
import numpy as np


class _FakeBackend(backends_base.InferenceBackend):
  """In-memory fake backend returning deterministic landmark predictions."""

  def __init__(
      self,
      *,
      num_landmarks: int,
      roi_size: tuple[int, int],
      with_sigmas: bool = True,
  ):
    self._num_landmarks = num_landmarks
    self._roi_size = roi_size
    self._with_sigmas = with_sigmas

  @classmethod
  def from_path(
      cls,
      path: str | os.PathLike[str],
      *,
      options: backends_base.BackendOptions | None = None,
  ) -> Self:
    del path, options
    return cls(num_landmarks=16, roi_size=(64, 64))

  @property
  def signature_names(self) -> tuple[str, ...]:
    return ("face_dense_599",)

  def get_input_spec(
      self, *, signature: str
  ) -> Mapping[str, backends_base.ArraySpec]:
    del signature
    return {}

  def get_output_spec(
      self, *, signature: str
  ) -> Mapping[str, backends_base.ArraySpec]:
    del signature
    return {}

  def __call__(
      self, inputs: Mapping[str, np.ndarray], *, signature: str
  ) -> dict[str, np.ndarray]:
    del signature
    batch_size = next(iter(inputs.values())).shape[0]
    roi_width, roi_height = self._roi_size
    x_coords = np.linspace(
        0.15 * roi_width,
        0.75 * roi_width,
        self._num_landmarks,
        dtype=np.float32,
    )
    y_coords = np.linspace(
        0.2 * roi_height,
        0.8 * roi_height,
        self._num_landmarks,
        dtype=np.float32,
    )
    base_coords = np.stack([x_coords, y_coords], axis=-1)
    coordinates = np.broadcast_to(
        base_coords[np.newaxis, :, :],
        (batch_size, self._num_landmarks, 2),
    ).copy()
    outputs: dict[str, np.ndarray] = {"landmarks_pixel": coordinates}
    if self._with_sigmas:
      outputs["landmarks_sigmas"] = np.full(
          (batch_size, self._num_landmarks), 4.0, dtype=np.float32
      )
    return outputs


def _create_fake_landmark_model(
    *,
    num_landmarks: int = 16,
    roi_size: tuple[int, int] = (64, 64),
    with_sigmas: bool = True,
    num_correspondence_indices: int | None = None,
    connectivity: Sequence[tuple[int, int]] | None = None,
) -> landmarks_pred.LandmarkModel:
  """Creates an in-memory `LandmarkModel` with `InferenceMetadata`."""
  correspondence_count = (
      num_landmarks
      if num_correspondence_indices is None
      else num_correspondence_indices
  )
  if connectivity is None:
    connectivity_links = ()
  else:
    connectivity_links = tuple(
        landmark_metadata.LandmarkLink(first=first, second=second)
        for first, second in connectivity
    )
  landmark_task = landmark_metadata.LandmarkMetadata(
      image_key="image",
      coordinates_key="landmarks_pixel",
      variances_key="landmarks_sigmas",
      landmark_indices=tuple(range(correspondence_count)),
      connectivity=connectivity_links,
  )
  roi_width, roi_height = roi_size
  metadata = inference_metadata.InferenceMetadata(
      default_signature="face_dense_599",
      roi_info=roi_info.ROIInfo(
          roi_size=roi_info.ROISize(width=roi_width, height=roi_height),
          expansion_factor=1.25,
          padding_mode="constant",
          crop_to_image=False,
          use_full_image=False,
      ),
      signatures=(
          inference_metadata.SignatureGroup(
              signature_name="face_dense_599",
              required_arguments=("image",),
              tasks=(
                  inference_metadata.TaskMetadata(
                      name="landmarks",
                      landmarks=landmark_task,
                  ),
              ),
          ),
      ),
  )
  backend = _FakeBackend(
      num_landmarks=num_landmarks,
      roi_size=roi_size,
      with_sigmas=with_sigmas,
  )
  return landmarks_pred.LandmarkModel(
      backend=backend,
      metadata=metadata,
      signature="face_dense_599",
  )


class LandmarksProcessorTest(absltest.TestCase):

  def test_constant_landmarks_processor(self) -> None:
    lm = landmarks_module.Landmarks.create(
        points=np.zeros((1, 2, 1, 5, 2), dtype=np.float32)
    )
    proc = landmarks_proc.ConstantLandmarksProcessor.create(landmarks=lm)

    output_paths = [key.path for key in proc.output_keys]
    self.assertEqual(output_paths, ["collection.landmarks"])

    col = collection_module.Collection.create()
    params = param_module.FittingParameters.create()
    out_col, out_params = proc.process(col, params)

    self.assertIs(out_params, params)
    self.assertIs(out_col.landmarks, lm)
    self.assertIs(out_col.boxes, collection_module.pending.PENDING)

  def test_dense_landmarks_processor_boxed_multi_person_and_refinement(
      self,
  ) -> None:
    model = _create_fake_landmark_model(num_landmarks=16)

    image = np.full((1, 2, 1, 128, 128, 3), 128, dtype=np.uint8)
    xyxy = np.array(
        [
            [[[10.0, 10.0, 74.0, 74.0]], [[15.0, 15.0, 79.0, 79.0]]],
            [[[20.0, 20.0, 84.0, 84.0]], [[30.0, 30.0, 94.0, 94.0]]],
        ],
        dtype=np.float32,
    )
    box_mask = np.array(
        [[[True], [True]], [[False], [True]]],
        dtype=bool,
    )
    boxes = bounding_box.BoundingBox.create(xyxy=xyxy, mask=box_mask)
    col = collection_module.Collection.create(image=image, boxes=boxes)
    params = param_module.FittingParameters.create()

    proc_refined = landmarks_proc.DenseLandmarksProcessor(
        model=model,
        refinement_steps=2,
    )
    out_col_refined, out_params = proc_refined.process(col, params)
    self.assertIs(out_params, params)
    self.assertFalse(pending.is_pending(out_col_refined.landmarks))
    assert isinstance(out_col_refined.landmarks, landmarks_module.Landmarks)
    out_lm = out_col_refined.landmarks
    self.assertEqual(out_lm.points.shape, (2, 2, 1, 16, 2))
    self.assertEqual(out_lm.weights.shape, (2, 2, 1, 16))
    self.assertEqual(out_lm.mask.shape, (2, 2, 1, 16))
    self.assertTrue(bool(np.all(np.asarray(out_lm.weights[0, 0, 0]) > 0.0)))
    self.assertTrue(bool(np.all(np.asarray(out_lm.mask[0, 0, 0]))))
    np.testing.assert_array_equal(
        np.asarray(out_lm.weights[1, 0, 0]),
        np.zeros((16,), dtype=np.float32),
    )
    self.assertFalse(bool(np.any(np.asarray(out_lm.mask[1, 0, 0]))))

    proc_unrefined = landmarks_proc.DenseLandmarksProcessor(
        model=model,
        refinement_steps=0,
    )
    out_col_unrefined, _ = proc_unrefined.process(col, params)
    assert isinstance(out_col_unrefined.landmarks, landmarks_module.Landmarks)
    self.assertFalse(
        np.allclose(
            np.asarray(out_col_refined.landmarks.points[0, 0, 0]),
            np.asarray(out_col_unrefined.landmarks.points[0, 0, 0]),
        )
    )

  def test_dense_landmarks_processor_without_sigmas_falls_back_to_unit_weights(
      self,
  ) -> None:
    model = _create_fake_landmark_model(num_landmarks=16, with_sigmas=True)

    image = np.full((1, 1, 1, 96, 96, 3), 100, dtype=np.uint8)
    boxes = bounding_box.BoundingBox.create(
        xyxy=np.array([[[[8.0, 8.0, 72.0, 72.0]]]], dtype=np.float32)
    )
    col = collection_module.Collection.create(image=image, boxes=boxes)
    params = param_module.FittingParameters.create()

    proc = landmarks_proc.DenseLandmarksProcessor(
        model=model, refinement_steps=0
    )
    original_predict = model.predict_from_rois
    with mock.patch.object(
        landmarks_pred.LandmarkModel,
        "predict_from_rois",
        side_effect=lambda *args, **kwargs: dataclasses.replace(
            original_predict(*args, **kwargs), sigmas=None
        ),
    ):
      out_col, _ = proc.process(col, params)
    assert isinstance(out_col.landmarks, landmarks_module.Landmarks)
    np.testing.assert_allclose(
        np.asarray(out_col.landmarks.weights),
        np.ones((1, 1, 1, 16), dtype=np.float32),
    )

  def test_dense_landmarks_processor_correspondence_and_connectivity(
      self,
  ) -> None:
    model = _create_fake_landmark_model(
        num_landmarks=16,
        connectivity=[(0, 1), (1, 2), (2, 3)],
    )
    mismatch_model = _create_fake_landmark_model(
        num_landmarks=16,
        num_correspondence_indices=10,
    )

    proc = landmarks_proc.DenseLandmarksProcessor(
        model=model,
        refinement_steps=0,
    )
    self.assertEqual(proc.correspondences.num_points, 16)
    self.assertIsNotNone(proc.connectivity)
    assert proc.connectivity is not None
    self.assertEqual(proc.connectivity.shape, (3, 2))

    image = np.full((1, 1, 1, 96, 96, 3), 100, dtype=np.uint8)
    boxes = bounding_box.BoundingBox.create(
        xyxy=np.array([[[[8.0, 8.0, 72.0, 72.0]]]], dtype=np.float32)
    )
    col = collection_module.Collection.create(image=image, boxes=boxes)
    params = param_module.FittingParameters.create()
    out_col, _ = proc.process(col, params)
    assert isinstance(out_col.landmarks, landmarks_module.Landmarks)
    self.assertEqual(out_col.landmarks.points.shape, (1, 1, 1, 16, 2))
    self.assertIsNotNone(out_col.landmarks.connectivity)

    proc_mismatch = landmarks_proc.DenseLandmarksProcessor(
        model=mismatch_model,
        refinement_steps=0,
    )
    with self.assertRaisesRegex(ValueError, "Correspondence landmark count"):
      proc_mismatch.process(col, params)

  def test_dense_landmarks_processor_validation_and_pipeline(self) -> None:
    model = _create_fake_landmark_model(num_landmarks=16)

    with self.assertRaisesRegex(ValueError, "batch_size"):
      landmarks_proc.DenseLandmarksProcessor(model=model, batch_size=0)
    with self.assertRaisesRegex(ValueError, "refinement_steps"):
      landmarks_proc.DenseLandmarksProcessor(model=model, refinement_steps=-1)

    proc = landmarks_proc.DenseLandmarksProcessor(
        model=model, refinement_steps=0
    )
    params = param_module.FittingParameters.create()
    empty_col = collection_module.Collection.create()
    with self.assertRaisesRegex(ValueError, "collection.image"):
      proc.process(empty_col, params)

    image = np.full((1, 2, 1, 96, 96, 3), 100, dtype=np.uint8)
    with self.assertRaisesRegex(ValueError, "collection.boxes"):
      proc.process(collection_module.Collection.create(image=image), params)

    mismatched_boxes = bounding_box.BoundingBox.create(
        xyxy=np.array([[[[8.0, 8.0, 72.0, 72.0]]]], dtype=np.float32)
    )
    col_bad_fu = collection_module.Collection.create(
        image=image, boxes=mismatched_boxes
    )
    with self.assertRaisesRegex(ValueError, r"\(F, U\)"):
      proc.process(col_bad_fu, params)

    all_false_boxes = bounding_box.BoundingBox.create(
        xyxy=np.zeros((1, 2, 1, 4), dtype=np.float32),
        mask=np.zeros((1, 2, 1), dtype=bool),
    )
    col_all_false = collection_module.Collection.create(
        image=image, boxes=all_false_boxes
    )
    with self.assertRaisesRegex(ValueError, "masked out or empty"):
      proc.process(col_all_false, params)

    nan_boxes = bounding_box.BoundingBox.create(
        xyxy=np.full((1, 2, 1, 4), np.nan, dtype=np.float32),
    )
    col_nan = collection_module.Collection.create(image=image, boxes=nan_boxes)
    with self.assertRaisesRegex(ValueError, "masked out or empty"):
      proc.process(col_nan, params)


if __name__ == "__main__":
  absltest.main()
