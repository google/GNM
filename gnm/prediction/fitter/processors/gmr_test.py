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

from collections.abc import Mapping
import os
from typing import Self
from unittest import mock

from absl.testing import absltest
from gnm.prediction.fitter import bounding_box
from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import landmarks as landmarks_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter.processors import gmr as gmr_proc
from gnm.prediction.models import test_versions
from gnm.prediction.predictors import gmr as gmr_pred
from gnm.prediction.predictors.backends import base as backends_base
from gnm.prediction.predictors.metadata import gmr_metadata
from gnm.prediction.predictors.metadata import inference_metadata
from gnm.prediction.predictors.metadata import roi_info
from gnm.shape import gnm_numpy
from gnm.shape import gnm_shape_specs
import jax.numpy as jnp
import numpy as np
from scipy.spatial import transform


class _FakeBackend(backends_base.InferenceBackend):
  """In-memory fake backend returning canned GMR predictions."""

  @classmethod
  def from_path(
      cls,
      path: str | os.PathLike[str],
      *,
      options: backends_base.BackendOptions | None = None,
  ) -> Self:
    del path, options
    return cls()

  @property
  def signature_names(self) -> tuple[str, ...]:
    return ("inference_with_camera_to_image",)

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
    return {
        "identity": np.zeros((batch_size, 325), dtype=np.float32),
        "expression": np.zeros((batch_size, 141), dtype=np.float32),
        "rotations": np.zeros((batch_size, 5, 3), dtype=np.float32),
        "translation": np.zeros((batch_size, 3), dtype=np.float32),
    }


def _create_fake_gmr_model() -> gmr_pred.GMRModel:
  """Creates an in-memory `GMRModel` with `InferenceMetadata`."""
  gmr_task = gmr_metadata.GMRMetadata(
      image_key="color_image",
      rotation_representation=gmr_metadata.RotationRepresentation.AXIS_ANGLE,
      identity_key="identity",
      expression_key="expression",
      rotations_key="rotations",
      translation_key="translation",
      gnm_shape_version=test_versions.GMR_SHAPE_VERSION,
      gnm_shape_variant=gnm_shape_specs.GNMShapeVariant.HEAD,
  )
  metadata = inference_metadata.InferenceMetadata(
      roi_info=roi_info.ROIInfo(
          roi_size=roi_info.ROISize(width=128, height=128),
          expansion_factor=0.25,
          crop_to_image=True,
          padding_mode="replicate",
      ),
      default_signature="inference_with_camera_to_image",
      signatures=(
          inference_metadata.SignatureGroup(
              signature_name="inference_with_camera_to_image",
              required_arguments=("color_image", "camera_to_image"),
              tasks=(
                  inference_metadata.TaskMetadata(name="gmr", gmr=gmr_task),
              ),
          ),
      ),
  )
  return gmr_pred.GMRModel(
      backend=_FakeBackend(),
      metadata=metadata,
      signature="inference_with_camera_to_image",
  )


class GMRProcessorTest(absltest.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.model = _create_fake_gmr_model()
    self.gnm_np = _make_placeholder_gnm(
        identity_dim=325, expression_dim=141, num_joints=5
    )

  def test_world_space_root_pivot_recovery(self) -> None:
    cam = camera_module.Camera.create(
        rotation=np.array([0.25, -0.4, 0.15], dtype=np.float32),
        position=np.array([0.8, -0.3, 1.4], dtype=np.float32),
        focal_length=(120.0, 120.0),
        principal_point=(64.0, 64.0),
        image_size=(128, 128),
    )
    gnm_params = param_module.GNMParameters.default(
        self.gnm_np, num_people=1, num_frames=1
    )
    image = np.full((1, 1, 1, 128, 128, 3), 128, dtype=np.uint8)
    boxes = bounding_box.BoundingBox.create(
        np.array([20.0, 20.0, 100.0, 100.0], dtype=np.float32)
    )
    col = collection_module.Collection.create(image=image, boxes=boxes)
    params = param_module.FittingParameters.create(
        gnm=gnm_params,
        camera=cam,
    )

    rng = np.random.default_rng(7)
    pred_id = rng.normal(scale=0.5, size=(1, 325)).astype(np.float32)
    pred_exp = rng.normal(scale=0.3, size=(1, 141)).astype(np.float32)
    pred_rot = rng.normal(scale=0.4, size=(1, 5, 3)).astype(np.float32)
    pred_trans = np.array([[0.15, -0.25, 1.2]], dtype=np.float32)
    fake_pred = gmr_pred.GMRPrediction(
        identity=pred_id,
        expression=pred_exp,
        rotations=pred_rot,
        translation=pred_trans,
        gnm_shape_version=test_versions.GMR_SHAPE_VERSION,
        gnm_shape_variant=gnm_shape_specs.GNMShapeVariant.HEAD,
    )

    proc = gmr_proc.GMRProcessor(model=self.model, gnm_np=self.gnm_np)
    with mock.patch.object(
        gmr_pred.GMRModel, "predict_from_rois", return_value=fake_pred
    ):
      _, out_params = proc.process(col, params)

    out_gnm = pending.require(out_params.gnm, "gnm")
    world_verts = self.gnm_np(
        identity=np.asarray(out_gnm.identity.value[0, 0, 0]),
        expression=np.asarray(out_gnm.expression.value[0, 0, 0]),
        rotations=np.asarray(out_gnm.rotations.value[0, 0, 0]),
        translation=np.asarray(out_gnm.translation.value[0, 0, 0]),
    )
    extrinsics_jnp, _ = cam.get_opencv_matrices()
    extrinsics = np.asarray(extrinsics_jnp, dtype=np.float64)
    cam_verts_from_world = (
        world_verts @ extrinsics[:3, :3].T + extrinsics[:3, 3][np.newaxis, :]
    )

    expected_cam_verts = self.gnm_np(
        identity=pred_id[0],
        expression=pred_exp[0],
        rotations=pred_rot[0],
        translation=pred_trans[0],
    )
    np.testing.assert_allclose(
        cam_verts_from_world, expected_cam_verts, atol=1e-5
    )

  def test_selective_initialize_flags_preserve_existing_values(self) -> None:
    cam = camera_module.Camera.create(image_size=(64, 64))
    existing_id = jnp.full((1, 1, 1, 325), 0.25, dtype=jnp.float32)
    existing_exp = jnp.full((1, 1, 1, 141), -0.5, dtype=jnp.float32)
    existing_rot = jnp.full((1, 1, 1, 5, 3), 0.1, dtype=jnp.float32)
    existing_trans = jnp.array([[[[1.0, 2.0, 3.0]]]], dtype=jnp.float32)
    gnm_params = param_module.GNMParameters.create(
        identity=existing_id,
        expression=existing_exp,
        rotations=existing_rot,
        translation=existing_trans,
    )
    image = np.zeros((1, 1, 1, 64, 64, 3), dtype=np.uint8)
    boxes = bounding_box.BoundingBox.create(
        np.array([10.0, 10.0, 50.0, 50.0], dtype=np.float32)
    )
    col = collection_module.Collection.create(image=image, boxes=boxes)
    params = param_module.FittingParameters.create(
        gnm=gnm_params,
        camera=cam,
    )

    fake_pred = gmr_pred.GMRPrediction(
        identity=np.ones((1, 325), dtype=np.float32),
        expression=np.ones((1, 141), dtype=np.float32),
        rotations=np.full((1, 5, 3), 0.3, dtype=np.float32),
        translation=np.array([[0.5, 0.5, 0.5]], dtype=np.float32),
        gnm_shape_version=test_versions.GMR_SHAPE_VERSION,
        gnm_shape_variant=gnm_shape_specs.GNMShapeVariant.HEAD,
    )

    proc = gmr_proc.GMRProcessor(
        model=self.model,
        gnm_np=self.gnm_np,
        initialize_identity=False,
        initialize_expression=True,
        initialize_rotations=False,
        initialize_root=False,
    )
    with mock.patch.object(
        gmr_pred.GMRModel, "predict_from_rois", return_value=fake_pred
    ):
      _, out_params = proc.process(col, params)

    out_gnm = pending.require(out_params.gnm, "gnm")
    np.testing.assert_allclose(out_gnm.identity.value, existing_id)
    np.testing.assert_allclose(out_gnm.expression.value, 1.0)
    np.testing.assert_allclose(out_gnm.rotations.value, existing_rot)
    np.testing.assert_allclose(out_gnm.translation.value, existing_trans)

  def test_multiview_so3_averaging_and_inactive_view_masking(self) -> None:
    cam = camera_module.Camera.create(image_size=(64, 64))
    gnm_params = param_module.GNMParameters.default(
        self.gnm_np,
        num_people=1,
        num_frames=2,
        identity_sharing=parameter_container.ParameterSharing.PER_PERSON,
    )
    image = np.zeros((1, 2, 2, 64, 64, 3), dtype=np.uint8)
    xyxy = np.broadcast_to(
        np.array([10.0, 10.0, 50.0, 50.0], dtype=np.float32), (1, 2, 2, 4)
    ).copy()
    # Frame 0: both views active; Frame 1: view 0 active, view 1 inactive.
    box_mask = np.array([[[True, True], [True, False]]], dtype=bool)
    boxes = bounding_box.BoundingBox.create(xyxy, mask=box_mask)
    col = collection_module.Collection.create(image=image, boxes=boxes)
    params = param_module.FittingParameters.create(
        gnm=gnm_params,
        camera=cam,
    )

    rot_00 = np.zeros((5, 3), dtype=np.float32)
    rot_00[0] = np.array([0.0, 0.2, 0.0], dtype=np.float32)
    rot_01 = np.zeros((5, 3), dtype=np.float32)
    rot_01[0] = np.array([0.0, 0.6, 0.0], dtype=np.float32)
    rot_10 = np.zeros((5, 3), dtype=np.float32)
    rot_10[0] = np.array([0.3, 0.0, 0.0], dtype=np.float32)

    fake_pred = gmr_pred.GMRPrediction(
        identity=np.array(
            [
                np.full((325,), 1.0, dtype=np.float32),
                np.full((325,), 3.0, dtype=np.float32),
                np.full((325,), 5.0, dtype=np.float32),
            ],
            dtype=np.float32,
        ),
        expression=np.zeros((3, 141), dtype=np.float32),
        rotations=np.stack([rot_00, rot_01, rot_10], axis=0),
        translation=np.zeros((3, 3), dtype=np.float32),
        gnm_shape_version=test_versions.GMR_SHAPE_VERSION,
        gnm_shape_variant=gnm_shape_specs.GNMShapeVariant.HEAD,
    )

    proc = gmr_proc.GMRProcessor(
        model=self.model,
        gnm_np=self.gnm_np,
        batch_size=2,
        max_identity_rms=None,
    )
    with mock.patch.object(
        gmr_pred.GMRModel,
        "predict_from_rois",
        return_value=fake_pred,
    ):
      _, out_params = proc.process(col, params)

    out_gnm = pending.require(out_params.gnm, "gnm")
    # Mean of 1.0, 3.0, 5.0 across the 3 active (F, U) entries for person 0.
    np.testing.assert_allclose(out_gnm.identity.value, 3.0, atol=1e-5)

    expected_mean_f0 = (
        transform.Rotation.from_rotvec(np.stack([rot_00[0], rot_01[0]], axis=0))
        .mean()
        .as_rotvec()
    )
    np.testing.assert_allclose(
        out_gnm.rotations.value[0, 0, 0, 0], expected_mean_f0, atol=1e-5
    )
    # Frame 1 had only view 0 active; inactive view 1 must not pull the mean.
    np.testing.assert_allclose(
        out_gnm.rotations.value[0, 1, 0, 0], rot_10[0], atol=1e-5
    )

  def test_errors_and_pipeline_validation(self) -> None:
    with self.assertRaises(ValueError):
      gmr_proc.GMRProcessor(model=self.model, gnm_np=self.gnm_np, batch_size=0)
    for bad_rms in (0.0, -1.0, float("nan"), float("inf")):
      with self.assertRaises(ValueError):
        gmr_proc.GMRProcessor(
            model=self.model, gnm_np=self.gnm_np, max_identity_rms=bad_rms
        )

    proc = gmr_proc.GMRProcessor(model=self.model, gnm_np=self.gnm_np)
    cam = camera_module.Camera.create(image_size=(64, 64))
    gnm_params = param_module.GNMParameters.default(self.gnm_np)
    image = np.zeros((1, 1, 1, 64, 64, 3), dtype=np.uint8)
    boxes = bounding_box.BoundingBox.create(
        np.array([10.0, 10.0, 50.0, 50.0], dtype=np.float32)
    )

    with self.assertRaises(ValueError):
      proc.process(
          collection_module.Collection.create(boxes=boxes),
          param_module.FittingParameters.create(
              gnm=gnm_params,
              camera=cam,
          ),
      )

    with self.assertRaises(ValueError):
      proc.process(
          collection_module.Collection.create(image=image),
          param_module.FittingParameters.create(
              gnm=gnm_params,
              camera=cam,
          ),
      )

    with self.assertRaises(ValueError):
      proc.process(
          collection_module.Collection.create(image=image, boxes=boxes),
          param_module.FittingParameters.create(gnm=gnm_params),
      )

    with self.assertRaises(ValueError):
      proc.process(
          collection_module.Collection.create(image=image, boxes=boxes),
          param_module.FittingParameters.create(camera=cam),
      )

    empty_boxes = bounding_box.BoundingBox.create(
        np.array([10.0, 10.0, 50.0, 50.0], dtype=np.float32),
        mask=np.array([[[False]]], dtype=bool),
    )
    with self.assertRaises(ValueError):
      proc.process(
          collection_module.Collection.create(image=image, boxes=empty_boxes),
          param_module.FittingParameters.create(
              gnm=gnm_params,
              camera=cam,
          ),
      )

    wrong_gnm_np = _make_placeholder_gnm(
        identity_dim=10, expression_dim=141, num_joints=5
    )
    wrong_proc = gmr_proc.GMRProcessor(model=self.model, gnm_np=wrong_gnm_np)
    with self.assertRaises(ValueError):
      wrong_proc.process(
          collection_module.Collection.create(image=image, boxes=boxes),
          param_module.FittingParameters.create(
              gnm=param_module.GNMParameters.default(wrong_gnm_np),
              camera=cam,
          ),
      )

  def test_singleton_box_broadcasts_across_multiframe_image(self) -> None:
    image = np.zeros((1, 2, 1, 64, 64, 3), dtype=np.uint8)
    boxes = bounding_box.BoundingBox.create(
        np.array([10.0, 10.0, 50.0, 50.0], dtype=np.float32)
    )
    cam = camera_module.Camera.create(image_size=(64, 64), focal_length=64.0)
    gnm_params = param_module.GNMParameters.default(
        self.gnm_np, num_people=1, num_frames=2
    )
    proc = gmr_proc.GMRProcessor(model=self.model, gnm_np=self.gnm_np)
    _, out_params = proc.process(
        collection_module.Collection.create(image=image, boxes=boxes),
        param_module.FittingParameters.create(gnm=gnm_params, camera=cam),
    )
    out_gnm = pending.require(out_params.gnm, "gnm")
    self.assertEqual(out_gnm.expression.value.shape, (1, 2, 1, 141))

  def test_singleton_frame_image_broadcasts_and_incompatible_image_raises(
      self,
  ) -> None:
    image = np.zeros((1, 1, 1, 64, 64, 3), dtype=np.uint8)
    boxes = bounding_box.BoundingBox.create(
        np.broadcast_to(
            np.array([10.0, 10.0, 50.0, 50.0], dtype=np.float32), (1, 2, 1, 4)
        )
    )
    cam = camera_module.Camera.create(image_size=(64, 64), focal_length=64.0)
    gnm_params = param_module.GNMParameters.default(
        self.gnm_np, num_people=1, num_frames=2
    )
    proc = gmr_proc.GMRProcessor(model=self.model, gnm_np=self.gnm_np)
    _, out_params = proc.process(
        collection_module.Collection.create(image=image, boxes=boxes),
        param_module.FittingParameters.create(gnm=gnm_params, camera=cam),
    )
    out_gnm = pending.require(out_params.gnm, "gnm")
    self.assertEqual(out_gnm.expression.value.shape, (1, 2, 1, 141))

    nan_boxes = bounding_box.BoundingBox.create(
        np.array([[[[np.nan, 10.0, 50.0, 50.0]]]], dtype=np.float32)
    )
    with self.assertRaisesRegex(ValueError, "Zero active"):
      proc.process(
          collection_module.Collection.create(image=image, boxes=nan_boxes),
          param_module.FittingParameters.create(
              gnm=param_module.GNMParameters.default(self.gnm_np), camera=cam
          ),
      )

    bad_image = np.zeros((1, 3, 1, 64, 64, 3), dtype=np.uint8)
    with self.assertRaisesRegex(ValueError, "(?i)incompatible"):
      proc.process(
          collection_module.Collection.create(image=bad_image, boxes=boxes),
          param_module.FittingParameters.create(gnm=gnm_params, camera=cam),
      )

  def test_uses_landmark_roi_when_valid_landmarks_present(self) -> None:
    cam = camera_module.Camera.create(image_size=(128, 128), focal_length=128.0)
    gnm_params = param_module.GNMParameters.default(self.gnm_np)
    image = np.zeros((1, 1, 1, 128, 128, 3), dtype=np.uint8)
    coarse_boxes = bounding_box.BoundingBox.create(
        np.array([0.0, 0.0, 128.0, 128.0], dtype=np.float32)
    )
    points = np.array(
        [[40.0, 40.0], [80.0, 40.0], [40.0, 80.0], [80.0, 80.0]],
        dtype=np.float32,
    )
    landmarks = landmarks_module.Landmarks.from_single_image(points=points)
    collection = collection_module.Collection.create(
        image=image, boxes=coarse_boxes, landmarks=landmarks
    )
    params = param_module.FittingParameters.create(gnm=gnm_params, camera=cam)

    expected_roi = self.model.roi_from_points(
        points,
        weights=np.ones((4,), dtype=np.float32),
        mask=np.ones((4,), dtype=bool),
        image_size=(128, 128),
        clip_to_image=self.model.crop_to_image,
    )
    fake_pred = gmr_pred.GMRPrediction(
        identity=np.zeros((1, 325), dtype=np.float32),
        expression=np.zeros((1, 141), dtype=np.float32),
        rotations=np.zeros((1, 5, 3), dtype=np.float32),
        translation=np.zeros((1, 3), dtype=np.float32),
        gnm_shape_version=test_versions.GMR_SHAPE_VERSION,
        gnm_shape_variant=gnm_shape_specs.GNMShapeVariant.HEAD,
    )
    proc = gmr_proc.GMRProcessor(model=self.model, gnm_np=self.gnm_np)
    with mock.patch.object(
        gmr_pred.GMRModel, "predict_from_rois", return_value=fake_pred
    ) as mock_predict:
      proc.process(collection, params)

    passed_rois = mock_predict.call_args.args[1]
    self.assertLen(passed_rois, 1)
    np.testing.assert_allclose(
        passed_rois[0].source_rectangle.top_left,
        expected_roi.source_rectangle.top_left,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        passed_rois[0].source_rectangle.size,
        expected_roi.source_rectangle.size,
        atol=1e-4,
    )
    self.assertLess(passed_rois[0].source_rectangle.width, 100.0)

  def test_fails_fast_on_out_of_frame_landmarks_and_uses_boxes_when_disabled(
      self,
  ) -> None:
    cam = camera_module.Camera.create(image_size=(128, 128), focal_length=128.0)
    gnm_params = param_module.GNMParameters.default(self.gnm_np)
    image = np.zeros((1, 1, 1, 128, 128, 3), dtype=np.uint8)
    boxes = bounding_box.BoundingBox.create(
        np.array([10.0, 10.0, 110.0, 110.0], dtype=np.float32)
    )
    out_of_frame_points = np.array(
        [[-10.0, -10.0], [200.0, 200.0]], dtype=np.float32
    )
    valid_points = np.array(
        [[40.0, 40.0], [60.0, 40.0], [40.0, 60.0], [60.0, 60.0]],
        dtype=np.float32,
    )
    fake_pred = gmr_pred.GMRPrediction(
        identity=np.zeros((1, 325), dtype=np.float32),
        expression=np.zeros((1, 141), dtype=np.float32),
        rotations=np.zeros((1, 5, 3), dtype=np.float32),
        translation=np.zeros((1, 3), dtype=np.float32),
        gnm_shape_version=test_versions.GMR_SHAPE_VERSION,
        gnm_shape_variant=gnm_shape_specs.GNMShapeVariant.HEAD,
    )

    proc = gmr_proc.GMRProcessor(model=self.model, gnm_np=self.gnm_np)
    collection_out_of_frame = collection_module.Collection.create(
        image=image,
        boxes=boxes,
        landmarks=landmarks_module.Landmarks.from_single_image(
            points=out_of_frame_points
        ),
    )
    with self.assertRaisesRegex(ValueError, "Zero active"):
      proc.process(
          collection_out_of_frame,
          param_module.FittingParameters.create(gnm=gnm_params, camera=cam),
      )

    proc_box_only = gmr_proc.GMRProcessor(
        model=self.model, gnm_np=self.gnm_np, landmarks_key=None
    )
    collection_valid = collection_module.Collection.create(
        image=image,
        boxes=boxes,
        landmarks=landmarks_module.Landmarks.from_single_image(
            points=valid_points
        ),
    )
    with mock.patch.object(
        gmr_pred.GMRModel, "predict_from_rois", return_value=fake_pred
    ) as mock_box_only:
      proc_box_only.process(
          collection_valid,
          param_module.FittingParameters.create(gnm=gnm_params, camera=cam),
      )
    roi_box_only = mock_box_only.call_args.args[1][0]
    self.assertGreater(roi_box_only.source_rectangle.width, 90.0)

  def test_radial_identity_rms_projection_and_disable(self) -> None:
    image = np.zeros((1, 1, 1, 64, 64, 3), dtype=np.uint8)
    boxes = bounding_box.BoundingBox.create(
        np.array([10.0, 10.0, 50.0, 50.0], dtype=np.float32)
    )
    cam = camera_module.Camera.create(image_size=(64, 64), focal_length=64.0)
    gnm_params = param_module.GNMParameters.default(self.gnm_np)
    collection = collection_module.Collection.create(image=image, boxes=boxes)
    params = param_module.FittingParameters.create(gnm=gnm_params, camera=cam)

    # In-distribution identity (1.0 < rms=1.2 <= 1.5) is preserved untouched.
    in_distribution_identity = np.full((1, 325), 1.2, dtype=np.float32)
    pred_in_distribution = gmr_pred.GMRPrediction(
        identity=in_distribution_identity,
        expression=np.zeros((1, 141), dtype=np.float32),
        rotations=np.zeros((1, 5, 3), dtype=np.float32),
        translation=np.zeros((1, 3), dtype=np.float32),
        gnm_shape_version=test_versions.GMR_SHAPE_VERSION,
        gnm_shape_variant=gnm_shape_specs.GNMShapeVariant.HEAD,
    )
    proc_default = gmr_proc.GMRProcessor(model=self.model, gnm_np=self.gnm_np)
    with mock.patch.object(
        gmr_pred.GMRModel,
        "predict_from_rois",
        return_value=pred_in_distribution,
    ):
      _, out_in_dist = proc_default.process(collection, params)
    np.testing.assert_allclose(
        pending.require(out_in_dist.gnm, "gnm").identity.value[0, 0, 0],
        in_distribution_identity[0],
        atol=1e-6,
    )

    # Out-of-distribution identity (rms=4.0 > 1.5) is radially scaled to rms=1.5
    # preserving direction, while max_identity_rms=None leaves it untouched.
    out_of_distribution_identity = np.linspace(
        -1.0, 1.0, 325, dtype=np.float32
    )[None, :]
    out_of_distribution_identity = out_of_distribution_identity * (
        4.0 / np.sqrt(np.mean(np.square(out_of_distribution_identity)))
    )
    pred_out_of_distribution = gmr_pred.GMRPrediction(
        identity=out_of_distribution_identity,
        expression=np.zeros((1, 141), dtype=np.float32),
        rotations=np.zeros((1, 5, 3), dtype=np.float32),
        translation=np.zeros((1, 3), dtype=np.float32),
        gnm_shape_version=test_versions.GMR_SHAPE_VERSION,
        gnm_shape_variant=gnm_shape_specs.GNMShapeVariant.HEAD,
    )
    with mock.patch.object(
        gmr_pred.GMRModel,
        "predict_from_rois",
        return_value=pred_out_of_distribution,
    ):
      _, out_projected = proc_default.process(collection, params)
    projected_id = np.asarray(
        pending.require(out_projected.gnm, "gnm").identity.value[0, 0, 0]
    )
    np.testing.assert_allclose(
        projected_id, out_of_distribution_identity[0] * (1.5 / 4.0), atol=1e-5
    )
    np.testing.assert_allclose(
        np.sqrt(np.mean(np.square(projected_id))), 1.5, atol=1e-5
    )

    proc_unclamped = gmr_proc.GMRProcessor(
        model=self.model, gnm_np=self.gnm_np, max_identity_rms=None
    )
    with mock.patch.object(
        gmr_pred.GMRModel,
        "predict_from_rois",
        return_value=pred_out_of_distribution,
    ):
      _, out_unclamped = proc_unclamped.process(collection, params)
    np.testing.assert_allclose(
        pending.require(out_unclamped.gnm, "gnm").identity.value[0, 0, 0],
        out_of_distribution_identity[0],
        atol=1e-5,
    )

    for non_finite_value in (float("inf"), float("-inf"), float("nan")):
      non_finite_identity = np.ones((1, 325), dtype=np.float32)
      non_finite_identity[0, 0] = non_finite_value
      pred_non_finite = gmr_pred.GMRPrediction(
          identity=non_finite_identity,
          expression=np.zeros((1, 141), dtype=np.float32),
          rotations=np.zeros((1, 5, 3), dtype=np.float32),
          translation=np.zeros((1, 3), dtype=np.float32),
          gnm_shape_version=test_versions.GMR_SHAPE_VERSION,
          gnm_shape_variant=gnm_shape_specs.GNMShapeVariant.HEAD,
      )
      with mock.patch.object(
          gmr_pred.GMRModel,
          "predict_from_rois",
          return_value=pred_non_finite,
      ):
        with self.assertRaisesRegex(ValueError, "non-finite"):
          proc_default.process(collection, params)


def _make_placeholder_gnm(
    *,
    identity_dim: int = 325,
    expression_dim: int = 141,
    num_joints: int = 5,
    num_vertices: int = 8,
) -> gnm_numpy.GNM:
  """Builds a minimal `gnm_numpy.GNM` instance with non-zero root joint."""
  rng = np.random.default_rng(42)
  template_vertices = rng.normal(scale=0.1, size=(num_vertices, 3)).astype(
      np.float32
  )
  template_joints = np.zeros((num_joints, 3), dtype=np.float32)
  template_joints[0] = np.array([0.05, -0.12, 0.08], dtype=np.float32)
  template_joints[1:] = rng.normal(scale=0.05, size=(num_joints - 1, 3)).astype(
      np.float32
  )

  vertex_id_basis = rng.normal(
      scale=0.01, size=(identity_dim, num_vertices, 3)
  ).astype(np.float32)
  joint_id_basis = rng.normal(
      scale=0.01, size=(identity_dim, num_joints, 3)
  ).astype(np.float32)
  expr_basis = rng.normal(
      scale=0.01, size=(expression_dim, num_vertices, 3)
  ).astype(np.float32)

  skinning_weights = np.zeros((num_joints, num_vertices), dtype=np.float32)
  skinning_weights[0, :] = 1.0

  model_data = {
      "version": test_versions.GMR_SHAPE_VERSION,
      "variant": gnm_shape_specs.GNMShapeVariant.HEAD,
      "template_vertex_positions": template_vertices,
      "template_joint_positions": template_joints,
      "vertex_identity_basis": vertex_id_basis,
      "joint_identity_basis": joint_id_basis,
      "expression_basis": expr_basis,
      "identity_names": [f"id_{i}" for i in range(identity_dim)],
      "joint_names": [f"joint_{i}" for i in range(num_joints)],
      "expression_names": [f"exp_{i}" for i in range(expression_dim)],
      "joint_parent_indices": [0] + list(range(num_joints - 1)),
      "skinning_weights": skinning_weights,
      "quads": np.zeros((1, 4), dtype=np.int32),
      "triangles": np.zeros((1, 3), dtype=np.int32),
      "quad_uvs": np.zeros((1, 4, 2), dtype=np.float32),
      "triangle_uvs": np.zeros((1, 3, 2), dtype=np.float32),
      "mesh_component_names": ["head"],
      "mirror_indices": np.arange(num_vertices, dtype=np.int32),
      "joint_regressor": np.zeros((num_joints, num_vertices), dtype=np.float32),
      "pose_correctives_regressor": np.zeros(
          (9 * num_joints, 3 * num_vertices), dtype=np.float32
      ),
      "bone_aligned_template_joint_orientations": (
          np.broadcast_to(
              np.eye(3, dtype=np.float32), (num_joints, 3, 3)
          ).copy()
      ),
      "vertex_groups": np.ones((1, num_vertices), dtype=np.float32),
      "vertex_group_names": ["head"],
  }
  return gnm_numpy.GNM._from_model_data(model_data)


if __name__ == "__main__":
  absltest.main()
