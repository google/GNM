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
import dataclasses
import os
from typing import Self

from absl.testing import absltest
from gnm.prediction import gnm_loader
from gnm.prediction.fitter import bounding_box
from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import correspondences as correspondences_module
from gnm.prediction.fitter import first_order_fitter as fitter_module
from gnm.prediction.fitter import forward as forward_module
from gnm.prediction.fitter import landmarks as landmarks_module
from gnm.prediction.fitter import loggers
from gnm.prediction.fitter import optimizer as optimizer_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import sampling as sampling_module
from gnm.prediction.fitter.losses import face_losses
from gnm.prediction.fitter.metrics import parameters as param_metrics
from gnm.prediction.fitter.metrics import pixel_reprojection
from gnm.prediction.fitter.processors import box as box_proc
from gnm.prediction.fitter.processors import gmr as gmr_proc
from gnm.prediction.fitter.processors import image_io
from gnm.prediction.fitter.processors import intrinsics
from gnm.prediction.fitter.processors import landmark_weights
from gnm.prediction.fitter.processors import landmarks as landmarks_proc
from gnm.prediction.fitter.processors import pipeline as pipeline_processor
from gnm.prediction.fitter.processors import pnp_initializer
from gnm.prediction.fitter.scenarios import collection_builder
from gnm.prediction.fitter.scenarios import presets as scenario_presets
from gnm.prediction.fitter.scenarios import scenario as scenario_module
from gnm.prediction.models import test_versions
from gnm.prediction.predictors import gmr as gmr_pred
from gnm.prediction.predictors import landmarks as landmarks_pred
from gnm.prediction.predictors.backends import base as backends_base
from gnm.prediction.predictors.detectors import sliding_window_detector
from gnm.prediction.predictors.metadata import gmr_metadata
from gnm.prediction.predictors.metadata import inference_metadata
from gnm.prediction.predictors.metadata import landmark_metadata
from gnm.prediction.predictors.metadata import roi_info
from gnm.prediction.predictors.trackers import landmark_tracker
from gnm.shape import gnm_jax
from gnm.shape import gnm_numpy
from gnm.shape import gnm_shape_specs
from gnm.shape import gnm_test_utils
import jax.numpy as jnp
import numpy as np
import optax


class CollectionBuilderTest(absltest.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.gnm_np = gnm_test_utils.load_gnm(gnm_numpy.GNM, "v3", "head")
    gnm_loader.register_fitter_vertex_groups(self.gnm_np)
    self.gnm_jnp = gnm_test_utils.load_gnm(gnm_jax.GNM, "v3", "head")

  def test_from_scenario_defaults(self) -> None:
    image_proc = image_io.ImageProcessor.from_image(
        np.zeros((16, 16, 3), dtype=np.uint8)
    )
    builder = collection_builder.CollectionBuilder.from_scenario(
        scenario_module.Scenario.SINGLE_PERSON_IMAGE,
        image_processor=image_proc,
        gnm_np=self.gnm_np,
    )
    self.assertLen(builder.processors, 3)
    self.assertIs(builder.processors[0], image_proc)
    built_collection, parameters = builder.build()
    self.assertEqual(built_collection.image_size, (16, 16))
    self.assertIsInstance(parameters.gnm, param_module.GNMParameters)
    self.assertIsInstance(parameters.camera, camera_module.Camera)
    assert isinstance(parameters.camera, camera_module.Camera)
    self.assertTrue(parameters.camera.focal_length.optimize)

  def test_from_scenario_known_camera_focal_length_not_optimized(self) -> None:
    image_proc = image_io.ImageProcessor.from_image(
        np.zeros((16, 16, 3), dtype=np.uint8)
    )
    camera = camera_module.Camera.create(
        image_size=(16, 16),
        sharing=parameter_container.ParameterSharing.PER_VIEW,
    )
    builder = collection_builder.CollectionBuilder.from_scenario(
        scenario_module.Scenario.SINGLE_PERSON_IMAGE,
        image_processor=image_proc,
        gnm_np=self.gnm_np,
        camera=camera,
    )
    unused_collection, parameters = builder.build()
    self.assertIsInstance(parameters.camera, camera_module.Camera)
    assert isinstance(parameters.camera, camera_module.Camera)
    self.assertFalse(parameters.camera.focal_length.optimize)

  def test_from_scenario_pending_omits_seed_processors(self) -> None:
    image_proc = image_io.ImageProcessor.from_image(
        np.zeros((16, 16, 3), dtype=np.uint8)
    )
    builder_no_gnm = collection_builder.CollectionBuilder.from_scenario(
        scenario_module.Scenario.SINGLE_PERSON_IMAGE,
        image_processor=image_proc,
        gnm_np=self.gnm_np,
        gnm_parameters=pending.PENDING,
    )
    self.assertLen(builder_no_gnm.processors, 2)
    _, params_no_gnm = builder_no_gnm.build()
    self.assertIs(params_no_gnm.gnm, pending.PENDING)
    self.assertIsInstance(params_no_gnm.camera, camera_module.Camera)

    builder_no_cam = collection_builder.CollectionBuilder.from_scenario(
        scenario_module.Scenario.SINGLE_PERSON_IMAGE,
        image_processor=image_proc,
        gnm_np=self.gnm_np,
        camera=pending.PENDING,
    )
    self.assertLen(builder_no_cam.processors, 2)
    _, params_no_cam = builder_no_cam.build()
    self.assertIsInstance(params_no_cam.gnm, param_module.GNMParameters)
    self.assertIs(params_no_cam.camera, pending.PENDING)

  def test_mismatched_image_processor_raises(self) -> None:
    image_proc = image_io.ImageProcessor.from_image(
        np.zeros((16, 16, 3), dtype=np.uint8)
    )
    with self.assertRaises(ValueError):
      collection_builder.CollectionBuilder.from_scenario(
          scenario_module.Scenario.INDEPENDENT_IMAGES,
          image_processor=image_proc,
          gnm_np=self.gnm_np,
      )

  def test_from_scenario_single_person_and_independent_images_and_overrides(
      self,
  ) -> None:
    frames = [
        np.zeros((16, 16, 3), dtype=np.uint8),
        np.zeros((16, 16, 3), dtype=np.uint8),
    ]
    same_person_proc = image_io.ImageProcessor.from_images(frames)
    same_person_builder = collection_builder.CollectionBuilder.from_scenario(
        scenario_module.Scenario.SINGLE_PERSON_IMAGES,
        image_processor=same_person_proc,
        gnm_np=self.gnm_np,
    )
    same_col, same_params = same_person_builder.build()
    self.assertEqual(same_col.batch_shape, (1, 2, 1))
    same_gnm = pending.require(same_params.gnm, "gnm")
    self.assertEqual(same_gnm.identity.value.shape[:3], (1, 1, 1))
    self.assertEqual(same_gnm.expression.value.shape[:3], (1, 2, 1))

    indep_proc = image_io.ImageProcessor(
        views=(image_io.ImageListSource.create(frames),),
        stack_axis=image_io.StackAxis.PERSON,
    )
    indep_builder = collection_builder.CollectionBuilder.from_scenario(
        scenario_module.Scenario.INDEPENDENT_IMAGES,
        image_processor=indep_proc,
        gnm_np=self.gnm_np,
    )
    indep_col, indep_params = indep_builder.build()
    self.assertEqual(indep_col.batch_shape, (2, 1, 1))
    indep_gnm = pending.require(indep_params.gnm, "gnm")
    self.assertEqual(indep_gnm.identity.value.shape[:3], (2, 1, 1))

    known_gnm = param_module.GNMParameters.default(
        self.gnm_np, num_people=1, num_frames=2
    )
    known_builder = collection_builder.CollectionBuilder.from_scenario(
        scenario_module.Scenario.SINGLE_PERSON_IMAGES,
        image_processor=same_person_proc,
        gnm_np=self.gnm_np,
        gnm_parameters=known_gnm,
    )
    _, known_params = known_builder.build()
    self.assertIsInstance(known_params.gnm, param_module.GNMParameters)

    custom_gnm_sharing = param_module.GNMSharing(
        identity=parameter_container.ParameterSharing.GLOBAL,
        expression=parameter_container.ParameterSharing.PER_PERSON_FRAME,
        rotations=parameter_container.ParameterSharing.PER_PERSON_FRAME,
        translation=parameter_container.ParameterSharing.PER_PERSON_FRAME,
    )
    custom_cam_sharing = param_module.CameraSharing(
        intrinsics=parameter_container.ParameterSharing.PER_FRAME,
        extrinsics=parameter_container.ParameterSharing.PER_FRAME,
    )
    override_builder = collection_builder.CollectionBuilder.from_scenario(
        scenario_module.Scenario.SINGLE_PERSON_IMAGES,
        image_processor=same_person_proc,
        gnm_np=self.gnm_np,
        gnm_sharing=custom_gnm_sharing,
        camera_sharing=custom_cam_sharing,
    )
    _, override_params = override_builder.build()
    override_gnm = pending.require(override_params.gnm, "gnm")
    override_cam = pending.require(override_params.camera, "camera")
    self.assertEqual(
        override_gnm.identity.sharing,
        parameter_container.ParameterSharing.GLOBAL,
    )
    self.assertEqual(
        override_cam.focal_length.sharing,
        parameter_container.ParameterSharing.PER_FRAME,
    )
    self.assertEqual(override_cam.focal_length.value.shape[:3], (1, 2, 1))

  def test_video_pipeline_end_to_end(self) -> None:
    correspondences = correspondences_module.LandmarkCorrespondences.create(
        indices=jnp.linspace(
            0, self.gnm_jnp.num_vertices - 1, 16, dtype=jnp.int32
        )
    )
    connectivity = np.array([[0, 1], [1, 2]], dtype=np.int32)
    camera = camera_module.Camera.create(
        position=jnp.array([0.0, 0.0, -1.0], dtype=jnp.float32),
        focal_length=250.0,
        principal_point=(64.0, 64.0),
        image_size=(128, 128),
        sharing=parameter_container.ParameterSharing.PER_VIEW,
    )
    gt_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=camera,
        num_people=1,
        num_frames=4,
    )
    placeholder_landmarks = landmarks_module.Landmarks.from_video(
        points=jnp.zeros((4, 16, 2), dtype=jnp.float32),
        correspondences=correspondences,
    )
    gt_output = forward_module.landmark_fitting_forward(
        gnm_jnp=self.gnm_jnp,
        parameters=gt_params,
        collection=collection_module.Collection.create(
            landmarks=placeholder_landmarks
        ),
    )
    assert gt_output.landmarks_2d is not None

    landmarks_video = landmarks_module.Landmarks.from_video(
        points=gt_output.landmarks_2d[0, :, 0],
        weights=jnp.ones((4, 16), dtype=jnp.float32),
        correspondences=correspondences,
        connectivity=connectivity,
    )
    boxes_video = bounding_box.BoundingBox.from_points(
        landmarks_video.points,
        expansion_factor=0.1,
        mask=landmarks_video.mask,
        ignore_nans=True,
    )
    video_image_processor = image_io.ImageProcessor.from_images(
        [np.zeros((128, 128, 3), dtype=np.uint8)] * 4
    )

    video_stages = self._two_step_stages(
        scenario_module.Scenario.SINGLE_PERSON_VIDEO
    )

    video_history_logger = loggers.HistoryLogger(frequency=1)
    video_builder = collection_builder.CollectionBuilder.from_scenario(
        scenario_module.Scenario.SINGLE_PERSON_VIDEO,
        image_processor=video_image_processor,
        gnm_np=self.gnm_np,
        camera=camera,
    )
    video_pipeline = pipeline_processor.ProcessorPipeline(
        processors=(
            *video_builder.processors,
            box_proc.ConstantBoxProcessor(boxes=boxes_video),
            landmarks_proc.ConstantLandmarksProcessor(
                landmarks=landmarks_video
            ),
            landmark_weights.OutOfFrameWeightsProcessor(),
            pnp_initializer.GNMPnPInitializer(
                gnm_np=self.gnm_np,
                smoothing_window=5,
            ),
            fitter_module.FirstOrderFitter(
                name="fitter",
                stages=video_stages,
                forward_fn=lambda parameters, collection: (
                    forward_module.landmark_fitting_forward(
                        gnm_jnp=self.gnm_jnp,
                        parameters=parameters,
                        collection=collection,
                    )
                ),
                losses=face_losses.build_face_loss(gnm_np=self.gnm_np),
                metrics=(
                    pixel_reprojection.PixelReprojectionMetric(),
                    *param_metrics.build_default_parameter_metrics(),
                ),
                logger=video_history_logger,
            ),
        )
    )
    video_observations, fitted_video_params = video_pipeline.process(
        collection_module.Collection(),
        param_module.FittingParameters(),
    )
    video_output = forward_module.landmark_fitting_forward(
        gnm_jnp=self.gnm_jnp,
        parameters=fitted_video_params,
        collection=video_observations,
    )

    self.assertEqual(video_observations.num_frames, 4)
    self.assertEqual(
        video_output.vertices.shape,
        (1, 4, 1, self.gnm_jnp.num_vertices, 3),
    )
    self.assertNotEmpty(video_history_logger.history.loss_history)

  def test_custom_uncalibrated_pipeline_validation_and_overrides(self) -> None:
    correspondences = correspondences_module.LandmarkCorrespondences.create(
        indices=jnp.linspace(
            0, self.gnm_jnp.num_vertices - 1, 16, dtype=jnp.int32
        )
    )
    connectivity = np.array([[0, 1], [1, 2]], dtype=np.int32)
    gt_camera = camera_module.Camera.create(
        position=jnp.array([0.0, 0.0, -1.0], dtype=jnp.float32),
        focal_length=250.0,
        principal_point=(64.0, 64.0),
        image_size=(128, 128),
    )
    gt_params = param_module.FittingParameters.default(
        gnm_jnp=self.gnm_jnp,
        camera=gt_camera,
        num_people=1,
        num_frames=1,
    )
    placeholder_landmarks = landmarks_module.Landmarks.from_single_image(
        points=jnp.zeros((16, 2), dtype=jnp.float32),
        correspondences=correspondences,
    )
    gt_output = forward_module.landmark_fitting_forward(
        gnm_jnp=self.gnm_jnp,
        parameters=gt_params,
        collection=collection_module.Collection.create(
            landmarks=placeholder_landmarks
        ),
    )
    assert gt_output.landmarks_2d is not None

    custom_landmarks = landmarks_module.Landmarks.from_single_image(
        points=gt_output.landmarks_2d[0, 0, 0],
        weights=jnp.ones((16,), dtype=jnp.float32),
        correspondences=correspondences,
        connectivity=connectivity,
    )
    custom_boxes = bounding_box.BoundingBox.from_points(
        custom_landmarks.points,
        expansion_factor=0.1,
        mask=custom_landmarks.mask,
        ignore_nans=True,
    )
    custom_image_rgb = np.zeros((128, 128, 3), dtype=np.uint8)

    custom_stages = (
        optimizer_module.StageConfig(
            name="rigid_alignment",
            num_steps=80,
            learning_rate=2e-2,
            optimizer=optax.amsgrad,
            trainable_keys=("gnm.rotations", "gnm.translation"),
            overrides={
                "pose_prior.weight": 1e-2,
                "identity_prior.weight": 0.0,
                "expression_prior.weight": 0.0,
            },
        ),
        optimizer_module.StageConfig(
            name="full_refinement",
            num_steps=300,
            learning_rate=5e-3,
            optimizer=optax.amsgrad,
            overrides={
                "identity_prior.weight": 1e-4,
                "expression_prior.weight": 1e-3,
                "pose_prior.weight": 1e-3,
            },
        ),
    )

    custom_history_logger = loggers.HistoryLogger(frequency=1)
    custom_builder = collection_builder.CollectionBuilder.from_scenario(
        scenario_module.Scenario.SINGLE_PERSON_IMAGE,
        image_processor=image_io.ImageProcessor.from_image(custom_image_rgb),
        gnm_np=self.gnm_np,
    )
    custom_pipeline = pipeline_processor.ProcessorPipeline(
        processors=(
            *custom_builder.processors,
            box_proc.ConstantBoxProcessor(boxes=custom_boxes),
            landmarks_proc.ConstantLandmarksProcessor(
                landmarks=custom_landmarks
            ),
            landmark_weights.OutOfFrameWeightsProcessor(),
            intrinsics.IntrinsicsFromImageSizeProcessor(),
            pnp_initializer.GNMPnPInitializer(
                gnm_np=self.gnm_np,
                min_landmarks=4,
            ),
            fitter_module.FirstOrderFitter(
                name="fitter",
                stages=custom_stages,
                forward_fn=lambda parameters, collection: (
                    forward_module.landmark_fitting_forward(
                        gnm_jnp=self.gnm_jnp,
                        parameters=parameters,
                        collection=collection,
                    )
                ),
                losses=face_losses.build_face_loss(gnm_np=self.gnm_np),
                metrics=(
                    pixel_reprojection.PixelReprojectionMetric(),
                    *param_metrics.build_default_parameter_metrics(),
                ),
                logger=custom_history_logger,
            ),
        )
    )

    custom_pipeline = custom_pipeline.with_overrides({
        "GNMPnPInitializer.min_landmarks": 6,
        "fitter.stages.rigid_alignment.num_steps": 2,
        "fitter.stages.full_refinement.num_steps": 2,
    })
    self.assertEqual(
        custom_pipeline.get_by_path("GNMPnPInitializer.min_landmarks"), 6
    )
    self.assertEqual(
        custom_pipeline.get_by_path("fitter.stages.rigid_alignment.num_steps"),
        2,
    )

    updated_observations, updated_params = custom_pipeline.process(
        collection_module.Collection(),
        param_module.FittingParameters(),
    )
    custom_output = forward_module.landmark_fitting_forward(
        gnm_jnp=self.gnm_jnp,
        parameters=updated_params,
        collection=updated_observations,
    )
    self.assertEqual(
        custom_output.vertices.shape,
        (1, 1, 1, self.gnm_jnp.num_vertices, 3),
    )

  def test_single_image_ml_inference_pnp_and_gmr_end_to_end(self) -> None:
    landmark_model = self._load_fake_landmark_model()
    gmr_model = self._load_fake_gmr_model()
    image_rgb = np.zeros((96, 96, 3), dtype=np.uint8)
    builder = collection_builder.CollectionBuilder.from_scenario(
        scenario_module.Scenario.SINGLE_PERSON_IMAGE,
        image_processor=image_io.ImageProcessor.from_image(image_rgb),
        gnm_np=self.gnm_np,
    )
    box_processor = box_proc.IndependentImageBoxProcessor(
        detector=sliding_window_detector.SlidingWindowDetector(
            model=landmark_model,
            roi_size_ratios=(0.8,),
            overlap=0.5,
            top_k=1,
        )
    )
    landmark_processor = landmarks_proc.DenseLandmarksProcessor(
        model=landmark_model, refinement_steps=1
    )
    stages = self._two_step_stages(scenario_module.Scenario.SINGLE_PERSON_IMAGE)

    pnp_pipeline = pipeline_processor.ProcessorPipeline(
        processors=(
            *builder.processors,
            box_processor,
            landmark_processor,
            landmark_weights.OutOfFrameWeightsProcessor(),
            intrinsics.IntrinsicsFromImageSizeProcessor(),
            pnp_initializer.GNMPnPInitializer(gnm_np=self.gnm_np),
            fitter_module.FirstOrderFitter(
                name="pnp_fitter",
                stages=stages,
                forward_fn=lambda parameters, collection: (
                    forward_module.landmark_fitting_forward(
                        gnm_jnp=self.gnm_jnp,
                        parameters=parameters,
                        collection=collection,
                    )
                ),
                losses=face_losses.build_face_loss(gnm_np=self.gnm_np),
                metrics=(
                    pixel_reprojection.PixelReprojectionMetric(),
                    *param_metrics.build_default_parameter_metrics(),
                ),
            ),
        )
    )
    gmr_pipeline = pipeline_processor.ProcessorPipeline(
        processors=(
            *builder.processors,
            box_processor,
            landmark_processor,
            landmark_weights.OutOfFrameWeightsProcessor(),
            intrinsics.IntrinsicsFromImageSizeProcessor(),
            gmr_proc.GMRProcessor(model=gmr_model, gnm_np=self.gnm_np),
            fitter_module.FirstOrderFitter(
                name="gmr_fitter",
                stages=stages,
                forward_fn=lambda parameters, collection: (
                    forward_module.landmark_fitting_forward(
                        gnm_jnp=self.gnm_jnp,
                        parameters=parameters,
                        collection=collection,
                    )
                ),
                losses=face_losses.build_face_loss(gnm_np=self.gnm_np),
                metrics=(
                    pixel_reprojection.PixelReprojectionMetric(),
                    *param_metrics.build_default_parameter_metrics(),
                ),
            ),
        )
    )

    for pipeline in (pnp_pipeline, gmr_pipeline):
      observations, fitted_params = pipeline.process(
          collection_module.Collection(),
          param_module.FittingParameters(),
      )
      output = forward_module.landmark_fitting_forward(
          gnm_jnp=self.gnm_jnp,
          parameters=fitted_params,
          collection=observations,
      )
      landmarks_obs = pending.require(observations.landmarks, "landmarks")
      self.assertEqual(landmarks_obs.points.shape, (1, 1, 1, 599, 2))
      self.assertEqual(
          output.vertices.shape,
          (1, 1, 1, self.gnm_jnp.num_vertices, 3),
      )
      self.assertTrue(bool(jnp.all(jnp.isfinite(output.vertices))))

  def test_video_ml_tracking_and_gmr_end_to_end(self) -> None:
    landmark_model = self._load_fake_landmark_model()
    gmr_model = self._load_fake_gmr_model()
    video_frames = [np.zeros((96, 96, 3), dtype=np.uint8)] * 3
    tracker = landmark_tracker.LandmarkTracker(
        model=landmark_model,
        detector=sliding_window_detector.SlidingWindowDetector(
            model=landmark_model,
            roi_size_ratios=(0.8,),
            overlap=0.5,
            top_k=1,
        ),
        refinement_steps=1,
    )
    builder = collection_builder.CollectionBuilder.from_scenario(
        scenario_module.Scenario.SINGLE_PERSON_VIDEO,
        image_processor=image_io.ImageProcessor.from_images(video_frames),
        gnm_np=self.gnm_np,
    )
    box_processor = box_proc.DetectorTrackerBoxProcessor(tracker=tracker)
    landmark_processor = landmarks_proc.DenseLandmarksProcessor(
        model=landmark_model, refinement_steps=1
    )
    stages = self._two_step_stages(scenario_module.Scenario.SINGLE_PERSON_VIDEO)
    history_logger = loggers.HistoryLogger(frequency=1)
    pipeline = pipeline_processor.ProcessorPipeline(
        processors=(
            *builder.processors,
            box_processor,
            landmark_processor,
            landmark_weights.OutOfFrameWeightsProcessor(),
            intrinsics.IntrinsicsFromImageSizeProcessor(),
            gmr_proc.GMRProcessor(model=gmr_model, gnm_np=self.gnm_np),
            fitter_module.FirstOrderFitter(
                name="video_ml_fitter",
                stages=stages,
                forward_fn=lambda parameters, collection: (
                    forward_module.landmark_fitting_forward(
                        gnm_jnp=self.gnm_jnp,
                        parameters=parameters,
                        collection=collection,
                    )
                ),
                losses=face_losses.build_face_loss(gnm_np=self.gnm_np),
                metrics=(
                    pixel_reprojection.PixelReprojectionMetric(),
                    *param_metrics.build_default_parameter_metrics(),
                ),
                logger=history_logger,
            ),
        )
    )

    observations, fitted_params = pipeline.process(
        collection_module.Collection(),
        param_module.FittingParameters(),
    )
    output = forward_module.landmark_fitting_forward(
        gnm_jnp=self.gnm_jnp,
        parameters=fitted_params,
        collection=observations,
    )
    self.assertEqual(
        output.vertices.shape,
        (1, 3, 1, self.gnm_jnp.num_vertices, 3),
    )
    self.assertNotEmpty(history_logger.history.loss_history)

  def _load_fake_landmark_model(self) -> landmarks_pred.LandmarkModel:
    """Creates a hermetic in-memory 599-landmark `LandmarkModel`."""
    num_landmarks = 599
    indices = tuple(
        int(index)
        for index in np.linspace(
            0, self.gnm_jnp.num_vertices - 1, num_landmarks, dtype=np.int32
        )
    )
    metadata = inference_metadata.InferenceMetadata(
        default_signature="face_dense_599",
        roi_info=roi_info.ROIInfo(
            roi_size=roi_info.ROISize(width=64, height=64),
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
                        landmarks=landmark_metadata.LandmarkMetadata(
                            image_key="image",
                            coordinates_key="landmarks_pixel",
                            variances_key="landmarks_sigmas",
                            landmark_indices=indices,
                        ),
                    ),
                ),
            ),
        ),
    )
    return landmarks_pred.LandmarkModel(
        backend=_FakeLandmarkBackend(num_landmarks=num_landmarks),
        metadata=metadata,
        signature="face_dense_599",
    )

  def _load_fake_gmr_model(self) -> gmr_pred.GMRModel:
    """Creates a hermetic in-memory HEAD `GMRModel`."""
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
        default_signature="inference_with_camera_to_image",
        roi_info=roi_info.ROIInfo(
            roi_size=roi_info.ROISize(width=64, height=64),
            expansion_factor=1.25,
            padding_mode="replicate",
        ),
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
        backend=_FakeGMRBackend(
            identity_dim=self.gnm_np.identity_dim,
            expression_dim=self.gnm_np.expression_dim,
            num_joints=self.gnm_np.num_joints,
        ),
        metadata=metadata,
        signature="inference_with_camera_to_image",
    )

  def _two_step_stages(
      self, scenario: scenario_module.Scenario
  ) -> tuple[optimizer_module.StageConfig, ...]:
    """Returns 2-step stage overrides with rescaled schedules for fast tests."""
    stages: list[optimizer_module.StageConfig] = []
    for stage_cfg in scenario_presets.presets_for_scenario(scenario):
      learning_rate = (
          scenario_presets.warmup_cosine_schedule(2)
          if callable(stage_cfg.learning_rate)
          else stage_cfg.learning_rate
      )
      if isinstance(stage_cfg.sampler, sampling_module.ChunkSampler):
        stages.append(
            dataclasses.replace(
                stage_cfg,
                num_steps=2,
                learning_rate=learning_rate,
                sampler=sampling_module.ChunkSampler(
                    chunk_size=65,
                    overlap=1,
                    steps_per_chunk=2,
                    freeze_overlap=True,
                ),
            )
        )
      else:
        stages.append(
            dataclasses.replace(
                stage_cfg, num_steps=2, learning_rate=learning_rate
            )
        )
    return tuple(stages)


class _FakeGMRBackend(backends_base.InferenceBackend):
  """In-memory fake GMR backend returning identity pose at z=1.0."""

  def __init__(
      self,
      *,
      identity_dim: int,
      expression_dim: int,
      num_joints: int,
  ) -> None:
    self._identity_dim = identity_dim
    self._expression_dim = expression_dim
    self._num_joints = num_joints

  @classmethod
  def from_path(
      cls,
      path: str | os.PathLike[str],
      *,
      options: backends_base.BackendOptions | None = None,
  ) -> Self:
    del path, options
    return cls(identity_dim=325, expression_dim=141, num_joints=5)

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
    batch_size = int(inputs["color_image"].shape[0])
    translation = np.broadcast_to(
        np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (batch_size, 3)
    ).copy()
    return {
        "identity": np.zeros(
            (batch_size, self._identity_dim), dtype=np.float32
        ),
        "expression": np.zeros(
            (batch_size, self._expression_dim), dtype=np.float32
        ),
        "rotations": np.zeros(
            (batch_size, self._num_joints, 3), dtype=np.float32
        ),
        "translation": translation,
    }


class _FakeLandmarkBackend(backends_base.InferenceBackend):
  """In-memory fake landmark backend returning deterministic coordinates."""

  def __init__(self, num_landmarks: int) -> None:
    self._num_landmarks = num_landmarks

  @classmethod
  def from_path(
      cls,
      path: str | os.PathLike[str],
      *,
      options: backends_base.BackendOptions | None = None,
  ) -> Self:
    del path, options
    return cls(num_landmarks=599)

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
    images = inputs["image"]
    batch_size = int(images.shape[0])
    angles = np.linspace(
        0.0, 2.0 * np.pi, self._num_landmarks, endpoint=False, dtype=np.float32
    )
    coords = np.stack(
        [32.0 + 16.0 * np.cos(angles), 32.0 + 16.0 * np.sin(angles)],
        axis=-1,
    )
    landmarks_pixel = np.broadcast_to(
        coords[np.newaxis, :, :], (batch_size, self._num_landmarks, 2)
    ).copy()
    landmarks_sigmas = np.full(
        (batch_size, self._num_landmarks), 0.1, dtype=np.float32
    )
    return {
        "landmarks_pixel": landmarks_pixel,
        "landmarks_sigmas": landmarks_sigmas,
    }


if __name__ == "__main__":
  absltest.main()
