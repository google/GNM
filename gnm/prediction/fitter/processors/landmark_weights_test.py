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

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import landmarks as landmarks_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.processors import landmark_weights
import jax
import jax.numpy as jnp
import numpy as np


class LandmarkWeightsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("keep", landmark_weights.OutOfFrameBehavior.KEEP),
      ("zero", landmark_weights.OutOfFrameBehavior.ZERO),
  )
  def test_out_of_frame_weights_in_frame_points_unchanged(
      self, behavior: landmark_weights.OutOfFrameBehavior
  ) -> None:
    image_size = (100.0, 100.0)
    points_2d = jnp.array(
        [[[0.0, 0.0], [50.0, 50.0], [99.9, 99.9]]], dtype=jnp.float32
    )
    weights = jnp.array([[1.0, 2.0, 3.0]], dtype=jnp.float32)
    adjusted = landmark_weights.out_of_frame_weights(
        points_2d=points_2d,
        weights=weights,
        image_size=image_size,
        behavior=behavior,
    )
    np.testing.assert_allclose(adjusted, weights, rtol=1e-5)

  def test_out_of_frame_weights_behavior_keep(self) -> None:
    image_size = (100.0, 100.0)
    points_2d = jnp.array(
        [[[-10.0, 50.0], [150.0, 200.0], [np.nan, 50.0]]], dtype=jnp.float32
    )
    weights = jnp.array([[1.0, 2.0, 3.0]], dtype=jnp.float32)
    adjusted = landmark_weights.out_of_frame_weights(
        points_2d=points_2d,
        weights=weights,
        image_size=image_size,
        behavior=landmark_weights.OutOfFrameBehavior.KEEP,
    )
    np.testing.assert_allclose(
        adjusted, jnp.array([[1.0, 2.0, 0.0]]), rtol=1e-5
    )

  def test_out_of_frame_weights_behavior_zero(self) -> None:
    image_size = (100.0, 100.0)
    points_2d = jnp.array(
        [[[50.0, 50.0], [-1.0, 50.0], [100.0, 50.0], [50.0, 100.0]]],
        dtype=jnp.float32,
    )
    weights = jnp.array([[1.0, 2.0, 3.0, 4.0]], dtype=jnp.float32)
    adjusted = landmark_weights.out_of_frame_weights(
        points_2d=points_2d,
        weights=weights,
        image_size=image_size,
        behavior=landmark_weights.OutOfFrameBehavior.ZERO,
    )
    np.testing.assert_allclose(
        adjusted, jnp.array([[1.0, 0.0, 0.0, 0.0]]), rtol=1e-5
    )

  def test_out_of_frame_weights_nan_coordinates_receive_zero(self) -> None:
    image_size = (100.0, 100.0)
    points_2d = jnp.array(
        [[[np.nan, 50.0], [50.0, np.inf], [-np.inf, 50.0]]], dtype=jnp.float32
    )
    weights = jnp.array([[1.0, 2.0, 3.0]], dtype=jnp.float32)
    for behavior in landmark_weights.OutOfFrameBehavior:
      adjusted = landmark_weights.out_of_frame_weights(
          points_2d=points_2d,
          weights=weights,
          image_size=image_size,
          behavior=behavior,
      )
      np.testing.assert_allclose(adjusted, jnp.zeros_like(weights), rtol=1e-5)

  def _make_placeholder_gnm_parameters(self) -> param_module.GNMParameters:
    return param_module.GNMParameters.create(
        identity=jnp.zeros((1, 1, 1, 4), dtype=jnp.float32),
        expression=jnp.zeros((1, 1, 1, 4), dtype=jnp.float32),
        rotations=jnp.zeros((1, 1, 1, 2, 3), dtype=jnp.float32),
        translation=jnp.zeros((1, 1, 1, 3), dtype=jnp.float32),
    )

  def test_processor_raises_when_camera_pending_even_with_collection_image(
      self,
  ) -> None:
    points = jnp.array([[50.0, 50.0], [200.0, 50.0]], dtype=jnp.float32)
    raw_landmarks = landmarks_module.Landmarks.from_single_image(points=points)
    placeholder_image = jnp.zeros((1, 1, 1, 100, 100, 3), dtype=jnp.uint8)
    collection = collection_module.Collection.create(
        landmarks=raw_landmarks,
        image=placeholder_image,
    )
    parameters = param_module.FittingParameters.create(
        gnm=self._make_placeholder_gnm_parameters(),
    )

    processor = landmark_weights.OutOfFrameWeightsProcessor(
        behavior=landmark_weights.OutOfFrameBehavior.ZERO,
    )
    with self.assertRaises(ValueError):
      processor.process(collection=collection, parameters=parameters)

  def test_processor_reads_camera_image_size(self) -> None:
    points = jnp.array([[50.0, 50.0], [200.0, 50.0]], dtype=jnp.float32)
    raw_landmarks = landmarks_module.Landmarks.from_single_image(points=points)
    collection = collection_module.Collection.create(
        landmarks=raw_landmarks,
        image=pending.PENDING,
    )
    camera_model = camera_module.Camera.create(
        rotation=jnp.zeros(3),
        position=jnp.zeros(3),
        focal_length=jnp.array([500.0, 500.0]),
        principal_point=jnp.array([50.0, 50.0]),
        image_size=jnp.array([100.0, 100.0]),
    )
    parameters = param_module.FittingParameters.create(
        gnm=self._make_placeholder_gnm_parameters(),
        camera=camera_model,
    )

    processor = landmark_weights.OutOfFrameWeightsProcessor(
        behavior=landmark_weights.OutOfFrameBehavior.ZERO,
        normalize=False,
    )
    processed_collection, processed_parameters = processor.process(
        collection=collection,
        parameters=parameters,
    )

    self.assertIs(processed_parameters, parameters)
    expected_weights = jnp.array([[[[1.0, 0.0]]]], dtype=jnp.float32)
    np.testing.assert_allclose(
        pending.require(processed_collection.landmarks, "landmarks").weights,
        expected_weights,
        rtol=1e-5,
    )

  def test_processor_custom_name_and_missing_image_size_raises(self) -> None:
    points = jnp.array([[50.0, 50.0], [200.0, 50.0]], dtype=jnp.float32)
    raw_landmarks = landmarks_module.Landmarks.from_single_image(points=points)
    collection = collection_module.Collection.create(landmarks=raw_landmarks)
    parameters = param_module.FittingParameters.create(
        gnm=self._make_placeholder_gnm_parameters(),
    )

    processor = landmark_weights.OutOfFrameWeightsProcessor(
        name="custom_out_of_frame_proc",
        behavior=landmark_weights.OutOfFrameBehavior.ZERO,
    )
    self.assertEqual(processor.name, "custom_out_of_frame_proc")
    with self.assertRaises(ValueError):
      processor.process(collection=collection, parameters=parameters)

  def test_processor_root_prefixed_keys(self) -> None:
    points = jnp.array([[50.0, 50.0], [200.0, 50.0]], dtype=jnp.float32)
    raw_landmarks = landmarks_module.Landmarks.from_single_image(points=points)
    placeholder_image = jnp.zeros((1, 1, 1, 100, 100, 3), dtype=jnp.uint8)
    collection = collection_module.Collection.create(
        landmarks=raw_landmarks,
        image=placeholder_image,
    )
    camera_params = camera_module.Camera.create(image_size=(100.0, 100.0))
    parameters = param_module.FittingParameters.create(
        gnm=self._make_placeholder_gnm_parameters(),
        camera=camera_params,
    )

    processor = landmark_weights.OutOfFrameWeightsProcessor(
        landmark_key=routing.Key("collection.landmarks"),
        camera_key=routing.Key("parameters.camera"),
        behavior=landmark_weights.OutOfFrameBehavior.ZERO,
        normalize=False,
    )
    processed_collection, _ = processor.process(
        collection=collection,
        parameters=parameters,
    )
    expected_weights = jnp.array([[[[1.0, 0.0]]]], dtype=jnp.float32)
    np.testing.assert_allclose(
        pending.require(processed_collection.landmarks, "landmarks").weights,
        expected_weights,
        rtol=1e-5,
    )

  def test_processor_routing_key_metadata(self) -> None:
    processor = landmark_weights.OutOfFrameWeightsProcessor()
    self.assertEqual(processor.name, "OutOfFrameWeightsProcessor")
    self.assertEqual(
        processor.behavior, landmark_weights.OutOfFrameBehavior.ZERO
    )
    self.assertEqual(processor.input_keys, (processor.camera_key,))
    self.assertEqual(processor.input_output_keys, (processor.landmark_key,))
    self.assertEqual(processor.landmark_key.access, routing.Access.READ_WRITE)
    self.assertEqual(processor.camera_key.access, routing.Access.READ)
    self.assertEmpty(jax.tree.leaves(processor))

  def test_processor_broadcasts_uncanonicalized_per_frame_image_size(
      self,
  ) -> None:
    points = jnp.array(
        [[
            [[[50.0, 50.0], [120.0, 50.0]]],
            [[[50.0, 50.0], [120.0, 50.0]]],
        ]],
        dtype=jnp.float32,
    )
    weights = jnp.ones((1, 2, 1, 2), dtype=jnp.float32)
    landmarks = landmarks_module.Landmarks.create(
        points=points, weights=weights
    )
    collection = collection_module.Collection.create(landmarks=landmarks)
    camera = camera_module.Camera.create(
        image_size=jnp.array(
            [[100.0, 100.0], [200.0, 200.0]], dtype=jnp.float32
        ),
        intrinsics_sharing=parameter_container.ParameterSharing.PER_FRAME,
    )
    parameters = param_module.FittingParameters.create(camera=camera)

    processor = landmark_weights.OutOfFrameWeightsProcessor(
        behavior=landmark_weights.OutOfFrameBehavior.ZERO,
        normalize=False,
    )
    processed_collection, _ = processor.process(
        collection=collection,
        parameters=parameters,
    )
    expected_weights = jnp.array(
        [[[[1.0, 0.0]], [[1.0, 1.0]]]], dtype=jnp.float32
    )
    np.testing.assert_allclose(
        pending.require(processed_collection.landmarks, "landmarks").weights,
        expected_weights,
        rtol=1e-5,
    )

  def test_normalize_landmark_weights_invariance_and_tempering(self) -> None:
    points_small = jnp.array(
        [[[10.0, 20.0], [110.0, 20.0], [10.0, 120.0], [110.0, 120.0]]],
        dtype=jnp.float32,
    )
    weights_small = jnp.array([[1.0, 16.0, 16.0, 64.0]], dtype=jnp.float32)

    normalized_small = landmark_weights.normalize_landmark_weights(
        points_small, weights_small, target_scale=25_000.0, power=0.5
    )
    normalized_large = landmark_weights.normalize_landmark_weights(
        points_small * 4.0,
        weights_small * 100.0,
        target_scale=25_000.0,
        power=0.5,
    )

    diag_sq_small = 100.0**2 + 100.0**2
    np.testing.assert_allclose(
        float(jnp.median(normalized_small)) * diag_sq_small, 25_000.0, rtol=1e-5
    )
    # Invariant to 4x image resolution scale and 100x raw detector scale.
    np.testing.assert_allclose(
        normalized_small, normalized_large * (4.0**2), rtol=1e-5
    )

    # Exact power tempering with invalid (zero weight, NaN coord) zeroing.
    points = jnp.array(
        [[
            [0.0, 0.0],
            [100.0, 0.0],
            [0.0, 100.0],
            [50.0, 50.0],
            [np.nan, 50.0],
        ]],
        dtype=jnp.float32,
    )
    weights = jnp.array([[1.0, 10.0, 100.0, 0.0, 50.0]], dtype=jnp.float32)
    normalized = landmark_weights.normalize_landmark_weights(
        points, weights, target_scale=20_000.0, power=0.5
    )
    np.testing.assert_allclose(
        normalized,
        jnp.array([[np.sqrt(0.1), 1.0, np.sqrt(10.0), 0.0, 0.0]]),
        rtol=1e-5,
    )

    # Even-count arithmetic median: median([1, 16]) = 8.5.
    two_points = jnp.array([[[0.0, 0.0], [100.0, 100.0]]], dtype=jnp.float32)
    np.testing.assert_allclose(
        landmark_weights.normalize_landmark_weights(
            two_points,
            jnp.array([[1.0, 16.0]], dtype=jnp.float32),
            target_scale=20_000.0,
            power=1.0,
        ),
        np.array([[1.0 / 8.5, 16.0 / 8.5]], dtype=jnp.float32),
        rtol=1e-5,
    )

  def test_normalize_landmark_weights_edge_cases(self) -> None:
    points = jnp.array(
        [[[0.0, 0.0], [100.0, 0.0], [0.0, 100.0]]], dtype=jnp.float32
    )
    base_weights = jnp.array([[1.0, 16.0, 256.0]], dtype=jnp.float32)
    expected = landmark_weights.normalize_landmark_weights(
        points, base_weights, target_scale=20_000.0, power=0.25
    )

    # Tiny positive normal weights below eps=1e-6 match unit-scale output.
    np.testing.assert_allclose(
        landmark_weights.normalize_landmark_weights(
            points, base_weights * 1e-20, target_scale=20_000.0, power=0.25
        ),
        expected,
        rtol=1e-5,
    )

    # Wide dynamic range and near-max even-count weights stay finite.
    np.testing.assert_allclose(
        landmark_weights.normalize_landmark_weights(
            points,
            jnp.array([[1e-30, 1e-30, 1e10]], dtype=jnp.float32),
            target_scale=20_000.0,
            power=0.25,
        ),
        jnp.array([[1.0, 1.0, 1e10]]),
        rtol=1e-4,
    )
    two_points = jnp.array([[[0.0, 0.0], [100.0, 100.0]]], dtype=jnp.float32)
    np.testing.assert_allclose(
        landmark_weights.normalize_landmark_weights(
            two_points,
            jnp.array([[3e38, 3e38]], dtype=jnp.float32),
            target_scale=20_000.0,
            power=0.25,
        ),
        np.ones((1, 2), dtype=jnp.float32),
        rtol=1e-5,
    )

    # Subnormal weights, coincident points, and empty inputs return zeros/empty.
    subnormal = jnp.full((1, 3), 1e-40, dtype=jnp.float32)
    np.testing.assert_array_equal(
        landmark_weights.normalize_landmark_weights(points, subnormal),
        jnp.zeros_like(subnormal),
    )
    coincident = jnp.full((1, 3, 2), 50.0, dtype=jnp.float32)
    np.testing.assert_array_equal(
        landmark_weights.normalize_landmark_weights(coincident, base_weights),
        jnp.zeros_like(base_weights),
    )
    for points_shape, weights_shape in (((1, 0, 2), (1, 0)), ((0, 2), (0,))):
      empty = landmark_weights.normalize_landmark_weights(
          jnp.zeros(points_shape, dtype=jnp.float32),
          jnp.zeros(weights_shape, dtype=jnp.float32),
      )
      self.assertEqual(empty.shape, weights_shape)

  def test_normalize_landmark_weights_jit_and_finite_grads(self) -> None:
    grad_fn = jax.jit(
        jax.grad(
            lambda weights, points, power: jnp.sum(
                landmark_weights.normalize_landmark_weights(
                    points, weights, target_scale=20_000.0, power=power
                )
            ),
            argnums=(0, 1),
        ),
        static_argnums=(2,),
    )

    # Degenerate single point produces zero gradients.
    grad_weights, grad_points = grad_fn(
        jnp.array([[1e30]], dtype=jnp.float32),
        jnp.array([[[50.0, 50.0]]], dtype=jnp.float32),
        2.0,
    )
    np.testing.assert_array_equal(
        grad_weights, np.zeros((1, 1), dtype=np.float32)
    )
    np.testing.assert_array_equal(
        grad_points, np.zeros((1, 1, 2), dtype=np.float32)
    )

    # Mixed valid/invalid entries and near-max weights keep finite gradients.
    mixed_points = jnp.array(
        [[[0.0, 0.0], [100.0, 0.0], [0.0, 100.0], [50.0, 50.0], [np.nan, 0.0]]],
        dtype=jnp.float32,
    )
    mixed_weights = jnp.array(
        [[1.0, 16.0, 0.0, np.nan, np.inf]], dtype=jnp.float32
    )
    for power in (0.0, 0.25):
      grad_weights, grad_points = grad_fn(mixed_weights, mixed_points, power)
      self.assertTrue(bool(jnp.all(jnp.isfinite(grad_weights))))
      self.assertTrue(bool(jnp.all(jnp.isfinite(grad_points))))

    grad_weights, grad_points = grad_fn(
        jnp.array([[3e38, 3e38]], dtype=jnp.float32),
        jnp.array([[[0.0, 0.0], [100.0, 100.0]]], dtype=jnp.float32),
        0.25,
    )
    self.assertTrue(bool(jnp.all(jnp.isfinite(grad_weights))))
    self.assertTrue(bool(jnp.all(jnp.isfinite(grad_points))))

  def test_normalize_landmark_weights_rejects_invalid_inputs(self) -> None:
    points = jnp.array([[[0.0, 0.0], [100.0, 100.0]]], dtype=jnp.float32)
    weights = jnp.array([[1.0, 1.0]], dtype=jnp.float32)
    for kwargs, pattern in (
        ({"target_scale": float("nan")}, "target_scale"),
        ({"target_scale": 0.0}, "target_scale"),
        ({"power": float("inf")}, "power"),
        ({"power": -0.5}, "power"),
        ({"eps": float("nan")}, "eps"),
        ({"eps": 0.0}, "eps"),
    ):
      with self.subTest(kwargs=kwargs):
        with self.assertRaisesRegex(ValueError, pattern):
          landmark_weights.normalize_landmark_weights(points, weights, **kwargs)
    for bad_points, bad_weights in (
        (jnp.zeros((1, 2, 3), dtype=jnp.float32), weights),
        (jnp.zeros((2,), dtype=jnp.float32), jnp.ones(())),
    ):
      with self.subTest(points_shape=bad_points.shape):
        with self.assertRaisesRegex(ValueError, "points_2d"):
          landmark_weights.normalize_landmark_weights(bad_points, bad_weights)

  def test_processor_normalizes_and_respects_disable(self) -> None:
    points = jnp.array(
        [[10.0, 10.0], [90.0, 10.0], [10.0, 90.0], [150.0, 50.0]],
        dtype=jnp.float32,
    )
    weights = jnp.array([2.0, 8.0, 32.0, 100.0], dtype=jnp.float32)
    raw_landmarks = landmarks_module.Landmarks.from_single_image(
        points=points, weights=weights
    )
    collection = collection_module.Collection.create(landmarks=raw_landmarks)
    camera = camera_module.Camera.create(image_size=(100.0, 100.0))
    parameters = param_module.FittingParameters.create(
        gnm=self._make_placeholder_gnm_parameters(), camera=camera
    )

    norm_collection, _ = landmark_weights.OutOfFrameWeightsProcessor().process(
        collection=collection, parameters=parameters
    )
    normalized_weights = pending.require(
        norm_collection.landmarks, "landmarks"
    ).weights[0, 0, 0]
    self.assertEqual(float(normalized_weights[3]), 0.0)
    diag_sq = 80.0**2 + 80.0**2
    np.testing.assert_allclose(
        float(jnp.median(normalized_weights[:3])) * diag_sq,
        25_000.0,
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        float(normalized_weights[2] / normalized_weights[0]), 2.0, rtol=1e-5
    )

    raw_collection, _ = landmark_weights.OutOfFrameWeightsProcessor(
        normalize=False
    ).process(collection=collection, parameters=parameters)
    np.testing.assert_allclose(
        pending.require(raw_collection.landmarks, "landmarks").weights[0, 0, 0],
        jnp.array([2.0, 8.0, 32.0, 0.0]),
        rtol=1e-5,
    )

    with self.assertRaisesRegex(TypeError, "target_scale"):
      landmark_weights.OutOfFrameWeightsProcessor(
          target_scale=25_000.0,  # pyrefly: ignore[unexpected-keyword]
      )
    with self.assertRaisesRegex(TypeError, "power"):
      landmark_weights.OutOfFrameWeightsProcessor(
          power=0.25,  # pyrefly: ignore[unexpected-keyword]
      )

  def test_processor_handles_degenerate_and_empty_instances(self) -> None:
    # Frame 0: 1 in-frame point (degenerate); frame 1: valid; frame 2: empty.
    points = jnp.array(
        [[
            [[[50.0, 50.0], [200.0, 50.0], [210.0, 50.0]]],
            [[[0.0, 0.0], [100.0, 0.0], [0.0, 100.0]]],
            [[[150.0, 50.0], [200.0, 50.0], [210.0, 50.0]]],
        ]],
        dtype=jnp.float32,
    )
    weights = jnp.array(
        [[[[1.0, 1.0, 1.0]], [[1.0, 16.0, 256.0]], [[1.0, 1.0, 1.0]]]],
        dtype=jnp.float32,
    )
    collection = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.create(
            points=points, weights=weights
        )
    )
    parameters = param_module.FittingParameters.create(
        camera=camera_module.Camera.create(image_size=(120.0, 120.0))
    )
    processor = landmark_weights.OutOfFrameWeightsProcessor()

    with self.assertLogs(level="WARNING") as logs:
      processed_collection, _ = processor.process(
          collection=collection, parameters=parameters
      )
    self.assertTrue(any("1/3 instance(s)" in msg for msg in logs.output))
    out_weights = pending.require(
        processed_collection.landmarks, "landmarks"
    ).weights[0, :, 0]
    np.testing.assert_array_equal(out_weights[0], np.zeros(3, dtype=np.float32))
    np.testing.assert_allclose(
        out_weights[1],
        np.array([0.625, 1.25, 2.5], dtype=np.float32),
        rtol=1e-5,
    )
    np.testing.assert_array_equal(out_weights[2], np.zeros(3, dtype=np.float32))

    # All out-of-frame landmarks produce zeros without warning.
    empty_collection = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.from_single_image(
            points=jnp.array([[150.0, 50.0], [200.0, 50.0]], dtype=jnp.float32)
        )
    )
    with self.assertNoLogs(level="WARNING"):
      processed_empty, _ = processor.process(
          collection=empty_collection, parameters=parameters
      )
    np.testing.assert_array_equal(
        pending.require(processed_empty.landmarks, "landmarks").weights,
        np.zeros((1, 1, 1, 2), dtype=np.float32),
    )

  def test_processor_rejects_invalid_normalization_inputs_and_overflow(
      self,
  ) -> None:
    collection = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks.from_single_image(
            points=jnp.array(
                [[0.0, 0.0], [80.0, 0.0], [0.0, 80.0]], dtype=jnp.float32
            )
        )
    )
    parameters = param_module.FittingParameters.create(
        gnm=self._make_placeholder_gnm_parameters(),
        camera=camera_module.Camera.create(image_size=(100.0, 100.0)),
    )
    processor = landmark_weights.OutOfFrameWeightsProcessor()

    with (
        mock.patch.object(
            landmark_weights,
            "_apply_normalization",
            autospec=True,
            return_value=jnp.full((1, 1, 1, 3), jnp.inf, dtype=jnp.float32),
        ),
        self.assertRaisesRegex(ValueError, "non-finite values"),
    ):
      processor.process(collection=collection, parameters=parameters)

    bad_collection = collection_module.Collection.create(
        landmarks=landmarks_module.Landmarks(
            points=jnp.zeros((1, 1, 1, 2, 3), dtype=jnp.float32),
            weights=jnp.ones((1, 1, 1, 2), dtype=jnp.float32),
            mask=jnp.ones((1, 1, 1, 2), dtype=jnp.bool_),
        )
    )
    with self.assertRaisesRegex(ValueError, "points_2d"):
      processor.process(collection=bad_collection, parameters=parameters)


if __name__ == "__main__":
  absltest.main()
