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

import math

from absl.testing import absltest
from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter.processors import intrinsics
import jax
import jax.numpy as jnp
import numpy as np


class IntrinsicsProcessorsTest(absltest.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.ground_truth_focal = 500.0
    self.camera = camera_module.Camera.create(
        rotation=jnp.zeros((3,), dtype=jnp.float32),
        position=jnp.zeros((3,), dtype=jnp.float32),
        focal_length=jnp.array(self.ground_truth_focal, dtype=jnp.float32),
        principal_point=jnp.array([256.0, 256.0], dtype=jnp.float32),
        image_size=(512, 512),
    )

  def test_intrinsics_from_image_size_fov_degrees(self) -> None:
    fov = 60.0
    expected_focal = 0.5 * 512.0 / math.tan(math.radians(fov) * 0.5)

    processor = intrinsics.IntrinsicsFromImageSizeProcessor(
        fov_degrees=fov,
    )
    observations = collection_module.Collection.create()
    parameters = param_module.FittingParameters.create(camera=self.camera)

    _, updated_params = processor.process(observations, parameters)
    cam = pending.require(updated_params.camera, "camera")

    np.testing.assert_allclose(
        cam.focal_length.value[0, 0, 0],
        np.array([expected_focal, expected_focal]),
        atol=1e-3,
    )
    np.testing.assert_allclose(
        cam.principal_point.value[0, 0, 0],
        np.array([256.0, 256.0]),
        atol=1e-3,
    )

  def test_intrinsics_from_image_size_focal_scale(self) -> None:
    processor = intrinsics.IntrinsicsFromImageSizeProcessor(
        focal_scale=1.5,
    )
    observations = collection_module.Collection.create()
    parameters = param_module.FittingParameters.create(camera=self.camera)

    _, updated_params = processor.process(observations, parameters)
    cam = pending.require(updated_params.camera, "camera")

    np.testing.assert_allclose(
        cam.focal_length.value[0, 0, 0],
        np.array([768.0, 768.0]),
        atol=1e-3,
    )
    np.testing.assert_allclose(
        cam.principal_point.value[0, 0, 0],
        np.array([256.0, 256.0]),
        atol=1e-3,
    )

  def test_intrinsics_from_image_size_invalid_args_raises(self) -> None:
    with self.assertRaisesRegex(ValueError, "fov_degrees must be in"):
      intrinsics.IntrinsicsFromImageSizeProcessor(fov_degrees=0.0)
    with self.assertRaisesRegex(ValueError, "fov_degrees must be in"):
      intrinsics.IntrinsicsFromImageSizeProcessor(fov_degrees=180.0)
    with self.assertRaisesRegex(ValueError, "focal_scale must be > 0"):
      intrinsics.IntrinsicsFromImageSizeProcessor(focal_scale=0.0)

  def test_intrinsics_processors_routing_keys(self) -> None:
    image_proc = intrinsics.IntrinsicsFromImageSizeProcessor()
    self.assertEmpty(image_proc.input_keys)
    self.assertEqual(image_proc.input_output_keys, (image_proc.camera_key,))
    self.assertEmpty(jax.tree.leaves(image_proc))

  def test_intrinsics_from_image_size_multiframe(self) -> None:
    multi_cam = camera_module.Camera.create(
        image_size=jnp.broadcast_to(
            jnp.array([640.0, 480.0], dtype=jnp.float32), (1, 4, 1, 2)
        ),
        focal_length=jnp.broadcast_to(
            jnp.array([500.0, 500.0], dtype=jnp.float32), (1, 4, 1, 2)
        ),
        principal_point=jnp.broadcast_to(
            jnp.array([320.0, 240.0], dtype=jnp.float32), (1, 4, 1, 2)
        ),
        intrinsics_sharing=parameter_container.ParameterSharing.PER_FRAME,
    )
    observations = collection_module.Collection.create()
    parameters = param_module.FittingParameters.create(camera=multi_cam)

    processor = intrinsics.IntrinsicsFromImageSizeProcessor(focal_scale=1.0)
    _, updated_params = processor.process(observations, parameters)
    cam = pending.require(updated_params.camera, "camera")

    self.assertEqual(cam.focal_length.value.shape, (1, 4, 1, 2))
    np.testing.assert_allclose(
        cam.focal_length.value[0, 0, 0],
        np.array([640.0, 640.0]),
        atol=1e-3,
    )
    np.testing.assert_allclose(
        cam.principal_point.value[0, 0, 0],
        np.array([320.0, 240.0]),
        atol=1e-3,
    )

  def test_intrinsics_from_image_size_preserves_per_frame_shape_from_image(
      self,
  ) -> None:
    multi_cam = camera_module.Camera.create(
        image_size=jnp.array([640.0, 480.0], dtype=jnp.float32),
        focal_length=jnp.broadcast_to(
            jnp.array([500.0, 500.0], dtype=jnp.float32), (1, 4, 1, 2)
        ),
        principal_point=jnp.broadcast_to(
            jnp.array([320.0, 240.0], dtype=jnp.float32), (1, 4, 1, 2)
        ),
        intrinsics_sharing=parameter_container.ParameterSharing.PER_FRAME,
    )
    observations = collection_module.Collection.create(
        image=np.zeros((1, 4, 1, 480, 640, 3), dtype=np.uint8)
    )
    parameters = param_module.FittingParameters.create(camera=multi_cam)

    processor = intrinsics.IntrinsicsFromImageSizeProcessor(focal_scale=1.0)
    _, updated_params = processor.process(observations, parameters)
    cam = pending.require(updated_params.camera, "camera")

    self.assertEqual(cam.focal_length.value.shape, (1, 4, 1, 2))
    self.assertEqual(cam.principal_point.value.shape, (1, 4, 1, 2))

  def test_batched_image_size_with_unbatched_focal_length(self):
    batched_sizes = jnp.array(
        [[[[640.0, 480.0]], [[800.0, 600.0]]]], dtype=jnp.float32
    )
    camera = camera_module.Camera.create(
        image_size=batched_sizes,
        focal_length=500.0,
        intrinsics_sharing=parameter_container.ParameterSharing.PER_FRAME,
    )
    observations = collection_module.Collection()
    parameters = param_module.FittingParameters(camera=camera)

    processor = intrinsics.IntrinsicsFromImageSizeProcessor(focal_scale=1.0)
    _, updated_params = processor.process(observations, parameters)
    cam = pending.require(updated_params.camera, "camera")

    self.assertEqual(cam.focal_length.value.shape, (1, 2, 1, 2))
    self.assertEqual(cam.principal_point.value.shape, (1, 2, 1, 2))
    np.testing.assert_allclose(cam.focal_length.value[0, 0, 0], [640.0, 640.0])
    np.testing.assert_allclose(cam.focal_length.value[0, 1, 0], [800.0, 800.0])

  def test_non_finite_focal_scale_raises(self):
    for bad_scale in (float("nan"), float("inf"), float("-inf")):
      with self.assertRaises(ValueError):
        intrinsics.IntrinsicsFromImageSizeProcessor(focal_scale=bad_scale)

  def test_uncanonicalized_per_frame_image_size_is_idempotent(self):
    camera = camera_module.Camera.create(
        image_size=jnp.array(
            [[640.0, 480.0], [800.0, 600.0]], dtype=jnp.float32
        ),
        focal_length=500.0,
        intrinsics_sharing=parameter_container.ParameterSharing.PER_FRAME,
    )
    observations = collection_module.Collection()
    parameters = param_module.FittingParameters(camera=camera)

    processor = intrinsics.IntrinsicsFromImageSizeProcessor(focal_scale=1.0)
    _, params_first = processor.process(observations, parameters)
    _, params_second = processor.process(observations, params_first)
    cam = pending.require(params_second.camera, "camera")

    self.assertEqual(cam.focal_length.value.shape, (1, 2, 1, 2))
    self.assertEqual(cam.principal_point.value.shape, (1, 2, 1, 2))
    np.testing.assert_allclose(cam.focal_length.value[0, 0, 0], [640.0, 640.0])
    np.testing.assert_allclose(cam.focal_length.value[0, 1, 0], [800.0, 800.0])


if __name__ == "__main__":
  absltest.main()
