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

from absl.testing import absltest
from absl.testing import parameterized
from gnm.prediction.fitter.losses import kernels
import jax.numpy as jnp


class KernelsTest(parameterized.TestCase):

  def test_enum_members(self):
    self.assertEqual(kernels.RobustKernelType.L1, "l1")
    self.assertEqual(kernels.RobustKernelType.L2, "l2")

  def test_l1_and_l2_robustifiers(self):
    residual_values = jnp.array([-2.0, 0.0, 3.0], dtype=jnp.float32)
    l1_result = kernels.L1Robustifier()(residual_values)
    expected_l1 = jnp.array([2.0, 0.0, 3.0], dtype=jnp.float32)
    self.assertTrue(jnp.allclose(l1_result, expected_l1))

    l2_result = kernels.L2Robustifier()(residual_values)
    expected_l2 = jnp.array([4.0, 0.0, 9.0], dtype=jnp.float32)
    self.assertTrue(jnp.allclose(l2_result, expected_l2))

  @parameterized.parameters(
      (kernels.L1Robustifier(),),
      (kernels.L2Robustifier(),),
  )
  def test_robustifier_preserves_shape(self, robustifier: kernels.Robustifier):
    residual_values = jnp.array([0.5, 1.0, 2.0], dtype=jnp.float32)
    loss_result = robustifier(residual_values)
    self.assertEqual(loss_result.shape, residual_values.shape)


if __name__ == "__main__":
  absltest.main()
