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
from gnm.prediction.fitter import pending
import jax
import jax.numpy as jnp
import numpy as np


class PendingTest(absltest.TestCase):

  def test_pending_repr_and_identity(self):
    self.assertIs(pending.PENDING, pending.PendingType.PENDING)
    self.assertEqual(repr(pending.PENDING), "PENDING")
    self.assertTrue(pending.is_pending(pending.PENDING))
    self.assertFalse(pending.is_pending(None))
    self.assertFalse(pending.is_pending(jnp.zeros((2,))))

  def test_pending_bool_raises_type_error(self):
    with self.assertRaisesRegex(TypeError, "PENDING has no truth value"):
      bool(pending.PENDING)

  def test_pending_pytree_registration(self):
    leaves, treedef = jax.tree.flatten(pending.PENDING)
    self.assertEmpty(leaves)
    reconstructed = jax.tree.unflatten(treedef, leaves)
    self.assertIs(reconstructed, pending.PENDING)

    mapped = jax.tree.map(lambda leaf: leaf * 2.0, pending.PENDING)
    self.assertIs(mapped, pending.PENDING)

  def test_require_validates_pending_none_and_type(self):
    with self.assertRaisesRegex(ValueError, "Required value 'boxes'"):
      pending.require(pending.PENDING, "boxes")
    with self.assertRaisesRegex(ValueError, "Required value 'boxes'"):
      pending.require(None, "boxes")

    arr = np.zeros((3,), dtype=np.float32)
    self.assertIs(pending.require(arr, "arr"), arr)
    self.assertIs(pending.require(arr, "arr", np.ndarray), arr)

    with self.assertRaisesRegex(TypeError, "Expected 'arr' to be ndarray"):
      pending.require("not_an_array", "arr", np.ndarray)


if __name__ == "__main__":
  absltest.main()
