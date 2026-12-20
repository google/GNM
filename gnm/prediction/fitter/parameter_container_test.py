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
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import pytree
import jax
import jax.numpy as jnp
import numpy as np


@pytree.pytree_dataclass
class _FakeParameterContainer(parameter_container.ParameterContainer):
  shared_vec: pending.Pending[parameter_container.Parameter] = pending.PENDING
  per_frame_vec: pending.Pending[parameter_container.Parameter] = (
      pending.PENDING
  )
  label: str = pytree.field(default="sample", pytree_node=False)


class ParameterContainerTest(absltest.TestCase):

  def _make_container(self) -> _FakeParameterContainer:
    return _FakeParameterContainer(
        shared_vec=parameter_container.Parameter.create(
            jnp.ones((2, 1, 1, 4)),
            optimize=True,
            sharing=parameter_container.ParameterSharing.PER_PERSON,
            semantic_rank=1,
        ),
        per_frame_vec=parameter_container.Parameter.create(
            jnp.arange(2 * 3 * 1 * 4, dtype=jnp.float32).reshape(2, 3, 1, 4),
            optimize=False,
            sharing=parameter_container.ParameterSharing.PER_PERSON_FRAME,
            semantic_rank=1,
        ),
    )

  def test_slice_and_broadcast_to(self):
    container = self._make_container()
    container.validate()

    sliced = container[1, 2, 0]
    sliced_shared = pending.require(sliced.shared_vec, "shared_vec")
    sliced_per_frame = pending.require(sliced.per_frame_vec, "per_frame_vec")
    self.assertEqual(sliced_shared.value.shape, (1, 1, 1, 4))
    self.assertEqual(sliced_per_frame.value.shape, (1, 1, 1, 4))
    self.assertEqual(sliced.label, "sample")

    broadcasted = container.broadcast_to((2, 3, 5))
    bcast_shared = pending.require(broadcasted.shared_vec, "shared_vec")
    bcast_per_frame = pending.require(
        broadcasted.per_frame_vec, "per_frame_vec"
    )
    self.assertEqual(bcast_shared.value.shape, (2, 3, 5, 4))
    self.assertEqual(bcast_per_frame.value.shape, (2, 3, 5, 4))

  def test_create_mask_with_and_without_trainable_keys(self):
    container = self._make_container()
    default_mask = container.create_mask()
    self.assertTrue(
        pending.require(default_mask.shared_vec, "shared_vec").value
    )
    self.assertFalse(
        pending.require(default_mask.per_frame_vec, "per_frame_vec").value
    )

    filtered_mask = container.create_mask(trainable_keys=("shared_vec",))
    self.assertTrue(
        pending.require(filtered_mask.shared_vec, "shared_vec").value
    )
    self.assertFalse(
        pending.require(filtered_mask.per_frame_vec, "per_frame_vec").value
    )

    wildcard_mask = container.create_mask(trainable_keys=("*",))
    self.assertTrue(
        pending.require(wildcard_mask.shared_vec, "shared_vec").value
    )
    self.assertFalse(
        pending.require(wildcard_mask.per_frame_vec, "per_frame_vec").value
    )

    with self.assertRaises(KeyError):
      container.create_mask(trainable_keys=("non_existent",))

  def test_update_reduces_shared_axes_and_validates_target_fields(self):
    container = self._make_container()
    new_shared = jnp.array(
        [[[[2.0]], [[4.0]], [[6.0]]], [[[10.0]], [[20.0]], [[30.0]]]],
        dtype=jnp.float32,
    )
    new_shared = jnp.broadcast_to(new_shared, (2, 3, 1, 4))
    updated = container.update(shared_vec=new_shared)
    updated_shared = pending.require(updated.shared_vec, "shared_vec")
    self.assertEqual(updated_shared.value.shape, (2, 1, 1, 4))
    np.testing.assert_allclose(
        updated_shared.value[0, 0, 0], np.full((4,), 4.0)
    )
    np.testing.assert_allclose(
        updated_shared.value[1, 0, 0], np.full((4,), 20.0)
    )

    mask = jnp.array([[[True], [False], [False]], [[False], [True], [True]]])
    masked_updated = container.update(mask=mask, shared_vec=new_shared)
    masked_shared = pending.require(masked_updated.shared_vec, "shared_vec")
    np.testing.assert_allclose(masked_shared.value[0, 0, 0], np.full((4,), 2.0))
    np.testing.assert_allclose(
        masked_shared.value[1, 0, 0], np.full((4,), 25.0)
    )

    with self.assertRaises(AttributeError):
      container.update(unknown_field=new_shared)
    with self.assertRaises(TypeError):
      container.update(label=new_shared)

  def test_pending_fields_support(self):
    empty_container = _FakeParameterContainer()
    empty_container.validate()
    self.assertEqual(empty_container.to_dict(), {})
    self.assertIs(empty_container[None], empty_container)

    sliced = empty_container[0, 1, 0]
    self.assertIs(sliced.shared_vec, pending.PENDING)
    self.assertIs(sliced.per_frame_vec, pending.PENDING)

    broadcasted = empty_container.broadcast_to((2, 3, 4))
    self.assertIs(broadcasted.shared_vec, pending.PENDING)
    self.assertIs(broadcasted.per_frame_vec, pending.PENDING)

    mask = empty_container.create_mask()
    self.assertIs(mask.shared_vec, pending.PENDING)

    filtered_mask = empty_container.create_mask(trainable_keys=("shared_vec",))
    self.assertIs(filtered_mask.shared_vec, pending.PENDING)

  def test_parameter_getitem_unpadded_sharing_and_semantic_rank_2(self):
    per_frame = parameter_container.Parameter.create(
        jnp.arange(4 * 2, dtype=jnp.float32).reshape(4, 2),
        sharing=parameter_container.ParameterSharing.PER_FRAME,
        semantic_rank=1,
    )
    per_view = parameter_container.Parameter.create(
        jnp.arange(3 * 2, dtype=jnp.float32).reshape(3, 2),
        sharing=parameter_container.ParameterSharing.PER_VIEW,
        semantic_rank=1,
    )
    per_person_view = parameter_container.Parameter.create(
        jnp.arange(2 * 3 * 2, dtype=jnp.float32).reshape(2, 3, 2),
        sharing=parameter_container.ParameterSharing.PER_PERSON_VIEW,
        semantic_rank=1,
    )
    rot_mats = parameter_container.Parameter.create(
        jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32), (2, 3, 3)),
        sharing=parameter_container.ParameterSharing.PER_PERSON,
        semantic_rank=2,
    )

    self.assertEqual(per_frame[0, 1:3, 0].value.shape, (2, 2))
    np.testing.assert_allclose(per_frame[0, 1:3, 0].value, per_frame.value[1:3])
    self.assertEqual(per_view[0, 0, 1:3].value.shape, (2, 2))
    np.testing.assert_allclose(per_view[0, 0, 1:3].value, per_view.value[1:3])
    self.assertEqual(per_person_view[1, 0, 1:3].value.shape, (1, 2, 2))
    np.testing.assert_allclose(
        per_person_view[1, 0, 1:3].value, per_person_view.value[1:2, 1:3]
    )
    self.assertEqual(rot_mats[1, 0, 0].value.shape, (1, 3, 3))

    class TrainableKey:

      @property
      def persons(self):
        return None

      @property
      def frames(self):
        return None

      @property
      def views(self):
        return None

      @property
      def mask(self):
        return None

      @property
      def trainable_mask(self):
        # Shape (2, 4, 3): only frame 1 is trainable.
        mask = jnp.zeros((2, 4, 3), dtype=jnp.bool_)
        return mask.at[:, 1, :].set(True)

    key = TrainableKey()
    grads_frame = jax.grad(
        lambda v: jnp.sum(per_frame.replace(value=v)[key].value)
    )(per_frame.value)
    expected_frame_grads = jnp.array(
        [[0.0, 0.0], [1.0, 1.0], [0.0, 0.0], [0.0, 0.0]], dtype=jnp.float32
    )
    np.testing.assert_array_equal(grads_frame, expected_frame_grads)

  def test_create_mask_direct_dict_field_without_wildcards(self):
    @pytree.pytree_dataclass
    class _DictContainer(parameter_container.ParameterContainer):
      param_dict: dict[str, parameter_container.Parameter]

    container = _DictContainer(
        param_dict={
            "a": parameter_container.Parameter.create(
                jnp.ones((1, 1, 1, 2)), optimize=True
            ),
            "b": parameter_container.Parameter.create(
                jnp.ones((1, 1, 1, 2)), optimize=False
            ),
        }
    )
    mask = container.create_mask(trainable_keys=("param_dict",))
    self.assertTrue(mask.param_dict["a"].value)
    self.assertFalse(mask.param_dict["b"].value)

  def test_update_ignores_masked_nans_and_preserves_fully_masked_slices(self):
    initial = jnp.array(
        [[[[1.0, 2.0, 3.0]]], [[[4.0, 5.0, 6.0]]]], dtype=jnp.float32
    )
    shared_param = parameter_container.Parameter.create(
        initial,
        sharing=parameter_container.ParameterSharing.PER_PERSON,
        semantic_rank=1,
    )
    new_val = jnp.array(
        [
            [
                [[10.0, 20.0, 30.0]],
                [[jnp.nan, jnp.nan, jnp.nan]],
                [[30.0, 40.0, 50.0]],
            ],
            [
                [[jnp.nan, jnp.nan, jnp.nan]],
                [[jnp.inf, -jnp.inf, jnp.nan]],
                [[99.0, 99.0, 99.0]],
            ],
        ],
        dtype=jnp.float32,
    )
    mask = jnp.array([
        [[True], [False], [True]],
        [[False], [False], [False]],
    ])
    updated = shared_param.update(new_val, mask=mask)
    self.assertEqual(updated.value.shape, (2, 1, 1, 3))
    np.testing.assert_allclose(
        updated.value[0, 0, 0],
        np.array([20.0, 30.0, 40.0], dtype=np.float32),
    )
    np.testing.assert_allclose(
        updated.value[1, 0, 0],
        np.array([4.0, 5.0, 6.0], dtype=np.float32),
    )

  def test_update_unique_sharing_applies_mask_and_supports_jit_and_grad(self):
    unique_param = parameter_container.Parameter.create(
        jnp.array([[[[7.0, 8.0]]]], dtype=jnp.float32),
        sharing=parameter_container.ParameterSharing.UNIQUE,
        semantic_rank=1,
    )
    new_val = jnp.array(
        [[[[1.0, 2.0]], [[jnp.nan, jnp.nan]]]], dtype=jnp.float32
    )
    mask = jnp.array([[[True], [False]]])

    jitted_update = jax.jit(lambda val, m: unique_param.update(val, mask=m))
    updated = jitted_update(new_val, mask)
    self.assertEqual(updated.value.shape, (1, 2, 1, 2))
    np.testing.assert_allclose(
        updated.value[0, :, 0],
        np.array([[1.0, 2.0], [7.0, 8.0]], dtype=np.float32),
    )

    shared_param = parameter_container.Parameter.create(
        jnp.ones((1, 1, 1, 2), dtype=jnp.float32),
        sharing=parameter_container.ParameterSharing.PER_PERSON,
        semantic_rank=1,
    )
    grads = jax.grad(
        lambda val: jnp.sum(shared_param.update(val, mask=mask).value)
    )(new_val)
    np.testing.assert_allclose(
        grads[0, :, 0],
        np.array([[1.0, 1.0], [0.0, 0.0]], dtype=np.float32),
    )


if __name__ == "__main__":
  absltest.main()
