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

from typing import cast

from absl.testing import absltest
from gnm.prediction.fitter import data_container
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import pytree
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np


@pytree.pytree_dataclass
class _ChildContainer(data_container.DataContainer):
  points: jt.Float[jt.Array, "P F U L 2"]
  indices: jt.Int[jt.Array, "L"] = pytree.field(batched=False)
  label: str = pytree.field(default="child", pytree_node=False)

  @property
  def batch_shape(self) -> tuple[int, int, int]:
    return (
        int(self.points.shape[0]),
        int(self.points.shape[1]),
        int(self.points.shape[2]),
    )


@pytree.pytree_dataclass
class _ParentContainer(data_container.DataContainer):
  child: _ChildContainer
  weights: jt.Float[jt.Array, "#P F U"]
  optional_data: pending.Pending[jt.Float[jt.Array, "P F U 3"]] = (
      pending.PENDING
  )


@pytree.pytree_dataclass
class _NestedNoBatchShapeContainer(data_container.DataContainer):
  points: jt.Float[jt.Array, "P F U L 2"]
  unbatched_indices: jt.Int[jt.Array, "L"] = pytree.field(batched=False)


@pytree.pytree_dataclass
class _CollectionParentContainer(data_container.DataContainer):
  items: list[_NestedNoBatchShapeContainer]
  weights: jt.Float[jt.Array, "#P F U"]


class DataContainerTest(absltest.TestCase):

  def test_validate_and_slice_preserves_unbatched_and_pending_fields(self):
    child = _ChildContainer(
        points=jnp.zeros((2, 4, 3, 5, 2)),
        indices=jnp.arange(5, dtype=jnp.int32),
    )
    parent = _ParentContainer(
        child=child,
        weights=jnp.ones((1, 4, 3)),
    )
    parent.validate()

    sliced = parent[1, 1:3, 2]
    self.assertEqual(sliced.child.points.shape, (1, 2, 1, 5, 2))
    self.assertEqual(sliced.weights.shape, (1, 2, 1))
    np.testing.assert_array_equal(sliced.child.indices, child.indices)
    self.assertEqual(sliced.child.label, "child")
    self.assertIs(sliced.optional_data, pending.PENDING)

  def test_validate_raises_on_rank_under_3_or_incompatible_batch_shapes(self):
    bad_rank = _ChildContainer(
        points=cast(jt.Float[jt.Array, "P F U L 2"], jnp.zeros((4, 5))),
        indices=jnp.arange(5, dtype=jnp.int32),
    )
    with self.assertRaisesRegex(ValueError, "must have at least 3 dimensions"):
      bad_rank.validate()

    child = _ChildContainer(
        points=jnp.zeros((2, 4, 3, 5, 2)),
        indices=jnp.arange(5, dtype=jnp.int32),
    )
    bad_parent = _ParentContainer(
        child=child,
        weights=jnp.ones((3, 4, 3)),
    )
    with self.assertRaisesRegex(
        ValueError, "Incompatible \\(P, F, U\\) batch shapes"
    ):
      bad_parent.validate()

  def test_validate_nested_containers_in_collection_without_batch_shape(self):
    valid_nested = _NestedNoBatchShapeContainer(
        points=jnp.zeros((2, 4, 3, 5, 2)),
        unbatched_indices=jnp.arange(5, dtype=jnp.int32),
    )
    valid_parent = _CollectionParentContainer(
        items=[valid_nested],
        weights=jnp.ones((1, 4, 3)),
    )
    valid_parent.validate()

    incompatible_parent = _CollectionParentContainer(
        items=[valid_nested],
        weights=jnp.ones((3, 4, 3)),
    )
    with self.assertRaisesRegex(
        ValueError, "Incompatible \\(P, F, U\\) batch shapes"
    ):
      incompatible_parent.validate()


if __name__ == "__main__":
  absltest.main()
