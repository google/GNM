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

import functools
import itertools
from typing import cast

from absl.testing import absltest
from absl.testing import parameterized
from gnm.prediction.fitter import reduce as fitting_reduce
import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np


class ReduceTest(parameterized.TestCase):

  def test_reduction_enum_values(self):
    self.assertEqual(fitting_reduce.Reduction.NONE, "none")
    self.assertEqual(fitting_reduce.Reduction.SUM, "sum")
    self.assertEqual(fitting_reduce.Reduction.MEAN, "mean")

  def test_reduce_without_mask(self):
    values = jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32)

    none_res = fitting_reduce.reduce(
        values, reduction=fitting_reduce.Reduction.NONE
    )
    np.testing.assert_allclose(none_res, values)

    sum_res = fitting_reduce.reduce(
        values, reduction=fitting_reduce.Reduction.SUM
    )
    np.testing.assert_allclose(sum_res, 10.0)

    mean_res = fitting_reduce.reduce(
        values, reduction=fitting_reduce.Reduction.MEAN
    )
    np.testing.assert_allclose(mean_res, 2.5)

    sum_axis0 = fitting_reduce.reduce(
        values, reduction=fitting_reduce.Reduction.SUM, axis=0
    )
    np.testing.assert_allclose(sum_axis0, jnp.array([4.0, 6.0]))

  def test_reduce_with_mask(self):
    values = jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32)
    mask = jnp.array([[True, False], [True, True]], dtype=jnp.bool_)

    none_res = fitting_reduce.reduce(
        values, mask=mask, reduction=fitting_reduce.Reduction.NONE
    )
    expected_none = jnp.array([[1.0, 0.0], [3.0, 4.0]])
    np.testing.assert_allclose(none_res, expected_none)

    sum_res = fitting_reduce.reduce(
        values, mask=mask, reduction=fitting_reduce.Reduction.SUM
    )
    np.testing.assert_allclose(sum_res, 8.0)

    mean_res = fitting_reduce.reduce(
        values, mask=mask, reduction=fitting_reduce.Reduction.MEAN
    )
    np.testing.assert_allclose(mean_res, 8.0 / 3.0)

  def test_reduce_trailing_broadcast_mask(self):
    # values: (2, 3), mask: (2,)
    values = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=jnp.float32)
    mask = jnp.array([True, False], dtype=jnp.bool_)

    mean_res = fitting_reduce.reduce(
        values, mask=mask, reduction=fitting_reduce.Reduction.MEAN
    )
    # Mask expands to (2, 1) then broadcasts to (2, 3). Row 0 is active.
    # Elements active: 3. Sum: 1 + 2 + 3 = 6. Mean = 6 / 3 = 2.0.
    np.testing.assert_allclose(mean_res, 2.0)

  def test_reduce_singleton_broadcast_counts_active_elements(self):
    # values: (2, 4), mask: (2, 1)
    values = jnp.ones((2, 4), dtype=jnp.float32)
    mask = jnp.array([[True], [False]], dtype=jnp.bool_)

    mean_res = fitting_reduce.reduce(
        values, mask=mask, reduction=fitting_reduce.Reduction.MEAN
    )
    # 4 active elements in row 0, sum is 4.0, denom is 4.0, mean is 1.0.
    np.testing.assert_allclose(mean_res, 1.0)

  @parameterized.product(
      dtype=(jnp.float16, jnp.bfloat16, jnp.float32),
      floating_mask=(False, True),
  )
  def test_reduce_all_masked_safe_division(self, dtype, floating_mask):
    values = jnp.array([1.0, 2.0, 3.0], dtype=dtype)
    mask = jnp.zeros((3,), dtype=dtype if floating_mask else jnp.bool_)
    for reduce_fn in (fitting_reduce.reduce, jax.jit(fitting_reduce.reduce)):
      mean_res = reduce_fn(values, mask=mask)
      self.assertEqual(mean_res.dtype, dtype)
      self.assertTrue(jnp.isfinite(mean_res))
      np.testing.assert_allclose(mean_res, 0.0)

  @parameterized.parameters(jnp.float16, jnp.bfloat16, jnp.float32)
  def test_reduce_empty_and_active_groups_preserve_dtype_and_gradients(
      self, dtype
  ):
    values = jnp.array([[1.0, 2.0], [3.0, 5.0]], dtype=dtype)
    mask = jnp.array([[False, False], [True, True]])

    def mean_by_row(v):
      return fitting_reduce.reduce(v, mask=mask, axis=1)

    for mean_fn in (mean_by_row, jax.jit(mean_by_row)):
      result = mean_fn(values)
      self.assertEqual(result.dtype, dtype)
      np.testing.assert_allclose(result, [0.0, 4.0])
    gradient = jax.jit(jax.grad(lambda v: jnp.sum(mean_by_row(v))))(values)
    self.assertEqual(gradient.dtype, dtype)
    self.assertTrue(jnp.all(jnp.isfinite(gradient)))
    np.testing.assert_allclose(gradient, [[0.0, 0.0], [0.5, 0.5]])

  @parameterized.parameters(2**-24, 2**-20, 2**-16)
  def test_reduce_preserves_positive_half_subnormal_weights(self, weight):
    values = jnp.array([2.0], dtype=jnp.float16)
    mask = jnp.array([weight], dtype=jnp.float16)
    result = jax.jit(fitting_reduce.reduce)(values, mask=mask)
    self.assertEqual(result.dtype, jnp.float16)
    np.testing.assert_allclose(result, 2.0)

  @parameterized.parameters(jnp.float16, jnp.float32)
  def test_reduce_preserves_explicit_positive_denominator_floor(self, dtype):
    values = jnp.array([2.0], dtype=dtype)
    mask = jnp.array([0.125], dtype=dtype)
    result = fitting_reduce.reduce(values, mask=mask, epsilon=0.25)
    self.assertEqual(result.dtype, dtype)
    np.testing.assert_allclose(result, 1.0)
    self.assertTrue(jnp.isnan(
        fitting_reduce.reduce(values, mask=mask, epsilon=float('nan'))
    ))

  def test_reduce_validation_errors(self):
    values = jnp.ones((2, 3), dtype=jnp.float32)
    mask_high_rank = jnp.ones((2, 3, 1), dtype=jnp.bool_)
    with self.assertRaises(ValueError):
      fitting_reduce.reduce(values, mask=mask_high_rank)

    mask_mismatch = jnp.ones((3,), dtype=jnp.bool_)
    with self.assertRaises(ValueError):
      fitting_reduce.reduce(values, mask=mask_mismatch)

    with self.assertRaises((ValueError, jt.TypeCheckError)):
      fitting_reduce.reduce(
          values, reduction=cast(fitting_reduce.Reduction, "invalid")
      )

  def test_reduce_gradients(self):
    values = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
    mask = jnp.array([True, True, False, False], dtype=jnp.bool_)

    grad_fn = jax.grad(
        lambda vals: fitting_reduce.reduce(
            vals, mask=mask, reduction=fitting_reduce.Reduction.MEAN
        )
    )
    grads = grad_fn(values)
    expected_grads = jnp.array([0.5, 0.5, 0.0, 0.0], dtype=jnp.float32)
    np.testing.assert_allclose(grads, expected_grads)

  def test_reduce_string_reduction(self):
    values = jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32)
    mean_res = fitting_reduce.reduce(values, reduction="mean")
    np.testing.assert_allclose(mean_res, 2.5)

    sum_res = fitting_reduce.reduce(values, reduction="sum")
    np.testing.assert_allclose(sum_res, 10.0)

    none_res = fitting_reduce.reduce(values, reduction="none")
    np.testing.assert_allclose(none_res, values)

  def test_reduce_nan_inf_masked_finite_values_and_grads(self):
    values = jnp.array([1.0, 2.0, jnp.nan, jnp.inf], dtype=jnp.float32)
    mask_bool = jnp.array([True, True, False, False], dtype=jnp.bool_)
    mask_float = jnp.array([1.0, 1.0, 0.0, 0.0], dtype=jnp.float32)

    def loss_fn(
        values_in: jt.Float[jt.Array, "4"],
        current_mask: jt.Bool[jt.Array, "4"] | jt.Float[jt.Array, "4"],
        current_reduction: fitting_reduce.Reduction,
    ) -> jt.Float[jt.Array, ""]:
      out = fitting_reduce.reduce(
          values_in, mask=current_mask, reduction=current_reduction
      )
      return jnp.sum(out)

    reduction_modes = (
        fitting_reduce.Reduction.NONE,
        fitting_reduce.Reduction.SUM,
        fitting_reduce.Reduction.MEAN,
    )
    for mask, reduction_mode in itertools.product(
        (mask_bool, mask_float), reduction_modes
    ):
      res = fitting_reduce.reduce(values, mask=mask, reduction=reduction_mode)
      self.assertTrue(jnp.all(jnp.isfinite(res)))

      grads = jax.grad(
          functools.partial(
              loss_fn, current_mask=mask, current_reduction=reduction_mode
          )
      )(values)
      self.assertTrue(jnp.all(jnp.isfinite(grads)))
      np.testing.assert_allclose(grads[2:], jnp.array([0.0, 0.0]))

  def test_reduce_dtype_preservation(self):
    values_f32 = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
    mask = jnp.array([True, False, True], dtype=jnp.bool_)
    res_f32 = fitting_reduce.reduce(values_f32, mask=mask, reduction="mean")
    self.assertEqual(res_f32.dtype, jnp.float32)

    values_bf16 = jnp.array([1.0, 2.0, 3.0], dtype=jnp.bfloat16)
    res_bf16 = fitting_reduce.reduce(values_bf16, mask=mask, reduction="mean")
    self.assertEqual(res_bf16.dtype, jnp.bfloat16)

  def test_reduce_negative_and_nan_float_mask_gated_out(self):
    values = jnp.array([2.0, 4.0, 10.0, 20.0], dtype=jnp.float32)
    mask = jnp.array([1.0, 3.0, -5.0, jnp.nan], dtype=jnp.float32)

    none_res = fitting_reduce.reduce(
        values, mask=mask, reduction=fitting_reduce.Reduction.NONE
    )
    np.testing.assert_allclose(none_res, jnp.array([2.0, 12.0, 0.0, 0.0]))

    sum_res = fitting_reduce.reduce(
        values, mask=mask, reduction=fitting_reduce.Reduction.SUM
    )
    np.testing.assert_allclose(sum_res, 14.0)

    mean_res = fitting_reduce.reduce(
        values, mask=mask, reduction=fitting_reduce.Reduction.MEAN
    )
    np.testing.assert_allclose(mean_res, 3.5)


if __name__ == "__main__":
  absltest.main()
