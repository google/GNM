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

"""Loss kernels for landmark reprojection error."""

import abc
import enum

from gnm.prediction.fitter import pytree
import jax.numpy as jnp
import jaxtyping as jt


class RobustKernelType(enum.StrEnum):
  """Robust kernel types for loss computation."""

  L1 = "l1"
  L2 = "l2"


@pytree.pytree_dataclass
class Robustifier(pytree.PyTreeNode, abc.ABC):
  """Abstract base class for elementwise residual robustifiers."""

  @abc.abstractmethod
  def __call__(
      self,
      residuals: jt.Float[jt.Array, "..."],
  ) -> jt.Float[jt.Array, "..."]:
    """Applies the robustifier elementwise to `residuals`."""
    raise NotImplementedError("Subclasses must implement __call__.")


@pytree.pytree_dataclass
class L1Robustifier(Robustifier):
  """Elementwise L1 (absolute value) robustifier."""

  def __call__(
      self,
      residuals: jt.Float[jt.Array, "..."],
  ) -> jt.Float[jt.Array, "..."]:
    """Computes elementwise absolute value of `residuals`."""
    return jnp.abs(residuals)


@pytree.pytree_dataclass
class L2Robustifier(Robustifier):
  """Elementwise L2 (squared) robustifier."""

  def __call__(
      self,
      residuals: jt.Float[jt.Array, "..."],
  ) -> jt.Float[jt.Array, "..."]:
    """Computes elementwise square of `residuals`."""
    return jnp.square(residuals)
