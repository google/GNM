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

"""Functions necessary for converting among different expression bases."""

from collections.abc import Sequence

from gnm.shape import gnm_xnp
import numpy as np


def conversion_matrix(
    source: np.ndarray, target: np.ndarray, lambda_: float = 0.0
) -> np.ndarray:
  """Computes the conversion matrix between two sets of bases.

  Let T, S be the target and source bases of shapes (N x Bt) and (N x Bs)
  respectively, where N is the dimension of a base and Bt, Bs are the numbers of
  target and source bases, let I be an identity matrix of shape (Bt x Bt) and λ
  be the regularization weight. The source vector s is transformed to a target
  vector t as follows:

  t = (T' * T + λI)^-1 * T' * S * s,

  which comes from the least-squares solution of this minimization problem:

  argmin_t || T * t - S * s ||^2 + λ * || t ||^2.

  Args:
    source: Source basis of shape (N, Bs).
    target: Target basis of shape (N, Bt).
    lambda_: Regularization weight.

  Returns:
    The conversion matrix from source to target, shape (Bt, Bs).
  """
  regularizer = lambda_ * np.eye(target.shape[1])
  return np.linalg.inv(target.T @ target + regularizer) @ target.T @ source


def get_masked_expression_basis(
    gnm: gnm_xnp.GNM,
    groups: Sequence[str] | None = None,
) -> np.ndarray:
  """Returns portion of GNM expression basis for specified vertex groups.

  Args:
    gnm: GNM model instance.
    groups: Sequence of vertex group expressions to include in basis. Defaults
      to ('head', '-upper_teeth_and_gums') when `gnm` has a 'head' vertex group,
      or ('skin', 'lower_teeth_and_gums', 'tongue', '-upper_teeth_and_gums')
      otherwise.

  Returns:
    Expression basis of shape (3V', B), where V' is number of group
    vertices, B is number of components.
  """
  if groups is None:
    head_groups = (
        ('head',)
        if 'head' in gnm.vertex_group_names
        else ('skin', 'lower_teeth_and_gums', 'tongue')
    )
    groups = (*head_groups, '-upper_teeth_and_gums')

  indices = gnm.vertex_group_indices(*groups)
  group_basis = np.asarray(gnm.expression_basis)[:, indices]
  n_comps, n_verts = group_basis.shape[:2]
  flat_basis = np.reshape(group_basis, (n_comps, n_verts * 3))
  return flat_basis.T
