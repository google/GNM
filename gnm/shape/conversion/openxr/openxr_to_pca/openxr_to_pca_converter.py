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

"""Least-squares conversion from the OpenXR to the PCA GNM expression basis."""

from gnm.shape import gnm_shape_specs
from gnm.shape import gnm_xnp
from gnm.shape.conversion.openxr.openxr_to_pca import expression_basis_conversion
import numpy as np


class OpenXRToPCAConverter:
  """Converts OpenXR GNM expression parameters to the PCA expression basis."""

  def __init__(
      self,
      pca_gnm: gnm_xnp.GNM,
      openxr_gnm: gnm_xnp.GNM,
      lambda_: float = 1e-4,
  ):
    """Constructs the converter.

    Args:
      pca_gnm: PCA GNM instance (for example, the `HEAD` variant).
      openxr_gnm: OpenXR GNM instance (the `OPENXR_HEAD` variant).
      lambda_: Least-squares regularization for OpenXR to PCA expression basis
        conversion.

    Raises:
      ValueError: If either GNM model has an unsupported body part or the two
        models have different versions.
    """
    if pca_gnm.body_part != gnm_shape_specs.GNMBodyPart.HEAD:
      raise ValueError(
          f'pca_gnm body_part must be {gnm_shape_specs.GNMBodyPart.HEAD}, got'
          f' {pca_gnm.body_part}.'
      )
    if openxr_gnm.body_part != gnm_shape_specs.GNMBodyPart.HEAD:
      raise ValueError(
          f'openxr_gnm body_part must be {gnm_shape_specs.GNMBodyPart.HEAD},'
          f' got {openxr_gnm.body_part}.'
      )
    if pca_gnm.version != openxr_gnm.version:
      raise ValueError(
          'pca_gnm and openxr_gnm must have the same version, got'
          f' {pca_gnm.version} and {openxr_gnm.version}.'
      )

    pca_basis = expression_basis_conversion.get_masked_expression_basis(pca_gnm)
    openxr_basis = expression_basis_conversion.get_masked_expression_basis(
        openxr_gnm
    )

    # Precompute the conversion matrix as C-contiguous float32.
    self._openxr2pca = np.ascontiguousarray(
        expression_basis_conversion.conversion_matrix(
            openxr_basis, pca_basis, lambda_
        ).T,
        dtype=np.float32,
    )

  def __call__(self, params: np.ndarray) -> np.ndarray:
    """Converts OpenXR GNM expression parameters to the PCA expression basis.

    Args:
      params: O-dimensional OpenXR expression parameters, shape (..., O).

    Returns:
      P-dimensional PCA expression parameters, shape (..., P).
    """
    return params @ self._openxr2pca
