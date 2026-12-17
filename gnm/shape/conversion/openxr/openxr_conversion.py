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

"""Unified symmetric entry point for GNM <-> OpenXR expression conversion."""

import threading
from typing import Self

from etils import epath
from gnm import gnm_specs
from gnm.shape import gnm_numpy
from gnm.shape import gnm_shape_specs
from gnm.shape import gnm_xnp
from gnm.shape.conversion.openxr.openxr_to_pca import openxr_to_pca_converter
from gnm.shape.conversion.openxr.pca_to_openxr import expression_mapper
from gnm.shape.conversion.openxr.pca_to_openxr import eye_look_converter
import numpy as np
import numpy.typing as npt


class OpenXRConversion:
  """Unified symmetric entry point for GNM <-> OpenXR expression conversion.

  Construct with `OpenXRConversion(version)` or
  `OpenXRConversion.from_remote(version)`. Accepts full GNM PCA expression
  arrays directly in `pca_to_openxr`, lazily
  loading `ExpressionMapper` on the first call across arbitrary leading batch
  dimensions. Any basis truncation required by the learned mapper is performed
  internally inside the TFLite graph.

  On the first `openxr_to_pca` call, computes the regularized least-squares
  `OpenXR -> PCA` conversion matrix from `pca_gnm` and `openxr_gnm`. Models
  that were not passed in are loaded with `GNM.from_remote` (`HEAD` and
  `OPENXR_HEAD`).
  """

  def __init__(
      self,
      version: gnm_specs.GNMMajorVersion,
      source: gnm_shape_specs.GNMRemoteSource = (
          gnm_shape_specs.GNMRemoteSource.HTTP
      ),
      *,
      pca_gnm: gnm_xnp.GNM | None = None,
      openxr_gnm: gnm_xnp.GNM | None = None,
      model_path: epath.PathLike | None = None,
      num_threads: int = 1,
      cache_dir: epath.PathLike | None = None,
      force_download: bool = False,
  ):
    """Initializes the instance without loading model weights into memory.

    Args:
      version: Target `gnm_specs.GNMMajorVersion`.
      source: Remote artifact source (`HTTP`, `HUGGING_FACE`, or `KAGGLE`) used
        when lazily loading remote mapper or GNM shape models.
      pca_gnm: Optional loaded PCA GNM model (for example, the `HEAD` variant)
        reused by `openxr_to_pca`. When `None`, `openxr_to_pca` loads the `HEAD`
        variant with `GNM.from_remote`.
      openxr_gnm: Optional loaded OpenXR GNM model (the `OPENXR_HEAD` variant)
        reused by `openxr_to_pca`. When `None`, `openxr_to_pca` loads it with
        `GNM.from_remote`.
      model_path: Optional custom `.tflite` file or directory override. When
        `None`, `pca_to_openxr` lazily loads the mapper for `version` via
        `ExpressionMapper.from_remote`.
      num_threads: Number of CPU threads for the lazily loaded TFLite
        interpreter.
      cache_dir: Optional local cache directory override for remote downloads.
      force_download: Whether to re-download cached remote artifacts.

    Raises:
      ValueError: If `num_threads` is less than 1.
    """
    if num_threads < 1:
      raise ValueError(
          f'num_threads must be an integer >= 1, got {num_threads!r}.'
      )

    self._gnm_version: gnm_specs.GNMMajorVersion = version
    self._source: gnm_shape_specs.GNMRemoteSource = source
    self._pca_gnm: gnm_xnp.GNM | None = pca_gnm
    self._openxr_gnm: gnm_xnp.GNM | None = openxr_gnm
    self._model_path: epath.Path | None = (
        epath.Path(model_path) if model_path is not None else None
    )
    self._num_threads: int = num_threads
    self._cache_dir: epath.PathLike | None = cache_dir
    self._force_download: bool = force_download
    self._mapper: expression_mapper.ExpressionMapper | None = None
    self._load_lock = threading.Lock()
    self._eye_converter: eye_look_converter.EyeLookConverter | None = None
    self._eye_converter_create_lock = threading.Lock()
    self._converter: openxr_to_pca_converter.OpenXRToPCAConverter | None = None
    self._converter_load_lock = threading.Lock()

  @classmethod
  def from_remote(
      cls,
      version: gnm_specs.GNMMajorVersion,
      source: gnm_shape_specs.GNMRemoteSource = (
          gnm_shape_specs.GNMRemoteSource.HTTP
      ),
      *,
      pca_gnm: gnm_xnp.GNM | None = None,
      openxr_gnm: gnm_xnp.GNM | None = None,
      model_path: epath.PathLike | None = None,
      num_threads: int = 1,
      cache_dir: epath.PathLike | None = None,
      force_download: bool = False,
  ) -> Self:
    """Constructs a converter backed by remote model loading for `version`.

    `pca_to_openxr` accepts full GNM PCA expression arrays matching `version`.

    Args:
      version: Target `gnm_specs.GNMMajorVersion`.
      source: Remote artifact source (`HTTP`, `HUGGING_FACE`, or `KAGGLE`).
      pca_gnm: Optional loaded PCA GNM model reused by `openxr_to_pca`.
      openxr_gnm: Optional loaded OpenXR GNM model reused by `openxr_to_pca`.
      model_path: Optional custom `.tflite` file or directory override. When
        `None`, `pca_to_openxr` lazily loads the mapper for `version` via
        `ExpressionMapper.from_remote`.
      num_threads: Number of CPU threads for the lazily loaded TFLite
        interpreter.
      cache_dir: Optional local cache directory override for remote downloads.
      force_download: Whether to re-download cached remote artifacts.

    Returns:
      Configured `OpenXRConversion` instance.

    Raises:
      ValueError: If `num_threads` is less than 1.
    """
    return cls(
        version=version,
        source=source,
        pca_gnm=pca_gnm,
        openxr_gnm=openxr_gnm,
        model_path=model_path,
        num_threads=num_threads,
        cache_dir=cache_dir,
        force_download=force_download,
    )

  @property
  def gnm_version(self) -> gnm_specs.GNMMajorVersion:
    """Target `GNMMajorVersion` configured for this converter."""
    return self._gnm_version

  @property
  def output_expression_names(self) -> tuple[str, ...] | None:
    """Ordered OpenXR expression names from mapper metadata, if available."""
    mapper = self._get_or_load_mapper()
    if mapper.metadata is None:
      return None
    return mapper.metadata.output_expression_names

  def pca_to_openxr(
      self,
      expression: npt.ArrayLike,
      *,
      left_eye_rotation: npt.ArrayLike | None = None,
      right_eye_rotation: npt.ArrayLike | None = None,
  ) -> npt.NDArray[np.float32]:
    """Converts full GNM PCA expression parameters to OpenXR parameters.

    The LiteRT mapper sets the `eyes_look_*` parameters to 0. Pass both eye
    rotations to fill them (and adjust `eyes_closed_*`) with a default
    `eye_look_converter.EyeLookConverter` after the LiteRT mapper. The eye
    parameters are looked up by name in the mapper's `metadata.json`
    `output_expression_names`.

    For a GNM model `gnm` and joint rotations `rotations` of shape
    `(*batch_shape, num_joints, 3)`, pass
    `rotations[..., gnm.joint_names.index('left_eye'), :]` and
    `rotations[..., gnm.joint_names.index('right_eye'), :]`.

    Args:
      expression: Floating-point expression array of shape `(*batch_shape, D)`
        matching the full GNM PCA expression basis for `gnm_version`.
      left_eye_rotation: Optional left eye joint rotation in axis-angle format
        (radians) of shape `(*batch_shape, 3)`. When `None`,
        `right_eye_rotation` must also be `None` and the eye look parameters are
        left as produced by the LiteRT mapper.
      right_eye_rotation: Optional right eye joint rotation in axis-angle format
        (radians) of shape `(*batch_shape, 3)`. When `None`, `left_eye_rotation`
        must also be `None`.

    Returns:
      `float32` NumPy array of OpenXR blendshape parameters of shape
      `(*batch_shape, output_dimension)`.

    Raises:
      FileNotFoundError: If no mapper model exists at load time.
      ValueError: If `expression` has an incompatible rank or trailing
        dimension, if `gnm_version` has no configured mapper release, if only
        one eye rotation is given, if an eye rotation does not have shape
        `(*batch_shape, 3)`, or if eye rotations are given but the mapper has no
        `metadata.json`.
    """
    if (left_eye_rotation is None) != (right_eye_rotation is None):
      raise ValueError(
          'left_eye_rotation and right_eye_rotation must be given together.'
      )
    expression_array = np.asarray(expression, dtype=np.float32)
    if expression_array.ndim < 1:
      raise ValueError(
          'expression must have at least 1 dimension, got shape'
          f' {expression_array.shape}.'
      )
    expected_rotation_shape = (*expression_array.shape[:-1], 3)
    for argument_name, rotation in (
        ('left_eye_rotation', left_eye_rotation),
        ('right_eye_rotation', right_eye_rotation),
    ):
      if rotation is not None and np.shape(rotation) != expected_rotation_shape:
        raise ValueError(
            f'{argument_name} must have shape {expected_rotation_shape} to'
            f' match expression, got shape {np.shape(rotation)}.'
        )

    mapper = self._get_or_load_mapper()
    if left_eye_rotation is None or right_eye_rotation is None:
      return mapper(expression_array)
    eye_converter = self._get_or_create_eye_converter()
    return eye_converter(
        mapper(expression_array), left_eye_rotation, right_eye_rotation
    )

  def openxr_to_pca(
      self,
      openxr_parameters: npt.ArrayLike,
  ) -> npt.NDArray[np.float32]:
    """Converts OpenXR expression parameters to GNM PCA expression parameters.

    Args:
      openxr_parameters: Floating-point array of shape `(*batch_shape,
        openxr_dimension)`.

    Returns:
      `float32` NumPy array of PCA expression parameters in the expression
      basis of `pca_gnm` (full `HEAD` by default), shape
      `(*batch_shape, pca_expression_dimension)`.

    Raises:
      FileNotFoundError: If a required GNM model cannot be found at load time.
      ValueError: If `openxr_parameters` has an incompatible rank or trailing
        dimension, or if `pca_gnm` and `openxr_gnm` are incompatible.
    """
    parameters = np.asarray(openxr_parameters, dtype=np.float32)
    if parameters.ndim < 1:
      raise ValueError(
          'openxr_parameters must have at least 1 dimension, got shape'
          f' {parameters.shape}.'
      )
    converter = self._get_or_load_converter()
    return np.asarray(converter(parameters), dtype=np.float32)

  def _get_or_load_mapper(self) -> expression_mapper.ExpressionMapper:
    """Thread-safely initializes and caches `ExpressionMapper`."""
    if self._mapper is not None:
      return self._mapper
    with self._load_lock:
      if self._mapper is None:
        if self._model_path is not None:
          self._mapper = expression_mapper.ExpressionMapper.from_path(
              self._model_path,
              gnm_version=self._gnm_version,
              num_threads=self._num_threads,
          )
        else:
          self._mapper = expression_mapper.ExpressionMapper.from_remote(
              self._gnm_version,
              source=self._source,
              num_threads=self._num_threads,
              cache_dir=self._cache_dir,
              force_download=self._force_download,
          )
      return self._mapper

  def _get_or_create_eye_converter(self) -> eye_look_converter.EyeLookConverter:
    """Thread-safely creates and caches `EyeLookConverter` for the mapper."""
    if self._eye_converter is not None:
      return self._eye_converter
    mapper = self._get_or_load_mapper()
    with self._eye_converter_create_lock:
      if self._eye_converter is None:
        if mapper.metadata is None:
          raise ValueError(
              'Eye rotations require an expression mapper loaded with'
              ' metadata.json to look up the OpenXR eye expression names.'
          )
        self._eye_converter = eye_look_converter.EyeLookConverter(
            mapper.metadata.output_expression_names
        )
      return self._eye_converter

  def _load_remote_gnm(
      self,
      variant: gnm_shape_specs.GNMShapeVariant,
  ) -> gnm_xnp.GNM:
    """Loads a remote GNM shape model variant using configured options."""
    return gnm_numpy.GNM.from_remote(
        version=self._gnm_version,
        variant=variant,
        source=self._source,
        cache_dir=self._cache_dir,
        force_download=self._force_download,
    )

  def _get_or_load_converter(
      self,
  ) -> openxr_to_pca_converter.OpenXRToPCAConverter:
    """Thread-safely builds `OpenXRToPCAConverter`, loading missing models."""
    if self._converter is not None:
      return self._converter
    with self._converter_load_lock:
      if self._converter is None:
        pca_gnm = self._pca_gnm
        if pca_gnm is None:
          pca_gnm = self._load_remote_gnm(gnm_shape_specs.GNMShapeVariant.HEAD)
        openxr_gnm = self._openxr_gnm
        if openxr_gnm is None:
          openxr_gnm = self._load_remote_gnm(
              gnm_shape_specs.GNMShapeVariant.OPENXR_HEAD
          )
        self._converter = openxr_to_pca_converter.OpenXRToPCAConverter(
            pca_gnm=pca_gnm,
            openxr_gnm=openxr_gnm,
        )
      return self._converter
