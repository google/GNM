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

"""TFLite-backed GNM PCA-to-OpenXR expression mapper."""

import threading
from typing import Self

from etils import epath
from gnm import gnm_specs
from gnm.shape import gnm_shape_specs
from gnm.shape.conversion.openxr.pca_to_openxr import expression_mapper_metadata
from gnm.shape.conversion.openxr.pca_to_openxr import model_loader
import numpy as np
import numpy.typing as npt
import tensorflow as tf


def _create_interpreter(
    model_content: bytes,
    *,
    num_threads: int,
) -> tf.lite.Interpreter:
  """Validates FlatBuffer bytes and constructs a `tf.lite.Interpreter`."""
  if num_threads < 1:
    raise ValueError(
        f'num_threads must be an integer >= 1, got {num_threads!r}.'
    )
  if not model_content:
    raise ValueError('model_content must be non-empty TFLite FlatBuffer bytes.')
  return tf.lite.Interpreter(
      model_content=model_content,
      num_threads=num_threads,
  )


def _validate_and_allocate_interpreter(
    interpreter: tf.lite.Interpreter,
) -> tuple[int, int, int, int, int, bool]:
  """Allocates tensors and validates a single-input, single-output mapper.

  Args:
    interpreter: TFLite interpreter to allocate and inspect.

  Returns:
    Tuple `(input_index, output_index, allocated_batch_size, input_dimension,
    output_dimension, supports_dynamic_batch)`.

  Raises:
    ValueError: If tensor counts, ranks, batch signature, dimensions, or
      `float32` dtypes do not match the OpenXR mapper specification.
  """
  interpreter.allocate_tensors()
  input_details = interpreter.get_input_details()
  output_details = interpreter.get_output_details()
  if len(input_details) != 1 or len(output_details) != 1:
    raise ValueError(
        'Expected TFLite mapper with exactly 1 input and 1 output tensor,'
        f' got {len(input_details)} inputs and {len(output_details)} outputs.'
    )

  input_shape = tuple(int(dimension) for dimension in input_details[0]['shape'])
  input_signature = tuple(
      int(dimension)
      for dimension in input_details[0].get('shape_signature', input_shape)
  )
  output_shape = tuple(
      int(dimension) for dimension in output_details[0]['shape']
  )
  if len(input_shape) != 2 or input_shape[1] <= 0:
    raise ValueError(
        'Expected 2D TFLite input tensor of shape [batch, input_dimension],'
        f' got {input_shape}.'
    )
  if len(input_signature) != 2 or input_signature[0] not in (-1, 1):
    raise ValueError(
        'Expected TFLite input batch signature -1 (dynamic) or 1 (static), got'
        f' shape_signature={input_signature}.'
    )
  if len(output_shape) != 2 or output_shape[1] <= 0:
    raise ValueError(
        'Expected 2D TFLite output tensor of shape [batch, output_dimension],'
        f' got {output_shape}.'
    )
  if input_details[0]['dtype'] != np.float32:
    raise ValueError(
        'Expected float32 TFLite input tensor, got'
        f" {input_details[0]['dtype']}."
    )
  if output_details[0]['dtype'] != np.float32:
    raise ValueError(
        'Expected float32 TFLite output tensor, got'
        f" {output_details[0]['dtype']}."
    )

  return (
      int(input_details[0]['index']),
      int(output_details[0]['index']),
      input_shape[0],
      input_shape[1],
      output_shape[1],
      input_signature[0] == -1,
  )


class ExpressionMapper:
  """Maps full GNM PCA expression coefficients to OpenXR blendshapes.

  `ExpressionMapper` performs pure TFLite inference from full GNM PCA
  expression parameters to OpenXR blendshape parameters
  (`output_dimension`). Any basis truncation required by the learned
  mapper is performed internally inside the TFLite graph.
  """

  def __init__(
      self,
      interpreter: tf.lite.Interpreter,
      *,
      gnm_version: gnm_specs.GNMMajorVersion,
      metadata: (
          expression_mapper_metadata.ExpressionMapperMetadata | None
      ) = None,
  ):
    """Initializes the instance.

    Args:
      interpreter: Configured `tf.lite.Interpreter` for a GNM expression to
        OpenXR FlatBuffer model.
      gnm_version: Target `gnm_specs.GNMMajorVersion` expected by the model.
      metadata: Optional validated companion `ExpressionMapperMetadata`. When
        provided, it is validated against `gnm_version` and the interpreter
        input/output dimensions.

    Raises:
      ValueError: If `interpreter` tensor specs are invalid or `metadata` is
        incompatible with `gnm_version` or the model tensor dimensions.
    """
    (
        self._input_index,
        self._output_index,
        self._allocated_batch_size,
        self._input_dimension,
        self._output_dimension,
        self._supports_dynamic_batch,
    ) = _validate_and_allocate_interpreter(interpreter)
    if metadata is not None:
      metadata.validate_against(
          gnm_version=gnm_version,
          input_dimension=self._input_dimension,
          output_dimension=self._output_dimension,
      )
    self._interpreter = interpreter
    self._gnm_version = gnm_version
    self._metadata = metadata
    self._lock = threading.Lock()

  @classmethod
  def from_remote(
      cls,
      version: gnm_specs.GNMMajorVersion,
      source: gnm_shape_specs.GNMRemoteSource = (
          gnm_shape_specs.GNMRemoteSource.HTTP
      ),
      *,
      num_threads: int = 1,
      cache_dir: epath.PathLike | None = None,
      force_download: bool = False,
  ) -> Self:
    """Loads the `ExpressionMapper` for `version` from a remote repository.

    Args:
      version: Target `gnm_specs.GNMMajorVersion`.
      source: Remote artifact source (`HTTP`, `HUGGING_FACE`, or `KAGGLE`).
      num_threads: Number of CPU threads for the TFLite interpreter.
      cache_dir: Optional local cache directory override.
      force_download: Whether to re-download even if cached files already exist.

    Returns:
      Configured `ExpressionMapper` loaded with validated companion metadata.

    Raises:
      ImportError: If `source` is `KAGGLE` and `kagglehub` is not installed.
      ValueError: If `version` has no configured mapper release, `source` is
        unsupported, `num_threads < 1`, or the loaded model or metadata is
        invalid.
      FileNotFoundError: If downloading the mapper artifacts fails or companion
        `metadata.json` is missing.
    """
    mapper_dir = model_loader.resolve_openxr_mapper_dir_from_remote(
        version,
        source=source,
        cache_dir=cache_dir,
        force_download=force_download,
    )
    return cls.from_path(
        mapper_dir,
        gnm_version=version,
        num_threads=num_threads,
    )

  @classmethod
  def from_path(
      cls,
      path: epath.PathLike,
      *,
      gnm_version: gnm_specs.GNMMajorVersion,
      num_threads: int = 1,
  ) -> Self:
    """Loads a mapper from a `.tflite` file or directory containing one.

    A companion `metadata.json` file alongside the `.tflite` file is required
    and validated against `gnm_version` and the model tensor dimensions.

    Args:
      path: Path to a `.tflite` FlatBuffer file, or a directory containing
        exactly one `*.tflite` file alongside a companion `metadata.json`.
      gnm_version: Target `gnm_specs.GNMMajorVersion` expected by the model.
      num_threads: Number of CPU threads for the TFLite interpreter.

    Returns:
      Configured `ExpressionMapper` instance.

    Raises:
      FileNotFoundError: If `path` does not exist or companion `metadata.json`
        is missing.
      ValueError: If `path` is a directory that does not contain exactly one
        `*.tflite` file, if companion `metadata.json` is invalid or incompatible
        with the model, or if `gnm_version`, `num_threads`, or tensor specs are
        invalid.
    """
    resolved_path = model_loader.resolve_local_path(path)
    if not resolved_path.exists():
      raise FileNotFoundError(
          f'Expression mapper path does not exist: {resolved_path}'
      )
    if resolved_path.is_dir():
      candidates = sorted(resolved_path.glob('*.tflite'))
      if len(candidates) != 1:
        candidate_names = [candidate.name for candidate in candidates]
        raise ValueError(
            f'Expected exactly one .tflite file in {resolved_path}, '
            f'found {len(candidates)}: {candidate_names}.'
        )
      resolved_path = candidates[0]

    metadata_path = (
        resolved_path.parent / expression_mapper_metadata.METADATA_FILENAME
    )
    if not metadata_path.is_file():
      raise FileNotFoundError(
          f'Required expression mapper metadata file not found: {metadata_path}'
      )
    metadata = (
        expression_mapper_metadata.ExpressionMapperMetadata.from_json_file(
            metadata_path
        )
    )

    return cls.from_tflite_bytes(
        resolved_path.read_bytes(),
        gnm_version=gnm_version,
        num_threads=num_threads,
        metadata=metadata,
    )

  @classmethod
  def from_tflite_bytes(
      cls,
      model_content: bytes,
      *,
      gnm_version: gnm_specs.GNMMajorVersion,
      num_threads: int = 1,
      metadata: (
          expression_mapper_metadata.ExpressionMapperMetadata | None
      ) = None,
  ) -> Self:
    """Creates a mapper directly from `.tflite` FlatBuffer bytes.

    Args:
      model_content: Serialized `.tflite` FlatBuffer bytes.
      gnm_version: Target `gnm_specs.GNMMajorVersion` expected by the model.
      num_threads: Number of CPU threads for the TFLite interpreter.
      metadata: Optional validated companion `ExpressionMapperMetadata`. When
        provided, it is validated against `gnm_version` and the model tensor
        dimensions.

    Returns:
      Configured `ExpressionMapper` instance.

    Raises:
      ValueError: If `model_content` is empty, `num_threads < 1`, or version,
        metadata, or tensor specs are invalid.
    """
    interpreter = _create_interpreter(
        model_content,
        num_threads=num_threads,
    )
    return cls(interpreter, gnm_version=gnm_version, metadata=metadata)

  @property
  def gnm_version(self) -> gnm_specs.GNMMajorVersion:
    """Target GNM major version configured for this mapper."""
    return self._gnm_version

  @property
  def metadata(
      self,
  ) -> expression_mapper_metadata.ExpressionMapperMetadata | None:
    """Validated companion metadata loaded with the model, or `None`."""
    return self._metadata

  @property
  def input_dimension(self) -> int:
    """Full GNM PCA expression dimension expected by the TFLite model."""
    return self._input_dimension

  @property
  def output_dimension(self) -> int:
    """Output OpenXR blendshape dimension reported by the TFLite model."""
    return self._output_dimension

  def __call__(
      self,
      expression: npt.ArrayLike,
  ) -> npt.NDArray[np.float32]:
    """Maps full GNM PCA expression parameters to OpenXR parameters.

    Args:
      expression: Floating-point array of shape `(*batch_shape,
        input_dimension)` matching the full GNM PCA expression basis for
        `gnm_version`.

    Returns:
      `float32` NumPy array of shape `(*batch_shape, output_dimension)`.

    Raises:
      ValueError: If `expression` is scalar or its trailing dimension does not
        equal `input_dimension`.
    """
    expression_array = np.asarray(expression, dtype=np.float32)
    if expression_array.ndim < 1:
      raise ValueError(
          'expression must have at least 1 dimension, got shape'
          f' {expression_array.shape}.'
      )
    trailing_dimension = expression_array.shape[-1]
    if trailing_dimension != self._input_dimension:
      raise ValueError(
          'Expected GNM expression input with trailing dimension'
          f' {self._input_dimension}, got {trailing_dimension}.'
      )

    batch_shape = expression_array.shape[:-1]
    flat_inputs = np.ascontiguousarray(
        np.reshape(expression_array, (-1, self._input_dimension)),
        dtype=np.float32,
    )
    flat_outputs = self._invoke_batch(flat_inputs)
    return np.reshape(
        flat_outputs,
        (*batch_shape, self._output_dimension),
    )

  def _invoke_batch(
      self,
      flat_inputs: npt.NDArray[np.float32],
  ) -> npt.NDArray[np.float32]:
    """Runs thread-safe batched TFLite inference on `(N, input_dimension)`."""
    batch_size = flat_inputs.shape[0]
    if batch_size == 0:
      return np.empty(
          (0, self._output_dimension),
          dtype=np.float32,
      )

    with self._lock:
      if not self._supports_dynamic_batch and batch_size > 1:
        outputs = np.empty(
            (batch_size, self._output_dimension),
            dtype=np.float32,
        )
        for row_index in range(batch_size):
          self._interpreter.set_tensor(
              self._input_index,
              flat_inputs[row_index : row_index + 1],
          )
          self._interpreter.invoke()
          outputs[row_index] = self._interpreter.get_tensor(self._output_index)[
              0
          ]
        return outputs

      if self._allocated_batch_size != batch_size:
        self._allocated_batch_size = 0
        self._interpreter.resize_tensor_input(
            self._input_index,
            [batch_size, self._input_dimension],
        )
        self._interpreter.allocate_tensors()
        self._allocated_batch_size = batch_size
      self._interpreter.set_tensor(self._input_index, flat_inputs)
      self._interpreter.invoke()
      return self._interpreter.get_tensor(self._output_index)
