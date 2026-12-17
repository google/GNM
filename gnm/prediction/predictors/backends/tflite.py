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

"""LiteRT / TensorFlow Lite inference backend."""

from collections.abc import Mapping
import dataclasses
import logging
import threading
from typing import Any, Self

from etils import epath
from gnm.prediction.predictors.backends import base
import numpy as np

from ai_edge_litert import compiled_model as litert_compiled_model
from ai_edge_litert.tools import flatbuffer_utils


@dataclasses.dataclass(frozen=True, kw_only=True)
class TFLiteOptions(base.BackendOptions):
  """Execution options for `TFLiteBackend` (LiteRT `CompiledModel`).

  Attributes:
    accelerator: Target hardware accelerator (`'cpu'`, `'gpu'`, or
      `base.Accelerator`). Defaults to `base.Accelerator.CPU`.
    num_threads: Optional CPU thread count (`>= 1`).
    enforce_f32: Whether to enforce FP32 precision on GPU via LiteRT
      `GpuOptions(enforce_f32=...)`. Defaults to `True`.
  """

  num_threads: int | None = None
  enforce_f32: bool = True

  def __post_init__(self) -> None:
    """Validates `accelerator` and `num_threads`.

    Raises:
      ValueError: If `accelerator` is invalid, or if `num_threads` is a bool
        or less than 1.
    """
    super().__post_init__()
    if self.num_threads is not None and (
        isinstance(self.num_threads, bool) or self.num_threads < 1
    ):
      raise ValueError(f'num_threads must be >= 1, got {self.num_threads!r}.')


class TFLiteBackend(base.InferenceBackend):
  """Executes LiteRT / TensorFlow Lite model signatures via `CompiledModel`.

  Loads the `.tflite` FlatBuffer once and remains stateless across calls by
  taking `signature` per `__call__`, so a single backend instance can be shared
  across `InferenceModel` instances bound to different signatures while
  `InferenceModel` and `InferenceMetadata` define the signature and I/O specs.
  """

  def __init__(
      self,
      compiled_model: litert_compiled_model.CompiledModel,
      *,
      accelerator: litert_compiled_model.HardwareAccelerator | None = None,
      signature_shapes: (
          Mapping[
              str,
              tuple[
                  Mapping[str, tuple[int | None, ...]],
                  Mapping[str, tuple[int | None, ...]],
              ],
          ]
          | None
      ) = None,
  ):
    """Wraps a LiteRT `CompiledModel` instance."""
    self._compiled_model = compiled_model
    self._accelerator = accelerator
    self._lock = threading.Lock()
    self._closed = False
    self._signature_list = compiled_model.get_signature_list()
    # Snapshot initial input/output specs before any dynamic shape resizing so
    # `get_input_spec`, `get_output_spec`, and shape validation always preserve
    # the model's declared dynamic (-1) dimensions.
    self._input_specs: dict[str, dict[str, base.ArraySpec]] = {}
    self._output_specs: dict[str, dict[str, base.ArraySpec]] = {}
    for sig in self._signature_list:
      sig_in_shapes, sig_out_shapes = (
          signature_shapes.get(sig, ({}, {})) if signature_shapes else ({}, {})
      )
      self._input_specs[sig] = _details_to_array_specs(
          compiled_model.get_input_tensor_details(sig), sig_in_shapes
      )
      self._output_specs[sig] = _details_to_array_specs(
          compiled_model.get_output_tensor_details(sig), sig_out_shapes
      )
    # Per-signature cache of (input_shapes_key, input_buffers, output_buffers,
    # output_layouts) to avoid reallocating TensorBuffers on steady-state calls.
    self._buffer_cache: dict[
        str,
        tuple[
            tuple[tuple[str, tuple[int, ...]], ...],
            dict[str, Any],
            dict[str, Any],
            dict[str, tuple[tuple[int, ...], np.dtype[Any]]],
        ],
    ] = {}

  def __enter__(self) -> Self:
    return self

  def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
    self.close()

  def close(self) -> None:
    """Releases underlying LiteRT compiled model and tensor buffer resources."""
    with self._lock:
      if self._closed:
        return
      self._closed = True
      self._buffer_cache.clear()
      self._compiled_model.close()

  @classmethod
  def from_path(
      cls,
      path: epath.PathLike,
      *,
      options: base.BackendOptions | None = None,
  ) -> Self:
    """Loads the TFLite / LiteRT model from a `.tflite` file or directory.

    Args:
      path: Path to a `.tflite` FlatBuffer file, or a directory containing
        exactly one `*.tflite` file (such as a TFHub asset directory).
      options: Optional backend options (`BackendOptions` or `TFLiteOptions`).

    Returns:
      A `TFLiteBackend` ready to run every signature exported in `path`.

    Raises:
      TypeError: If `options` is neither `None`, base `BackendOptions`, nor
        `TFLiteOptions`.
      ValueError: If `path` is a directory and does not contain exactly one
        `*.tflite` file.
      RuntimeError: If a non-CPU accelerator is requested and the compiled
        model is not fully accelerated on non-CPU hardware.
    """
    resolved_options = _resolve_tflite_options(options)
    accelerator = base.resolve_accelerator(resolved_options.accelerator)

    resolved_path = epath.Path(path)
    if resolved_path.is_dir():
      candidates = sorted(resolved_path.glob('*.tflite'))
      if len(candidates) != 1:
        raise ValueError(
            f'Expected exactly one .tflite file in {resolved_path}, '
            f'found {len(candidates)}: {[p.name for p in candidates]}'
        )
      resolved_path = candidates[0]

    hw_accel = _ACCELERATOR_MAP[accelerator]
    cpu_options = None
    if resolved_options.num_threads is not None:
      cpu_options = litert_compiled_model.CpuOptions(
          num_threads=resolved_options.num_threads
      )
    gpu_options = None
    if accelerator is base.Accelerator.GPU:
      gpu_options = litert_compiled_model.GpuOptions(
          enforce_f32=resolved_options.enforce_f32
      )
    litert_options = litert_compiled_model.Options(
        hardware_accelerators=hw_accel,
        cpu_options=cpu_options,
        gpu_options=gpu_options,
    )

    model_bytes = resolved_path.read_bytes()
    compiled_model = litert_compiled_model.CompiledModel.from_buffer(
        model_bytes, options=litert_options
    )
    try:
      if hw_accel != litert_compiled_model.HardwareAccelerator.CPU and not (
          hw_accel & litert_compiled_model.HardwareAccelerator.CPU
      ):
        is_fully_accelerated = getattr(
            compiled_model, 'is_non_cpu_fully_accelerated', None
        )
        if is_fully_accelerated is None:
          logging.warning(
              'LiteRT CompiledModel does not expose'
              ' is_non_cpu_fully_accelerated(); skipping full-delegation'
              ' verification for %s on %s (requires ai-edge-litert >= 2.5.0).',
              resolved_path,
              hw_accel,
          )
        elif not is_fully_accelerated():
          get_metrics = getattr(compiled_model, 'get_delegation_metrics', None)
          metrics = get_metrics() if get_metrics is not None else 'unavailable'
          raise RuntimeError(
              f'LiteRT model {resolved_path} is not fully accelerated on'
              f' {hw_accel} (metrics={metrics}). Refusing to fall back to CPU.'
          )
      return cls(
          compiled_model,
          accelerator=hw_accel,
          signature_shapes=_extract_signature_shapes(model_bytes),
      )
    except Exception:
      compiled_model.close()
      raise

  def __call__(
      self, inputs: Mapping[str, np.ndarray], *, signature: str
  ) -> dict[str, np.ndarray]:
    """Runs the named TFLite signature with named NumPy inputs.

    Args:
      inputs: Mapping from signature input argument names to NumPy arrays.
      signature: Name of the TFLite signature to execute.

    Returns:
      Dictionary mapping output tensor names to NumPy arrays.

    Raises:
      RuntimeError: If invoked after `close()`.
      ValueError: If `signature` is not present in the TFLite model, if a
        dynamic-shape signature is invoked on GPU, if `inputs` has missing or
        unexpected keys, if an input array dtype does not match the signature's
        expected dtype, or if an input array shape violates the signature's
        static `shape_signature`.
    """
    self._validate_signature(signature)
    input_specs = self._input_specs[signature]
    output_specs = self._output_specs[signature]
    _validate_supported_tensor_dtypes(signature, input_specs)
    _validate_supported_tensor_dtypes(signature, output_specs)
    if _is_gpu_accelerator(self._accelerator) and (
        _has_dynamic_dims(input_specs) or _has_dynamic_dims(output_specs)
    ):
      raise ValueError(
          f'Signature {signature!r} has dynamic tensor dimensions, which are'
          ' not supported on GPU. Export a static-batch model (e.g., batch=N)'
          ' for GPU execution.'
      )
    if inputs.keys() != input_specs.keys():
      missing = sorted(input_specs.keys() - inputs.keys())
      unexpected = sorted(inputs.keys() - input_specs.keys())
      raise ValueError(
          f'Input keys mismatch for signature {signature!r}: '
          f'missing={missing}, unexpected={unexpected}.'
      )
    arrays: dict[str, np.ndarray] = {}
    for input_name, spec in input_specs.items():
      value = np.asarray(inputs[input_name])
      if value.dtype != spec.dtype:
        raise ValueError(
            f'Input {input_name!r} for signature {signature!r} has dtype '
            f'{value.dtype}, expected {spec.dtype}.'
        )
      shape_signature = tuple(
          -1 if dim is None else int(dim) for dim in spec.shape
      )
      if not _is_shape_compatible(value.shape, shape_signature):
        raise ValueError(
            f'Input {input_name!r} for signature {signature!r} has shape '
            f'{value.shape}, which is incompatible with TFLite '
            f'shape_signature {shape_signature}.'
        )
      arrays[input_name] = value

    batch_sizes = {
        arr.shape[0]
        for name, arr in arrays.items()
        if arr.ndim > 0
        and input_specs[name].shape
        and input_specs[name].shape[0] is None
    }
    if len(batch_sizes) > 1:
      for output_name, output_spec in output_specs.items():
        if output_spec.shape and output_spec.shape[0] is None:
          raise ValueError(
              f'Output {output_name!r} for signature {signature!r} has a'
              f' dynamic leading dimension ({output_spec.shape}), but dynamic'
              f' input batch sizes disagree ({sorted(batch_sizes)}).'
          )
    inferred_batch = next(iter(batch_sizes)) if len(batch_sizes) == 1 else None

    shapes_key = tuple(
        (name, arrays[name].shape) for name in sorted(arrays.keys())
    )
    with self._lock:
      if self._closed:
        raise RuntimeError('Cannot invoke TFLiteBackend after close().')
      cached = self._buffer_cache.get(signature)
      if cached is not None and cached[0] == shapes_key:
        _, input_buffers, output_buffers, output_layouts = cached
      else:
        self._buffer_cache.pop(signature, None)
        current_details = self._compiled_model.get_input_tensor_details(
            signature
        )
        for input_name, value in arrays.items():
          current_shape = tuple(
              int(dim) for dim in current_details[input_name]['shape']
          )
          if current_shape != value.shape:
            self._compiled_model.resize_input_tensor_by_name(
                signature, input_name, list(value.shape), strict=True
            )
        # Query output details before creating output buffers so LiteRT updates
        # output tensor allocations after any dynamic input resize.
        output_details = self._compiled_model.get_output_tensor_details(
            signature
        )
        output_names = self._signature_list[signature]['outputs']
        input_buffers = {
            name: self._compiled_model.create_input_buffer_by_name(
                signature, name
            )
            for name in arrays
        }
        output_buffers: dict[str, Any] = {}
        output_layouts: dict[str, tuple[tuple[int, ...], np.dtype[Any]]] = {}
        for name in output_names:
          runtime_shape = tuple(
              int(dim) for dim in output_details[name]['shape']
          )
          dtype = np.dtype(output_details[name]['dtype'])
          spec_shape = output_specs[name].shape
          # Data-dependent dynamic outputs (e.g., Fill/BroadcastTo using
          # Shape(input)[0]) keep their previous runtime dim until Invoke():
          # - When growing (`runtime_shape[0] < inferred_batch`), LiteRT's
          #   default CreateOutputBuffer is too small, so allocate host memory
          #   for `inferred_batch`.
          # - When shrinking (`runtime_shape[0] > inferred_batch`), pre-Invoke
          #   AllocateTensors() still requires a buffer of at least
          #   `runtime_shape[0]` elements, so keep CreateOutputBuffer and read
          #   the leading `inferred_batch` slice.
          if (
              inferred_batch is not None
              and spec_shape
              and spec_shape[0] is None
              and runtime_shape
              and runtime_shape[0] != inferred_batch
          ):
            output_shape = (inferred_batch, *runtime_shape[1:])
            if runtime_shape[0] < inferred_batch:
              output_buffers[name] = (
                  litert_compiled_model.TensorBuffer.create_from_host_memory(
                      np.zeros(output_shape, dtype=dtype)
                  )
              )
            else:
              output_buffers[name] = (
                  self._compiled_model.create_output_buffer_by_name(
                      signature, name
                  )
              )
            output_layouts[name] = (output_shape, dtype)
          else:
            output_buffers[name] = (
                self._compiled_model.create_output_buffer_by_name(
                    signature, name
                )
            )
            output_layouts[name] = (runtime_shape, dtype)
        self._buffer_cache[signature] = (
            shapes_key,
            input_buffers,
            output_buffers,
            output_layouts,
        )

      for input_name, value in arrays.items():
        input_buffers[input_name].write(value)
      self._compiled_model.run_by_name(signature, input_buffers, output_buffers)
      outputs: dict[str, np.ndarray] = {}
      for output_name, output_buffer in output_buffers.items():
        shape, dtype = output_layouts[output_name]
        num_elements = int(np.prod(shape)) if shape else 1
        outputs[output_name] = output_buffer.read(num_elements, dtype).reshape(
            shape
        )
      return outputs

  @property
  def signature_names(self) -> tuple[str, ...]:
    """Names of all signatures exported by the backend."""
    return tuple(sorted(self._signature_list.keys()))

  def get_input_spec(self, *, signature: str) -> Mapping[str, base.ArraySpec]:
    """Returns input `ArraySpec` entries keyed by argument name.

    Args:
      signature: Name of the signature to inspect.

    Returns:
      Mapping from signature input argument names to `ArraySpec` instances.

    Raises:
      ValueError: If `signature` is not exported by the loaded model.
    """
    self._validate_signature(signature)
    return dict(self._input_specs[signature])

  def get_output_spec(self, *, signature: str) -> Mapping[str, base.ArraySpec]:
    """Returns output `ArraySpec` entries keyed by output tensor name.

    Args:
      signature: Name of the signature to inspect.

    Returns:
      Mapping from signature output tensor names to `ArraySpec` instances.

    Raises:
      ValueError: If `signature` is not exported by the loaded model.
    """
    self._validate_signature(signature)
    return dict(self._output_specs[signature])

  def _validate_signature(self, signature: str) -> None:
    if signature not in self._signature_list:
      available = tuple(self._signature_list.keys())
      raise ValueError(
          f'Signature {signature!r} not found in TFLite model. '
          f'Available signatures: {available}'
      )


_ACCELERATOR_MAP: Mapping[
    base.Accelerator, litert_compiled_model.HardwareAccelerator
] = {
    base.Accelerator.CPU: litert_compiled_model.HardwareAccelerator.CPU,
    base.Accelerator.GPU: litert_compiled_model.HardwareAccelerator.GPU,
}


def _resolve_tflite_options(
    options: base.BackendOptions | None,
) -> TFLiteOptions:
  """Normalizes optional `BackendOptions` into `TFLiteOptions`."""
  if options is None:
    return TFLiteOptions()
  if isinstance(options, TFLiteOptions):
    return options
  # pylint: disable-next=unidiomatic-typecheck
  if type(options) is base.BackendOptions:
    return TFLiteOptions(accelerator=options.accelerator)
  raise TypeError(
      'TFLiteBackend expects BackendOptions or TFLiteOptions, '
      f'got {type(options).__name__}.'
  )


def _details_to_array_specs(
    details: Mapping[str, Mapping[str, Any]],
    shape_overrides: Mapping[str, tuple[int | None, ...]] | None = None,
) -> dict[str, base.ArraySpec]:
  """Converts LiteRT tensor detail mappings into `ArraySpec` entries."""
  result: dict[str, base.ArraySpec] = {}
  for name, detail in details.items():
    if shape_overrides and name in shape_overrides:
      shape = shape_overrides[name]
    else:
      raw_shape = detail.get('shape_signature', detail['shape'])
      shape = tuple(
          None if int(dimension) == -1 else int(dimension)
          for dimension in raw_shape
      )
    result[name] = base.ArraySpec(shape=shape, dtype=np.dtype(detail['dtype']))
  return result


def _is_gpu_accelerator(
    accelerator: litert_compiled_model.HardwareAccelerator | None,
) -> bool:
  """Returns whether `accelerator` includes the LiteRT GPU backend."""
  return accelerator is not None and bool(
      accelerator & litert_compiled_model.HardwareAccelerator.GPU
  )


def _has_dynamic_dims(specs: Mapping[str, base.ArraySpec]) -> bool:
  """Returns whether any tensor spec in `specs` has a dynamic (`None`) dim."""
  return any(None in spec.shape for spec in specs.values())


def _validate_supported_tensor_dtypes(
    signature: str,
    specs: Mapping[str, base.ArraySpec],
) -> None:
  """Raises ValueError if any tensor dtype is unsupported by TensorBuffer."""
  supported = getattr(
      litert_compiled_model.TensorBuffer, '_DTYPE_STRINGS', None
  )
  if supported is None:
    return
  for name, spec in specs.items():
    if spec.dtype not in supported:
      raise ValueError(
          f'Tensor {name!r} for signature {signature!r} has dtype'
          f' {spec.dtype}, which is not supported by LiteRT TensorBuffer.'
      )


def _extract_signature_shapes(
    model_bytes: bytes,
) -> dict[
    str,
    tuple[dict[str, tuple[int | None, ...]], dict[str, tuple[int | None, ...]]],
]:
  """Reads declared signature tensor shapes (preserving -1 as None) zero-copy.

  LiteRT's `CompiledModel.get_{input,output}_tensor_details` returns the
  allocated runtime layout (where dynamic `-1` dims default to `1`). Reading
  `SignatureDef` and `Tensor.shape_signature` via
  `flatbuffer_utils.Model.GetRootAs` preserves dynamic dimensions without
  unpacking weight buffers.

  Args:
    model_bytes: Raw `.tflite` FlatBuffer bytes.

  Returns:
    Mapping from signature key to `(input_shapes, output_shapes)` dictionaries.
  """
  if len(model_bytes) < 8:
    return {}
  model = flatbuffer_utils.Model.GetRootAs(model_bytes, 0)
  num_subgraphs = model.SubgraphsLength()
  result: dict[
      str,
      tuple[
          dict[str, tuple[int | None, ...]], dict[str, tuple[int | None, ...]]
      ],
  ] = {}

  def _decode_name(raw: bytes | str | None) -> str:
    if raw is None:
      return ''
    return raw.decode('utf-8') if isinstance(raw, bytes) else raw

  def _tensor_shape(tensor: Any) -> tuple[int | None, ...]:
    if tensor.ShapeSignatureLength() > 0:
      dims = [
          tensor.ShapeSignature(i) for i in range(tensor.ShapeSignatureLength())
      ]
    else:
      dims = [tensor.Shape(i) for i in range(tensor.ShapeLength())]
    return tuple(None if int(d) == -1 else int(d) for d in dims)

  for sig_idx in range(model.SignatureDefsLength()):
    sig_def = model.SignatureDefs(sig_idx)
    if sig_def is None:
      continue
    subgraph_idx = sig_def.SubgraphIndex()
    if not (0 <= subgraph_idx < num_subgraphs):
      continue
    subgraph = model.Subgraphs(subgraph_idx)
    if subgraph is None:
      continue
    num_tensors = subgraph.TensorsLength()

    def _read_io(
        length: int,
        getter: Any,
        sub: Any = subgraph,
        tensor_count: int = num_tensors,
    ) -> dict[str, tuple[int | None, ...]]:
      shapes: dict[str, tuple[int | None, ...]] = {}
      for i in range(length):
        tensor_map = getter(i)
        if tensor_map is None:
          continue
        t_idx = tensor_map.TensorIndex()
        if not (0 <= t_idx < tensor_count):
          continue
        tensor = sub.Tensors(t_idx)
        if tensor is None:
          continue
        shapes[_decode_name(tensor_map.Name())] = _tensor_shape(tensor)
      return shapes

    sig_key = _decode_name(sig_def.SignatureKey())
    result[sig_key] = (
        _read_io(sig_def.InputsLength(), sig_def.Inputs),
        _read_io(sig_def.OutputsLength(), sig_def.Outputs),
    )
  return result


def _is_shape_compatible(
    actual_shape: tuple[int, ...], shape_signature: tuple[int, ...]
) -> bool:
  """Checks if `actual_shape` matches `shape_signature` (-1 is dynamic)."""
  return len(actual_shape) == len(shape_signature) and all(
      expected == -1 or actual == expected
      for actual, expected in zip(actual_shape, shape_signature)
  )
