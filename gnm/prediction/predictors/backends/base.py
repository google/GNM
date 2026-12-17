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

"""Framework-agnostic inference backend interface."""

import abc
from collections.abc import Mapping
import dataclasses
import enum
from typing import Self

from etils import epath
import numpy as np


class Accelerator(enum.StrEnum):
  """Supported hardware accelerators for inference backends.

  Attributes:
    CPU: Host CPU execution.
    GPU: Hardware GPU execution.
  """

  CPU = 'cpu'
  GPU = 'gpu'


def resolve_accelerator(accelerator: Accelerator | str) -> Accelerator:
  """Normalizes an accelerator enum or string into an `Accelerator`.

  Args:
    accelerator: Target hardware accelerator as an `Accelerator` enum or string
      name (case-insensitive).

  Returns:
    The normalized `Accelerator` enum value.

  Raises:
    ValueError: If `accelerator` is not a supported `Accelerator` value.
  """
  normalized = accelerator.lower()
  try:
    return Accelerator(normalized)
  except ValueError as exc:
    valid = [member.value for member in Accelerator]
    raise ValueError(
        f'Unsupported accelerator {accelerator!r}. Expected one of: {valid}.'
    ) from exc


@dataclasses.dataclass(frozen=True, kw_only=True)
class BackendOptions:
  """Base execution options shared across `InferenceBackend` implementations.

  Attributes:
    accelerator: Target hardware accelerator (`'cpu'`, `'gpu'`, or
      `Accelerator`). Normalized to an `Accelerator` enum in `__post_init__`.
  """

  accelerator: Accelerator | str = Accelerator.CPU

  def __post_init__(self) -> None:
    """Normalizes and validates `accelerator`.

    Raises:
      ValueError: If `accelerator` is not a supported `Accelerator` value.
    """
    object.__setattr__(
        self, 'accelerator', resolve_accelerator(self.accelerator)
    )


def resolve_backend_options(
    *,
    accelerator: Accelerator | str | None = None,
    backend_options: BackendOptions | None = None,
) -> BackendOptions | None:
  """Resolves top-level `accelerator` shortcut and `backend_options`.

  Args:
    accelerator: Optional target hardware accelerator shortcut.
    backend_options: Optional backend-specific options instance.

  Returns:
    Resolved `BackendOptions` instance, or `None` if neither argument is set.

  Raises:
    ValueError: If both `accelerator` and `backend_options` are set, or if
      `accelerator` is not a supported `Accelerator` value.
  """
  if accelerator is not None and backend_options is not None:
    raise ValueError('Pass either accelerator or backend_options, not both.')
  if backend_options is not None:
    return backend_options
  if accelerator is not None:
    return BackendOptions(accelerator=resolve_accelerator(accelerator))
  return None


@dataclasses.dataclass(frozen=True, kw_only=True)
class ArraySpec:
  """Tensor specification for model inputs or outputs.

  Attributes:
    shape: Tensor dimensions, with `None` denoting a dynamic dimension and `()`
      denoting a scalar tensor.
    dtype: NumPy data type of the tensor elements.
  """

  shape: tuple[int | None, ...]
  dtype: np.dtype


class InferenceBackend(abc.ABC):
  """Framework-agnostic model execution: NumPy in, NumPy out.

  An `InferenceBackend` owns the loaded model weights for a given checkpoint
  path and holds no mutable signature-selection state. Instead, `signature` is
  passed per `__call__` invocation so that a single loaded backend instance can
  be shared safely across multiple `InferenceModel` instances (e.g., bound to
  different landmark signatures) and across concurrent threads (such as
  distributed worker pools) without reloading weights or risking cross-caller
  state mutation.
  """

  @classmethod
  @abc.abstractmethod
  def from_path(
      cls,
      path: epath.PathLike,
      *,
      options: BackendOptions | None = None,
  ) -> Self:
    """Loads the model stored in `path`.

    Args:
      path: Exported model path or directory holding the weights (for example, a
        TFLite checkpoint directory or SavedModel directory).
      options: Optional backend execution options.

    Returns:
      A backend ready to run every signature exported in `path`.
    """

  @abc.abstractmethod
  def __call__(
      self, inputs: Mapping[str, np.ndarray], *, signature: str
  ) -> dict[str, np.ndarray]:
    """Runs the named signature with named inputs.

    Args:
      inputs: Host NumPy arrays keyed by the signature's input names, batch axis
        first.
      signature: Name of the signature to execute.

    Returns:
      Host NumPy arrays keyed by the signature's output names, batch axis
      first.

    Raises:
      ValueError: If `signature` is not exported by the loaded model.
    """

  @property
  @abc.abstractmethod
  def signature_names(self) -> tuple[str, ...]:
    """Names of all signatures exported by the backend."""

  @abc.abstractmethod
  def get_input_spec(self, *, signature: str) -> Mapping[str, ArraySpec]:
    """Returns input `ArraySpec` entries keyed by argument name.

    Args:
      signature: Name of the signature to inspect.

    Returns:
      Mapping from signature input argument names to `ArraySpec` instances.

    Raises:
      ValueError: If `signature` is not exported by the loaded model.
    """

  @abc.abstractmethod
  def get_output_spec(self, *, signature: str) -> Mapping[str, ArraySpec]:
    """Returns output `ArraySpec` entries keyed by output tensor name.

    Args:
      signature: Name of the signature to inspect.

    Returns:
      Mapping from signature output tensor names to `ArraySpec` instances.

    Raises:
      ValueError: If `signature` is not exported by the loaded model.
    """
