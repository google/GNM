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

"""Base class for high-level inference models bound to a serving signature."""

import abc
from collections.abc import Callable, Mapping
import dataclasses
import functools
from typing import Generic, Self, TypeVar

from etils import epath
from gnm.prediction.predictors.backends import base as backends_base
from gnm.prediction.predictors.metadata import inference_metadata
import jaxtyping as jt
import numpy as np
import typeguard

OutputT = TypeVar('OutputT')

_DEFAULT_IMAGE_KEY = 'image'


@dataclasses.dataclass(frozen=True, kw_only=True)
class InferenceModel(Generic[OutputT], abc.ABC):
  """Base class for high-level inference models bound to one signature.

  While `InferenceBackend` owns the heavy loaded model once per checkpoint and
  remains stateless regarding signature selection, each `InferenceModel` is
  frozen and bound to a single `signature` and its corresponding task `decoder`.
  `predict()` forwards `self.signature` to `self.backend` in a single place so
  subclasses (`LandmarkModel`, `GMRModel`) and callers never need to thread
  signature names through prediction calls.

  Use `with_signature()` to create a new `InferenceModel` bound to another
  signature while sharing the same loaded `backend`; the resulting instances can
  be used side-by-side or across threads without reloading the model or
  interfering with one another.

  Attributes:
    backend: Runtime-agnostic execution backend shared across model instances.
    metadata: Parsed `InferenceMetadata` configuration.
    signature: Active serving signature name bound to this model.
    available_signatures: Names of all signatures supported by this model.
    required_arguments: Required input tensor names for the bound signature.
    input_spec: Input tensor specifications keyed by argument name for
      signature.
    output_spec: Output tensor specifications keyed by output name for
      signature.
    batch_size: Static leading batch size for `image_key`, or `None` when
      dynamic.
    decoder: Task decoder callable built from the current signature.
    image_key: Input name of the image tensor in the current signature.
  """

  backend: backends_base.InferenceBackend
  metadata: inference_metadata.InferenceMetadata
  signature: str

  def __post_init__(self) -> None:
    _check_signature(self.metadata, self.signature)

    required = self._signature_group.required_arguments
    if self.image_key not in required:
      raise ValueError(
          f'image_key {self.image_key!r} is not a required argument of'
          f' signature {self.signature!r}: {list(required)}.'
      )
    # Builds the task decoder now so invalid task metadata fails here.
    _ = self.decoder

  @property
  def available_signatures(self) -> tuple[str, ...]:
    """Names of all signatures supported by this model."""
    return tuple(
        signature_group.signature_name
        for signature_group in self.metadata.signatures
    )

  @property
  def required_arguments(self) -> tuple[str, ...]:
    """Required input tensor names for the bound `signature`."""
    return self._signature_group.required_arguments

  @property
  def input_spec(self) -> Mapping[str, backends_base.ArraySpec]:
    """Input tensor specifications keyed by argument name for `signature`."""
    return self.backend.get_input_spec(signature=self.signature)

  @property
  def output_spec(self) -> Mapping[str, backends_base.ArraySpec]:
    """Output tensor specifications keyed by output name for `signature`."""
    return self.backend.get_output_spec(signature=self.signature)

  @property
  def batch_size(self) -> int | None:
    """Static leading batch size for `image_key`, or `None` when dynamic.

    Returns `None` if `image_key` is absent from `input_spec`, is a scalar
    (`shape == ()`), or has a dynamic leading dimension (`shape[0] is None`).
    """
    specs = self.input_spec
    if self.image_key in specs and specs[self.image_key].shape:
      return specs[self.image_key].shape[0]
    return None

  @property
  @abc.abstractmethod
  def decoder(self) -> Callable[[Mapping[str, np.ndarray]], OutputT]:
    """Task decoder built from the current signature.

    Read on every `predict` call; implement as `functools.cached_property`.
    """

  @property
  def image_key(self) -> str:
    """Input name of the image in the current signature.

    Defaults to `'image'`. Subclasses whose task metadata carries an
    `image_key` override this and fall back to `super().image_key` if unset.
    """
    return _DEFAULT_IMAGE_KEY

  @jt.jaxtyped(typechecker=typeguard.typechecked)
  def predict(
      self,
      images: jt.UInt8[np.ndarray, 'B H W 3'],
      **kwargs: object,
  ) -> OutputT:
    """Validates 4D UINT8 [B, H, W, 3] images and runs the bound signature.

    Args:
      images: Batch of RGB images as a 4D uint8 NumPy array of shape `(B, H, W,
        3)`.
      **kwargs: Additional named NumPy array inputs required by the bound
        signature (e.g., `queries` or `camera_to_image`).

    Returns:
      Decoded task prediction produced by `self.decoder`.

    Raises:
      jaxtyping.TypeCheckError: If `images` does not have shape `(B, H, W, 3)`
        and dtype `uint8`.
      ValueError: If `self.image_key` is duplicated in `**kwargs`, or if any
        required signature arguments are missing.
    """
    return self.decoder(self._run_raw_batch(images, kwargs))

  def with_signature(self, signature: str) -> Self:
    """Returns a model bound to `signature`, sharing the loaded backend.

    Args:
      signature: Target signature name.

    Returns:
      New model instance sharing `self.backend`.

    Raises:
      ValueError: If `signature` is not in `available_signatures`.
    """
    return dataclasses.replace(self, signature=signature)

  @classmethod
  def from_path_and_metadata(
      cls,
      checkpoint_path: epath.PathLike,
      *,
      backend_cls: type[backends_base.InferenceBackend],
      metadata: inference_metadata.InferenceMetadata,
      signature: str | None = None,
      accelerator: backends_base.Accelerator | str | None = None,
      backend_options: backends_base.BackendOptions | None = None,
  ) -> Self:
    """Constructs a model from a checkpoint path, backend class, and metadata.

    Args:
      checkpoint_path: Path to the exported model directory.
      backend_cls: InferenceBackend subclass to load `checkpoint_path`.
      metadata: Parsed `InferenceMetadata` configuration.
      signature: Optional signature override; defaults to
        `metadata.default_signature`.
      accelerator: Optional accelerator selection (`'cpu'`, `'gpu'`, or
        `Accelerator`); mutually exclusive with `backend_options`.
      backend_options: Optional backend-specific `BackendOptions`; mutually
        exclusive with `accelerator`.

    Returns:
      An initialized InferenceModel subclass instance.

    Raises:
      ValueError: If both `accelerator` and `backend_options` are provided, if
        `signature` is empty, if `signature` is `None` and
        `metadata.default_signature` is unset or empty, or if the resolved
        signature is not declared in `metadata.signatures`.
    """
    resolved_signature = _resolve_signature(metadata, signature)
    resolved_options = backends_base.resolve_backend_options(
        accelerator=accelerator, backend_options=backend_options
    )
    return cls(
        backend=backend_cls.from_path(
            checkpoint_path, options=resolved_options
        ),
        metadata=metadata,
        signature=resolved_signature,
    )

  @functools.cached_property
  def _signature_group(self) -> inference_metadata.SignatureGroup:
    """Returns the metadata SignatureGroup for the active signature."""
    return next(
        signature_group
        for signature_group in self.metadata.signatures
        if signature_group.signature_name == self.signature
    )

  def _prepare_inputs(
      self,
      images: jt.UInt8[np.ndarray, 'B H W 3'],
      kwargs: Mapping[str, object],
  ) -> dict[str, np.ndarray]:
    """Normalizes and fills model-specific extra inputs for one batch."""
    del images
    return {key: np.asarray(value) for key, value in kwargs.items()}

  @jt.jaxtyped(typechecker=typeguard.typechecked)
  def _run_raw_batch(
      self,
      images: jt.UInt8[np.ndarray, 'B H W 3'],
      kwargs: Mapping[str, object],
  ) -> dict[str, np.ndarray]:
    """Validates inputs, prepares defaults, and executes `self.backend`."""
    image_key = self.image_key
    if image_key in kwargs:
      raise ValueError(
          f'Input {image_key!r} is passed positionally via images and must not'
          ' be duplicated in **kwargs.'
      )
    prepared_kwargs = self._prepare_inputs(images, kwargs)
    required = set(self._signature_group.required_arguments) - {image_key}
    missing = required - prepared_kwargs.keys()
    if missing:
      raise ValueError(
          f'Missing required arguments {sorted(missing)} for signature'
          f' {self.signature!r}.'
      )
    return self.backend(
        {image_key: images, **prepared_kwargs},
        signature=self.signature,
    )


def _resolve_signature(
    metadata: inference_metadata.InferenceMetadata,
    signature: str | None,
) -> str:
  """Resolves and validates the target signature from `signature` or metadata.

  Args:
    metadata: Parsed `InferenceMetadata` configuration.
    signature: Explicit signature override, or `None` to use
      `metadata.default_signature`.

  Returns:
    Validated non-empty signature name present in `metadata.signatures`.

  Raises:
    ValueError: If `signature` is empty, if `signature` is `None` and
      `metadata.default_signature` is unset or empty, or if the resolved
      signature is not declared in `metadata.signatures`.
  """
  if signature is not None:
    if not signature:
      raise ValueError('signature must be non-empty when provided.')
    _check_signature(metadata, signature)
    return signature
  if not metadata.default_signature:
    raise ValueError(
        'No signature provided and metadata.default_signature is unset or'
        ' empty.'
    )
  _check_signature(metadata, metadata.default_signature)
  return metadata.default_signature


def _check_signature(
    metadata: inference_metadata.InferenceMetadata, signature: str
) -> None:
  """Raises ValueError if `signature` is not declared in `metadata`."""
  available = tuple(group.signature_name for group in metadata.signatures)
  if signature not in available:
    raise ValueError(
        f'Signature {signature!r} not found in metadata. Available'
        f' signatures: {available}.'
    )
