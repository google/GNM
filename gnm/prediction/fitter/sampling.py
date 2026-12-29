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

"""Frame, view, and person sampling strategies for GNM fitting."""

import abc
from collections.abc import Sequence
from typing import Self

from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import slicing
import jax.numpy as jnp
import jaxtyping as jt


@pytree.pytree_dataclass
class SampledIndices(pytree.PyTreeNode):
  """Container holding sampled person, frame, and view indices and masks.

  Attributes:
    persons: Sampled person indices as a 1D int32 JAX array, or None for all
      people.
    frames: Sampled frame indices as a 1D int32 JAX array, or None for all
      frames.
    views: Sampled view indices as a 1D int32 JAX array, or None for all views.
    mask: Optional boolean validity mask of shape (P, F, U) indicating
      non-padded samples.
    trainable_mask: Optional boolean mask of shape (P, F, U) indicating which
      sampled slices receive gradient updates.
  """

  persons: jt.Int[jt.Array, "P_sub"] | None = None
  frames: jt.Int[jt.Array, "F_sub"] | None = None
  views: jt.Int[jt.Array, "U_sub"] | None = None
  mask: jt.Bool[jt.Array, "P F U"] | None = None
  trainable_mask: jt.Bool[jt.Array, "P F U"] | None = None

  def to_slice_key(self) -> slicing.NormalizedSliceKey:
    """Converts `(persons, frames, views)` into a 3-tuple slice key."""
    return (
        slice(None) if self.persons is None else self.persons,
        slice(None) if self.frames is None else self.frames,
        slice(None) if self.views is None else self.views,
    )

  @classmethod
  def create(
      cls,
      *,
      frames: Sequence[int] | jt.Int[jt.ArrayLike, "F_sub"] | None = None,
      views: Sequence[int] | jt.Int[jt.ArrayLike, "U_sub"] | None = None,
      persons: Sequence[int] | jt.Int[jt.ArrayLike, "P_sub"] | None = None,
      mask: jt.Bool[jt.ArrayLike, "P F U"] | None = None,
      trainable_mask: jt.Bool[jt.ArrayLike, "P F U"] | None = None,
  ) -> Self:
    """Creates SampledIndices with canonicalized 1D int32 index arrays."""
    return cls(
        frames=_to_index_array(frames),
        views=_to_index_array(views),
        persons=_to_index_array(persons),
        mask=None if mask is None else jnp.asarray(mask, dtype=jnp.bool_),
        trainable_mask=(
            None
            if trainable_mask is None
            else jnp.asarray(trainable_mask, dtype=jnp.bool_)
        ),
    )


@pytree.pytree_dataclass
class Sampler(pytree.PyTreeNode, abc.ABC):
  """Abstract base class for (P, F, U) index sampling strategies."""

  @abc.abstractmethod
  def setup(
      self,
      num_frames: int,
      num_views: int = 1,
      num_people: int = 1,
  ) -> Self:
    """Returns a configured sampler for a sequence of given dimensions."""

  @abc.abstractmethod
  def __call__(self, step: int) -> SampledIndices:
    """Returns sampled indices for the given zero-based optimization step."""

  def resolve_num_steps(self, num_steps: int) -> int:
    """Returns total stage optimization steps for `num_steps`."""
    return num_steps

  def should_reset_optimizer(self, step: int) -> bool:
    """Returns whether optimizer state should be reinitialized before `step`."""
    del step
    return False

  def is_convergence_step(self, step: int) -> bool:
    """Returns whether convergence criteria should be evaluated at `step`."""
    del step
    return True

  def next_step_on_convergence(self, step: int, num_steps: int) -> int | None:
    """Returns the next step index to jump to on convergence, or None."""
    del step, num_steps
    return None


@pytree.pytree_dataclass
class IdentitySampler(Sampler):
  """Sampler that selects all people, frames, and views on every step."""

  def setup(
      self,
      num_frames: int,
      num_views: int = 1,
      num_people: int = 1,
  ) -> Self:
    """Returns `self` unchanged."""
    del num_frames, num_views, num_people
    return self

  def __call__(self, step: int) -> SampledIndices:
    """Returns empty `SampledIndices` selecting all people, frames, views."""
    del step
    return SampledIndices.create()


@pytree.pytree_dataclass
class UniformFrameSampler(Sampler):
  """Subsamples up to `max_frames` equidistant unique frames across a sequence.

  Attributes:
    max_frames: Maximum number of equidistant frames to sample.
    frames: Precomputed 1D int32 JAX array of sampled frame indices populated by
      `setup()`.
  """

  max_frames: int = pytree.field(pytree_node=False)
  frames: jt.Int[jt.Array, "F_sub"] | None = pytree.field(
      default=None, pytree_node=True
  )

  def __post_init__(self) -> None:
    """Validates that `max_frames > 0`.

    Raises:
      ValueError: If `max_frames <= 0`.
    """
    if self.max_frames <= 0:
      raise ValueError(f"max_frames must be positive, got {self.max_frames}.")

  def setup(
      self,
      num_frames: int,
      num_views: int = 1,
      num_people: int = 1,
  ) -> Self:
    """Precomputes equidistant unique frame indices for `num_frames`.

    Args:
      num_frames: Total number of frames `F` in the problem.
      num_views: Total number of camera views `U`.
      num_people: Total number of tracked people `P`.

    Returns:
      Configured `UniformFrameSampler` with `frames` populated.

    Raises:
      ValueError: If `num_frames < 1`.
    """
    del num_views, num_people
    if num_frames < 1:
      raise ValueError(f"num_frames must be >= 1, got {num_frames}.")
    raw_indices = jnp.linspace(
        0, num_frames - 1, self.max_frames, dtype=jnp.int32
    )
    unique_indices = jnp.unique(raw_indices)
    return self.replace(frames=unique_indices)

  def __call__(self, step: int) -> SampledIndices:
    """Returns the precomputed equidistant frame indices.

    Args:
      step: Zero-based stage optimization step index.

    Returns:
      A `SampledIndices` instance with `frames=self.frames`.

    Raises:
      ValueError: If `setup()` has not been called.
    """
    del step
    if self.frames is None:
      raise ValueError("Sampler not setup. Call setup() first.")
    return SampledIndices.create(frames=self.frames)


@pytree.pytree_dataclass
class ChunkSampler(Sampler):
  """Samples contiguous fixed-length chunks of frames, optionally with overlap.

  Attributes:
    chunk_size: Number of frames per sampled chunk window.
    overlap: Number of overlapping frames between consecutive chunks.
    steps_per_chunk: Number of consecutive optimization steps executed per chunk
      before advancing to the next chunk.
    freeze_overlap: Whether to freeze leading `overlap` frames on chunks `k > 0`
      via `SampledIndices.trainable_mask`.
    chunks: Precomputed tuple of 1D int32 frame index arrays populated by
      `setup()`.
    masks: Precomputed tuple of boolean validity masks of shape `(1, chunk_size,
      1)` populated by `setup()`.
    trainable_masks: Precomputed tuple of boolean trainable masks of shape `(1,
      chunk_size, 1)` populated by `setup()` when `freeze_overlap=True`.
  """

  chunk_size: int = pytree.field(pytree_node=False)
  overlap: int = pytree.field(default=0, pytree_node=False)
  steps_per_chunk: int = pytree.field(default=1, pytree_node=False)
  freeze_overlap: bool = pytree.field(default=False, pytree_node=False)
  chunks: tuple[jt.Int[jt.Array, "F_sub"], ...] = pytree.field(
      default=(), pytree_node=True
  )
  masks: tuple[jt.Bool[jt.Array, "P F U"], ...] = pytree.field(default=())
  trainable_masks: tuple[jt.Bool[jt.Array, "P F U"], ...] = pytree.field(
      default=()
  )

  def __post_init__(self) -> None:
    """Validates `chunk_size`, `overlap`, and `steps_per_chunk`.

    Raises:
      ValueError: If `chunk_size <= 0`, `overlap < 0`,
        `overlap >= chunk_size`, or `steps_per_chunk <= 0`.
    """
    if self.chunk_size <= 0:
      raise ValueError(f"chunk_size must be positive, got {self.chunk_size}.")
    if self.overlap < 0 or self.overlap >= self.chunk_size:
      raise ValueError(
          "overlap must satisfy 0 <= overlap < chunk_size, got"
          f" overlap={self.overlap} and chunk_size={self.chunk_size}."
      )
    if self.steps_per_chunk <= 0:
      raise ValueError(
          f"steps_per_chunk must be positive, got {self.steps_per_chunk}."
      )

  def setup(
      self,
      num_frames: int,
      num_views: int = 1,
      num_people: int = 1,
  ) -> Self:
    """Precomputes frame index chunks and validity/trainable masks.

    Args:
      num_frames: Total number of frames `F` in the problem.
      num_views: Total number of camera views `U`.
      num_people: Total number of tracked people `P`.

    Returns:
      Configured `ChunkSampler` with `chunks`, `masks`, and `trainable_masks`
      populated.

    Raises:
      ValueError: If `num_frames < 1`.
    """
    del num_views, num_people
    if num_frames < 1:
      raise ValueError(f"num_frames must be >= 1, got {num_frames}.")
    stride = self.chunk_size - self.overlap
    chunks: list[jt.Int[jt.Array, "F_sub"]] = []
    masks: list[jt.Bool[jt.Array, "P F U"]] = []
    trainable_masks: list[jt.Bool[jt.Array, "P F U"]] = []

    for start in range(0, max(num_frames - self.overlap, 1), stride):
      end = start + self.chunk_size
      if end >= num_frames and num_frames >= self.chunk_size:
        chunk_start = max(0, num_frames - self.chunk_size)
        clamped_indices = jnp.arange(
            chunk_start, chunk_start + self.chunk_size, dtype=jnp.int32
        )
        chunks.append(clamped_indices)
        valid_1d = jnp.ones((self.chunk_size,), dtype=jnp.bool_)
        masks.append(valid_1d[jnp.newaxis, :, jnp.newaxis])
        if self.freeze_overlap:
          # The tail chunk is shifted back to end at the last frame, so it can
          # share frames with the previous chunk even when `overlap == 0`.
          # Freeze every frame the previous chunk already covered.
          if start == 0:
            trainable_1d = valid_1d
          else:
            trainable_1d = valid_1d & (clamped_indices >= start + self.overlap)
          trainable_masks.append(trainable_1d[jnp.newaxis, :, jnp.newaxis])
        break

      if num_frames < self.chunk_size:
        chunk_start = 0
        raw_indices = jnp.arange(self.chunk_size, dtype=jnp.int32)
        clamped_indices = jnp.minimum(raw_indices, num_frames - 1)
        chunks.append(clamped_indices)
        valid_1d = jnp.arange(self.chunk_size) < num_frames
        masks.append(valid_1d[jnp.newaxis, :, jnp.newaxis])
        if self.freeze_overlap:
          trainable_1d = valid_1d
          trainable_masks.append(trainable_1d[jnp.newaxis, :, jnp.newaxis])
        break

      raw_indices = jnp.arange(start, end, dtype=jnp.int32)
      clamped_indices = jnp.minimum(raw_indices, num_frames - 1)
      chunks.append(clamped_indices)

      num_valid_frames = min(end, num_frames) - start
      valid_1d = jnp.arange(self.chunk_size) < num_valid_frames
      masks.append(valid_1d[jnp.newaxis, :, jnp.newaxis])

      if self.freeze_overlap:
        if start == 0 or self.overlap == 0:
          trainable_1d = valid_1d
        else:
          trainable_1d = valid_1d & (clamped_indices >= start + self.overlap)
        trainable_masks.append(trainable_1d[jnp.newaxis, :, jnp.newaxis])

    return self.replace(
        chunks=tuple(chunks),
        masks=tuple(masks),
        trainable_masks=tuple(trainable_masks),
    )

  def resolve_num_steps(self, num_steps: int) -> int:
    """Returns total stage optimization steps across all chunks.

    Args:
      num_steps: Nominal `num_steps` from `StageConfig`.

    Returns:
      Total optimization steps to execute for the stage.

    Raises:
      ValueError: If `setup()` has not been called.
    """
    if not self.chunks:
      raise ValueError("Sampler not setup. Call setup() first.")
    if self.steps_per_chunk > 1:
      return len(self.chunks) * self.steps_per_chunk
    return len(self.chunks) * num_steps

  def should_reset_optimizer(self, step: int) -> bool:
    """Returns True when transitioning to a new chunk in sequential mode."""
    return (
        self.steps_per_chunk > 1
        and step > 0
        and (step % self.steps_per_chunk == 0)
    )

  def is_convergence_step(self, step: int) -> bool:
    """Returns whether convergence criteria should be evaluated at `step`.

    Args:
      step: Zero-based stage optimization step index.

    Raises:
      ValueError: If `setup()` has not been called.
    """
    if not self.chunks:
      raise ValueError("Sampler not setup. Call setup() first.")
    if self.steps_per_chunk == 1:
      return step >= len(self.chunks) - 1 and (step + 1) % len(self.chunks) == 0
    return (step % self.steps_per_chunk) > 0

  def next_step_on_convergence(self, step: int, num_steps: int) -> int | None:
    """Returns the start step of the next chunk on convergence, or None."""
    if self.steps_per_chunk > 1:
      next_chunk_step = (
          (step // self.steps_per_chunk) + 1
      ) * self.steps_per_chunk
      if next_chunk_step < num_steps:
        return next_chunk_step
    return None

  def __call__(self, step: int) -> SampledIndices:
    """Returns the frame indices and masks for the active chunk at `step`.

    Args:
      step: Zero-based stage optimization step index.

    Returns:
      A `SampledIndices` instance for the active chunk at `step`.

    Raises:
      ValueError: If `setup()` has not been called.
    """
    if not self.chunks:
      raise ValueError("Sampler not setup. Call setup() first.")
    chunk_index = (step // self.steps_per_chunk) % len(self.chunks)
    trainable_mask = (
        self.trainable_masks[chunk_index] if self.trainable_masks else None
    )
    return SampledIndices.create(
        frames=self.chunks[chunk_index],
        mask=self.masks[chunk_index],
        trainable_mask=trainable_mask,
    )


def _to_index_array(
    indices: Sequence[int] | jt.Int[jt.ArrayLike, "N"] | None,
) -> jt.Int[jt.Array, "N"] | None:
  """Converts a sequence or array of indices into a 1D int32 JAX array."""
  if indices is None:
    return None
  return jnp.asarray(indices, dtype=jnp.int32).reshape(-1)
