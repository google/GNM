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

"""I/O routines for NPZ archives."""

from collections.abc import Mapping
import io
import os
from typing import BinaryIO, TypeAlias

from etils import epath
import jaxtyping as jt
import numpy as np

NpzArrayMap: TypeAlias = Mapping[str, jt.Shaped[np.ndarray, '...']]
NpzDestination: TypeAlias = epath.PathLike | BinaryIO
NpzSource: TypeAlias = epath.PathLike | BinaryIO | bytes | NpzArrayMap


def save_npz(
    destination: NpzDestination,
    arrays: NpzArrayMap,
    *,
    compressed: bool = True,
) -> None:
  """Serializes `arrays` to an NPZ path or binary stream via memory buffer.

  Args:
    destination: Output path or writable binary stream.
    arrays: Mapping from array names to NumPy arrays without object dtype.
    compressed: Whether to write a compressed `.npz` archive.

  Raises:
    ValueError: If any array requires pickle serialization (`dtype=object`).
  """
  # NumPy versions before 2.2 treat `allow_pickle` as an archive entry rather
  # than a writer option. Validate explicitly so both writer APIs work there.
  for array in arrays.values():
    if np.asarray(array).dtype.hasobject:
      raise ValueError('Object arrays cannot be saved when allow_pickle=False')
  buffer = io.BytesIO()
  if compressed:
    np.savez_compressed(buffer, **arrays)
  else:
    np.savez(buffer, **arrays)
  if isinstance(destination, (str, os.PathLike)):
    epath.Path(destination).write_bytes(buffer.getvalue())
  else:
    destination.write(buffer.getvalue())


def load_npz(
    source: NpzSource,
) -> dict[str, jt.Shaped[np.ndarray, '...']]:
  """Loads NPZ arrays from a path, binary stream, raw bytes, or mapping.

  Args:
    source: Input `.npz` path, readable binary stream, raw `.npz` bytes, or
      in-memory array mapping.

  Returns:
    Dictionary mapping archive entry names to NumPy arrays.

  Raises:
    EOFError: If `source` is empty or truncated.
    FileNotFoundError: If `source` is a path that does not exist.
    OSError: If `source` is not a valid `.npz` or NumPy payload.
    ValueError: If `source` is a raw `.npy` array instead of an `.npz` archive,
      if an entry requires pickle deserialization (`allow_pickle=False`), or if
      any array in a mapping `source` has `dtype=object`.
  """
  if isinstance(source, Mapping):
    arrays: dict[str, jt.Shaped[np.ndarray, '...']] = {}
    for name, value in source.items():
      array = np.asarray(value)
      if array.dtype.hasobject:
        raise ValueError(
            f'Object arrays are not supported in NPZ mappings: {name!r}.'
        )
      arrays[name] = array
    return arrays
  if isinstance(source, bytes):
    buffer = io.BytesIO(source)
  elif isinstance(source, (str, os.PathLike)):
    resolved_path = epath.Path(source)
    if not resolved_path.is_file():
      raise FileNotFoundError(f'NPZ file does not exist: {resolved_path}')
    buffer = io.BytesIO(resolved_path.read_bytes())
  else:
    buffer = io.BytesIO(source.read())
  loaded = np.load(buffer, allow_pickle=False)
  if not isinstance(loaded, np.lib.npyio.NpzFile):
    raise ValueError('Expected an .npz archive, got a single .npy array.')
  with loaded as archive:
    return {name: archive[name] for name in archive.files}
