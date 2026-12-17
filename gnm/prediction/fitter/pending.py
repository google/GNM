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

"""Pending sentinel and type utilities for deferred container fields."""

import enum
from typing import Final, Literal, Never, TypeAlias, TypeVar, cast, overload

import jax

_T = TypeVar("_T")


class PendingType(enum.Enum):
  """Sentinel type for container fields that are not yet populated."""

  PENDING = "PENDING"

  def __repr__(self) -> str:
    return "PENDING"

  def __bool__(self) -> Never:
    raise TypeError(
        "PENDING has no truth value; check `value is PENDING` or"
        " `is_pending(value)` explicitly."
    )


PENDING: Final[Literal[PendingType.PENDING]] = PendingType.PENDING

Pending: TypeAlias = _T | PendingType

jax.tree_util.register_pytree_node(
    PendingType,
    lambda node: ((), None),
    lambda aux_data, children: PENDING,
)


def is_pending(value: object) -> bool:
  """Returns True if `value` is the `PENDING` sentinel."""
  return value is PENDING


@overload
def require(
    value: Pending[_T] | None,
    name: str,
    expected_type: None = None,
) -> _T:
  ...


@overload
def require(
    value: object,
    name: str,
    expected_type: type[_T],
) -> _T:
  ...


def require(
    value: object,
    name: str,
    expected_type: type[_T] | None = None,
) -> _T:
  """Validates that `value` is neither `PENDING` nor `None` and checks type.

  Args:
    value: Container value to validate.
    name: Human-readable field or key name for error messages.
    expected_type: Optional expected runtime class to verify via `isinstance`.

  Returns:
    The validated non-pending, non-None `value`.

  Raises:
    ValueError: If `value` is `PENDING` or `None`.
    TypeError: If `expected_type` is provided and `value` is not an instance of
      `expected_type`.
  """
  if value is PENDING or value is None:
    raise ValueError(
        f"Required value '{name}' is not populated (got {value!r})."
    )
  if expected_type is not None and not isinstance(value, expected_type):
    raise TypeError(
        f"Expected '{name}' to be {expected_type.__name__}, got"
        f" {type(value).__name__}."
    )
  return cast(_T, value)
