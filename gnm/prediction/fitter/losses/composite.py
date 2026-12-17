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

"""Composite multi-term loss evaluation and configuration for GNM fitting."""

from collections.abc import Mapping, Sequence
import dataclasses
from typing import TypeAlias

from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.losses import base
from gnm.prediction.fitter.losses import context as context_module
from gnm.prediction.fitter.losses import kernels
import jax.numpy as jnp
import jaxtyping as jt

LossOverrideLeaf: TypeAlias = float | int | bool | str | kernels.Robustifier
LossOverrideValue: TypeAlias = LossOverrideLeaf | Mapping[str, LossOverrideLeaf]


@pytree.pytree_dataclass
class LossOutput(pytree.PyTreeNode):
  """Output container for composite loss evaluation.

  Attributes:
    total_loss: Scalar sum of all active weighted loss terms.
    loss_terms: Mapping from each active loss term's name to its scalar value.
  """

  total_loss: jt.Float[jt.Array, ""]
  loss_terms: Mapping[str, jt.Float[jt.Array, ""]]


def compute_total_loss(
    loss_terms: Sequence[base.LossTerm],
    context: context_module.FittingContext,
) -> LossOutput:
  """Evaluates `loss_terms` on `context` and aggregates scalar loss outputs.

  Args:
    loss_terms: Sequence of `LossTerm` instances to evaluate.
    context: Evaluation context providing observations, parameters, and forward
      predictions.

  Returns:
    A `LossOutput` containing `total_loss` and per-term scalar `loss_terms`.

  Raises:
    ValueError: If duplicate `loss_term.name` values are present or if any
      loss term returns a non-scalar tensor (`ndim != 0`).
  """
  seen_names: set[str] = set()
  evaluated_terms: dict[str, jt.Float[jt.Array, ""]] = {}
  total_loss = jnp.array(0.0, dtype=jnp.float32)

  for loss_term in loss_terms:
    if loss_term.name in seen_names:
      raise ValueError(f"Duplicate loss term name: {loss_term.name!r}.")
    seen_names.add(loss_term.name)

    if loss_term.weight == 0.0:
      continue

    kwargs = routing.resolve_keys(loss_term, context)
    weighted_value = loss_term(**kwargs)
    if weighted_value.ndim != 0:
      raise ValueError(
          f"Loss term {loss_term.name!r} must return a scalar (ndim == 0), got"
          f" shape {weighted_value.shape}."
      )
    evaluated_terms[loss_term.name] = weighted_value
    total_loss = total_loss + weighted_value

  return LossOutput(total_loss=total_loss, loss_terms=evaluated_terms)


def matched_loss_override_keys(
    loss_terms: Sequence[base.LossTerm],
    term_overrides: Mapping[str, LossOverrideValue],
) -> frozenset[str]:
  """Returns keys in `term_overrides` that validly target `loss_terms`.

  Matches exact `term.name`, exact `term.weight_name`, dotted
  `<term.name>.<field>`, and dotted `<term.weight_name>.<field>` keys. Dotted
  keys and mapping override values match only when every referenced field path
  is non-empty and resolves on every matching `LossTerm`.

  Args:
    loss_terms: Sequence of loss terms to match against.
    term_overrides: Mapping of override keys to override values.

  Returns:
    Frozenset of keys in `term_overrides` that validly target a term in
    `loss_terms`.
  """
  terms_by_target: dict[str, list[base.LossTerm]] = {}
  for term in loss_terms:
    terms_by_target.setdefault(term.name, []).append(term)
    if term.weight_name is not None and term.weight_name != term.name:
      terms_by_target.setdefault(term.weight_name, []).append(term)

  matched: set[str] = set()
  for key, override_value in term_overrides.items():
    if "." in key:
      target, field_path = key.split(".", maxsplit=1)
      matching_terms = terms_by_target.get(target)
      if not matching_terms:
        continue
      if _all_terms_have_field_path(matching_terms, field_path):
        matched.add(key)
    else:
      matching_terms = terms_by_target.get(key)
      if not matching_terms:
        continue
      if isinstance(override_value, Mapping):
        if all(
            _all_terms_have_field_path(matching_terms, sub_path)
            for sub_path in override_value
        ):
          matched.add(key)
      else:
        matched.add(key)
  return frozenset(matched)


def find_unknown_disabled_terms(
    loss_terms: Sequence[base.LossTerm],
    disabled_terms: Sequence[str],
) -> tuple[str, ...]:
  """Returns sorted unique entries in `disabled_terms` matching no loss term.

  Args:
    loss_terms: Sequence of loss terms to match against.
    disabled_terms: Sequence of disabled term names or `weight_name` groups.

  Returns:
    Sorted tuple of unique entries in `disabled_terms` that match no loss term.
  """
  known_names: set[str] = set()
  for term in loss_terms:
    known_names.add(term.name)
    if term.weight_name is not None:
      known_names.add(term.weight_name)
  unknown = {name for name in disabled_terms if name not in known_names}
  return tuple(sorted(unknown))


def configure_loss_terms(
    loss_terms: Sequence[base.LossTerm],
    *,
    disabled_terms: Sequence[str] = (),
    term_overrides: Mapping[str, LossOverrideValue] | None = None,
    strict_overrides: bool = False,
    strict_disabled_terms: bool = False,
) -> tuple[base.LossTerm, ...]:
  """Configures `loss_terms` by `name` and `weight_name` with validation.

  Args:
    loss_terms: Sequence of loss terms to filter and override.
    disabled_terms: Term names or group `weight_name` identifiers to exclude.
    term_overrides: Optional mapping from term `name`, group `weight_name`,
      dotted `<term.name>.<field>`, or dotted `<term.weight_name>.<field>` path
      to a scalar weight, field override value, or attribute override mapping.
    strict_overrides: If `True`, raise `ValueError` if any key in
      `term_overrides` matches no term in `loss_terms`.
    strict_disabled_terms: If `True`, raise `ValueError` if any entry in
      `disabled_terms` matches no term in `loss_terms`.

  Returns:
    Tuple of active, configured `LossTerm` instances.

  Raises:
    ValueError: If a target appears in both `disabled_terms` and
      `term_overrides`, if `strict_disabled_terms` is `True` and any
      `disabled_terms` entry matches no loss term, if `strict_overrides` is
      `True` and any `term_overrides` key does not validly target a loss term,
      or if a loss override specifies an empty field path.
  """
  if strict_disabled_terms and disabled_terms:
    unknown_disabled = find_unknown_disabled_terms(loss_terms, disabled_terms)
    if unknown_disabled:
      formatted_unknown = ", ".join(repr(name) for name in unknown_disabled)
      raise ValueError(f"Unknown disabled loss terms: {formatted_unknown}.")

  if strict_overrides and term_overrides:
    matched_keys = matched_loss_override_keys(loss_terms, term_overrides)
    unknown_overrides = sorted(
        key for key in term_overrides if key not in matched_keys
    )
    if unknown_overrides:
      formatted_unknown = ", ".join(repr(key) for key in unknown_overrides)
      raise ValueError(f"Unknown loss term overrides: {formatted_unknown}.")

  if disabled_terms and term_overrides:
    disabled = set(disabled_terms)
    term_names = {term.name for term in loss_terms}
    conflicts: list[str] = []
    for term in loss_terms:
      has_name_dotted = any(
          key.startswith(f"{term.name}.") for key in term_overrides
      )
      if term.name in term_overrides or has_name_dotted:
        if term.name in disabled:
          conflicts.append(f"'{term.name}'")
        elif term.weight_name is not None and term.weight_name in disabled:
          conflicts.append(f"'{term.name}' (via group '{term.weight_name}')")
      if term.weight_name is not None:
        has_group_dotted = any(
            key.startswith(f"{term.weight_name}.") for key in term_overrides
        )
        if term.weight_name in term_overrides or has_group_dotted:
          if term.weight_name in disabled:
            conflicts.append(f"group '{term.weight_name}'")
          elif term.name in disabled:
            conflicts.append(
                f"group '{term.weight_name}' for disabled '{term.name}'"
            )
    for key in term_overrides:
      target_name = key.split(".", maxsplit=1)[0]
      if key in disabled or (
          target_name in disabled and target_name not in term_names
      ):
        conflicts.append(f"'{key}'")
    if conflicts:
      unique_conflicts = sorted(set(conflicts))
      raise ValueError(
          "Conflicting loss term configuration: target appears in both"
          f" disabled_terms and term_overrides: {', '.join(unique_conflicts)}"
      )

  disabled_set = set(disabled_terms)
  filtered_terms = [
      term
      for term in loss_terms
      if term.name not in disabled_set
      and (term.weight_name is None or term.weight_name not in disabled_set)
  ]

  configured_terms: list[base.LossTerm] = []
  for term in filtered_terms:
    if term_overrides:
      if term.weight_name is not None and term.weight_name != term.name:
        if term.weight_name in term_overrides:
          group_override = term_overrides[term.weight_name]
          if isinstance(group_override, (int, float, Mapping)):
            term = _apply_term_override(term, group_override)
        group_dotted_overrides = _extract_dotted_overrides(
            f"{term.weight_name}.", term_overrides
        )
        if group_dotted_overrides:
          term = term.with_overrides(group_dotted_overrides)
      if term.name in term_overrides:
        name_override = term_overrides[term.name]
        if isinstance(name_override, (int, float, Mapping)):
          term = _apply_term_override(term, name_override)
      dotted_overrides = _extract_dotted_overrides(
          f"{term.name}.", term_overrides
      )
      if dotted_overrides:
        term = term.with_overrides(dotted_overrides)
    configured_terms.append(term)

  return tuple(configured_terms)


def _has_override_field_path(
    term: base.LossTerm,
    field_path: str,
) -> bool:
  """Returns True if `field_path` resolves a dataclass field path on `term`."""
  if not field_path:
    return False
  parts = pytree.parse_path(field_path)
  if not parts or any(not segment for segment in parts):
    return False
  valid_fields = {field_info.name for field_info in dataclasses.fields(term)}
  if parts[0] not in valid_fields:
    return False
  return pytree.has_path(term, parts)


def _all_terms_have_field_path(
    terms: Sequence[base.LossTerm],
    field_path: str,
) -> bool:
  """Returns True if `field_path` resolves on every term in `terms`."""
  return all(_has_override_field_path(term, field_path) for term in terms)


def _apply_term_override(
    term: base.LossTerm,
    override_value: int | float | Mapping[str, LossOverrideLeaf],
) -> base.LossTerm:
  """Applies a scalar weight or field mapping override to `term`."""
  if isinstance(override_value, Mapping) and "" in override_value:
    raise ValueError(
        f"Empty field path in loss term override for {term.name!r}."
    )
  return term.with_overrides(override_value)


def _extract_dotted_overrides(
    prefix: str,
    term_overrides: Mapping[str, LossOverrideValue],
) -> dict[str, LossOverrideValue]:
  """Extracts `<prefix><field>` overrides and rejects empty field paths."""
  dotted_overrides: dict[str, LossOverrideValue] = {}
  for override_key, override_value in term_overrides.items():
    if not override_key.startswith(prefix):
      continue
    field_path = override_key.removeprefix(prefix)
    if not field_path:
      raise ValueError(
          f"Empty field path in loss term override: {override_key!r}."
      )
    dotted_overrides[field_path] = override_value
  return dotted_overrides
