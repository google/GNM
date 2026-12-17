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

"""Base class for all GNM predictor metadata dataclasses."""

import abc
import dataclasses

from gnm.prediction.predictors.metadata import proto_json_serializable


@dataclasses.dataclass(frozen=True, kw_only=True)
class MetadataBase(
    proto_json_serializable.ProtoJSONSerializableMixin,
    abc.ABC,
):
  """Abstract base class for GNM predictor metadata dataclasses.

  To stay compatible with ProtoJSON and support hashing, all subclasses must
  meet the following requirements:

  * Subclass `MetadataBase`.
  * Declare `@dataclasses.dataclass(frozen=True, kw_only=True)`.
  * Leave `init=True` unchanged on both the class and every field.
  * Use only `int`, `float`, `bool`, `str`, `enum.Enum`, a subclass of
    `MetadataBase`, or `tuple[T, ...]` of those types as field types.
  * Annotate `int`, `float`, and `bool` fields as non-optional, either required
    without a default or defaulted to `0`, `0.0`, and `False` respectively.
  * Default `tuple[T, ...]` fields to `()`.
  * Annotate `str`, `enum.Enum` subclasses, and nested `MetadataBase` subclasses
    as either optional (`T | None = None`) or non-optional `T` without a
    default, unless explicitly exempted.
  """
