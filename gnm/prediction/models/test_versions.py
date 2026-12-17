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

"""Shared GMR version constants for prediction unit tests."""

from typing import Final

from gnm import gnm_specs
from gnm.shape import gnm_shape_specs

GMR_MAJOR_VERSION: Final[gnm_specs.GNMMajorVersion] = (
    gnm_specs.GNMMajorVersion.V4
)
GMR_SHAPE_VERSION: Final[gnm_shape_specs.GNMShapeVersion] = (
    gnm_shape_specs.GNMShapeVersion.V4_0
)
