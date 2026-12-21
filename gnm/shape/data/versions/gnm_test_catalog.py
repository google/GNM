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

"""GNM test catalog constants."""

MAINTAINED_MAJOR_VERSIONS = ["v3", "v4"]
MAJOR_VERSION_TO_VARIANTS_MAP = {
    'v3': [
        'head',
        'openxr_head',
    ],
    'v4': [
        'body',
        'head',
        'openxr_head',
    ],
}
ALL_VARIANTS = ["body", "head", "openxr_head"]
VERSION_TO_FULL_VERSION_MAP = {"v3": "v3_0", "v4": "v4_0"}
