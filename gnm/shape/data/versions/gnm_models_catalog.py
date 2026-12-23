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

"""GNM models catalog constants."""

VARIANT_TO_MODEL_FILE_NAME_MAP = {
    'body': 'gnm_body',
    'head': 'gnm_head',
    'openxr_head': 'gnm_openxr_head',
}

# Immutable Hugging Face commits holding the released models, keyed by version
# directory. Update together with `SHA256_BY_MODEL_FILE` for a new release.
HF_REVISION_BY_VERSION = {
    'v3_0': '76f76c8ecdb506e1ac5970d0d88338d2b8f61555',
    'v4_0': '8d61589a34a9d2edbaf29a36bf280421f3aab632',
}

# Digests published in `checksums.sha256` next to the models.
SHA256_BY_MODEL_FILE = {
    'v3_0/gnm_head.npz': (
        '2c2a86cfcc511bc636af4f1b5467b36c78fc0af36f9d65f72e28bb69ae62159d'
    ),
    'v3_0/gnm_openxr_head.npz': (
        '3c48cc404448da815d8df0efe518777d6a6678ef15354e17a1f49b2ec8d63800'
    ),
    'v4_0/gnm_body.npz': (
        '262c7a3ff1a3b28926b3b251324a58c465eace7a8d1950c9da28f41db3556353'
    ),
    'v4_0/gnm_head.npz': (
        '89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44'
    ),
    'v4_0/gnm_openxr_head.npz': (
        '92b12b276fa9612c529ff58ff68847691ba31ec3551f498f8f7e32a5dc544229'
    ),
}
