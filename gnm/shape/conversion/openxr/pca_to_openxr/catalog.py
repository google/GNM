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

"""Model catalog definitions for OpenXR expression mapper releases."""

from collections.abc import Mapping
import dataclasses

from gnm import gnm_specs
from gnm.shape.conversion.openxr.pca_to_openxr import expression_mapper_metadata
import immutabledict

MAPPER_TFLITE_FILENAME = 'model.tflite'


@dataclasses.dataclass(frozen=True, kw_only=True)
class OpenXRExpressionMapperSpec:
  """Catalog specification for a released OpenXR expression mapper.

  Attributes:
    version: Target GNM major version (for example, `GNMMajorVersion.V4`).
    hf_repo_id: Hugging Face Hub repository ID hosting this mapper release.
    hf_revision: Hugging Face commit, branch, or tag to download from.
    remote_subdir: Relative directory path inside the remote repository.
    kaggle_handle: Kaggle Models handle (`<owner>/<model>/<framework>/<var>`).
    remote_files: Filenames to fetch from `remote_subdir`.
    sha256_by_file: Optional expected hex SHA-256 digests keyed by filename.
  """

  version: gnm_specs.GNMMajorVersion
  hf_repo_id: str
  remote_subdir: str
  kaggle_handle: str
  remote_files: tuple[str, ...]
  hf_revision: str = 'main'
  sha256_by_file: Mapping[str, str] = dataclasses.field(
      default_factory=immutabledict.immutabledict
  )


# Digests published in `checksums.sha256` next to the artifacts.
_V4_SHA256_BY_FILE: Mapping[str, str] = immutabledict.immutabledict({
    expression_mapper_metadata.METADATA_FILENAME: (
        'd331bceff88edda9d328d1fc5cb475f98cbacd958048ee989dd0df0cfb95f367'
    ),
    MAPPER_TFLITE_FILENAME: (
        '3ad858ea7c74dc6f01af3a76f442717d99de555d19616254a2271d0b5df97ea1'
    ),
})

_OPENXR_MAPPER_SPECS: Mapping[
    gnm_specs.GNMMajorVersion, OpenXRExpressionMapperSpec
] = immutabledict.immutabledict({
    gnm_specs.GNMMajorVersion.V4: OpenXRExpressionMapperSpec(
        version=gnm_specs.GNMMajorVersion.V4,
        hf_repo_id='google/gnm-expression-mapper-v4',
        hf_revision='90363294a9c1d3cefc2e983c6ab9e75ae34d178f',
        remote_subdir='v4_0/tflite/gnm_head_pca_to_openxr',
        kaggle_handle=(
            'google/gnm-expression-mapper-v4/tfLite/gnm_head_pca_to_openxr_v4_0'
        ),
        remote_files=(
            expression_mapper_metadata.METADATA_FILENAME,
            MAPPER_TFLITE_FILENAME,
        ),
        sha256_by_file=_V4_SHA256_BY_FILE,
    ),
})


def get_openxr_expression_mapper_spec(
    version: gnm_specs.GNMMajorVersion,
) -> OpenXRExpressionMapperSpec:
  """Returns the catalog spec for the OpenXR mapper matching `version`.

  Args:
    version: Target `gnm_specs.GNMMajorVersion`.

  Returns:
    Registered `OpenXRExpressionMapperSpec` for `version`.

  Raises:
    ValueError: If `version` has no configured OpenXR expression mapper release.
  """
  if version not in _OPENXR_MAPPER_SPECS:
    configured = sorted(v.name for v in _OPENXR_MAPPER_SPECS)
    raise ValueError(
        'No OpenXR expression mapper release is configured for GNM major'
        f' version {version.name}. Configured versions: {configured}.'
    )
  return _OPENXR_MAPPER_SPECS[version]


def list_openxr_expression_mapper_specs() -> (
    tuple[OpenXRExpressionMapperSpec, ...]
):
  """Returns all registered OpenXR expression mapper specs."""
  return tuple(_OPENXR_MAPPER_SPECS.values())
