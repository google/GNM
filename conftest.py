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

"""Pytest configuration for parsing absl.flags before running tests."""

import os
import sys

from absl import flags

# Import absltest so --test_srcdir and --test_tmpdir flags are defined.
from absl.testing import absltest  # pylint: disable=unused-import
import pytest


@pytest.fixture(scope='session', autouse=True)
def parse_absl_flags() -> None:
  """Parses absl flags once per session and ensures test_tmpdir exists."""
  if not flags.FLAGS.is_parsed():
    # Pass only argv[0] so pytest CLI flags are not parsed by absl.flags.
    flags.FLAGS(sys.argv[:1])
  os.makedirs(flags.FLAGS.test_tmpdir, exist_ok=True)
