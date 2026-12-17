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

"""Evaluation context definitions for modular fitting losses."""

from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import forward as forward_module
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pytree
import jaxtyping as jt


@pytree.pytree_dataclass
class FittingContext(pytree.PyTreeNode):
  """Evaluation context containing observations, parameters, and predictions.

  Attributes:
    collection: Observation collection containing landmarks, images, etc.
    parameters: FittingParameters instance holding optimizable model parameters.
    forward_output: ForwardOutput instance containing model predictions and
      camera.
    step: Current optimization step index.
  """

  collection: collection_module.Collection
  parameters: param_module.FittingParameters
  forward_output: forward_module.ForwardOutput
  step: int | jt.Int[jt.Array, ""] = 0
