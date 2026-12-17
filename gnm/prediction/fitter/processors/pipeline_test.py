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

from typing import cast
import unittest.mock

from absl.testing import absltest
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.processors import base as base_module
from gnm.prediction.fitter.processors import pipeline as pipeline_module
import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np


@pytree.pytree_dataclass
class TrackingProcessor(base_module.Processor):
  """Processor that records execution order into an external log list."""

  identifier: str = pytree.field(pytree_node=False)
  execution_log: list[str] = pytree.field(pytree_node=False)

  def process(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters,
  ) -> tuple[collection_module.Collection, param_module.FittingParameters]:
    self.execution_log.append(self.identifier)
    return collection, parameters


@pytree.pytree_dataclass
class MutatingProcessor(base_module.Processor):
  """Processor returning distinct mock observation and parameter pairs."""

  output_observations: collection_module.Collection = pytree.field(
      pytree_node=False
  )
  output_parameters: param_module.FittingParameters = pytree.field(
      pytree_node=False
  )

  def process(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters,
  ) -> tuple[collection_module.Collection, param_module.FittingParameters]:
    del collection, parameters
    return self.output_observations, self.output_parameters


@pytree.pytree_dataclass
class _ArrayScaleProcessor(base_module.Processor):
  """Stateful test processor holding a dynamic JAX array leaf."""

  scale: jt.Float[jt.Array, ""]
  target_key: routing.Key[object] = routing.key(
      "gnm.translation",
      access=routing.Access.READ_WRITE,
  )

  def process(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters,
  ) -> tuple[collection_module.Collection, param_module.FittingParameters]:
    return collection, parameters


@pytree.pytree_dataclass
class _TaggedPipeline(pipeline_module.ProcessorPipeline):
  """Subclass of ProcessorPipeline with an extra metadata field."""

  tag: str = pytree.field(default="default", pytree_node=False)


class PipelineTest(absltest.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.mock_observations = unittest.mock.create_autospec(
        collection_module.Collection, instance=True
    )
    self.mock_parameters = unittest.mock.create_autospec(
        param_module.FittingParameters, instance=True
    )

  def test_empty_pipeline_pass_through(self) -> None:
    pipeline_instance = pipeline_module.ProcessorPipeline()
    processed_observations, processed_parameters = pipeline_instance.process(
        collection=self.mock_observations,
        parameters=self.mock_parameters,
    )

    self.assertIs(processed_observations, self.mock_observations)
    self.assertIs(processed_parameters, self.mock_parameters)

  def test_sequential_execution_order(self) -> None:
    execution_log: list[str] = []
    first_processor = TrackingProcessor(
        identifier="first", execution_log=execution_log
    )
    second_processor = TrackingProcessor(
        identifier="second", execution_log=execution_log
    )
    third_processor = TrackingProcessor(
        identifier="third", execution_log=execution_log
    )

    pipeline_instance = pipeline_module.ProcessorPipeline(
        processors=(first_processor, second_processor, third_processor)
    )
    pipeline_instance.process(
        collection=self.mock_observations,
        parameters=self.mock_parameters,
    )

    self.assertEqual(execution_log, ["first", "second", "third"])

  def test_chained_transformation(self) -> None:
    intermediate_observations = unittest.mock.create_autospec(
        collection_module.Collection, instance=True
    )
    intermediate_parameters = unittest.mock.create_autospec(
        param_module.FittingParameters, instance=True
    )
    final_observations = unittest.mock.create_autospec(
        collection_module.Collection, instance=True
    )
    final_parameters = unittest.mock.create_autospec(
        param_module.FittingParameters, instance=True
    )

    first_processor = MutatingProcessor(
        output_observations=intermediate_observations,
        output_parameters=intermediate_parameters,
    )
    second_processor = MutatingProcessor(
        output_observations=final_observations,
        output_parameters=final_parameters,
    )

    pipeline_instance = pipeline_module.ProcessorPipeline(
        processors=(first_processor, second_processor)
    )
    processed_observations, processed_parameters = pipeline_instance.process(
        collection=self.mock_observations,
        parameters=self.mock_parameters,
    )

    self.assertIs(processed_observations, final_observations)
    self.assertIs(processed_parameters, final_parameters)

  def test_len_and_iter(self) -> None:
    empty_pipeline = pipeline_module.ProcessorPipeline()
    self.assertEmpty(empty_pipeline)

    processor_a = TrackingProcessor(identifier="a", execution_log=[])
    processor_b = TrackingProcessor(identifier="b", execution_log=[])
    populated_pipeline = pipeline_module.ProcessorPipeline(
        processors=[processor_a, processor_b]
    )
    self.assertIsInstance(populated_pipeline.processors, tuple)
    self.assertLen(populated_pipeline, 2)
    self.assertEqual(list(populated_pipeline), [processor_a, processor_b])

  def test_getitem_by_index_and_slice(self) -> None:
    processor_a = TrackingProcessor(identifier="a", execution_log=[])
    processor_b = TrackingProcessor(identifier="b", execution_log=[])
    processor_c = TrackingProcessor(identifier="c", execution_log=[])
    pipeline_instance = pipeline_module.ProcessorPipeline(
        processors=(processor_a, processor_b, processor_c)
    )

    self.assertIs(pipeline_instance[0], processor_a)
    self.assertIs(pipeline_instance[1], processor_b)
    self.assertIs(pipeline_instance[-1], processor_c)
    with self.assertRaises(IndexError):
      _ = pipeline_instance[3]

    sliced_pipeline = pipeline_instance[0:2]
    self.assertIsInstance(sliced_pipeline, pipeline_module.ProcessorPipeline)
    self.assertLen(sliced_pipeline, 2)
    self.assertEqual(sliced_pipeline.processors, (processor_a, processor_b))

  def test_append_and_extend(self) -> None:
    processor_a = TrackingProcessor(identifier="a", execution_log=[])
    processor_b = TrackingProcessor(identifier="b", execution_log=[])
    processor_c = TrackingProcessor(identifier="c", execution_log=[])

    empty_pipeline = pipeline_module.ProcessorPipeline()
    single_pipeline = empty_pipeline.append(processor_a)
    self.assertEmpty(empty_pipeline)
    self.assertLen(single_pipeline, 1)

    extended_pipeline = single_pipeline.extend([processor_b, processor_c])
    self.assertLen(single_pipeline, 1)
    self.assertLen(extended_pipeline, 3)
    self.assertEqual(
        list(extended_pipeline), [processor_a, processor_b, processor_c]
    )

  def test_nested_pipeline_and_flat_processors(self) -> None:
    execution_log: list[str] = []
    processor_a = TrackingProcessor(identifier="a", execution_log=execution_log)
    processor_b = TrackingProcessor(identifier="b", execution_log=execution_log)
    processor_c = TrackingProcessor(identifier="c", execution_log=execution_log)

    inner_pipeline = pipeline_module.ProcessorPipeline(
        processors=[processor_a, processor_b]
    )
    outer_pipeline = pipeline_module.ProcessorPipeline(
        processors=[inner_pipeline, processor_c]
    )

    self.assertLen(outer_pipeline, 2)
    self.assertEqual(
        outer_pipeline.flat_processors, (processor_a, processor_b, processor_c)
    )

    outer_pipeline.process(
        collection=self.mock_observations,
        parameters=self.mock_parameters,
    )
    self.assertEqual(execution_log, ["a", "b", "c"])

  def test_get_by_path_and_replace_by_path_by_processor_name(self) -> None:
    step_1 = TrackingProcessor(
        name="step_one", identifier="one", execution_log=[]
    )
    step_2 = _ArrayScaleProcessor(
        name="scaler", scale=jnp.asarray(5.0, dtype=jnp.float32)
    )
    pipeline_instance = pipeline_module.ProcessorPipeline(
        processors=[step_1, step_2]
    )

    self.assertIs(pipeline_instance.get_by_path("step_one"), step_1)
    self.assertEqual(
        pipeline_instance.get_by_path("step_one.identifier"), "one"
    )
    self.assertEqual(pipeline_instance["step_one"], step_1)
    np.testing.assert_allclose(
        cast(jt.Array, pipeline_instance.get_by_path("scaler.scale")), 5.0
    )

    updated_pipeline = pipeline_instance.replace_by_path(
        "scaler.scale", jnp.asarray(10.0, dtype=jnp.float32)
    )
    np.testing.assert_allclose(
        cast(jt.Array, updated_pipeline.get_by_path("scaler.scale")), 10.0
    )
    np.testing.assert_allclose(
        cast(jt.Array, pipeline_instance.get_by_path("scaler.scale")), 5.0
    )

    with self.assertRaises(KeyError):
      pipeline_instance.get_by_path("nonexistent_processor")

    with self.assertRaises(KeyError):
      pipeline_instance.replace_by_path("nonexistent_processor.scale", 1.0)

  def test_ambiguous_processor_name_raises(self) -> None:
    step_1 = TrackingProcessor(
        name="duplicate_name", identifier="1", execution_log=[]
    )
    step_2 = TrackingProcessor(
        name="duplicate_name", identifier="2", execution_log=[]
    )
    pipeline_instance = pipeline_module.ProcessorPipeline(
        processors=[step_1, step_2]
    )

    with self.assertRaises(KeyError):
      pipeline_instance.get_by_path("duplicate_name")

    with self.assertRaises(KeyError):
      pipeline_instance.replace_by_path("duplicate_name.identifier", "new")

  def test_pytree_leaves_and_subclass_preservation(self) -> None:
    step_1 = _ArrayScaleProcessor(scale=jnp.asarray(2.0, dtype=jnp.float32))
    step_2 = _ArrayScaleProcessor(scale=jnp.asarray(3.0, dtype=jnp.float32))
    tagged = _TaggedPipeline(processors=[step_1], tag="exp_1")

    appended = tagged.append(step_2)
    self.assertIsInstance(appended, _TaggedPipeline)
    self.assertEqual(appended.tag, "exp_1")

    leaves = jax.tree.leaves(appended)
    self.assertLen(leaves, 2)
    np.testing.assert_allclose(leaves[0], 2.0)
    np.testing.assert_allclose(leaves[1], 3.0)

    doubled = jax.tree.map(lambda leaf: leaf * 2.0, appended)
    self.assertIsInstance(doubled, _TaggedPipeline)
    self.assertEqual(doubled.tag, "exp_1")
    doubled_leaves = jax.tree.leaves(doubled)
    np.testing.assert_allclose(doubled_leaves[0], 4.0)
    np.testing.assert_allclose(doubled_leaves[1], 6.0)

  def test_wildcard_path_queries_pass_through(self) -> None:
    step_1 = _ArrayScaleProcessor(
        name="scale_a", scale=jnp.asarray(2.0, dtype=jnp.float32)
    )
    step_2 = _ArrayScaleProcessor(
        name="scale_b", scale=jnp.asarray(3.0, dtype=jnp.float32)
    )
    pipeline_instance = pipeline_module.ProcessorPipeline(
        processors=[step_1, step_2]
    )
    self.assertTrue(pipeline_instance.has_path("**.scale"))
    scales = pipeline_instance.get_by_path("**.scale")
    self.assertLen(scales, 2)
    updated = pipeline_instance.replace_by_path(
        "processors.*.scale", jnp.asarray(7.0, dtype=jnp.float32)
    )
    np.testing.assert_allclose(
        cast(jt.Array, updated.get_by_path("scale_a.scale")), 7.0
    )
    np.testing.assert_allclose(
        cast(jt.Array, updated.get_by_path("scale_b.scale")), 7.0
    )

  def test_with_overrides_replace_by_path_mapping_and_get_default(self) -> None:
    step_1 = TrackingProcessor(
        name="step_one", identifier="one", execution_log=[]
    )
    step_2 = _ArrayScaleProcessor(
        name="scaler", scale=jnp.asarray(5.0, dtype=jnp.float32)
    )
    pipeline_instance = pipeline_module.ProcessorPipeline(
        processors=[step_1, step_2]
    )

    self.assertEqual(
        pipeline_instance.get_by_path("missing_proc", default="fallback"),
        "fallback",
    )
    self.assertIsNone(
        pipeline_instance.get_by_path("step_one.missing", default=None)
    )

    via_overrides = pipeline_instance.with_overrides({
        "step_one.identifier": "updated_one",
        "scaler.scale": jnp.asarray(9.0, dtype=jnp.float32),
    })
    self.assertEqual(
        via_overrides.get_by_path("step_one.identifier"), "updated_one"
    )
    np.testing.assert_allclose(
        cast(jt.Array, via_overrides.get_by_path("scaler.scale")), 9.0
    )

    via_mapping = pipeline_instance.replace_by_path(
        {"step_one.identifier": "mapped_one"}
    )
    self.assertEqual(
        via_mapping.get_by_path("step_one.identifier"), "mapped_one"
    )

    via_keyword = pipeline_instance.replace_by_path(
        path="step_one.identifier", value="kw_one"
    )
    self.assertEqual(via_keyword.get_by_path("step_one.identifier"), "kw_one")


if __name__ == "__main__":
  absltest.main()
