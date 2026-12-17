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

from collections.abc import Callable
import dataclasses
import enum
from typing import cast
import unittest.mock

from absl.testing import absltest
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import landmarks as landmarks_module
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.processors import base as base_module
import jax
import jax.numpy as jnp


@pytree.pytree_dataclass
class FakeProcessor(base_module.Processor):
  """Purely functional fake processor for testing."""

  image_key: routing.Key[int] = routing.key(
      "image", access=routing.Access.READ, payload_type=int
  )
  landmarks_key: routing.Key[str] = routing.key(
      "landmarks", access=routing.Access.READ_WRITE, payload_type=str
  )
  gnm_key: routing.Key[float] = routing.key(
      "gnm", access=routing.Access.WRITE, payload_type=float
  )
  optional_boxes_key: routing.Key[int] | None = routing.key(
      None, access=routing.Access.READ, payload_type=int
  )
  bare_key: routing.Key[object] = routing.key("boxes")

  def process(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters,
  ) -> tuple[collection_module.Collection, param_module.FittingParameters]:
    return collection, parameters


class InheritedFakeProcessor(FakeProcessor):
  """Subclass extending FakeProcessor with an extra output key."""

  extra_output_key: routing.Key[int] = routing.key(
      "camera", access=routing.Access.WRITE, payload_type=int
  )


class MetadataOnlyProcessor(base_module.Processor):
  """Processor declaring `routing.key` metadata and custom `__post_init__`."""

  custom_key: routing.Key[str] = routing.key(
      "landmarks", access=routing.Access.READ_WRITE, payload_type=str
  )

  def __post_init__(self) -> None:
    pass

  def process(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters,
  ) -> tuple[collection_module.Collection, param_module.FittingParameters]:
    return collection, parameters


class IncompleteProcessor(base_module.Processor):
  """Subclass omitting process method for testing abstract instantiation."""


class InvalidTypeProcessor(base_module.Processor):
  """Subclass with invalid non-str non-None routing key value."""

  invalid_key: routing.Key[int] = routing.key(
      cast(str, 12345), access=routing.Access.READ, payload_type=int
  )

  def process(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters,
  ) -> tuple[collection_module.Collection, param_module.FittingParameters]:
    return collection, parameters


class BaseTest(absltest.TestCase):

  def test_access_enum_flag(self) -> None:
    self.assertTrue(issubclass(routing.Access, enum.Flag))
    self.assertIn(routing.Access.READ, routing.Access)
    self.assertIn(routing.Access.WRITE, routing.Access)
    self.assertEqual(
        routing.Access.READ_WRITE,
        routing.Access.READ | routing.Access.WRITE,
    )
    self.assertIn(routing.Access.READ, routing.Access.READ_WRITE)
    self.assertIn(routing.Access.WRITE, routing.Access.READ_WRITE)

  def test_processor_name_defaulting_and_validation(self) -> None:
    processor = FakeProcessor()
    self.assertEqual(processor.name, "FakeProcessor")

    custom_named = FakeProcessor(name="custom_fitter")
    self.assertEqual(custom_named.name, "custom_fitter")

    with self.assertRaises(ValueError):
      FakeProcessor(name="invalid.name")

    with self.assertRaises(ValueError):
      FakeProcessor(name="processors")

    with self.assertRaises(ValueError):
      FakeProcessor(name="name")

  def test_routing_keys_extraction(self) -> None:
    processor = FakeProcessor()
    routing_keys = processor.routing_keys

    self.assertIsInstance(processor.image_key, str)
    self.assertIsInstance(processor.image_key, routing.Key)
    self.assertEqual(processor.image_key, "image")
    self.assertEqual(processor.image_key.path, "image")
    self.assertEqual(processor.image_key.access, routing.Access.READ)
    self.assertTrue(processor.image_key.is_read)
    self.assertFalse(processor.image_key.is_write)
    self.assertTrue(processor.image_key.is_read_only)
    self.assertFalse(processor.image_key.is_write_only)
    self.assertFalse(processor.image_key.is_read_write)
    self.assertEqual(processor.image_key.segments, ("image",))
    self.assertIsNone(processor.image_key.parent_path)
    self.assertIs(processor.image_key.payload_type, int)
    self.assertEqual(processor.image_key.name, "image_key")

    self.assertIsInstance(processor.landmarks_key, str)
    self.assertIsInstance(processor.landmarks_key, routing.Key)
    self.assertEqual(processor.landmarks_key, "landmarks")
    self.assertEqual(processor.landmarks_key.path, "landmarks")
    self.assertEqual(processor.landmarks_key.access, routing.Access.READ_WRITE)
    self.assertTrue(processor.landmarks_key.is_read)
    self.assertTrue(processor.landmarks_key.is_write)
    self.assertFalse(processor.landmarks_key.is_read_only)
    self.assertFalse(processor.landmarks_key.is_write_only)
    self.assertTrue(processor.landmarks_key.is_read_write)
    self.assertEqual(processor.landmarks_key.segments, ("landmarks",))
    self.assertIsNone(processor.landmarks_key.parent_path)
    self.assertIs(processor.landmarks_key.payload_type, str)
    self.assertEqual(processor.landmarks_key.name, "landmarks_key")

    self.assertIsInstance(processor.gnm_key, str)
    self.assertIsInstance(processor.gnm_key, routing.Key)
    self.assertEqual(processor.gnm_key, "gnm")
    self.assertEqual(processor.gnm_key.path, "gnm")
    self.assertEqual(processor.gnm_key.access, routing.Access.WRITE)
    self.assertFalse(processor.gnm_key.is_read)
    self.assertTrue(processor.gnm_key.is_write)
    self.assertFalse(processor.gnm_key.is_read_only)
    self.assertTrue(processor.gnm_key.is_write_only)
    self.assertFalse(processor.gnm_key.is_read_write)
    self.assertEqual(processor.gnm_key.segments, ("gnm",))
    self.assertIsNone(processor.gnm_key.parent_path)
    self.assertIs(processor.gnm_key.payload_type, float)
    self.assertEqual(processor.gnm_key.name, "gnm_key")

    nested_key = routing.Key("landmarks.face_2d.points")
    self.assertEqual(nested_key.segments, ("landmarks", "face_2d", "points"))
    self.assertEqual(nested_key.parent_path, "landmarks.face_2d")

    self.assertIsNone(processor.optional_boxes_key)
    self.assertNotIn("optional_boxes_key", routing_keys)

    self.assertIsInstance(processor.bare_key, str)
    self.assertIsInstance(processor.bare_key, routing.Key)
    self.assertEqual(processor.bare_key, "boxes")
    self.assertEqual(processor.bare_key.path, "boxes")
    self.assertEqual(processor.bare_key.access, routing.Access.READ)
    self.assertIs(processor.bare_key.payload_type, object)
    self.assertEqual(processor.bare_key.name, "bare_key")

    self.assertEqual(routing_keys["image_key"], processor.image_key)
    self.assertEqual(routing_keys["landmarks_key"], processor.landmarks_key)
    self.assertEqual(routing_keys["gnm_key"], processor.gnm_key)
    self.assertEqual(routing_keys["bare_key"], processor.bare_key)

    self.assertEqual(
        processor.input_keys, (processor.image_key, processor.bare_key)
    )
    self.assertEqual(processor.output_keys, (processor.gnm_key,))
    self.assertEqual(processor.input_output_keys, (processor.landmarks_key,))
    self.assertEqual(
        processor.read_keys,
        (processor.image_key, processor.landmarks_key, processor.bare_key),
    )
    self.assertEqual(
        processor.write_keys,
        (processor.landmarks_key, processor.gnm_key),
    )

    configured_processor = FakeProcessor(
        optional_boxes_key=routing.Key("boxes")
    )
    configured_keys = configured_processor.routing_keys
    self.assertIsInstance(configured_processor.optional_boxes_key, routing.Key)
    self.assertEqual(configured_processor.optional_boxes_key, "boxes")
    self.assertIn("optional_boxes_key", configured_keys)
    self.assertEqual(
        configured_keys["optional_boxes_key"],
        configured_processor.optional_boxes_key,
    )

    inherited_processor = InheritedFakeProcessor()
    inherited_keys = inherited_processor.routing_keys
    self.assertIsInstance(inherited_processor.extra_output_key, routing.Key)
    self.assertEqual(inherited_processor.extra_output_key, "camera")
    self.assertEqual(
        inherited_processor.extra_output_key.access, routing.Access.WRITE
    )
    self.assertIs(inherited_processor.extra_output_key.payload_type, int)
    self.assertIn("extra_output_key", inherited_keys)
    self.assertIn("image_key", inherited_keys)
    self.assertEqual(
        inherited_processor.output_keys,
        (
            inherited_processor.gnm_key,
            inherited_processor.extra_output_key,
        ),
    )

    metadata_processor = MetadataOnlyProcessor()
    self.assertIsInstance(metadata_processor.custom_key, str)
    self.assertIsInstance(metadata_processor.custom_key, routing.Key)
    self.assertEqual(metadata_processor.custom_key, "landmarks")
    self.assertEqual(metadata_processor.custom_key.path, "landmarks")
    self.assertEqual(
        metadata_processor.custom_key.access, routing.Access.READ_WRITE
    )
    self.assertIs(metadata_processor.custom_key.payload_type, str)
    self.assertEqual(metadata_processor.custom_key.name, "custom_key")
    self.assertEqual(
        metadata_processor.input_output_keys, (metadata_processor.custom_key,)
    )

    with self.assertRaises(AttributeError):
      setattr(processor.image_key, "access", routing.Access.WRITE)

    self.assertEmpty(jax.tree.leaves(processor))
    self.assertEmpty(jax.tree.leaves(inherited_processor))
    self.assertEmpty(jax.tree.leaves(metadata_processor))

  def test_wildcard_rejected_on_output_and_input_output_keys(self) -> None:
    valid_wildcard_processor = FakeProcessor(
        image_key=routing.Key("landmarks.*")
    )
    self.assertIsInstance(valid_wildcard_processor.image_key, routing.Key)
    self.assertEqual(valid_wildcard_processor.image_key, "landmarks.*")

    with self.assertRaises(ValueError):
      FakeProcessor(gnm_key=routing.Key("landmarks.*"))

    with self.assertRaises(ValueError):
      FakeProcessor(landmarks_key=routing.Key("landmarks.*"))

    with self.assertRaises(ValueError):
      routing.Key("landmarks.*", access=routing.Access.WRITE)

  def test_resolve_container_read_and_apply_container_write(self) -> None:
    raw_landmarks = landmarks_module.Landmarks.from_single_image(
        points=jnp.array([[10.0, 20.0]], dtype=jnp.float32)
    )
    collection = collection_module.Collection.create(landmarks=raw_landmarks)
    gnm_params = param_module.GNMParameters.create(
        identity=jnp.zeros((1, 1, 1, 4), dtype=jnp.float32),
        expression=jnp.zeros((1, 1, 1, 4), dtype=jnp.float32),
        rotations=jnp.zeros((1, 1, 1, 2, 3), dtype=jnp.float32),
        translation=jnp.zeros((1, 1, 1, 3), dtype=jnp.float32),
    )
    parameters = param_module.FittingParameters.create(gnm=gnm_params)

    read_prefixed_lm = base_module.resolve_container_read(
        collection, parameters, "collection.landmarks"
    )
    self.assertIs(read_prefixed_lm, raw_landmarks)

    read_prefixed_gnm = base_module.resolve_container_read(
        collection, parameters, "parameters.gnm"
    )
    self.assertIs(read_prefixed_gnm, gnm_params)

    self.assertIs(
        base_module.resolve_container_read(
            collection, parameters, "collection"
        ),
        collection,
    )
    self.assertIs(
        base_module.resolve_container_read(
            collection, parameters, "parameters"
        ),
        parameters,
    )

    with self.assertRaises(ValueError):
      base_module.resolve_container_read(collection, parameters, "landmarks")
    with self.assertRaises(ValueError):
      base_module.resolve_container_read(collection, parameters, "gnm")

    new_landmarks = landmarks_module.Landmarks.from_single_image(
        points=jnp.array([[30.0, 40.0]], dtype=jnp.float32)
    )
    updated_col, updated_param = base_module.apply_container_write(
        collection, parameters, "collection.landmarks", new_landmarks
    )
    self.assertIs(updated_col.landmarks, new_landmarks)
    self.assertIs(updated_param, parameters)

    replaced_col = collection_module.Collection.create(landmarks=new_landmarks)
    out_col_root, out_param_unchanged = base_module.apply_container_write(
        collection, parameters, "collection", replaced_col
    )
    self.assertIs(out_col_root, replaced_col)
    self.assertIs(out_param_unchanged, parameters)

    replaced_params = param_module.FittingParameters.create(gnm=gnm_params)
    out_col_unchanged, out_param_root = base_module.apply_container_write(
        collection, parameters, "parameters", replaced_params
    )
    self.assertIs(out_col_unchanged, collection)
    self.assertIs(out_param_root, replaced_params)

    with self.assertRaises(ValueError):
      base_module.apply_container_write(
          collection, parameters, "landmarks", new_landmarks
      )

    processor = FakeProcessor()
    read_via_processor = processor.read_from(
        collection, parameters, "collection.landmarks"
    )
    self.assertIs(read_via_processor, raw_landmarks)

    proc_written_col, _ = processor.write_to(
        collection, parameters, "collection.landmarks", new_landmarks
    )
    self.assertIs(proc_written_col.landmarks, new_landmarks)

  def test_processor_execution_and_immutability(self) -> None:
    processor = FakeProcessor()
    mock_collection = unittest.mock.create_autospec(
        collection_module.Collection, instance=True
    )
    mock_parameters = unittest.mock.create_autospec(
        param_module.FittingParameters, instance=True
    )

    out_collection, out_parameters = processor.process(
        mock_collection, mock_parameters
    )
    self.assertIs(out_collection, mock_collection)
    self.assertIs(out_parameters, mock_parameters)

    with self.assertRaises(dataclasses.FrozenInstanceError):
      setattr(processor, "name", "other")

    # pylint: disable=abstract-class-instantiated
    with self.assertRaises(TypeError):
      cast(Callable[[], object], base_module.Processor)()

    with self.assertRaises(TypeError):
      cast(Callable[[], object], IncompleteProcessor)()
    # pylint: enable=abstract-class-instantiated

    with self.assertRaises(TypeError):
      InvalidTypeProcessor()


if __name__ == "__main__":
  absltest.main()
