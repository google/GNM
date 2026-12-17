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

"""Unit tests for ExpressionMapper."""

from collections.abc import Callable
import json
import types
from typing import Any, cast
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
from gnm import gnm_specs
from gnm.shape import gnm_shape_specs
from gnm.shape.conversion.openxr.pca_to_openxr import catalog
from gnm.shape.conversion.openxr.pca_to_openxr import expression_mapper
from gnm.shape.conversion.openxr.pca_to_openxr import expression_mapper_metadata
import numpy as np
import tensorflow as tf

_SYNTHETIC_INPUT_DIMENSION = 16
_SYNTHETIC_OUTPUT_DIMENSION = 8


def _first_configured_major_version() -> gnm_specs.GNMMajorVersion:
  """Returns the first configured `GNMMajorVersion` from the catalog."""
  return catalog.list_openxr_expression_mapper_specs()[0].version


def _unconfigured_major_versions() -> tuple[gnm_specs.GNMMajorVersion, ...]:
  """Returns `GNMMajorVersion` values with no configured mapper release."""
  configured = {
      spec.version for spec in catalog.list_openxr_expression_mapper_specs()
  }
  return tuple(
      version
      for version in gnm_specs.GNMMajorVersion
      if version not in configured
  )


class _CallableModule(tf.Module):
  """Minimal `tf.Module` wrapper for exporting test TFLite FlatBuffers."""

  def __init__(self, fn: Callable[..., Any]):
    super().__init__()
    self.forward = tf.function(fn)


def _export_tflite(
    fn: Callable[..., Any],
    input_spec: tf.TensorSpec,
) -> bytes:
  """Exports `fn` traced with `input_spec` to TFLite FlatBuffer bytes."""
  module = _CallableModule(fn)
  concrete_fn = module.forward.get_concrete_function(input_spec)
  converter = tf.lite.TFLiteConverter.from_concrete_functions(
      [concrete_fn], module
  )
  return bytes(converter.convert())


def _build_synthetic_mapper_tflite(
    input_dimension: int = _SYNTHETIC_INPUT_DIMENSION,
    output_dimension: int = _SYNTHETIC_OUTPUT_DIMENSION,
    *,
    batch_size: int | None = None,
) -> tuple[bytes, np.ndarray]:
  """Builds a deterministic linear+clipped-ReLU TFLite FlatBuffer in memory."""
  random_generator = np.random.default_rng(
      seed=input_dimension * 100 + output_dimension
  )
  weights = random_generator.normal(
      scale=0.15, size=(input_dimension, output_dimension)
  ).astype(np.float32)
  weight_constant = tf.constant(weights, dtype=tf.float32)
  tflite_bytes = _export_tflite(
      lambda inputs: tf.clip_by_value(
          tf.matmul(inputs, weight_constant), 0.0, 1.0
      ),
      tf.TensorSpec(shape=[batch_size, input_dimension], dtype=tf.float32),
  )
  return tflite_bytes, weights


def _valid_metadata_payload(
    *,
    gnm_shape_version: str,
    input_dimension: int = _SYNTHETIC_INPUT_DIMENSION,
    output_dimension: int = _SYNTHETIC_OUTPUT_DIMENSION,
) -> dict[str, Any]:
  """Builds a valid companion `metadata.json` payload for tests."""
  return {
      'gnm_shape_version': gnm_shape_version,
      'gnm_shape_variant': 'HEAD',
      'input_dimension': input_dimension,
      'output_dimension': output_dimension,
      'input_expression_names': [f'pca_{i}' for i in range(input_dimension)],
      'output_expression_names': [
          f'openxr_{i}' for i in range(output_dimension)
      ],
  }


class ExpressionMapperTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.synthetic_tflite, cls.synthetic_weights = (
        _build_synthetic_mapper_tflite()
    )
    cls.tflite_static_b1, cls.weights_static_b1 = (
        _build_synthetic_mapper_tflite(batch_size=1)
    )

  def test_properties(self):
    major_version = _first_configured_major_version()
    mapper = expression_mapper.ExpressionMapper.from_tflite_bytes(
        self.synthetic_tflite,
        gnm_version=major_version,
    )
    self.assertEqual(mapper.gnm_version, major_version)
    self.assertEqual(mapper.input_dimension, _SYNTHETIC_INPUT_DIMENSION)
    self.assertEqual(mapper.output_dimension, _SYNTHETIC_OUTPUT_DIMENSION)
    self.assertIsNone(mapper.metadata)

  @parameterized.named_parameters(
      dict(testcase_name='unbatched', batch_shape=()),
      dict(testcase_name='batch', batch_shape=(4,)),
      dict(testcase_name='sequence_batch', batch_shape=(2, 3)),
      dict(testcase_name='empty_batch', batch_shape=(0,)),
  )
  def test_inference_across_batch_shapes(
      self,
      batch_shape: tuple[int, ...],
  ):
    major_version = _first_configured_major_version()
    mapper = expression_mapper.ExpressionMapper.from_tflite_bytes(
        self.synthetic_tflite,
        gnm_version=major_version,
    )
    random_generator = np.random.default_rng(seed=7)
    inputs = random_generator.normal(
        size=(*batch_shape, _SYNTHETIC_INPUT_DIMENSION)
    ).astype(np.float32)

    predicted = mapper(inputs)
    self.assertEqual(predicted.dtype, np.float32)
    self.assertEqual(
        predicted.shape, (*batch_shape, _SYNTHETIC_OUTPUT_DIMENSION)
    )

    if inputs.size > 0:
      expected = np.clip(inputs @ self.synthetic_weights, 0.0, 1.0)
      np.testing.assert_allclose(predicted, expected, atol=1e-5)

  def test_consecutive_calls_return_independent_arrays(self):
    major_version = _first_configured_major_version()
    mapper = expression_mapper.ExpressionMapper.from_tflite_bytes(
        self.synthetic_tflite,
        gnm_version=major_version,
    )
    random_generator = np.random.default_rng(seed=13)
    first_input = random_generator.normal(
        size=(2, _SYNTHETIC_INPUT_DIMENSION)
    ).astype(np.float32)
    second_input = random_generator.normal(
        size=(2, _SYNTHETIC_INPUT_DIMENSION)
    ).astype(np.float32)

    first_output = mapper(first_input)
    first_snapshot = first_output.copy()
    _ = mapper(second_input)
    np.testing.assert_array_equal(first_output, first_snapshot)

  def test_static_batch_one_fallback(self):
    major_version = _first_configured_major_version()
    mapper = expression_mapper.ExpressionMapper.from_tflite_bytes(
        self.tflite_static_b1,
        gnm_version=major_version,
    )
    self.assertEqual(mapper.gnm_version, major_version)
    self.assertEqual(mapper.input_dimension, _SYNTHETIC_INPUT_DIMENSION)

    random_generator = np.random.default_rng(seed=99)
    batch_inputs = random_generator.normal(
        size=(5, _SYNTHETIC_INPUT_DIMENSION)
    ).astype(np.float32)
    expected = np.clip(batch_inputs @ self.weights_static_b1, 0.0, 1.0)

    np.testing.assert_allclose(
        mapper(batch_inputs[:1]), expected[:1], atol=1e-5
    )
    batch_outputs = mapper(batch_inputs)
    self.assertEqual(batch_outputs.shape, (5, _SYNTHETIC_OUTPUT_DIMENSION))
    np.testing.assert_allclose(batch_outputs, expected, atol=1e-5)
    np.testing.assert_allclose(
        mapper(batch_inputs[:2]), expected[:2], atol=1e-5
    )

  def test_from_path(self):
    major_version = _first_configured_major_version()
    temp_dir = epath.Path(self.create_tempdir().full_path)
    empty_dir = temp_dir / 'empty'
    empty_dir.mkdir()
    with self.assertRaisesRegex(ValueError, 'Expected exactly one .tflite'):
      expression_mapper.ExpressionMapper.from_path(
          empty_dir, gnm_version=major_version
      )

    single_dir = temp_dir / 'single'
    single_dir.mkdir()
    model_file = single_dir / 'model.tflite'
    model_file.write_bytes(self.synthetic_tflite)
    (single_dir / expression_mapper_metadata.METADATA_FILENAME).write_text(
        json.dumps(
            _valid_metadata_payload(
                gnm_shape_version=f'V{major_version.value}_0',
            )
        ),
        encoding='utf-8',
    )

    from_file = expression_mapper.ExpressionMapper.from_path(
        model_file, gnm_version=major_version
    )
    from_dir = expression_mapper.ExpressionMapper.from_path(
        single_dir, gnm_version=major_version
    )
    self.assertEqual(from_file.gnm_version, major_version)
    self.assertEqual(from_dir.gnm_version, major_version)

    inputs = np.zeros((2, _SYNTHETIC_INPUT_DIMENSION), dtype=np.float32)
    np.testing.assert_array_equal(from_file(inputs), from_dir(inputs))

    (single_dir / 'extra_mapper.tflite').write_bytes(self.synthetic_tflite)
    with self.assertRaisesRegex(ValueError, 'Expected exactly one .tflite'):
      expression_mapper.ExpressionMapper.from_path(
          single_dir, gnm_version=major_version
      )

  def test_from_path_raises_on_nonexistent_path(self):
    major_version = _first_configured_major_version()
    missing_path = (
        epath.Path(self.create_tempdir().full_path) / 'missing_mapper.tflite'
    )
    with self.assertRaisesRegex(
        FileNotFoundError,
        f'Expression mapper path does not exist:.*{missing_path.name}',
    ) as error_context:
      expression_mapper.ExpressionMapper.from_path(
          missing_path,
          gnm_version=major_version,
      )
    self.assertNotIn('metadata.json', str(error_context.exception))

  def test_from_path_loads_and_validates_companion_metadata(self):
    major_version = _first_configured_major_version()
    model_dir = epath.Path(self.create_tempdir().full_path)
    model_file = model_dir / 'model.tflite'
    model_file.write_bytes(self.synthetic_tflite)

    # Without metadata.json: raises FileNotFoundError.
    with self.assertRaisesRegex(FileNotFoundError, 'metadata.json'):
      expression_mapper.ExpressionMapper.from_path(
          model_dir, gnm_version=major_version
      )

    valid_payload = _valid_metadata_payload(
        gnm_shape_version=f'V{major_version.value}_0',
    )
    metadata_file = model_dir / expression_mapper_metadata.METADATA_FILENAME
    metadata_file.write_text(json.dumps(valid_payload), encoding='utf-8')

    from_dir = expression_mapper.ExpressionMapper.from_path(
        model_dir, gnm_version=major_version
    )
    from_file = expression_mapper.ExpressionMapper.from_path(
        model_file, gnm_version=major_version
    )
    self.assertIsNotNone(from_dir.metadata)
    self.assertEqual(from_dir.metadata, from_file.metadata)
    self.assertEqual(
        from_dir.metadata.gnm_shape_version,
        gnm_shape_specs.GNMShapeVersion[f'V{major_version.value}_0'],
    )
    self.assertEqual(
        from_dir.metadata.input_dimension, _SYNTHETIC_INPUT_DIMENSION
    )
    self.assertEqual(
        from_dir.metadata.output_dimension, _SYNTHETIC_OUTPUT_DIMENSION
    )

    mismatched_payload = _valid_metadata_payload(
        gnm_shape_version=f'V{major_version.value}_0',
        output_dimension=_SYNTHETIC_OUTPUT_DIMENSION + 1,
    )
    metadata_file.write_text(json.dumps(mismatched_payload), encoding='utf-8')
    with self.assertRaisesRegex(ValueError, 'output_dimension'):
      expression_mapper.ExpressionMapper.from_path(
          model_dir, gnm_version=major_version
      )

  def test_from_tflite_bytes_validates_explicit_metadata(self):
    major_version = _first_configured_major_version()
    metadata = (
        expression_mapper_metadata.ExpressionMapperMetadata.from_json_dict(
            _valid_metadata_payload(
                gnm_shape_version=f'V{major_version.value}_0',
            )
        )
    )
    mapper = expression_mapper.ExpressionMapper.from_tflite_bytes(
        self.synthetic_tflite,
        gnm_version=major_version,
        metadata=metadata,
    )
    self.assertEqual(mapper.metadata, metadata)

    mismatched_version = cast(
        gnm_specs.GNMMajorVersion,
        types.SimpleNamespace(name='V99', value='99'),
    )
    with self.assertRaisesRegex(ValueError, 'incompatible with requested GNM'):
      expression_mapper.ExpressionMapper.from_tflite_bytes(
          self.synthetic_tflite,
          gnm_version=mismatched_version,
          metadata=metadata,
      )

  def test_validation_errors(self):
    major_version = _first_configured_major_version()
    with self.assertRaises(TypeError):
      cast(Any, expression_mapper.ExpressionMapper.from_remote)()
    with self.assertRaises(TypeError):
      cast(Any, expression_mapper.ExpressionMapper.from_tflite_bytes)(
          self.synthetic_tflite
      )

    for bad_threads in (0, -1):
      with self.assertRaisesRegex(
          ValueError, 'num_threads must be an integer >= 1'
      ):
        expression_mapper.ExpressionMapper.from_tflite_bytes(
            self.synthetic_tflite,
            gnm_version=major_version,
            num_threads=cast(Any, bad_threads),
        )

    with self.assertRaisesRegex(ValueError, 'non-empty'):
      expression_mapper.ExpressionMapper.from_tflite_bytes(
          b'', gnm_version=major_version
      )

    bad_static_batch_4, _ = _build_synthetic_mapper_tflite(batch_size=4)
    with self.assertRaisesRegex(
        ValueError, 'Expected TFLite input batch signature -1'
    ):
      expression_mapper.ExpressionMapper.from_tflite_bytes(
          bad_static_batch_4, gnm_version=major_version
      )

    with self.assertRaisesRegex(
        ValueError, 'exactly 1 input and 1 output tensor'
    ):
      expression_mapper.ExpressionMapper.from_tflite_bytes(
          _export_tflite(
              lambda inputs: (inputs, inputs),
              tf.TensorSpec(shape=[None, 8], dtype=tf.float32),
          ),
          gnm_version=major_version,
      )

    with self.assertRaisesRegex(ValueError, 'Expected 2D TFLite input tensor'):
      expression_mapper.ExpressionMapper.from_tflite_bytes(
          _export_tflite(
              tf.identity,
              tf.TensorSpec(shape=[8], dtype=tf.float32),
          ),
          gnm_version=major_version,
      )

    with self.assertRaisesRegex(ValueError, 'Expected 2D TFLite output tensor'):
      expression_mapper.ExpressionMapper.from_tflite_bytes(
          _export_tflite(
              lambda inputs: tf.reduce_sum(inputs, axis=-1),
              tf.TensorSpec(shape=[None, 8], dtype=tf.float32),
          ),
          gnm_version=major_version,
      )

    with self.assertRaisesRegex(
        ValueError, 'Expected float32 TFLite input tensor'
    ):
      expression_mapper.ExpressionMapper.from_tflite_bytes(
          _export_tflite(
              lambda inputs: tf.cast(inputs, tf.float32),
              tf.TensorSpec(shape=[None, 8], dtype=tf.int32),
          ),
          gnm_version=major_version,
      )

    with self.assertRaisesRegex(
        ValueError, 'Expected float32 TFLite output tensor'
    ):
      expression_mapper.ExpressionMapper.from_tflite_bytes(
          _export_tflite(
              lambda inputs: tf.cast(inputs, tf.int32),
              tf.TensorSpec(shape=[None, 8], dtype=tf.float32),
          ),
          gnm_version=major_version,
      )

    mapper = expression_mapper.ExpressionMapper.from_tflite_bytes(
        self.synthetic_tflite,
        gnm_version=major_version,
    )
    with self.assertRaisesRegex(ValueError, 'at least 1 dimension'):
      mapper(1.0)
    with self.assertRaisesRegex(ValueError, 'Expected GNM expression input'):
      mapper(np.zeros((2, _SYNTHETIC_INPUT_DIMENSION + 1), dtype=np.float32))

  def test_from_remote_loads_and_validates_metadata(self):
    major_version = _first_configured_major_version()
    remote_dir = epath.Path(self.create_tempdir().full_path)
    (remote_dir / catalog.MAPPER_TFLITE_FILENAME).write_bytes(
        self.synthetic_tflite
    )
    metadata_payload = _valid_metadata_payload(
        gnm_shape_version=f'V{major_version.value}_0',
    )
    (remote_dir / expression_mapper_metadata.METADATA_FILENAME).write_text(
        json.dumps(metadata_payload), encoding='utf-8'
    )

    with mock.patch.object(
        expression_mapper.model_loader,
        'resolve_openxr_mapper_dir_from_remote',
        autospec=True,
        return_value=remote_dir,
    ) as mock_resolve:
      mapper = expression_mapper.ExpressionMapper.from_remote(
          major_version,
          source=gnm_shape_specs.GNMRemoteSource.HUGGING_FACE,
          num_threads=2,
          cache_dir='/custom/cache',
          force_download=True,
      )

    mock_resolve.assert_called_once_with(
        major_version,
        source=gnm_shape_specs.GNMRemoteSource.HUGGING_FACE,
        cache_dir='/custom/cache',
        force_download=True,
    )
    self.assertEqual(mapper.gnm_version, major_version)
    self.assertIsNotNone(mapper.metadata)
    self.assertEqual(
        mapper.metadata.gnm_shape_version,
        gnm_shape_specs.GNMShapeVersion[f'V{major_version.value}_0'],
    )

    sample_inputs = np.zeros((3, _SYNTHETIC_INPUT_DIMENSION), dtype=np.float32)
    outputs = mapper(sample_inputs)
    self.assertEqual(outputs.shape, (3, _SYNTHETIC_OUTPUT_DIMENSION))
    self.assertEqual(outputs.dtype, np.float32)
    self.assertTrue(np.all((outputs >= 0.0) & (outputs <= 1.0)))

  def test_from_remote_requires_metadata(self):
    major_version = _first_configured_major_version()
    remote_dir = epath.Path(self.create_tempdir().full_path)
    (remote_dir / catalog.MAPPER_TFLITE_FILENAME).write_bytes(
        self.synthetic_tflite
    )
    with mock.patch.object(
        expression_mapper.model_loader,
        'resolve_openxr_mapper_dir_from_remote',
        autospec=True,
        return_value=remote_dir,
    ):
      with self.assertRaisesRegex(FileNotFoundError, 'metadata.json'):
        expression_mapper.ExpressionMapper.from_remote(major_version)

  def test_from_remote_rejects_unconfigured_major_versions(self):
    unconfigured_versions = _unconfigured_major_versions()
    if not unconfigured_versions:
      self.skipTest('All GNMMajorVersion values have configured mappers.')

    for unconfigured_version in unconfigured_versions:
      with self.subTest(major_version=unconfigured_version.name):
        with self.assertRaisesRegex(
            ValueError,
            'No OpenXR expression mapper release is configured',
        ):
          expression_mapper.ExpressionMapper.from_remote(unconfigured_version)


if __name__ == '__main__':
  absltest.main()
