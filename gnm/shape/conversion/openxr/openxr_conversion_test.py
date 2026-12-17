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

"""Unit tests for OpenXRConversion."""

from collections.abc import Sequence
from concurrent import futures
import json
from typing import Any, cast
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
from gnm import gnm_specs
from gnm.shape import gnm_numpy
from gnm.shape import gnm_shape_specs
from gnm.shape.conversion.openxr import openxr_conversion
from gnm.shape.conversion.openxr.pca_to_openxr import catalog
from gnm.shape.conversion.openxr.pca_to_openxr import expression_mapper
from gnm.shape.conversion.openxr.pca_to_openxr import expression_mapper_metadata
from gnm.shape.conversion.openxr.pca_to_openxr import eye_look_converter
import numpy as np
import tensorflow as tf

_SYNTHETIC_INPUT_DIMENSION = 16
_SYNTHETIC_OUTPUT_DIMENSION = 8
# Synthetic mapper output names in a non-Khronos order, so the tests check that
# `pca_to_openxr` finds the eye parameters by name.
_SYNTHETIC_EYE_OUTPUT_EXPRESSION_NAMES = (
    'jaw_drop',
    'eyes_look_up_r',
    'eyes_closed_l',
    'eyes_look_right_l',
    'eyes_look_down_r',
    'eyes_look_left_l',
    'eyes_closed_r',
    'eyes_look_up_l',
    'eyes_look_left_r',
    'eyes_look_down_l',
    'eyes_look_right_r',
    'tongue_out',
)
_CONFIGURED_VERSION_TEST_CASES = [
    (f'v{spec.version.value}', spec.version)
    for spec in catalog.list_openxr_expression_mapper_specs()
]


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


def _write_synthetic_mapper_bundle(
    bundle_dir: epath.Path,
    *,
    major_version: gnm_specs.GNMMajorVersion,
    input_dimension: int,
    output_dimension: int,
    output_expression_names: Sequence[str] | None = None,
) -> np.ndarray:
  """Writes a synthetic `.tflite` and `metadata.json` into `bundle_dir`.

  Args:
    bundle_dir: Directory to write the mapper bundle into.
    major_version: GNM major version recorded in `metadata.json`.
    input_dimension: Mapper input dimension.
    output_dimension: Mapper output dimension.
    output_expression_names: Optional output expression names recorded in
      `metadata.json`. When `None`, uses `openxr_<index>` names.

  Returns:
    Weights of the synthetic linear mapper, shape
    `(input_dimension, output_dimension)`.
  """
  tflite_bytes, weights = _build_synthetic_tflite(
      input_dimension=input_dimension,
      output_dimension=output_dimension,
  )
  (bundle_dir / catalog.MAPPER_TFLITE_FILENAME).write_bytes(tflite_bytes)
  metadata_payload = {
      'gnm_shape_version': f'V{major_version.value}_0',
      'gnm_shape_variant': 'HEAD',
      'input_dimension': input_dimension,
      'output_dimension': output_dimension,
      'input_expression_names': [f'pca_{i}' for i in range(input_dimension)],
      'output_expression_names': (
          list(output_expression_names)
          if output_expression_names is not None
          else [f'openxr_{i}' for i in range(output_dimension)]
      ),
  }
  (bundle_dir / expression_mapper_metadata.METADATA_FILENAME).write_text(
      json.dumps(metadata_payload), encoding='utf-8'
  )
  return weights


class _LinearClippedModule(tf.Module):
  """Deterministic linear+clipped-ReLU `tf.Module` for test FlatBuffers."""

  def __init__(self, weights: np.ndarray):
    super().__init__()
    self._weights = tf.constant(weights, dtype=tf.float32)

  @tf.function
  def forward(self, inputs: tf.Tensor) -> tf.Tensor:
    return tf.clip_by_value(tf.matmul(inputs, self._weights), 0.0, 1.0)


def _build_synthetic_tflite(
    input_dimension: int,
    output_dimension: int = _SYNTHETIC_OUTPUT_DIMENSION,
) -> tuple[bytes, np.ndarray]:
  """Builds a deterministic linear+clipped-ReLU TFLite FlatBuffer in memory."""
  random_generator = np.random.default_rng(
      seed=input_dimension * 31 + output_dimension
  )
  weights = random_generator.normal(
      scale=0.1,
      size=(input_dimension, output_dimension),
  ).astype(np.float32)
  module = _LinearClippedModule(weights)
  concrete_fn = module.forward.get_concrete_function(
      tf.TensorSpec(shape=[None, input_dimension], dtype=tf.float32)
  )
  converter = tf.lite.TFLiteConverter.from_concrete_functions(
      [concrete_fn], module
  )
  return bytes(converter.convert()), weights


class OpenXRConversionTest(parameterized.TestCase):

  @parameterized.named_parameters(_CONFIGURED_VERSION_TEST_CASES)
  def test_custom_model_path_lazy_and_concurrent_loading(
      self, major_version: gnm_specs.GNMMajorVersion
  ):
    model_dir = epath.Path(self.create_tempdir().full_path)
    weights = _write_synthetic_mapper_bundle(
        model_dir,
        major_version=major_version,
        input_dimension=_SYNTHETIC_INPUT_DIMENSION,
        output_dimension=_SYNTHETIC_OUTPUT_DIMENSION,
    )

    with (
        mock.patch.object(
            expression_mapper.ExpressionMapper,
            'from_path',
            wraps=expression_mapper.ExpressionMapper.from_path,
        ) as mock_from_path,
        mock.patch.object(
            gnm_numpy.GNM,
            'from_remote',
            autospec=True,
        ) as mock_from_remote,
    ):
      conversion = openxr_conversion.OpenXRConversion.from_remote(
          major_version,
          model_path=model_dir,
          num_threads=2,
      )
      self.assertEqual(conversion.gnm_version, major_version)
      mock_from_path.assert_not_called()

      random_generator = np.random.default_rng(seed=11)
      batch_input = random_generator.normal(
          size=(5, _SYNTHETIC_INPUT_DIMENSION)
      ).astype(np.float32)
      expected = np.clip(batch_input @ weights, 0.0, 1.0)
      with futures.ThreadPoolExecutor(max_workers=4) as executor:
        results = list(
            executor.map(
                lambda _: conversion.pca_to_openxr(batch_input), range(8)
            )
        )
      for result in results:
        np.testing.assert_allclose(result, expected, atol=1e-5)
      mock_from_path.assert_called_once_with(
          model_dir,
          gnm_version=major_version,
          num_threads=2,
      )
      mock_from_remote.assert_not_called()

      unbatched = conversion.pca_to_openxr(batch_input[0])
      self.assertEqual(unbatched.shape, (_SYNTHETIC_OUTPUT_DIMENSION,))
      np.testing.assert_allclose(unbatched, expected[0], atol=1e-5)

      with self.assertRaisesRegex(
          ValueError, 'Expected GNM expression input with trailing dimension'
      ):
        conversion.pca_to_openxr(
            np.zeros((2, _SYNTHETIC_INPUT_DIMENSION + 1), dtype=np.float32)
        )

  def test_from_remote_forwards_source_and_cache_options(self):
    major_version = _first_configured_major_version()
    remote_dir = epath.Path(self.create_tempdir().full_path)
    weights = _write_synthetic_mapper_bundle(
        remote_dir,
        major_version=major_version,
        input_dimension=_SYNTHETIC_INPUT_DIMENSION,
        output_dimension=_SYNTHETIC_OUTPUT_DIMENSION,
    )
    with mock.patch.object(
        expression_mapper.model_loader,
        'resolve_openxr_mapper_dir_from_remote',
        autospec=True,
        return_value=remote_dir,
    ) as mock_resolve:
      conversion = openxr_conversion.OpenXRConversion.from_remote(
          major_version,
          source=gnm_shape_specs.GNMRemoteSource.KAGGLE,
          num_threads=2,
          cache_dir='/custom/cache',
          force_download=True,
      )
      mock_resolve.assert_not_called()
      inputs = np.ones((2, _SYNTHETIC_INPUT_DIMENSION), dtype=np.float32)
      outputs = conversion.pca_to_openxr(inputs)

    mock_resolve.assert_called_once_with(
        major_version,
        source=gnm_shape_specs.GNMRemoteSource.KAGGLE,
        cache_dir='/custom/cache',
        force_download=True,
    )
    np.testing.assert_allclose(
        outputs, np.clip(inputs @ weights, 0.0, 1.0), atol=1e-5
    )

    with mock.patch.object(
        expression_mapper.model_loader,
        'resolve_openxr_mapper_dir_from_remote',
        autospec=True,
        return_value=remote_dir,
    ) as mock_positional_resolve:
      positional_conversion = openxr_conversion.OpenXRConversion(
          major_version,
          gnm_shape_specs.GNMRemoteSource.HUGGING_FACE,
      )
      _ = positional_conversion.pca_to_openxr(inputs)
    mock_positional_resolve.assert_called_once_with(
        major_version,
        source=gnm_shape_specs.GNMRemoteSource.HUGGING_FACE,
        cache_dir=None,
        force_download=False,
    )

  def test_unconfigured_major_version_raises(self):
    unconfigured_versions = _unconfigured_major_versions()
    if not unconfigured_versions:
      self.skipTest('All GNMMajorVersion values have configured mappers.')

    for major_version in unconfigured_versions:
      with self.subTest(major_version=major_version.name):
        conversion = openxr_conversion.OpenXRConversion.from_remote(
            major_version
        )
        with self.assertRaisesRegex(
            ValueError,
            'No OpenXR expression mapper release is configured',
        ):
          conversion.pca_to_openxr(
              np.zeros((1, _SYNTHETIC_INPUT_DIMENSION), dtype=np.float32)
          )

  def test_validation_errors(self):
    major_version = _first_configured_major_version()
    with self.assertRaises(TypeError):
      cast(Any, openxr_conversion.OpenXRConversion)()
    with self.assertRaises(TypeError):
      cast(Any, openxr_conversion.OpenXRConversion.from_remote)()

    for bad_threads in (0, -2):
      with self.assertRaisesRegex(
          ValueError, 'num_threads must be an integer >= 1'
      ):
        openxr_conversion.OpenXRConversion.from_remote(
            major_version,
            num_threads=cast(Any, bad_threads),
        )

    with (
        mock.patch.object(
            expression_mapper.ExpressionMapper,
            'from_remote',
            wraps=expression_mapper.ExpressionMapper.from_remote,
        ) as mock_mapper_from_remote,
        mock.patch.object(
            gnm_numpy.GNM,
            'from_remote',
            wraps=gnm_numpy.GNM.from_remote,
        ) as mock_from_remote,
    ):
      conversion = openxr_conversion.OpenXRConversion.from_remote(major_version)
      with self.assertRaisesRegex(ValueError, 'at least 1 dimension'):
        conversion.openxr_to_pca(0.5)
      mock_from_remote.assert_not_called()

      with self.assertRaisesRegex(ValueError, 'at least 1 dimension'):
        conversion.pca_to_openxr(0.5)
      mock_mapper_from_remote.assert_not_called()

  def test_pca_to_openxr_with_eye_rotations(self):
    major_version = _first_configured_major_version()
    model_dir = epath.Path(self.create_tempdir().full_path)
    weights = _write_synthetic_mapper_bundle(
        model_dir,
        major_version=major_version,
        input_dimension=_SYNTHETIC_INPUT_DIMENSION,
        output_dimension=len(_SYNTHETIC_EYE_OUTPUT_EXPRESSION_NAMES),
        output_expression_names=_SYNTHETIC_EYE_OUTPUT_EXPRESSION_NAMES,
    )
    conversion = openxr_conversion.OpenXRConversion.from_remote(
        major_version, model_path=model_dir
    )
    random_generator = np.random.default_rng(seed=5)
    expression = random_generator.normal(
        size=(2, 3, _SYNTHETIC_INPUT_DIMENSION)
    ).astype(np.float32)
    left_eye_rotation = random_generator.uniform(-0.4, 0.4, size=(2, 3, 3))
    right_eye_rotation = random_generator.uniform(-0.4, 0.4, size=(2, 3, 3))

    without_eyes = conversion.pca_to_openxr(expression)
    with mock.patch.object(
        eye_look_converter,
        'EyeLookConverter',
        wraps=eye_look_converter.EyeLookConverter,
    ) as mock_eye_look_converter:
      with_eyes = conversion.pca_to_openxr(
          expression,
          left_eye_rotation=left_eye_rotation,
          right_eye_rotation=right_eye_rotation,
      )
      with_eyes_again = conversion.pca_to_openxr(
          expression,
          left_eye_rotation=left_eye_rotation,
          right_eye_rotation=right_eye_rotation,
      )
    mock_eye_look_converter.assert_called_once_with(
        _SYNTHETIC_EYE_OUTPUT_EXPRESSION_NAMES
    )
    np.testing.assert_array_equal(with_eyes_again, with_eyes)

    np.testing.assert_allclose(
        without_eyes, np.clip(expression @ weights, 0.0, 1.0), atol=1e-5
    )
    self.assertEqual(
        with_eyes.shape, (2, 3, len(_SYNTHETIC_EYE_OUTPUT_EXPRESSION_NAMES))
    )
    self.assertEqual(with_eyes.dtype, np.float32)
    np.testing.assert_allclose(
        with_eyes,
        eye_look_converter.EyeLookConverter(
            _SYNTHETIC_EYE_OUTPUT_EXPRESSION_NAMES
        )(without_eyes, left_eye_rotation, right_eye_rotation),
        atol=1e-6,
    )
    self.assertFalse(np.allclose(with_eyes, without_eyes))

    with self.assertRaisesRegex(
        ValueError, r'left_eye_rotation must have shape \(2, 3, 3\)'
    ):
      conversion.pca_to_openxr(
          expression,
          left_eye_rotation=left_eye_rotation[0],
          right_eye_rotation=right_eye_rotation,
      )

  def test_pca_to_openxr_eye_rotations_missing_eye_names_raises(self):
    major_version = _first_configured_major_version()
    model_dir = epath.Path(self.create_tempdir().full_path)
    _write_synthetic_mapper_bundle(
        model_dir,
        major_version=major_version,
        input_dimension=_SYNTHETIC_INPUT_DIMENSION,
        output_dimension=_SYNTHETIC_OUTPUT_DIMENSION,
    )
    conversion = openxr_conversion.OpenXRConversion.from_remote(
        major_version, model_path=model_dir
    )
    with self.assertRaisesRegex(
        ValueError, 'expression_names is missing OpenXR eye expressions'
    ):
      conversion.pca_to_openxr(
          np.zeros(_SYNTHETIC_INPUT_DIMENSION),
          left_eye_rotation=np.zeros(3),
          right_eye_rotation=np.zeros(3),
      )

  def test_pca_to_openxr_eye_rotations_without_metadata_raises(self):
    major_version = _first_configured_major_version()
    tflite_bytes, weights = _build_synthetic_tflite(
        input_dimension=_SYNTHETIC_INPUT_DIMENSION,
        output_dimension=len(_SYNTHETIC_EYE_OUTPUT_EXPRESSION_NAMES),
    )
    mapper = expression_mapper.ExpressionMapper.from_tflite_bytes(
        tflite_bytes, gnm_version=major_version
    )
    expression = np.ones(_SYNTHETIC_INPUT_DIMENSION, dtype=np.float32)
    with mock.patch.object(
        expression_mapper.ExpressionMapper,
        'from_path',
        autospec=True,
        return_value=mapper,
    ):
      conversion = openxr_conversion.OpenXRConversion.from_remote(
          major_version, model_path=self.create_tempdir().full_path
      )
      np.testing.assert_allclose(
          conversion.pca_to_openxr(expression),
          np.clip(expression @ weights, 0.0, 1.0),
          atol=1e-5,
      )
      with (
          mock.patch.object(
              expression_mapper.ExpressionMapper, '__call__', autospec=True
          ) as mock_call,
          self.assertRaisesRegex(ValueError, 'metadata.json'),
      ):
        conversion.pca_to_openxr(
            expression,
            left_eye_rotation=np.zeros(3),
            right_eye_rotation=np.zeros(3),
        )
    mock_call.assert_not_called()

  @parameterized.named_parameters(
      ('left_batch', np.zeros((3, 3)), np.zeros((2, 3)), 'left_eye_rotation'),
      ('right_batch', np.zeros((2, 3)), np.zeros(3), 'right_eye_rotation'),
      (
          'left_trailing',
          np.zeros((2, 4)),
          np.zeros((2, 3)),
          'left_eye_rotation',
      ),
  )
  def test_pca_to_openxr_bad_rotation_shape_raises_before_loading(
      self, left_eye_rotation, right_eye_rotation, argument_name
  ):
    with mock.patch.object(
        expression_mapper.ExpressionMapper, 'from_remote', autospec=True
    ) as mock_from_remote:
      conversion = openxr_conversion.OpenXRConversion.from_remote(
          _first_configured_major_version()
      )
      with self.assertRaisesRegex(
          ValueError,
          rf'{argument_name} must have shape \(2, 3\) to match expression',
      ):
        conversion.pca_to_openxr(
            np.zeros((2, _SYNTHETIC_INPUT_DIMENSION)),
            left_eye_rotation=left_eye_rotation,
            right_eye_rotation=right_eye_rotation,
        )
    mock_from_remote.assert_not_called()

  @parameterized.named_parameters(
      ('left_only', np.zeros(3), None),
      ('right_only', None, np.zeros(3)),
  )
  def test_pca_to_openxr_single_eye_rotation_raises(
      self, left_eye_rotation, right_eye_rotation
  ):
    with mock.patch.object(
        expression_mapper.ExpressionMapper, 'from_remote', autospec=True
    ) as mock_from_remote:
      conversion = openxr_conversion.OpenXRConversion.from_remote(
          _first_configured_major_version()
      )
      with self.assertRaisesRegex(ValueError, 'must be given together'):
        conversion.pca_to_openxr(
            np.zeros(_SYNTHETIC_INPUT_DIMENSION),
            left_eye_rotation=left_eye_rotation,
            right_eye_rotation=right_eye_rotation,
        )
    mock_from_remote.assert_not_called()


if __name__ == '__main__':
  absltest.main()
