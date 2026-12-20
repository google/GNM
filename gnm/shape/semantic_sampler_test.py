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

"""Tests for GNM identity and expression sampler."""

# pylint: disable=protected-access

import io
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
from gnm import gnm_specs
from gnm.shape import semantic_sampler
import numpy as np

_EXPECTED_EXPRESSION_DIMS_BY_VERSION_VALUE = {'2': 382, '3': 383}
_EXPECTED_IDENTITY_DIM = 253
_EXPRESSION_VERSION_TEST_CASES = [
    (f'v{version.value}', version)
    for version in semantic_sampler._EXPRESSION_DECODER_PATHS
]
_IDENTITY_VERSION_TEST_CASES = [
    (f'v{version.value}', version)
    for version in semantic_sampler._IDENTITY_DECODER_PATHS
]


def _serialize_npz(**arrays: Any) -> bytes:
  """Serializes arrays to in-memory `.npz` bytes."""
  buffer = io.BytesIO()
  np.savez(buffer, **arrays)
  return buffer.getvalue()


def _mock_virtual_file(virtual_path: epath.Path, content: bytes):
  """Returns an `epath.testing.mock_epath` context serving `content`."""

  def _fake_open(original_open, path, mode='r', *args, **kwargs):
    if str(path) == str(virtual_path):
      return io.BytesIO(content)
    return original_open(path, mode, *args, **kwargs)

  return epath.testing.mock_epath(open=_fake_open)


class SamplerTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.expression_samplers = {
        version: semantic_sampler.ExpressionSampler.from_local(version)
        for version in semantic_sampler._EXPRESSION_DECODER_PATHS
    }
    cls.identity_samplers = {
        version: semantic_sampler.IdentitySampler.from_local(version)
        for version in semantic_sampler._IDENTITY_DECODER_PATHS
    }
    cls.expression_sampler = cls.expression_samplers[
        gnm_specs.GNMMajorVersion.V3
    ]
    cls.identity_sampler = cls.identity_samplers[gnm_specs.GNMMajorVersion.V3]

  @parameterized.named_parameters(*_EXPRESSION_VERSION_TEST_CASES)
  def test_expression_sampler_sample_expression(self, version):
    """Tests that ExpressionSampler.from_local samples expected dimensions."""
    num_samples = 3
    expected_dim = _EXPECTED_EXPRESSION_DIMS_BY_VERSION_VALUE[version.value]
    sampler = self.expression_samplers[version]
    generated_expressions = sampler.sample_expression(
        semantic_sampler.Expression.SURPRISE, num_samples
    )
    self.assertEqual(generated_expressions.shape, (num_samples, expected_dim))

  @parameterized.named_parameters(*_EXPRESSION_VERSION_TEST_CASES)
  def test_expression_sampler_blend_expressions(self, version):
    """Tests that ExpressionSampler.from_local blends expected dimensions."""
    expected_dim = _EXPECTED_EXPRESSION_DIMS_BY_VERSION_VALUE[version.value]
    sampler = self.expression_samplers[version]
    class_weights = {
        semantic_sampler.Expression.SURPRISE: 0.5,
        semantic_sampler.Expression.HAPPY: 0.5,
    }
    blended_expression = sampler.blend_expressions(class_weights)
    self.assertEqual(blended_expression.shape, (expected_dim,))

  @parameterized.named_parameters(*_EXPRESSION_VERSION_TEST_CASES)
  def test_expression_sampler_randomize_expressions(self, version):
    """Tests that ExpressionSampler.from_local randomizes expressions."""
    num_samples = 5
    expected_dim = _EXPECTED_EXPRESSION_DIMS_BY_VERSION_VALUE[version.value]
    sampler = self.expression_samplers[version]
    random_expressions = sampler.randomize_expressions(
        num_samples, rng=np.random.default_rng(42)
    )
    self.assertEqual(random_expressions.shape, (num_samples, expected_dim))
    # Mean per-dimension variance across the batch (0 if rows are identical).
    self.assertGreater(np.var(random_expressions, axis=0).mean(), 1e-2)

  @parameterized.named_parameters(*_IDENTITY_VERSION_TEST_CASES)
  def test_identity_sampler_sample_identity(self, version):
    """Tests that IdentitySampler.from_local samples expected dimensions."""
    num_samples = 2
    sampler = self.identity_samplers[version]
    generated_identities = sampler.sample_identity(
        semantic_sampler.Gender.FEMALE,
        semantic_sampler.Ethnicity.MIDDLE_EASTERN,
        num_samples,
    )
    self.assertEqual(
        generated_identities.shape, (num_samples, _EXPECTED_IDENTITY_DIM)
    )

  @parameterized.named_parameters(*_IDENTITY_VERSION_TEST_CASES)
  def test_identity_sampler_blend_identities(self, version):
    """Tests that IdentitySampler.from_local blends expected dimensions."""
    num_samples = 1
    sampler = self.identity_samplers[version]
    gender_weights = {
        semantic_sampler.Gender.FEMALE: 0.5,
        semantic_sampler.Gender.MALE: 0.5,
    }
    ethnicity_weights = {
        semantic_sampler.Ethnicity.MIDDLE_EASTERN: 0.25,
        semantic_sampler.Ethnicity.ASIAN: 0.25,
        semantic_sampler.Ethnicity.WHITE: 0.25,
        semantic_sampler.Ethnicity.BLACK: 0.25,
    }
    blended_identity = sampler.blend_identities(
        gender_weights, ethnicity_weights, num_samples
    )
    self.assertEqual(
        blended_identity.shape, (num_samples, _EXPECTED_IDENTITY_DIM)
    )

  @parameterized.named_parameters(*_IDENTITY_VERSION_TEST_CASES)
  def test_identity_sampler_randomize_identities(self, version):
    """Tests that IdentitySampler.from_local randomizes identities."""
    num_samples = 5
    sampler = self.identity_samplers[version]
    random_identities = sampler.randomize_identities(
        num_samples, rng=np.random.default_rng(42)
    )
    self.assertEqual(
        random_identities.shape, (num_samples, _EXPECTED_IDENTITY_DIM)
    )
    # Mean per-dimension variance across the batch (0 if rows are identical).
    self.assertGreater(np.var(random_identities, axis=0).mean(), 1e-1)

  def test_from_local_rejects_unsupported_expression_versions(self):
    """Tests that ExpressionSampler.from_local rejects unsupported versions."""
    unsupported = [
        version
        for version in gnm_specs.GNMMajorVersion
        if version not in semantic_sampler._EXPRESSION_DECODER_PATHS
    ]
    if not unsupported:
      self.skipTest('All GNMMajorVersion values are configured.')
    for version in unsupported:
      with self.subTest(version=version):
        with self.assertRaises(ValueError):
          semantic_sampler.ExpressionSampler.from_local(version)

  def test_from_local_rejects_unsupported_identity_versions(self):
    """Tests that IdentitySampler.from_local rejects unsupported versions."""
    unsupported = [
        version
        for version in gnm_specs.GNMMajorVersion
        if version not in semantic_sampler._IDENTITY_DECODER_PATHS
    ]
    if not unsupported:
      self.skipTest('All GNMMajorVersion values are configured.')
    for version in unsupported:
      with self.subTest(version=version):
        with self.assertRaises(ValueError):
          semantic_sampler.IdentitySampler.from_local(version)

  def test_identity_sampler_from_custom_file_uses_decoder_latent_dim(self):
    """Tests that IdentitySampler reads latent_dim from custom .npz decoders."""
    latent_dim = 8
    condition_dim = 6
    output_dim = 4
    model_bytes = _serialize_npz(
        latent_dim=latent_dim,
        condition_dim=condition_dim,
        activations=np.array(['linear']),
        kernel_0=np.ones((latent_dim + condition_dim, output_dim), np.float32),
        bias_0=np.zeros(output_dim, dtype=np.float32),
    )
    virtual_path = epath.Path('/virtual/custom_identity.npz')
    with _mock_virtual_file(virtual_path, model_bytes):
      sampler = semantic_sampler.IdentitySampler.from_custom_file(virtual_path)
    rng = np.random.default_rng(0)
    self.assertEqual(
        sampler.sample_identity(
            semantic_sampler.Gender.FEMALE,
            semantic_sampler.Ethnicity.ASIAN,
            num_samples=2,
            rng=rng,
        ).shape,
        (2, output_dim),
    )
    self.assertEqual(
        sampler.blend_identities(
            {semantic_sampler.Gender.FEMALE: 1.0},
            {semantic_sampler.Ethnicity.WHITE: 1.0},
            num_samples=3,
            rng=rng,
        ).shape,
        (3, output_dim),
    )
    self.assertEqual(
        sampler.randomize_identities(num_samples=2, rng=rng).shape,
        (2, output_dim),
    )

  def test_identity_sampler_rejects_mismatched_condition_dim(self):
    """Tests that IdentitySampler validates condition_dim on load."""
    model_bytes = _serialize_npz(
        latent_dim=8,
        condition_dim=5,
        activations=np.array(['linear']),
        kernel_0=np.ones((13, 4), dtype=np.float32),
        bias_0=np.zeros(4, dtype=np.float32),
    )
    virtual_path = epath.Path('/virtual/bad_condition_dim.npz')
    with _mock_virtual_file(virtual_path, model_bytes):
      with self.assertRaisesRegex(ValueError, 'condition_dim'):
        semantic_sampler.IdentitySampler.from_custom_file(virtual_path)

  def test_from_custom_file_loads_samplers(self):
    """Tests that from_custom_file loads expression and identity samplers."""
    expression_sampler = semantic_sampler.ExpressionSampler.from_custom_file(
        semantic_sampler._EXPRESSION_DECODER_PATHS[gnm_specs.GNMMajorVersion.V3]
    )
    identity_sampler = semantic_sampler.IdentitySampler.from_custom_file(
        semantic_sampler._IDENTITY_DECODER_PATHS[gnm_specs.GNMMajorVersion.V3]
    )
    self.assertEqual(
        expression_sampler.sample_expression(
            semantic_sampler.Expression.HAPPY, 1
        ).shape,
        (1, _EXPECTED_EXPRESSION_DIMS_BY_VERSION_VALUE['3']),
    )
    self.assertEqual(
        identity_sampler.sample_identity(
            semantic_sampler.Gender.FEMALE,
            semantic_sampler.Ethnicity.ASIAN,
            1,
        ).shape,
        (1, _EXPECTED_IDENTITY_DIM),
    )

  def test_deterministic_sampling(self):
    """Tests that sampling with an explicit RNG is deterministic."""
    # Test ExpressionSampler
    class_label = semantic_sampler.Expression.HAPPY
    seed = 42

    rng1 = np.random.default_rng(seed)
    expr1 = self.expression_sampler.sample_expression(class_label, rng=rng1)

    rng2 = np.random.default_rng(seed)
    expr2 = self.expression_sampler.sample_expression(class_label, rng=rng2)

    np.testing.assert_array_equal(expr1, expr2)
    np.testing.assert_array_equal(
        self.expression_sampler.randomize_expressions(
            3, rng=np.random.default_rng(seed)
        ),
        self.expression_sampler.randomize_expressions(
            3, rng=np.random.default_rng(seed)
        ),
    )

    # Test IdentitySampler
    gender = semantic_sampler.Gender.MALE
    ethnicity = semantic_sampler.Ethnicity.ASIAN

    rng3 = np.random.default_rng(seed)
    ident1 = self.identity_sampler.sample_identity(gender, ethnicity, rng=rng3)

    rng4 = np.random.default_rng(seed)
    ident2 = self.identity_sampler.sample_identity(gender, ethnicity, rng=rng4)

    np.testing.assert_array_equal(ident1, ident2)
    np.testing.assert_array_equal(
        self.identity_sampler.randomize_identities(
            3, rng=np.random.default_rng(seed)
        ),
        self.identity_sampler.randomize_identities(
            3, rng=np.random.default_rng(seed)
        ),
    )

  def test_non_deterministic_sampling(self):
    """Tests that sampling without an explicit RNG is non-deterministic."""
    # Test ExpressionSampler
    class_label = semantic_sampler.Expression.HAPPY
    expr1 = self.expression_sampler.sample_expression(class_label, rng=None)
    expr2 = self.expression_sampler.sample_expression(class_label, rng=None)
    self.assertFalse(np.array_equal(expr1, expr2))
    self.assertFalse(
        np.array_equal(
            self.expression_sampler.randomize_expressions(3, rng=None),
            self.expression_sampler.randomize_expressions(3, rng=None),
        )
    )

    # Test IdentitySampler
    gender = semantic_sampler.Gender.MALE
    ethnicity = semantic_sampler.Ethnicity.ASIAN
    ident1 = self.identity_sampler.sample_identity(gender, ethnicity, rng=None)
    ident2 = self.identity_sampler.sample_identity(gender, ethnicity, rng=None)
    self.assertFalse(np.array_equal(ident1, ident2))
    self.assertFalse(
        np.array_equal(
            self.identity_sampler.randomize_identities(3, rng=None),
            self.identity_sampler.randomize_identities(3, rng=None),
        )
    )

  def test_to_categorical_encodes_valid_indices(self):
    """Tests that _to_categorical encodes valid indices as float32 one-hot."""
    result = semantic_sampler._to_categorical([0, 2, 1], num_classes=3)
    np.testing.assert_array_equal(
        result, np.eye(3, dtype=np.float32)[[0, 2, 1]]
    )

  @parameterized.named_parameters(
      ('zero_classes', [0], 0),
      ('index_equals_num_classes', [3], 3),
      ('negative_index', [-1], 3),
  )
  def test_to_categorical_rejects_invalid_inputs(self, indices, num_classes):
    """Tests that _to_categorical raises ValueError on invalid inputs."""
    with self.assertRaises(ValueError):
      semantic_sampler._to_categorical(indices, num_classes=num_classes)

  def test_mlp_decoder_decodes_byte_activations(self):
    """Tests that _MlpDecoder loads via epath and decodes byte activations."""
    model_bytes = _serialize_npz(
        latent_dim=2,
        condition_dim=1,
        activations=np.array([b'relu', b'linear']),
        kernel_0=np.ones((3, 2), dtype=np.float32),
        bias_0=np.array([-10.0, 1.0], dtype=np.float32),
        kernel_1=np.eye(2, dtype=np.float32),
        bias_1=np.zeros(2, dtype=np.float32),
    )
    virtual_path = epath.Path('/virtual/valid_bytes.npz')
    with _mock_virtual_file(virtual_path, model_bytes):
      decoder = semantic_sampler._MlpDecoder(virtual_path)
    output = decoder.predict(
        [np.ones((1, 2), dtype=np.float32), np.ones((1, 1), dtype=np.float32)]
    )
    np.testing.assert_allclose(output, [[0.0, 4.0]])

  def test_mlp_decoder_casts_float64_weights_to_float32(self):
    """Tests that _MlpDecoder casts float64 weights to float32."""
    model_bytes = _serialize_npz(
        latent_dim=2,
        condition_dim=1,
        activations=np.array(['linear']),
        kernel_0=np.ones((3, 2), dtype=np.float64),
        bias_0=np.zeros(2, dtype=np.float64),
    )
    virtual_path = epath.Path('/virtual/float64.npz')
    with _mock_virtual_file(virtual_path, model_bytes):
      float64_output = semantic_sampler._MlpDecoder(virtual_path).predict(
          [np.ones((1, 2), dtype=np.float32), np.ones((1, 1), dtype=np.float32)]
      )
    self.assertEqual(float64_output.dtype, np.float32)

  def test_mlp_decoder_rejects_non_npz_archive(self):
    """Tests that _MlpDecoder rejects non-zip files such as legacy .h5 files."""
    virtual_path = epath.Path('/virtual/legacy.h5')
    with _mock_virtual_file(virtual_path, b'\x89HDF\r\n\x1a\n'):
      with self.assertRaisesRegex(
          ValueError, 'Expected an .npz decoder archive'
      ):
        semantic_sampler._MlpDecoder(virtual_path)

  @parameterized.named_parameters(
      (
          'unsupported_activation',
          dict(
              latent_dim=2,
              condition_dim=1,
              activations=np.array(['tanh']),
              kernel_0=np.ones((3, 2), dtype=np.float32),
              bias_0=np.zeros(2, dtype=np.float32),
          ),
      ),
      (
          'mismatched_input_dim',
          dict(
              latent_dim=10,
              condition_dim=1,
              activations=np.array(['linear']),
              kernel_0=np.ones((3, 2), dtype=np.float32),
              bias_0=np.zeros(2, dtype=np.float32),
          ),
      ),
      (
          'empty_layers',
          dict(
              latent_dim=2,
              condition_dim=1,
              activations=np.array([], dtype=str),
          ),
      ),
      (
          'complex_weights',
          dict(
              latent_dim=2,
              condition_dim=1,
              activations=np.array(['relu']),
              kernel_0=np.ones((3, 2), dtype=np.complex64),
              bias_0=np.zeros(2, dtype=np.float32),
          ),
      ),
  )
  def test_mlp_decoder_rejects_invalid_schema(self, model_arrays):
    """Tests that _MlpDecoder raises ValueError on invalid archive schemas."""
    model_bytes = _serialize_npz(**model_arrays)
    virtual_path = epath.Path('/virtual/invalid.npz')
    with _mock_virtual_file(virtual_path, model_bytes):
      with self.assertRaises(ValueError):
        semantic_sampler._MlpDecoder(virtual_path)


if __name__ == '__main__':
  absltest.main()
