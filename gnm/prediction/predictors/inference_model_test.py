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

from collections.abc import Callable, Mapping
import dataclasses
from typing import Any, Self
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
from gnm.prediction.predictors import inference_model
from gnm.prediction.predictors.backends import base as backends_base
from gnm.prediction.predictors.metadata import inference_metadata
from gnm.prediction.predictors.metadata import roi_info
import jaxtyping as jt
import numpy as np


class _FakeBackend(backends_base.InferenceBackend):
  """In-memory fake backend recording calls and returning canned outputs."""

  def __init__(
      self,
      outputs_by_signature: Mapping[str, dict[str, np.ndarray]] | None = None,
      path: epath.PathLike | None = None,
      input_specs_by_signature: (
          Mapping[str, Mapping[str, backends_base.ArraySpec]] | None
      ) = None,
      output_specs_by_signature: (
          Mapping[str, Mapping[str, backends_base.ArraySpec]] | None
      ) = None,
      options: backends_base.BackendOptions | None = None,
  ) -> None:
    self.outputs_by_signature = dict(outputs_by_signature or {})
    self.calls: list[tuple[str, dict[str, np.ndarray]]] = []
    self.path = path
    self.input_specs_by_signature = dict(input_specs_by_signature or {})
    self.output_specs_by_signature = dict(output_specs_by_signature or {})
    self.options = options

  @classmethod
  def from_path(
      cls,
      path: epath.PathLike,
      *,
      options: backends_base.BackendOptions | None = None,
  ) -> Self:
    return cls(path=path, options=options)

  def __call__(
      self, inputs: Mapping[str, np.ndarray], *, signature: str
  ) -> dict[str, np.ndarray]:
    self.calls.append((signature, dict(inputs)))
    if signature in self.outputs_by_signature:
      return self.outputs_by_signature[signature]
    return {}

  @property
  def signature_names(self) -> tuple[str, ...]:
    return tuple(self.outputs_by_signature.keys())

  def get_input_spec(
      self, *, signature: str
  ) -> Mapping[str, backends_base.ArraySpec]:
    if signature in self.input_specs_by_signature:
      return self.input_specs_by_signature[signature]
    return {}

  def get_output_spec(
      self, *, signature: str
  ) -> Mapping[str, backends_base.ArraySpec]:
    if signature in self.output_specs_by_signature:
      return self.output_specs_by_signature[signature]
    return {}


@dataclasses.dataclass(frozen=True, kw_only=True)
class _FakeInferenceModel(inference_model.InferenceModel[dict[str, Any]]):

  @property
  def decoder(self) -> Callable[[Mapping[str, np.ndarray]], dict[str, Any]]:
    return lambda raw: {'signature': self.signature, **raw}


class InferenceModelTest(parameterized.TestCase):

  def _make_metadata(self) -> inference_metadata.InferenceMetadata:
    return inference_metadata.InferenceMetadata(
        roi_info=roi_info.ROIInfo(),
        default_signature='sig_a',
        signatures=(
            inference_metadata.SignatureGroup(
                signature_name='sig_a',
                required_arguments=('image',),
            ),
            inference_metadata.SignatureGroup(
                signature_name='sig_b',
                required_arguments=('image', 'extra_arg'),
            ),
        ),
    )

  @parameterized.named_parameters(
      ('metadata_default', 'sig_a', None, 'sig_a'),
      ('explicit_override', 'sig_a', 'sig_b', 'sig_b'),
      ('explicit_without_default', '', 'sig_b', 'sig_b'),
      ('explicit_with_none_default', None, 'sig_b', 'sig_b'),
  )
  def test_from_path_and_metadata_resolves_signature(
      self,
      default_signature: str | None,
      signature: str | None,
      expected: str,
  ):
    base_metadata = self._make_metadata()
    metadata = dataclasses.replace(
        base_metadata,
        default_signature=default_signature,
        signatures=(
            *base_metadata.signatures,
            inference_metadata.SignatureGroup(
                signature_name='serving_default',
                required_arguments=('image',),
            ),
        ),
    )
    checkpoint_dir = self.create_tempdir().full_path
    model = _FakeInferenceModel.from_path_and_metadata(
        checkpoint_dir,
        backend_cls=_FakeBackend,
        metadata=metadata,
        signature=signature,
    )
    self.assertEqual(model.signature, expected)
    self.assertEqual(
        model.available_signatures, ('sig_a', 'sig_b', 'serving_default')
    )
    self.assertIsInstance(model.backend, _FakeBackend)
    self.assertEqual(model.backend.path, checkpoint_dir)

  @parameterized.named_parameters(
      (
          'single_signature_none_default',
          None,
          ('sig_only',),
          None,
          'metadata.default_signature is unset or empty',
      ),
      (
          'single_signature_empty_default',
          '',
          ('sig_only',),
          None,
          'metadata.default_signature is unset or empty',
      ),
      (
          'serving_default_declared_empty_default',
          '',
          ('sig_a', 'serving_default'),
          None,
          'metadata.default_signature is unset or empty',
      ),
      (
          'explicit_empty_string_override',
          'sig_a',
          ('sig_a', 'sig_b'),
          '',
          'signature must be non-empty',
      ),
  )
  def test_from_path_and_metadata_rejects_empty_signature_before_loading(
      self,
      default_signature: str | None,
      signature_names: tuple[str, ...],
      signature: str | None,
      expected_error: str,
  ):
    metadata = inference_metadata.InferenceMetadata(
        roi_info=roi_info.ROIInfo(),
        default_signature=default_signature,
        signatures=tuple(
            inference_metadata.SignatureGroup(
                signature_name=name, required_arguments=('image',)
            )
            for name in signature_names
        ),
    )
    checkpoint_dir = self.create_tempdir().full_path
    with mock.patch.object(
        _FakeBackend, 'from_path', autospec=True, spec_set=True
    ) as from_path:
      with self.assertRaisesRegex(ValueError, expected_error):
        _FakeInferenceModel.from_path_and_metadata(
            checkpoint_dir,
            backend_cls=_FakeBackend,
            metadata=metadata,
            signature=signature,
        )
    from_path.assert_not_called()

  def test_from_path_and_metadata_rejects_unknown_signature_before_loading(
      self,
  ):
    checkpoint_dir = self.create_tempdir().full_path
    with mock.patch.object(
        _FakeBackend, 'from_path', autospec=True, spec_set=True
    ) as from_path:
      with self.assertRaisesRegex(ValueError, 'not found in metadata'):
        _FakeInferenceModel.from_path_and_metadata(
            checkpoint_dir,
            backend_cls=_FakeBackend,
            metadata=self._make_metadata(),
            signature='nonexistent',
        )
    from_path.assert_not_called()

  def test_from_path_and_metadata_forwards_resolved_options(self):
    checkpoint_dir = self.create_tempdir().full_path
    model_with_accelerator = _FakeInferenceModel.from_path_and_metadata(
        checkpoint_dir,
        backend_cls=_FakeBackend,
        metadata=self._make_metadata(),
        accelerator='gpu',
    )
    self.assertIsInstance(model_with_accelerator.backend, _FakeBackend)
    self.assertEqual(
        model_with_accelerator.backend.options,
        backends_base.BackendOptions(accelerator=backends_base.Accelerator.GPU),
    )

    explicit_options = backends_base.BackendOptions(accelerator='gpu')
    model_with_options = _FakeInferenceModel.from_path_and_metadata(
        checkpoint_dir,
        backend_cls=_FakeBackend,
        metadata=self._make_metadata(),
        backend_options=explicit_options,
    )
    self.assertIsInstance(model_with_options.backend, _FakeBackend)
    self.assertEqual(model_with_options.backend.options, explicit_options)

  def test_from_path_and_metadata_rejects_both_accelerator_and_options(self):
    checkpoint_dir = self.create_tempdir().full_path
    with self.assertRaises(ValueError):
      _FakeInferenceModel.from_path_and_metadata(
          checkpoint_dir,
          backend_cls=_FakeBackend,
          metadata=self._make_metadata(),
          accelerator='gpu',
          backend_options=backends_base.BackendOptions(),
      )

  def test_with_signature_shares_backend(self):
    model = _FakeInferenceModel(
        backend=_FakeBackend(),
        metadata=self._make_metadata(),
        signature='sig_a',
    )
    switched = model.with_signature('sig_b')
    self.assertEqual(switched.signature, 'sig_b')
    self.assertIs(switched.backend, model.backend)

  def test_with_signature_rejects_unknown_signature(self):
    model = _FakeInferenceModel(
        backend=_FakeBackend(),
        metadata=self._make_metadata(),
        signature='sig_a',
    )
    with self.assertRaisesRegex(ValueError, 'not found in metadata'):
      model.with_signature('nonexistent')

  def test_init_rejects_image_key_outside_required_arguments(self):
    class _BadImageKeyModel(_FakeInferenceModel):
      image_key = 'rgb'

    with self.assertRaisesRegex(ValueError, 'is not a required argument'):
      _BadImageKeyModel(
          backend=_FakeBackend(),
          metadata=self._make_metadata(),
          signature='sig_a',
      )

  def test_init_fails_when_decoder_fails(self):
    class _BadDecoderModel(_FakeInferenceModel):

      @property
      def decoder(self):
        raise ValueError('bad task metadata')

    with self.assertRaisesRegex(ValueError, 'bad task metadata'):
      _BadDecoderModel(
          backend=_FakeBackend(),
          metadata=self._make_metadata(),
          signature='sig_a',
      )

  @parameterized.named_parameters(
      ('3d_gray', np.zeros((2, 16, 16), dtype=np.uint8)),
      ('rgba_4_channels', np.zeros((2, 16, 16, 4), dtype=np.uint8)),
      ('float32_dtype', np.zeros((2, 16, 16, 3), dtype=np.float32)),
  )
  def test_predict_rejects_invalid_images(self, bad_images: np.ndarray):
    model = _FakeInferenceModel(
        backend=_FakeBackend(),
        metadata=self._make_metadata(),
        signature='sig_a',
    )
    with self.assertRaises(jt.TypeCheckError):
      model.predict(bad_images)

  def test_predict_validates_required_and_duplicate_kwargs(self):
    backend = _FakeBackend(
        outputs_by_signature={
            'sig_b': {'result': np.array([1.0], dtype=np.float32)}
        }
    )
    model = _FakeInferenceModel(
        backend=backend,
        metadata=self._make_metadata(),
        signature='sig_b',
    )
    images = np.zeros((1, 8, 8, 3), dtype=np.uint8)

    with self.assertRaisesRegex(ValueError, 'Missing required arguments'):
      model.predict(images)

    with self.assertRaisesRegex(ValueError, 'must not be duplicated'):
      model.predict(
          images,
          image=images,
          extra_arg=np.ones((1, 2), dtype=np.float32),
      )

    extra = np.ones((1, 2), dtype=np.float32)
    result = model.predict(images, extra_arg=extra)
    self.assertEqual(result['signature'], 'sig_b')
    self.assertLen(backend.calls, 1)
    self.assertEqual(backend.calls[0][0], 'sig_b')
    np.testing.assert_array_equal(backend.calls[0][1]['image'], images)
    np.testing.assert_array_equal(backend.calls[0][1]['extra_arg'], extra)

  def test_required_arguments(self):
    model_a = _FakeInferenceModel(
        backend=_FakeBackend(),
        metadata=self._make_metadata(),
        signature='sig_a',
    )
    self.assertEqual(model_a.required_arguments, ('image',))

    model_b = _FakeInferenceModel(
        backend=_FakeBackend(),
        metadata=self._make_metadata(),
        signature='sig_b',
    )
    self.assertEqual(model_b.required_arguments, ('image', 'extra_arg'))

  def test_input_spec_and_output_spec_forward_signature(self):
    input_specs = {
        'sig_a': {
            'image': backends_base.ArraySpec(
                shape=(None, 16, 16, 3), dtype=np.dtype(np.uint8)
            )
        },
        'sig_b': {
            'image': backends_base.ArraySpec(
                shape=(1, 32, 32, 3), dtype=np.dtype(np.uint8)
            ),
            'extra_arg': backends_base.ArraySpec(
                shape=(1, 2), dtype=np.dtype(np.float32)
            ),
        },
    }
    output_specs = {
        'sig_a': {
            'output_a': backends_base.ArraySpec(
                shape=(None, 10), dtype=np.dtype(np.float32)
            )
        },
        'sig_b': {
            'output_b': backends_base.ArraySpec(
                shape=(1, 20), dtype=np.dtype(np.float32)
            )
        },
    }
    backend = _FakeBackend(
        input_specs_by_signature=input_specs,
        output_specs_by_signature=output_specs,
    )
    model_a = _FakeInferenceModel(
        backend=backend,
        metadata=self._make_metadata(),
        signature='sig_a',
    )
    self.assertEqual(model_a.input_spec, input_specs['sig_a'])
    self.assertEqual(model_a.output_spec, output_specs['sig_a'])

    model_b = model_a.with_signature('sig_b')
    self.assertEqual(model_b.input_spec, input_specs['sig_b'])
    self.assertEqual(model_b.output_spec, output_specs['sig_b'])

  def test_batch_size(self):
    metadata = self._make_metadata()

    # Absent image_key in input_spec returns None.
    model_absent = _FakeInferenceModel(
        backend=_FakeBackend(input_specs_by_signature={'sig_a': {}}),
        metadata=metadata,
        signature='sig_a',
    )
    self.assertIsNone(model_absent.batch_size)

    # Scalar ArraySpec returns None.
    model_scalar = _FakeInferenceModel(
        backend=_FakeBackend(
            input_specs_by_signature={
                'sig_a': {
                    'image': backends_base.ArraySpec(
                        shape=(), dtype=np.dtype(np.uint8)
                    )
                }
            }
        ),
        metadata=metadata,
        signature='sig_a',
    )
    self.assertIsNone(model_scalar.batch_size)

    # Dynamic leading dimension returns None.
    model_dynamic = _FakeInferenceModel(
        backend=_FakeBackend(
            input_specs_by_signature={
                'sig_a': {
                    'image': backends_base.ArraySpec(
                        shape=(None, 8, 8, 3), dtype=np.dtype(np.uint8)
                    )
                }
            }
        ),
        metadata=metadata,
        signature='sig_a',
    )
    self.assertIsNone(model_dynamic.batch_size)

    # Static leading dimension returns that batch size.
    model_static = _FakeInferenceModel(
        backend=_FakeBackend(
            input_specs_by_signature={
                'sig_a': {
                    'image': backends_base.ArraySpec(
                        shape=(1, 8, 8, 3), dtype=np.dtype(np.uint8)
                    )
                }
            }
        ),
        metadata=metadata,
        signature='sig_a',
    )
    self.assertEqual(model_static.batch_size, 1)

  @parameterized.named_parameters(
      ('3d_gray', np.zeros((2, 16, 16), dtype=np.uint8)),
      ('rgba_4_channels', np.zeros((2, 16, 16, 4), dtype=np.uint8)),
      ('float32_dtype', np.zeros((2, 16, 16, 3), dtype=np.float32)),
  )
  def test_run_raw_batch_rejects_invalid_images(self, bad_images: np.ndarray):
    backend = _FakeBackend()
    model = _FakeInferenceModel(
        backend=backend,
        metadata=self._make_metadata(),
        signature='sig_a',
    )
    with self.assertRaises(jt.TypeCheckError):
      model._run_raw_batch(bad_images, {})
    self.assertEmpty(backend.calls)


if __name__ == '__main__':
  absltest.main()
