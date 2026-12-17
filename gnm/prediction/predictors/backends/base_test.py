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

from collections.abc import Mapping
import dataclasses
from typing import Self

from absl.testing import absltest
from etils import epath
from gnm.prediction.predictors.backends import base
import numpy as np


class _FakeBackend(base.InferenceBackend):

  @classmethod
  def from_path(
      cls,
      path: epath.PathLike,
      *,
      options: base.BackendOptions | None = None,
  ) -> Self:
    del path, options
    return cls()

  def __call__(
      self, inputs: Mapping[str, np.ndarray], *, signature: str
  ) -> dict[str, np.ndarray]:
    del inputs, signature
    return {'output': np.zeros((1,), dtype=np.float32)}

  @property
  def signature_names(self) -> tuple[str, ...]:
    return ('serving_default',)

  def get_input_spec(self, *, signature: str) -> Mapping[str, base.ArraySpec]:
    del signature
    return {'image': base.ArraySpec(shape=(None, 4), dtype=np.dtype(np.uint8))}

  def get_output_spec(self, *, signature: str) -> Mapping[str, base.ArraySpec]:
    del signature
    return {'output': base.ArraySpec(shape=(None,), dtype=np.dtype(np.float32))}


class _MissingSignatureNamesBackend(base.InferenceBackend):

  @classmethod
  def from_path(
      cls,
      path: epath.PathLike,
      *,
      options: base.BackendOptions | None = None,
  ) -> Self:
    del path, options
    return cls()

  def __call__(
      self, inputs: Mapping[str, np.ndarray], *, signature: str
  ) -> dict[str, np.ndarray]:
    del inputs, signature
    return {}

  def get_input_spec(self, *, signature: str) -> Mapping[str, base.ArraySpec]:
    del signature
    return {}

  def get_output_spec(self, *, signature: str) -> Mapping[str, base.ArraySpec]:
    del signature
    return {}


class _MissingInputSpecBackend(base.InferenceBackend):

  @classmethod
  def from_path(
      cls,
      path: epath.PathLike,
      *,
      options: base.BackendOptions | None = None,
  ) -> Self:
    del path, options
    return cls()

  def __call__(
      self, inputs: Mapping[str, np.ndarray], *, signature: str
  ) -> dict[str, np.ndarray]:
    del inputs, signature
    return {}

  @property
  def signature_names(self) -> tuple[str, ...]:
    return ()

  def get_output_spec(self, *, signature: str) -> Mapping[str, base.ArraySpec]:
    del signature
    return {}


class _MissingOutputSpecBackend(base.InferenceBackend):

  @classmethod
  def from_path(
      cls,
      path: epath.PathLike,
      *,
      options: base.BackendOptions | None = None,
  ) -> Self:
    del path, options
    return cls()

  def __call__(
      self, inputs: Mapping[str, np.ndarray], *, signature: str
  ) -> dict[str, np.ndarray]:
    del inputs, signature
    return {}

  @property
  def signature_names(self) -> tuple[str, ...]:
    return ()

  def get_input_spec(self, *, signature: str) -> Mapping[str, base.ArraySpec]:
    del signature
    return {}


class BaseBackendTest(absltest.TestCase):

  def test_array_spec_fields_and_equality(self) -> None:
    spec = base.ArraySpec(shape=(None, 4, 4, 3), dtype=np.dtype(np.uint8))
    self.assertEqual(spec.shape, (None, 4, 4, 3))
    self.assertEqual(spec.dtype, np.dtype(np.uint8))
    scalar_spec = base.ArraySpec(shape=(), dtype=np.dtype(np.float32))
    self.assertEqual(scalar_spec.shape, ())
    self.assertEqual(scalar_spec.dtype, np.dtype(np.float32))
    self.assertEqual(
        spec,
        base.ArraySpec(shape=(None, 4, 4, 3), dtype=np.dtype(np.uint8)),
    )
    self.assertNotEqual(spec, scalar_spec)

  def test_array_spec_immutability(self) -> None:
    spec = base.ArraySpec(shape=(), dtype=np.dtype(np.float32))
    with self.assertRaises(dataclasses.FrozenInstanceError):
      setattr(spec, 'shape', (1,))

  def test_cannot_instantiate_incomplete_backend(self) -> None:
    incomplete_classes: tuple[type[base.InferenceBackend], ...] = (
        base.InferenceBackend,
        _MissingSignatureNamesBackend,
        _MissingInputSpecBackend,
        _MissingOutputSpecBackend,
    )
    for incomplete_cls in incomplete_classes:
      with self.assertRaisesRegex(
          TypeError, "Can't instantiate abstract class"
      ):
        incomplete_cls()  # pylint: disable=abstract-class-instantiated

  def test_concrete_subclass_implements_interface(self) -> None:
    model_path = self.create_tempdir().full_path
    backend = _FakeBackend.from_path(model_path)
    self.assertEqual(backend.signature_names, ('serving_default',))
    self.assertEqual(
        backend.get_input_spec(signature='serving_default'),
        {'image': base.ArraySpec(shape=(None, 4), dtype=np.dtype(np.uint8))},
    )
    self.assertEqual(
        backend.get_output_spec(signature='serving_default'),
        {'output': base.ArraySpec(shape=(None,), dtype=np.dtype(np.float32))},
    )
    outputs = backend(
        {'image': np.zeros((1, 4), dtype=np.uint8)},
        signature='serving_default',
    )
    self.assertIn('output', outputs)

  def test_accelerator_and_resolve_accelerator(self) -> None:
    self.assertEqual(base.Accelerator.CPU, 'cpu')
    self.assertEqual(base.Accelerator.GPU, 'gpu')
    self.assertIs(
        base.resolve_accelerator(base.Accelerator.CPU), base.Accelerator.CPU
    )
    self.assertIs(
        base.resolve_accelerator(base.Accelerator.GPU), base.Accelerator.GPU
    )
    self.assertIs(base.resolve_accelerator('cpu'), base.Accelerator.CPU)
    self.assertIs(base.resolve_accelerator('GPU'), base.Accelerator.GPU)
    with self.assertRaisesRegex(ValueError, 'Unsupported accelerator'):
      base.resolve_accelerator('tpu')

  def test_backend_options_normalization_and_immutability(self) -> None:
    default_options = base.BackendOptions()
    self.assertIs(default_options.accelerator, base.Accelerator.CPU)
    gpu_options = base.BackendOptions(accelerator='GPU')
    self.assertIs(gpu_options.accelerator, base.Accelerator.GPU)
    with self.assertRaises(dataclasses.FrozenInstanceError):
      setattr(gpu_options, 'accelerator', base.Accelerator.CPU)
    with self.assertRaisesRegex(ValueError, 'Unsupported accelerator'):
      base.BackendOptions(accelerator='npu')

  def test_resolve_backend_options(self) -> None:
    self.assertIsNone(base.resolve_backend_options())
    shortcut_options = base.resolve_backend_options(accelerator='gpu')
    self.assertEqual(
        shortcut_options, base.BackendOptions(accelerator=base.Accelerator.GPU)
    )
    explicit_options = base.BackendOptions(accelerator='cpu')
    self.assertIs(
        base.resolve_backend_options(backend_options=explicit_options),
        explicit_options,
    )
    with self.assertRaisesRegex(
        ValueError, 'Pass either accelerator or backend_options'
    ):
      base.resolve_backend_options(
          accelerator='cpu', backend_options=explicit_options
      )
    with self.assertRaisesRegex(ValueError, 'Unsupported accelerator'):
      base.resolve_backend_options(accelerator='tpu')


if __name__ == '__main__':
  absltest.main()
