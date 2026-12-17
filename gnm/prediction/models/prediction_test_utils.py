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

"""Test utilities and fake checkpoint generators for prediction tests."""

import contextlib
import json
import tempfile
import types
from typing import Self
from unittest import mock

from absl.testing import parameterized
from etils import epath
from gnm import gnm_specs
from gnm.prediction.models import catalog

from gnm.prediction.models import model_loader
from gnm.prediction.models import test_versions
from gnm.prediction.predictors.backends import base as backends_base
from gnm.shape import gnm_shape_specs
from gnm.shape import gnm_shape_specs_utils
import tensorflow as tf


def create_fake_landmark_tflite_dir(
    root_dir: epath.PathLike,
    *,
    signature: str = 'face_dense_599',
    num_landmarks: int = 16,
    roi_size: tuple[int, int] = (32, 32),
    static_batch_size: int | None = 1,
) -> epath.Path:
  """Writes a minimal `.tflite` + flat landmark `metadata.json` in `root_dir`.

  Args:
    root_dir: Destination directory where `model.tflite` and `metadata.json` are
      placed.
    signature: Name of the primary landmark prediction signature.
    num_landmarks: Number of fake landmarks predicted by the model.
    roi_size: `(width, height)` of the expected ROI tensor.
    static_batch_size: Static batch dimension for TFLite conversion.

  Returns:
    Resolved `epath.Path` to `root_dir`.
  """
  resolved_dir = epath.Path(root_dir)
  resolved_dir.mkdir(parents=True, exist_ok=True)
  roi_width, roi_height = roi_size

  module = _FakeLandmarkModule(num_landmarks)
  predict_fn = module.predict.get_concrete_function(
      tf.TensorSpec(
          [static_batch_size, roi_height, roi_width, 3],
          tf.uint8,
          name='image',
      )
  )

  with tempfile.TemporaryDirectory() as temp_dir:
    temp_saved_model = epath.Path(temp_dir) / 'saved_model'
    signature_map = {signature: predict_fn, 'serving_default': predict_fn}
    tf.saved_model.save(
        module,
        str(temp_saved_model),
        signatures=signature_map,
    )
    converter = tf.lite.TFLiteConverter.from_saved_model(
        str(temp_saved_model),
        signature_keys=list(signature_map.keys()),
    )
    tflite_model = converter.convert()

  (resolved_dir / 'model.tflite').write_bytes(tflite_model)

  metadata = _build_fake_landmark_metadata(
      signature_names=tuple(signature_map.keys()),
      default_signature=signature,
      roi_size=roi_size,
  )
  (resolved_dir / 'metadata.json').write_text(
      json.dumps(metadata, indent=2), encoding='utf-8'
  )
  return resolved_dir


def create_fake_gmr_tflite_dir(
    root_dir: epath.PathLike,
    *,
    gnm_version: gnm_shape_specs.GNMShapeVersion = (
        test_versions.GMR_SHAPE_VERSION
    ),
    gnm_variant: gnm_shape_specs.GNMShapeVariant = (
        gnm_shape_specs.GNMShapeVariant.HEAD
    ),
    roi_size: tuple[int, int] = (64, 64),
    prefixed_output_keys: bool = True,
    static_batch_size: int | None = None,
) -> epath.Path:
  """Writes a minimal GMR `.tflite` + `InferenceMetadata` `metadata.json`.

  Args:
    root_dir: Destination directory where `model.tflite` and `metadata.json` are
      placed.
    gnm_version: Target `GNMShapeVersion` identifier.
    gnm_variant: Target `GNMShapeVariant` identifier.
    roi_size: `(width, height)` of the expected ROI tensor.
    prefixed_output_keys: Whether exported output tensor keys carry the `'gmr.'`
      prefix.
    static_batch_size: Static batch dimension for TFLite conversion, or `None`
      for a dynamic leading batch axis.

  Returns:
    Resolved `epath.Path` to `root_dir`.
  """
  resolved_dir = epath.Path(root_dir)
  resolved_dir.mkdir(parents=True, exist_ok=True)
  prefix = 'gmr.' if prefixed_output_keys else ''
  module = _FakeGMRModule(prefix)
  signature_map = _build_fake_gmr_signatures(
      module, roi_size=roi_size, batch_size=static_batch_size
  )

  with tempfile.TemporaryDirectory() as temp_dir:
    temp_saved_model = epath.Path(temp_dir) / 'saved_model'
    tf.saved_model.save(
        module,
        str(temp_saved_model),
        signatures=signature_map,
    )
    converter = tf.lite.TFLiteConverter.from_saved_model(
        str(temp_saved_model),
        signature_keys=list(signature_map.keys()),
    )
    tflite_model = converter.convert()

  (resolved_dir / 'model.tflite').write_bytes(tflite_model)

  metadata = _build_fake_gmr_metadata(
      gnm_version=gnm_version,
      gnm_variant=gnm_variant,
      roi_size=roi_size,
      prefix=prefix,
  )
  (resolved_dir / 'metadata.json').write_text(
      json.dumps(metadata, indent=2), encoding='utf-8'
  )
  return resolved_dir


class UseMockRemotePredictionModels:
  """Context manager patching remote prediction loaders with fake models."""

  def __init__(self) -> None:
    self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
    self._exit_stack: contextlib.ExitStack | None = None
    self._cache: dict[
        tuple[str, str, str, str, backends_base.BackendOptions | None],
        model_loader.LoadedCheckpoint,
    ] = {}

  def __enter__(self) -> Self:
    self._temp_dir = tempfile.TemporaryDirectory()
    self._exit_stack = contextlib.ExitStack()
    root_path = epath.Path(self._temp_dir.name)

    def _mock_load_landmark(
        version: gnm_specs.GNMMajorVersion,
        variant: gnm_shape_specs.GNMShapeVariant,
        preset: catalog.LandmarkModelPreset = (
            catalog.LandmarkModelPreset.VIT_LARGE
        ),
        source: gnm_shape_specs.GNMRemoteSource = (
            gnm_shape_specs.GNMRemoteSource.HTTP
        ),
        *,
        cache_dir: epath.PathLike | None = None,
        force_download: bool = False,
        accelerator: backends_base.Accelerator | str | None = None,
        backend_options: backends_base.BackendOptions | None = None,
    ) -> model_loader.LoadedCheckpoint:
      del source, cache_dir, force_download
      resolved_options = backends_base.resolve_backend_options(
          accelerator=accelerator, backend_options=backend_options
      )
      spec = catalog.get_landmark_model_spec(version, variant, preset)
      cache_key = (
          'landmarks',
          version.value,
          variant.value,
          preset.value,
          resolved_options,
      )
      if cache_key in self._cache:
        return self._cache[cache_key]
      sub_dir = (
          root_path / 'landmarks' / version.value / variant.value / preset.value
      )
      sub_dir.mkdir(parents=True, exist_ok=True)
      create_fake_landmark_tflite_dir(sub_dir, signature=spec.default_signature)
      loaded = model_loader.load_checkpoint_from_directory(
          sub_dir, backend_options=resolved_options
      )
      self._cache[cache_key] = loaded
      return loaded

    def _mock_load_gmr(
        version: gnm_specs.GNMMajorVersion,
        variant: gnm_shape_specs.GNMShapeVariant,
        preset: catalog.GMRModelPreset = catalog.GMRModelPreset.VIT_LARGE,
        source: gnm_shape_specs.GNMRemoteSource = (
            gnm_shape_specs.GNMRemoteSource.HTTP
        ),
        *,
        cache_dir: epath.PathLike | None = None,
        force_download: bool = False,
        accelerator: backends_base.Accelerator | str | None = None,
        backend_options: backends_base.BackendOptions | None = None,
    ) -> model_loader.LoadedCheckpoint:
      del source, cache_dir, force_download
      resolved_options = backends_base.resolve_backend_options(
          accelerator=accelerator, backend_options=backend_options
      )
      catalog.get_gmr_model_spec(version, variant, preset)
      cache_key = (
          'gmr',
          version.value,
          variant.value,
          preset.value,
          resolved_options,
      )
      if cache_key in self._cache:
        return self._cache[cache_key]
      sub_dir = root_path / 'gmr' / version.value / variant.value / preset.value
      sub_dir.mkdir(parents=True, exist_ok=True)
      major_ver = gnm_shape_specs_utils.major_to_newest_full_version(version)
      create_fake_gmr_tflite_dir(
          sub_dir,
          gnm_version=major_ver,
          gnm_variant=variant,
      )
      loaded = model_loader.load_checkpoint_from_directory(
          sub_dir, backend_options=resolved_options
      )
      self._cache[cache_key] = loaded
      return loaded

    self._exit_stack.enter_context(
        mock.patch.object(
            model_loader,
            'load_landmark_checkpoint_from_remote',
            side_effect=_mock_load_landmark,
        )
    )
    self._exit_stack.enter_context(
        mock.patch.object(
            model_loader,
            'load_gmr_checkpoint_from_remote',
            side_effect=_mock_load_gmr,
        )
    )
    return self

  def __exit__(
      self,
      exception_type: type[BaseException] | None,
      exception_value: BaseException | None,
      exception_traceback: types.TracebackType | None,
  ) -> None:
    if self._exit_stack is not None:
      self._exit_stack.__exit__(
          exception_type, exception_value, exception_traceback
      )
      self._exit_stack = None
    self._cache.clear()
    if self._temp_dir is not None:
      self._temp_dir.cleanup()
      self._temp_dir = None


class MockRemotePredictionModelsTestCase(parameterized.TestCase):
  """Base TestCase mocking remote checkpoint loaders with fake models."""

  def setUp(self) -> None:
    super().setUp()
    self.enterContext(UseMockRemotePredictionModels())


def _build_fake_landmark_metadata(
    *,
    signature_names: tuple[str, ...],
    default_signature: str,
    roi_size: tuple[int, int],
) -> dict[str, object]:
  """Builds structured `InferenceMetadata` JSON for fake landmark models."""
  roi_width, roi_height = roi_size
  signatures = [
      {
          'signature_name': sig_name,
          'required_arguments': ['image'],
          'tasks': [{
              'name': 'landmarks',
              'landmarks': {
                  'image_key': 'image',
                  'coordinates_key': 'landmarks_pixel',
                  'variances_key': 'landmarks_variances',
              },
          }],
      }
      for sig_name in signature_names
  ]
  return {
      'default_signature': default_signature,
      'roi_info': {
          'roi_size': {'width': roi_width, 'height': roi_height},
          'expansion_factor': 1.25,
          'padding_mode': 'constant',
          'crop_to_image': False,
          'use_full_image': False,
      },
      'signatures': signatures,
  }


def _build_fake_gmr_signatures(
    module: '_FakeGMRModule',
    *,
    roi_size: tuple[int, int],
    batch_size: int | None,
) -> dict[str, tf.types.experimental.ConcreteFunction]:
  """Builds concrete TensorFlow serving signatures for `_FakeGMRModule`."""
  roi_width, roi_height = roi_size
  signature_inference = module.inference.get_concrete_function(
      tf.TensorSpec(
          [batch_size, roi_height, roi_width, 3],
          tf.uint8,
          name='color_image',
      ),
  )
  signature_with_camera = (
      module.inference_with_camera_to_image.get_concrete_function(
          tf.TensorSpec(
              [batch_size, roi_height, roi_width, 3],
              tf.uint8,
              name='color_image',
          ),
          tf.TensorSpec([batch_size, 3, 3], tf.float32, name='camera_to_image'),
      )
  )
  signature_full = module.inference_full.get_concrete_function(
      tf.TensorSpec(
          [batch_size, roi_height, roi_width, 3], tf.uint8, name='color_image'
      ),
      tf.TensorSpec([batch_size, 3, 3], tf.float32, name='camera_to_image'),
      tf.TensorSpec(
          [batch_size, roi_height, roi_width, 1],
          tf.uint8,
          name='image_padding',
      ),
      tf.TensorSpec([batch_size], tf.bool, name='is_valid_intrinsics'),
  )
  return {
      'inference': signature_inference,
      'inference_with_camera_to_image': signature_with_camera,
      'inference_full': signature_full,
      'serving_default': signature_inference,
  }


def _build_fake_gmr_metadata(
    *,
    gnm_version: gnm_shape_specs.GNMShapeVersion,
    gnm_variant: gnm_shape_specs.GNMShapeVariant,
    roi_size: tuple[int, int],
    prefix: str,
) -> dict[str, object]:
  """Builds structured `InferenceMetadata` JSON for fake GMR models."""
  roi_width, roi_height = roi_size
  gmr_task = {
      'name': 'gmr',
      'gmr': {
          'head_name': 'gmr',
          'image_key': 'color_image',
          'identity_key': f'{prefix}identity.coefficients',
          'expression_key': f'{prefix}expression.coefficients',
          'rotations_key': f'{prefix}rotations.rotmats',
          'translation_key': f'{prefix}translation.camera',
          'rotation_representation': 'ROTMATS',
          'gnm_shape_version': gnm_version.name,
          'gnm_shape_variant': gnm_variant.name,
      },
  }
  return {
      'default_signature': 'inference',
      'roi_info': {
          'roi_size': {'width': roi_width, 'height': roi_height},
          'expansion_factor': 1.25,
          'padding_mode': 'replicate',
      },
      'signatures': [
          {
              'signature_name': 'inference',
              'required_arguments': ['color_image'],
              'tasks': [gmr_task],
          },
          {
              'signature_name': 'inference_with_camera_to_image',
              'required_arguments': ['color_image', 'camera_to_image'],
              'tasks': [gmr_task],
          },
          {
              'signature_name': 'inference_full',
              'required_arguments': [
                  'color_image',
                  'camera_to_image',
                  'image_padding',
                  'is_valid_intrinsics',
              ],
              'tasks': [gmr_task],
          },
      ],
  }


class _FakeLandmarkModule(tf.Module):
  """Minimal TensorFlow module predicting fake landmark coordinates."""

  def __init__(self, landmark_count: int) -> None:
    super().__init__()
    self._landmark_count = landmark_count

  @tf.function
  def predict(self, image: tf.Tensor) -> dict[str, tf.Tensor]:
    batch_size = tf.shape(image)[0]
    coords = tf.reshape(
        tf.linspace(4.0, 28.0, self._landmark_count * 2),
        [1, self._landmark_count, 2],
    )
    return {
        'landmarks_pixel': (
            tf.zeros([batch_size, self._landmark_count, 2], dtype=tf.float32)
            + coords
        ),
        'landmarks_variances': tf.zeros(
            [batch_size, self._landmark_count, 1], dtype=tf.float32
        ),
    }


class _FakeGMRModule(tf.Module):
  """Minimal TensorFlow module predicting fake GMR coefficients."""

  def __init__(self, key_prefix: str) -> None:
    super().__init__()
    self._key_prefix = key_prefix

  def _build_outputs(self, batch_size: tf.Tensor) -> dict[str, tf.Tensor]:
    rotmats = tf.eye(3, batch_shape=[batch_size, 5], dtype=tf.float32)
    return {
        f'{self._key_prefix}identity.coefficients': tf.zeros(
            [batch_size, 325], dtype=tf.float32
        ),
        f'{self._key_prefix}expression.coefficients': tf.zeros(
            [batch_size, 141], dtype=tf.float32
        ),
        f'{self._key_prefix}rotations.rotmats': rotmats,
        f'{self._key_prefix}translation.camera': tf.zeros(
            [batch_size, 3], dtype=tf.float32
        ),
    }

  @tf.function
  def inference(self, color_image: tf.Tensor) -> dict[str, tf.Tensor]:
    batch_size = tf.shape(color_image)[0]
    return self._build_outputs(batch_size)

  @tf.function
  def inference_with_camera_to_image(
      self, color_image: tf.Tensor, camera_to_image: tf.Tensor
  ) -> dict[str, tf.Tensor]:
    del camera_to_image
    batch_size = tf.shape(color_image)[0]
    return self._build_outputs(batch_size)

  @tf.function
  def inference_full(
      self,
      color_image: tf.Tensor,
      camera_to_image: tf.Tensor,
      image_padding: tf.Tensor,
      is_valid_intrinsics: tf.Tensor,
  ) -> dict[str, tf.Tensor]:
    del camera_to_image, image_padding, is_valid_intrinsics
    batch_size = tf.shape(color_image)[0]
    return self._build_outputs(batch_size)
