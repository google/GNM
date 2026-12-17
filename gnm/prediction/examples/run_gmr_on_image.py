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

r"""Predicts 3D GNM Head parameters on a single image with GMR (GMRModel).

Example usage:
  python gnm/prediction/examples/run_gmr_on_image.py \
    --input=single_image/image_01.jpg \
    --output=gmr.png
"""

from collections.abc import Mapping
from collections.abc import Sequence
import types

from absl import app
from absl import flags
from absl import logging
from etils import epath
from gnm.prediction.fitter import sample_data_loader
from gnm.prediction.fitter.scenarios import scenario
from gnm.prediction.models import catalog
from gnm.prediction.predictors import gmr
from gnm.prediction.predictors import landmarks
from gnm.prediction.predictors.core import camera
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.shape import gnm_numpy
from gnm.shape.visualization import render_gnm_mitsuba
import mediapy as media
import numpy as np

_DEFAULT_INPUT = 'single_image/image_01.jpg'
_DEFAULT_OUTPUT = 'gmr.png'
_HOMOGENEOUS_MATRIX_SIZE = 4
_UINT8_MIN = 0.0
_UINT8_MAX = 255.0
_IMAGE_FORMAT_BY_EXTENSION: Mapping[str, str] = types.MappingProxyType({
    '.bmp': 'bmp',
    '.jpeg': 'jpeg',
    '.jpg': 'jpeg',
    '.png': 'png',
    '.webp': 'webp',
})

_INPUT = flags.DEFINE_string(
    'input',
    _DEFAULT_INPUT,
    'Path to an RGB image file or a sample name.',
)
_OUTPUT = flags.DEFINE_string(
    'output',
    _DEFAULT_OUTPUT,
    'Output path for the GMR mesh overlay image.',
)
_LANDMARK_PRESET = flags.DEFINE_enum(
    'landmark_preset',
    catalog.LandmarkModelPreset.VIT_LARGE.value,
    [preset.value for preset in catalog.LandmarkModelPreset],
    'GLR (LandmarkModel) preset to load.',
)
_GMR_PRESET = flags.DEFINE_enum(
    'gmr_preset',
    catalog.GMRModelPreset.VIT_LARGE.value,
    [preset.value for preset in catalog.GMRModelPreset],
    'GMR (GMRModel) preset to load.',
)


def main(argv: Sequence[str]) -> None:
  """Localizes a face and predicts 3D GNM Head parameters on a single image."""
  if len(argv) > 1:
    raise app.UsageError('Too many command-line arguments.')
  input_value = _INPUT.value
  if not input_value or input_value != input_value.strip():
    raise ValueError(
        '--input must be a non-empty file path or sample name without leading'
        f' or trailing whitespace, got {input_value!r}.'
    )
  input_path = epath.Path(input_value)
  if input_value.endswith(('/', '\\')) or (
      input_path.exists() and input_path.is_dir()
  ):
    raise ValueError(
        '--input must be a file path or sample name, got directory'
        f' {input_value!r}.'
    )
  output_value = _OUTPUT.value
  if not output_value or output_value != output_value.strip():
    raise ValueError(
        '--output must be a non-empty file path without leading or trailing'
        f' whitespace, got {output_value!r}.'
    )
  output_path = epath.Path(output_value)
  if output_value.endswith(('/', '\\')) or (
      output_path.exists() and output_path.is_dir()
  ):
    raise ValueError(
        f'--output must be a file path, got directory {output_value!r}.'
    )
  output_format = _IMAGE_FORMAT_BY_EXTENSION.get(output_path.suffix.lower())
  if output_format is None:
    supported = ', '.join(sorted(_IMAGE_FORMAT_BY_EXTENSION))
    raise ValueError(
        f'--output must use a supported image extension ({supported}), got'
        f' {output_value!r}.'
    )
  for ancestor in output_path.parents:
    if ancestor.exists():
      if not ancestor.is_dir():
        raise ValueError(
            f'--output parent path is not a directory: {str(ancestor)!r}'
            f' (from {output_value!r}).'
        )
      break

  # 1. Load image.
  sample = sample_data_loader.load_sample(input_value)
  if sample.scenario != scenario.Scenario.SINGLE_PERSON_IMAGE:
    raise ValueError(
        'Expected a single image input, got scenario'
        f' {sample.scenario.value!r}.'
    )
  image = np.asarray(sample.images, dtype=np.uint8)
  height, width = image.shape[:2]
  logging.info('Loaded image (width=%d, height=%d).', width, height)

  # 2. Load GLR, GMR, and GNM Head models.
  logging.info(
      'Loading GLR (%r), GMR (%r), and GNM Head models...',
      _LANDMARK_PRESET.value,
      _GMR_PRESET.value,
  )
  landmark_model = landmarks.LandmarkModel.from_remote(
      version=gnm_numpy.GNMMajorVersion.V4,
      variant=gnm_numpy.GNMVariant.HEAD,
      preset=catalog.LandmarkModelPreset(_LANDMARK_PRESET.value),
  )
  gmr_model = gmr.GMRModel.from_remote(
      version=gnm_numpy.GNMMajorVersion.V4,
      variant=gnm_numpy.GNMVariant.HEAD,
      preset=catalog.GMRModelPreset(_GMR_PRESET.value),
      signature='inference_with_camera_to_image',
  )
  gnm_model = gnm_numpy.GNM.from_remote(
      version=gnm_numpy.GNMMajorVersion.V4,
      variant=gnm_numpy.GNMVariant.HEAD,
  )

  # 3. Detect a tight face box with IterativeDetector, then run GMR.
  logging.info('Detecting face box to frame GMR ROI...')
  detector = iterative_detector.IterativeDetector(model=landmark_model)
  boxes = detector.predict_from_image(image)
  if not boxes:
    raise ValueError('No face detected in image.')
  roi = gmr_model.roi_from_box(boxes[0])
  intrinsics = camera.PinholeIntrinsics.from_image_sizes([(width, height)])
  logging.info('Predicting GNM Head parameters...')
  prediction = gmr_model.predict_from_rois(
      [image],
      [roi],
      camera_to_image=intrinsics.crop([roi]),
  )
  logging.info(
      'Predicted GNM Head parameters (identity=%s, expression=%s, rotations=%s,'
      ' translation=%s).',
      prediction.identity.shape,
      prediction.expression.shape,
      prediction.rotations.shape,
      prediction.translation.shape,
  )

  # 4. Pose GNM Head mesh, render onto the image, and save.
  logging.info('Rendering predicted GNM Head mesh with Mitsuba...')
  vertices = gnm_model(
      identity=prediction.identity[0],
      expression=prediction.expression[0],
      rotations=prediction.rotations[0],
      translation=prediction.translation[0],
  )
  rendered = render_gnm_mitsuba.render_gnm(
      gnm_np=gnm_model,
      vertices=vertices,
      world_to_camera=np.eye(_HOMOGENEOUS_MATRIX_SIZE, dtype=np.float32),
      camera_to_image=intrinsics.camera_to_image[0],
      image_size=(width, height),
      background_color=image,
  )
  rendered_uint8 = np.clip(
      np.round(rendered * _UINT8_MAX), _UINT8_MIN, _UINT8_MAX
  ).astype(np.uint8)
  output_path.parent.mkdir(parents=True, exist_ok=True)
  media.write_image(str(output_path), rendered_uint8, fmt=output_format)
  saved_path = (
      output_path if output_path.is_absolute() else output_path.resolve()
  )
  print(f'Saved GMR mesh overlay image to {saved_path}')


if __name__ == '__main__':
  app.run(main)
