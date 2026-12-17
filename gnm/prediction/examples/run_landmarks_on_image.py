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

r"""Predicts dense 2D landmarks on a single image with GLR (LandmarkModel).

Example usage:
  python gnm/prediction/examples/run_landmarks_on_image.py \
    --input=single_image/image_01.jpg \
    --output=landmarks.png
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
from gnm.prediction.fitter.visualization import landmarks as landmarks_visualization
from gnm.prediction.models import catalog
from gnm.prediction.predictors import landmarks
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.shape import gnm_numpy
import mediapy as media
import numpy as np

_DEFAULT_INPUT = 'single_image/image_01.jpg'
_DEFAULT_OUTPUT = 'landmarks.png'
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
    'Output path for the landmark overlay image.',
)
_LANDMARK_PRESET = flags.DEFINE_enum(
    'landmark_preset',
    catalog.LandmarkModelPreset.VIT_LARGE.value,
    [preset.value for preset in catalog.LandmarkModelPreset],
    'GLR (LandmarkModel) preset to load.',
)


def main(argv: Sequence[str]) -> None:
  """Predicts dense 2D landmarks on a single RGB image."""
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

  # 2. Load GLR (LandmarkModel).
  logging.info('Loading GLR (%r)...', _LANDMARK_PRESET.value)
  landmark_model = landmarks.LandmarkModel.from_remote(
      version=gnm_numpy.GNMMajorVersion.V4,
      variant=gnm_numpy.GNMVariant.HEAD,
      preset=catalog.LandmarkModelPreset(_LANDMARK_PRESET.value),
  )

  # 3. Localize the face and predict dense 2D landmarks.
  logging.info('Detecting face and predicting 2D landmarks...')
  detector = iterative_detector.IterativeDetector(model=landmark_model)
  boxes = detector.predict_from_image(image)
  if not boxes:
    raise ValueError('No face detected in image.')
  roi = landmark_model.roi_from_box(boxes[0])
  prediction = landmark_model.predict_from_image(image, roi=roi)
  coordinates = prediction.image_coordinates[0]
  logging.info('Predicted %d 2D landmarks.', coordinates.shape[0])

  # 4. Render landmark overlay onto the image and save.
  links = landmark_model.decoder.metadata.connectivity
  connectivity = (
      np.asarray([[link.first, link.second] for link in links], dtype=np.int32)
      if links
      else None
  )
  rendered = landmarks_visualization.image_with_landmarks(
      image=image,
      coordinates=coordinates,
      connectivity=connectivity,
  )
  output_path.parent.mkdir(parents=True, exist_ok=True)
  media.write_image(str(output_path), rendered, fmt=output_format)
  saved_path = (
      output_path if output_path.is_absolute() else output_path.resolve()
  )
  print(f'Saved landmark overlay image to {saved_path}')


if __name__ == '__main__':
  app.run(main)
