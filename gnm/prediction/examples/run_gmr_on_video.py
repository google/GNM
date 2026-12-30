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

r"""Predicts 3D GNM Head parameters on a video with GMR (GMRModel).

Example usage:
  python gnm/prediction/examples/run_gmr_on_video.py \
    --input=video/set_01/clip_01.mp4 \
    --output=gmr.mp4
"""

from collections.abc import Sequence
import math

from absl import app
from absl import flags
from absl import logging
from etils import epath
from gnm.prediction.fitter import sample_data_loader
from gnm.prediction.fitter.processors import image_io
from gnm.prediction.fitter.scenarios import scenario
from gnm.prediction.models import catalog
from gnm.prediction.predictors import gmr
from gnm.prediction.predictors import landmarks
from gnm.prediction.predictors.core import camera
from gnm.prediction.predictors.detectors import sliding_window_detector
from gnm.prediction.predictors.trackers import landmark_tracker
from gnm.shape import gnm_numpy
from gnm.shape.visualization import render_gnm_mitsuba
import mediapy as media
import numpy as np

_DEFAULT_INPUT = 'video/set_01/clip_01.mp4'
_DEFAULT_OUTPUT = 'gmr.mp4'
_DEFAULT_FPS = 25.0
_HOMOGENEOUS_MATRIX_SIZE = 4
_UINT8_MIN = 0.0
_UINT8_MAX = 255.0
_SUPPORTED_VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {'.avi', '.mkv', '.mov', '.mp4'}
)

_INPUT = flags.DEFINE_string(
    'input',
    _DEFAULT_INPUT,
    'Path to a video file or a sample name.',
)
_OUTPUT = flags.DEFINE_string(
    'output',
    _DEFAULT_OUTPUT,
    'Output path for the GMR mesh overlay video.',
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
_MAX_FRAMES = flags.DEFINE_integer(
    'max_frames',
    None,
    'Optional cap on the number of video frames to read.',
)
_FPS = flags.DEFINE_float(
    'fps',
    None,
    'Frame rate in frames per second for the output video. Defaults to the'
    ' frame rate of the input video, or 25 if it cannot be read.',
)


def main(argv: Sequence[str]) -> None:
  """Tracks a face and predicts 3D GNM Head parameters on a video."""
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
  if output_path.suffix.lower() not in _SUPPORTED_VIDEO_EXTENSIONS:
    supported = ', '.join(sorted(_SUPPORTED_VIDEO_EXTENSIONS))
    raise ValueError(
        f'--output must use a supported video extension ({supported}), got'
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
  if _MAX_FRAMES.value is not None and _MAX_FRAMES.value <= 0:
    raise ValueError(f'--max_frames must be positive, got {_MAX_FRAMES.value}.')
  if _FPS.value is not None and (
      not math.isfinite(_FPS.value) or _FPS.value <= 0.0
  ):
    raise ValueError(f'--fps must be finite and positive, got {_FPS.value}.')

  # 1. Load video frames.
  sample = sample_data_loader.load_sample(
      input_value, max_frames=_MAX_FRAMES.value
  )
  if sample.scenario != scenario.Scenario.SINGLE_PERSON_VIDEO:
    raise ValueError(
        f'Expected a video input, got scenario {sample.scenario.value!r}.'
    )
  output_fps = _FPS.value
  if output_fps is None:
    output_fps = image_io.get_video_fps(
        sample.media_paths[0], default_fps=_DEFAULT_FPS
    )
  frames = np.asarray(sample.images, dtype=np.uint8)
  num_frames, height, width = frames.shape[:3]
  logging.info(
      'Loaded %d video frames (width=%d, height=%d).',
      num_frames,
      width,
      height,
  )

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

  # 3. Track the face box per frame and run GMR on each cropped ROI.
  detector = sliding_window_detector.SlidingWindowDetector(model=landmark_model)
  tracker = landmark_tracker.LandmarkTracker(
      model=landmark_model,
      detector=detector,
      verbose=True,
  )
  logging.info('Tracking face across %d video frames...', num_frames)
  tubes = tracker.track_in_video(frames)
  if not tubes:
    raise ValueError('No face tracked in any video frame.')
  if len(tubes) > 1:
    logging.info(
        'Tracked %d face tubes; selecting primary tube tubes[0].',
        len(tubes),
    )
  # tubes[0] is the primary tracked face; untracked frames keep original pixels.
  tracked_frame_boxes = [
      (frame_index, box)
      for frame_index, box in enumerate(tubes[0].boxes)
      if box is not None
  ]
  if not tracked_frame_boxes:
    raise ValueError('No face tracked in any video frame.')

  tracked_frame_indices = [
      frame_index for frame_index, _ in tracked_frame_boxes
  ]
  tracked_frames = [
      frames[frame_index] for frame_index in tracked_frame_indices
  ]
  rois = [gmr_model.roi_from_box(box) for _, box in tracked_frame_boxes]
  intrinsics = camera.PinholeIntrinsics.from_image_sizes(
      [(width, height)] * len(tracked_frames)
  )
  logging.info(
      'Predicting GNM Head parameters for %d tracked frames...',
      len(tracked_frame_indices),
  )
  prediction = gmr_model.predict_from_rois(
      tracked_frames,
      rois,
      camera_to_image=intrinsics.crop(rois),
  )
  logging.info(
      'Predicted GNM Head parameters for %d/%d frames.',
      len(tracked_frame_indices),
      num_frames,
  )

  # 4. Pose GNM Head meshes, render onto tracked frames, and save.
  logging.info('Rendering predicted GNM Head video with Mitsuba...')
  vertices = gnm_model(
      identity=prediction.identity,
      expression=prediction.expression,
      rotations=prediction.rotations,
      translation=prediction.translation,
  )
  rendered = render_gnm_mitsuba.render_gnm(
      gnm_np=gnm_model,
      vertices=vertices,
      world_to_camera=np.eye(_HOMOGENEOUS_MATRIX_SIZE, dtype=np.float32),
      # All frames share one resolution; broadcast a single intrinsics matrix.
      camera_to_image=intrinsics.camera_to_image[0],
      image_size=(width, height),
      background_color=np.stack(tracked_frames, axis=0),
      verbose=True,
  )
  rendered_uint8 = np.clip(
      np.round(rendered * _UINT8_MAX), _UINT8_MIN, _UINT8_MAX
  ).astype(np.uint8)
  output_frames = frames.copy()
  for prediction_index, frame_index in enumerate(tracked_frame_indices):
    output_frames[frame_index] = rendered_uint8[prediction_index]

  output_path.parent.mkdir(parents=True, exist_ok=True)
  media.write_video(str(output_path), output_frames, fps=output_fps)
  saved_path = (
      output_path if output_path.is_absolute() else output_path.resolve()
  )
  print(f'Saved GMR mesh overlay video to {saved_path}')


if __name__ == '__main__':
  app.run(main)
