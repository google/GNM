# GNM Prediction

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/google/gnm/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://github.com/google/gnm/blob/main/pyproject.toml)
[![Report](https://img.shields.io/badge/Report-Coming_Soon-lightgrey.svg)](#citation)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/google/gnm/blob/main/gnm/prediction/demos/gnm_prediction_demo.ipynb)
[![CI Linux](https://github.com/google/gnm/actions/workflows/ci-prediction-linux.yml/badge.svg)](https://github.com/google/gnm/actions/workflows/ci-prediction-linux.yml)
[![CI macOS](https://github.com/google/gnm/actions/workflows/ci-prediction-macos.yml/badge.svg)](https://github.com/google/gnm/actions/workflows/ci-prediction-macos.yml)
[![CI Windows](https://github.com/google/gnm/actions/workflows/ci-prediction-windows.yml/badge.svg)](https://github.com/google/gnm/actions/workflows/ci-prediction-windows.yml)
[![Lint](https://github.com/google/gnm/actions/workflows/lint.yml/badge.svg)](https://github.com/google/gnm/actions/workflows/lint.yml)

**GNM Prediction** is an open-source inference and optimization suite for the
[GNM Ecosystem](https://github.com/google/gnm). It converts unconstrained RGB
images and monocular video into expressive 3D GNM Head meshes.

![GNM Prediction teaser: Input Video to 2D Landmarks, Fitted 3D GNM Head, and OpenXR Character](assets/teaser.png)

## Key Features

This release includes four composable components built around GNM Head:

* **GNM Landmarks Regressor (GLR):** Our landmark models predict
  729 dense 2D facial and intraoral landmarks with per-point uncertainty
  estimates. Choose between the high-accuracy `vit_large` preset and the
  lightweight `edge_xxs` preset. An uncertainty-guided tracker follows the face
  region of interest (ROI) across video frames. It produces a stable trajectory
  without running detection on every frame.
* **GNM Mesh Regressor (GMR):** The feed-forward `vit_large` model predicts
  initial identity, expression, and pose parameters for GNM Head in camera
  space. It optionally accepts camera intrinsics as input.
* **Fitter:** The JAX-based fitting library refines GMR estimates against
  predicted 2D landmarks. It combines dense landmark reprojection with parameter
  priors, anatomical constraints, collision penalties, and temporal smoothness.
  You can warm-start optimization with PnP alignment from GMR outputs and
  estimate camera intrinsics from uncalibrated images. The Fitter also
  solves for one shared identity across multiple photos or a video.
* **OpenXR Mapper:** A lightweight model converts expression parameters
  for GNM Head into
  [68 standard OpenXR blendshape parameters](https://developer.android.com/develop/xr/jetpack-xr-sdk/arcore/face#blendshape-table).
  These parameters drive real-time XR runtimes, game engines, and 3D rigs
  directly. Optional
  postprocessors add selective temporal smoothing, eye-wink refinement, and
  tongue articulation.

## Pipeline Overview

The pipeline runs in four stages:

![GNM Prediction pipeline diagram](assets/pipeline.png)

1. **GNM Landmarks Regressor (GLR)** (`LandmarkModel`) predicts dense 2D
   landmarks from an image or video.
2. **GNM Mesh Regressor (GMR)** (`GMRModel`) predicts initial GNM Head
   parameters from an image or video.
3. **Fitter** (`FirstOrderFitter`) optimizes the final 3D GNM Head
   parameters from the 2D landmarks and initial GMR parameters.
4. **OpenXR Mapper** (`OpenXRConversion`) converts fitted expression parameters
   into 68 OpenXR blendshape parameters to drive an OpenXR character.

## Data Provenance and Privacy

* **Consented and Synthetic Data Only:** All GNM Prediction models use only
  consented or synthetic data. The pipelines that generate landmarks and process
  data follow the same rule. No non-consented data was used.
* **Non-Identifying Representation:** GNM Head represents general 3D head
  geometry and facial expression with parametric values. These predicted
  parameters are not uniquely identifying. They are intended for 3D
  reconstruction, fitting, and animation, not for identifying individuals.

  ## Hardware Budgets & Performance Notes

Benchmark figures below were collected on a 12-core Linux x86_64 machine with an NVIDIA L4 (23,034 MiB VRAM) on Python 3.12.3 (see [#391](https://github.com/google/GNM/issues/391)).

### CPU vs. CUDA JAX (`FirstOrderFitter`)
Installing `google-gnm[predict-all]` resolves CPU JAX by default even on CUDA machines. On CPU, `FirstOrderFitter` with `presets.single_image_preset()` takes ~2.1 minutes per photo. If you have an NVIDIA GPU, install `jax[cuda12]` as well:

```bash
uv pip install "google-gnm[predict-all] @ git+[https://github.com/google/GNM.git](https://github.com/google/GNM.git)" "jax[cuda12]"
```

| Backend | `image_01.jpg` (cold, incl. JIT) | `image_02.jpg` (warm) | Venv size | Peak host RSS |
| :--- | :--- | :--- | :--- | :--- |
| CPU (`jax` 0.12.1) | 125.78 s | 125.89 s | ~3.4 GiB | ~11.1 GiB |
| CUDA (`jax[cuda12]`) | 30.95 s (4.1× faster) | 17.93 s (7.0× faster) | ~8.8 GiB | ~11.6 GiB |

* VRAM footprint is small: ~518 MiB after model load and ~794 MiB after fitting (~1,074 MiB with GPU Mitsuba).
* With CUDA JAX, warm end-to-end latency drops from ~139.5–141.9 s to ~30.6–30.9 s, of which ~13.0–13.3 s is the CPU TFLite pre-pipeline (`GLR vit_large` + `GMR`).

### Model Choice: `edge_xxs` vs. `vit_large` (GLR, CPU)
On the bundled 384×480 single-image examples (729 landmarks, identical ROIs):

| Model | Download size | Warm 3× median (`image_01.jpg`) | `IterativeDetector` latency | Predicted median sigma |
| :--- | :--- | :--- | :--- | :--- |
| `edge_xxs` | 33.4 MB | 131.4 ms | 250.9–402.3 ms | 1.60–2.16 px |
| `vit_large` | 1,587.7 MB | 10,473.3 ms | 20,587.0–21,131.9 ms | 0.83–1.58 px |

* **Coordinate delta (`edge_xxs` vs. `vit_large`):** median 1.56–2.48 px (0.42% of face box height), P95 7.73–11.37 px (2.02%).
* **Memory budget:** Holding both `vit_large` TFLite models + JAX + Mitsuba peaks at ~11.1–11.6 GiB host RSS. On 8 GB laptops, prefer `edge_xxs` or use Colab.

### Mitsuba Rendering Default
For single-frame 384×480 renders (1 view), LLVM CPU (`llvm_ad_rgb`, 12 cores) is slightly faster than CUDA (`cuda_ad_rgb`) without the cold-compile or VRAM overhead:
* **CPU:** 1.235 s cold / 0.232 s warm (3× median)
* **GPU:** 1.786 s cold / 0.270 s warm (3× median), +280 MiB VRAM

### Known Gotcha
Passing `chunk_size > 1` (e.g., `chunk_size=16`) to `SlidingWindowDetector` with `GLR edge_xxs` raises a `ValueError` because the model has a static `batch_size=1`. Use `chunk_size=1` for static-batch models.

## Models

`from_remote(...)` downloads released checkpoints on first use and caches them
in `~/.cache/gnm/prediction/`. Override that path with the `cache_dir` argument,
`GNM_PREDICTION_CACHE_DIR`, `GNM_CACHE_DIR` (for a shared root), or
`XDG_CACHE_HOME`.

| Model | Preset | Target Shape | Input ROI | Format | Size | Default Signature | Output |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| GLR | `vit_large` | GNM v4 Head | 448 × 448 | TFLite | ~1.6 GB | `serving_default` | 729 landmarks + sigmas |
| GLR | `edge_xxs` | GNM v4 Head | 448 × 448 | TFLite | ~33 MB | `serving_default` | 729 landmarks + sigmas |
| GMR | `vit_large` | GNM v4 Head | 252 × 252 | TFLite | ~1.9 GB | `inference` | `identity` (253), `expression` (383), `rotations` (4 × 3), `translation` (3) |

For GLR, use `vit_large` for the highest accuracy and `edge_xxs` for lightweight
runtimes. `OpenXRConversion.from_remote(...)` initializes the OpenXR Mapper
(~2.7 MB TFLite) without loading it. The first `pca_to_openxr(...)` call
downloads and caches the `.tflite` model.

## Installation

The root `google-gnm` package requires **Python 3.12+** (tested on **Python
3.12** and **3.13**). See the
[root README](https://github.com/google/gnm/blob/main/README.md#installation)
for additional environment options.

1. Create and activate a Python 3.12 virtual environment (for example, with
   `mamba`, `conda`, `venv`, or `uv`):

   ```bash
   mamba create -n gnm python=3.12
   mamba activate gnm
   ```

2. Clone the repository and install `google-gnm` with the `[predict-all]` extra
   (which includes JAX and Mitsuba for rendering 3D meshes in the examples and
   `GNMMeshVisualizer`):

   ```bash
   git clone https://github.com/google/gnm.git
   cd gnm
   pip install -e ".[predict-all]"
   ```

### Runtime Prerequisites (LLVM and `ffmpeg`)

GNM Prediction uses Mitsuba for 3D mesh and avatar rendering
(`GNMMeshVisualizer`, `GNMStudioVisualizer`, `OpenXRAvatarVisualizer`, and the
GMR and Fitter examples). By default, Mitsuba runs on Dr.Jit's `llvm_ad_rgb` CPU
backend, which requires LLVM (unless you pass `device=RenderDevice.GPU` on an
NVIDIA CUDA GPU):

* **Linux:** Nothing special is usually needed; system LLVM (e.g., from
  graphics/Mesa packages) is typically picked up automatically. On minimal or
  headless containers without LLVM, install a packaged LLVM >= 15 (such as
  `sudo apt-get install libllvm18`).
* **macOS:** Install Homebrew LLVM and point `DRJIT_LIBLLVM_PATH` to
  `libLLVM.dylib`:

  ```bash
  brew install llvm
  export DRJIT_LIBLLVM_PATH="$(brew --prefix llvm)/lib/libLLVM.dylib"
  ```

* **Windows:** The PyPI `drjit`/`mitsuba` wheels do not bundle `LLVM-C.dll`.
  Install `libllvm-c19` via `mamba`/`conda` (`conda-forge` packages `LLVM-C.dll`
  in `libllvm-c19`, not `libllvm19`, and places it on `PATH` by default):

  ```powershell
  mamba install -n gnm -c conda-forge libllvm-c19
  ```

  If needed, set
  `$env:DRJIT_LIBLLVM_PATH = "<env_path>\Library\bin\LLVM-C.dll"`.
  Alternatively, use the official Windows LLVM installer
  (`winget install -e --id LLVM.LLVM`) and set
  `$env:DRJIT_LIBLLVM_PATH = "C:\Program Files\LLVM\bin\LLVM-C.dll"`.
* **Video I/O:** The video examples use `mediapy`, which requires `ffmpeg` on
  `PATH` (e.g., `brew install ffmpeg` on macOS, `sudo apt-get install ffmpeg` on
  Ubuntu/Debian, or `mamba install -n gnm -c conda-forge ffmpeg` on Windows).
* **Kaggle downloads (optional):** Loading checkpoints with
  `GNMRemoteSource.KAGGLE` requires `pip install kagglehub`.

## Quick Start

### Choosing a Face Detector

We recommend `IterativeDetector` for most cases. When speed does not matter, we
recommend `SlidingWindowDetector` for more challenging cases.

* **`IterativeDetector`:** Use this detector for most facial portraits and for
  images where the face is clearly visible.
* **`SlidingWindowDetector`:** Use this detector when the face is small or not
  clearly visible in the image. It handles challenging images better than
  `IterativeDetector`, but it runs slowly.
* **External face detector:** If you have a reliable face detector, pass its ROI
  directly to both the landmark model (`LandmarkModel`) and GMR (`GMRModel`).

### 1. Predict 2D Landmarks with GLR (`LandmarkModel`)

`LandmarkModel.predict_from_image` takes a uint8 RGB image of shape `(H, W, 3)`
and returns a `Dense2DLandmarks` instance. Use `IterativeDetector` to localize
a single face and pass the framed `roi` to `predict_from_image`. Omit `roi` to
run a sliding-window search instead.

```python
from gnm.prediction.models import catalog
from gnm.prediction.predictors import landmarks
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.shape import gnm_numpy
import mediapy as media

# Load an RGB image as a uint8 NumPy array of shape (H, W, 3).
image = media.read_image("path/to/portrait.jpg")

# Load GLR (downloads on first use).
landmark_model = landmarks.LandmarkModel.from_remote(
    version=gnm_numpy.GNMMajorVersion.V4,
    variant=gnm_numpy.GNMVariant.HEAD,
    preset=catalog.LandmarkModelPreset.VIT_LARGE,
)

# Localize the face and predict dense 2D landmarks in image pixel coordinates.
detector = iterative_detector.IterativeDetector(model=landmark_model)
boxes = detector.predict_from_image(image)
roi = landmark_model.roi_from_box(boxes[0])
prediction = landmark_model.predict_from_image(image, roi=roi)
coordinates = prediction.image_coordinates[0]  # (729, 2)
sigmas = prediction.image_sigmas[0]            # (729, 1) or (729, 2)
```

See [run_landmarks_on_image.py](examples/run_landmarks_on_image.py) and
[run_landmarks_on_video.py](examples/run_landmarks_on_video.py) for complete
scripts.

### 2. Predict 3D Parameters with GMR (`GMRModel`)

GMR (`GMRModel`) requires a tight crop around the face ROI.

```python
from gnm.prediction.models import catalog
from gnm.prediction.predictors import gmr
from gnm.prediction.predictors import landmarks
from gnm.prediction.predictors.core import camera
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.shape import gnm_numpy
import mediapy as media

image = media.read_image("path/to/portrait.jpg")
height, width = image.shape[:2]

# Localize the face with IterativeDetector to frame a tight face ROI.
landmark_model = landmarks.LandmarkModel.from_remote(
    version=gnm_numpy.GNMMajorVersion.V4,
    variant=gnm_numpy.GNMVariant.HEAD,
    preset=catalog.LandmarkModelPreset.VIT_LARGE,
)
detector = iterative_detector.IterativeDetector(model=landmark_model)
boxes = detector.predict_from_image(image)

gmr_model = gmr.GMRModel.from_remote(
    version=gnm_numpy.GNMMajorVersion.V4,
    variant=gnm_numpy.GNMVariant.HEAD,
    preset=catalog.GMRModelPreset.VIT_LARGE,
    signature="inference_with_camera_to_image",
)

# Frame the ROI around the detected face box with pinhole intrinsics.
roi = gmr_model.roi_from_box(boxes[0])
intrinsics = camera.PinholeIntrinsics.from_image_sizes([(width, height)])
prediction = gmr_model.predict_from_rois(
    [image],
    [roi],
    camera_to_image=intrinsics.crop([roi]),
)

# Evaluate the 3D mesh vertices for GNM Head with GNM Shape.
gnm_model = gnm_numpy.GNM.from_remote(
    version=gnm_numpy.GNMMajorVersion.V4,
    variant=gnm_numpy.GNMVariant.HEAD,
)
vertices = gnm_model(
    identity=prediction.identity[0],        # (253,)
    expression=prediction.expression[0],    # (383,)
    rotations=prediction.rotations[0],      # (4, 3) axis-angle
    translation=prediction.translation[0],  # (3,)
)
```

`GMRModel.from_remote(...)` defaults to `signature="inference"`, which runs
without camera intrinsics. Pass `signature="inference_with_camera_to_image"`
when supplying `camera_to_image`. See
[run_gmr_on_image.py](examples/run_gmr_on_image.py) and
[run_gmr_on_video.py](examples/run_gmr_on_video.py) for complete scripts with
Mitsuba rendering.

### 3. Fit a 3D GNM Head with the Fitter (`FirstOrderFitter`)

Direct regression with `GMRModel` provides a strong initialization for identity,
expression, and pose. To refine a fit against dense 2D landmarks, combine
`LandmarkModel`, `GMRModel`, `GNMPnPInitializer`, and `FirstOrderFitter`.

* **Single image:** [fit_gnm_to_image.py](examples/fit_gnm_to_image.py)
* **Video:** [fit_gnm_to_video.py](examples/fit_gnm_to_video.py)
* **Interactive notebook:** [gnm_prediction_demo.ipynb](demos/gnm_prediction_demo.ipynb) (under `demos/`) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/google/gnm/blob/main/gnm/prediction/demos/gnm_prediction_demo.ipynb)

The Fitter defines four scenarios in
`gnm.prediction.fitter.scenarios.scenario.Scenario` with matching stage presets
in `gnm.prediction.fitter.scenarios.presets`:

| Scenario | Preset | Parameter Sharing |
| :--- | :--- | :--- |
| `SINGLE_PERSON_IMAGE` | `single_image_preset()` | One person, one frame |
| `SINGLE_PERSON_IMAGES` | `same_person_preset()` | Shared identity, per-image expression and pose |
| `INDEPENDENT_IMAGES` | `independent_images_preset()` | Unrelated people fitted in one batch |
| `SINGLE_PERSON_VIDEO` | `video_preset()` | Shared identity with temporal smoothing |

### 4. Map Expressions with the OpenXR Mapper (`OpenXRConversion`)

`OpenXRConversion` converts 383-D PCA expression parameters for GNM Head
into
[68 standard OpenXR blendshape parameters](https://developer.android.com/develop/xr/jetpack-xr-sdk/arcore/face#blendshape-table)
(`XR_ANDROID_face_tracking`, in `[0, 1]`). It runs a lightweight (~2.7 MB)
TFLite model on outputs from either `GMRModel` or `FirstOrderFitter`, for single
frames or batched videos. See the
[conversion README](https://github.com/google/gnm/blob/main/gnm/shape/conversion/README.md) and the
[OpenXR Expression Mapper model card](https://github.com/google/gnm/blob/main/gnm/shape/conversion/models/cards/v4/openxr_expression_mapper.md)
for details.

```python
from gnm.shape import gnm_numpy
from gnm.shape.conversion.openxr import openxr_conversion
from gnm.shape.conversion.openxr.pca_to_openxr.postprocessing import animation_signal_postprocessor

conversion = openxr_conversion.OpenXRConversion.from_remote(
    gnm_numpy.GNMMajorVersion.V4
)

# Convert one frame of GNM Head expression parameters (shape (383,)) to 68
# OpenXR parameters. Batched inputs of shape (..., 383) return shape
# (..., 68).
openxr_parameters = conversion.pca_to_openxr(fitted_expression)  # (68,)

# Optional: inspect channel names with the OpenXR GNM Head variant.
openxr_gnm = gnm_numpy.GNM.from_remote(
    version=gnm_numpy.GNMMajorVersion.V4,
    variant=gnm_numpy.GNMVariant.OPENXR_HEAD,
)
for name, value in zip(
    openxr_gnm.expression_names, openxr_parameters, strict=True
):
  if value > 0.25:
    print(f"{name}: {value:.2f}")

# Optional: postprocess a video sequence (shape (T, 383)) one frame at a time.
postprocessors = [
    animation_signal_postprocessor.SelectiveSmoothingPostprocessor(),
    animation_signal_postprocessor.TonguePostprocessor(),
    animation_signal_postprocessor.EyeWinkPostprocessor(),
]
postprocessed_sequence = []
for frame_parameters in conversion.pca_to_openxr(expression_sequence):
  for postprocessor in postprocessors:
    frame_parameters = postprocessor.postprocess(frame_parameters)
  postprocessed_sequence.append(frame_parameters)
```

#### Driving an OpenXR Character

Each of the 68 output channels matches a named `XR_ANDROID_face_tracking`
blendshape (for example, `dimpler_l`, `lip_corner_puller_l`,
`lower_lip_depressor_l`, and `eyes_closed_l`). To animate an OpenXR character:

1. Bind the 68 mapped parameters to the matching blendshape channels on an
   OpenXR-compatible 3D rig (for example, `GNMVariant.OPENXR_HEAD`, Android XR
   avatars, Unity, Unreal Engine, Blender, or the
   [XR Blocks GNM Head Demo](https://xrblocks.github.io/docs/samples/GNM-Head/)).
2. Apply the fitted joint rotations (`rotations`) to the rig's head and eye
   bones.
3. For video, run the postprocessors frame by frame to keep jaw, eye-wink, and
   tongue motion stable. `SelectiveSmoothingPostprocessor` and
   `TonguePostprocessor` keep state across frames.

In the teaser above, the rightmost OpenXR Character column shows rigs from
[Android XR Unity Samples](https://github.com/android/xr-unity-samples). Those
68 blendshape parameters and the fitted head pose drive each rig.

### Loading Local Checkpoints or Alternate Hosts

In open-source releases, `LandmarkModel.from_remote` and `GMRModel.from_remote`
accept a `source` value from `gnm_numpy.GNMRemoteSource`: `HTTP` (default),
`HUGGING_FACE`, or `KAGGLE`. Both classes also load local checkpoint directories
that contain weights and `metadata.json`. By default, `from_custom_dir` binds
`default_signature` from `metadata.json` (pass `signature=...` to override it):

```python
landmark_model = landmarks.LandmarkModel.from_custom_dir("/path/to/checkpoint_dir")
```

## Examples

The minimal scripts under `examples/` follow four steps: load media, load
models, run prediction or fitting, and save a rendered overlay. When you omit
`--input`, each script loads a bundled synthetic sample image or video through
`sample_data_loader`.

| Input | Task | Script | Default Output |
| :--- | :--- | :--- | :--- |
| Image | Predict 2D landmarks (GLR) | [run_landmarks_on_image.py](examples/run_landmarks_on_image.py) | `landmarks.png` |
| Image | Predict initial GNM Head parameters (GMR) | [run_gmr_on_image.py](examples/run_gmr_on_image.py) | `gmr.png` |
| Image | Fit 3D GNM Head (GLR + GMR + Fitter) | [fit_gnm_to_image.py](examples/fit_gnm_to_image.py) | `fit.png` |
| Video | Track face and predict 2D landmarks (GLR) | [run_landmarks_on_video.py](examples/run_landmarks_on_video.py) | `landmarks.mp4` |
| Video | Track face and predict initial GNM Head parameters (GMR) | [run_gmr_on_video.py](examples/run_gmr_on_video.py) | `gmr.mp4` |
| Video | Track face and fit 3D GNM Head (GLR + GMR + Fitter) | [fit_gnm_to_video.py](examples/fit_gnm_to_video.py) | `fit.mp4` |

All scripts share consistent CLI flags: `--input`, `--output`,
`--landmark_preset`, and (where applicable) `--gmr_preset`. Video scripts also
accept `--max_frames` and `--fps`.

Run an example from the repository root:

```bash
# Single image examples
python gnm/prediction/examples/run_landmarks_on_image.py --output=landmarks.png
python gnm/prediction/examples/run_gmr_on_image.py --output=gmr.png
python gnm/prediction/examples/fit_gnm_to_image.py --output=fit.png

# Video examples (pass --max_frames for a quick smoke test)
python gnm/prediction/examples/run_landmarks_on_video.py --output=landmarks.mp4
python gnm/prediction/examples/run_gmr_on_video.py --output=gmr.mp4
python gnm/prediction/examples/fit_gnm_to_video.py --output=fit.mp4
```

## Package Structure

```text
gnm/prediction/
├── assets/                     # Teaser and pipeline diagram shown in this README
├── data/fitter/vertex_groups/  # Vertex groups for fitting constraints (.npz)
├── demos/                      # Interactive end-to-end demo notebook (.ipynb)
├── examples/                   # Minimal CLI examples for images and videos
├── fitter/                     # Composable JAX-based 3D fitting library
│   ├── initialization/         # Rigid pose alignment with PnP
│   ├── losses/                 # Reprojection, prior, temporal, and collision terms
│   ├── metrics/                # Optimization diagnostics
│   ├── processors/             # Pipeline stages (image I/O, boxes, landmarks, GMR)
│   ├── sample_data/            # Bundled synthetic sample images and videos
│   ├── scenarios/              # Scenario definitions, builder, and stage presets
│   └── visualization/          # 2D landmark overlays and mesh rendering with Mitsuba
├── models/                     # Model catalog and checkpoint loaders
│   └── cards/                  # Model cards for released checkpoints (.md)
├── predictors/                 # Standalone inference APIs
│   ├── backends/               # TFLite inference runner
│   ├── core/                   # ROIs, rectangles, cameras, and sliding windows
│   ├── detectors/              # Iterative and sliding-window detectors and NMS
│   ├── metadata/               # Model schema and metadata parsers
│   └── trackers/               # Uncertainty-guided video trackers
├── gnm_loader.py               # GNM Shape loader that registers vertex groups
└── README.md                   # Overview, quick start, and example guide
```

## Citation

Report coming soon.

## Contributing

We welcome patches and contributions. See
[CONTRIBUTING.md](https://github.com/google/gnm/blob/main/CONTRIBUTING.md) for
guidelines on submitting pull requests.

## License

This project is licensed under the Apache License, Version 2.0. See the
[LICENSE](https://github.com/google/gnm/blob/main/LICENSE) file for details.

## Changelog

* **Coming soon:** Technical report for GNM Prediction.
* **2026-12:** Initial release of GNM Prediction for GNM Head.
