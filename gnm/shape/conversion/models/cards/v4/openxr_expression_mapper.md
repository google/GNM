# GNM OpenXR Expression Mapper - v4.0

[![GitHub Repository](https://img.shields.io/badge/GitHub-google%2FGNM-blue.svg)](https://github.com/google/GNM)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](https://opensource.org/licenses/Apache-2.0)

Lightweight neural network mapping GNM v4.0 PCA expression coefficients to 68
OpenXR facial and tongue blendshape parameters, developed by Google.

---

## Model Details

### Overview

The **GNM OpenXR Expression Mapper** is a lightweight neural network that maps
full 383-dimensional **GNM** v4.0 `HEAD` PCA expression coefficients directly
to 68 semantic Khronos OpenXR `XR_ANDROID_face_tracking` blendshape parameters
(63 facial and 5 tongue) bounded to `[0.0, 1.0]`. It integrates directly with
the GNM v4.0 head model for real-time 3D avatar facial and tongue animation.

### Architecture

A lightweight multi-layer perceptron (MLP) exported as a single unquantized
TFLite FlatBuffer (`model.tflite`, `float32`, static batch size 1) with no
in-graph post-processing, alongside a companion `metadata.json` (~12 KB)
specifying the target GNM schema (`V4_0`, `HEAD`), tensor dimensions (`383`,
`68`), and ordered input/output expression names. It directly maps full
383-dimensional GNM v4.0 `HEAD` PCA expression coefficients to 68 bounded OpenXR
facial and tongue blendshape parameters (with the 8 `eyes_look_*` gaze channels
masked to `0.0`).

| Model | Architecture | Format & Size | Best For |
| :--- | :--- | :--- | :--- |
| **GNM v4.0 OpenXR Expression Mapper** | MLP | TFLite fp32 (2.58 MiB) | Low-latency CPU and on-device real-time animation |

### Tensor Specification

The FlatBuffer exposes a single input tensor and a single output tensor with no
`SignatureDef` (static batch size 1):

| Direction | Tensor Name | Shape | Dtype | Description |
| :--- | :--- | :--- | :--- | :--- |
| Input | `input_expression` | `[1, 383]` | `float32` | Full GNM v4.0 `HEAD` PCA expression coefficients (unbounded; typical range -3 to +3) |
| Output | `Identity` (default TFLite output name) | `[1, 68]` | `float32` | OpenXR `XR_ANDROID_face_tracking` blendshape parameters in `[0.0, 1.0]` following `XrFaceParameterIndicesANDROID` order (indices 0-62 facial, 63-67 tongue; 8 `eyes_look_*` gaze channels masked to `0.0`) |

---

## Quickstart

```python
from gnm import gnm_specs
from gnm.shape import gnm_shape_specs
from gnm.shape.conversion.openxr.pca_to_openxr import expression_mapper
import numpy as np

# Downloads `model.tflite` and `metadata.json` on first use and caches them.
mapper = expression_mapper.ExpressionMapper.from_remote(
    gnm_specs.GNMMajorVersion.V4,
    # Or GNMRemoteSource.HUGGING_FACE / GNMRemoteSource.KAGGLE.
    source=gnm_shape_specs.GNMRemoteSource.HTTP,
)

# Full GNM v4.0 HEAD PCA expression coefficients of shape [1, 383].
expression = np.zeros((1, 383), dtype=np.float32)
openxr_parameters = mapper(expression)  # [1, 68] float32 in [0.0, 1.0]
```

The default `HTTP` source downloads directly over HTTPS from Hugging Face
without extra SDKs; `HUGGING_FACE` and `KAGGLE` use the `huggingface_hub` and
`kagglehub` SDKs. Use `ExpressionMapper.from_path` for local files.
`ExpressionMapper` accepts arbitrary leading batch dimensions
`(*batch_shape, 383)` and returns `float32` NumPy arrays of shape
`(*batch_shape, 68)`. For sequential animation, optional frame-by-frame
post-processors (`SelectiveSmoothingPostprocessor`, `TonguePostprocessor`, and
`EyeWinkPostprocessor`) are available separately in
`gnm.shape.conversion.openxr.pca_to_openxr.postprocessing.animation_signal_postprocessor`.

---

## Intended Use

### Primary Intended Uses

- **Real-Time Tracking Conversion:** Converting live GNM v4.0 `HEAD` PCA
  expression parameters into OpenXR `XR_ANDROID_face_tracking` blendshape
  parameters to drive real-time 3D avatar facial and tongue animation for
  telepresence, XR headsets, and game engines.
- **Offline Expression Conversion:** Running batch conversion of recorded or
  synthetic GNM v4.0 facial and tongue performances into OpenXR blendshape
  sequences for VFX and animation pipelines.

### Primary Intended Users

Computer vision and computer graphics researchers, machine learning engineers,
XR developers, and technical artists building 3D avatars and facial animation
workflows.

### Out-of-Scope Use Cases

- **Eye-Gaze Estimation:** The 8 `eyes_look_*` channels always output `0.0`.
  Applications must source gaze from dedicated eye tracking or GNM eyeball
  joint rotations.
- **Non-GNM v4.0 Inputs:** Expects full 383-dimensional GNM v4.0 `HEAD` PCA
  expression vectors; inputs from other GNM versions or other 3D Morphable
  Models (such as FLAME or Basel) are incompatible without basis conversion.
- **Biometric Identification:** This model only converts between expression
  bases and is independent of subject identity; identity recognition and
  biometric identification are out of scope and unsupported.
- **Medical Diagnostics:** Not intended or certified for clinical diagnosis,
  speech therapy evaluation, or facial-palsy assessment.

---

## Training and Evaluation Data

- **Training Data:** Synchronized multi-view studio captures of consented
  participants across diverse demographic groups performing varied facial
  expressions (203,852 frames), combined with curated synthetic OpenXR facial
  poses and synthetic 3D tongue articulation data without human PII.
- **Evaluation Data:** Balanced multi-view studio evaluation set of 7,282
  held-out samples across 149 subjects (75 female, 74 male) spanning 91
  expression steps, using multi-view reconstructed 3D GNM v4.0 expression
  ground truth disjoint from training and stratified across gender, age
  cohorts, ethnic backgrounds, and Monk Skin Tone categories.

---

## Quantitative Analysis & Fairness

Evaluated with full-head 3D Vertex RMSE (in millimeters across all 17,821 GNM
`HEAD` vertices, comparing ground-truth PCA-deformed meshes against predicted
OpenXR meshes) on the 7,282-sample evaluation set (overall mean 1.442 mm,
median 1.156 mm) across gender (female, male), age brackets (13-19, 20-35,
36-55, 56+), 8 ethnicity categories, and Monk Skin Tone (MST 1-10).

| Slice | GNM v4.0 OpenXR Expression Mapper (Vertex RMSE) |
| :--- | :--- |
| **Gender (Female vs. Male)** | Subject-level mean 1.38 vs. 1.47 mm (p = 0.276); per-sample median 1.123 vs. 1.192 mm |
| **Ethnicity × Gender (16 groups)** | Medians 0.96-1.35 mm across all 8 ethnicity categories |
| **Age × Gender (8 groups)** | Medians 1.06-1.31 mm across all 4 age brackets |
| **Skin Tone (MST 1-10)** | Medians 1.00-1.34 mm with no monotonic trend across skin tones |

The model was also evaluated with membership inference attack (MIA) testing,
indicating low training-data memorization risk.

---

## Speed Benchmark (CPU Runtime)

Measured on an AMD EPYC 7B13 processor (32 physical cores, 64 logical threads,
128 MiB L3 cache) using the C++ LiteRT (TFLite) benchmark binary with the
XNNPACK CPU delegate (`[1, 383]` `float32` input to `[1, 68]` `float32` output,
at least 100 warmup runs and 2,000 timed runs per thread setting):

| Threads | Median Latency (ms) | Mean Latency (ms) | P95 Latency (ms) | Throughput (FPS) |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 0.058 | 0.060 | 0.069 | 17,241 |
| 2 | 0.049 | 0.052 | 0.063 | 20,408 |
| 4 | 0.046 | 0.051 | 0.060 | 21,739 |
| 8 | 0.047 | 0.053 | 0.066 | 21,277 |
| 16 | 0.051 | 0.058 | 0.074 | 19,608 |
| 32 | 0.184 | 0.202 | 0.311 | 5,435 |
| 64 | 0.356 | 0.385 | 0.500 | 2,809 |

Throughput peaks at 4 threads (0.046 ms median, 21,739 FPS), and 1 to 4 CPU
threads is recommended because thread synchronization overhead outweighs
compute on this lightweight MLP above 16 threads. Measured latencies reflect
pure C++ LiteRT execution without Python wrapper overhead.

---

## Limitations & Ethical Considerations

- **Single-Frame Scope:** Runs independently per frame without built-in
  temporal smoothing or post-processing. For sequential animation, apply
  optional post-processors frame by frame downstream.
- **Eye-Gaze Channels Masked:** The 8 `eyes_look_*` outputs always return
  `0.0`; source gaze from dedicated eye tracking or GNM eyeball joint
  rotations.
- **GNM v4.0 Schema Compatibility:** Expects full 383-dimensional GNM v4.0
  `HEAD` PCA expression coefficients; inputs from other GNM versions or other
  3D Morphable Models are incompatible without basis conversion.
- **Demographic Representation:** Evaluation uses demographic categories common
  in computer vision literature, which do not fully represent the spectrum of
  human gender identities or the full diversity of the global population. Users
  should assess fairness and accuracy in their specific applications.

---

## Links & Resources

- **GitHub Repository:** [https://github.com/google/GNM](https://github.com/google/GNM)
- **Kaggle Models (`gnm_head_pca_to_openxr_v4_0`):** [https://www.kaggle.com/models/google/gnm-expression-mapper-v4/tfLite/gnm_head_pca_to_openxr_v4_0](https://www.kaggle.com/models/google/gnm-expression-mapper-v4/tfLite/gnm_head_pca_to_openxr_v4_0)
- **Hugging Face Hub:** [https://huggingface.co/google/gnm-expression-mapper-v4](https://huggingface.co/google/gnm-expression-mapper-v4)

---

## License

This project and model weights are licensed under the
[Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0).
