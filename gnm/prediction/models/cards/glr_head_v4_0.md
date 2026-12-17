# GLR (GNM Landmark Regressor) - v4.0

[![GitHub Repository](https://img.shields.io/badge/GitHub-google%2FGNM-blue.svg)](https://github.com/google/GNM)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](https://opensource.org/licenses/Apache-2.0)

Dense 2D facial landmark regressor (729 landmarks: 663 face and 66 tongue)
developed by Google.

---

## Model Details

### Overview

The **GNM Landmark Regressor (GLR)** is a Vision Transformer (ViT) network that
predicts 729 dense 2D facial landmarks (663 face and 66 tongue points;
`dense_663_with_tongue`) and per-point spatial uncertainty estimates from a
single cropped RGB face image. It can be used standalone for 2D facial landmark
detection or paired with the **GNM** (pronounced *genome*) v4.0 head model for
downstream 3D mesh fitting and tracking.

### Variants & Architecture

Both variants pair a ViT image encoder at 448 × 448 resolution with a dense 2D
landmark regression head. They are exported as TFLite models (fp32, static
batch size 1) alongside a companion `metadata.json` (~75 KB) specifying ROI
cropping settings (448 × 448, `expansion_factor`: 0.2, constant padding), the
729 corresponding GNM v4.0 vertex indices, and 637 connectivity edges.

| Variant | Backbone | Format & Approx. Size | Best For |
| :--- | :--- | :--- | :--- |
| **GLR-Small** (`glr_head_small_v4_0`) | ViT Edge XXS (from scratch) | TFLite fp32 (~33 MB) | Low-latency CPU and resource-constrained inference |
| **GLR-Large** (`glr_head_large_v4_0`) | ViT-L (TIPSv2 pre-trained) | TFLite fp32 (~1.59 GB) | High-fidelity tracking and offline fitting |

### Tensor Specification

A single serving signature is exported: `serving_default`.

| Direction | Key | Shape | Dtype | Description |
| :--- | :--- | :--- | :--- | :--- |
| Input | `image` | `[1, 448, 448, 3]` | `uint8` | Single cropped RGB face image, values in `[0, 255]` (static batch size 1) |
| Output | `landmarks_pixel` | `[1, 729, 2]` | `float32` | Unnormalized `(x, y)` ROI pixel coordinates (origin top-left; out-of-frame points may fall outside the crop) for `dense_663_with_tongue` |
| Output | `landmarks_variances` | `[1, 729, 1]` | `float32` | Positive isotropic variance in pixel space (`pixels^2`); lower is more confident |

---

## Quickstart

```python
from gnm import gnm_specs
from gnm.prediction.models import catalog
from gnm.prediction.predictors import landmarks
from gnm.shape import gnm_shape_specs
import numpy as np

# Downloads `model.tflite` and `metadata.json` on first use and caches them.
# Use `LandmarkModelPreset.EDGE_XXS` for GLR-Small (`glr_head_small_v4_0`).
model = landmarks.LandmarkModel.from_remote(
    version=gnm_specs.GNMMajorVersion.V4,
    variant=gnm_shape_specs.GNMShapeVariant.HEAD,
    preset=catalog.LandmarkModelPreset.VIT_LARGE,
)

# Pre-cropped RGB uint8 face image as a NumPy array of shape [1, 448, 448, 3].
images = np.zeros((1, 448, 448, 3), dtype=np.uint8)
predictions = model.predict(images)

coordinates = predictions.coordinates  # [1, 729, 2] ROI pixel coordinates
sigmas = predictions.sigmas            # [1, 729, 1] pixel stddevs (sqrt)
```

`from_remote` downloads from the HTTP mirror by default; pass
`gnm_shape_specs.GNMRemoteSource.HUGGING_FACE` or `KAGGLE` as `source` to use
another host, or use `LandmarkModel.from_custom_dir(...)` for local files. For
full-frame images, call `model.predict_from_image(image)` directly (or extract
crops with `model.roi_from_box(...)` and call `model.predict_from_rois(...)`)
to obtain full-image coordinates (`predictions.image_coordinates`) and
uncertainties (`predictions.image_sigmas`).

---

## Intended Use

### Primary Intended Uses

- **Facial Landmark Detection:** Detecting and tracking dense 2D facial
  landmarks on single images and video frames.
- **GNM Facial Performance Reconstruction:** Providing 2D keypoint
  correspondences and confidence estimates for downstream GNM mesh fitting.
- **Offline Data Annotation:** Batch 2D facial landmark annotation for computer
  vision research.
- **Uncertainty-Aware Filtering:** Filtering or downweighting occluded, blurry,
  or ambiguous keypoints using predicted uncertainty estimates.

### Primary Intended Users

Computer vision and computer graphics researchers, machine learning engineers,
and developers working on 3D avatars for telepresence and facial animation for
VFX.

### Out-of-Scope Use Cases

- **Uncropped Crowd Detection:** Expects a cropped bounding box around a single
  human face; not a multi-person detector.
- **Biometric Surveillance and Identification:** Facial recognition, biometric
  identity profiling, and surveillance are out of scope and unsupported.
- **Medical Diagnostics:** Not intended or certified for clinical diagnosis or
  healthcare assessment.

---

## Training and Evaluation Data

- **Training Data:** Synchronized multi-view studio captures of consented
  participants across diverse demographic groups performing varied facial
  expressions and head rotations, combined with photorealistic synthetic head
  renders covering diverse identities, hairstyles, clothing, accessories (such
  as glasses and hats), facial expressions, head rotations, and lighting.
- **Evaluation Data:** Balanced multi-view studio evaluation set of 7,282 video
  sequences across 149 subjects (75 female, 74 male), using multi-view
  reconstructed 3D ground truth projected to 2D coordinates.

---

## Quantitative Analysis & Fairness

Evaluated with frame-level Mean Per-Point Error (MPPE 2D, in pixels) across
gender (female, male), age brackets (13-19, 20-35, 36-55, 56+), 8 ethnicity
categories, and Monk Skin Tone (MST 1-10) over 52,283 frames across the
7,282-sequence evaluation set.

| Slice | GLR-Small (ViT Edge XXS) | GLR-Large (ViT-L TIPSv2) |
| :--- | :--- | :--- |
| **Gender (Female vs. Male)** | Mean 2.36 vs. 2.40 px | Mean 1.79 vs. 1.81 px |
| **Ethnicity × Gender (16 groups)** | Means 2.16-2.78 px | Means 1.64-2.05 px |
| **Age × Gender (8 groups)** | Means 2.26-2.66 px | Means 1.73-2.08 px |
| **Skin Tone (MST 1-10)** | Means 2.25-2.87 px | Means 1.74-2.19 px |

Both variants were also evaluated with membership inference attack (MIA)
testing, indicating low training-data memorization risk.

---

## Limitations & Ethical Considerations

- **Single-Frame, Single-Face Scope:** GLR runs independently on a single
  cropped face image without a built-in multi-person face detector or temporal
  smoothing. For video or multi-person inputs, pair it with a face detector and
  downstream tracking or smoothing.
- **Demographic Representation:** Evaluation uses demographic categories common
  in computer vision literature, which do not fully represent the spectrum of
  human gender identities or the full diversity of the global population. Users
  should assess fairness and accuracy in their specific applications.

---

## Links & Resources

- **GitHub Repository:** [https://github.com/google/GNM](https://github.com/google/GNM)
- **Kaggle Models (`glr_head_small_v4_0`):** [https://www.kaggle.com/models/google/glr-v4/tfLite/glr_head_small_v4_0](https://www.kaggle.com/models/google/glr-v4/tfLite/glr_head_small_v4_0)
- **Kaggle Models (`glr_head_large_v4_0`):** [https://www.kaggle.com/models/google/glr-v4/tfLite/glr_head_large_v4_0](https://www.kaggle.com/models/google/glr-v4/tfLite/glr_head_large_v4_0)
- **Hugging Face Hub:** [https://huggingface.co/google/glr-v4](https://huggingface.co/google/glr-v4)

---

## License

This project and model weights are licensed under the
[Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0).
