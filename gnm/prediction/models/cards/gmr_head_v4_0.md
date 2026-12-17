# GMR (GNM Mesh Regressor) - v4.0

[![GitHub Repository](https://img.shields.io/badge/GitHub-google%2FGNM-blue.svg)](https://github.com/google/GNM)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](https://opensource.org/licenses/Apache-2.0)

3D facial parameter regressor for the **GNM v4.0** head model, developed by
Google.

---

## Model Details

### Overview

The **GNM Mesh Regressor (GMR)** is a Vision Transformer (ViT) network that
predicts 3D **GNM** (pronounced *genome*) head parameters (identity, expression,
per-joint rotations, and camera-space root translation) from a single cropped
RGB face image. Its outputs feed directly into the GNM v4.0 parametric head
model for 3D facial reconstruction and tracking.

### Variants & Architecture

**GMR Head** (`gmr_head_v4_0`) pairs a TIPSv2 pre-trained ViT-L image encoder
at 252 × 252 resolution with a transformer cross-attention decoding head that
predicts each GNM parameter group from a dedicated token. It is exported as a
TFLite model (fp32, static batch size 1) alongside a companion `metadata.json`
(~1.6 KB) specifying ROI cropping settings (252 × 252, `expansion_factor`: 0.2,
replicate padding), target GNM schema (`V4_0`, `HEAD`), and serving signatures.

| Variant | Backbone | Format & Approx. Size | Best For |
| :--- | :--- | :--- | :--- |
| **GMR Head** (`gmr_head_v4_0`) | ViT-L (TIPSv2 pre-trained) | TFLite fp32 (~1.87 GB) | High-fidelity 3D face reconstruction and offline fitting |

### Tensor Specification

Two serving signatures are exported: `inference` (default, image only) and
`inference_with_camera_to_image` (image plus ROI camera intrinsics).

| Direction | Key | Shape | Dtype | Description |
| :--- | :--- | :--- | :--- | :--- |
| Input | `color_image` | `[1, 252, 252, 3]` | `uint8` | Single cropped RGB face image, values in `[0, 255]` (static batch size 1) |
| Input | `camera_to_image` | `[1, 3, 3]` | `float32` | 3 × 3 pinhole intrinsics matrix in ROI-crop pixel space (required for `inference_with_camera_to_image`; unused in `inference`) |
| Output | `identity.coefficients` | `[1, 253]` | `float32` | Predicted GNM v4.0 head identity shape PCA basis coefficients |
| Output | `expression.coefficients` | `[1, 383]` | `float32` | Predicted GNM v4.0 head facial expression PCA basis coefficients |
| Output | `rotations.rotmats` | `[1, 4, 3, 3]` | `float32` | Orthonormal 3 × 3 rotation matrices for the 4 GNM head kinematic joints (`ROTMATS`) |
| Output | `translation.camera` | `[1, 3]` | `float32` | Predicted 3D root translation `(x, y, z)` in camera space (meters) |

---

## Quickstart

```python
from gnm import gnm_specs
from gnm.prediction.models import catalog
from gnm.prediction.predictors import gmr
from gnm.shape import gnm_shape_specs
import numpy as np

# Downloads `model.tflite` and `metadata.json` on first use and caches them.
model = gmr.GMRModel.from_remote(
    version=gnm_specs.GNMMajorVersion.V4,
    variant=gnm_shape_specs.GNMShapeVariant.HEAD,
    preset=catalog.GMRModelPreset.VIT_LARGE,
)

# Pre-cropped RGB uint8 face image as a NumPy array of shape [1, 252, 252, 3].
images = np.zeros((1, 252, 252, 3), dtype=np.uint8)
predictions = model.predict(images)

identity = predictions.identity        # [1, 253] identity coefficients
expression = predictions.expression    # [1, 383] expression coefficients
rotations = predictions.rotations      # [1, 4, 3] axis-angle (from ROTMATS)
translation = predictions.translation  # [1, 3] camera-space translation (m)
```

`from_remote` downloads from the HTTP mirror by default; pass
`gnm_shape_specs.GNMRemoteSource.HUGGING_FACE` or `KAGGLE` as `source` to use
another host, or use `GMRModel.from_custom_dir(...)` for local files. For
full-frame images, extract crops with `model.roi_from_box(...)` and call
`model.predict_from_rois(...)`. When camera intrinsics are available, pass
`signature="inference_with_camera_to_image"` to `from_remote(...)` (or
`from_custom_dir(...)`) and supply `camera_to_image` in ROI-crop pixel space
(for example via `intrinsics.crop(rois)`).

---

## Intended Use

### Primary Intended Uses

- **GNM Facial Performance Reconstruction:** Predicting 3D GNM head parameters
  from single images and video frames.
- **Offline Data Annotation:** Batch 3D face annotation for computer vision
  research.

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

- **Training Data:** Photorealistic synthetic head renders covering diverse 3D
  facial identities, hairstyles, clothing, accessories (such as glasses and
  hats), facial expressions, and simulated lighting conditions, combined with
  synchronized multi-view studio captures of consented participants across
  diverse demographic groups.
- **Evaluation Data:** Balanced multi-view studio evaluation set of 7,282 video
  sequences across 149 subjects (75 female, 74 male), evaluating 2D projections
  of reconstructed GNM mesh vertices against multi-view reconstructed 3D ground
  truth projected to 2D.

---

## Quantitative Analysis & Fairness

Evaluated with sequence-level Mean Per-Point Error (MPPE 2D, in pixels) across
gender (female, male), age brackets (13-19, 20-35, 36-55, 56+), 8 ethnicity
categories, and Monk Skin Tone (MST 1-10) on the 7,282-sequence evaluation set.

| Slice | GMR Head (ViT-L TIPSv2) |
| :--- | :--- |
| **Gender (Female vs. Male)** | Mean 6.72 vs. 6.81 px; median 6.43 vs. 6.62 px (p = 0.1379) |
| **Ethnicity × Gender (16 groups)** | Medians 5.91-7.03 px (means 6.13-7.52 px) |
| **Age × Gender (8 groups)** | Medians 6.32-7.61 px (means 6.53-7.71 px) |
| **Skin Tone (MST 1-10)** | Medians 6.07-7.24 px (means 6.31-7.49 px) |

On the same evaluation set (52,283 frames across 7,282 sequences), frame-level
mean 3D reconstruction error is 6.00 mm root-aligned Mean Per-Vertex Error
(MPVE) and 3.06 mm neutral-pose MPVE.

The model was also evaluated with membership inference attack (MIA) testing,
indicating low training-data memorization risk.

---

## Limitations & Ethical Considerations

- **Single-Frame, Single-Face Scope:** GMR runs independently on a single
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
- **Kaggle Models (`gmr_head_v4_0`):** [https://www.kaggle.com/models/google/gmr-v4/tfLite/gmr_head_v4_0](https://www.kaggle.com/models/google/gmr-v4/tfLite/gmr_head_v4_0)
- **Hugging Face Hub:** [https://huggingface.co/google/gmr-v4](https://huggingface.co/google/gmr-v4)

---

## License

This project and model weights are licensed under the
[Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0).
