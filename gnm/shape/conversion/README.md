# GNM Conversion

`gnm.shape.conversion` converts GNM PCA expression coefficients to and from
external animation rig standards.

## OpenXR Expression Conversion (`gnm.shape.conversion.openxr`)

Converts between GNM `HEAD` PCA expression coefficients and OpenXR
`XR_ANDROID_face_tracking` blendshape parameters:

-   **PCA -> OpenXR** uses a learned LiteRT mapper. See the
    [OpenXR Expression Mapper model card](models/cards/v4/openxr_expression_mapper.md)
    for its architecture, tensor specification, and evaluation.
-   **OpenXR -> PCA** uses a regularized least-squares projection between the
    GNM `HEAD` and `OPENXR_HEAD` expression bases.

Main APIs:

1.  **`openxr_conversion.OpenXRConversion`**: Entry point for both directions
    (`pca_to_openxr`, `openxr_to_pca`). Loads models lazily on the first call
    and accepts arbitrary leading batch dimensions.
2.  **`pca_to_openxr.expression_mapper.ExpressionMapper`**: Standalone LiteRT
    mapper (`from_remote`, `from_path`, `from_tflite_bytes`).
3.  **`pca_to_openxr.eye_look_converter.EyeLookConverter`**: Fills the OpenXR
    `eyes_look_*` parameters from GNM eye joint rotations. `pca_to_openxr`
    runs it when both `left_eye_rotation` and `right_eye_rotation` are given.
4.  **`openxr_to_pca.openxr_to_pca_converter.OpenXRToPCAConverter`**:
    Standalone least-squares converter built from given `HEAD` and
    `OPENXR_HEAD` GNM models.
5.  **`pca_to_openxr.postprocessing.animation_signal_postprocessor`**: Optional
    `SelectiveSmoothingPostprocessor`, `TonguePostprocessor`, and
    `EyeWinkPostprocessor`. They keep state across frames, so `pca_to_openxr`
    does not apply them; run them frame by frame on animation sequences.

### Usage Example

```python
from gnm import gnm_specs
from gnm.shape.conversion.openxr import openxr_conversion
from gnm.shape.conversion.openxr.pca_to_openxr.postprocessing import animation_signal_postprocessor

conversion = openxr_conversion.OpenXRConversion.from_remote(
    gnm_specs.GNMMajorVersion.V4
)

# PCA -> OpenXR: downloads and loads the mapper on the first call.
openxr_parameters = conversion.pca_to_openxr(head_expressions)

# OpenXR -> PCA: downloads and loads GNM HEAD and OPENXR_HEAD on the first call.
pca_expressions = conversion.openxr_to_pca(openxr_parameters)

# Optional post-processing of an animation sequence, one frame at a time.
postprocessors = [
    animation_signal_postprocessor.SelectiveSmoothingPostprocessor(),
    animation_signal_postprocessor.TonguePostprocessor(),
    animation_signal_postprocessor.EyeWinkPostprocessor(),
]
postprocessed_frames = []
for frame_parameters in conversion.pca_to_openxr(head_sequence):
  for postprocessor in postprocessors:
    frame_parameters = postprocessor.postprocess(frame_parameters)
  postprocessed_frames.append(frame_parameters)
```

If `HEAD` and `OPENXR_HEAD` GNM models are already loaded (for example with
`GNM.from_remote` or `GNM.from_custom_file`), pass them as `pca_gnm` and
`openxr_gnm` to `OpenXRConversion.from_remote` so `openxr_to_pca` does not load
them again.

### Eye Look Parameters from Eye Rotations

The LiteRT mapper sets `eyes_look_*` to 0. To fill them, pass both eye joint
rotations (axis-angle in radians, shape `(*batch_shape, 3)`) to
`pca_to_openxr`. Apply any postprocessors to its output.

```python
# `rotations` are the joint rotations of GNM model `gnm` with shape
# (*batch_shape, num_joints, 3) for the same frames as `head_expressions`.
openxr_parameters = conversion.pca_to_openxr(
    head_expressions,
    left_eye_rotation=rotations[..., gnm.joint_names.index('left_eye'), :],
    right_eye_rotation=rotations[..., gnm.joint_names.index('right_eye'), :],
)
```
