# GNM Body: Generative aNthropometric Model of the Human Body

**License:** [Apache 2.0](https://github.com/google/gnm/blob/main/LICENSE) • **Python:** [3.12+](https://github.com/google/gnm/blob/main/pyproject.toml) • **Webpage:** [google.github.io/GNM/body](https://google.github.io/GNM/body/index.html) • **Package:** [GNM Shape](README.md)

**GNM Body** is an initial, purely linear, differentiable 3D parametric model of
the full human body, head/face, and hands in one unified rig, extending
[GNM Head](README_HEAD.md). This initial release ships without trained pose
correctives (zero neural layers): it combines decoupled PCA identity bases, full
GNM Head facial expressions, bone-aligned 64-joint articulation, and an 88-joint
procedural swing-twist deformation rig across **NumPy**, **JAX**, **PyTorch**,
and **TensorFlow** under the **Apache 2.0** license.

<p align="center">
  <img src="assets/readme/gnm_body_demo.gif" alt="Animated GNM Body meshes deforming across skeleton, body shape, and pose">
</p>

## Key Features

*   **Unified Body, Head & Hands Mesh:** Single 37,105-vertex (37,000-quad / 74,000-triangle) topology covering the full body skin, hands, eyeballs, teeth/gums, and tongue.
*   **Decoupled Identity (352 dims):** Separates 61 bone-aligned skeletal scale modes from 291 fixed-skeleton surface and part modes (body, face, teeth, hand, and eyeball).
*   **Correlated & Per-Bone Skeletal Control:** Includes a 61 × 61 linear
    mapping (`skeletal_pca_mapping`) from standard normal samples to correlated
    per-bone axial length scale deltas (`0.0` = template length, `+1.0` =
    doubled, `-1.0` = zero), so limbs scale together consistently with human
    proportions. Individual bone lengths can also be edited directly using the
    marginal per-bone 1σ scale `np.linalg.norm(gnm.skeletal_pca_mapping, axis=0)`.
*   **Facial Expressions (383 dims):** Shares GNM Head's 383-dimensional facial expression space for controlling eyes, lower face, tongue, and pupils.
*   **Articulated Body Pose (195 DoFs):** Pairs 64 bone-aligned control joints with 24 procedural limb twist helper joints to prevent LBS candy-wrapper collapse without pose correctives.
*   **Multi-Framework & Permissive:** Native **NumPy**, **JAX**, **PyTorch**, and **TensorFlow** backends under **Apache 2.0**.

## Quick Start

See the [GNM Shape README](README.md#installation-instructions) or
[root README](https://github.com/google/gnm/blob/main/README.md#installation)
for installation instructions.

### Loading and Evaluating the Model

Model weights download automatically on first use from public CDNs (Hugging Face
Hub / Kaggle Models) and cache in `~/.cache/gnm/models/`.

```python
from gnm.shape import gnm_numpy
import numpy as np
import trimesh

# Load GNM Body (downloads and caches on first run).
gnm = gnm_numpy.GNM.from_remote(
    version=gnm_numpy.GNMMajorVersion.V4,
    variant=gnm_numpy.GNMVariant.BODY,
)

# Zero parameters yield the ground-planted A-pose template (1.708 m).
identity = np.zeros(gnm.identity_dim, dtype=np.float32)       # (352,)
expression = np.zeros(gnm.expression_dim, dtype=np.float32)   # (383,)
rotations = np.zeros((gnm.num_joints, 3), dtype=np.float32)   # (64, 3)
translation = np.zeros((3,), dtype=np.float32)                # (3,)

vertices = gnm(
    identity=identity,
    expression=expression,
    rotations=rotations,
    translation=translation,
)
trimesh.Trimesh(vertices=vertices, faces=gnm.triangles, process=False).export(
    "gnm_body.obj"
)
```

*   **Local file:** `gnm_numpy.GNM.from_custom_file("/path/to/gnm_body.npz")`.
*   **Other backends:** Use `gnm_pytorch`, `gnm_jax`, or `gnm_tensorflow` directly, or convert via `gnm_pytorch.GNM.from_gnm(gnm)`.
*   **Batching:** All inputs support arbitrary leading batch dimensions `[A1, ..., An]` and default to zero when omitted.

### Skeletal Proportion Sampling & Per-Bone Editing

The model's skeletal identity entries (`skel_<joint>`) directly represent
per-bone axial length scale deltas along each parent -> child bone (`0.0` =
template length; typical 1σ variation is
`np.linalg.norm(gnm.skeletal_pca_mapping, axis=0)`, with `+1.0` doubling length
and `-1.0` collapsing to zero). To
sample realistic correlated human proportions from standard normal PCA latents
`z ~ 𝒩(0, I)`, multiply `z` on the right by `gnm.skeletal_pca_mapping` to
obtain the per-bone inputs. Query component indices dynamically via `gnm_utils`
rather than hardcoding slices:

```python
from gnm.shape import gnm_utils

identity_indices = gnm_utils.region_to_component_indices_map(
    gnm_utils.BasisType.IDENTITY, gnm
)
random_generator = np.random.default_rng(0)
identity = np.zeros(gnm.identity_dim, dtype=np.float32)

# Sample correlated skeletal proportions in PCA space -> per-bone scales.
skeletal_indices = identity_indices["skel"]
z_skeletal = random_generator.standard_normal(len(skeletal_indices)).astype(
    np.float32
)
identity[skeletal_indices] = z_skeletal @ gnm.skeletal_pca_mapping

# Sample independent body, face, and hand identity residuals.
for region in ("body", "face", "hand"):
  indices = identity_indices[region]
  identity[indices] = random_generator.standard_normal(len(indices))
vertices_sampled = gnm(identity=identity)

# Direct per-bone edit: lengthen both thighs (left/right_leg -> knee) by +1.5 std.
bone_standard_deviations = np.linalg.norm(gnm.skeletal_pca_mapping, axis=0)
skeletal_name_to_offset = {
    gnm.identity_names[index]: offset
    for offset, index in enumerate(skeletal_indices)
}
bone_edit = np.zeros(gnm.identity_dim, dtype=np.float32)
for bone in ("skel_left_knee", "skel_right_knee"):
  offset = skeletal_name_to_offset[bone]
  bone_edit[skeletal_indices[offset]] = 1.5 * bone_standard_deviations[offset]
vertices_edited = gnm(identity=bone_edit)
```

## Model Specification

Total control space (GNM Body v4): **930 DoFs** (352 identity + 383 expression +
195 pose).

### Identity (`[batch_size, 352]`)

Sample `skel_*` via `z @ skeletal_pca_mapping` (`z ~ 𝒩(0, I₆₁)`) or ±3 ×
`np.linalg.norm(gnm.skeletal_pca_mapping, axis=0)`; typical range for
residual/part PCA modes is -3 to +3 standard deviations. In code, look up
component indices dynamically via
`gnm_utils.region_to_component_indices_map(gnm_utils.BasisType.IDENTITY, gnm)`
rather than hardcoding the table slices below.

| Slice | Count | Names | Active Support & Joint Coupling |
| :--- | :---: | :--- | :--- |
| `[0:61]` | **61** | `skel_*` | All 61 non-root, non-eye bones (5 spine/head, 24 R & 24 L arm/hand/fingers, 4 R & 4 L leg/foot); sole driver of all 62 non-eye joints (ground-planted & root-centered) |
| `[61:161]` | **100** | `body_000`–`099` | Full mesh (37,105 v) soft-tissue build; 0 shift on all 62 non-eye joints (`left_eye`/`right_eye` co-adapt) |
| `[161:261]` | **100** | `face_000`–`099` | Head/face residual (17,711 v); 0 shift on all 62 non-eye joints (`left_eye`/`right_eye` co-adapt) |
| `[261:341]` | **80** | `teeth_000`–`079` | Upper & lower teeth/gums (2,880 v); 0 joint shift |
| `[341:349]` | **8** | `hand_000`–`007` | Shared left & right hand identity residuals (6,664 v); 0 joint shift |
| `[349:352]` | **3** | `eyes_000`–`002` | Eyeballs (1,542 v); 0 joint shift |

### Expression (`[batch_size, 383]`)

Identical ordering and naming to GNM Head (typical range -3 to +3): **100**
`left_eye_region` + **100** `right_eye_region` (mirrored) + **150**
`lower_face_region` + **32** tongue (`tongue_mean` + `tongue_000`–`030`) +
**1** `pupils_000`.

### Articulated Pose & Deformation Rig (195 DoFs)

*   **Inputs:** `rotations` `[batch_size, 64, 3]` (bone-aligned local
    axis-angle, radians; `gnm.rotation_frame` is
    `gnm_numpy.JointRotationFrame.BONE_ALIGNED`) and `translation`
    `[batch_size, 3]` (root `hips`, meters). Convert frames with
    `gnm.bone_aligned_to_world_aligned_rotations` /
    `gnm.world_aligned_to_bone_aligned_rotations`.
*   **64 Control Joints:**
    *   **Torso, Head & Eyes (8):** `hips` (root), `spine_1`, `spine_2`, `spine_3`, `neck`, `head`, `left_eye`, `right_eye`
    *   **Arms & Hands (24/side):** `{left,right}_shoulder`,
        `{left,right}_arm`, `{left,right}_elbow`, `{left,right}_hand`, plus 4
        joints per finger
        (`{left,right}_hand_{thumb,index,middle,ring,pinky}_{1..4}`)
    *   **Legs & Feet (4/side):** `{left,right}_leg`, `{left,right}_knee`, `{left,right}_foot`, `{left,right}_toe_base`
*   **88-Joint Swing-Twist Rig (`gnm.deformation_rig`):** Adds 24 limb twist
    helpers (`{left,right}_{arm,elbow,leg,knee}_twist_{1..3}`, with 0.25, 0.50,
    0.75 fractions on `{left,right}_arm`, `{left,right}_elbow`,
    `{left,right}_leg`, `{left,right}_knee`; `elbow` is driven by `hand` and
    `knee` by `foot`) and removes proximal self-twist on `{left,right}_arm` and
    `{left,right}_leg` (0.0 fraction). Use `gnm.without_helper_joints()` for a
    collapsed 64-joint LBS copy.

### Mesh Topology, Vertex Groups & UDIM UV Mapping

The 37,105-vertex (37,000-quad / 74,000-triangle) mesh comprises 6 components
mapped onto the same **7 Mari/OpenUSD UDIM tiles (1001–1007)** as GNM Head
(`1001 + u + 10 * v`), enabling direct texture reuse for eyes, teeth/gums, and
tongue:

| UDIM Tile | Region / Component | Vertices | Quads | Vertex Group(s) |
| :---: | :--- | :---: | :---: | :--- |
| 1001 | Body, head & hands skin | 31,750 | 31,748 | `skin` |
| 1002 | Left eye interior (sclera, iris, pupil) | 385 | 372 | `left_eye` ∩ `eye_interiors` |
| 1003 | Left eye exterior (cornea) | 386 | 384 | `left_eye` ∩ `eye_exteriors` |
| 1004 | Right eye interior (sclera, iris, pupil) | 385 | 372 | `right_eye` ∩ `eye_interiors` |
| 1005 | Right eye exterior (cornea) | 386 | 384 | `right_eye` ∩ `eye_exteriors` |
| 1006 | Upper & lower teeth and gums | 2,880 | 2,828 | `upper_teeth_and_gums`, `lower_teeth_and_gums` |
| 1007 | Tongue | 933 | 912 | `tongue` |

```python
gnm.quad_uvs_udim       # [37000, 4, 2], u in [0, 7)
gnm.quad_udim_tiles     # [37000], values in 1001..1007
gnm.triangle_uvs_udim   # [74000, 3, 2]
gnm.triangle_udim_tiles # [74000]
```

> [!WARNING]
> Prefer `quad_uvs_udim` / `triangle_uvs_udim` over legacy `quad_uvs` /
> `triangle_uvs`. Legacy per-region UVs overlap inside `[0, 1]²`, causing
> texture collisions if applied as a single image.

The archive also includes **53** named vertex groups (`gnm.vertex_group_names`,
46 shared with GNM Head plus 7 body-specific groups: `head` [17,821 v],
`body_identity_pca`, `feet_bases`, `left_forearm`, `left_hand`,
`right_forearm`, and `right_hand`) and exact left-right vertex correspondence
(`gnm.mirror_indices`).

### Compatibility with GNM Head

*   **Compatible:** Shares the same linear-plus-LBS model formulation, forward
    pass, multi-framework `gnm.shape` API, head mesh topology (17,821-vertex
    `head` group), internal head UDIM tiles (1002–1007), and 383-dim facial
    expression basis (expression vectors transfer directly).
*   **Not directly compatible:** Does **not** share the same identity
    parametrization as GNM Head (352 decoupled skeletal, body, residual-face,
    teeth, hand, and eye dims vs. GNM Head's 253 standalone head, teeth, and eye
    dims). GNM Head identity coefficients cannot be plugged directly into GNM
    Body's `face_*` slice because GNM Body's 100 face modes represent a
    decoupled residual relative to the skeletal and body bases.

## Data Provenance, Privacy, and Limitations

### Non-Representativeness, Consent, and Privacy Verification

Generated body, head, and hand meshes represent population-level statistical
combinations and do not correspond to or represent any particular individual.
All internal scan captures used during training were collected with participant
consent, and Membership Inference Attack (MIA) evaluations verify the
non-identifying nature of the released model.

No raw scans, images, skin textures, per-subject parameters, or demographic
metadata are distributed. The model outputs textureless 3D geometry only and
runs locally without telemetry.

### Limitations

*   **Human Representation:** Training data comes from geographically concentrated adult cohorts (primarily North America and Europe) and does not reflect full global diversity.
*   **Geometry Only:** Models bare, minimally clothed surface geometry without hair, clothing, accessories, or photographic skin albedo.
*   **Initial Release Without Trained Pose Correctives:** This initial body
    model intentionally omits trained pose correctives. While the 88-joint
    swing-twist rig prevents limb candy-wrapper twisting, extreme bends or
    contortions may exhibit standard LBS volume loss or localized
    self-intersections.

## Contributing & License

Contributions are welcome (see
[CONTRIBUTING.md](https://github.com/google/gnm/blob/main/CONTRIBUTING.md)).
Licensed under the Apache License, Version 2.0
([LICENSE](https://github.com/google/gnm/blob/main/LICENSE)).
