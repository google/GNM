# GNM Shape

[![CI Linux](https://github.com/google/gnm/actions/workflows/ci-shape-linux.yml/badge.svg)](https://github.com/google/gnm/actions/workflows/ci-shape-linux.yml)
[![CI macOS](https://github.com/google/gnm/actions/workflows/ci-shape-macos.yml/badge.svg)](https://github.com/google/gnm/actions/workflows/ci-shape-macos.yml)
[![CI Windows](https://github.com/google/gnm/actions/workflows/ci-shape-windows.yml/badge.svg)](https://github.com/google/gnm/actions/workflows/ci-shape-windows.yml)
[![Lint](https://github.com/google/gnm/actions/workflows/lint.yml/badge.svg)](https://github.com/google/gnm/actions/workflows/lint.yml)

**GNM** is a state-of-the-art parametric 3D statistical model of the human head
and body, learned from a large dataset of 3D scans. It provides fine-grained
control over body and facial identity, facial expressions, and head and body
pose. This package contains the core NumPy, JAX, PyTorch, and TensorFlow based
GNM shape model implementations, along with tools for visualization and semantic
sampling of parameters.

## Models

For model-specific features, parameter specifications, interactive demos, UV
mapping, limitations, and citations, see the dedicated model guides:

*   **[GNM Head](README_HEAD.md)** — High-fidelity parametric 3D statistical
    model of the human head with controllable facial skin, eyeballs, teeth, and
    tongue, plus semantic parameter sampling and interactive demos
    ([Webpage](https://google.github.io/GNM/head/index.html) ·
    [Technical Report](https://arxiv.org/abs/2607.23687)).
*   **[GNM Body (Preview)](README_BODY.md)** — Unified, purely linear 3D
    parametric model of the full human body, head/face, and hands with decoupled
    skeletal and soft-tissue identity, facial expressions, and an articulated
    swing-twist rig ([Webpage](https://google.github.io/GNM/body/index.html)).

<p align="center">
  <img src="assets/readme/gnm_shape_teaser.gif" alt="Animated GNM Head and GNM Body meshes deforming across identity, expression, and pose">
</p>

## Project Structure

```text
gnm/shape/
├── conversion/             # PCA <-> OpenXR expression conversion utilities
├── data/                   # GNM model assets and versions
│   ├── landmarks/          # Sparse landmark definitions (.txt)
│   ├── semantic_sampler/   # Pre-trained .npz semantic sampling models
│   ├── textures/           # Model textures (.png)
│   └── versions/           # Model specifications and catalog definitions
├── demos/                  # Interactive demo notebooks (.ipynb)
├── fitting_utils/          # Shared optimization helper functions
├── oss_data_loaders/       # Remote CDN model download and caching utilities
├── visualization/          # Rendering and camera projection utilities
├── gnm_base.py             # Base GNM class definitions
├── gnm_common.py           # Shared backend-agnostic array and kinematics helpers
├── gnm_data_loader.py      # Dynamic model loaders and checkers
├── gnm_data_schema.py      # Input/output data validation schemas
├── gnm_deformation_rig.py  # Swing-twist deformation rig with helper joints
├── gnm_factory_mixins.py   # Shared factory method mixins for GNM classes
├── gnm_jax.py              # JAX implementation of GNM
├── gnm_jupyter_viewer.py   # Interactive Jupyter 3D mesh viewer
├── gnm_landmarks.py        # Sparse landmark utilities
├── gnm_numpy.py            # NumPy implementation of GNM (primary)
├── gnm_pytorch.py          # PyTorch implementation of GNM
├── gnm_shape_specs.py      # Shape version, variant, and remote source enums
├── gnm_shape_specs_utils.py # Helpers for resolving shape version specifications
├── gnm_tensorflow.py       # TensorFlow implementation of GNM
├── gnm_typing.py           # Shared array and type annotations
├── gnm_udim.py             # UDIM tile definitions and region mappings
├── gnm_utils.py            # General shape model utility helpers
├── gnm_xnp.py              # Generic etils.enp-backed GNM implementation
├── semantic_sampler.py     # Semantic parameter sampling (identities/expressions)
├── README.md               # GNM Shape overview, installation, and getting started
├── README_BODY.md          # GNM Body model guide and specification
└── README_HEAD.md          # GNM Head model guide, demos, and specification
```

## Installation Instructions

See the [root README](https://github.com/google/gnm/blob/main/README.md#1-environment)
for environment setup.

Clone the repository and install the package using `pip` into your active
environment. You can install only the backend frameworks you need:

```bash
git clone https://github.com/google/gnm.git
cd gnm
```

*   **Core (NumPy + TensorFlow only):**

    ```bash
    pip install -e .
    ```

*   **With JAX support:**

    ```bash
    pip install -e ".[jax]"
    ```

*   **With PyTorch support:**

    ```bash
    pip install -e ".[pytorch]"
    ```

*   **With Mitsuba rendering support:**

    ```bash
    pip install -e ".[mitsuba]"
    ```

*   **All GNM Shape backends and Mitsuba:**

    ```bash
    pip install -e ".[shape-all]"
    ```

*   **All supported frameworks and development tools:**

    ```bash
    pip install -e ".[shape-all,dev]"
    ```

## Getting Started

### Loading the GNM Model

The core models can be loaded as follows. Model weights are downloaded
automatically on first use from remote CDNs (such as Hugging Face Hub or
Kaggle Models) and cached locally (in `~/.cache/gnm/models/` by default).

```python
from gnm.shape import gnm_numpy
import numpy as np
import trimesh  # For visualization

# Load the GNM Head model (automatically downloads from CDN on first run).
gnm_head = gnm_numpy.GNM.from_remote(
    version=gnm_numpy.GNMMajorVersion.V4,
    variant=gnm_numpy.GNMVariant.HEAD,
)

# Load the GNM Body model (automatically downloads from CDN on first run).
gnm_body = gnm_numpy.GNM.from_remote(
    version=gnm_numpy.GNMMajorVersion.V4,
    variant=gnm_numpy.GNMVariant.BODY,
)

# Get the template (average) meshes.
head_template_vertices = gnm_head.template_vertex_positions
head_faces = gnm_head.triangles

body_template_vertices = gnm_body.template_vertex_positions
body_faces = gnm_body.triangles

# Save or visualize the meshes (example using trimesh).
head_mesh = trimesh.Trimesh(
    vertices=head_template_vertices, faces=head_faces, process=False
)
# head_mesh.show()
head_mesh.export("template_head.obj")

body_mesh = trimesh.Trimesh(
    vertices=body_template_vertices, faces=body_faces, process=False
)
# body_mesh.show()
body_mesh.export("template_body.obj")
```

### Loading a GNM Model from a Custom File

A GNM model can also be loaded from a local `.npz` model file (e.g. one that
you downloaded manually). The file must contain the required model fields;
`rotation_frame`, `skeletal_pca_mapping`, `pose_correctives_regressor`, and the
deformation rig are optional. Unknown fields are ignored with a warning.

When saving a model with helper joints, `to_numpy_data_dict()` returns a
NumPy-backed rig object. Remove it from the dictionary and merge the arrays
from `rig.to_flat_dict()` before calling `np.savez` so the archive can be
loaded without pickling.

```python
gnm = gnm_numpy.GNM.from_custom_file("/path/to/custom_gnm.npz")
```

### Basic Parameter Manipulation

You can generate a mesh by providing parameters for identity, expression,
joint rotations, and translation (shown below with `gnm_head`; the same call
works for `gnm_body`). Check `gnm.rotation_frame` before reusing rotations:
v4 Head uses world-aligned axes, while v4 Body uses bone-aligned axes.

```python
import trimesh

gnm = gnm_head  # or gnm_body

# Zero parameters result in the template mesh.
identity = np.zeros(gnm.identity_dim)
expression = np.zeros(gnm.expression_dim)
rotations = np.zeros((gnm.num_joints, 3))  # Axis-angle
translation = np.zeros((3,))

vertices = gnm(identity, expression, rotations, translation)
mesh = trimesh.Trimesh(vertices=vertices, faces=gnm.triangles, process=False)
mesh.show()
```

## Model Details, Demos, and Citations

See the individual model guides for detailed documentation, parameter
specifications, interactive demos, UV mapping, limitations, and citations:

*   **[GNM Head Guide](README_HEAD.md)**
*   **[GNM Body Guide](README_BODY.md)**

## Contributing
We'd love to accept your patches and contributions to this project! See
[CONTRIBUTING.md](https://github.com/google/gnm/blob/main/CONTRIBUTING.md)
for more information on how to get started and how we handle external
contributions.

## License
This project is licensed under the Apache License, Version 2.0. See the
[LICENSE](https://github.com/google/gnm/blob/main/LICENSE) file for details.
