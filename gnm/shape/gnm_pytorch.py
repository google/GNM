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

"""PyTorch implementation of the GNM face model.

Usage:
  ```
  gnm = gnm_pytorch.GNM.from_remote(
      version=gnm_pytorch.GNMMajorVersion.V3,
      variant=gnm_pytorch.GNMVariant.HEAD,
  )

  # Generate batches of parameters.
  n_batch = 5
  identity = torch.rand(size=(n_batch, gnm.identity_dim))
  expression = torch.rand(size=(n_batch, gnm.expression_dim))
  rotations = torch.rand(size=[n_batch, gnm.num_joints, 3])
  translation = torch.rand(size=(n_batch, 3))

  vertices = gnm(identity, expression, rotations, translation)
  ```
"""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
from typing import Self, override

from absl import logging
from etils import enp
from gnm.shape import gnm_landmarks
from gnm.shape import gnm_xnp
from gnm.shape.data.versions import gnm_specs
import torch

GNMVersion = gnm_specs.GNMVersion
GNMMajorVersion = gnm_specs.GNMMajorVersion
GNMVariant = gnm_specs.GNMVariant
GNMBodyPart = gnm_specs.GNMBodyPart
GNMLandmarksType = gnm_landmarks.GNMLandmarksType
JointRotationFrame = gnm_xnp.JointRotationFrame

GNMRemoteSource = gnm_specs.GNMRemoteSource


@dataclasses.dataclass(frozen=False, eq=False, kw_only=True, init=False)
class GNM(gnm_xnp.GNM, torch.nn.Module):
  """PyTorch batched implementation of the GNM parametric face model.

  GNM is a mesh-generating function. Given identity, expression, joint
  rotation, and translation parameters, it produces vertices of a mesh.

  This PyTorch implementation evaluates a batch of N parameters, and produces
  a batch of vertex positions (N, V, 3).

  The GNM class also surfaces useful data for down-stream users, e.g. the
  names of each expression dimension, and the topology of the mesh.

  Module conversions routed through `_apply` (such as `.to()`, `.double()`,
  `.float()`, `.cpu()`, and `.cuda()`) also convert
  `deformation_rig.skinning_weights` when it is a `torch.Tensor`, replacing the
  frozen `DeformationRig` only when the converted tensor is a new object and
  leaving a non-tensor rig or `None` unchanged.

  `copy.deepcopy` and `without_helper_joints()` deep copy `deformation_rig`.
  PyTorch deep-copies only tensors that are graph leaves, so these raise
  `RuntimeError` for a rig whose weights require grad and were computed from
  other tensors.

  Shape dimensions are denoted:
  * N: Size of batch.
  * V: Number of vertices.
  * J: Number of joints.
  * I: Identity basis dimensionality.
  * K: Number of skeletal PCA identity components (K <= I).
  * E: Expression basis dimensionality.
  * Q: The number of quads in the mesh topology.
  * T: The number of triangles, in a triangulated version of the mesh topology.
  * G: Number of vertex groups.

  Attributes:
    version: The version of the loaded GNM model.
    variant: The variant of the loaded GNM model.
    template_vertex_positions: Vertex positions in the template mesh, (V, 3).
    template_joint_positions: Joint positions in the template GNM, (J, 3).
    vertex_identity_basis: The vertex identity basis of the model, (I, V, 3).
    joint_identity_basis: The joint identity basis of the model, (I, J, 3).
    expression_basis: The vertex expression basis, aka blend-shapes, (E, V, 3).
    identity_names: The name of each identity in the identity basis.
    joint_names: The name of each joint in the skeleton.
    expression_names: The name of each expression in the expression basis.
    joint_parent_indices: Parent's index for each joint in the skeleton, (J,).
    skinning_weights: The model's skinning weights, (J, V).
    quads: The mesh topology as quads, (Q, 4).
    triangles: The mesh topology as triangles, (T, 3).
    quad_uvs: Texture coordinates per quad, (Q, 4, 2). All regions share the
      unit square and overlap there; prefer `quad_uvs_udim`.
    triangle_uvs: Texture coordinates per triangle, (T, 3, 2). All regions share
      the unit square and overlap there; prefer `triangle_uvs_udim`.
    mesh_component_names: The vertex group name corresponding to each separate
      mesh part.
    mirror_indices: The index of each vertex on the other side of the mesh.
    joint_regressor: Mapping from vertices to joints, (J, V).
    pose_correctives_regressor: Optional matrix for pose correctives,
      (9*J, 3*V), or `None` when the model has no linear pose correctives.
    bone_aligned_template_joint_orientations: The bone-aligned rotations for
      each joint, (J, 3, 3). If they do not exist in the GNM npz, they are set
      to the identity matrix. Used to convert joint rotations when
      `rotation_frame` is `JointRotationFrame.BONE_ALIGNED`.
    rotation_frame: The `JointRotationFrame` in which posing methods interpret
      input rotations. Loaded from model metadata when present, and defaults to
      `JointRotationFrame.WORLD_ALIGNED` when omitted.
    vertex_groups: The weights in each vertex group, (G, V).
    vertex_group_names: The name of each vertex group, (G,).
    skeletal_pca_mapping: Optional square (K, K) float mapping matrix `W` with
      K <= I that maps standard normal samples `z` to correlated coefficients of
      the first K identity components through `c = z @ W`. `None` when not
      provided by the model.
    joint_connections: The joint connections of the GNM rig.
    joint_children_indices: A dictionary that contains the joint indices of the
      children of each joint.
    skinning_segmentation: A decomposition of the vertices into separate parts
      based on skinning weights.
    num_vertices: The number of vertices in the mesh V.
    num_joints: The number of joints in the skeleton J.
    identity_dim: The dimensionality of the linear identity basis I.
    expression_dim: The dimensionality of the linear expression basis E.
    edge_list: The quad topology represented as a list of directed edges (E, 2).
    vertex_uvs: Per-vertex UV texture coordinates shaped (V, 2).
    quad_udim_tiles: The UDIM tile number of each quad, (Q,).
    triangle_udim_tiles: The UDIM tile number of each triangle, (T,).
    quad_uvs_udim: Per-quad UDIM texture coordinates, (Q, 4, 2).
    triangle_uvs_udim: Per-triangle UDIM texture coordinates, (T, 3, 2).
  """

  _shape_error_type = RuntimeError

  def __post_init__(self):
    super().__post_init__()
    torch.nn.Module.__init__(self)
    # Register tensors as PyTorch buffers so that Module processes them.
    for field in dataclasses.fields(self):
      val = getattr(self, field.name, None)
      if isinstance(val, torch.Tensor):
        if hasattr(self.__class__, field.name):
          delattr(self.__class__, field.name)
        if field.name in self.__dict__:
          delattr(self, field.name)
        self.register_buffer(field.name, val, persistent=False)

  @override
  def _apply(
      self,
      fn: Callable[[torch.Tensor], torch.Tensor],
      recurse: bool = True,
  ) -> Self:
    """Applies `fn` to buffers and, when tensor-valued, `deformation_rig`.

    Clears the cached landmark tensors when the model's device changes so they
    are re-created on the new device on next use.
    """
    previous_device = (
        self.template_vertex_positions.device
        if isinstance(self.template_vertex_positions, torch.Tensor)
        else None
    )
    super()._apply(fn, recurse=recurse)
    rig = self.deformation_rig
    if rig is not None and isinstance(rig.skinning_weights, torch.Tensor):
      converted_weights = fn(rig.skinning_weights)
      if converted_weights is not rig.skinning_weights:
        self.deformation_rig = dataclasses.replace(
            rig, skinning_weights=converted_weights
        )
    if (
        isinstance(self.template_vertex_positions, torch.Tensor)
        and self.template_vertex_positions.device != previous_device
    ):
      self._landmarks.clear()
    return self

  @classmethod
  def _get_np_module(cls) -> enp.NpModule:
    """Returns the PyTorch backend module."""
    return torch

  def compute_vertex_normals(
      self,
      vertices: torch.Tensor,
  ) -> torch.Tensor:
    """Compute vertex normals for GNM mesh.

    Args:
      vertices: Vertex positions with shape `(..., V, 3)`.

    Returns:
      Vertex normals with shape `(..., V, 3)`.
    """
    batch_dims = vertices.shape[:-2]
    num_vertices = vertices.shape[-2]
    vertices_flat = vertices.reshape(-1, num_vertices, 3)
    batch_size, _, _ = vertices_flat.shape
    num_triangles, _ = self.triangles.shape

    face_vertices = vertices_flat[:, self.triangles, :]
    vertex_0 = face_vertices[..., 0, :]
    vertex_1 = face_vertices[..., 1, :]
    vertex_2 = face_vertices[..., 2, :]
    face_normals_area = torch.cross(
        vertex_1 - vertex_0, vertex_2 - vertex_0, dim=-1
    )

    vertex_normals = torch.zeros_like(vertices_flat)
    batch_indices = (
        torch.arange(batch_size, device=vertices.device)
        .view(batch_size, 1, 1)
        .expand(batch_size, num_triangles, 3)
    )
    vertex_indices = self.triangles.view(1, num_triangles, 3).expand(
        batch_size, num_triangles, 3
    )
    vertex_normals.index_put_(
        (batch_indices, vertex_indices),
        face_normals_area[:, :, None, :],
        accumulate=True,
    )

    normal_magnitudes = torch.linalg.norm(  # pylint: disable=not-callable
        vertex_normals, dim=-1, keepdims=True
    )
    if torch.any(
        torch.isclose(
            normal_magnitudes, torch.tensor(0.0, device=vertices.device)
        )
    ):
      logging.warning(
          'Some vertex normals have zero magnitude. This is unexpected and'
          ' likely indicates triangle collapse.'
      )
    vertex_normals = vertex_normals / torch.maximum(
        normal_magnitudes, torch.tensor(1e-8, device=vertices.device)
    )
    return vertex_normals.reshape(batch_dims + (num_vertices, 3))
