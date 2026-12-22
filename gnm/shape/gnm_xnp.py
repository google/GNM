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

"""Unified backend-agnostic implementation of the GNM model using etils.enp."""

from __future__ import annotations

import abc
import collections
from collections.abc import Mapping, Sequence
import copy
import dataclasses
import functools
from typing import Any, Self

from absl import logging
from etils import enp
from gnm.shape import gnm_base
from gnm.shape import gnm_common
from gnm.shape import gnm_data_schema
from gnm.shape import gnm_deformation_rig
from gnm.shape import gnm_landmarks
from gnm.shape import gnm_typing
from gnm.shape import gnm_udim
from gnm.shape.data.versions import gnm_specs
import numpy as np
import numpy.typing as npt

enpt = gnm_typing.enpt

_NONZERO_THRESHOLD = 1e-4
_EPSILON = 1e-8

JointRotationFrame = gnm_data_schema.JointRotationFrame


def _collapsed_weights_for_model(
    rig: gnm_deformation_rig.DeformationRig,
) -> enpt.FloatArray['J V']:
  """Returns the collapsed (J, V) weights of `rig` to store on a model.

  The weights of a rig without helper joints are returned as stored. Weights
  summed over helper rows are a new array, which on PyTorch is detached from
  the autograd graph: `copy.deepcopy` accepts only tensors that are graph
  leaves, so a model holding the summed weights of a rig whose weights require
  grad could not be deep-copied.

  Args:
    rig: Deformation rig whose weights are collapsed.
  """
  collapsed = rig.collapsed_skinning_weights()
  if rig.has_helper_joints and enp.lazy.is_torch(collapsed):
    return collapsed.detach()
  return collapsed


def _to_index_array(
    indices: enpt.IntArray,
    reference_array: enpt.Array,
) -> enpt.IntArray:
  """Converts `indices` to int32 on `reference_array`'s backend and device."""
  xnp = enp.get_np_module(reference_array)
  if enp.lazy.is_torch_xnp(xnp):
    if enp.lazy.is_torch(indices):
      return indices.to(device=reference_array.device, dtype=xnp.int32)
    return gnm_common.asarray_like(indices, reference_array, dtype=np.int32)
  return xnp.asarray(indices, dtype=xnp.int32)


@dataclasses.dataclass(frozen=False, kw_only=True, init=False)
class GNM(gnm_base.GNMBase):
  """Backend-agnostic implementation of the GNM parametric model.

  This class is abstract. Use a concrete backend subclass (gnm_numpy.GNM,
  gnm_pytorch.GNM, or gnm_jax.GNM).

  GNM is a mesh-generating function. Given identity, expression, joint
  rotation, and translation parameters, it produces vertices of a mesh.

  The GNM class also surfaces useful data for down-stream users, e.g. the
  names of each expression dimension, and the topology of the mesh.

  Shape dimensions are denoted:
  * V: Number of vertices.
  * J: Number of joints.
  * D: Number of deformation joints (J control joints plus any helper joints).
  * I: Identity basis dimensionality.
  * K: Number of skeletal PCA identity components (K <= I).
  * E: Expression basis dimensionality.
  * Q: The number of quads in the mesh topology.
  * T: The number of triangles, in a triangulated version of the mesh topology.
  * G: Number of vertex groups.
  * P: Number of separate parts of the mesh.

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
    deformation_rig: Optional `DeformationRig` describing the D skinning joints
      of the model when helper joints are present. When `None`, the model skins
      directly with `skinning_weights` over the J control joints.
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

  _shape_error_type = ValueError

  version: gnm_specs.GNMVersion
  variant: gnm_specs.GNMVariant
  template_vertex_positions: enpt.FloatArray
  template_joint_positions: enpt.FloatArray
  vertex_identity_basis: enpt.FloatArray
  joint_identity_basis: enpt.FloatArray
  expression_basis: enpt.FloatArray
  identity_names: Sequence[str]
  joint_names: Sequence[str]
  expression_names: Sequence[str]
  joint_parent_indices: Sequence[int]
  skinning_weights: enpt.FloatArray
  quads: enpt.IntArray
  triangles: enpt.IntArray
  quad_uvs: enpt.FloatArray
  triangle_uvs: enpt.FloatArray
  mesh_component_names: Sequence[str]
  mirror_indices: enpt.IntArray
  joint_regressor: enpt.FloatArray
  pose_correctives_regressor: enpt.FloatArray | None
  bone_aligned_template_joint_orientations: enpt.FloatArray
  rotation_frame: JointRotationFrame
  vertex_groups: enpt.FloatArray
  vertex_group_names: Sequence[str]
  deformation_rig: gnm_deformation_rig.DeformationRig | None
  skeletal_pca_mapping: enpt.FloatArray | None

  def __init__(self, *args: Any, **kwargs: Any) -> None:
    del args, kwargs
    raise TypeError(
        f'{self.__class__.__name__} cannot be instantiated directly via'
        ' constructor. Please use a class factory method such as'
        ' from_remote() or from_gnm().'
    )

  def __post_init__(self):
    self._vertex_group_names_lookup: dict[str, int] = {
        name: i for i, name in enumerate(self.vertex_group_names)
    }
    self._xnp = enp.get_np_module(self.template_vertex_positions)
    self._landmarks: dict[
        gnm_landmarks.GNMLandmarksType,
        tuple[
            enpt.IntArray,
            enpt.FloatArray,
        ],
    ] = {}
    if self.skeletal_pca_mapping is not None:
      self._validate_skeletal_pca_mapping(self.skeletal_pca_mapping)

  @property
  def xnp(self) -> enp.NpModule:
    """Returns the backend module dynamically from GNM array state."""
    return self._xnp

  def __getstate__(self):
    state = self.__dict__.copy()
    state.pop('_xnp', None)
    return state

  def __setstate__(self, state):
    self.__dict__.update(state)
    self._xnp = enp.get_np_module(self.template_vertex_positions)

  @classmethod
  @abc.abstractmethod
  def _get_np_module(cls) -> enp.NpModule:
    """Returns the array module (e.g., np, jnp, torch, tnp) for this backend."""
    raise NotImplementedError(
        f'{cls.__name__} is an abstract backend-agnostic base class and'
        ' does not define a backend array module. Use a concrete backend'
        ' subclass (e.g., gnm_numpy.GNM, gnm_pytorch.GNM).'
    )

  @classmethod
  def _prepare_init_kwargs(
      cls,
      model_data: Mapping[str, Any],
  ) -> dict[str, Any]:
    """Prepares and casts GNM initialization arguments using xnp."""
    xnp = cls._get_np_module()
    init_kwargs = {}

    # Identify type convert functions.
    def as_float_array(val):
      return xnp.asarray(val, dtype=xnp.float32) if val is not None else None

    def as_int_array(val):
      return xnp.asarray(val, dtype=xnp.int32) if val is not None else None

    def as_original(val):
      return val

    def as_rotation_frame(value: object) -> JointRotationFrame:
      if value is None:
        return JointRotationFrame.WORLD_ALIGNED
      if isinstance(value, str):
        return JointRotationFrame(value)
      raise TypeError(
          'rotation_frame must be a JointRotationFrame, str, or None, got'
          f' {type(value).__name__}.'
      )

    def as_deformation_rig(value):
      if value is not None and not isinstance(
          value, gnm_deformation_rig.DeformationRig
      ):
        raise TypeError(
            'deformation_rig must be a DeformationRig or None, got'
            f' {type(value).__name__}.'
        )
      return value

    field_converters = {
        'version': as_original,
        'variant': as_original,
        'template_vertex_positions': as_float_array,
        'template_joint_positions': as_float_array,
        'vertex_identity_basis': as_float_array,
        'joint_identity_basis': as_float_array,
        'expression_basis': as_float_array,
        'identity_names': as_original,
        'joint_names': as_original,
        'expression_names': as_original,
        'joint_parent_indices': as_original,
        'skinning_weights': as_float_array,
        'quads': as_int_array,
        'triangles': as_int_array,
        'quad_uvs': as_float_array,
        'triangle_uvs': as_float_array,
        'mesh_component_names': as_original,
        'mirror_indices': as_int_array,
        'joint_regressor': as_float_array,
        'pose_correctives_regressor': as_float_array,
        'bone_aligned_template_joint_orientations': as_float_array,
        'rotation_frame': as_rotation_frame,
        'vertex_groups': as_float_array,
        'vertex_group_names': as_original,
        'deformation_rig': as_deformation_rig,
        'skeletal_pca_mapping': as_float_array,
    }

    for field_name, converter in field_converters.items():
      val = model_data.get(field_name, None)
      init_kwargs[field_name] = converter(val)

    return init_kwargs

  @classmethod
  def _from_model_data(
      cls,
      model_data: Mapping[str, Any],
  ) -> Self:
    """Creates a GNM instance from a model data dictionary."""
    if not gnm_data_schema.is_model_data_valid(model_data):
      raise ValueError('Validation failed for GNM model data.')
    init_kwargs = cls._prepare_init_kwargs(model_data)
    rig = init_kwargs['deformation_rig']
    init_kwargs['deformation_rig'] = None
    # pylint: disable=no-value-for-parameter
    instance = super(GNM, cls).__new__(cls)
    # pylint: enable=no-value-for-parameter
    for k, v in init_kwargs.items():
      object.__setattr__(instance, k, v)
    instance.__post_init__()
    if rig is not None:
      instance.set_deformation_rig(rig.to_xnp(cls._get_np_module()))
    return instance

  def _validate_deformation_rig(
      self, rig: gnm_deformation_rig.DeformationRig
  ) -> None:
    """Checks that `rig` matches the model's joints, backend, and vertices."""
    rig.validate_for_model(
        joint_names=self.joint_names,
        num_vertices=self.num_vertices,
        xnp=self._get_np_module(),
    )

  def _validate_skeletal_pca_mapping(self, mapping: enpt.FloatArray) -> None:
    """Checks that `mapping` is a square 2D array within `identity_dim`.

    Args:
      mapping: Candidate `skeletal_pca_mapping` array.

    Raises:
      ValueError: If `mapping` is not a square 2D array or if its size exceeds
        `self.identity_dim`.
    """
    shape = tuple(mapping.shape)
    if len(shape) != 2 or shape[0] != shape[1]:
      raise ValueError(
          f'skeletal_pca_mapping must be a square 2D array, got shape {shape}.'
      )
    if shape[0] > self.identity_dim:
      raise ValueError(
          f'skeletal_pca_mapping size {shape[0]} exceeds identity_dim'
          f' ({self.identity_dim}).'
      )

  def set_deformation_rig(
      self, rig: gnm_deformation_rig.DeformationRig | None
  ) -> None:
    """Validates and attaches a deformation rig, or clears it when `None`.

    When `rig` has helper joints, stores `rig` in `self.deformation_rig` and
    updates `self.skinning_weights` to `rig.collapsed_skinning_weights()`. When
    `rig` has no helper joints, clears `self.deformation_rig` to `None` and
    stores `rig.skinning_weights` directly. When `rig` is `None`, clears
    `self.deformation_rig` to `None`, refreshing `self.skinning_weights` from
    the previous rig if one was attached.

    The rig that is validated is `rig`, or the attached `self.deformation_rig`
    when `rig` is `None`, because a rig assigned to the field directly was never
    checked against the model.

    On PyTorch, `skinning_weights` collapsed from helper joints is stored
    detached from the autograd graph, so that the model can be deep-copied when
    the weights of the rig require grad. Posing reads the weights of the
    attached rig and still differentiates them.

    On failure, `self` is left unchanged.

    Args:
      rig: Deformation rig to attach, or `None` to remove helper joints.

    Raises:
      ValueError: If the control joint names of the validated rig differ from
        `self.joint_names`, if its `skinning_weights` shape does not equal
        `(num_deformation_joints, self.num_vertices)` for its number of
        deformation joints, or if `rig` has no helper joints but carries twist
        drivers.
      TypeError: If the `skinning_weights` of the validated rig is not an array
        on this model's backend.
    """
    if rig is None:
      if self.deformation_rig is not None:
        self._validate_deformation_rig(self.deformation_rig)
        collapsed = _collapsed_weights_for_model(self.deformation_rig)
        # Assign `skinning_weights` before `deformation_rig` on every path: on
        # PyTorch, `skinning_weights` is a `torch.nn.Module` buffer and rejects
        # non-tensors with `TypeError`, so this keeps `self` unchanged on error.
        self.skinning_weights = collapsed
        self.deformation_rig = None
      return
    self._validate_deformation_rig(rig)
    if rig.has_helper_joints:
      collapsed = _collapsed_weights_for_model(rig)
      self.skinning_weights = collapsed
      self.deformation_rig = rig
      return
    if (rig.twist_driver_indices != gnm_deformation_rig.NO_TWIST_DRIVER).any():
      raise ValueError(
          'A deformation_rig without helper joints must not have twist drivers:'
          ' the model clears deformation_rig and keeps only skinning_weights.'
      )
    self.skinning_weights = rig.skinning_weights
    self.deformation_rig = None

  def without_helper_joints(self) -> Self:
    """Returns a deep copy of the model without helper joints.

    The returned model is a new instance of the same class and backend as
    `self`, with `deformation_rig` set to `None` and `skinning_weights` holding
    the collapsed (J, V) weights from `self.deformation_rig` (or a deep copy of
    `self.skinning_weights` when `self.deformation_rig` is `None`). `self` is
    left untouched.
    """
    collapsed = copy.deepcopy(self)
    collapsed.set_deformation_rig(None)
    return collapsed

  def to_numpy_data_dict(self) -> dict[str, Any]:
    """Returns a dictionary of the GNM data represented as NumPy arrays.

    All values are copies, so modifying the returned dict (or a GNM created from
    it with `from_gnm()`) never affects this instance, and vice versa.
    `'rotation_frame'` is always emitted as a `JointRotationFrame` (matching
    `'version'` and `'variant'`), which is a `StrEnum` and serializes without
    pickling in `np.savez`.

    When `self.deformation_rig` is set, `'skinning_weights'` holds the
    collapsed (J, V) weights computed from the rig; when it has helper joints,
    `'deformation_rig'` is emitted as a NumPy-backed copy of the rig.
    `'skeletal_pca_mapping'` and `'pose_correctives_regressor'` are emitted as
    NumPy copies when set. Optional keys are omitted when `None` (or when
    `deformation_rig` has no helper joints) so the returned dict can be passed
    directly to `np.savez` without pickling. Callers saving a model that has a
    `deformation_rig` to `.npz` must pop `'deformation_rig'` and flatten it
    with `DeformationRig.to_flat_dict()` first.
    """
    rig = self.deformation_rig
    data_dict = {}
    for field in dataclasses.fields(self):
      if field.name == 'deformation_rig':
        continue
      if rig is not None and field.name == 'skinning_weights':
        continue
      val = getattr(self, field.name)
      if (
          field.name in ('skeletal_pca_mapping', 'pose_correctives_regressor')
          and val is None
      ):
        continue
      if enp.lazy.is_array(val):
        # Convert JAX, PyTorch or TF tensors to numpy. `Tensor.numpy()` may
        # share memory with the tensor, and NumPy arrays are the instance's own
        # buffers, so `np.array` makes the copy.
        if enp.lazy.is_tf(val):
          val = val.numpy()
        elif enp.lazy.is_torch(val):
          val = val.detach().cpu().numpy()
        val = np.array(val)
      else:
        val = copy.deepcopy(val)
      data_dict[field.name] = val
    if rig is not None:
      numpy_rig = rig.to_xnp(np)
      data_dict['skinning_weights'] = numpy_rig.collapsed_skinning_weights()
      if numpy_rig.has_helper_joints:
        data_dict['deformation_rig'] = numpy_rig
    return data_dict

  def _check_parameter_shapes(
      self,
      identity: enpt.FloatArray['...'] | None = None,
      expression: enpt.FloatArray['...'] | None = None,
      rotations: enpt.FloatArray['...'] | None = None,
      translation: enpt.FloatArray['...'] | None = None,
  ) -> None:
    error_type = self._shape_error_type
    if identity is not None:
      if len(identity.shape) < 1 or identity.shape[-1] != self.identity_dim:
        raise error_type(
            f'identity shape mismatch: expected last dim {self.identity_dim},'
            f' got {identity.shape}'
        )
    if expression is not None:
      if (
          len(expression.shape) < 1
          or expression.shape[-1] != self.expression_dim
      ):
        raise error_type(
            'expression shape mismatch: expected last dim'
            f' {self.expression_dim}, got {expression.shape}'
        )
    if rotations is not None:
      if (
          len(rotations.shape) < 2
          or rotations.shape[-2] != self.num_joints
          or rotations.shape[-1] != 3
      ):
        raise error_type(
            'rotations shape mismatch: expected last dims'
            f' {(self.num_joints, 3)}, got {rotations.shape}'
        )
    if translation is not None:
      if len(translation.shape) < 1 or translation.shape[-1] != 3:
        raise error_type(
            'translation shape mismatch: expected last dim 3, got'
            f' {translation.shape}'
        )

  @property
  def _has_pose_correctives(self) -> bool:
    """Whether this model applies pose correctives during evaluation."""
    return self.pose_correctives_regressor is not None

  @enp.check_and_normalize_arrays(strict=False)
  def __call__(
      self,
      identity: enpt.FloatArray['A1 ... An I'] | None = None,
      expression: enpt.FloatArray['A1 ... An E'] | None = None,
      rotations: enpt.FloatArray['A1 ... An J 3'] | None = None,
      translation: enpt.FloatArray['A1 ... An 3'] | None = None,
  ) -> enpt.FloatArray['A1 ... An V 3']:
    """Evaluates the GNM mesh-generating function.

    Input parameters have optional batch dimensions [A1, ..., An]. Parameters
    may be omitted - in this case default values will be substituted.

    Args:
      identity: Identity coefficients, ([A1, ..., An], I). If None, zeros will
        be used.
      expression: Expression coefficients, ([A1, ..., An], E). If None, zeros
        will be used.
      rotations: Joint rotations in axis-angle format, ([A1, ..., An], J, 3).
        Interpreted as bone-aligned when `rotation_frame` is
        `JointRotationFrame.BONE_ALIGNED` and world-aligned otherwise
        (`rotation_frame` comes from model metadata and defaults to
        `JointRotationFrame.WORLD_ALIGNED` when omitted). If None, zeros will be
        used.
      translation: Root-joint translation, ([A1, ..., An], 3). If None, zeros
        will be used.

    Returns:
      Mesh vertices, ([A1, ..., An], V, 3).
    """
    self._check_parameter_shapes(identity, expression, rotations, translation)
    batch_shape = _check_batch_dims(
        identity, expression, rotations, translation
    )

    # Fill in missing parameters.
    if identity is None:
      identity = gnm_common.zeros_with_batch_dims(
          self.template_vertex_positions,
          2,
          (*batch_shape, self.identity_dim),
          dtype=self.template_vertex_positions.dtype,
      )
    if expression is None:
      expression = gnm_common.zeros_with_batch_dims(
          self.template_vertex_positions,
          2,
          (*batch_shape, self.expression_dim),
          dtype=self.template_vertex_positions.dtype,
      )
    if rotations is None:
      rotations = gnm_common.zeros_with_batch_dims(
          self.template_vertex_positions,
          2,
          (*batch_shape, self.num_joints, 3),
          dtype=self.template_vertex_positions.dtype,
      )
    if translation is None:
      translation = gnm_common.zeros_with_batch_dims(
          self.template_vertex_positions,
          2,
          (*batch_shape, 3),
          dtype=self.template_vertex_positions.dtype,
      )

    # Bind pose vertex positions.
    vertices = self.vertex_positions_bind_pose(identity, expression)

    # Bind pose joint positions.
    joints = self.joint_positions_bind_pose(identity)

    # Pose correctives.
    if self._has_pose_correctives:
      pose_correctives = self.compute_pose_correctives(rotations)
      vertices = vertices + pose_correctives

    return self.vertex_positions_world(vertices, joints, rotations, translation)

  @enp.check_and_normalize_arrays(strict=False)
  def vertices_and_landmarks(
      self,
      landmarks_type: gnm_landmarks.GNMLandmarksType,
      identity: enpt.FloatArray['A1 ... An I'] | None = None,
      expression: enpt.FloatArray['A1 ... An E'] | None = None,
      rotations: enpt.FloatArray['A1 ... An J 3'] | None = None,
      translation: enpt.FloatArray['A1 ... An 3'] | None = None,
  ) -> tuple[
      enpt.FloatArray['A1 ... An V 3'],
      enpt.FloatArray['A1 ... An L 3'],
  ]:
    """Evaluates the GNM mesh-generating function and extracts 3D landmarks.

    Args:
      landmarks_type: The type of landmarks to extract.
      identity: Identity coefficients, ([A1, ..., An], I). If None, zeros will
        be used.
      expression: Expression coefficients, ([A1, ..., An], E). If None, zeros
        will be used.
      rotations: Joint rotations in axis-angle format, ([A1, ..., An], J, 3).
        Interpreted as bone-aligned when `rotation_frame` is
        `JointRotationFrame.BONE_ALIGNED` and world-aligned otherwise
        (`rotation_frame` comes from model metadata and defaults to
        `JointRotationFrame.WORLD_ALIGNED` when omitted). If None, zeros will be
        used.
      translation: Root-joint translation, ([A1, ..., An], 3). If None, zeros
        will be used.

    Returns:
      A tuple of (vertices, landmarks) where vertices has shape
      ([A1, ..., An], V, 3) and landmarks has shape ([A1, ..., An], L, 3).
    """
    gnm_landmarks.check_body_part_compatibility(landmarks_type, self.body_part)
    if landmarks_type not in self._landmarks:
      config = gnm_landmarks.load_landmarks(landmarks_type)
      self._landmarks[landmarks_type] = (
          gnm_common.asarray_like(
              config.indices, self.template_vertex_positions, dtype=np.int32
          ),
          gnm_common.asarray_like(
              config.weights, self.template_vertex_positions, dtype=np.float32
          ),
      )
    indices, weights = self._landmarks[landmarks_type]

    vertices = self(
        identity=identity,
        expression=expression,
        rotations=rotations,
        translation=translation,
    )
    weights = enp.compat.astype(weights, vertices.dtype)

    face_vertices = gnm_common.take(vertices, indices, axis=-2, xnp=self.xnp)
    landmarks = self.xnp.sum(face_vertices * weights[..., None], axis=-2)
    return vertices, landmarks

  def vertex_positions_world(
      self,
      vertices: enpt.FloatArray['A1 ... An V 3'],
      joints: enpt.FloatArray['A1 ... An J 3'],
      rotations: enpt.FloatArray['A1 ... An J 3'],
      translation: enpt.FloatArray['A1 ... An 3'],
  ) -> enpt.FloatArray['A1 ... An V 3']:
    """Applies linear blend skinning, using `deformation_rig` when set.

    When `self.deformation_rig` is `None`, skins directly over the J control
    joints with `self.skinning_weights`. When `self.deformation_rig` is set,
    runs forward kinematics over the J control joints, computes the
    `(..., D, 4, 4)` deformation joint transforms (including twist for driven
    rows), and skins `vertices` over the D deformation joints using
    `deformation_rig.skinning_weights` and `joints` gathered by
    `deformation_rig.control_joint_indices`.

    Args:
      vertices: The vertices in the bind pose, ([A1, ..., An], V, 3).
      joints: The control joint positions in the bind pose, ([A1, ..., An], J,
        3).
      rotations: Control joint rotations in axis-angle format, ([A1, ..., An],
        J, 3). Interpreted as bone-aligned when `rotation_frame` is
        `JointRotationFrame.BONE_ALIGNED` and world-aligned otherwise
        (`rotation_frame` comes from model metadata and defaults to
        `JointRotationFrame.WORLD_ALIGNED` when omitted).
      translation: Root-joint translation, ([A1, ..., An], 3).

    Returns:
      The posed vertices after applying linear blend skinning,
      ([A1, ..., An], V, 3).

    Raises:
      ValueError: If `deformation_rig` is set and its `num_control_joints` does
        not equal `self.num_joints`, or if `deformation_rig` has twist drivers
        and `self.bone_aligned_template_joint_orientations` is `None`.
    """
    if self.rotation_frame is JointRotationFrame.BONE_ALIGNED:
      # Convert before branching on the rig, so that forward kinematics and
      # twist both get world-aligned rotations. Checking the shape first keeps
      # a size-1 joint axis from broadcasting silently in the conversion.
      self._check_parameter_shapes(rotations=rotations)
      rotations = self.bone_aligned_to_world_aligned_rotations(rotations)
    rig = self.deformation_rig
    if rig is None:
      return gnm_common.linear_blend_skinning(
          local_vertices=vertices,
          joint_positions=joints,
          rotations=rotations,
          translation=translation,
          skinning_weights=self.skinning_weights,
          joint_parent_indices=self.joint_parent_indices,
      )
    if rig.num_control_joints != self.num_joints:
      raise ValueError(
          f'deformation_rig has {rig.num_control_joints} control joints, but'
          f' joint_names has {self.num_joints} entries.'
      )
    control_transforms = gnm_common.joint_transforms_world(
        joints=joints,
        rotations=rotations,
        translation=translation,
        joint_parent_indices=self.joint_parent_indices,
    )
    deformation_joint_transforms = (
        gnm_deformation_rig.deformation_joint_transforms_world(
            joint_transforms=control_transforms,
            rotations=rotations,
            bone_aligned_template_joint_orientations=(
                self.bone_aligned_template_joint_orientations
            ),
            deformation_rig=rig,
        )
    )
    if rig.has_helper_joints:
      # Gather with the array module of `joints` rather than the module of the
      # model. The `gnm_common` functions called in this method also pick their
      # module from their inputs, so that, for example, a NumPy model can pose
      # JAX or TensorFlow arrays; `asarray_like` also places the index tensor
      # on the device of `joints` for PyTorch.
      xnp = enp.get_np_module(joints)
      deformation_joints = gnm_common.take(
          joints,
          gnm_common.asarray_like(
              rig.control_joint_indices, joints, dtype=np.int32
          ),
          axis=-2,
          xnp=xnp,
      )
    else:
      deformation_joints = joints
    return gnm_common.apply_linear_blend_skinning_with_transforms(
        local_vertices=vertices,
        joint_positions=deformation_joints,
        joint_transforms_world_local=deformation_joint_transforms,
        skinning_weights=rig.skinning_weights,
    )

  apply_linear_blend_skinning = vertex_positions_world

  @property
  def num_vertices(self) -> int:
    """The number of vertices in the mesh V."""
    return self.template_vertex_positions.shape[0]

  @property
  def num_joints(self) -> int:
    """The number of control joints in the skeleton J."""
    return len(self.joint_names)

  @property
  def identity_dim(self) -> int:
    """The dimensionality of the linear identity basis I."""
    return self.vertex_identity_basis.shape[0]

  @property
  def expression_dim(self) -> int:
    """The dimensionality of the linear expression basis E."""
    return self.expression_basis.shape[0]

  @functools.cached_property
  def edge_list(self) -> npt.NDArray[np.integer]:
    """The quad topology represented as a list of directed edges."""
    quads = np.array(self.quads)
    e1 = quads.ravel()
    e2 = np.roll(quads, -1, axis=1).ravel()
    edges = np.stack([np.minimum(e1, e2), np.maximum(e1, e2)], axis=1)
    edge_keys = edges[:, 0] + self.num_vertices * edges[:, 1]
    _, unique_indices = np.unique(edge_keys, return_index=True)
    unique_undirected_edges = edges[unique_indices]
    return np.vstack(
        [unique_undirected_edges, np.fliplr(unique_undirected_edges)]
    )

  @functools.cached_property
  def joint_connections(self) -> npt.NDArray[np.int32]:
    """The bones of the GNM rig."""
    return np.stack(
        [
            np.array(self.joint_parent_indices),
            np.arange(self.num_joints, dtype=np.int32),
        ],
        axis=1,
    )[1:]

  @functools.cached_property
  def joint_children_indices(self) -> Mapping[int, Sequence[int]]:
    """A dictionary mapping each joint index to its children's joint indices."""
    children = collections.defaultdict(list)
    for joint, parent in enumerate(self.joint_parent_indices):
      if joint == 0:
        continue
      children[parent].append(joint)
    return dict(children)

  @functools.cached_property
  def vertex_uvs(self) -> npt.NDArray[np.floating]:
    """Per-vertex UV texture coordinates shaped (V, 2).

    Warning: these do not allow correct texturing across UV-seams. Please use
    per-face UV coordinates when possible. This property is exposed to support
    certain renderers or packages that do not support per-face UVs.

    With per-face UVs, each vertex may have multiple UV coordinates which must
    be reduced to a single one. We assign each vertex the last UV coordinate
    associated with it in the order given by the quad topology.
    """
    logging.warning(
        'These do not allow correct texturing across UV-seams. Please use '
        'per-quad or per-triangle UV coordinates when possible.'
    )
    quads = np.array(self.quads)
    quad_uvs = np.array(self.quad_uvs)
    indices = quads.ravel()
    uvs = quad_uvs.reshape(-1, 2)
    _, last_indices_reversed = np.unique(indices[::-1], return_index=True)
    last_indices = len(indices) - 1 - last_indices_reversed
    vertex_uvs = np.zeros((self.num_vertices, 2), dtype=uvs.dtype)
    vertex_uvs[indices[last_indices]] = uvs[last_indices]
    return vertex_uvs

  def add_vertex_group(
      self,
      name: str,
      value: enpt.FloatArray['V'],  # pyrefly: ignore[unknown-name]
  ) -> None:
    """Adds a new vertex group.

    Args:
      name: The name of the vertex group.
      value: The vertex group values, shape (V,).
    """
    xnp = self.xnp
    if name in self.vertex_group_names:
      raise ValueError(f'Vertex group {name} already exists.')
    if value.ndim != 1 or value.shape[0] != self.num_vertices:
      raise ValueError(
          f'Vertex group must be 1D array of length {self.num_vertices}.'
      )

    self.vertex_groups = xnp.concatenate(
        [self.vertex_groups, value[None]], axis=0
    )
    self.vertex_group_names = list(self.vertex_group_names) + [name]
    self._vertex_group_names_lookup[name] = len(self.vertex_group_names) - 1

  @property
  def skinning_segmentation(self) -> npt.NDArray[np.int32]:
    """A part segmentation of the vertices based on skinning weights."""
    return np.array(self.skinning_weights).argmax(  # pyrefly: ignore[bad-return]  # pylint: disable=line-too-long
        axis=0
    )

  @enp.check_and_normalize_arrays(strict=False)
  def vertex_positions_bind_pose(
      self,
      identity: enpt.FloatArray['A1 ... An I'],
      expression: enpt.FloatArray['A1 ... An E'],
  ) -> enpt.FloatArray['A1 ... An V 3']:
    """Vertex positions in the bind pose, ([A1, ..., An], V, 3).

    Mesh vertices in the bind pose with identity and expression bases applied.

    Args:
      identity: Identity coefficients, ([A1, ..., An], I).
      expression: Expression coefficients, ([A1, ..., An], E).

    Returns:
      Vertex positions in the bind pose, ([A1, ..., An], V, 3).
    """
    return gnm_common.vertex_positions_bind_pose(
        identity,
        expression,
        self.template_vertex_positions,
        self.vertex_identity_basis,
        self.expression_basis,
    )

  @enp.check_and_normalize_arrays(strict=False)
  def joint_positions_bind_pose(
      self,
      identity: enpt.FloatArray['A1 ... An I'],
  ) -> enpt.FloatArray['A1 ... An J 3']:
    """Joint positions in the bind pose, ([A1, ..., An], J, 3).

    Joint positions in the bind pose with identity basis applied.

    Args:
      identity: Identity coefficients, ([A1, ..., An], I).

    Returns:
      Joint positions in the bind pose, ([A1, ..., An], J, 3).
    """
    return gnm_common.joint_positions_bind_pose(
        identity,
        self.template_joint_positions,
        self.joint_identity_basis,
    )

  @enp.check_and_normalize_arrays(strict=False)
  def compute_pose_correctives(
      self,
      rotations: enpt.FloatArray['A1 ... An J 3'],
  ) -> enpt.FloatArray['A1 ... An V 3']:
    """Computes per-vertex pose corrective offsets, ([A1, ..., An], V, 3).

    If `self.pose_correctives_regressor` is `None`, then this GNM instance
    has no correctives and this function returns a zero array of the same shape.

    Args:
      rotations: Joint rotations in axis-angle format, ([A1, ..., An], J, 3).
        Interpreted as bone-aligned when `rotation_frame` is
        `JointRotationFrame.BONE_ALIGNED` and world-aligned otherwise
        (`rotation_frame` comes from model metadata and defaults to
        `JointRotationFrame.WORLD_ALIGNED` when omitted).

    Returns:
      Pose correctives as vertex offsets, ([A1, ..., An], V, 3).
    """
    if self.rotation_frame is JointRotationFrame.BONE_ALIGNED:
      # Checking the shape first keeps a size-1 joint axis from broadcasting
      # silently in the conversion.
      self._check_parameter_shapes(rotations=rotations)
      # Without a regressor the correctives are zeros in either frame. Skipping
      # the conversion keeps their dtype equal to the dtype of `rotations`.
      if self.pose_correctives_regressor is not None:
        rotations = self.bone_aligned_to_world_aligned_rotations(rotations)
    return gnm_common.compute_pose_correctives(
        rotations,
        self.pose_correctives_regressor,
        self.template_vertex_positions,
        self.num_joints,
        self.num_vertices,
    )

  @enp.check_and_normalize_arrays(strict=False)
  def joint_transforms_world(
      self,
      joints: enpt.FloatArray['A1 ... An J 3'],
      rotations: enpt.FloatArray['A1 ... An J 3'],
      translation: enpt.FloatArray['A1 ... An 3'],
  ) -> enpt.FloatArray['A1 ... An J 4 4']:
    """Gets the world-space transforms of each joint, ([A1, ..., An], J, 4, 4).

    Args:
      joints: Joint locations in the bind pose, ([A1, ..., An], J, 3).
      rotations: Per-joint rotations as axis-angle, ([A1, ..., An], J, 3).
        Interpreted as bone-aligned when `rotation_frame` is
        `JointRotationFrame.BONE_ALIGNED` and world-aligned otherwise
        (`rotation_frame` comes from model metadata and defaults to
        `JointRotationFrame.WORLD_ALIGNED` when omitted).
      translation: The translation of the root joint, ([A1, ..., An], 3).

    Returns:
      World-space skinning transforms of each joint, ([A1, ..., An], J, 4, 4).
      The 3x3 rotation blocks are always world-aligned (`R_world`, the identity
      at rest), regardless of `rotation_frame`. Use `get_posed_joint_transforms`
      for bone-aligned joint frames.
    """
    if self.rotation_frame is JointRotationFrame.BONE_ALIGNED:
      # Checking the shape first keeps a size-1 joint axis from broadcasting
      # silently in the conversion.
      self._check_parameter_shapes(rotations=rotations)
      rotations = self.bone_aligned_to_world_aligned_rotations(rotations)
    return gnm_common.joint_transforms_world(
        joints, rotations, translation, self.joint_parent_indices
    )

  @enp.check_and_normalize_arrays(strict=False)
  def get_posed_joint_transforms(
      self,
      identity: enpt.FloatArray['A1 ... An I'],
      rotations: enpt.FloatArray['A1 ... An J 3'],
      translation: enpt.FloatArray['A1 ... An 3'],
  ) -> enpt.FloatArray['A1 ... An J 4 4']:
    """Gets the posed transforms of each joint, ([A1, ..., An], J, 4, 4).

    Args:
      identity: Identity coefficients, ([A1, ..., An], I).
      rotations: Joint rotations in axis-angle format, ([A1, ..., An], J, 3).
        Interpreted as bone-aligned when `rotation_frame` is
        `JointRotationFrame.BONE_ALIGNED` and world-aligned otherwise
        (`rotation_frame` comes from model metadata and defaults to
        `JointRotationFrame.WORLD_ALIGNED` when omitted).
      translation: Root-joint translation, ([A1, ..., An], 3).

    Returns:
      Posed joint transformations, ([A1, ..., An], J, 4, 4). When
      `rotation_frame` is `JointRotationFrame.BONE_ALIGNED` and
      `bone_aligned_template_joint_orientations` is set, the 3x3 rotation
      block of each joint transform is right-multiplied by its template bone
      orientation (`R_world @ B_j`); otherwise returns the world-space skinning
      transforms of `joint_transforms_world`.
    """
    self._check_parameter_shapes(
        identity=identity, rotations=rotations, translation=translation
    )
    _check_batch_dims(
        identity=identity, rotations=rotations, translation=translation
    )
    # `joint_transforms_world` converts bone-aligned `rotations` itself and
    # returns world-aligned rotation blocks.
    world_transforms = self.joint_transforms_world(
        joints=self.joint_positions_bind_pose(identity),
        rotations=rotations,
        translation=translation,
    )
    orientations = self.bone_aligned_template_joint_orientations
    if (
        self.rotation_frame is not JointRotationFrame.BONE_ALIGNED
        or orientations is None
    ):
      return world_transforms
    # Use the array module of the transforms rather than the one of the model,
    # so that a NumPy model also handles JAX and TensorFlow inputs.
    xnp = enp.get_np_module(world_transforms)
    if enp.get_np_module(orientations) is not xnp:
      orientations = xnp.asarray(orientations)
    if orientations.dtype != world_transforms.dtype:
      orientations = enp.compat.astype(orientations, world_transforms.dtype)
    bone_aligned_rotations = world_transforms[..., :3, :3] @ orientations
    top_rows = xnp.concatenate(
        [bone_aligned_rotations, world_transforms[..., :3, 3:4]], axis=-1
    )
    return xnp.concatenate([top_rows, world_transforms[..., 3:4, :]], axis=-2)

  def bone_aligned_to_world_aligned_rotations(
      self, rotations: enpt.FloatArray['... J 3']
  ) -> enpt.FloatArray['... J 3']:
    """Converts bone-aligned axis-angle rotations to world-aligned space.

    Given a rotation matrix B (B is orthogonal in SO(3) with det(B)=1) and an
    axis-angle vector r_bone (in R^3) defined in the bone frame,
    (r_world = B @ r_bone) is equivalent to (R_world = B @ R_bone @ B^T), where
    R_bone is the rotation matrix corresponding to r_bone.

    Args:
      rotations: Axis-angle rotation vectors in bone-aligned space, shape (...,
        J, 3).

    Returns:
      Axis-angle rotation vectors in world-aligned space, shape (..., J, 3).
      Returns `rotations` unchanged if
      `bone_aligned_template_joint_orientations` is `None`. On a NumPy `GNM`,
      JAX and TensorFlow inputs are computed on the input's backend, preserving
      backend arrays, tracing, and gradients.
    """
    return self._convert_rotation_frame(rotations, 'jmn,...jn->...jm')

  def world_aligned_to_bone_aligned_rotations(
      self, rotations: enpt.FloatArray['... J 3']
  ) -> enpt.FloatArray['... J 3']:
    """Converts world-aligned axis-angle rotations to bone-aligned space.

    This is the inverse of `bone_aligned_to_world_aligned_rotations`. Because B
    is in SO(3), its inverse equals its transpose, so (r_bone = B^T @ r_world).

    Args:
      rotations: Axis-angle rotation vectors in world-aligned space, shape (...,
        J, 3).

    Returns:
      Axis-angle rotation vectors in bone-aligned space, shape (..., J, 3).
      Returns `rotations` unchanged if
      `bone_aligned_template_joint_orientations` is `None`. On a NumPy `GNM`,
      JAX and TensorFlow inputs are computed on the input's backend, preserving
      backend arrays, tracing, and gradients.
    """
    return self._convert_rotation_frame(rotations, 'jnm,...jn->...jm')

  def _convert_rotation_frame(
      self, rotations: enpt.FloatArray['... J 3'], subscripts: str
  ) -> enpt.FloatArray['... J 3']:
    """Applies per-joint orientation matrices to axis-angle rotations."""
    orientations = self.bone_aligned_template_joint_orientations
    if orientations is None:
      return rotations
    xnp = self._get_np_module()
    if enp.lazy.is_np_xnp(xnp) and (
        enp.lazy.is_jax(rotations) or enp.lazy.is_tf(rotations)
    ):
      xnp = enp.lazy.get_xnp(rotations)
    if enp.lazy.is_tf_xnp(xnp):
      tf = enp.lazy.tf
      orientations = tf.cast(orientations, dtype=rotations.dtype)
      return tf.einsum(subscripts, orientations, rotations)
    return xnp.einsum(subscripts, orientations, rotations)

  def vertex_group(self, name: str) -> npt.NDArray[np.floating]:
    """Returns the scalar value of each vertex in the vertex group, (V,).

    Args:
      name: Vertex group name.

    Raises:
      KeyError: If the vertex group name is not found.

    Returns:
      1D array of float32 values, one for each vertex.
    """
    try:
      return np.array(self.vertex_groups[self._vertex_group_names_lookup[name]])
    except KeyError as exc:
      raise KeyError(
          f'Vertex group {name} not found in {self.vertex_group_names}.'
      ) from exc

  def vertex_group_mask(
      self, *names: str, threshold: float = _NONZERO_THRESHOLD
  ) -> npt.NDArray[np.bool_]:
    """Returns the mask of vertices with non-zero value in the group(s).

    Multiple groups may be provided.
    Example 1: Seeking vertices that intersect two groups:
      `gnm.vertex_group_mask('group_a', '&group_b')`.
    Example 2: Negation of a group:
      `gnm.vertex_group_mask('~group_a')`.

    Warning: operations are applied consecutively regardless of precedence.

    Args:
      *names: Vertex group name(s) optionally prepended with an operator and
        negation `[op][~]group_name`. Operators: '|' (default), '&', '-'.
      threshold: Threshold for non-zero values.

    Returns:
      1D array representing vertex mask (np.bool_).
    """
    result_mask = np.zeros(self.num_vertices, dtype=bool)
    for name in names:
      operator, inverse = '|', False
      if name[0] in '|&-':
        operator, name = name[0], name[1:]
      if name[0] == '~':
        inverse, name = True, name[1:]
      group_mask = self.vertex_group(name) > threshold
      if inverse:
        group_mask = ~group_mask
      match operator:
        case '|':
          result_mask |= group_mask
        case '&':
          result_mask &= group_mask
        case '-':
          result_mask &= ~group_mask
    return result_mask

  def vertex_group_indices(
      self, *names: str, threshold: float = _NONZERO_THRESHOLD
  ) -> npt.NDArray[np.integer]:
    """Returns the indices of vertices with non-zero value in the group(s).

    Multiple groups may be provided. See `vertex_group_mask` for examples.

    Args:
      *names: Vertex group name(s) optionally prepended with an operator and
        negation `[op][~]group_name`. Operators: '|' (default), '&', '-'.
      threshold: Threshold for non-zero values.

    Returns:
      1D array of vertex indices (np.int64).
    """
    return np.where(self.vertex_group_mask(*names, threshold=threshold))[0]

  def quad_indices_for_group(
      self, *names: str, threshold: float = _NONZERO_THRESHOLD
  ) -> npt.NDArray[np.integer]:
    """Quad indices for which all vertices belong to a group, (Q',)."""
    mask = self.vertex_group_mask(*names, threshold=threshold)
    return np.where(np.all(mask[self.quads], axis=-1))[0]

  def triangle_indices_for_group(
      self, *names: str, threshold: float = _NONZERO_THRESHOLD
  ) -> npt.NDArray[np.integer]:
    """Triangle indices for which all vertices belong to a group, (T',)."""
    mask = self.vertex_group_mask(*names, threshold=threshold)
    return np.where(np.all(mask[self.triangles], axis=-1))[0]

  def quads_group(self, *names: str) -> npt.NDArray[np.integer]:
    """Quads for which all vertices belong to a vertex group, (Q', 4)."""
    return np.array(self.quads)[self.quad_indices_for_group(*names)]

  def triangles_group(self, *names: str) -> npt.NDArray[np.integer]:
    """Triangles for which all vertices belong to a vertex group, (T', 3)."""
    return np.array(self.triangles)[self.triangle_indices_for_group(*names)]

  def quad_uvs_group(self, *names: str) -> npt.NDArray[np.floating]:
    """Per-quad UV texture coordinates for a vertex group, (Q', 4, 2)."""
    return np.array(self.quad_uvs)[self.quad_indices_for_group(*names)]

  def triangle_uvs_group(self, *names: str) -> npt.NDArray[np.floating]:
    """Per-triangle UV texture coordinates for a vertex group, (T', 3, 2)."""
    return np.array(self.triangle_uvs)[self.triangle_indices_for_group(*names)]

  def vertex_uvs_group(self, *names: str) -> npt.NDArray[np.floating]:
    """Per-vertex UV texture coordinates for a vertex group, (V', 2)."""
    return self.vertex_uvs[self.vertex_group_indices(*names)]

  @property
  def quad_udim_tiles(self) -> npt.NDArray[np.int32]:
    """The UDIM tile number of each quad, (Q,).

    Computed on access from vertex groups without caching. Each region of
    `gnm_udim.UDIM_TILE_REGIONS` whose vertex groups this variant defines
    claims the quads it covers. The regions are disjoint and, between them,
    cover the whole mesh.

    Raises:
      ValueError: If two regions claim the same quad, or if some quad is
        claimed by none and so cannot be assigned a tile.
    """
    return gnm_udim.quad_tiles(self)

  @property
  def triangle_udim_tiles(self) -> npt.NDArray[np.int32]:
    """The UDIM tile number of each triangle, (T,).

    Computed on access from vertex groups without caching. The triangulated
    equivalent of `quad_udim_tiles`: each triangle lies in the same region as
    the quad it was split from.

    Raises:
      ValueError: If two regions claim the same triangle, or if some triangle
        is claimed by none and so cannot be assigned a tile.
    """
    return gnm_udim.triangle_tiles(self)

  @property
  def quad_uvs_udim(self) -> npt.NDArray[np.floating]:
    """Per-quad texture coordinates in UDIM layout, (Q, 4, 2).

    Computed on access from vertex groups without caching. Unlike `quad_uvs`,
    which packs every surface into the unit square so that surfaces overlap,
    these coordinates place each region of `gnm_udim.UDIM_TILE_REGIONS` in its
    own tile and therefore span more than the unit square.
    """
    return gnm_udim.quad_uvs(self)

  @property
  def triangle_uvs_udim(self) -> npt.NDArray[np.floating]:
    """Per-triangle texture coordinates in UDIM layout, (T, 3, 2).

    Computed on access from vertex groups without caching. The triangulated
    equivalent of `quad_uvs_udim`.
    """
    return gnm_udim.triangle_uvs(self)

  def compute_vertex_normals(
      self,
      vertices: enpt.FloatArray['A1 ... An V 3'],
  ) -> enpt.FloatArray['A1 ... An V 3']:
    """Computes vertex normals. Must be overridden by subclasses."""
    raise NotImplementedError(
        'Subclasses must implement compute_vertex_normals.'
    )

  def prune_vertices(
      self,
      keep_vertices: enpt.IntArray['V_pruned'],  # pyrefly: ignore[unknown-name]
  ) -> None:
    """Prunes model vertices in-place, including `deformation_rig` when set.

    Faces that lose a vertex are removed together with their texture
    coordinates. Cached properties derived from the mesh are recomputed on next
    access. `mirror_indices` is left unchanged.

    When `self.deformation_rig` is set, validates it against the model before
    mutating any state, slices `deformation_rig.skinning_weights` along the
    vertex axis while keeping all D deformation joints, and resynchronizes
    `self.skinning_weights` from the pruned rig's collapsed weights. `self` is
    left unchanged when validation fails or slicing the rig weights raises.
    Errors raised afterwards while pruning the mesh arrays are not rolled back.

    Args:
      keep_vertices: Indices of the vertices to keep, (V_pruned,).

    Raises:
      ValueError: If `self.deformation_rig` is set and its control joint names
        or `skinning_weights` shape do not match the model.
      TypeError: If `self.deformation_rig` is set and its `skinning_weights`
        is not an array on this model's backend.
    """
    xnp = self.xnp
    num_vertices = self.num_vertices
    rig = self.deformation_rig
    pruned_rig_state: (
        tuple[gnm_deformation_rig.DeformationRig, enpt.FloatArray['J V']] | None
    ) = None
    if rig is not None:
      self._validate_deformation_rig(rig)
      # Match the backend and (on PyTorch) device of `rig.skinning_weights`.
      rig_keep_vertices = _to_index_array(keep_vertices, rig.skinning_weights)
      pruned_rig_weights = gnm_common.take(
          rig.skinning_weights,
          rig_keep_vertices,
          axis=1,
          xnp=xnp,
      )
      pruned_rig = dataclasses.replace(rig, skinning_weights=pruned_rig_weights)
      pruned_rig_state = (pruned_rig, _collapsed_weights_for_model(pruned_rig))
    keep_vertices = _to_index_array(
        keep_vertices, self.template_vertex_positions
    )

    self.template_vertex_positions = gnm_common.take(
        self.template_vertex_positions, keep_vertices, axis=0, xnp=xnp
    )
    self.vertex_identity_basis = gnm_common.take(
        self.vertex_identity_basis, keep_vertices, axis=1, xnp=xnp
    )
    self.expression_basis = gnm_common.take(
        self.expression_basis, keep_vertices, axis=1, xnp=xnp
    )
    if pruned_rig_state is None:
      # With a rig, `skinning_weights` is overwritten from `pruned_rig` below.
      self.skinning_weights = gnm_common.take(
          self.skinning_weights, keep_vertices, axis=1, xnp=xnp
      )
    self.joint_regressor = gnm_common.take(
        self.joint_regressor, keep_vertices, axis=1, xnp=xnp
    )
    self.vertex_groups = gnm_common.take(
        self.vertex_groups, keep_vertices, axis=1, xnp=xnp
    )

    mapper = _scatter_indices(keep_vertices, num_vertices, xnp)

    quads = gnm_common.take(mapper, self.quads, xnp=xnp)
    triangles = gnm_common.take(mapper, self.triangles, xnp=xnp)

    # Remove quads/triangles containing negative indices.
    quad_mask = xnp.all(quads >= 0, axis=-1)
    triangle_mask = xnp.all(triangles >= 0, axis=-1)

    quad_indices = xnp.where(quad_mask)[0]
    triangle_indices = xnp.where(triangle_mask)[0]

    self.quads = gnm_common.take(quads, quad_indices, axis=0, xnp=xnp)
    self.triangles = gnm_common.take(
        triangles, triangle_indices, axis=0, xnp=xnp
    )
    self.quad_uvs = gnm_common.take(
        self.quad_uvs, quad_indices, axis=0, xnp=xnp
    )
    self.triangle_uvs = gnm_common.take(
        self.triangle_uvs, triangle_indices, axis=0, xnp=xnp
    )

    if self.pose_correctives_regressor is not None:
      pose_correctives = xnp.reshape(
          self.pose_correctives_regressor,
          (self.num_joints * 9, num_vertices, 3),
      )
      pose_correctives = gnm_common.take(
          pose_correctives, keep_vertices, axis=1, xnp=xnp
      )
      self.pose_correctives_regressor = xnp.reshape(
          pose_correctives, (-1, keep_vertices.shape[0] * 3)
      )

    if pruned_rig_state is not None:
      pruned_rig, collapsed_weights = pruned_rig_state
      self.skinning_weights = collapsed_weights
      self.deformation_rig = pruned_rig

    _clear_cached_properties(self)


def _check_batch_dims(
    identity: enpt.FloatArray['... I'] | None = None,
    expression: enpt.FloatArray['... E'] | None = None,
    rotations: enpt.FloatArray['... J 3'] | None = None,
    translation: enpt.FloatArray['... 3'] | None = None,
) -> tuple[int, ...]:
  """Ensures that the leading batch dimensions of all inputs are the same."""
  shapes = {}
  if identity is not None:
    shapes['identity'] = identity.shape[:-1]
  if expression is not None:
    shapes['expression'] = expression.shape[:-1]
  if rotations is not None:
    shapes['rotations'] = rotations.shape[:-2]
  if translation is not None:
    shapes['translation'] = translation.shape[:-1]

  if not shapes:
    return ()

  first_name, first_shape = next(iter(shapes.items()))
  for name, shape in shapes.items():
    if shape != first_shape:
      raise ValueError(
          f'Mismatched batch dimensions: {first_name} has {first_shape}, '
          f'but {name} has {shape}.'
      )
  return first_shape


def _scatter_indices(keep_vertices, num_vertices, xnp) -> Any:
  """Computes a mapping array to translate pruned vertex indices."""
  if enp.lazy.is_tf_xnp(xnp):
    tf = enp.lazy.tf
    return (
        tf.scatter_nd(
            indices=tf.expand_dims(keep_vertices, axis=-1),
            updates=tf.range(tf.shape(keep_vertices)[0], dtype=tf.int32) + 1,
            shape=(num_vertices,),
        )
        - 1
    )
  elif enp.lazy.is_jax_xnp(xnp):
    jnp = enp.lazy.jnp
    mapper = jnp.full((num_vertices,), -1, dtype=jnp.int32)
    return mapper.at[keep_vertices].set(
        jnp.arange(len(keep_vertices), dtype=jnp.int32)
    )
  elif enp.lazy.is_torch_xnp(xnp):
    device = keep_vertices.device
    mapper = xnp.full((num_vertices,), -1, dtype=xnp.int32, device=device)
    mapper[keep_vertices] = xnp.arange(
        len(keep_vertices), dtype=xnp.int32, device=device
    )
    return mapper
  else:
    mapper = np.full((num_vertices,), -1, dtype=np.int32)
    mapper[keep_vertices] = np.arange(len(keep_vertices), dtype=np.int32)
    return mapper


def _clear_cached_properties(obj: object) -> None:
  """Drops every `functools.cached_property` value computed on `obj`."""
  for cls in type(obj).__mro__:
    for name, attribute in vars(cls).items():
      if isinstance(attribute, functools.cached_property):
        obj.__dict__.pop(name, None)
