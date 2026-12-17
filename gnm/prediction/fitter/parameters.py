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

"""Composite parameter containers and sharing strategies for GNM fitting."""

from collections.abc import Iterator
import dataclasses
from typing import Self, TypedDict

from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import pytree
from gnm.shape import gnm_jax
from gnm.shape import gnm_numpy
import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np


@pytree.pytree_dataclass
class GNMParameters(parameter_container.ParameterContainer):
  """PyTree container for GNM parameters with canonical (P, F, U=1) batch axes.

  Attributes:
    identity: Shape (P, 1, 1, I) or (1, 1, 1, I), identity coefficients.
    expression: Shape (P, F, 1, E), GNM expression blendshapes.
    rotations: Shape (P, F, 1, J, 3), joint rotations.
    translation: Shape (P, F, 1, 3), global translations.
  """

  identity: parameter_container.Parameter
  expression: parameter_container.Parameter
  rotations: parameter_container.Parameter
  translation: parameter_container.Parameter

  def __post_init__(self) -> None:
    for field_name in ("identity", "expression", "rotations", "translation"):
      param = getattr(self, field_name)
      if not isinstance(param, parameter_container.Parameter) or isinstance(
          param.value, bool
      ):
        continue
      if not isinstance(param.value, (np.ndarray, jax.Array)):
        continue
      parameter_container.validate_axis_invariance(
          param.sharing, axis=2, name=field_name
      )

  @classmethod
  def default(
      cls,
      gnm_jnp: gnm_jax.GNM | gnm_numpy.GNM,
      num_people: int = 1,
      num_frames: int = 1,
      optimize_identity: bool = True,
      optimize_expression: bool = True,
      optimize_rotations: bool = True,
      optimize_translation: bool = True,
      identity_sharing: parameter_container.ParameterSharing = (
          parameter_container.ParameterSharing.PER_PERSON
      ),
      expression_sharing: parameter_container.ParameterSharing = (
          parameter_container.ParameterSharing.PER_PERSON_FRAME
      ),
      pose_sharing: parameter_container.ParameterSharing = (
          parameter_container.ParameterSharing.PER_PERSON_FRAME
      ),
  ) -> Self:
    """Creates default-initialized GNMParameters in (P, F, U=1) layout."""
    parameter_container.validate_axis_invariance(
        identity_sharing, axis=2, name="identity"
    )
    parameter_container.validate_axis_invariance(
        expression_sharing, axis=2, name="expression"
    )
    parameter_container.validate_axis_invariance(
        pose_sharing, axis=2, name="pose"
    )

    id_flags = identity_sharing.axis_flags(3)
    id_shape = (
        num_people if id_flags[0] else 1,
        num_frames if id_flags[1] else 1,
        1,
        gnm_jnp.identity_dim,
    )

    expr_flags = expression_sharing.axis_flags(3)
    expr_shape = (
        num_people if expr_flags[0] else 1,
        num_frames if expr_flags[1] else 1,
        1,
        gnm_jnp.expression_dim,
    )

    pose_flags = pose_sharing.axis_flags(3)
    pose_p = num_people if pose_flags[0] else 1
    pose_f = num_frames if pose_flags[1] else 1

    identity_param = parameter_container.Parameter.create(
        jnp.zeros(id_shape, dtype=jnp.float32),
        optimize=optimize_identity,
        sharing=identity_sharing,
        semantic_rank=1,
    )
    expression_param = parameter_container.Parameter.create(
        jnp.zeros(expr_shape, dtype=jnp.float32),
        optimize=optimize_expression,
        sharing=expression_sharing,
        semantic_rank=1,
    )
    rotations_param = parameter_container.Parameter.create(
        jnp.zeros(
            (pose_p, pose_f, 1, gnm_jnp.num_joints, 3), dtype=jnp.float32
        ),
        optimize=optimize_rotations,
        sharing=pose_sharing,
        semantic_rank=2,
    )
    translation_param = parameter_container.Parameter.create(
        jnp.zeros((pose_p, pose_f, 1, 3), dtype=jnp.float32),
        optimize=optimize_translation,
        sharing=pose_sharing,
        semantic_rank=1,
    )
    return cls(
        identity=identity_param,
        expression=expression_param,
        rotations=rotations_param,
        translation=translation_param,
    )

  @classmethod
  def create(
      cls,
      identity: parameter_container.Parameter | jt.Float[jt.ArrayLike, "... D"],
      expression: (
          parameter_container.Parameter | jt.Float[jt.ArrayLike, "... E"]
      ),
      rotations: (
          parameter_container.Parameter | jt.Float[jt.ArrayLike, "... J 3"]
      ),
      translation: (
          parameter_container.Parameter | jt.Float[jt.ArrayLike, "... 3"]
      ),
      optimize_identity: bool = True,
      optimize_expression: bool = True,
      optimize_rotations: bool = True,
      optimize_translation: bool = True,
      identity_sharing: parameter_container.ParameterSharing = (
          parameter_container.ParameterSharing.PER_PERSON
      ),
      expression_sharing: parameter_container.ParameterSharing = (
          parameter_container.ParameterSharing.PER_PERSON_FRAME
      ),
      pose_sharing: parameter_container.ParameterSharing = (
          parameter_container.ParameterSharing.PER_PERSON_FRAME
      ),
  ) -> Self:
    """Factory creating GNMParameters normalized to 3D (P, F, 1) batch axes."""
    identity_param = _coerce_gnm_parameter(
        identity,
        optimize=optimize_identity,
        sharing=identity_sharing,
        semantic_rank=1,
    )
    expression_param = _coerce_gnm_parameter(
        expression,
        optimize=optimize_expression,
        sharing=expression_sharing,
        semantic_rank=1,
    )
    rotations_param = _coerce_gnm_parameter(
        rotations,
        optimize=optimize_rotations,
        sharing=pose_sharing,
        semantic_rank=2,
    )
    translation_param = _coerce_gnm_parameter(
        translation,
        optimize=optimize_translation,
        sharing=pose_sharing,
        semantic_rank=1,
    )
    return cls(
        identity=identity_param,
        expression=expression_param,
        rotations=rotations_param,
        translation=translation_param,
    )

  def validate(self) -> None:
    """Validates GNM parameter shapes and view-invariance."""
    for field_name in ("identity", "expression", "rotations", "translation"):
      param = getattr(self, field_name)
      if not isinstance(param, parameter_container.Parameter) or isinstance(
          param.value, bool
      ):
        continue
      if not isinstance(param.value, (np.ndarray, jax.Array)):
        continue
      parameter_container.validate_axis_invariance(
          param.sharing, axis=2, name=field_name
      )
      param.validate()

  def as_dict(
      self,
      broadcast_identity: bool = True,
  ) -> dict[str, jt.Float[jt.Array, "..."]]:
    """Returns the GNM parameter values as a dictionary of arrays."""
    identity_value = self.identity.value
    if broadcast_identity:
      identity_value = self.identity.broadcast_to(self.batch_shape).value
    return {
        "identity": identity_value,
        "expression": self.expression.value,
        "rotations": self.rotations.value,
        "translation": self.translation.value,
    }

  def broadcast_to(self, batch_shape: tuple[int, ...]) -> Self:
    """Broadcasts GNM parameters to `(P, F, 1)` from `(P, F)` or `(P, F, U)`."""
    target_batch = (
        (batch_shape[0], batch_shape[1], 1)
        if len(batch_shape) in (2, 3)
        else batch_shape
    )
    return super().broadcast_to(target_batch)

  @property
  def num_people(self) -> int:
    dims = tuple(
        _parameter_batch_shape(param)[0]
        for param in (
            self.identity,
            self.expression,
            self.rotations,
            self.translation,
        )
    )
    return 0 if 0 in dims else max(dims, default=1)

  @property
  def num_frames(self) -> int:
    dims = tuple(
        _parameter_batch_shape(param)[1]
        for param in (
            self.identity,
            self.expression,
            self.rotations,
            self.translation,
        )
    )
    return 0 if 0 in dims else max(dims, default=1)

  @property
  def num_views(self) -> int:
    dims = tuple(
        _parameter_batch_shape(param)[2]
        for param in (
            self.identity,
            self.expression,
            self.rotations,
            self.translation,
        )
    )
    return 0 if 0 in dims else max(dims, default=1)

  @property
  def batch_shape(self) -> tuple[int, int, int]:
    return (self.num_people, self.num_frames, self.num_views)


@dataclasses.dataclass(frozen=True, kw_only=True)
class GNMSharing:
  """Per-parameter sharing configuration for `GNMParameters`."""

  identity: parameter_container.ParameterSharing = (
      parameter_container.ParameterSharing.PER_PERSON
  )
  expression: parameter_container.ParameterSharing = (
      parameter_container.ParameterSharing.PER_PERSON_FRAME
  )
  rotations: parameter_container.ParameterSharing = (
      parameter_container.ParameterSharing.PER_PERSON_FRAME
  )
  translation: parameter_container.ParameterSharing = (
      parameter_container.ParameterSharing.PER_PERSON_FRAME
  )

  def __post_init__(self) -> None:
    """Validates view-invariance (`axis=2`) across all GNM fields.

    Raises:
      ValueError: If any GNM field varies along the view axis (`axis=2`).
    """
    for field_name in ("identity", "expression", "rotations", "translation"):
      parameter_container.validate_axis_invariance(
          getattr(self, field_name), axis=2, name=field_name
      )

  def validate(self, gnm_params: GNMParameters) -> None:
    """Validates that `gnm_params` sharing modes match `self`.

    Args:
      gnm_params: GNM parameter container to validate.

    Raises:
      ValueError: If any field's `sharing` on `gnm_params` differs from `self`.
    """
    for field_name in ("identity", "expression", "rotations", "translation"):
      expected = getattr(self, field_name)
      actual = getattr(gnm_params, field_name).sharing
      if actual != expected:
        raise ValueError(
            f"GNM parameter '{field_name}' has sharing {actual}, expected"
            f" {expected}."
        )


class GNMParameterBatch(TypedDict):
  """A flattened chunk of GNM parameters over the `(P * F)` grid."""

  start_index: int
  end_index: int
  identity: jt.Float[np.ndarray, "B I"]
  expression: jt.Float[np.ndarray, "B E"]
  rotations: jt.Float[np.ndarray, "B J 3"]
  translation: jt.Float[np.ndarray, "B 3"]


def iter_parameter_batches(
    parameters: GNMParameters,
    batch_size: int | None = None,
) -> Iterator[GNMParameterBatch]:
  """Iterates over flattened `(B, ...)` `GNMParameters` chunks across `(P, F)`.

  Args:
    parameters: `GNMParameters` to broadcast to `(P, F, 1)` and iterate over.
    batch_size: Maximum chunk size `B`. If `None`, returns all `P * F` items in
      a single batch.

  Returns:
    Iterator of `GNMParameterBatch` dictionaries containing
    `[start_index:end_index]` slices of `identity`, `expression`, `rotations`,
    and `translation`.

  Raises:
    ValueError: If `batch_size` is provided and `batch_size <= 0`.
  """
  if batch_size is not None and batch_size <= 0:
    raise ValueError(
        f"batch_size must be a positive integer or None, got {batch_size}."
    )
  return _iter_parameter_batches(parameters, batch_size)


@dataclasses.dataclass(frozen=True, kw_only=True)
class CameraSharing:
  """Intrinsics and extrinsics sharing configuration for `Camera`."""

  intrinsics: parameter_container.ParameterSharing = (
      parameter_container.ParameterSharing.PER_VIEW
  )
  extrinsics: parameter_container.ParameterSharing = (
      parameter_container.ParameterSharing.PER_VIEW
  )

  def __post_init__(self) -> None:
    """Validates person-invariance (`axis=0`) on `extrinsics`.

    Raises:
      ValueError: If `extrinsics` varies along the person axis (`axis=0`).
    """
    parameter_container.validate_axis_invariance(
        self.extrinsics, axis=0, name="extrinsics"
    )

  def validate(self, camera: camera_module.Camera) -> None:
    """Validates that `camera` sharing modes match `self`.

    Args:
      camera: Camera container to validate.

    Raises:
      ValueError: If `camera` intrinsics or extrinsics sharing mismatches.
    """
    for field_name in ("rotation", "position"):
      actual = getattr(camera, field_name).sharing
      if actual != self.extrinsics:
        raise ValueError(
            f"Camera extrinsic parameter '{field_name}' has sharing {actual},"
            f" expected {self.extrinsics}."
        )
    for field_name in ("focal_length", "principal_point", "image_size"):
      actual = getattr(camera, field_name).sharing
      if actual != self.intrinsics:
        raise ValueError(
            f"Camera intrinsic parameter '{field_name}' has sharing {actual},"
            f" expected {self.intrinsics}."
        )
    if camera.skew is not None:
      actual = camera.skew.sharing
      if actual != self.intrinsics:
        raise ValueError(
            f"Camera intrinsic parameter 'skew' has sharing {actual},"
            f" expected {self.intrinsics}."
        )


@pytree.pytree_dataclass
class FittingParameters(parameter_container.ParameterContainer):
  """Composite PyTree container holding GNM and Camera parameters.

  Attributes:
    gnm: GNM parameter structure or PENDING sentinel.
    camera: Camera parameter structure or PENDING sentinel.
  """

  gnm: pending.Pending[GNMParameters] = pending.PENDING
  camera: pending.Pending[camera_module.Camera] = pending.PENDING

  def broadcast_to(self, batch_shape: tuple[int, ...]) -> Self:
    """Broadcasts GNM (keeping view dim 1) and Camera to `batch_shape`."""
    new_gnm = (
        self.gnm
        if self.gnm is pending.PENDING
        else self.gnm.broadcast_to(batch_shape)
    )
    new_camera = (
        self.camera
        if self.camera is pending.PENDING
        else self.camera.broadcast_to(batch_shape)
    )
    return self.replace(gnm=new_gnm, camera=new_camera)

  @classmethod
  def default(
      cls,
      gnm_jnp: gnm_jax.GNM | gnm_numpy.GNM,
      camera: camera_module.Camera | None = None,
      num_people: int = 1,
      num_frames: int = 1,
      optimize_identity: bool = True,
      optimize_expression: bool = True,
      optimize_rotations: bool = True,
      optimize_translation: bool = True,
      optimize_camera_position: bool = True,
      optimize_camera_rotation: bool = False,
      identity_sharing: parameter_container.ParameterSharing = (
          parameter_container.ParameterSharing.PER_PERSON
      ),
      expression_sharing: parameter_container.ParameterSharing = (
          parameter_container.ParameterSharing.PER_PERSON_FRAME
      ),
      pose_sharing: parameter_container.ParameterSharing = (
          parameter_container.ParameterSharing.PER_PERSON_FRAME
      ),
      camera_sharing: parameter_container.ParameterSharing | None = None,
  ) -> Self:
    """Factory creating default-initialized FittingParameters."""
    gnm_params = GNMParameters.default(
        gnm_jnp=gnm_jnp,
        num_people=num_people,
        num_frames=num_frames,
        optimize_identity=optimize_identity,
        optimize_expression=optimize_expression,
        optimize_rotations=optimize_rotations,
        optimize_translation=optimize_translation,
        identity_sharing=identity_sharing,
        expression_sharing=expression_sharing,
        pose_sharing=pose_sharing,
    )
    if camera is None:
      resolved_camera_sharing = (
          parameter_container.ParameterSharing.GLOBAL
          if camera_sharing is None
          else camera_sharing
      )
      camera_params = camera_module.Camera.create(
          image_size=(1024, 1024),
          optimize_position=optimize_camera_position,
          optimize_rotation=optimize_camera_rotation,
          sharing=resolved_camera_sharing,
      )
    else:
      rotation_sharing = (
          camera.rotation.sharing if camera_sharing is None else camera_sharing
      )
      position_sharing = (
          camera.position.sharing if camera_sharing is None else camera_sharing
      )
      parameter_container.validate_axis_invariance(
          rotation_sharing, axis=0, name="camera.rotation"
      )
      parameter_container.validate_axis_invariance(
          position_sharing, axis=0, name="camera.position"
      )
      camera_params = camera.replace(
          rotation=camera.rotation.replace(
              optimize=optimize_camera_rotation,
              sharing=rotation_sharing,
          ),
          position=camera.position.replace(
              optimize=optimize_camera_position,
              sharing=position_sharing,
          ),
      )
    camera_params.validate()
    return cls(gnm=gnm_params, camera=camera_params)

  @classmethod
  def create(
      cls,
      gnm: pending.Pending[GNMParameters] = pending.PENDING,
      camera: pending.Pending[camera_module.Camera] = pending.PENDING,
  ) -> Self:
    return cls(gnm=gnm, camera=camera)

  @property
  def num_people(self) -> int:
    if isinstance(self.gnm, GNMParameters):
      return self.gnm.num_people
    raise ValueError("Cannot access num_people when gnm is PENDING.")

  @property
  def num_frames(self) -> int:
    if isinstance(self.gnm, GNMParameters):
      return self.gnm.num_frames
    raise ValueError("Cannot access num_frames when gnm is PENDING.")

  @property
  def num_views(self) -> int:
    gnm_params = self.gnm if isinstance(self.gnm, GNMParameters) else None
    camera_params = (
        self.camera if isinstance(self.camera, camera_module.Camera) else None
    )
    if gnm_params is None and camera_params is None:
      raise ValueError(
          "Cannot access num_views when both gnm and camera are PENDING."
      )

    candidates = [gnm_params.num_views if gnm_params is not None else 1]
    if camera_params is not None:
      for param in (
          camera_params.rotation,
          camera_params.position,
          camera_params.focal_length,
          camera_params.principal_point,
          camera_params.image_size,
      ):
        candidates.append(_parameter_batch_shape(param)[2])
      if camera_params.skew is not None:
        candidates.append(_parameter_batch_shape(camera_params.skew)[2])

    return max(candidates)

  @property
  def batch_shape(self) -> tuple[int, int, int]:
    return (self.num_people, self.num_frames, self.num_views)

  def validate(self) -> None:
    if isinstance(self.gnm, GNMParameters):
      self.gnm.validate()
    if isinstance(self.camera, camera_module.Camera):
      self.camera.validate()


def optimize_mask_from_parameter_tree(
    parameters: jt.PyTree[parameter_container.Parameter | object],
) -> jt.PyTree[parameter_container.Parameter | object]:
  """Extracts an optimization mask PyTree matching `parameters`."""
  if isinstance(parameters, parameter_container.ParameterContainer):
    return parameters.create_mask()
  return jax.tree.map(
      lambda node: (
          node.replace(value=bool(node.optimize))
          if isinstance(node, parameter_container.Parameter)
          else node
      ),
      parameters,
      is_leaf=lambda node: isinstance(node, parameter_container.Parameter),
  )


def _coerce_gnm_parameter(
    param_or_array: (
        parameter_container.Parameter | jt.Float[jt.ArrayLike, "..."]
    ),
    *,
    optimize: bool,
    sharing: parameter_container.ParameterSharing,
    semantic_rank: int,
) -> parameter_container.Parameter:
  """Coerces an array or `Parameter` into a 3D `(P, F, 1)` GNM `Parameter`."""
  if isinstance(param_or_array, parameter_container.Parameter):
    resolved_sharing = param_or_array.sharing
    parameter_container.validate_axis_invariance(
        resolved_sharing, axis=2, name="gnm"
    )
    canonical_val = parameter_container.canonicalize_parameter_value(
        param_or_array.value,
        sharing=resolved_sharing,
        semantic_rank=param_or_array.semantic_rank,
    )
    return param_or_array.replace(value=canonical_val)

  parameter_container.validate_axis_invariance(sharing, axis=2, name="gnm")
  return parameter_container.Parameter.create(
      param_or_array,
      optimize=optimize,
      sharing=sharing,
      semantic_rank=semantic_rank,
      canonicalize=True,
  )


def _iter_parameter_batches(
    parameters: GNMParameters,
    batch_size: int | None,
) -> Iterator[GNMParameterBatch]:
  """Generator implementation for `iter_parameter_batches`."""
  num_people = parameters.num_people
  num_frames = parameters.num_frames
  num_elements = num_people * num_frames
  if num_elements == 0:
    return

  broadcasted = parameters.broadcast_to((num_people, num_frames, 1))
  identity_flat = np.asarray(
      broadcasted.identity.value, dtype=np.float32
  ).reshape(num_elements, -1)
  expression_flat = np.asarray(
      broadcasted.expression.value, dtype=np.float32
  ).reshape(num_elements, -1)
  rotations_flat = np.asarray(
      broadcasted.rotations.value, dtype=np.float32
  ).reshape(num_elements, *broadcasted.rotations.value.shape[-2:])
  translation_flat = np.asarray(
      broadcasted.translation.value, dtype=np.float32
  ).reshape(num_elements, 3)

  chunk_size = num_elements if batch_size is None else batch_size
  for start_index in range(0, num_elements, chunk_size):
    end_index = min(start_index + chunk_size, num_elements)
    yield {
        "start_index": start_index,
        "end_index": end_index,
        "identity": identity_flat[start_index:end_index],
        "expression": expression_flat[start_index:end_index],
        "rotations": rotations_flat[start_index:end_index],
        "translation": translation_flat[start_index:end_index],
    }


def _parameter_batch_shape(
    param: parameter_container.Parameter,
) -> tuple[int, int, int]:
  """Infers canonical (P, F, U) batch dimensions from a Parameter leaf."""
  if isinstance(param.value, bool) or not isinstance(
      param.value, (np.ndarray, jax.Array)
  ):
    return (1, 1, 1)
  batch_ndim = param.value.ndim - param.semantic_rank
  if batch_ndim <= 0:
    return (1, 1, 1)
  raw_batch = param.value.shape[:batch_ndim]
  if batch_ndim == 3:
    return (int(raw_batch[0]), int(raw_batch[1]), int(raw_batch[2]))
  active_axes = param.sharing.active_axes
  if batch_ndim == len(active_axes):
    canonical_batch = [1, 1, 1]
    for src_index, target_axis in enumerate(active_axes):
      canonical_batch[target_axis] = int(raw_batch[src_index])
    return (canonical_batch[0], canonical_batch[1], canonical_batch[2])
  if batch_ndim == 2:
    return (int(raw_batch[0]), int(raw_batch[1]), 1)
  if batch_ndim == 1 and raw_batch[0] == 1:
    return (1, 1, 1)
  return (1, 1, 1)
