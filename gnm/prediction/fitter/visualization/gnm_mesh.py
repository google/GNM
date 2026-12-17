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

"""3D GNM mesh visualizer using Mitsuba."""

from collections.abc import Generator, Mapping, Sequence
import contextlib
import dataclasses
import enum
import itertools
from typing import Final, Self, TypeAlias, TypedDict, cast

from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.visualization import base
from gnm.prediction.fitter.visualization import canvas as canvas_module
from gnm.shape import gnm_numpy
from gnm.shape.visualization import integrators
from gnm.shape.visualization import render_common
from gnm.shape.visualization import render_gnm_mitsuba
import immutabledict
import jax.numpy as jnp
import jaxtyping as jt
import mitsuba as mi
import numpy as np
import typeguard

RenderKwargValue: TypeAlias = (
    render_common.TriangleGroups
    | render_common.Texture
    | jt.Float[np.ndarray, "... V 3"]
    | float
    | int
    | bool
    | None
)

DEFAULT_EYE_JOINT_NAMES: Final[tuple[str, ...]] = ("left_eye", "right_eye")


class RenderDevice(enum.StrEnum):
  """Target execution device for Mitsuba rendering in `GNMMeshVisualizer`.

  Attributes:
    CPU: LLVM CPU raytracing backend (`llvm_ad_rgb`).
    GPU: CUDA GPU raytracing backend (`cuda_ad_rgb`).
    AUTO: Prefer `cuda_ad_rgb` when available, falling back to `llvm_ad_rgb`.
  """

  CPU = "cpu"
  GPU = "gpu"
  AUTO = "auto"


class CameraMode(enum.StrEnum):
  """Camera framing strategy for `GNMMeshVisualizer`.

  Attributes:
    OBSERVED: Project meshes through observed scene cameras onto canvases.
    LOOK_AT: Frame each person's mesh with a canonical front-facing camera.
    SPIN: Orbit a canonical turntable camera around each person's mesh.
  """

  OBSERVED = "observed"
  LOOK_AT = "look_at"
  SPIN = "spin"


@contextlib.contextmanager
def set_render_device(device: RenderDevice) -> Generator[None, None, None]:
  """Configures the Mitsuba variant for `device` and restores prior state.

  Registers custom GNM integrators, activates the Mitsuba variant matching
  `device`, and restores the previously active variant on exit when one was
  already configured. When no Mitsuba variant was active before entering the
  context, the newly activated variant remains active after exit because
  Mitsuba does not support unsetting an initialized variant.

  Args:
    device: Target `RenderDevice` (`CPU`, `GPU`, or `AUTO`).

  Yields:
    None.
  """
  integrators.register()
  previous_variant = mi.variant()
  if device == RenderDevice.CPU and previous_variant != "llvm_ad_rgb":
    mi.set_variant("llvm_ad_rgb")
  elif device == RenderDevice.GPU and previous_variant != "cuda_ad_rgb":
    mi.set_variant("cuda_ad_rgb")
  elif device == RenderDevice.AUTO and previous_variant not in (
      "cuda_ad_rgb",
      "llvm_ad_rgb",
  ):
    mi.set_variant("cuda_ad_rgb", "llvm_ad_rgb")

  try:
    yield
  finally:
    if previous_variant and mi.variant() != previous_variant:
      mi.set_variant(previous_variant)


def get_non_eye_joint_indices(
    gnm_np: gnm_numpy.GNM,
    eye_joint_names: Sequence[str] = DEFAULT_EYE_JOINT_NAMES,
) -> tuple[int, ...]:
  """Returns joint indices for all non-eye joints in `gnm_np`.

  Args:
    gnm_np: NumPy `GNM` shape model whose `joint_names` are inspected.
    eye_joint_names: Sequence of eye joint names to exclude (case-insensitive).

  Returns:
    Tuple of integer joint indices whose names are not in `eye_joint_names`.
  """
  lower_eye_names = {name.lower() for name in eye_joint_names}
  return tuple(
      joint_index
      for joint_index, joint_name in enumerate(gnm_np.joint_names)
      if joint_name.lower() not in lower_eye_names
  )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _RendererState:
  """Cached Mitsuba configuration metadata for `GNMMeshVisualizer._renderer`.

  Attributes:
    variant: Active Mitsuba variant name when `_renderer` was created.
    use_null_texture: Whether `_renderer` was initialized with `texture=None`
      for untextured `vertex_colors` rendering.
    num_meshes: Active mesh count configured for `_renderer`'s Mitsuba scene.
  """

  variant: str | None
  use_null_texture: bool
  num_meshes: int


@pytree.pytree_dataclass
class GNMMeshVisualizer(base.Visualizer):
  """Renders posed 3D GNM meshes in NumPy via Mitsuba onto all canvases.

  Attributes:
    gnm_np: NumPy `GNM` shape model instance.
    identity_key: Optional `routing` path to `identity` `Parameter` (or `None`
      to use neutral zero identity).
    expression_key: Optional `routing` path to `expression` `Parameter` (or
      `None` to use neutral zero expression).
    rotations_key: Optional `routing` path to `rotations` `Parameter` (or `None`
      to use zero joint rotations).
    translation_key: Optional `routing` path to `translation` `Parameter` (or
      `None` to use zero root translation).
    camera_key: Optional `routing` path to `Camera` (required when `camera_mode
      == CameraMode.OBSERVED`, ignored in canonical modes).
    mask_key: Optional `routing` path to the collection validity mask.
    canvas_initializer: `Visualizer` used when `canvas` is not provided in
      `CameraMode.OBSERVED`.
    camera_mode: Camera framing mode (`OBSERVED`, `LOOK_AT`, or `SPIN`).
    zero_rotation_joint_indices: Optional sequence of joint indices whose
      rotations are zeroed out during skinning when `rotations_key` is set.
    share_camera: Whether `LOOK_AT` and `SPIN` camera framing shares the first
      frame's camera across time.
    spin_period: Number of frames per full revolution in `CameraMode.SPIN`.
    canonical_image_size: `(width, height)` resolution used in `LOOK_AT` and
      `SPIN` modes.
    canonical_background_color: Solid `(R, G, B)` background color in `[0, 255]`
      used in `LOOK_AT` and `SPIN` modes.
    batch_size: Maximum number of `(person, frame, view)` elements skinned and
      rendered per batch, or `None` to evaluate all elements in one batch.
    multisample_antialiasing: Supersampling factor forwarded to
      `render_gnm_mitsuba.GNMMeshRenderer.from_gnm`.
    device: Target execution device for Mitsuba rendering.
    rendering_kwargs: Additional keyword arguments forwarded to
      `render_gnm_mitsuba.GNMMeshRenderer.from_gnm` (plus optional `alpha`
      forwarded to `MeshRenderOutput.composite`).
  """

  gnm_np: gnm_numpy.GNM = pytree.field(pytree_node=False)
  identity_key: routing.Key[parameter_container.Parameter] | None = routing.key(
      "parameters.gnm.identity",
      access=routing.Access.READ,
      payload_type=parameter_container.Parameter,
      optional=True,
  )
  expression_key: routing.Key[parameter_container.Parameter] | None = (
      routing.key(
          "parameters.gnm.expression",
          access=routing.Access.READ,
          payload_type=parameter_container.Parameter,
          optional=True,
      )
  )
  rotations_key: routing.Key[parameter_container.Parameter] | None = (
      routing.key(
          "parameters.gnm.rotations",
          access=routing.Access.READ,
          payload_type=parameter_container.Parameter,
          optional=True,
      )
  )
  translation_key: routing.Key[parameter_container.Parameter] | None = (
      routing.key(
          "parameters.gnm.translation",
          access=routing.Access.READ,
          payload_type=parameter_container.Parameter,
          optional=True,
      )
  )
  camera_key: routing.Key[camera_module.Camera] | None = routing.key(
      "parameters.camera",
      access=routing.Access.READ,
      payload_type=camera_module.Camera,
      optional=True,
  )
  mask_key: routing.Key[object] | None = routing.key(
      "collection.mask",
      access=routing.Access.READ,
      payload_type=jt.Bool[jt.ArrayLike, "..."],
      optional=True,
  )
  canvas_initializer: base.Visualizer | None = pytree.field(
      default_factory=canvas_module.ImageCanvasInitializer,
      pytree_node=False,
  )
  camera_mode: CameraMode = pytree.field(
      default=CameraMode.OBSERVED, pytree_node=False
  )
  zero_rotation_joint_indices: Sequence[int] | None = pytree.field(
      default=None, pytree_node=False
  )
  share_camera: bool = pytree.field(default=True, pytree_node=False)
  spin_period: int = pytree.field(default=60, pytree_node=False)
  canonical_image_size: tuple[int, int] = pytree.field(
      default=render_common.DEFAULT_IMAGE_SIZE,
      pytree_node=False,
  )
  canonical_background_color: base.RgbColor = pytree.field(
      default=(242, 242, 242), pytree_node=False
  )
  batch_size: int | None = pytree.field(default=64, pytree_node=False)
  multisample_antialiasing: int = pytree.field(default=2, pytree_node=False)
  device: RenderDevice = pytree.field(
      default=RenderDevice.CPU, pytree_node=False
  )
  rendering_kwargs: Mapping[str, RenderKwargValue] = pytree.field(
      default_factory=immutabledict.immutabledict, pytree_node=False
  )
  _renderer: render_gnm_mitsuba.GNMMeshRenderer | None = pytree.field(
      default=None,
      init=False,
      repr=False,
      compare=False,
      pytree_node=False,
  )
  _renderer_state: _RendererState | None = pytree.field(
      default=None,
      init=False,
      repr=False,
      compare=False,
      pytree_node=False,
  )

  @property
  def routing_keys(self) -> routing.RoutingKeyTree:
    """Returns active routing keys, skipping observed-only keys in canonical."""
    skip = (
        ()
        if self.camera_mode == CameraMode.OBSERVED
        else ("canvas_initializer", "camera_key")
    )
    return routing.collect_routing_keys(self, skip_fields=skip)

  def __post_init__(self) -> None:
    """Normalizes fields and validates visualizer configuration.

    Raises:
      ValueError: If `spin_period < 1`, `batch_size is not None and
        batch_size < 1`, or `canonical_image_size` has non-positive width or
        height.
    """
    super().__post_init__()
    if self.spin_period < 1:
      raise ValueError(f"Expected spin_period >= 1, got {self.spin_period}.")
    if self.batch_size is not None and self.batch_size < 1:
      raise ValueError(f"Expected batch_size >= 1, got {self.batch_size}.")
    if self.canonical_image_size[0] < 1 or self.canonical_image_size[1] < 1:
      raise ValueError(
          "Expected canonical_image_size width and height >= 1, got"
          f" {self.canonical_image_size}."
      )
    if self.zero_rotation_joint_indices is not None:
      object.__setattr__(
          self,
          "zero_rotation_joint_indices",
          tuple(self.zero_rotation_joint_indices),
      )
    object.__setattr__(
        self,
        "rendering_kwargs",
        immutabledict.immutabledict(self.rendering_kwargs),
    )

  @classmethod
  def for_identity(
      cls,
      gnm_np: gnm_numpy.GNM,
      *,
      identity_key: routing.Key[parameter_container.Parameter] = routing.Key(
          "parameters.gnm.identity",
          access=routing.Access.READ,
          payload_type=parameter_container.Parameter,
      ),
      camera_mode: CameraMode = CameraMode.LOOK_AT,
      spin_period: int = 60,
      share_camera: bool = True,
      canonical_image_size: tuple[int, int] = (
          render_common.DEFAULT_IMAGE_SIZE
      ),
      canonical_background_color: base.RgbColor = (242, 242, 242),
      batch_size: int | None = 64,
      multisample_antialiasing: int = 2,
      device: RenderDevice = RenderDevice.CPU,
      rendering_kwargs: Mapping[str, RenderKwargValue] = (
          immutabledict.immutabledict()
      ),
  ) -> Self:
    """Creates a visualizer configured for identity rendering."""
    if camera_mode == CameraMode.OBSERVED:
      raise ValueError(
          "GNMMeshVisualizer.for_identity does not support"
          " CameraMode.OBSERVED; use a canonical camera mode."
      )
    return cls(
        gnm_np=gnm_np,
        identity_key=identity_key,
        expression_key=None,
        rotations_key=None,
        translation_key=None,
        camera_key=None,
        canvas_initializer=None,
        zero_rotation_joint_indices=None,
        camera_mode=camera_mode,
        share_camera=share_camera,
        spin_period=spin_period,
        canonical_image_size=canonical_image_size,
        canonical_background_color=canonical_background_color,
        batch_size=batch_size,
        multisample_antialiasing=multisample_antialiasing,
        device=device,
        rendering_kwargs=rendering_kwargs,
    )

  @classmethod
  def for_expression(
      cls,
      gnm_np: gnm_numpy.GNM,
      *,
      expression_key: routing.Key[parameter_container.Parameter] = routing.Key(
          "parameters.gnm.expression",
          access=routing.Access.READ,
          payload_type=parameter_container.Parameter,
      ),
      identity_key: routing.Key[parameter_container.Parameter] | None = None,
      rotations_key: routing.Key[parameter_container.Parameter] | None = (
          routing.Key(
              "parameters.gnm.rotations",
              access=routing.Access.READ,
              payload_type=parameter_container.Parameter,
              optional=True,
          )
      ),
      zero_rotation_joint_indices: Sequence[int] | None = None,
      eye_joint_names: Sequence[str] = DEFAULT_EYE_JOINT_NAMES,
      camera_mode: CameraMode = CameraMode.LOOK_AT,
      spin_period: int = 60,
      share_camera: bool = True,
      canonical_image_size: tuple[int, int] = (
          render_common.DEFAULT_IMAGE_SIZE
      ),
      canonical_background_color: base.RgbColor = (242, 242, 242),
      batch_size: int | None = 64,
      multisample_antialiasing: int = 2,
      device: RenderDevice = RenderDevice.CPU,
      rendering_kwargs: Mapping[str, RenderKwargValue] = (
          immutabledict.immutabledict()
      ),
  ) -> Self:
    """Creates a visualizer configured for expression rendering."""
    if camera_mode == CameraMode.OBSERVED:
      raise ValueError(
          "GNMMeshVisualizer.for_expression does not support"
          " CameraMode.OBSERVED; use a canonical camera mode."
      )
    if zero_rotation_joint_indices is None and rotations_key is not None:
      resolved_zero_indices = get_non_eye_joint_indices(
          gnm_np, eye_joint_names=eye_joint_names
      )
    else:
      resolved_zero_indices = zero_rotation_joint_indices
    return cls(
        gnm_np=gnm_np,
        identity_key=identity_key,
        expression_key=expression_key,
        rotations_key=rotations_key,
        translation_key=None,
        camera_key=None,
        canvas_initializer=None,
        zero_rotation_joint_indices=resolved_zero_indices,
        camera_mode=camera_mode,
        share_camera=share_camera,
        spin_period=spin_period,
        canonical_image_size=canonical_image_size,
        canonical_background_color=canonical_background_color,
        batch_size=batch_size,
        multisample_antialiasing=multisample_antialiasing,
        device=device,
        rendering_kwargs=rendering_kwargs,
    )

  @classmethod
  def for_pose(
      cls,
      gnm_np: gnm_numpy.GNM,
      *,
      rotations_key: routing.Key[parameter_container.Parameter] = routing.Key(
          "parameters.gnm.rotations",
          access=routing.Access.READ,
          payload_type=parameter_container.Parameter,
      ),
      identity_key: routing.Key[parameter_container.Parameter] | None = (
          routing.Key(
              "parameters.gnm.identity",
              access=routing.Access.READ,
              payload_type=parameter_container.Parameter,
              optional=True,
          )
      ),
      expression_key: routing.Key[parameter_container.Parameter] | None = None,
      zero_rotation_joint_indices: Sequence[int] | None = None,
      camera_mode: CameraMode = CameraMode.LOOK_AT,
      spin_period: int = 60,
      share_camera: bool = True,
      canonical_image_size: tuple[int, int] = (
          render_common.DEFAULT_IMAGE_SIZE
      ),
      canonical_background_color: base.RgbColor = (242, 242, 242),
      batch_size: int | None = 64,
      multisample_antialiasing: int = 2,
      device: RenderDevice = RenderDevice.CPU,
      rendering_kwargs: Mapping[str, RenderKwargValue] = (
          immutabledict.immutabledict()
      ),
  ) -> Self:
    """Creates a visualizer configured for pose rendering."""
    if camera_mode == CameraMode.OBSERVED:
      raise ValueError(
          "GNMMeshVisualizer.for_pose does not support"
          " CameraMode.OBSERVED; use a canonical camera mode."
      )
    return cls(
        gnm_np=gnm_np,
        identity_key=identity_key,
        expression_key=expression_key,
        rotations_key=rotations_key,
        translation_key=None,
        camera_key=None,
        canvas_initializer=None,
        zero_rotation_joint_indices=zero_rotation_joint_indices,
        camera_mode=camera_mode,
        share_camera=share_camera,
        spin_period=spin_period,
        canonical_image_size=canonical_image_size,
        canonical_background_color=canonical_background_color,
        batch_size=batch_size,
        multisample_antialiasing=multisample_antialiasing,
        device=device,
        rendering_kwargs=rendering_kwargs,
    )

  @jt.jaxtyped(typechecker=typeguard.typechecked)
  def visualize(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters | None = None,
      *,
      canvas: base.CanvasArray | None = None,
      vertex_colors: (
          jt.Float[jt.ArrayLike, "#P_in #F_in #U_in V 3"] | None
      ) = None,
  ) -> base.CanvasArray:
    """Renders posed GNM meshes onto all canvases.

    Args:
      collection: Observation collection defining batch dimensions, images, and
        optional validity masks.
      parameters: Fitting parameters containing GNM and camera parameters.
        Raises `ValueError` when `None`.
      canvas: Optional pre-initialized RGB `uint8` canvas array for
        `CameraMode.OBSERVED`. When `None` in `CameraMode.OBSERVED`,
        `canvas_initializer` creates the background canvas; must be `None` in
        canonical camera modes.
      vertex_colors: Optional per-vertex RGB colors in `[0.0, 1.0]`
        broadcastable to `(P, F, U, V, 3)`. When provided, `texture` defaults to
        `None` unless explicitly set in `rendering_kwargs`; when `None`, uses
        the renderer's configured texture or fallback `vertex_colors`.

    Returns:
      Rendered RGB `uint8` canvas array of shape `(P_out, F_out, U_out, H, W,
      3)`.

    Raises:
      ValueError: If `parameters` is `None`, required keys are `PENDING` or
        `None`, `canvas` is passed in canonical camera modes, `canvas` and
        `canvas_initializer` are both `None` in `CameraMode.OBSERVED`,
        camera parameters differ across people during shared-scene
        rendering, or `camera_key` is `None` in `CameraMode.OBSERVED`.
      KeyError: If any configured GNM parameter key or `camera_key` cannot
        be resolved in `parameters`.
      TypeError: If resolved parameters do not match expected container
        types.
    """
    if parameters is None:
      raise ValueError("GNMMeshVisualizer requires non-None parameters.")

    with set_render_device(self.device):
      return self._visualize(
          collection=collection,
          parameters=parameters,
          canvas=canvas,
          vertex_colors=vertex_colors,
      )

  def close(self) -> None:
    """Closes the cached Mitsuba renderer and flushes its backend state."""
    if self._renderer is None:
      return
    with set_render_device(self.device):
      self._renderer.close()
      object.__setattr__(self, "_renderer", None)
      object.__setattr__(self, "_renderer_state", None)

  def _visualize(
      self,
      *,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters,
      canvas: base.CanvasArray | None = None,
      vertex_colors: (
          jt.Float[jt.ArrayLike, "#P_in #F_in #U_in V 3"] | None
      ) = None,
  ) -> base.CanvasArray:
    """Renders posed GNM meshes under the active Mitsuba variant."""
    batch_shape = collection.batch_shape

    gnm_parameters = _resolve_gnm_parameters(
        parameters=parameters,
        gnm_np=self.gnm_np,
        identity_key=self.identity_key,
        expression_key=self.expression_key,
        rotations_key=self.rotations_key,
        translation_key=self.translation_key,
    )

    if self.mask_key is None:
      collection_mask_raw = None
    else:
      mask_subpath = base.validate_key_root(self.mask_key, "collection")
      collection_mask_raw = collection.get_by_path(mask_subpath, default=None)

    if collection_mask_raw is None or collection_mask_raw is pending.PENDING:
      collection_mask = np.ones(batch_shape, dtype=bool)
    else:
      collection_mask = np.broadcast_to(
          np.asarray(collection_mask_raw, dtype=bool), batch_shape
      )

    if self.camera_mode == CameraMode.OBSERVED:
      return self._render_observed(
          collection=collection,
          parameters=parameters,
          gnm_parameters=gnm_parameters,
          collection_mask=collection_mask,
          canvas=canvas,
          vertex_colors=vertex_colors,
      )

    if canvas is not None:
      raise ValueError(
          "GNMMeshVisualizer with"
          f" camera_mode={self.camera_mode!r} does not accept an input canvas."
      )
    return self._render_canonical(
        gnm_parameters=gnm_parameters,
        collection_mask=collection_mask,
        vertex_colors=vertex_colors,
    )

  def _get_or_create_renderer(
      self,
      *,
      has_vertex_colors: bool,
      num_meshes: int = 1,
  ) -> tuple[render_gnm_mitsuba.GNMMeshRenderer, float]:
    """Returns the persistent Mitsuba renderer and composite alpha."""
    init_kwargs = dict(self.rendering_kwargs)
    alpha = float(cast(float, init_kwargs.pop("alpha", 1.0)))
    init_kwargs.setdefault(
        "multisample_antialiasing", self.multisample_antialiasing
    )
    use_null_texture = has_vertex_colors and "texture" not in init_kwargs
    if has_vertex_colors:
      init_kwargs.setdefault("texture", None)

    current_variant = mi.variant()
    state = self._renderer_state
    if self._renderer is not None and state is not None:
      if (
          state.variant == current_variant
          and state.use_null_texture == use_null_texture
      ):
        if state.num_meshes == num_meshes:
          return self._renderer, alpha
        self._renderer.close()
        object.__setattr__(
            self,
            "_renderer_state",
            dataclasses.replace(state, num_meshes=num_meshes),
        )
        return self._renderer, alpha
      self._renderer.close()

    from_gnm_kwargs = cast(_FromGNMKwargs, init_kwargs)
    renderer = render_gnm_mitsuba.GNMMeshRenderer.from_gnm(
        self.gnm_np, **from_gnm_kwargs
    )
    object.__setattr__(self, "_renderer", renderer)
    object.__setattr__(
        self,
        "_renderer_state",
        _RendererState(
            variant=current_variant,
            use_null_texture=use_null_texture,
            num_meshes=num_meshes,
        ),
    )
    return renderer, alpha

  def _render_canonical(
      self,
      *,
      gnm_parameters: param_module.GNMParameters,
      collection_mask: jt.Bool[np.ndarray, "P F U"],
      vertex_colors: jt.Float[jt.ArrayLike, "#P_in #F_in #U_in V 3"] | None,
  ) -> base.CanvasArray:
    """Renders canonical `LOOK_AT` or `SPIN` views."""
    num_people, num_frames, _ = collection_mask.shape
    width, height = self.canonical_image_size
    is_static_mesh = (num_frames == 1) or all(
        1 not in parameter.sharing.active_axes
        for parameter in (
            gnm_parameters.identity,
            gnm_parameters.expression,
            gnm_parameters.rotations,
            gnm_parameters.translation,
        )
    )
    if self.camera_mode == CameraMode.SPIN and is_static_mesh:
      eval_frames = 1
      out_frames = self.spin_period
    else:
      eval_frames = num_frames
      out_frames = num_frames

    if not np.any(collection_mask):
      return np.broadcast_to(
          np.asarray(self.canonical_background_color, dtype=np.uint8),
          (num_people, out_frames, 1, height, width, 3),
      ).copy()

    renderer, alpha = self._get_or_create_renderer(
        has_vertex_colors=vertex_colors is not None, num_meshes=1
    )
    posed_vertices = _evaluate_posed_vertices(
        gnm_np=self.gnm_np,
        gnm_parameters=gnm_parameters,
        num_people=num_people,
        num_frames=eval_frames,
        batch_size=self.batch_size,
        zero_rotation_joint_indices=self.zero_rotation_joint_indices,
    )
    vertex_colors_array = None
    if vertex_colors is not None:
      broadcast_colors = np.broadcast_to(
          np.asarray(vertex_colors, dtype=np.float32),
          collection_mask.shape + (self.gnm_np.num_vertices, 3),
      )
      vertex_colors_array = broadcast_colors[:, :, 0]

    background_color = (
        float(self.canonical_background_color[0]) / 255.0,
        float(self.canonical_background_color[1]) / 255.0,
        float(self.canonical_background_color[2]) / 255.0,
    )
    person_frame_masks = np.any(collection_mask, axis=-1)
    people_renders = []
    for person_index in range(num_people):
      person_vertices = posed_vertices[person_index]
      person_frame_mask = person_frame_masks[person_index]
      person_render = np.broadcast_to(
          np.asarray(self.canonical_background_color, dtype=np.uint8),
          (out_frames, height, width, 3),
      ).copy()

      if not np.any(person_frame_mask):
        people_renders.append(person_render)
        continue

      if self.camera_mode == CameraMode.SPIN and is_static_mesh:
        target_slice = slice(None)
        world_to_camera, camera_to_image = _compute_canonical_camera(
            gnm_np=self.gnm_np,
            person_vertices=person_vertices,
            camera_mode=self.camera_mode,
            image_size=(width, height),
            share_camera=self.share_camera,
            spin_period=self.spin_period,
            is_static_mesh=is_static_mesh,
        )
        static_vertices = person_vertices[0]
        vertices_to_render = np.broadcast_to(
            static_vertices, (self.spin_period, *static_vertices.shape)
        )
        if vertex_colors_array is None:
          person_colors = None
        else:
          first_valid_index = int(np.flatnonzero(person_frame_mask)[0])
          single_color = vertex_colors_array[person_index, first_valid_index]
          person_colors = np.broadcast_to(
              single_color, (self.spin_period, *single_color.shape)
          )
      elif self.camera_mode == CameraMode.LOOK_AT:
        target_slice = person_frame_mask
        valid_vertices = person_vertices[person_frame_mask]
        world_to_camera, camera_to_image = _compute_canonical_camera(
            gnm_np=self.gnm_np,
            person_vertices=valid_vertices,
            camera_mode=self.camera_mode,
            image_size=(width, height),
            share_camera=self.share_camera,
            spin_period=self.spin_period,
            is_static_mesh=is_static_mesh,
        )
        vertices_to_render = valid_vertices
        if vertex_colors_array is None:
          person_colors = None
        else:
          person_colors = vertex_colors_array[person_index, person_frame_mask]
      else:
        target_slice = person_frame_mask
        camera_vertices = person_vertices.copy()
        first_valid_index = int(np.flatnonzero(person_frame_mask)[0])
        camera_vertices[~person_frame_mask] = person_vertices[first_valid_index]
        world_to_camera, camera_to_image = _compute_canonical_camera(
            gnm_np=self.gnm_np,
            person_vertices=camera_vertices,
            camera_mode=self.camera_mode,
            image_size=(width, height),
            share_camera=self.share_camera,
            spin_period=self.spin_period,
            is_static_mesh=is_static_mesh,
        )
        vertices_to_render = person_vertices[person_frame_mask]
        if world_to_camera.ndim == 3:
          world_to_camera = world_to_camera[person_frame_mask]
        if camera_to_image.ndim == 3:
          camera_to_image = camera_to_image[person_frame_mask]
        if vertex_colors_array is None:
          person_colors = None
        else:
          person_colors = vertex_colors_array[person_index, person_frame_mask]

      rendered = _render_and_composite(
          renderer=renderer,
          vertices=vertices_to_render,
          world_to_camera=world_to_camera,
          camera_to_image=camera_to_image,
          image_size=(width, height),
          background=background_color,
          alpha=alpha,
          batch_size=self.batch_size,
          vertex_colors=person_colors,
          multiple_gnms=False,
      )
      person_render[target_slice] = rendered
      people_renders.append(person_render)

    stacked_renders = np.stack(people_renders, axis=0)
    return stacked_renders[:, :, np.newaxis, :, :, :]

  def _render_observed(
      self,
      *,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters,
      gnm_parameters: param_module.GNMParameters,
      collection_mask: jt.Bool[np.ndarray, "P F U"],
      canvas: base.CanvasArray | None = None,
      vertex_colors: (
          jt.Float[jt.ArrayLike, "#P_in #F_in #U_in V 3"] | None
      ) = None,
  ) -> base.CanvasArray:
    """Validates camera and canvas inputs and renders `CameraMode.OBSERVED`."""
    if self.camera_key is None:
      raise ValueError(
          "GNMMeshVisualizer with CameraMode.OBSERVED requires non-None"
          " camera_key."
      )

    if self.canvas_initializer is None:
      if canvas is None:
        raise ValueError(
            "GNMMeshVisualizer with CameraMode.OBSERVED requires either a"
            " pre-initialized canvas or a non-None canvas_initializer."
        )
      background_images = base.validate_canvas(canvas, collection)
    else:
      background_images = self.resolve_canvas(
          collection,
          parameters,
          canvas,
          canvas_initializer=self.canvas_initializer,
      )

    num_people = collection_mask.shape[0]
    shared_scene = background_images.shape[0] == 1 and num_people > 1

    camera_subpath = base.validate_key_root(self.camera_key, "parameters")
    camera = pending.require(
        parameters.get_by_path(camera_subpath),
        str(self.camera_key),
        camera_module.Camera,
    )

    world_to_camera, camera_matrix = camera.get_opencv_matrices()
    world_to_camera = np.broadcast_to(
        np.asarray(world_to_camera), collection_mask.shape + (4, 4)
    ).copy()
    camera_matrix = np.broadcast_to(
        np.asarray(camera_matrix), collection_mask.shape + (3, 3)
    ).copy()
    mean_focal_length = 0.5 * (
        camera_matrix[:, :, :, 0, 0] + camera_matrix[:, :, :, 1, 1]
    )
    camera_matrix[:, :, :, 0, 0] = mean_focal_length
    camera_matrix[:, :, :, 1, 1] = mean_focal_length
    camera_matrix[:, :, :, 0, 1] = 0.0

    if shared_scene:
      if not np.allclose(
          world_to_camera, world_to_camera[:1]
      ) or not np.allclose(camera_matrix, camera_matrix[:1]):
        raise ValueError(
            "Shared-scene rendering (canvas.shape[0] == 1 with num_people > 1)"
            " requires camera parameters to be shared across people."
        )

    if not np.any(collection_mask):
      return background_images.copy()

    vertex_colors_array = None
    if vertex_colors is not None:
      vertex_colors_array = np.broadcast_to(
          np.asarray(vertex_colors, dtype=np.float32),
          collection_mask.shape + (self.gnm_np.num_vertices, 3),
      )

    if shared_scene:
      return self._render_observed_shared_scene(
          gnm_parameters=gnm_parameters,
          collection_mask=collection_mask,
          background_images=background_images,
          world_to_camera=world_to_camera,
          camera_matrix=camera_matrix,
          vertex_colors_array=vertex_colors_array,
      )

    return self._render_observed_per_view(
        gnm_parameters=gnm_parameters,
        collection_mask=collection_mask,
        background_images=background_images,
        world_to_camera=world_to_camera,
        camera_matrix=camera_matrix,
        vertex_colors_array=vertex_colors_array,
    )

  def _render_observed_shared_scene(
      self,
      *,
      gnm_parameters: param_module.GNMParameters,
      collection_mask: jt.Bool[np.ndarray, "P F U"],
      background_images: base.CanvasArray,
      world_to_camera: jt.Float[np.ndarray, "P F U 4 4"],
      camera_matrix: jt.Float[np.ndarray, "P F U 3 3"],
      vertex_colors_array: jt.Float[np.ndarray, "P F U V 3"] | None,
  ) -> base.CanvasArray:
    """Renders multi-person shared-scene frames grouped by active count."""
    num_people, num_frames, num_views = collection_mask.shape
    height = int(background_images.shape[-3])
    width = int(background_images.shape[-2])
    posed_vertices = _evaluate_posed_vertices(
        gnm_np=self.gnm_np,
        gnm_parameters=gnm_parameters,
        num_people=num_people,
        num_frames=num_frames,
        batch_size=self.batch_size,
        zero_rotation_joint_indices=self.zero_rotation_joint_indices,
    )
    groups: dict[int, list[tuple[int, int, jt.Int[np.ndarray, "M"]]]] = {}
    for frame_index, view_index in itertools.product(
        range(num_frames), range(num_views)
    ):
      valid_people = np.flatnonzero(collection_mask[:, frame_index, view_index])
      if valid_people.size == 0:
        continue
      num_active = valid_people.size
      groups.setdefault(num_active, []).append(
          (frame_index, view_index, valid_people)
      )

    output_canvas = background_images.copy()
    for num_active, group_entries in groups.items():
      renderer, alpha = self._get_or_create_renderer(
          has_vertex_colors=vertex_colors_array is not None,
          num_meshes=num_active,
      )
      vertices_list = []
      world_to_camera_list = []
      camera_to_image_list = []
      background_list = []
      colors_list = []
      for frame_index, view_index, valid_people in group_entries:
        vertices_list.append(posed_vertices[valid_people, frame_index])
        world_to_camera_list.append(world_to_camera[0, frame_index, view_index])
        camera_to_image_list.append(
            camera_matrix[0, frame_index, view_index, :3, :3]
        )
        background_list.append(output_canvas[0, frame_index, view_index])
        if vertex_colors_array is not None:
          colors_list.append(
              vertex_colors_array[valid_people, frame_index, view_index]
          )
      batch_vertices = np.stack(vertices_list, axis=0)
      batch_world_to_camera = np.stack(world_to_camera_list, axis=0)
      batch_camera_to_image = np.stack(camera_to_image_list, axis=0)
      batch_background = np.stack(background_list, axis=0)
      if vertex_colors_array is None:
        batch_colors = None
      else:
        batch_colors = np.stack(colors_list, axis=0)

      rendered_group = _render_and_composite(
          renderer=renderer,
          vertices=batch_vertices,
          world_to_camera=batch_world_to_camera,
          camera_to_image=batch_camera_to_image,
          image_size=(width, height),
          background=batch_background,
          alpha=alpha,
          batch_size=self.batch_size,
          vertex_colors=batch_colors,
          multiple_gnms=True,
      )
      for entry_index, (frame_index, view_index, _) in enumerate(group_entries):
        output_canvas[0, frame_index, view_index] = rendered_group[entry_index]

    return output_canvas

  def _render_observed_per_view(
      self,
      *,
      gnm_parameters: param_module.GNMParameters,
      collection_mask: jt.Bool[np.ndarray, "P F U"],
      background_images: base.CanvasArray,
      world_to_camera: jt.Float[np.ndarray, "P F U 4 4"],
      camera_matrix: jt.Float[np.ndarray, "P F U 3 3"],
      vertex_colors_array: jt.Float[np.ndarray, "P F U V 3"] | None,
  ) -> base.CanvasArray:
    """Renders per-view `OBSERVED` chunks reusing `_renderer` across batches."""
    renderer, alpha = self._get_or_create_renderer(
        has_vertex_colors=vertex_colors_array is not None, num_meshes=1
    )
    batch_shape = collection_mask.shape
    num_people, num_frames, _ = batch_shape
    height = int(background_images.shape[-3])
    width = int(background_images.shape[-2])

    gnm_parameters_pf = gnm_parameters[:, :num_frames, :].broadcast_to(
        (num_people, num_frames, 1)
    )
    flat_pf_mask = np.any(collection_mask, axis=2).reshape(-1)
    posed_vertices = np.zeros(
        (num_people * num_frames, self.gnm_np.num_vertices, 3),
        dtype=np.float32,
    )
    current_index = 0
    for chunk in param_module.iter_parameter_batches(
        gnm_parameters_pf, batch_size=self.batch_size
    ):
      chunk_size = int(chunk["identity"].shape[0])
      valid_offsets = np.flatnonzero(
          flat_pf_mask[current_index : current_index + chunk_size]
      )
      if valid_offsets.size > 0:
        if valid_offsets.size < chunk_size:
          sub_chunk = param_module.GNMParameterBatch(
              start_index=chunk["start_index"],
              end_index=chunk["end_index"],
              identity=chunk["identity"][valid_offsets],
              expression=chunk["expression"][valid_offsets],
              rotations=chunk["rotations"][valid_offsets],
              translation=chunk["translation"][valid_offsets],
          )
        else:
          sub_chunk = chunk
        chunk_skinned = _skin_chunk_vertices(
            gnm_np=self.gnm_np,
            chunk=sub_chunk,
            zero_rotation_joint_indices=self.zero_rotation_joint_indices,
        )
        posed_vertices[current_index + valid_offsets] = chunk_skinned
      current_index += chunk_size
    posed_vertices = posed_vertices.reshape(
        num_people, num_frames, self.gnm_np.num_vertices, 3
    )

    p_indices, f_indices, u_indices = np.nonzero(collection_mask)
    if p_indices.size == 0:
      return background_images.copy()

    valid_vertices = posed_vertices[p_indices, f_indices]
    valid_world_to_camera = world_to_camera[p_indices, f_indices, u_indices]
    valid_camera_matrix = camera_matrix[p_indices, f_indices, u_indices, :3, :3]
    valid_backgrounds = background_images[p_indices, f_indices, u_indices]

    if vertex_colors_array is None:
      valid_colors = None
    else:
      valid_colors = vertex_colors_array[p_indices, f_indices, u_indices]

    rendered_valid = _render_and_composite(
        renderer=renderer,
        vertices=valid_vertices,
        world_to_camera=valid_world_to_camera,
        camera_to_image=valid_camera_matrix,
        image_size=(width, height),
        background=valid_backgrounds,
        alpha=alpha,
        batch_size=self.batch_size,
        vertex_colors=valid_colors,
        multiple_gnms=False,
    )

    output_canvas = background_images.copy()
    output_canvas[p_indices, f_indices, u_indices] = rendered_valid
    return output_canvas


def _render_and_composite(
    *,
    renderer: render_gnm_mitsuba.GNMMeshRenderer,
    vertices: jt.Float[np.ndarray, "N *M V 3"],
    world_to_camera: jt.Float[np.ndarray, "*B 4 4"],
    camera_to_image: (
        jt.Float[np.ndarray, "*B 4 4"] | jt.Float[np.ndarray, "*B 3 3"]
    ),
    image_size: tuple[int, int],
    background: tuple[float, float, float] | jt.UInt8[np.ndarray, "N H W 3"],
    alpha: float,
    batch_size: int | None,
    vertex_colors: jt.Float[np.ndarray, "N *M V 3"] | None = None,
    multiple_gnms: bool = False,
) -> jt.UInt8[np.ndarray, "N H W 3"]:
  """Renders `vertices` in `batch_size` chunks and composites to `uint8`."""
  num_items = int(vertices.shape[0])
  effective_batch_size = num_items if batch_size is None else batch_size
  rendered_chunks = []
  for start in range(0, num_items, effective_batch_size):
    stop = min(start + effective_batch_size, num_items)
    chunk_vertices = vertices[start:stop]
    if world_to_camera.ndim == 3:
      chunk_world_to_camera = world_to_camera[start:stop]
    else:
      chunk_world_to_camera = world_to_camera

    if camera_to_image.ndim == 3:
      chunk_camera_to_image = camera_to_image[start:stop]
    else:
      chunk_camera_to_image = camera_to_image

    if isinstance(background, np.ndarray):
      chunk_background = background[start:stop]
    else:
      chunk_background = background

    if vertex_colors is None:
      chunk_colors = None
    else:
      chunk_colors = vertex_colors[start:stop]

    chunk_output = renderer.render(
        vertices=chunk_vertices,
        world_to_camera=chunk_world_to_camera,
        camera_to_image=chunk_camera_to_image,
        image_size=image_size,
        vertex_colors=chunk_colors,
        multiple_gnms=multiple_gnms,
    )
    rendered_chunks.append(
        chunk_output.composite(
            background=chunk_background, alpha=alpha, dtype=np.uint8
        )
    )
  if len(rendered_chunks) == 1:
    return rendered_chunks[0]
  return np.concatenate(rendered_chunks, axis=0)


def _skin_chunk_vertices(
    *,
    gnm_np: gnm_numpy.GNM,
    chunk: param_module.GNMParameterBatch,
    zero_rotation_joint_indices: Sequence[int] | None = None,
) -> jt.Float[np.ndarray, "C V 3"]:
  """Applies optional joint rotation zeroing and skins a parameter chunk."""
  rotations_input = chunk["rotations"]
  if zero_rotation_joint_indices:
    rotations_input = np.array(rotations_input, copy=True)
    rotations_input[:, zero_rotation_joint_indices, :] = 0.0
  return np.asarray(
      gnm_np(
          identity=chunk["identity"],
          expression=chunk["expression"],
          rotations=rotations_input,
          translation=chunk["translation"],
      )
  )


def _evaluate_posed_vertices(
    *,
    gnm_np: gnm_numpy.GNM,
    gnm_parameters: param_module.GNMParameters,
    num_people: int,
    num_frames: int,
    batch_size: int | None,
    zero_rotation_joint_indices: Sequence[int] | None = None,
) -> jt.Float[np.ndarray, "P F V 3"]:
  """Evaluates posed 3D vertices of shape `(P, F, V, 3)` in chunks."""
  gnm_parameters_per_frame = gnm_parameters[:, :num_frames, :].broadcast_to(
      (num_people, num_frames, 1)
  )
  vertex_chunks = []
  for chunk in param_module.iter_parameter_batches(
      gnm_parameters_per_frame, batch_size=batch_size
  ):
    chunk_vertices = _skin_chunk_vertices(
        gnm_np=gnm_np,
        chunk=chunk,
        zero_rotation_joint_indices=zero_rotation_joint_indices,
    )
    vertex_chunks.append(chunk_vertices)
  return np.concatenate(vertex_chunks, axis=0).reshape(
      num_people, num_frames, gnm_np.num_vertices, 3
  )


def _resolve_gnm_parameters(
    *,
    parameters: param_module.FittingParameters,
    gnm_np: gnm_numpy.GNM,
    identity_key: routing.Key[parameter_container.Parameter] | None,
    expression_key: routing.Key[parameter_container.Parameter] | None,
    rotations_key: routing.Key[parameter_container.Parameter] | None,
    translation_key: routing.Key[parameter_container.Parameter] | None,
) -> param_module.GNMParameters:
  """Resolves individual GNM parameter keys into a `GNMParameters` container."""
  if identity_key is None:
    identity = parameter_container.Parameter.create(
        jnp.zeros((1, 1, 1, gnm_np.identity_dim), dtype=jnp.float32),
        sharing=parameter_container.ParameterSharing.GLOBAL,
        semantic_rank=1,
    )
  else:
    subpath = base.validate_key_root(identity_key, "parameters")
    identity = pending.require(
        parameters.get_by_path(subpath),
        str(identity_key),
        parameter_container.Parameter,
    )

  if expression_key is None:
    expression = parameter_container.Parameter.create(
        jnp.zeros((1, 1, 1, gnm_np.expression_dim), dtype=jnp.float32),
        sharing=parameter_container.ParameterSharing.GLOBAL,
        semantic_rank=1,
    )
  else:
    subpath = base.validate_key_root(expression_key, "parameters")
    expression = pending.require(
        parameters.get_by_path(subpath),
        str(expression_key),
        parameter_container.Parameter,
    )

  if rotations_key is None:
    rotations = parameter_container.Parameter.create(
        jnp.zeros((1, 1, 1, gnm_np.num_joints, 3), dtype=jnp.float32),
        sharing=parameter_container.ParameterSharing.GLOBAL,
        semantic_rank=2,
    )
  else:
    subpath = base.validate_key_root(rotations_key, "parameters")
    rotations = pending.require(
        parameters.get_by_path(subpath),
        str(rotations_key),
        parameter_container.Parameter,
    )

  if translation_key is None:
    translation = parameter_container.Parameter.create(
        jnp.zeros((1, 1, 1, 3), dtype=jnp.float32),
        sharing=parameter_container.ParameterSharing.GLOBAL,
        semantic_rank=1,
    )
  else:
    subpath = base.validate_key_root(translation_key, "parameters")
    translation = pending.require(
        parameters.get_by_path(subpath),
        str(translation_key),
        parameter_container.Parameter,
    )

  return param_module.GNMParameters.create(
      identity=identity,
      expression=expression,
      rotations=rotations,
      translation=translation,
  )


def _compute_canonical_camera(
    *,
    gnm_np: gnm_numpy.GNM,
    person_vertices: jt.Float[np.ndarray, "F V 3"],
    camera_mode: CameraMode,
    image_size: tuple[int, int],
    share_camera: bool,
    spin_period: int,
    is_static_mesh: bool,
) -> tuple[
    jt.Float[np.ndarray, "*B 4 4"],
    jt.Float[np.ndarray, "*B 4 4"],
]:
  """Computes canonical `(world_to_camera, camera_to_image)` matrices.

  Args:
    gnm_np: NumPy GNM shape model.
    person_vertices: Per-frame mesh vertices of shape `(F, V, 3)`.
    camera_mode: Canonical camera mode (`LOOK_AT` or `SPIN`).
    image_size: Render `(width, height)` dimensions in pixels.
    share_camera: Whether to share a single canonical camera across frames.
    spin_period: Number of frames per full 360-degree turntable rotation.
    is_static_mesh: Whether the mesh geometry is constant across frames.

  Returns:
    Tuple `(world_to_camera, camera_to_image)` of `4 x 4` camera matrices.

  Raises:
    ValueError: If `camera_mode` is not `CameraMode.LOOK_AT` or
      `CameraMode.SPIN`.
  """
  if camera_mode == CameraMode.SPIN:
    target_vertices = person_vertices[0] if is_static_mesh else person_vertices
    world_to_camera = render_common.get_spin_world_to_camera(
        gnm_np,
        target_vertices,
        has_time_dimension=not is_static_mesh,
        spin_period=spin_period,
        share_camera=share_camera,
    )
    camera_to_image = render_common.get_fill_factor_camera_to_image(
        gnm_np, target_vertices, image_size=image_size
    )
    return np.asarray(world_to_camera), np.asarray(camera_to_image)
  elif camera_mode == CameraMode.LOOK_AT:
    world_to_camera = render_common.get_look_at_world_to_camera(
        gnm_np, person_vertices, share_camera=share_camera
    )
    camera_to_image = render_common.get_fill_factor_camera_to_image(
        gnm_np, person_vertices, image_size=image_size
    )
    return np.asarray(world_to_camera), np.asarray(camera_to_image)
  else:
    raise ValueError(f"Unsupported canonical camera mode: {camera_mode}")


class _FromGNMKwargs(TypedDict, total=False):
  """Keyword arguments forwarded to `GNMMeshRenderer.from_gnm`.

  Attributes:
    triangles: Triangle groups or triangle face index array.
    texture: Texture specification for Mitsuba rendering.
    multisample_antialiasing: Anti-aliasing supersampling factor.
    vertex_colors: Optional per-vertex RGB colors array.
    include_shading: Whether to include Half-Lambert lighting and shading.
    ambient_light: Ambient lighting intensity factor.
    backface_culling: Whether to discard backward-facing triangles.
    verbose: Whether to enable verbose Mitsuba output.
    spp: Number of samples per pixel for raytracing.
  """

  triangles: render_common.TriangleGroups
  texture: render_common.Texture
  multisample_antialiasing: int
  vertex_colors: jt.Float[np.ndarray, "... V 3"] | None
  include_shading: bool
  ambient_light: float
  backface_culling: bool
  verbose: bool
  spp: int
