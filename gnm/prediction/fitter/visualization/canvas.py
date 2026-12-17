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

"""Canvas initialization and background processing for GNM visualizers."""

from gnm.prediction.fitter import camera as camera_module
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import parameters as param_module
from gnm.prediction.fitter import pending
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import routing
from gnm.prediction.fitter.visualization import base
import numpy as np


@pytree.pytree_dataclass
class ImageCanvasInitializer(base.Visualizer):
  """Initializes a `(P_canvas, F, U, H, W, 3)` RGB canvas from an image.

  Attributes:
    image_key: Routing path to the RGB image array in the context.
    per_person: Optional person-axis control for canvases.
  """

  image_key: routing.Key[object] = routing.key(
      "collection.image", access=routing.Access.READ
  )
  per_person: bool | None = pytree.field(default=None, pytree_node=False)

  def visualize(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters | None = None,
      *,
      canvas: base.CanvasArray | None = None,
  ) -> base.CanvasArray:
    """Returns a writable `(P_canvas, F, U, H, W, 3)` uint8 RGB canvas."""
    if canvas is not None:
      return base.validate_canvas(canvas, collection)

    raw_image = self.resolve(self.image_key, collection, parameters)
    resolved_image = pending.require(raw_image, str(self.image_key))
    image_array = np.asarray(resolved_image)

    if image_array.ndim == 5:
      image_array = image_array[np.newaxis, ...]
    elif image_array.ndim != 6:
      raise ValueError(
          f"Expected 5D or 6D image array, got {image_array.shape}."
      )

    num_image_people = int(image_array.shape[0])
    if self.per_person and num_image_people == 1 and collection.num_people > 1:
      image_array = np.repeat(image_array, collection.num_people, axis=0)
    elif (
        self.per_person is not None
        and not self.per_person
        and num_image_people > 1
    ):
      image_array = image_array[:1]

    return base.validate_canvas(image_array, collection)


@pytree.pytree_dataclass
class ConstantBackgroundInitializer(base.Visualizer):
  """Initializes a `(P_canvas, F, U, H, W, 3)` solid-color RGB canvas.

  Attributes:
    color: Solid RGB color tuple `(R, G, B)`.
    image_size: Optional `(width, height)` canvas dimensions.
    per_person: Optional person-axis control for canvases.
  """

  color: base.RgbColor = pytree.field(default=(0, 0, 0), pytree_node=False)
  image_size: tuple[int, int] | None = pytree.field(
      default=None, pytree_node=False
  )
  per_person: bool | None = pytree.field(default=None, pytree_node=False)

  def visualize(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters | None = None,
      *,
      canvas: base.CanvasArray | None = None,
  ) -> base.CanvasArray:
    """Returns a writable `(P_canvas, F, U, H, W, 3)` uint8 RGB canvas."""
    if canvas is not None:
      return base.validate_canvas(canvas, collection)

    if self.image_size is not None:
      width, height = self.image_size
    else:
      width, height = camera_module.resolve_image_size(
          camera=parameters.camera if parameters is not None else None,
          image_size=collection.image_size,
      )
    target_people = _resolve_target_people(
        per_person=self.per_person,
        collection=collection,
    )
    canvas_shape = (
        target_people,
        collection.num_frames,
        collection.num_views,
        height,
        width,
        3,
    )
    fill_color = np.asarray(self.color, dtype=np.uint8)
    return np.broadcast_to(fill_color, canvas_shape).copy()


@pytree.pytree_dataclass
class AdjustBackground(base.Visualizer):
  """Remaps uint8 canvas intensities into [min_intensity, max_intensity].

  Attributes:
    min_intensity: Lower bound in [0.0, 1.0] for remapped intensities.
    max_intensity: Upper bound in [0.0, 1.0] for remapped intensities.
    canvas_initializer: Visualizer used to initialize canvas when canvas is
      None.
  """

  min_intensity: float = pytree.field(default=0.3, pytree_node=False)
  max_intensity: float = pytree.field(default=0.8, pytree_node=False)
  canvas_initializer: base.Visualizer = pytree.field(
      default_factory=ImageCanvasInitializer, pytree_node=False
  )

  def __post_init__(self) -> None:
    super().__post_init__()
    if not (0.0 <= self.min_intensity <= self.max_intensity <= 1.0):
      raise ValueError(
          "Expected 0.0 <= min_intensity <= max_intensity <= 1.0, got"
          f" min_intensity={self.min_intensity},"
          f" max_intensity={self.max_intensity}."
      )

  def visualize(
      self,
      collection: collection_module.Collection,
      parameters: param_module.FittingParameters | None = None,
      *,
      canvas: base.CanvasArray | None = None,
  ) -> base.CanvasArray:
    """Remaps canvas (or canvas_initializer output) to intensity range."""
    target_canvas = self.resolve_canvas(
        collection,
        parameters,
        canvas,
        canvas_initializer=self.canvas_initializer,
    )
    scale = self.max_intensity - self.min_intensity
    bg_float = (
        target_canvas.astype(np.float32) / 255.0
    ) * scale + self.min_intensity
    return np.rint(bg_float * 255.0).clip(0, 255).astype(np.uint8)


def _resolve_target_people(
    *,
    per_person: bool | None,
    collection: collection_module.Collection,
) -> int:
  """Resolves the leading person dimension P_canvas for a canvas."""
  if per_person is not None:
    return collection.num_people if per_person else 1

  if collection.image is not None and collection.image is not pending.PENDING:
    return int(collection.image.shape[0])

  return collection.num_people
