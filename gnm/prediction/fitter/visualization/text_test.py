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

import dataclasses

from absl.testing import absltest
import cv2
from gnm.prediction.fitter.visualization import text as text_viz
import numpy as np


class ImageWithTextTest(absltest.TestCase):

  def test_text_style_defaults(self) -> None:
    style = text_viz.TextStyle()
    self.assertEqual(style.font_scale, 2.0)
    self.assertEqual(style.thickness, 2)
    self.assertEqual(style.color, text_viz.WHITE)
    self.assertEqual(style.outline_thickness, 2)
    self.assertEqual(style.outline_color, text_viz.BLACK)
    self.assertEqual(style.location, (14, 28))
    self.assertEqual(style.font_type, cv2.FONT_HERSHEY_PLAIN)

  def test_text_style_is_frozen(self) -> None:
    style = text_viz.TextStyle()
    with self.assertRaises(dataclasses.FrozenInstanceError):
      setattr(style, "font_scale", 3.0)

  def test_default_rendering_on_blank_image(self) -> None:
    canvas = np.zeros((128, 128, 3), dtype=np.uint8)
    rendered_image = text_viz.image_with_text(canvas, "Sample Text")

    self.assertFalse(np.allclose(canvas, rendered_image))
    self.assertTrue(np.any(np.all(rendered_image == text_viz.WHITE, axis=-1)))

  def test_rendering_with_outline_and_foreground(self) -> None:
    canvas = np.full((128, 128, 3), fill_value=128, dtype=np.uint8)
    rendered_image = text_viz.image_with_text(canvas, "Sample Text")

    # Outline is black (0, 0, 0).
    self.assertTrue(np.any(np.all(rendered_image == text_viz.BLACK, axis=-1)))
    # Foreground is white (255, 255, 255).
    self.assertTrue(np.any(np.all(rendered_image == text_viz.WHITE, axis=-1)))

  def test_outline_thickness_zero_disables_outline(self) -> None:
    canvas = np.full((128, 128, 3), fill_value=128, dtype=np.uint8)
    style = text_viz.TextStyle(outline_thickness=0)
    rendered_image = text_viz.image_with_text(
        canvas, "Sample Text", style=style
    )

    # When outline_thickness is 0, no pure black pixels should be drawn.
    self.assertFalse(np.any(np.all(rendered_image == text_viz.BLACK, axis=-1)))
    # Foreground is still drawn.
    self.assertTrue(np.any(np.all(rendered_image == text_viz.WHITE, axis=-1)))

  def test_custom_outline_color_and_thickness(self) -> None:
    canvas = np.full((128, 128, 3), fill_value=128, dtype=np.uint8)
    custom_outline_color = (255, 0, 0)
    style = text_viz.TextStyle(
        outline_thickness=3,
        outline_color=custom_outline_color,
    )
    rendered_image = text_viz.image_with_text(
        canvas,
        "Sample Text",
        style=style,
    )

    self.assertTrue(
        np.any(np.all(rendered_image == custom_outline_color, axis=-1))
    )
    self.assertTrue(np.any(np.all(rendered_image == text_viz.WHITE, axis=-1)))

  def test_copy_true_does_not_mutate_input_image(self) -> None:
    canvas = np.zeros((64, 64, 3), dtype=np.uint8)
    rendered_image = text_viz.image_with_text(canvas, "Sample", copy=True)

    self.assertTrue(np.all(canvas == 0))
    self.assertIsNot(rendered_image, canvas)

  def test_copy_false_mutates_input_image_in_place(self) -> None:
    canvas = np.zeros((64, 64, 3), dtype=np.uint8)
    rendered_image = text_viz.image_with_text(canvas, "Sample", copy=False)

    self.assertIs(rendered_image, canvas)
    self.assertFalse(np.all(canvas == 0))

  def test_custom_parameters(self) -> None:
    canvas_custom = np.zeros((256, 256, 3), dtype=np.uint8)
    canvas_default = np.zeros((256, 256, 3), dtype=np.uint8)
    custom_color = (0, 255, 0)
    custom_location = (40, 60)
    custom_font_scale = 1.5
    custom_thickness = 2

    style = text_viz.TextStyle(
        font_scale=custom_font_scale,
        thickness=custom_thickness,
        color=custom_color,
        location=custom_location,
    )
    rendered_custom = text_viz.image_with_text(
        canvas_custom,
        "Custom Text",
        style=style,
    )
    rendered_default = text_viz.image_with_text(
        canvas_default,
        "Custom Text",
    )

    self.assertFalse(np.array_equal(rendered_custom, rendered_default))
    self.assertTrue(np.any(np.all(rendered_custom == custom_color, axis=-1)))

  def test_four_channel_rgba_preserves_alpha_with_outline(self) -> None:
    canvas = np.full((128, 128, 4), fill_value=128, dtype=np.uint8)
    canvas[..., 3] = 200
    outline_color = (255, 0, 0)
    style = text_viz.TextStyle(
        outline_thickness=3,
        outline_color=outline_color,
    )
    rendered = text_viz.image_with_text(canvas, "RGBA", style=style)

    self.assertEqual(rendered.shape, (128, 128, 4))
    self.assertTrue(np.all(rendered[..., 3] == 200))
    self.assertTrue(np.any(np.all(rendered[..., :3] == outline_color, axis=-1)))
    self.assertTrue(
        np.any(np.all(rendered[..., :3] == text_viz.WHITE, axis=-1))
    )


if __name__ == "__main__":
  absltest.main()
