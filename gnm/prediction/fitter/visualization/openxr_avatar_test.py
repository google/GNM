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
import os
import pathlib
from typing import Any, TYPE_CHECKING, cast
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import cv2
from gnm import gnm_specs
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import parameter_container
from gnm.prediction.fitter import parameters as parameter_module
from gnm.prediction.fitter.visualization import gnm_mesh
from gnm.prediction.fitter.visualization import openxr_avatar
from gnm.shape import gnm_shape_specs
from gnm.shape.conversion.openxr import openxr_conversion
import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import transform

if TYPE_CHECKING:
  import pygltflib.lib as gltflib  # pylint: disable=import-outside-toplevel
else:
  try:
    import pygltflib.lib as gltflib  # pylint: disable=import-outside-toplevel
  except ModuleNotFoundError:
    import pygltflib as gltflib  # pylint: disable=import-outside-toplevel


def _write_synthetic_avatar_bundle(
    directory: pathlib.Path,
    *,
    overrides: dict[str, Any] | None = None,
    albedo_shape: tuple[int, int, int] = (8, 8, 3),
    albedo_dtype: Any = np.uint8,
    write_normal: bool = False,
) -> pathlib.Path:
  """Writes a minimal synthetic OpenXR avatar rig + PNG textures into dir."""
  max_val = 65535 if albedo_dtype == np.uint16 else 180
  albedo = np.full(albedo_shape, max_val, dtype=albedo_dtype)
  cv2.imwrite(str(directory / "mat0_albedo.png"), albedo)
  bump_file = ""
  if write_normal:
    normal = np.full((8, 8, 3), 128, dtype=np.uint8)
    normal[:, :, 0] = 255
    cv2.imwrite(str(directory / "mat0_normal.png"), normal)
    bump_file = "mat0_normal.png"

  rest_vertices = np.array(
      [
          [-0.25, 0.0, 0.85],
          [0.25, 0.0, 0.85],
          [0.0, 0.0, 1.35],
      ],
      dtype=np.float32,
  )
  shape_deltas = np.zeros((4, 3, 3), dtype=np.float32)
  shape_deltas[0, 2, 2] = 0.05

  active_weights = np.zeros((3, 5), dtype=np.float32)
  active_weights[:, 2] = 1.0  # driven by head bone
  rest_weights = np.zeros((3, 1), dtype=np.float32)

  arrays: dict[str, Any] = dict(
      v_rest=rest_vertices,
      shape_deltas=shape_deltas,
      oxr_names=np.array(
          ["EyesClosedL", "LidTightenerL", "EyesClosedR", "LidTightenerR"]
      ),
      bone_pivots=np.broadcast_to(
          np.array([0.0, 0.0, 0.85], dtype=np.float32), (5, 3)
      ).copy(),
      bone_parents=np.array([-1, 0, 1, 2, 2], dtype=np.int32),
      arm_rot=np.eye(3, dtype=np.float32),
      w_active=active_weights,
      w_rest=rest_weights,
      target_z=np.float32(1.10),
      z_max=np.float32(1.40),
      lens=np.float32(60.0),
      num_mats=np.int32(1),
      mat_colors=np.array([[0.8, 0.5, 0.4]], dtype=np.float32),
      mat_roughness=np.array([0.5], dtype=np.float32),
      mat_specular=np.array([0.3], dtype=np.float32),
      mat_albedo_files=np.array(["mat0_albedo.png"]),
      mat_bump_files=np.array([bump_file]),
      m0_orig_vi=np.array([0, 1, 2], dtype=np.int32),
      m0_uv=np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]], dtype=np.float32),
      m0_tris=np.array([[0, 2, 1]], dtype=np.int32),
  )
  if overrides:
    arrays.update(overrides)
  np.savez(directory / "synthetic_rig.npz", **arrays)
  return directory


class OpenXRAvatarTest(parameterized.TestCase):

  def setUp(self) -> None:
    super().setUp()
    self.bundle_dir = pathlib.Path(self.create_tempdir().full_path)
    _write_synthetic_avatar_bundle(self.bundle_dir)
    self.bundle = openxr_avatar.load_openxr_avatar_bundle(self.bundle_dir)

  def test_load_bundle_missing_directory_raises(self) -> None:
    with self.assertRaises(FileNotFoundError):
      openxr_avatar.load_openxr_avatar_bundle(self.bundle_dir / "missing")

  @parameterized.named_parameters(
      dict(
          testcase_name="invalid_image_size",
          kwargs={"image_size": (0, 64)},
          error_re="Expected image_size dimensions to be positive",
      ),
      dict(
          testcase_name="invalid_spp",
          kwargs={"spp": 0},
          error_re="Expected spp >= 1",
      ),
      dict(
          testcase_name="invalid_stabilization_frames",
          kwargs={"stabilization_frames": 0},
          error_re="Expected stabilization_frames >= 1",
      ),
      dict(
          testcase_name="invalid_background_color_range",
          kwargs={"background_color": (256, 0, 0)},
          error_re=r"background_color\[0\]",
      ),
      dict(
          testcase_name="invalid_background_color_length",
          kwargs={"background_color": (10, 20)},
          error_re="3 RGB channels",
      ),
      dict(
          testcase_name="invalid_expression_key_root",
          kwargs={"expression_key": "collection.expression"},
          error_re="parameters",
      ),
  )
  def test_visualizer_post_init_validation(self, kwargs, error_re: str) -> None:
    with self.assertRaisesRegex(ValueError, error_re):
      openxr_avatar.OpenXRAvatarVisualizer(bundle=self.bundle, **kwargs)

  @parameterized.named_parameters(
      dict(testcase_name="rig_traversal", rig_filename="../evil.npz"),
      dict(testcase_name="rig_absolute", rig_filename="/etc/passwd"),
  )
  def test_load_bundle_rejects_unsafe_rig_filename(
      self, rig_filename: str
  ) -> None:
    with self.assertRaisesRegex(ValueError, "relative path"):
      openxr_avatar.load_openxr_avatar_bundle(
          self.bundle_dir, rig_filename=rig_filename
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="albedo_traversal",
          overrides={"mat_albedo_files": np.array(["../outside.png"])},
          error_re="relative path",
      ),
      dict(
          testcase_name="bump_absolute",
          overrides={"mat_bump_files": np.array(["/etc/passwd"])},
          error_re="relative path",
      ),
      dict(
          testcase_name="negative_tris",
          overrides={"m0_tris": np.array([[-1, 2, 1]], dtype=np.int32)},
          error_re="out of bounds",
      ),
      dict(
          testcase_name="oob_tris",
          overrides={"m0_tris": np.array([[0, 2, 9]], dtype=np.int32)},
          error_re="out of bounds",
      ),
      dict(
          testcase_name="negative_orig_vi",
          overrides={"m0_orig_vi": np.array([-1, 1, 2], dtype=np.int32)},
          error_re="out of bounds",
      ),
      dict(
          testcase_name="invalid_bone_parents",
          overrides={
              "bone_parents": np.array([-1, 2, 1, 2, 2], dtype=np.int32)
          },
          error_re="Invalid bone_parents",
      ),
      dict(
          testcase_name="nonpositive_lens",
          overrides={"lens": np.float32(0.0)},
          error_re="lens > 0.0",
      ),
      dict(
          testcase_name="nonfinite_v_rest",
          overrides={
              "v_rest": np.array(
                  [[np.nan, 0.0, 0.85], [0.25, 0.0, 0.85], [0.0, 0.0, 1.35]],
                  dtype=np.float32,
              )
          },
          error_re="finite values",
      ),
  )
  def test_load_bundle_security_and_schema_validation(
      self, overrides: dict[str, Any], error_re: str
  ) -> None:
    bad_dir = pathlib.Path(self.create_tempdir().full_path)
    _write_synthetic_avatar_bundle(bad_dir, overrides=overrides)
    with self.assertRaisesRegex(ValueError, error_re):
      openxr_avatar.load_openxr_avatar_bundle(bad_dir)

  def test_load_bundle_rejects_escaping_symlink(self) -> None:
    outside_dir = pathlib.Path(self.create_tempdir().full_path)
    outside_tex = outside_dir / "secret.png"
    cv2.imwrite(str(outside_tex), np.zeros((4, 4, 3), dtype=np.uint8))

    sym_dir = pathlib.Path(self.create_tempdir().full_path)
    _write_synthetic_avatar_bundle(
        sym_dir, overrides={"mat_albedo_files": np.array(["escape.png"])}
    )
    os.symlink(outside_tex, sym_dir / "escape.png")
    with self.assertRaisesRegex(ValueError, "escapes bundle directory"):
      openxr_avatar.load_openxr_avatar_bundle(sym_dir)

  def test_routing_keys_metadata_and_string_coercion(self) -> None:
    visualizer = openxr_avatar.OpenXRAvatarVisualizer(
        bundle=self.bundle,
        expression_key=cast(Any, "parameters.gnm.expression"),
        rotations_key=cast(Any, "parameters.gnm.rotations"),
        mask_key=cast(Any, "collection.mask"),
    )
    required_paths = {key.path for key in visualizer.required_read_keys}
    all_paths = {key.path for key in visualizer.read_keys}
    self.assertIn("parameters.gnm.expression", required_paths)
    self.assertIn("parameters.gnm.rotations", required_paths)
    self.assertNotIn("collection.mask", required_paths)
    self.assertIn("collection.mask", all_paths)

  def test_nonzero_rotations_and_masked_leading_frames(self) -> None:
    rotations = np.zeros((3, 4, 3), dtype=np.float32)
    # Invalid frame 0 has a bogus pose; valid frames 1..2 start at 0.2 rad.
    rotations[0, 1] = [0.0, 1.0, 0.0]
    rotations[1, 1] = [0.0, 0.2, 0.0]
    rotations[2, 1] = [0.0, 0.5, 0.0]
    rotations[1, 2] = [0.1, 0.0, 0.0]
    rotations[2, 2] = [0.2, 0.1, 0.0]
    valid_mask = np.array([False, True, True], dtype=bool)
    head_mats, left_mats, right_mats = (
        openxr_avatar.compute_relative_head_and_eye_rotations(
            rotations, stabilization_frames=1, valid_mask=valid_mask
        )
    )
    # Anchored at frame 1 (first valid frame), so frame 1 matrices are identity.
    np.testing.assert_allclose(
        head_mats[1], np.eye(3, dtype=np.float32), atol=1e-5
    )
    np.testing.assert_allclose(
        left_mats[1], np.eye(3, dtype=np.float32), atol=1e-5
    )
    np.testing.assert_allclose(
        right_mats[1], np.eye(3, dtype=np.float32), atol=1e-5
    )
    # Relative head rotation is +0.3 rad around Y in OpenCV, which maps to
    # -0.3 rad around Y after conjugating by diag(1, -1, -1).
    expected_head_cv = (
        transform.Rotation.from_rotvec([0.0, -0.3, 0.0])
        .as_matrix()
        .astype(np.float32)
    )
    np.testing.assert_allclose(head_mats[2], expected_head_cv, atol=1e-5)
    # With an explicit Y-up identity basis, +0.3 rad around Y is preserved.
    head_mats_yup, _, _ = openxr_avatar.compute_relative_head_and_eye_rotations(
        rotations,
        stabilization_frames=1,
        valid_mask=valid_mask,
        world_to_yup=np.eye(3, dtype=np.float32),
    )
    expected_head_yup = (
        transform.Rotation.from_rotvec([0.0, 0.3, 0.0])
        .as_matrix()
        .astype(np.float32)
    )
    np.testing.assert_allclose(head_mats_yup[2], expected_head_yup, atol=1e-5)
    # Left eye delta is [0.1, 0.1, 0.0]; binocular coupling gives 0.8 / 0.2.
    expected_left = (
        transform.Rotation.from_rotvec([0.08, 0.08, 0.0])
        .as_matrix()
        .astype(np.float32)
    )
    expected_right = (
        transform.Rotation.from_rotvec([0.02, 0.02, 0.0])
        .as_matrix()
        .astype(np.float32)
    )
    np.testing.assert_allclose(left_mats[2], expected_left, atol=1e-5)
    np.testing.assert_allclose(right_mats[2], expected_right, atol=1e-5)

    # Verify eye bone skinning weights (bones 3 and 4) deform eye vertices.
    eye_weights = np.zeros((3, 5), dtype=np.float32)
    eye_weights[0, 2] = 1.0  # head bone
    eye_weights[1, 3] = 1.0  # left eye bone
    eye_weights[2, 4] = 1.0  # right eye bone
    eye_dir = pathlib.Path(self.create_tempdir().full_path)
    _write_synthetic_avatar_bundle(eye_dir, overrides={"w_active": eye_weights})
    eye_bundle = openxr_avatar.load_openxr_avatar_bundle(eye_dir)
    identity = np.eye(3, dtype=np.float32)
    deformed_eyes = openxr_avatar.deform_avatar_vertices(
        eye_bundle,
        openxr_weights=np.zeros((4,), dtype=np.float32),
        head_rotation_yup=identity,
        left_eye_rotation_yup=left_mats[2],
        right_eye_rotation_yup=right_mats[2],
    )
    # Vertex 0 (head bone) stays fixed; vertices 1 & 2 (left/right eye) move.
    np.testing.assert_allclose(
        deformed_eyes[0], eye_bundle.rest_vertices[0], atol=1e-6
    )
    self.assertFalse(
        np.allclose(deformed_eyes[1], eye_bundle.rest_vertices[1])
    )
    self.assertFalse(
        np.allclose(deformed_eyes[2], eye_bundle.rest_vertices[2])
    )
    deformed_head = openxr_avatar.deform_avatar_vertices(
        self.bundle,
        openxr_weights=np.zeros((4,), dtype=np.float32),
        head_rotation_yup=head_mats[2],
        left_eye_rotation_yup=left_mats[2],
        right_eye_rotation_yup=right_mats[2],
    )
    self.assertFalse(np.allclose(deformed_head, self.bundle.rest_vertices))

  def test_texture_resize_16bit_rgba_and_normal_map_bsdf(self) -> None:
    tex_dir = pathlib.Path(self.create_tempdir().full_path)
    _write_synthetic_avatar_bundle(
        tex_dir,
        albedo_shape=(16, 16, 4),
        albedo_dtype=np.uint16,
        write_normal=True,
    )
    bundle = openxr_avatar.load_openxr_avatar_bundle(tex_dir)
    scratch_dir = pathlib.Path(self.create_tempdir().full_path)
    bsdf_dict = openxr_avatar._build_material_bsdf_dict(
        bundle.materials[0],
        material_index=0,
        scratch_directory=scratch_dir,
        max_texture_dim=8,
    )
    self.assertEqual(bsdf_dict["type"], "normalmap")
    albedo_out = cv2.imread(
        bsdf_dict["bsdf"]["base_color"]["filename"], cv2.IMREAD_UNCHANGED
    )
    self.assertIsNotNone(albedo_out)
    self.assertEqual(albedo_out.shape, (8, 8, 4))
    # 16-bit full-white tinted by (0.8, 0.5, 0.4) should NOT clip to all 255.
    self.assertLess(int(albedo_out[0, 0, 0]), 250)
    self.assertEqual(int(albedo_out[0, 0, 3]), 255)

  def test_apply_eyelid_wink_calibration_boosts_squint(self) -> None:
    weights = np.array([[0.10, 0.0, 0.45, 0.60]], dtype=np.float32)
    for names in (
        ("EyesClosedL", "LidTightenerL", "EyesClosedR", "LidTightenerR"),
        (
            "eyes_closed_l",
            "lid_tightener_l",
            "eyes_closed_r",
            "lid_tightener_r",
        ),
    ):
      calibrated = openxr_avatar.apply_eyelid_wink_calibration(weights, names)
      self.assertAlmostEqual(float(calibrated[0, 0]), 0.10, places=5)
      self.assertAlmostEqual(float(calibrated[0, 2]), 1.0, places=5)

  def test_align_openxr_weights_reorders_subsets_and_validates(self) -> None:
    raw = np.array([[0.1, 0.2, 0.3]], dtype=np.float32)
    aligned = openxr_avatar.align_openxr_weights(
        raw,
        target_names=("eyes_closed_r", "MissingAxis", "EyesClosedL"),
        source_names=("EyesClosedL", "JawDrop", "EyesClosedR"),
    )
    np.testing.assert_allclose(
        aligned, np.array([[0.3, 0.0, 0.1]], dtype=np.float32), atol=1e-6
    )
    with self.assertRaisesRegex(ValueError, "does not match"):
      openxr_avatar.align_openxr_weights(
          raw, target_names=("EyesClosedL", "EyesClosedR")
      )

  def test_deform_avatar_vertices_identity_and_blendshape(self) -> None:
    identity = np.eye(3, dtype=np.float32)
    deformed = openxr_avatar.deform_avatar_vertices(
        self.bundle,
        openxr_weights=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        head_rotation_yup=identity,
        left_eye_rotation_yup=identity,
        right_eye_rotation_yup=identity,
    )
    expected = self.bundle.rest_vertices + self.bundle.shape_deltas[0]
    np.testing.assert_allclose(deformed, expected, atol=1e-6)

  def test_visualize_renders_avatar_and_respects_mask(self) -> None:
    collection = collection_module.Collection(
        image=jnp.zeros((1, 2, 1, 48, 48, 3), dtype=jnp.uint8),
        mask=jnp.array([[[True], [False]]]),
    )
    gnm_parameters = parameter_module.GNMParameters.create(
        identity=parameter_container.Parameter.create(
            jnp.zeros((1, 1, 1, 2), dtype=jnp.float32),
            sharing=parameter_container.ParameterSharing.GLOBAL,
            semantic_rank=1,
        ),
        expression=parameter_container.Parameter.create(
            jnp.zeros((1, 2, 1, 8), dtype=jnp.float32),
            sharing=parameter_container.ParameterSharing.PER_FRAME,
            semantic_rank=1,
        ),
        rotations=parameter_container.Parameter.create(
            jnp.zeros((1, 2, 1, 4, 3), dtype=jnp.float32),
            sharing=parameter_container.ParameterSharing.PER_FRAME,
            semantic_rank=2,
        ),
        translation=parameter_container.Parameter.create(
            jnp.zeros((1, 2, 1, 3), dtype=jnp.float32),
            sharing=parameter_container.ParameterSharing.PER_FRAME,
            semantic_rank=1,
        ),
    )
    parameters = parameter_module.FittingParameters(gnm=gnm_parameters)

    mock_converter = mock.create_autospec(
        openxr_conversion.OpenXRConversion, instance=True
    )
    mock_converter.pca_to_openxr.return_value = np.zeros(
        (2, 4), dtype=np.float32
    )
    mock_converter.output_expression_names = None

    with mock.patch.object(
        openxr_conversion.OpenXRConversion,
        "from_remote",
        autospec=True,
        return_value=mock_converter,
    ):
      visualizer = openxr_avatar.OpenXRAvatarVisualizer(
          bundle=self.bundle,
          image_size=(48, 48),
          spp=2,
          denoise_strength=0.0,
          background_color=(240, 242, 245),
          device=gnm_mesh.RenderDevice.CPU,
      )
      rendered = visualizer.visualize(collection, parameters)

    self.assertEqual(rendered.shape, (1, 2, 1, 48, 48, 3))
    self.assertEqual(rendered.dtype, np.uint8)
    self.assertTrue(np.any(rendered[0, 0, 0] != np.array([240, 242, 245])))
    expected_masked = np.broadcast_to(
        np.array([240, 242, 245], dtype=np.uint8), (48, 48, 3)
    )
    np.testing.assert_array_equal(rendered[0, 1, 0], expected_masked)

  def test_visualize_slices_longer_per_frame_parameters(self) -> None:
    # Collection has 1 frame while PER_FRAME parameters have 3 frames.
    collection = collection_module.Collection(
        image=jnp.zeros((1, 1, 1, 32, 32, 3), dtype=jnp.uint8),
        mask=jnp.array([[[True]]]),
    )
    gnm_parameters = parameter_module.GNMParameters.create(
        identity=parameter_container.Parameter.create(
            jnp.zeros((1, 1, 1, 2), dtype=jnp.float32),
            sharing=parameter_container.ParameterSharing.GLOBAL,
            semantic_rank=1,
        ),
        expression=parameter_container.Parameter.create(
            jnp.zeros((1, 3, 1, 8), dtype=jnp.float32),
            sharing=parameter_container.ParameterSharing.PER_FRAME,
            semantic_rank=1,
        ),
        rotations=parameter_container.Parameter.create(
            jnp.zeros((1, 3, 1, 4, 3), dtype=jnp.float32),
            sharing=parameter_container.ParameterSharing.PER_FRAME,
            semantic_rank=2,
        ),
        translation=parameter_container.Parameter.create(
            jnp.zeros((1, 3, 1, 3), dtype=jnp.float32),
            sharing=parameter_container.ParameterSharing.PER_FRAME,
            semantic_rank=1,
        ),
    )
    parameters = parameter_module.FittingParameters(gnm=gnm_parameters)
    mock_converter = mock.create_autospec(
        openxr_conversion.OpenXRConversion, instance=True
    )
    mock_converter.pca_to_openxr.return_value = np.zeros(
        (1, 4), dtype=np.float32
    )
    mock_converter.output_expression_names = None
    with mock.patch.object(
        openxr_conversion.OpenXRConversion,
        "from_remote",
        autospec=True,
        return_value=mock_converter,
    ):
      visualizer = openxr_avatar.OpenXRAvatarVisualizer(
          bundle=self.bundle,
          image_size=(32, 32),
          spp=2,
          denoise_strength=0.0,
          device=gnm_mesh.RenderDevice.CPU,
      )
      rendered = visualizer.visualize(collection, parameters)
    self.assertEqual(rendered.shape, (1, 1, 1, 32, 32, 3))

  def test_bundle_and_submesh_are_hashable_for_jax_pytree(self) -> None:
    bundle_dir = _write_synthetic_avatar_bundle(
        pathlib.Path(self.create_tempdir().full_path)
    )
    bundle_a = openxr_avatar.load_openxr_avatar_bundle(bundle_dir)
    bundle_b = openxr_avatar.load_openxr_avatar_bundle(bundle_dir)
    self.assertIsInstance(hash(bundle_a), int)
    self.assertEqual(bundle_a, bundle_a)
    self.assertNotEqual(bundle_a, bundle_b)
    self.assertIsInstance(hash(bundle_a.submeshes[0]), int)

  def test_deform_avatar_vertices_preserves_extra_bones_beyond_five(
      self,
  ) -> None:
    bundle_dir = _write_synthetic_avatar_bundle(
        pathlib.Path(self.create_tempdir().full_path)
    )
    base = openxr_avatar.load_openxr_avatar_bundle(bundle_dir)
    num_verts = base.rest_vertices.shape[0]
    bone_pivots = np.zeros((6, 3), dtype=np.float32)
    bone_parents = np.array([-1, 0, 1, 2, 2, 2], dtype=np.int32)
    active_weights = np.zeros((num_verts, 6), dtype=np.float32)
    active_weights[:, 5] = 1.0
    rest_weights = np.zeros((num_verts, 1), dtype=np.float32)
    bundle = dataclasses.replace(
        base,
        bone_pivots=bone_pivots,
        bone_parents=bone_parents,
        active_weights=active_weights,
        rest_weights=rest_weights,
    )
    deformed = openxr_avatar.deform_avatar_vertices(
        bundle,
        openxr_weights=np.zeros(len(bundle.openxr_names), dtype=np.float32),
        head_rotation_yup=np.eye(3, dtype=np.float32),
        left_eye_rotation_yup=np.eye(3, dtype=np.float32),
        right_eye_rotation_yup=np.eye(3, dtype=np.float32),
    )
    np.testing.assert_allclose(deformed, bundle.rest_vertices, atol=1e-6)

  def test_resolve_contained_file_rejects_dangling_escape_symlink(self) -> None:
    tmp_root = pathlib.Path(self.create_tempdir().full_path).resolve()
    bundle_dir = tmp_root / "bundle"
    bundle_dir.mkdir()
    dangling_link = bundle_dir / "escape.png"
    dangling_link.symlink_to(tmp_root / "does_not_exist_outside.png")
    with self.assertRaisesRegex(ValueError, "escapes bundle directory"):
      openxr_avatar._resolve_contained_file(
          bundle_dir, "escape.png", label="texture"
      )

  def test_export_and_load_openxr_avatar_glb_roundtrip(self) -> None:
    glb_path = self.bundle_dir / "avatar_roundtrip.glb"
    written_path = openxr_avatar.export_openxr_avatar_glb(self.bundle, glb_path)
    self.assertTrue(written_path.is_file())

    loaded_glb = openxr_avatar.load_openxr_avatar_bundle(glb_path)
    np.testing.assert_allclose(
        loaded_glb.rest_vertices, self.bundle.rest_vertices, atol=1e-5
    )
    np.testing.assert_allclose(
        loaded_glb.bone_pivots, self.bundle.bone_pivots, atol=1e-5
    )
    np.testing.assert_allclose(
        loaded_glb.active_weights, self.bundle.active_weights, atol=1e-5
    )
    np.testing.assert_allclose(
        loaded_glb.rest_weights, self.bundle.rest_weights, atol=1e-5
    )
    self.assertAlmostEqual(loaded_glb.target_z, self.bundle.target_z, places=5)
    self.assertAlmostEqual(loaded_glb.z_max, self.bundle.z_max, places=5)
    self.assertAlmostEqual(
        loaded_glb.focal_length_mm, self.bundle.focal_length_mm, places=5
    )
    self.assertLen(loaded_glb.materials, 1)
    self.assertLen(loaded_glb.submeshes, 1)
    self.assertIsNotNone(loaded_glb.materials[0].albedo_bytes)

    eyes_closed_idx = loaded_glb.openxr_names.index("EyesClosedL")
    np.testing.assert_allclose(
        loaded_glb.shape_deltas[eyes_closed_idx],
        self.bundle.shape_deltas[0],
        atol=1e-5,
    )

    weights = np.zeros(len(loaded_glb.openxr_names), dtype=np.float32)
    weights[eyes_closed_idx] = 0.75
    identity = np.eye(3, dtype=np.float32)
    deformed_glb = openxr_avatar.deform_avatar_vertices(
        loaded_glb,
        openxr_weights=weights,
        head_rotation_yup=identity,
        left_eye_rotation_yup=identity,
        right_eye_rotation_yup=identity,
    )
    deformed_npz = openxr_avatar.deform_avatar_vertices(
        self.bundle,
        openxr_weights=np.array([0.75, 0.0, 0.0, 0.0], dtype=np.float32),
        head_rotation_yup=identity,
        left_eye_rotation_yup=identity,
        right_eye_rotation_yup=identity,
    )
    np.testing.assert_allclose(deformed_glb, deformed_npz, atol=1e-5)

    collection = collection_module.Collection(
        image=jnp.zeros((1, 1, 1, 48, 48, 3), dtype=np.uint8),
        mask=jnp.array([[[True]]]),
    )
    gnm_parameters = parameter_module.GNMParameters.create(
        identity=parameter_container.Parameter.create(
            jnp.zeros((1, 1, 1, 2), dtype=np.float32),
            sharing=parameter_container.ParameterSharing.GLOBAL,
            semantic_rank=1,
        ),
        expression=parameter_container.Parameter.create(
            jnp.zeros((1, 1, 1, 8), dtype=np.float32),
            sharing=parameter_container.ParameterSharing.PER_FRAME,
            semantic_rank=1,
        ),
        rotations=parameter_container.Parameter.create(
            jnp.zeros((1, 1, 1, 4, 3), dtype=np.float32),
            sharing=parameter_container.ParameterSharing.PER_FRAME,
            semantic_rank=2,
        ),
        translation=parameter_container.Parameter.create(
            jnp.zeros((1, 1, 1, 3), dtype=np.float32),
            sharing=parameter_container.ParameterSharing.PER_FRAME,
            semantic_rank=1,
        ),
    )
    mock_converter = mock.create_autospec(
        openxr_conversion.OpenXRConversion, instance=True
    )
    mock_converter.pca_to_openxr.return_value = weights[None, :]
    mock_converter.output_expression_names = None
    with mock.patch.object(
        openxr_conversion.OpenXRConversion,
        "from_remote",
        autospec=True,
        return_value=mock_converter,
    ):
      visualizer = openxr_avatar.OpenXRAvatarVisualizer(
          bundle=loaded_glb,
          image_size=(48, 48),
          spp=2,
          denoise_strength=0.0,
          background_color=(240, 242, 245),
          device=gnm_mesh.RenderDevice.CPU,
      )
      rendered = visualizer.visualize(
          collection, parameter_module.FittingParameters(gnm=gnm_parameters)
      )
    self.assertTrue(np.any(rendered[0, 0, 0] != np.array([240, 242, 245])))

  def test_load_third_party_glb_openxr_snake_case_sparse_and_multi_mesh(
      self,
  ) -> None:
    # Build a synthetic multi-mesh GLB directly via pygltflib with:
    # - 2x uniform parent scale on root + head/eye/hips joints (Y-up meters)
    # - sparse OpenXR morph target accessors mixing SNAKE_CASE (`EYES_CLOSED_L`,
    #   `JAW_DROP`) and CamelCase (`LipPuckerL`)
    # - 2 primitives sharing 2 materials + embedded PNG texture
    ok, png_buf = cv2.imencode(".png", np.full((8, 8, 3), 200, dtype=np.uint8))
    self.assertTrue(ok)
    png_bytes = bytes(png_buf)

    bin_chunks: list[bytes] = []
    views: list[gltflib.BufferView] = []
    accessors: list[gltflib.Accessor] = []

    def add_bytes(payload: bytes, target: int | None = None) -> int:
      offset = sum(len(c) for c in bin_chunks)
      pad = (-len(payload)) % 4
      bin_chunks.append(payload + b"\x00" * pad)
      views.append(
          gltflib.BufferView(
              buffer=0,
              byteOffset=offset,
              byteLength=len(payload),
              target=target,
          )
      )
      return len(views) - 1

    def add_acc(
        arr: np.ndarray,
        comp: int,
        acc_type: str,
        *,
        normalized: bool = False,
        target: int | None = None,
    ) -> int:
      c = np.ascontiguousarray(arr)
      v_idx = add_bytes(c.tobytes(), target=target)
      accessors.append(
          gltflib.Accessor(
              bufferView=v_idx,
              componentType=comp,
              count=len(c),
              type=acc_type,
              normalized=normalized,
          )
      )
      return len(accessors) - 1

    # Raw local positions in glTF Y-up meters (3 verts for face, 3 for body).
    face_pos = np.array(
        [[-0.2, 1.3, 0.0], [0.2, 1.3, 0.0], [0.0, 1.65, 0.05]], dtype=np.float32
    )
    body_pos = np.array(
        [[-0.3, 0.8, 0.0], [0.3, 0.8, 0.0], [0.0, 1.15, 0.0]], dtype=np.float32
    )
    uvs = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]], dtype=np.float32)
    tris = np.array([0, 1, 2], dtype=np.uint16)

    # Skin joints: 0=M_Hips (torso -> rest_weights), 1=M_Head, 2=L_Eye, 3=R_Eye
    # Root scale = 0.01 (cm skeleton), IBM cancels 0.01 * translation so rest
    # skin matrix == Identity!
    face_j = np.array([[1, 0, 0, 0]] * 3, dtype=np.uint8)
    face_w = np.array([[255, 0, 0, 0]] * 3, dtype=np.uint8)
    body_j = np.array([[0, 0, 0, 0]] * 3, dtype=np.uint8)
    body_w = np.array([[255, 0, 0, 0]] * 3, dtype=np.uint8)

    ibms = np.zeros((4, 4, 4), dtype=np.float32)
    joint_world_pos = [
        np.array([0.0, 0.9, 0.0], dtype=np.float32),
        np.array([0.0, 1.4, 0.0], dtype=np.float32),
        np.array([-0.03, 1.48, 0.04], dtype=np.float32),
        np.array([0.03, 1.48, 0.04], dtype=np.float32),
    ]
    for ji, p in enumerate(joint_world_pos):
      # World = S(0.01) @ T(p*100) => world @ IBM == I => IBM = inv(world).
      w_mat = np.eye(4, dtype=np.float32)
      w_mat[:3, :3] *= 0.01
      w_mat[:3, 3] = p
      ibms[ji] = np.linalg.inv(w_mat)

    acc_face_pos = add_acc(
        face_pos, gltflib.FLOAT, gltflib.VEC3, target=gltflib.ARRAY_BUFFER
    )
    acc_body_pos = add_acc(
        body_pos, gltflib.FLOAT, gltflib.VEC3, target=gltflib.ARRAY_BUFFER
    )
    acc_uv = add_acc(
        uvs, gltflib.FLOAT, gltflib.VEC2, target=gltflib.ARRAY_BUFFER
    )
    acc_tris = add_acc(
        tris,
        gltflib.UNSIGNED_SHORT,
        gltflib.SCALAR,
        target=gltflib.ELEMENT_ARRAY_BUFFER,
    )
    acc_face_j = add_acc(
        face_j, gltflib.UNSIGNED_BYTE, gltflib.VEC4, target=gltflib.ARRAY_BUFFER
    )
    acc_face_w = add_acc(
        face_w,
        gltflib.UNSIGNED_BYTE,
        gltflib.VEC4,
        normalized=True,
        target=gltflib.ARRAY_BUFFER,
    )
    acc_body_j = add_acc(
        body_j, gltflib.UNSIGNED_BYTE, gltflib.VEC4, target=gltflib.ARRAY_BUFFER
    )
    acc_body_w = add_acc(
        body_w,
        gltflib.UNSIGNED_BYTE,
        gltflib.VEC4,
        normalized=True,
        target=gltflib.ARRAY_BUFFER,
    )
    acc_ibm = add_acc(
        np.ascontiguousarray(ibms.transpose(0, 2, 1)),
        gltflib.FLOAT,
        gltflib.MAT4,
    )

    # Sparse OpenXR morph targets on face: EYES_CLOSED_L (vertex 2 +0.04 Y),
    # JAW_DROP (vertex 0 -0.02 Y), LipPuckerL (vertex 1 +0.03 Z).
    sp_idx_0 = add_bytes(np.array([2], dtype=np.uint16).tobytes())
    sp_val_0 = add_bytes(
        np.array([[0.0, 0.04, 0.0]], dtype=np.float32).tobytes()
    )
    acc_blink = len(accessors)
    accessors.append(
        gltflib.Accessor(
            componentType=gltflib.FLOAT,
            count=3,
            type=gltflib.VEC3,
            sparse=gltflib.Sparse(
                count=1,
                indices=gltflib.AccessorSparseIndices(
                    bufferView=sp_idx_0, componentType=gltflib.UNSIGNED_SHORT
                ),
                values=gltflib.AccessorSparseValues(bufferView=sp_val_0),
            ),
        )
    )
    acc_jaw = add_acc(
        np.array(
            [[-0.0, -0.02, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            dtype=np.float32,
        ),
        gltflib.FLOAT,
        gltflib.VEC3,
    )
    acc_pucker = add_acc(
        np.array(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.03], [0.0, 0.0, 0.0]],
            dtype=np.float32,
        ),
        gltflib.FLOAT,
        gltflib.VEC3,
    )

    img_view = add_bytes(png_bytes)
    nodes = [
        gltflib.Node(name="M_Hips", translation=[0.0, 90.0, 0.0], children=[1]),
        gltflib.Node(
            name="M_Head", translation=[0.0, 50.0, 0.0], children=[2, 3]
        ),
        gltflib.Node(name="L_Eye", translation=[-3.0, 8.0, 4.0]),
        gltflib.Node(name="R_Eye", translation=[3.0, 8.0, 4.0]),
        gltflib.Node(name="body_geo", mesh=0, skin=0),
        gltflib.Node(name="face_geo", mesh=1, skin=0),
        gltflib.Node(
            name="root",
            scale=[0.01, 0.01, 0.01],
            children=[0, 4, 5],
        ),
    ]
    gltf = gltflib.GLTF2(
        asset=gltflib.Asset(version="2.0"),
        scenes=[gltflib.Scene(nodes=[6])],
        scene=0,
        nodes=nodes,
        skins=[gltflib.Skin(joints=[0, 1, 2, 3], inverseBindMatrices=acc_ibm)],
        meshes=[
            gltflib.Mesh(
                name="body",
                primitives=[
                    gltflib.Primitive(
                        attributes=gltflib.Attributes(
                            POSITION=acc_body_pos,
                            TEXCOORD_0=acc_uv,
                            JOINTS_0=acc_body_j,
                            WEIGHTS_0=acc_body_w,
                        ),
                        indices=acc_tris,
                        material=0,
                    )
                ],
            ),
            gltflib.Mesh(
                name="face",
                primitives=[
                    gltflib.Primitive(
                        attributes=gltflib.Attributes(
                            POSITION=acc_face_pos,
                            TEXCOORD_0=acc_uv,
                            JOINTS_0=acc_face_j,
                            WEIGHTS_0=acc_face_w,
                        ),
                        indices=acc_tris,
                        material=1,
                        targets=[
                            gltflib.Attributes(POSITION=acc_blink),
                            gltflib.Attributes(POSITION=acc_jaw),
                            gltflib.Attributes(POSITION=acc_pucker),
                        ],
                    )
                ],
                extras={
                    "targetNames": ["EYES_CLOSED_L", "JAW_DROP", "LipPuckerL"]
                },
            ),
        ],
        materials=[
            gltflib.Material(
                pbrMetallicRoughness=gltflib.PbrMetallicRoughness(
                    baseColorFactor=[0.5, 0.6, 0.7, 1.0],
                    roughnessFactor=0.4,
                    baseColorTexture=gltflib.TextureInfo(index=0),
                )
            ),
            gltflib.Material(
                pbrMetallicRoughness=gltflib.PbrMetallicRoughness(
                    baseColorFactor=[0.9, 0.7, 0.6, 1.0],
                    roughnessFactor=0.35,
                )
            ),
        ],
        textures=[gltflib.Texture(source=0)],
        images=[gltflib.Image(bufferView=img_view, mimeType="image/png")],
        accessors=accessors,
        bufferViews=views,
        buffers=[gltflib.Buffer(byteLength=sum(len(c) for c in bin_chunks))],
    )
    gltf.set_binary_blob(b"".join(bin_chunks))
    glb_file = self.bundle_dir / "third_party_avatar.glb"
    glb_file.write_bytes(b"".join(gltf.save_to_bytes()))

    bundle = openxr_avatar.load_openxr_avatar_glb(glb_file)
    self.assertLen(bundle.materials, 2)
    self.assertLen(bundle.submeshes, 2)
    self.assertEqual(bundle.rest_vertices.shape, (6, 3))
    # Head weights on face_geo (indices 3..5), M_Hips torso weights on body_geo.
    np.testing.assert_allclose(bundle.active_weights[3:, 2], 1.0, atol=1e-5)
    np.testing.assert_allclose(bundle.rest_weights[:3, 0], 1.0, atol=1e-5)
    # Eye pivots in Mitsuba Z-up meters: y=-z_gltf=-0.04, z=y_gltf=1.48.
    np.testing.assert_allclose(
        bundle.bone_pivots[3], [-0.03, -0.04, 1.48], atol=1e-4
    )
    # Canonical OpenXR alignment from SNAKE_CASE + CamelCase morphs:
    # face_geo sits at vertices 3..5 in material-ordered submesh 1.
    blink_idx = bundle.openxr_names.index("EyesClosedL")
    jaw_idx = bundle.openxr_names.index("JawDrop")
    pucker_l_idx = bundle.openxr_names.index("LipPuckerL")
    np.testing.assert_allclose(
        bundle.shape_deltas[blink_idx, 5], [0.0, 0.0, 0.04], atol=1e-5
    )
    np.testing.assert_allclose(
        bundle.shape_deltas[jaw_idx, 3], [0.0, 0.0, -0.02], atol=1e-5
    )
    # glTF +Z morph (+0.03) maps to world -Y (-0.03).
    np.testing.assert_allclose(
        bundle.shape_deltas[pucker_l_idx, 4], [0.0, -0.03, 0.0], atol=1e-5
    )

  def test_export_glb_arbitrary_bone_count_and_validation_guards(self) -> None:
    # 6-bone bundle should export and round-trip without node-index cycle.
    six_bone_dir = pathlib.Path(self.create_tempdir().full_path)
    _write_synthetic_avatar_bundle(
        six_bone_dir,
        overrides={
            "bone_pivots": (
                np.broadcast_to(
                    np.array([0.0, 0.0, 0.85], dtype=np.float32), (6, 3)
                ).copy()
            ),
            "bone_parents": np.array([-1, 0, 1, 2, 2, 2], dtype=np.int32),
            "w_active": np.array(
                [
                    [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.5, 0.0, 0.0, 0.5],
                    [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                ],
                dtype=np.float32,
            ),
        },
    )
    six_bundle = openxr_avatar.load_openxr_avatar_bundle(six_bone_dir)
    out_glb = six_bone_dir / "six_bones.glb"
    openxr_avatar.export_openxr_avatar_glb(six_bundle, out_glb)
    reloaded = openxr_avatar.load_openxr_avatar_glb(out_glb)
    self.assertEqual(reloaded.rest_vertices.shape, (3, 3))
    with self.assertRaisesRegex(ValueError, "focal_length_mm"):
      openxr_avatar.load_openxr_avatar_glb(out_glb, focal_length_mm=0.0)

    # Facial rig joints must not collide with eyeball/head slots.
    self.assertIsNone(openxr_avatar._match_joint_slot("LeftEyelid"))
    self.assertIsNone(openxr_avatar._match_joint_slot("l_eyelid"))
    self.assertIsNone(openxr_avatar._match_joint_slot("Forehead"))
    self.assertIsNotNone(openxr_avatar._match_joint_slot("l_eye"))
    self.assertIsNotNone(openxr_avatar._match_joint_slot("M_Head"))

    # Triangle index bounds reject out-of-bounds and uint32 sign-wrap values.
    with self.assertRaisesRegex(ValueError, "out of bounds"):
      openxr_avatar._triangulate_primitive_indices(
          np.array([0, 1, 3], dtype=np.uint16), vertex_count=3, mode=None
      )
    with self.assertRaisesRegex(ValueError, "out of bounds"):
      openxr_avatar._triangulate_primitive_indices(
          np.array([0, 1, 2**31], dtype=np.uint32), vertex_count=3, mode=None
      )

    # Sparse accessor validation rejects non-unsigned indices and bad bounds.
    bad_sparse_gltf = gltflib.GLTF2(
        accessors=[
            gltflib.Accessor(
                componentType=gltflib.FLOAT,
                count=3,
                type=gltflib.VEC3,
                sparse=gltflib.Sparse(
                    count=1,
                    indices=gltflib.AccessorSparseIndices(
                        bufferView=0, componentType=gltflib.FLOAT
                    ),
                    values=gltflib.AccessorSparseValues(bufferView=0),
                ),
            )
        ],
        bufferViews=[gltflib.BufferView(buffer=0, byteLength=16)],
        buffers=[gltflib.Buffer(byteLength=16)],
    )
    bad_sparse_gltf.set_binary_blob(b"\x00" * 16)
    with self.assertRaisesRegex(ValueError, "sparse index componentType"):
      openxr_avatar._read_gltf_accessor(bad_sparse_gltf, 0, {}, None)

  def test_load_glb_missing_and_unsafe_uri_raise(self) -> None:
    with self.assertRaises(FileNotFoundError):
      openxr_avatar.load_openxr_avatar_glb(self.bundle_dir / "missing.glb")
    base = openxr_avatar.epath.Path(self.bundle_dir)
    for bad_uri in (
        "../escape.bin",
        r"..\escape.bin",
        "%5c..%5cescape.bin",
        "C:/secret.bin",
        "C:secret.bin",
        "file:///etc/passwd",
        "gs://bucket/blob.bin",
    ):
      with self.assertRaisesRegex(ValueError, "outside asset root"):
        openxr_avatar._resolve_safe_relative_path(base, bad_uri)

    # Shared bufferView with nonzero accessor byteOffset succeeds; oversized
    # count past bufferView length fails.
    packed = np.arange(6, dtype=np.float32).tobytes()
    second_vec = openxr_avatar._extract_buffer_view_elements(
        packed,
        view_offset=0,
        view_length=len(packed),
        accessor_offset=12,
        byte_stride=None,
        count=1,
        dtype=np.dtype("<f4"),
        width=3,
    )
    np.testing.assert_allclose(second_vec, [[3.0, 4.0, 5.0]])
    with self.assertRaisesRegex(ValueError, "exceeds bufferView bounds"):
      openxr_avatar._extract_buffer_view_elements(
          packed,
          view_offset=0,
          view_length=12,
          accessor_offset=0,
          byte_stride=None,
          count=2,
          dtype=np.dtype("<f4"),
          width=3,
      )

  def test_compute_rotations_absolute_preserves_frame0_tilt(self) -> None:
    # Neutral GNM head in OpenCV world is 180 deg around X; add a 15 deg roll.
    neutral_cv = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
    roll = transform.Rotation.from_euler("z", 15.0, degrees=True).as_matrix()
    neck_rotvec = transform.Rotation.from_matrix(roll @ neutral_cv).as_rotvec()
    gnm_rots = np.zeros((2, 4, 3), dtype=np.float32)
    gnm_rots[:, 0, :] = neck_rotvec

    rel_head, _, _ = openxr_avatar.compute_relative_head_and_eye_rotations(
        gnm_rots, absolute_head_rotation=False
    )
    abs_head, _, _ = openxr_avatar.compute_relative_head_and_eye_rotations(
        gnm_rots, absolute_head_rotation=True
    )
    np.testing.assert_allclose(rel_head[0], np.eye(3), atol=1e-5)
    # Absolute mode preserves the 15-degree roll on frame 0 in Y-up space
    # (OpenCV +Z roll maps to -Z roll after diag(1, -1, -1)).
    expected = transform.Rotation.from_euler(
        "z", -15.0, degrees=True
    ).as_matrix()
    np.testing.assert_allclose(abs_head[0], expected, atol=1e-5)

    # Custom world_to_yup is forwarded when already in Y-up coordinates.
    yup_head, _, _ = openxr_avatar.compute_relative_head_and_eye_rotations(
        gnm_rots,
        world_to_yup=np.eye(3, dtype=np.float32),
        absolute_head_rotation=True,
    )
    np.testing.assert_allclose(yup_head[0], roll @ neutral_cv, atol=1e-5)

  def test_visualizer_world_to_yup_normalized_hashable_and_validated(
      self,
  ) -> None:
    vis_a = openxr_avatar.OpenXRAvatarVisualizer(
        bundle=self.bundle,
        world_to_yup=np.eye(3, dtype=np.float32),
    )
    vis_b = openxr_avatar.OpenXRAvatarVisualizer(
        bundle=self.bundle,
        world_to_yup=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    )
    self.assertEqual(vis_a, vis_b)
    self.assertEqual(hash(vis_a), hash(vis_b))
    with self.assertRaisesRegex(ValueError, "finite \\(3, 3\\)"):
      openxr_avatar.OpenXRAvatarVisualizer(
          bundle=self.bundle,
          world_to_yup=np.eye(2, dtype=np.float32),
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="defaults_to_http_when_none",
          remote_source=None,
          expected_source=gnm_shape_specs.GNMRemoteSource.HTTP,
      ),
      dict(
          testcase_name="forwards_explicit_remote_source",
          remote_source=gnm_shape_specs.GNMRemoteSource.HUGGING_FACE,
          expected_source=gnm_shape_specs.GNMRemoteSource.HUGGING_FACE,
      ),
  )
  def test_visualizer_remote_source_forwarding_and_pytree_leaf(
      self,
      remote_source: gnm_shape_specs.GNMRemoteSource | None,
      expected_source: gnm_shape_specs.GNMRemoteSource,
  ) -> None:
    collection = collection_module.Collection(
        image=jnp.zeros((1, 1, 1, 32, 32, 3), dtype=jnp.uint8),
        mask=jnp.array([[[True]]]),
    )
    gnm_parameters = parameter_module.GNMParameters.create(
        identity=parameter_container.Parameter.create(
            jnp.zeros((1, 1, 1, 2), dtype=jnp.float32),
            sharing=parameter_container.ParameterSharing.GLOBAL,
            semantic_rank=1,
        ),
        expression=parameter_container.Parameter.create(
            jnp.zeros((1, 1, 1, 2), dtype=jnp.float32),
            sharing=parameter_container.ParameterSharing.PER_FRAME,
            semantic_rank=1,
        ),
        rotations=parameter_container.Parameter.create(
            jnp.zeros((1, 1, 1, 4, 3), dtype=jnp.float32),
            sharing=parameter_container.ParameterSharing.PER_FRAME,
            semantic_rank=2,
        ),
        translation=parameter_container.Parameter.create(
            jnp.zeros((1, 1, 1, 3), dtype=jnp.float32),
            sharing=parameter_container.ParameterSharing.PER_FRAME,
            semantic_rank=1,
        ),
    )
    parameters = parameter_module.FittingParameters(gnm=gnm_parameters)

    mock_converter = mock.create_autospec(
        openxr_conversion.OpenXRConversion, instance=True
    )
    mock_converter.pca_to_openxr.return_value = np.zeros(
        (1, 4), dtype=np.float32
    )
    mock_converter.output_expression_names = None

    with mock.patch.object(
        openxr_conversion.OpenXRConversion,
        "from_remote",
        autospec=True,
        return_value=mock_converter,
    ) as mock_from_remote:
      visualizer = openxr_avatar.OpenXRAvatarVisualizer(
          bundle=self.bundle,
          image_size=(32, 32),
          spp=2,
          denoise_strength=0.0,
          device=gnm_mesh.RenderDevice.CPU,
          remote_source=remote_source,
      )
      visualizer.visualize(collection, parameters)

    mock_from_remote.assert_called_once_with(
        gnm_specs.GNMMajorVersion.V4,
        source=expected_source,
        model_path=None,
    )
    self.assertEmpty(jax.tree_util.tree_leaves(visualizer))

  def test_openxr_expression_names_end_with_tongue_directions(self) -> None:
    self.assertLen(openxr_avatar._OPENXR_EXPRESSION_NAMES, 68)
    self.assertEqual(
        openxr_avatar._OPENXR_EXPRESSION_NAMES[64:68],
        ("TongueLeft", "TongueRight", "TongueUp", "TongueDown"),
    )

  def test_resolve_target_mapping_assigns_openxr_tongue_indices(self) -> None:
    resolved_names, target_mapping = openxr_avatar._resolve_target_mapping(
        ("TongueLeft", "TongueRight", "TongueUp", "TongueDown")
    )
    self.assertEqual(resolved_names, openxr_avatar._OPENXR_EXPRESSION_NAMES)
    self.assertEqual(
        target_mapping,
        {
            "TongueLeft": (64,),
            "TongueRight": (65,),
            "TongueUp": (66,),
            "TongueDown": (67,),
        },
    )

  def test_align_openxr_weights_matches_snake_case_tongue_names(self) -> None:
    raw_weights = np.array([[0.25, 0.5, 0.75, 1.0]], dtype=np.float32)
    aligned_weights = openxr_avatar.align_openxr_weights(
        raw_weights,
        target_names=openxr_avatar._OPENXR_EXPRESSION_NAMES,
        source_names=(
            "tongue_left",
            "tongue_right",
            "tongue_up",
            "tongue_down",
        ),
    )
    self.assertEqual(aligned_weights.shape, (1, 68))
    np.testing.assert_allclose(
        aligned_weights[0, 64:68],
        np.array([0.25, 0.5, 0.75, 1.0], dtype=np.float32),
        atol=1e-6,
    )
    np.testing.assert_allclose(aligned_weights[0, :64], 0.0, atol=1e-6)


if __name__ == "__main__":
  absltest.main()
