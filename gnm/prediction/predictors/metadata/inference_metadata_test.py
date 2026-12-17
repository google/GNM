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

from collections.abc import Mapping
from typing import Any

from absl.testing import absltest
from gnm.prediction.models import test_versions
from gnm.prediction.predictors.metadata import gmr_metadata
from gnm.prediction.predictors.metadata import inference_metadata
from gnm.prediction.predictors.metadata import landmark_metadata
from gnm.prediction.predictors.metadata import roi_info
from gnm.shape import gnm_shape_specs


class TaskMetadataTest(absltest.TestCase):

  def test_init_accepts_unset_task_oneof(self) -> None:
    task_metadata = inference_metadata.TaskMetadata(name='placeholder_task')

    for field_name in inference_metadata.TaskMetadata.TASK_ONEOF_FIELDS:
      self.assertIsNone(getattr(task_metadata, field_name))

  def test_init_accepts_single_task_field(self) -> None:
    gmr_config = gmr_metadata.GMRMetadata(
        image_key='color_image',
        gnm_shape_version=test_versions.GMR_SHAPE_VERSION,
        gnm_shape_variant=gnm_shape_specs.GNMShapeVariant.HEAD,
    )
    task_metadata = inference_metadata.TaskMetadata(
        name='gmr_head',
        gmr=gmr_config,
    )

    self.assertEqual(task_metadata.gmr, gmr_config)

  def test_init_multiple_task_fields_raises_value_error(self) -> None:
    with self.assertRaisesRegex(ValueError, 'at most one task field'):
      inference_metadata.TaskMetadata(
          name='conflicting_head',
          landmarks=landmark_metadata.LandmarkMetadata(
              image_key='color_image',
              coordinates_key='landmarks_2d',
              variances_key='landmarks_2d_variances',
          ),
          gmr=gmr_metadata.GMRMetadata(
              image_key='color_image',
              gnm_shape_version=test_versions.GMR_SHAPE_VERSION,
              gnm_shape_variant=gnm_shape_specs.GNMShapeVariant.HEAD,
          ),
      )


class SignatureGroupTest(absltest.TestCase):

  def test_init_requires_signature_name(self) -> None:
    empty_kwargs: Mapping[str, Any] = {}
    with self.assertRaisesRegex(TypeError, 'signature_name'):
      inference_metadata.SignatureGroup(**empty_kwargs)

  def test_init_with_signature_name_defaults_required_arguments_and_tasks(
      self,
  ) -> None:
    signature_group = inference_metadata.SignatureGroup(
        signature_name='serving_default'
    )

    self.assertEqual(signature_group.signature_name, 'serving_default')
    self.assertEqual(signature_group.required_arguments, ())
    self.assertEqual(signature_group.tasks, ())


class InferenceMetadataTest(absltest.TestCase):

  def test_init_requires_roi_info(self) -> None:
    empty_kwargs: Mapping[str, Any] = {}
    with self.assertRaisesRegex(TypeError, 'roi_info'):
      inference_metadata.InferenceMetadata(**empty_kwargs)

  def test_init_with_roi_info_defaults_signatures_and_default_signature(
      self,
  ) -> None:
    expected_roi_info = roi_info.ROIInfo()
    metadata = inference_metadata.InferenceMetadata(roi_info=expected_roi_info)

    self.assertEqual(metadata.roi_info, expected_roi_info)
    self.assertEqual(metadata.signatures, ())
    self.assertIsNone(metadata.default_signature)


if __name__ == '__main__':
  absltest.main()
