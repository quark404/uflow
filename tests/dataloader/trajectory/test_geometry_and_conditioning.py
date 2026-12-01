"""Camera geometry, metadata and language pipeline. Last modified: 2026-12-01."""

import pickle
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import lmdb
import numpy as np
import torch
import yaml

from juice.dataloader.trajectory.common.conversion import tcp_fields
from juice.dataloader.trajectory.common.hwm import HWMTrajectoryAdapter
from juice.dataloader.trajectory.common.language import require_english_text
from juice.dataloader.trajectory.common.schema import CameraCalibration, EpisodeWindow
from juice.dataloader.trajectory.conditioning.language import build_language_conditioning
from juice.dataloader.trajectory.geometry.camera import camera_from_base, intrinsics_matrix, scale_intrinsics
from juice.dataloader.trajectory.geometry.transforms import (
    OPENCV_RDF_TO_FLU, matrix_to_pose, pose_to_matrix, transform_eef_channels, transform_eef_pose,
)
from juice.dataloader.trajectory.loader import collate_tasks, prepare_trajectory_batch
from juice.dataloader.trajectory.task_cache import _decode_context, _encode_context
from juice.dataloader.trajectory.tasks import TaskRule, TrajectoryTaskDataset, build_task_dataset
from tests.helpers.trajectories import toy_episode, write_hwm_pack


class GeometryConditioningTests(unittest.TestCase):
    def setUp(self):
        self.transform = np.eye(4)
        self.transform[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        self.transform[:3, 3] = [1, 2, 3]
        self.camera = CameraCalibration("top", [100, 120, 40, 30], self.transform, "T_cam_base", (60, 80))

    def test_intrinsics_forms_and_resize(self):
        expected = np.array([[50, 0, 20], [0, 60, 15], [0, 0, 1]])
        np.testing.assert_array_equal(scale_intrinsics([100, 120, 40, 30], (60, 80), (30, 40)), expected)
        np.testing.assert_array_equal(intrinsics_matrix(self.camera.intrinsics),
                                      [[100, 0, 40], [0, 120, 30], [0, 0, 1]])

    def test_crop_then_resize_including_skew(self):
        matrix = np.array([[100, 4, 40], [0, 120, 30], [0, 0, 1]])
        np.testing.assert_array_equal(scale_intrinsics(matrix, (60, 80), (20, 40),
                                                       crop_origin=(10, 20), crop_size=(40, 40)),
                                      [[100, 4, 20], [0, 60, 10], [0, 0, 1]])

    def test_extrinsics_explicit_direction(self):
        inverse = CameraCalibration("top", self.camera.intrinsics, np.linalg.inv(self.transform), "T_base_cam")
        np.testing.assert_allclose(camera_from_base(inverse), self.transform)

    def test_pose_matrix_quaternion_orders(self):
        quat = np.array([1., 2., 3., np.sqrt(.5), 0, 0, np.sqrt(.5)])
        xyzw = quat[[0, 1, 2, 4, 5, 6, 3]]
        matrix = pose_to_matrix(quat)
        np.testing.assert_allclose(matrix[:3, :3], self.transform[:3, :3], atol=1e-14)
        np.testing.assert_allclose(pose_to_matrix(xyzw, "quat_xyzw"), matrix)
        np.testing.assert_allclose(pose_to_matrix(matrix_to_pose(matrix), "quat_wxyz"), matrix, atol=1e-14)

    def test_rotvec_batch_roundtrip(self):
        poses = np.array([[[1., 2, 3, 0, 0, np.pi / 2], [0, 1, 0, .1, .2, .3]]])
        converted = transform_eef_pose(poses, target_frame="camera", camera=self.camera, rotation="rotvec")
        recovered = transform_eef_pose(converted, source_frame="camera", target_frame="base",
                                       camera=self.camera, rotation="rotvec")
        np.testing.assert_allclose(pose_to_matrix(recovered, "rotvec"), pose_to_matrix(poses, "rotvec"), atol=1e-12)
        np.testing.assert_allclose(converted[0, 0, :3], [-1, 3, 6], atol=1e-12)

    def test_camera_base_axis_and_roundtrip(self):
        pose = np.array([1., 0, 0, 1, 0, 0, 0])
        camera_pose = transform_eef_pose(pose, target_frame="camera", camera=self.camera)
        canonical = transform_eef_pose(pose, target_frame="camera_base", camera=self.camera)
        np.testing.assert_allclose(canonical[:3], OPENCV_RDF_TO_FLU @ camera_pose[:3])
        np.testing.assert_allclose(pose_to_matrix(canonical)[:3, :3],
                                   OPENCV_RDF_TO_FLU @ pose_to_matrix(camera_pose)[:3, :3], atol=1e-12)
        recovered = transform_eef_pose(canonical, source_frame="camera_base", target_frame="base", camera=self.camera)
        np.testing.assert_allclose(pose_to_matrix(recovered), pose_to_matrix(pose), atol=1e-12)

    def test_canonical_rotation_and_ros(self):
        pose = np.array([1., 0, 0, 1, 0, 0, 0])
        ros = CameraCalibration("ros", [1, 1, 0, 0], self.transform, "T_cam_base", frame_convention="ros")
        np.testing.assert_allclose(transform_eef_pose(pose, target_frame="camera", camera=ros),
                                   transform_eef_pose(pose, target_frame="camera_base", camera=ros))
        custom = transform_eef_pose(pose, target_frame="camera_base", camera=self.camera,
                                    R_cam_to_canonical_base=np.eye(3))
        np.testing.assert_allclose(custom, transform_eef_pose(pose, target_frame="camera", camera=self.camera))
        ros.frame_convention = "custom"
        np.testing.assert_allclose(transform_eef_pose(pose, target_frame="camera", camera=ros), custom)
        with self.assertRaisesRegex(ValueError, "canonical axes"):
            transform_eef_pose(pose, target_frame="camera_base", camera=ros)

    def test_channels_preserve_padding_grippers_and_dtype(self):
        values = np.array([[1, 0, 0, 1, 0, 0, 0, .3, 0, 1, 0, 1, 0, 0, 0, .7],
                           [0] * 16], np.float32)
        valid = np.array([[True] * 16, [False] * 16])
        result = transform_eef_channels(values, valid, "eef8", camera=self.camera, target_frame="camera")
        np.testing.assert_array_equal(result[1], values[1])
        np.testing.assert_array_equal(result[0, [7, 15]], values[0, [7, 15]])
        self.assertEqual(result.dtype, values.dtype)
        np.testing.assert_allclose(result[0, :3], [1, 3, 3])
        valid[0, 0] = False
        with self.assertRaisesRegex(ValueError, "partially valid"):
            transform_eef_channels(values, valid, "eef8", camera=self.camera, target_frame="camera")

    def test_base_is_identity_without_calibration(self):
        pose = np.array([1., 2, 3, 1, 0, 0, 0])
        self.assertIs(transform_eef_pose(pose), pose)

    def test_raw_and_camera_language(self):
        instruction = "  Move it.\n"
        self.assertIs(build_language_conditioning(instruction, camera={"top": self.camera}), instruction)
        text = build_language_conditioning("Move it.", camera={"top": self.camera},
                                           extras={"tool": "gripper"}, mode="camera_params")
        for expected in ("fx=100", "fy=120", "cx=40", "cy=30", "T_cam_base=", "gripper"):
            self.assertIn(expected, text)
        self.assertEqual(require_english_text(" Move it. ", "instruction"), "Move it.")

    def test_custom_formatter_receives_original_objects(self):
        cameras, extras = {"top": self.camera}, {"value": 7}
        output = build_language_conditioning("go", camera=cameras, extras=extras, mode="camera_params",
                                             formatter=lambda text, *, camera, extras: (text, camera, extras))
        self.assertIs(output[1], cameras)
        self.assertIs(output[2], extras)

    def test_episode_window_and_default_task_passthrough(self):
        episode = toy_episode()
        dataset = TrajectoryTaskDataset([episode], {"toy": {"adapter": "trajectory_test_toy"}},
                                        [TaskRule("action_policy", 2)], ["top"], 8)
        self.addCleanup(dataset.close)
        original = dataset[0]
        episode.camera, episode.extras = {"top": self.camera}, {"label": ["unchanged"]}
        window = EpisodeWindow.from_episode(episode, (1, 2, -1))
        self.assertIs(window.camera, episode.camera)
        self.assertIs(window.extras, episode.extras)
        item = collate_tasks([dataset[0]])[0]
        np.testing.assert_array_equal(item["target"]["action"], episode.action_targets[1:3])
        for key in ("vision", "instruction"):
            if key == "vision":
                self.assertTrue(torch.equal(item["condition"][key], original["condition"][key]))
            else:
                self.assertEqual(item["condition"][key], original["condition"][key])
        self.assertTrue(torch.equal(item["target"]["action"], original["target"]["action"]))
        self.assertTrue(torch.equal(item["target"]["action_mask"], original["target"]["action_mask"]))
        self.assertEqual(item["condition"]["instruction"], episode.instruction)
        self.assertIs(item["camera"], episode.camera)
        self.assertIs(item["extras"], episode.extras)
        self.assertNotIn("coordinate_frame", item)

    def test_cached_context_preserves_camera_and_numpy_extras(self):
        episode = toy_episode()
        camera = CameraCalibration("top", np.eye(3, dtype=np.float32), self.transform, "T_cam_base", (60, 80))
        context = {"reference": episode.ref, "instruction": episode.instruction, "cameras": episode.cameras,
                   "metadata": episode.metadata, "language_segments": (), "camera": {"top": camera},
                   "extras": {"array": np.array([[1, 2]], dtype=np.int16), "scalar": np.float32(0.5)}}
        restored = _decode_context(_encode_context(context))
        np.testing.assert_array_equal(restored["camera"]["top"].intrinsics, camera.intrinsics)
        self.assertEqual(restored["camera"]["top"].image_size, (60, 80))
        np.testing.assert_array_equal(restored["extras"]["array"], context["extras"]["array"])
        self.assertEqual(restored["extras"]["array"].dtype, np.int16)
        self.assertIsInstance(restored["extras"]["scalar"], np.float32)

    def test_opt_in_task_geometry_and_normalization_guard(self):
        episode = toy_episode(width=8)
        episode.action_fields = tcp_fields(1, "eef8")
        episode.action_semantics = "absolute_observed_tcp"
        episode.action_targets[:] = [1, 0, 0, 1, 0, 0, 0, .5]
        episode.metadata["coordinate_frame"] = "base"
        episode.camera = {"top": self.camera}
        episode.observations = {"robot/state": episode.action_targets.copy(),
                                "robot/state_valid": episode.action_valid.copy()}
        source = {"adapter": "trajectory_test_toy", "representations": {"action": "eef8", "state": "eef8"},
                  "state_normalization": {"mode": "hwm_affine"}}
        dataset = TrajectoryTaskDataset([episode], {"toy": source}, [TaskRule("action_policy", 2)], ["top"], 8,
                                        target_frame="camera", conditioning_mode="camera_params")
        self.addCleanup(dataset.close)
        item = dataset[0]
        np.testing.assert_allclose(item["target"]["action"][:, :3], [[1, 3, 3], [1, 3, 3]])
        np.testing.assert_allclose(item["condition"]["state"][:3], [1, 3, 3])
        self.assertIn("fx=100", item["condition"]["instruction"])
        cfg = SimpleNamespace(text_canvas=4, image_space="siglip2", mixed_compact_features=False)
        tokens = {"text_batch": SimpleNamespace(), "plan_batch": None, "plan_rows": []}
        with self.assertRaisesRegex(ValueError, "matching action and state normalization"):
            prepare_trajectory_batch([item], cfg, None, tokens)

    def test_hwm_episode_and_window_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train" / "robotwin"
            write_hwm_pack(path, "robotwin")
            with lmdb.open(str(path / "meta"), map_size=8 * 1024 * 1024) as env:
                with env.begin(write=True) as tx:
                    info = pickle.loads(tx.get(b"episode/meta_data"))
                    info.update(camera_calibrations={"head_camera": {
                        "camera_name": "head_camera", "intrinsics": [100, 120, 40, 30],
                        "extrinsics": self.transform.tolist(), "extrinsics_direction": "T_cam_base"}},
                        extras={"episode_label": "sample"})
                    tx.put(b"episode/meta_data", pickle.dumps(info))
            source = {"name": "robotwin", "options": {"family": "robotwin", "camera_metadata": True}, "split": "train",
                      "paths": [str(path)], "max_episodes": 1}
            adapter = HWMTrajectoryAdapter()
            adapter.configure(source)
            self.addCleanup(adapter.close)
            reference = adapter.discover(source)[0]
            episode = adapter.read_episode(reference)
            window = adapter.read_window(reference, (1, 2))
            self.assertEqual(episode.extras, {"episode_label": "sample"})
            self.assertEqual(window.extras, episode.extras)
            np.testing.assert_array_equal(camera_from_base(window.camera["head_camera"]), self.transform)
            self.assertEqual(window.camera["head_camera"].camera_name, "head_camera")
            adapter.close()
            source.update(adapter="hwm_lmdb", normalization={"mode": "deferred"})
            config = {"version": 1, "sources": [source], "tasks": [{"name": "action_policy", "horizon": 2}],
                      "cameras": ["top"], "image_size": 8, "conditioning_mode": "camera_params"}
            config_path = Path(directory) / "trajectory.yaml"
            config_path.write_text(yaml.safe_dump(config))
            dataset = build_task_dataset(config_path)
            self.addCleanup(dataset.close)
            item = dataset[0]
            self.assertIn("fx=100", item["condition"]["instruction"])
            self.assertEqual(item["extras"], episode.extras)
