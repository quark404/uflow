import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

from juice.data.trajectories.hwm_conversion import (
    HWMJointConverter, align_control_destination, convert_control, convert_human_transforms, source_contract,
)


class HWMControlConversionTests(unittest.TestCase):
    def test_training_rejects_unapproved_new_tcp_recipe(self):
        import yaml
        from juice.train.trajectory_data import validate_training_sources

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "tasks.yaml"
            path.write_text(yaml.safe_dump({"sources": [{
                "name": "abc130k", "normalization": {"mode": "hwm_affine", "profile": "abc130k_hwm_min_max"},
                "action_conversion": {"type": "hwm_source_tcp_v1"},
            }]}))
            with self.assertRaisesRegex(ValueError, "approve source-specific"):
                validate_training_sources(path)

    def test_libero_requires_contract_and_keeps_destination_alignment(self):
        control = np.array([[1, 2, 3, 0, 0, 0, -1], [4, 5, 6, 0, 0, 0, 1]], dtype=float)
        with self.assertRaisesRegex(ValueError, "provenance"):
            convert_control("libero_spatial", control, controller_contract="unverified")
        state = convert_control("libero_spatial", control, controller_contract="verified_absolute_xyz_rotvec")
        values, mask = state.tcp("rotvec")
        np.testing.assert_allclose(values[:, [0, 1, 2, 6]], [[1, 2, 3, 1], [4, 5, 6, 0]])
        self.assertTrue(mask.all())
        aligned = align_control_destination(state)
        self.assertFalse(aligned.valid[0].any())
        np.testing.assert_equal(aligned.robot_state[1], state.robot_state[0])
        control[:] = np.nan
        self.assertFalse(convert_control("libero_spatial", control,
                                        controller_contract="verified_absolute_xyz_rotvec").valid.any())

    def test_robocasa_local_rotation_and_scale(self):
        from scipy.spatial.transform import Rotation

        state = np.array([[1, 2, 3, *Rotation.from_rotvec([0, 0, 1]).as_quat()[[3, 0, 1, 2]]]])
        control = np.array([[1, 2, 3, 0.2, 0, 0, -1]])
        result = convert_control("robocasa_pretrain", control, state,
                                 controller_contract="verified_stationary_osc_local_005_05")
        np.testing.assert_allclose(result.robot_state[0, 0, 1:4], [1.05, 2.1, 3.15])
        expected = Rotation.from_rotvec([0, 0, 1]) * Rotation.from_rotvec([0.1, 0, 0])
        actual = Rotation.from_quat(result.robot_state[0, 0, [5, 6, 7, 4]])
        np.testing.assert_allclose(actual.as_matrix(), expected.as_matrix(), atol=1e-6)
        state[:, 3:] = 0
        with self.assertRaisesRegex(ValueError, "unit"):
            convert_control("robocasa_pretrain", control, state,
                            controller_contract="verified_stationary_osc_local_005_05")

    def test_human_confidence_is_not_gripper(self):
        transforms = np.broadcast_to(np.eye(4), (2, 3, 4, 4)).copy()
        confidence = np.ones((2, 3))
        confidence[1, 0] = 0
        result = convert_human_transforms(transforms, confidence, np.eye(4))
        self.assertFalse(result.valid[1, 0].any())
        with self.assertRaisesRegex(ValueError, "no robot TCP"):
            result.tcp()


@unittest.skipUnless(importlib.util.find_spec("pytorch_kinematics"), "optional FK dependencies")
class HWMJointConversionTests(unittest.TestCase):
    @unittest.skipUnless(Path("/horizon-bucket/robot_lab2/datasets/all_data/urdf/urdf_v20260814").is_dir(),
                         "pinned production URDF assets unavailable")
    def test_all_pinned_joint_sources(self):
        import json
        from pathlib import Path
        from juice.data.trajectories import hwm_conversion

        contracts = json.loads(Path(hwm_conversion.__file__).with_name("hwm_contracts.json").read_text())["sources"]
        self.assertEqual(len(contracts), 49)
        for name, contract in contracts.items():
            if contract["kind"] != "joint_fk":
                continue
            with self.subTest(source=name):
                converter = HWMJointConverter(name, np.eye(4))
                width = 23 if contract["family"] == "behavior" else 20 if contract["family"] == "agibot" else converter.width
                joints = np.zeros((3, width), dtype=np.float32)
                joints[1] = 0.1
                mask = np.ones_like(joints, dtype=bool)
                mask[2] = False
                result = converter.convert(joints, mask)
                self.assertFalse(result.valid[2].any())
                values, valid = result.tcp("rotvec")
                self.assertEqual(values.shape, (3, len(converter.tcp_slots) * 7))
                self.assertTrue(valid[:2].all())
                np.testing.assert_allclose(np.linalg.norm(result.robot_state[:2, :, 4:8], axis=-1), 1, atol=1e-6)
                if contract["family"] in ("behavior", "agibot"):
                    self.assertTrue(result.auxiliary)

    def test_source_name_is_not_a_family_guess(self):
        with self.assertRaisesRegex(ValueError, "Unknown"):
            source_contract("new_piper_with_unknown_calibration")

    @unittest.skipUnless(Path("/horizon-bucket/robot_lab2/datasets/all_data/urdf/urdf_v20260814").is_dir(),
                         "pinned production URDF assets unavailable")
    def test_opt_in_adapter_preserves_default_and_window_masks(self):
        from juice.data.trajectories.hwm import HWMTrajectoryAdapter
        from tests.helpers.trajectories import write_hwm_pack

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "train/pack"
            original = write_hwm_pack(path, "robotwin", shard_size=4)
            source = {"name": "robotwin2_0_piper", "options": {"family": "robotwin", "setting_type": "piper"},
                      "split": "train", "paths": [str(path)], "max_episodes": 1}
            adapter = HWMTrajectoryAdapter()
            self.addCleanup(adapter.close)
            reference = adapter.discover(source)[0]
            native = adapter.read_episode(reference)
            np.testing.assert_array_equal(native.action_targets, original)
            converted_source = {**source, "action_conversion": {
                "type": "hwm_source_tcp_v1", "frame": "base",
                "common_from_base": np.eye(4).tolist(), "calibration_provenance": "synthetic_test_only",
            }}
            adapter.configure(converted_source)
            episode = adapter.read_episode(reference)
            window = adapter.read_window(reference, [1, 5, -1])
            self.assertEqual(episode.action_targets.shape, (6, 16))
            self.assertEqual(episode.observations["hwm/target_robot_state"].shape, (6, 14, 8))
            np.testing.assert_allclose(window.action_targets[:2], episode.action_targets[[1, 5]])
            self.assertFalse(window.action_valid[-1].any())
            np.testing.assert_array_equal(original, native.action_targets)


if __name__ == "__main__":
    unittest.main()
