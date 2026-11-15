import json
from pathlib import Path
import pickle
import tempfile
import unittest
import io
import random

import lmdb
import numpy as np

from scripts.data.trajectory.audit_hwm_actions import (
    AuditArrayUnpickler, config_table, eligible, episode_fields, pack_paths, read_windows, scalar_targets, summarize,
)
from juice.dataloader.trajectory.abc130k.dataset import ReadonlyStore


class HwmActionAuditTests(unittest.TestCase):
    def test_tensor_pickle_is_cpu_only_and_unrelated_globals_are_rejected(self):
        import torch

        expected = torch.arange(24, dtype=torch.float64).reshape(6, 4)
        actual = AuditArrayUnpickler(io.BytesIO(pickle.dumps(expected))).load()
        self.assertEqual(actual.device.type, "cpu")
        torch.testing.assert_close(actual, expected)
        with self.assertRaises(pickle.UnpicklingError):
            AuditArrayUnpickler(io.BytesIO(pickle.dumps(Path("not_allowed")))).load()

    def test_statistics_distinguish_joint_gripper_and_other_coordinates(self):
        values = np.array([[3.141, 100, 50], [3.2, 120, np.nan]])
        result = summarize(values, grippers=[1], non_angular=[2])
        self.assertEqual(result["angular_outside_pi"], 1)
        self.assertEqual(result["dimensions"][0]["outside_3_14"], 2)
        self.assertEqual(result["dimensions"][2]["nonfinite"], 1)
        self.assertEqual(result["dimensions"][1]["role"], "gripper")
        json.dumps(result, allow_nan=False)

    def test_empty_valid_statistics_are_not_zero_range(self):
        result = summarize(np.empty((0, 14)), grippers=[6, 13])
        self.assertIsNone(result["angular_min"])
        self.assertEqual(result["angular_elements"], 0)

    def test_egodex_missing_names_is_a_reported_compatibility_gap(self):
        with tempfile.TemporaryDirectory() as directory:
            pack = Path(directory)
            (pack / "meta").mkdir()
            env = lmdb.open(str(pack / "meta"), map_size=1024 * 1024)
            poses = np.tile(np.eye(4), (6, 55, 1, 1))
            with env.begin(write=True) as transaction:
                transaction.put(b"episode/joint_state/transforms", pickle.dumps(poses))
                transaction.put(b"episode/joint_state/confidences", pickle.dumps(np.ones((6, 55))))
                transaction.put(b"episode/meta_data", pickle.dumps({"uuid": "episode"}))
            env.close()
            store = ReadonlyStore(1)
            try:
                evidence, fields, normalization = episode_fields(
                    store, pack, {"uuid": "episode", "num_steps": 6}, "egodex", random.Random(0))
            finally:
                store.close()
            self.assertIn("transform_names", evidence["compatibility_warning"])
            self.assertIn("hand_keypoint_xyz_world", fields)
            self.assertNotIn("thumb_index_distance_m_without_geometry_masks", fields)
            self.assertIsNone(normalization)

    def test_egodex_global_names_are_not_mistaken_for_missing_episode_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            pack = Path(directory)
            names = [side + joint for side in ("left", "right") for joint in ("ThumbTip", "IndexFingerTip")]
            with lmdb.open(str(pack / "meta"), map_size=1024 * 1024) as environment:
                with environment.begin(write=True) as transaction:
                    transaction.put(b"episode/meta_data", pickle.dumps({"uuid": "episode"}))
                    transaction.put(b"transform_names", pickle.dumps(names))
                    transaction.put(b"episode/joint_state/transforms", pickle.dumps(np.tile(np.eye(4), (6, 4, 1, 1))))
                    transaction.put(b"episode/joint_state/confidences", pickle.dumps(np.ones((6, 4))))
            store = ReadonlyStore(1)
            try:
                evidence, fields, _ = episode_fields(store, pack, {"uuid": "episode", "num_steps": 6}, "egodex", random.Random(0))
            finally:
                store.close()
            self.assertNotIn("compatibility_warning", evidence)
            self.assertIn("thumb_index_distance_m_without_geometry_masks", fields)

    def test_robotwin_does_not_clip_but_droid_allows_beyond_pi(self):
        robotwin = scalar_targets("robotwin", np.full((2, 14), 4.0))
        self.assertTrue(robotwin[2].all())
        self.assertIsNone(robotwin[-1])
        droid = scalar_targets("droid", np.array([[4.] * 8, [7.] * 8]))
        np.testing.assert_array_equal(droid[2], [True, False])
        self.assertEqual(droid[1][1, 0], 6.28)

    def test_master_gripper_is_swapped_after_observed_clipping(self):
        observed = np.zeros((2, 14))
        observed[1, 0] = 4
        master = np.full((2, 14), 10.0)
        targets, bounded, mask, grippers, _, _ = scalar_targets("abc130k", observed, master)
        np.testing.assert_array_equal(mask, [True, False])
        self.assertEqual(bounded[1, 0], 3.14)
        self.assertEqual(targets[1, 0], 4)
        np.testing.assert_array_equal(bounded[:, grippers], 10)

    def test_agibot_does_not_treat_encoder_or_lift_as_arm_angle(self):
        observed = np.zeros((1, 20))
        observed[:, [7, 15]] = 125
        observed[:, 19] = 0.5
        _, bounded, mask, grippers, non_angular, _ = scalar_targets("agibot", observed)
        self.assertTrue(mask.all())
        np.testing.assert_array_equal(bounded[:, grippers], 125)
        self.assertEqual(non_angular, [19])

    def test_behavior_action_grippers_and_torso_have_special_rules(self):
        observed = np.zeros((2, 20))
        master = np.full((2, 20), 4.0)
        master[0, [11, 19]] = -1
        _, bounded, _, _, _, limit = scalar_targets("behavior", observed, master)
        np.testing.assert_array_equal(bounded[:, 3], 0)
        np.testing.assert_array_equal(bounded[:, 11], [0, 0.1])
        self.assertIsNone(limit)

    def test_robocasa_source_filters_are_not_merged(self):
        record = {"uuid": "episode", "num_steps": 5, "if_mobile": False, "if_mimicgen": True}
        self.assertTrue(eligible(record, "robocasa_pretrain_mg"))
        self.assertFalse(eligible(record, "robocasa_pretrain"))
        record["if_mobile"] = True
        self.assertFalse(eligible(record, "robocasa_target"))

    def test_readonly_shards_and_split_exclusion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pack = root / "train" / "pack"
            (root / "val" / "pack").mkdir(parents=True)
            (pack / "meta").mkdir(parents=True)
            env = lmdb.open(str(pack / "meta"), map_size=1024 * 1024)
            expected = np.arange(24).reshape(6, 4)
            with env.begin(write=True) as transaction:
                transaction.put(b"episode/0/actions", pickle.dumps(expected[:3]))
                transaction.put(b"episode/1/actions", pickle.dumps(expected[3:]))
            env.close()
            store = ReadonlyStore(1)
            try:
                actual = read_windows(store, pack, "episode", "actions", [(2, 5)], 3)
                np.testing.assert_array_equal(actual, expected[2:5])
            finally:
                store.close()
            paths = pack_paths({"path_patterns": [str(root / "*" / "*")]}, "abc130k")
            self.assertEqual(paths, [pack])

    def test_literal_config_extraction_preserves_negative_scale(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.py"
            path.write_text("raise RuntimeError('must not execute')\n"
                            "dataset_config = dict(normalization_method='min_max', "
                            "joint_scale_shift=dict(min_max=[[-0.5, 0.5]]))\n")
            method, table = config_table(path, {"dataset_type": "droid"})
            self.assertEqual(method, "min_max")
            np.testing.assert_array_equal(table, [[-0.5, 0.5]])


if __name__ == "__main__":
    unittest.main()
