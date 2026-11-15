import pickle
import json
import tempfile
import unittest
from pathlib import Path

import lmdb
import numpy as np
import torch
import yaml

from juice.dataloader.trajectory.catalog import CatalogEpisodes, scan_catalog
from juice.dataloader.trajectory.collection import CollectionEpisodes, collection_sources
from juice.dataloader.trajectory.common.hwm import HWMTrajectoryAdapter
from juice.dataloader.trajectory.common.normalization import denormalize_action, normalize_action
from juice.dataloader.trajectory.piper.eef import EEF_FIELDS, eef_semantics, piper_cartesian_to_eef
from juice.dataloader.trajectory.common.schema import EpisodeWindow
from juice.model.backbone import MMRiT, MMRiTConfig
from juice.training.config import TrainConfig
from juice.dataloader.trajectory.loader import (
    TrajectoryStream, encode_prepared_trajectory_batch, prepare_trajectory_batch, validate_training_sources,
)
from juice.training.objectives.vla import TASKS, vla_flow_loss
from tests.helpers.trajectories import FakeImageEncoder, FakeTextEncoder, write_hwm_pack


CONVERSION = {
    "type": "piper_recorded_xyzw_v1",
    "frame": "synthetic_base",
    "gripper_source": "master",
    "gripper_closed": [100., 101.],
    "gripper_open": [110.0, 111.0],
    "calibration_provenance": "synthetic fixture only",
}


class PiperEEFTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.pack = root / "train" / "pack"
        self.joints = write_hwm_pack(self.pack, "agilex", shard_size=2)
        self.pose = np.zeros((6, 2, 7), dtype=np.float32)
        self.pose[:, :, :3] = np.arange(6)[:, None, None] / 10
        self.pose[:, :, 6] = 1  # xyzw identity
        with lmdb.open(str(self.pack / "meta")) as environment, environment.begin(write=True) as txn:
            for start in range(0, 6, 2):
                key = f"episode/{start // 2}/observation/robot_state/cartesian_position"
                txn.put(key.encode(), pickle.dumps(self.pose[start:start + 2], protocol=4))
        self.source = {
            "version": 1, "name": "fixture", "adapter": "hwm_lmdb",
            "options": {"family": "agilex", "setting_type": "horizon_piper_435_low_beijing"},
            "primary_camera": "top", "catalog": str(root / "catalog.sqlite"),
            "splits": {"train": {"patterns": [str(self.pack)]}},
            "normalization": {"mode": "deferred"}, "split": "train", "paths": [str(self.pack)],
            "max_episodes": 1, "action_conversion": CONVERSION,
        }

    def adapter(self):
        adapter = HWMTrajectoryAdapter()
        adapter.configure(self.source)
        self.addCleanup(adapter.close)
        return adapter, adapter.discover(self.source)[0]

    def test_math_and_gripper_sources(self):
        adapter, ref = self.adapter()
        episode = adapter.read_episode(ref)
        np.testing.assert_allclose(episode.action_targets[0, :3], [0, 0, .14], atol=1e-7)
        np.testing.assert_allclose(episode.action_targets[0, 3:6], [0, 0, -np.pi / 2], atol=1e-7)
        self.assertAlmostEqual(episode.action_targets[0, 6], .06, places=6)
        self.assertEqual(episode.action_fields, EEF_FIELDS)
        self.assertEqual(episode.action_semantics, eef_semantics(CONVERSION))
        np.testing.assert_array_equal(episode.observations["observation/robot_state/cartesian_position"], self.pose)
        np.testing.assert_array_equal(episode.observations["observation/robot_state/joint_positions"], self.joints)
        with self.assertRaisesRegex(ValueError, "gripper source"):
            piper_cartesian_to_eef(self.pose, self.joints, np.ones_like(self.joints, bool),
                                   {**CONVERSION, "gripper_source": "observed"},
                                   "absolute_observed_joint_target_with_master_gripper")

    def test_window_matches_complete_episode_with_padding_and_shard_order(self):
        adapter, ref = self.adapter()
        episode = adapter.read_episode(ref)
        for steps in ((), (-1, -1), (5, 0, 2, 2, -1, 3)):
            expected = EpisodeWindow.from_episode(episode, steps)
            actual = adapter.read_window(ref, steps)
            np.testing.assert_array_equal(actual.action_targets, expected.action_targets)
            np.testing.assert_array_equal(actual.action_valid, expected.action_valid)
            self.assertEqual(actual.action_fields, expected.action_fields)
            self.assertEqual(actual.action_semantics, expected.action_semantics)
            self.assertEqual(actual.metadata, expected.metadata)

    def test_v2_common_frame_and_per_arm_tool_transforms(self):
        common = np.eye(4)
        common[:2, :2] = [[0, -1], [1, 0]]
        common[0, 3] = 1
        tools = [np.eye(4), np.eye(4)]
        tools[0][0, 3] = .2
        conversion = {**CONVERSION, "type": "piper_recorded_xyzw_v2",
                      "common_from_base": common.tolist(), "candidate_from_tcp": [t.tolist() for t in tools]}
        self.source["action_conversion"] = conversion
        adapter, ref = self.adapter()
        episode = adapter.read_episode(ref)
        np.testing.assert_allclose(episode.action_targets[0, :3], [1.2, 0, .14], atol=1e-6)
        np.testing.assert_allclose(episode.action_targets[0, 7:10], [1, 0, .14], atol=1e-6)
        np.testing.assert_allclose(episode.action_targets[0, [3, 4, 5, 10, 11, 12]], 0, atol=1e-6)
        expected = EpisodeWindow.from_episode(episode, (5, 0, -1, 2))
        actual = adapter.read_window(ref, (5, 0, -1, 2))
        np.testing.assert_allclose(actual.action_targets, expected.action_targets, atol=1e-6)
        np.testing.assert_array_equal(actual.action_valid, expected.action_valid)
        conversion["common_from_base"][0][0] = 2
        with self.assertRaisesRegex(ValueError, "rigid transform"):
            HWMTrajectoryAdapter().configure(self.source)

    def test_invalid_quaternion_and_gripper_not_silently_normalized(self):
        values = self.joints.copy() + 100
        valid = np.ones_like(values, dtype=bool)
        pose = self.pose.copy()
        pose[2, 0, 6] = 2
        semantics = "absolute_observed_joint_target_with_master_gripper"
        with self.assertRaisesRegex(ValueError, "quaternions"):
            piper_cartesian_to_eef(pose, values, valid, CONVERSION, semantics)
        pose[2, 0, 6] = np.nan
        result, mask = piper_cartesian_to_eef(pose, values, valid, CONVERSION, semantics)
        self.assertFalse(mask[2].any())
        self.assertTrue((result[2] == 0).all())
        values[0, 6] = 999
        with self.assertRaisesRegex(ValueError, "outside calibrated"):
            piper_cartesian_to_eef(self.pose, values, valid, CONVERSION, semantics)

    def test_quaternion_sign_and_pi_rotation(self):
        pose = np.zeros((2, 2, 7))
        pose[:, :, 5] = np.sin(3 * np.pi / 4)
        pose[:, :, 6] = np.cos(3 * np.pi / 4)
        pose[1, :, 3:] *= -1
        joints = np.tile([0., 0., 0., 0., 0., 0., 105.] * 2, (2, 1))
        converted, valid = piper_cartesian_to_eef(
            pose, joints, np.ones_like(joints, bool), CONVERSION, "absolute_observed_joint_target_with_master_gripper")
        self.assertTrue(valid.all())
        np.testing.assert_allclose(converted[0], converted[1], atol=1e-6)
        self.assertAlmostEqual(abs(converted[0, 5]), np.pi, places=6)

    def test_explicit_setting_and_observed_semantics(self):
        source = {**self.source, "options": {"family": "agilex", "setting_type": "horizon_piper_x_435"}}
        with self.assertRaisesRegex(ValueError, "supported robot setting"):
            HWMTrajectoryAdapter().configure(source)
        config = {**CONVERSION, "gripper_source": "observed", "gripper_closed": [2., 2.], "gripper_open": [0., 0.]}
        joints = np.ones((1, 14), dtype=np.float32)
        result, valid = piper_cartesian_to_eef(self.pose[:1], joints, np.ones_like(joints, bool),
                                                config, "absolute_observed_joint_target")
        self.assertTrue(valid.all())
        np.testing.assert_allclose(result[0, [6, 13]], [.5, .5])

    def test_reuses_catalog_and_pins_conversion_in_normalization(self):
        config = {k: v for k, v in self.source.items() if k not in ("split", "paths", "max_episodes", "action_conversion")}
        report = scan_catalog(config, Path(self.tmp.name) / "scan")
        self.assertEqual(report["splits"]["train"]["eligible_episodes"], 1)
        config["action_conversion"] = CONVERSION
        config["normalization"] = {
            "mode": "hwm_affine", "fields": list(EEF_FIELDS), "semantics": eef_semantics(CONVERSION),
            "scale": [1.] * 14, "shift": [0.] * 14,
            "provenance": {"action_conversion": CONVERSION, "stats": "synthetic_only"},
        }
        source_path = Path(self.tmp.name) / "source.yaml"
        source_path.write_text(yaml.safe_dump(config))
        task_path = Path(self.tmp.name) / "task.yaml"
        task_path.write_text(yaml.safe_dump({"version": 1, "episode_config": "source.yaml", "cameras": ["top"],
                                             "image_size": 8, "tasks": [{"name": "action_policy", "horizon": 2}]}))
        self.assertIn("fixture", validate_training_sources(task_path, "hwm_affine"))
        with self.assertRaisesRegex(ValueError, "provenance"):
            changed = {**config, "normalization": {**config["normalization"], "provenance": {"stats": "synthetic"}}}
            source_path.write_text(yaml.safe_dump(changed))
            validate_training_sources(task_path, "hwm_affine")
        source_path.write_text(yaml.safe_dump(config))
        dataset = CatalogEpisodes(config, "train")
        self.addCleanup(dataset.close)
        episode = dataset[0]
        normalized = normalize_action(torch.from_numpy(episode.action_targets), torch.from_numpy(episode.action_valid),
                                      config["normalization"])
        restored = denormalize_action(normalized, config["normalization"])
        torch.testing.assert_close(restored, torch.from_numpy(episode.action_targets))
        np.testing.assert_array_equal(dataset.read_window(0, (1, 2)).action_targets, episode.action_targets[1:3])
        cfg = TrainConfig(run_name="piper_eef_test", trajectory_config=str(task_path), image_size=8,
                          action_dim=14, action_mode="fixed", action_normalization="hwm_affine",
                          action_horizon=2, text_canvas=8, num_workers=0, micro_batch_size=1,
                          vla_tasks={"action_policy": 1.0})
        stream = TrajectoryStream(cfg, 0, 1, 0)
        self.addCleanup(stream.dataset.close)
        item = next(iter(stream))
        prepared = prepare_trajectory_batch([item], cfg, FakeTextEncoder().tokenizer)
        torch.testing.assert_close(prepared["encoded"]["A"][0], item["target"]["action"])
        encoded = encode_prepared_trajectory_batch(prepared, "cpu", FakeImageEncoder(), FakeTextEncoder())
        model = MMRiT(MMRiTConfig(image_latent_dim=1152, image_grid=16, text_dim=512, text_bottleneck_dim=4,
                                 hidden_size=16, depth=1, text_preamble_depth=1, num_heads=2, head_dim=8,
                                 time_tokens=1, action_dim=14, num_objectives=len(TASKS)))
        loss, _ = vla_flow_loss(model, encoded, cfg)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(any(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                            for parameter in model.parameters()))

    def test_collection_override_reuses_native_catalog(self):
        root = Path(self.tmp.name)
        inventory = {"sources": {"fixture": {
            "dataset_type": "agilex", "setting_type": "horizon_piper_435_low_beijing",
            "path_patterns": [str(self.pack)],
        }}}
        (root / "inventory.json").write_text(json.dumps(inventory))
        collection = {"version": 1, "kind": "collection", "inventory": "inventory.json",
                      "catalog_root": str(root / "catalogs"), "sources": ["fixture"],
                      "normalization": {"mode": "deferred"}}
        path = root / "collection.yaml"
        path.write_text(yaml.safe_dump(collection))
        _, sources, _ = collection_sources(path)
        scan_catalog(sources[0], root / "scan")
        collection["overrides"] = {"fixture": {"action_conversion": CONVERSION}}
        path.write_text(yaml.safe_dump(collection))
        dataset = CollectionEpisodes(path)
        self.addCleanup(dataset.close)
        self.assertEqual(dataset[0].action_fields, EEF_FIELDS)
        self.assertEqual(dataset.read_window(0, (1,)).action_fields, EEF_FIELDS)


if __name__ == "__main__":
    unittest.main()
