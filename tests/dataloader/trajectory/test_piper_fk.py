import hashlib
import pickle
import tempfile
import unittest
from pathlib import Path

import lmdb
import numpy as np
from scipy.spatial.transform import Rotation

from juice.dataloader.trajectory.catalog import CatalogEpisodes, scan_catalog
from juice.dataloader.trajectory.tasks import TrajectoryTaskDataset, TaskRule
from juice.dataloader.trajectory.common.hwm import HWMTrajectoryAdapter
from juice.dataloader.trajectory.piper.eef import EEF_FIELDS
from juice.dataloader.trajectory.piper.fk import PiperFK, validate_piper_fk_config
from juice.dataloader.trajectory.common.schema import EpisodeWindow
from tests.helpers.trajectories import write_hwm_pack


def synthetic_urdf(intern=False):
    root = "lift" if intern else "base"
    pieces = ['<robot name="test"><link name="base"/>']
    if intern:
        pieces += ['<link name="lift"/><joint name="lifting_joint" type="prismatic">'
                   '<parent link="base"/><child link="lift"/><axis xyz="0 0 1"/>'
                   '<limit lower="-2" upper="2" effort="1" velocity="1"/></joint>']
    for arm in ("left", "right"):
        sep = "/" if intern else "_"
        parent = root
        for i in range(1, 9):
            child = f"{arm}{sep}link{i}"
            pieces += [f'<link name="{child}"/><joint name="{arm}{sep}joint{i}" type="revolute">'
                       f'<parent link="{parent}"/><child link="{child}"/>'
                       '<origin xyz="0.1 0 0"/><axis xyz="0 0 1"/>'
                       '<limit lower="-4" upper="4" effort="1" velocity="1"/></joint>']
            parent = child
        pieces += [f'<link name="{arm}{sep}link6_tcp"/><joint name="{arm}{sep}fixed" type="fixed">'
                   f'<parent link="{arm}{sep}link6"/><child link="{arm}{sep}link6_tcp"/>'
                   '<origin xyz="0.1 0 0"/></joint>']
    return "".join(pieces) + "</robot>"


class PiperFKTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def contract(self, name):
        intern = name == "interna1_agile_split_aloha"
        urdf = self.root / (name + ".urdf")
        urdf.write_text(synthetic_urdf(intern))
        return {
            "type": "piper_fk_urdf_v1", "frame": "synthetic_frame",
            "gripper_source": "observed" if name in ("table30v2_aloha", "robotwin2_0_piper") else "master",
            "gripper_closed": [0., 0.], "gripper_open": [200., 200.],
            "calibration_provenance": "synthetic_only",
            "urdf_path": str(urdf), "urdf_sha256": hashlib.sha256(urdf.read_bytes()).hexdigest(),
            "common_from_base": np.eye(4).tolist(), "tcp_from_link": [np.eye(4).tolist(), np.eye(4).tolist()],
            "fixed_joints": {"lifting_joint": 0.25} if intern else {},
        }

    def test_source_specific_fk_and_explicit_transforms(self):
        for name, family, setting in (
            ("horizon_giga_piper", "agilex", "horizon_piper_435_low_shanghai"),
            ("table30v2_aloha", "table30v2", "aloha"),
            ("interna1_agile_split_aloha", "interna1", "interna1_agile_split_aloha"),
            ("robotwin2_0_piper", "robotwin", "piper"),
        ):
            with self.subTest(name=name):
                config = self.contract(name)
                config["common_from_base"][1][3] = 0.3
                config["tcp_from_link"][0][0][3] = 0.2
                fk = PiperFK(config, family, name, setting)
                joints = np.zeros((2, 14), np.float32)
                joints[:, [6, 13]] = [50, 100]
                valid = np.ones_like(joints, dtype=bool)
                valid[1] = False
                semantics = ("absolute_observed_joint_target_with_master_gripper"
                             if config["gripper_source"] == "master" else "absolute_observed_joint_target")
                output, mask = fk.convert(joints, valid, semantics)
                z = 0.25 if family == "interna1" else 0
                np.testing.assert_allclose(output[0, :3], [0.9, 0.3, z], atol=1e-6)
                np.testing.assert_allclose(output[0, 7:10], [0.7, 0.3, z], atol=1e-6)
                np.testing.assert_allclose(output[0, [6, 13]], [.25, .5])
                self.assertEqual(tuple(output.shape), (2, 14))
                self.assertTrue(mask[0].all())
                self.assertFalse(mask[1].any())
                self.assertTrue((output[1] == 0).all())
                with self.assertRaisesRegex(ValueError, "gripper source"):
                    fk.convert(joints, valid, "not_the_same_semantics")

    def test_contract_rejects_unverified_shapes_asset_and_setting(self):
        name, family, setting = "interna1_agile_split_aloha", "interna1", "interna1_agile_split_aloha"
        config = self.contract(name)
        with self.assertRaisesRegex(ValueError, "fixed joints"):
            validate_piper_fk_config({**config, "fixed_joints": {}}, family, name, setting)
        with self.assertRaisesRegex(ValueError, "supported combination"):
            validate_piper_fk_config(config, family, name, "different")
        bad = np.eye(4)
        bad[0, 0] = 2
        with self.assertRaisesRegex(ValueError, "rigid transform"):
            validate_piper_fk_config({**config, "common_from_base": bad.tolist()}, family, name, setting)
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            PiperFK({**config, "urdf_sha256": "0" * 64}, family, name, setting)

    def test_fk_rotation_invalid_values_and_gripper_bounds(self):
        name, family, setting = "horizon_giga_piper", "agilex", "horizon_piper_435_low_shanghai"
        fk = PiperFK(self.contract(name), family, name, setting)
        joints = np.zeros((3, 14), np.float32)
        joints[0, 0] = np.pi / 2
        joints[0, 7] = -np.pi
        joints[1, 0] = np.nan
        mask = np.ones_like(joints, dtype=bool)
        output, valid = fk.convert(joints, mask, "absolute_observed_joint_target_with_master_gripper")
        np.testing.assert_allclose(Rotation.from_rotvec(output[0, 3:6]).as_matrix(),
                                   Rotation.from_euler("z", np.pi / 2).as_matrix(), atol=1e-6)
        np.testing.assert_allclose(Rotation.from_rotvec(output[0, 10:13]).as_matrix(),
                                   Rotation.from_euler("z", -np.pi).as_matrix(), atol=1e-6)
        self.assertFalse(valid[1].any())
        self.assertTrue((output[1] == 0).all())
        joints[2, 6] = 201
        with self.assertRaisesRegex(ValueError, "outside"):
            fk.convert(joints, mask, "absolute_observed_joint_target_with_master_gripper")

    def test_adapter_episode_window_and_clean_only(self):
        name, family, setting = "horizon_giga_piper", "agilex", "horizon_piper_435_low_shanghai"
        pack = self.root / "train" / "pack"
        native = write_hwm_pack(pack, family, shard_size=2)
        source = {"name": name, "options": {"family": family, "setting_type": setting},
                  "primary_camera": "top", "split": "train", "paths": [str(pack)],
                  "max_episodes": 1, "action_conversion": self.contract(name)}
        adapter = HWMTrajectoryAdapter()
        self.addCleanup(adapter.close)
        adapter.configure(source)
        ref = adapter.discover(source)[0]
        episode = adapter.read_episode(ref)
        self.assertEqual(episode.action_fields, EEF_FIELDS)
        np.testing.assert_array_equal(episode.observations["observation/robot_state/joint_positions"], native)
        for steps in ((), (-1, -1), (5, 0, 2, 2, -1, 3)):
            expected, actual = EpisodeWindow.from_episode(episode, steps), adapter.read_window(ref, steps)
            np.testing.assert_allclose(actual.action_targets, expected.action_targets, atol=1e-6)
            np.testing.assert_array_equal(actual.action_valid, expected.action_valid)
            self.assertEqual(actual.action_semantics, expected.action_semantics)
        source["action_conversion"]["common_from_base"][0][3] = 0.4
        unchanged = adapter.read_episode(ref)
        np.testing.assert_allclose(unchanged.action_targets, episode.action_targets)
        adapter.configure(source)
        changed = adapter.read_episode(ref)
        np.testing.assert_allclose(changed.action_targets[:, [0, 7]],
                                   episode.action_targets[:, [0, 7]] + 0.4, atol=1e-6)
        robotwin = {**source, "name": "robotwin2_0_piper",
                    "options": {"family": "robotwin", "setting_type": "piper"},
                    "action_conversion": self.contract("robotwin2_0_piper")}
        adapter.configure(robotwin)
        with self.assertRaisesRegex(ValueError, "only accepts the RoboTwin clean pack"):
            adapter._convert_eef(ref, None, np.zeros((1, 14)), np.ones((1, 14), bool),
                                 "absolute_observed_joint_target")

    def test_pack_uuid_catalog_and_tasks_do_not_collapse_raw_uuids(self):
        packs = [self.root / "train" / f"pack{i}" for i in range(2)]
        for pack in packs:
            write_hwm_pack(pack, "agilex")
        config = {"version": 1, "name": "giga_fixture", "adapter": "hwm_lmdb",
                  "options": {"family": "agilex", "identity_policy": "pack_uuid"},
                  "primary_camera": "top", "catalog": str(self.root / "catalog.sqlite"),
                  "splits": {"train": {"patterns": [str(p) for p in packs]}},
                  "normalization": {"mode": "deferred"}}
        report = scan_catalog(config, self.root / "scan")
        self.assertEqual(report["splits"]["train"]["eligible_episodes"], 2)
        self.assertEqual(report["duplicate_uuid_rows_excluded"], 0)
        dataset = CatalogEpisodes(config, "train")
        self.addCleanup(dataset.close)
        self.assertEqual(dataset[0].ref.uuid, dataset[1].ref.uuid)
        rules = [TaskRule(name="action_policy", horizon=2)]
        tasks = TrajectoryTaskDataset(dataset, dataset.sources, rules, ["top"], image_size=8)
        ids = {tasks[index]["episode_id"] for index in range(len(tasks))}
        self.assertEqual(len(ids), 2)
        self.assertTrue(all(value.endswith(":episode") for value in ids))
        dataset.close()
        legacy = {**config, "catalog": str(self.root / "legacy.sqlite"),
                  "options": {"family": "agilex"}}
        old_report = scan_catalog(legacy, self.root / "legacy-scan")
        self.assertEqual(old_report["duplicate_uuid_rows_excluded"], 2)
        env = lmdb.open(str(packs[0] / "index"))
        with env.begin(write=True) as txn:
            txn.put(b"1", txn.get(b"0"))
            txn.put(b"__len__", pickle.dumps(2, protocol=4))
        env.close()
        modified = {**config, "catalog": str(self.root / "same-pack.sqlite")}
        same_pack = scan_catalog(modified, self.root / "same-pack-scan")
        self.assertEqual(same_pack["duplicate_uuid_rows_excluded"], 2)
        self.assertEqual(same_pack["splits"]["train"]["eligible_episodes"], 1)


if __name__ == "__main__":
    unittest.main()
