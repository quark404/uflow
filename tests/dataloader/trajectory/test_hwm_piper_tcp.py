import hashlib
import importlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation

from juice.dataloader.common.lmdb_reader import unpack
from juice.dataloader.trajectory.catalog import CatalogEpisodes, scan_catalog
from juice.dataloader.trajectory.common.hwm import HWMTrajectoryAdapter
from juice.dataloader.trajectory.common.normalization import denormalize_action, normalize_action
from juice.dataloader.trajectory.piper.eef import HWM_TCP_FIELDS
from juice.dataloader.trajectory.piper.fk import FK_SOURCES, HWM_URDF_SHA256, PiperFK, hwm_tcp_normalization
from juice.dataloader.trajectory.common.schema import EpisodeRef, EpisodeWindow
from juice.dataloader.trajectory.common.storage import HWMStore
from juice.model.backbone import MMRiT, MMRiTConfig
from juice.training.config import TrainConfig
from juice.dataloader.trajectory.loader import (
    TrajectoryStream, encode_prepared_trajectory_batch, prepare_trajectory_batch, validate_training_sources,
)
from juice.training.objectives.vla import TASKS, vla_flow_loss
from tests.helpers.trajectories import FakeImageEncoder, FakeTextEncoder, write_hwm_pack
from tests.dataloader.trajectory.test_piper_fk import synthetic_urdf


def contract(urdf, grip="master", frame="base", transform=None):
    return {
        "type": "hwm_piper_tcp_v1", "frame": frame, "gripper_source": grip,
        "calibration_provenance": "test_only",
        "urdf_path": str(urdf), "urdf_sha256": hashlib.sha256(urdf.read_bytes()).hexdigest(),
        "common_from_base": (np.eye(4) if transform is None else transform).tolist(),
    }


class HWMTCPTests(unittest.TestCase):
    def setUp(self):
        simple = hashlib.sha256(synthetic_urdf().encode()).hexdigest()
        intern = hashlib.sha256(synthetic_urdf(True).encode()).hexdigest()
        patched = patch.dict(HWM_URDF_SHA256, {family: intern if family == "interna1" else simple
                                               for family in HWM_URDF_SHA256})
        patched.start()
        self.addCleanup(patched.stop)

    def test_synthetic_source_profiles_and_masks(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, (family, setting, _, _, _) in FK_SOURCES.items():
                with self.subTest(source=name):
                    path = Path(tmp) / (name + ".urdf")
                    path.write_text(synthetic_urdf(family == "interna1"))
                    grip = "observed" if family in ("robotwin", "table30v2") else "master"
                    config = contract(path, grip)
                    with self.assertRaisesRegex(ValueError, "pinned HWM URDF"):
                        PiperFK({**config, "urdf_sha256": "0" * 64}, family, name, setting)
                    fk = PiperFK(config, family, name, setting)
                    joints = np.zeros((2, 14), np.float32)
                    joints[0, [0, 7, 6, 13]] = [np.pi / 2, -np.pi / 2, 0.02, 0.04]
                    mask = np.ones_like(joints, bool)
                    mask[1] = False
                    semantics = ("absolute_observed_joint_target_with_master_gripper" if grip == "master"
                                 else "absolute_observed_joint_target")
                    values, valid = fk.convert(joints, mask, semantics)
                    self.assertEqual(values.shape, (2, 16))
                    np.testing.assert_allclose(values[0, [0, 8]], [0.02, 0.04])
                    for arm, angle in enumerate((np.pi / 2, -np.pi / 2)):
                        q = values[0, arm * 8 + 4:arm * 8 + 8]
                        self.assertGreaterEqual(q[0], 0)
                        np.testing.assert_allclose(Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix(),
                                                   Rotation.from_euler("z", angle).as_matrix(), atol=1e-6)
                    self.assertTrue(valid[0].all())
                    self.assertFalse(valid[1].any())
                    self.assertFalse(values[1].any())
                    with self.assertRaisesRegex(ValueError, "gripper source"):
                        fk.convert(joints, mask, "wrong")
                    stats = hwm_tcp_normalization(config, family, name, setting)
                    self.assertEqual(tuple(stats["fields"]), HWM_TCP_FIELDS)
                    self.assertEqual(stats["scale"][1:8], [1.] * 7)
                    self.assertEqual(stats["shift"][9:16], [0.] * 7)
                    v = torch.from_numpy(values)
                    m = torch.from_numpy(valid)
                    normalized = normalize_action(v, m, stats)
                    torch.testing.assert_close(denormalize_action(normalized, stats)[0], v[0])

    def test_catalog_window_and_training_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "piper.urdf"
            path.write_text(synthetic_urdf())
            config = contract(path)
            pack = root / "train" / "pack"
            write_hwm_pack(pack, "agilex", shard_size=2)
            source = {
                "version": 1, "name": "horizon_beijing", "adapter": "hwm_lmdb",
                "options": {"family": "agilex", "setting_type": "horizon_piper_435_low_beijing"},
                "primary_camera": "top", "catalog": str(root / "catalog.sqlite"),
                "splits": {"train": {"patterns": [str(pack)]}},
                "action_conversion": config,
                "normalization": hwm_tcp_normalization(config, "agilex", "horizon_beijing",
                                                         "horizon_piper_435_low_beijing"),
            }
            scan_catalog(source, root / "scan")
            source_path = root / "source.yaml"
            source_path.write_text(yaml.safe_dump(source))
            task = root / "task.yaml"
            task.write_text(yaml.safe_dump({"version": 1, "episode_config": "source.yaml", "cameras": ["top"],
                                             "image_size": 8, "tasks": [{"name": "action_policy", "horizon": 2}]}))
            validate_training_sources(task, "hwm_affine")
            dataset = CatalogEpisodes(source_path)
            try:
                episode = dataset[0]
                self.assertEqual(episode.action_fields, HWM_TCP_FIELDS)
                self.assertEqual(episode.metadata["gripper_indices"], [0, 8])
                self.assertEqual(episode.metadata["gripper_source"], "master")
                for steps in ((), (-1, -1), (5, 0, 2, 2, -1, 3)):
                    expected = EpisodeWindow.from_episode(episode, steps)
                    actual = dataset.read_window(0, steps)
                    np.testing.assert_allclose(actual.action_targets, expected.action_targets, atol=1e-6)
                    np.testing.assert_array_equal(actual.action_valid, expected.action_valid)
                    self.assertEqual(actual.metadata, expected.metadata)
            finally:
                dataset.close()
            train = TrainConfig(run_name="hwm_tcp_test", trajectory_config=str(task), image_size=8,
                                action_dim=16, action_mode="fixed", action_normalization="hwm_affine",
                                action_horizon=2, text_canvas=8, num_workers=0, micro_batch_size=1,
                                vla_tasks={"action_policy": 1.0})
            stream = TrajectoryStream(train, 0, 1, 0)
            try:
                item = next(iter(stream))
                prepared = prepare_trajectory_batch([item], train, FakeTextEncoder().tokenizer)
                encoded = encode_prepared_trajectory_batch(prepared, "cpu", FakeImageEncoder(), FakeTextEncoder())
                model = MMRiT(MMRiTConfig(image_latent_dim=1152, image_grid=16, text_dim=512,
                                         text_bottleneck_dim=4, hidden_size=16, depth=1,
                                         text_preamble_depth=1, num_heads=2, head_dim=8,
                                         time_tokens=1, action_dim=16, num_objectives=len(TASKS)))
                loss, _ = vla_flow_loss(model, encoded, train)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            finally:
                stream.dataset.close()
            source["normalization"]["scale"][1] = 2.
            source_path.write_text(yaml.safe_dump(source))
            with self.assertRaisesRegex(ValueError, "gripper-only"):
                validate_training_sources(task, "hwm_affine")

    def test_no_false_shared_base_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "piper.urdf"
            path.write_text(synthetic_urdf())
            cfg = contract(path)
            sources = []
            for name, setting in (("horizon_beijing", "horizon_piper_435_low_beijing"),
                                  ("horizon_shanghai", "horizon_piper_435_low_shanghai")):
                sources.append({"name": name, "options": {"family": "agilex", "setting_type": setting},
                                "action_conversion": cfg,
                                "normalization": hwm_tcp_normalization(cfg, "agilex", name, setting)})
            task = root / "task.yaml"
            task.write_text(yaml.safe_dump({"sources": sources}))
            with self.assertRaisesRegex(ValueError, "source-specific base"):
                validate_training_sources(task, "hwm_affine")

    def test_explicit_agilex_observed_override_matches_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "piper.urdf"
            path.write_text(synthetic_urdf())
            pack = root / "train" / "pack"
            raw = write_hwm_pack(pack, "agilex", shard_size=2)
            conversion = contract(path, "observed")
            source = {"name": "horizon_beijing", "options": {
                "family": "agilex", "setting_type": "horizon_piper_435_low_beijing"},
                "primary_camera": "top", "split": "train", "paths": [str(pack)],
                "max_episodes": 1, "action_conversion": conversion}
            adapter = HWMTrajectoryAdapter()
            try:
                ref = adapter.discover(source)[0]
                episode = adapter.read_episode(ref)
                np.testing.assert_allclose(episode.action_targets[:, [0, 8]], raw[:, [6, 13]])
                window = adapter.read_window(ref, (5, 0, -1, 2))
                expected = EpisodeWindow.from_episode(episode, (5, 0, -1, 2))
                np.testing.assert_allclose(window.action_targets, expected.action_targets)
                np.testing.assert_array_equal(window.action_valid, expected.action_valid)
            finally:
                adapter.close()

    def test_explicit_shared_frame_across_sources_in_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "piper.urdf"
            path.write_text(synthetic_urdf())
            sources = []
            for name, family, setting, grip, pack_name in (
                ("horizon_beijing", "agilex", "horizon_piper_435_low_beijing", "master", "beijing"),
                ("robotwin2_0_piper", "robotwin", "piper", "observed", "aloha_piper_27tasks_clean_200"),
            ):
                pack = root / "train" / pack_name
                write_hwm_pack(pack, family)
                conversion = contract(path, grip, "synthetic_shared")
                sources.append({
                    "name": name, "adapter": "hwm_lmdb", "split": "train", "paths": [str(pack)],
                    "max_episodes": 1, "primary_camera": "top",
                    "options": {"family": family, "setting_type": setting},
                    "action_conversion": conversion,
                    "normalization": hwm_tcp_normalization(conversion, family, name, setting),
                })
            task = root / "task.yaml"
            task.write_text(yaml.safe_dump({"version": 1, "sources": sources, "cameras": ["top"],
                                             "image_size": 8, "tasks": [{"name": "action_policy", "horizon": 2}]}))
            train = TrainConfig(run_name="mixed_hwm_tcp_test", trajectory_config=str(task), image_size=8,
                                action_dim=16, action_mode="fixed", action_normalization="hwm_affine",
                                action_horizon=2, text_canvas=8, num_workers=0, micro_batch_size=1,
                                vla_tasks={"action_policy": 1.0})
            stream = TrajectoryStream(train, 0, 1, 0)
            try:
                self.assertEqual(stream.dataset.source_counts, {"horizon_beijing": 1, "robotwin2_0_piper": 1})
                examples = [stream.dataset[index] for index in (0, len(stream.dataset) - 1)]
                self.assertEqual({item["source"] for item in examples}, {"horizon_beijing", "robotwin2_0_piper"})
                self.assertEqual(examples[0]["action_semantics"], examples[1]["action_semantics"])
                self.assertEqual({item["action_metadata"]["gripper_source"] for item in examples},
                                 {"master", "observed"})
                for item in examples:
                    self.assertEqual(tuple(item["target"]["action"].shape), (2, 16))
            finally:
                stream.dataset.close()


@unittest.skipUnless(os.environ.get("HWM_ROOT") and os.environ.get("HWM_DATA_BASE"),
                     "requires read-only HWM checkout and dataset assets")
class HWMRealReferenceTests(unittest.TestCase):
    def test_per_source_against_hwm_fk_and_normalization(self):
        from starVLA.dataloader.common.kinematics import MultiArmKinematics
        from starVLA.dataloader.holobrain_scale_shift import apply_joint_scale_shift

        hwm_configs = {family: importlib.import_module(
            f"starVLA.config.holobrain_data_configs.config_{family}_dataset")
            for family in ("agilex", "table30v2", "interna1", "robotwin")}
        report_root = Path(__file__).parents[3] / "tests/fixtures/kinematics"
        reports = [json.loads((report_root / name).read_text()) for name in
                   ("piper_20261106_v2.json", "piper_expansion_20261106_v2.json")]
        base = Path(os.environ["HWM_DATA_BASE"]) / "urdf/urdf_v20260814"
        urdf_paths = {
            "agilex": "agilex/piper/piper_description_dualarm.pruned.urdf",
            "table30v2": "table30v2/aloha/piper_description_dualarm.pruned.urdf",
            "interna1": "interna1/agile_split_aloha/split_aloha_mid_360_with_piper.sanitized.pruned.urdf",
            "robotwin": "robotwin/piper/robotwin2_dual_arm_piper.pruned.urdf",
        }
        store = HWMStore()
        try:
            for name, (family, setting, starts, tcp, _) in FK_SOURCES.items():
                with self.subTest(source=name):
                    episode = next(report["sources"][name]["episodes"][0] for report in reports
                                   if name in report["sources"])
                    ref = EpisodeRef(name, "train", episode["pack"], "", episode["uuid"], "", episode["steps"])
                    shard = store.get(Path(ref.path) / "meta", f"{ref.uuid}/num_steps_per_shard", optional=True)
                    observed = store.sequence(ref, "observation/robot_state/joint_positions", shard)
                    master = (None if family in ("robotwin", "table30v2") else store.sequence(
                        ref, "observation/robot_state/master_joint_positions", shard, optional=True))
                    indices = np.linspace(0, ref.length - 1, min(32, ref.length), dtype=int)
                    joints = observed[indices].copy()
                    if master is not None:
                        joints[:, [6, 13]] = master[indices][:, [6, 13]]
                    grip = "master" if master is not None else "observed"
                    t = np.eye(4)
                    t[:3, :3] = Rotation.from_euler("xyz", [0.2, -0.3, 0.4]).as_matrix()
                    t[:3, 3] = [0.1, -0.2, 0.3]
                    path = base / urdf_paths[family]
                    config = contract(path, grip, "synthetic_camera", t)
                    with store.environment(Path(ref.path) / "index").begin() as txn:
                        key = next(k.decode() for k, payload in txn.cursor()
                                   if k != b"__len__" and unpack(payload).get("uuid") == ref.uuid)
                    store.close()
                    ref = EpisodeRef(name, "train", ref.path, key, ref.uuid, "diagnostic", ref.length)
                    adapter = HWMTrajectoryAdapter()
                    adapter.configure({"name": name, "options": {"family": family, "setting_type": setting},
                                       "primary_camera": "top", "action_conversion": config})
                    try:
                        window = adapter.read_window(ref, tuple(indices))
                    finally:
                        adapter.close()
                    sep = "/" if family == "interna1" else "_"
                    links = [[f"{side}{sep}link{i}" for i in range(1, 7)] for side in ("left", "right")]
                    hwm = MultiArmKinematics(str(path), links, [list(range(s, s + 6)) for s in starts],
                                             [[key] for key in tcp])
                    expected = hwm.joint_state_to_robot_state(torch.tensor(joints), torch.tensor(t, dtype=torch.float32))
                    values, valid = PiperFK(config, family, name, setting).convert(
                        joints, np.isfinite(joints),
                        "absolute_observed_joint_target_with_master_gripper" if master is not None
                        else "absolute_observed_joint_target")
                    np.testing.assert_allclose(window.action_targets, values, atol=1e-6)
                    np.testing.assert_array_equal(window.action_valid, valid)
                    self.assertTrue(valid.all())
                    expected = expected.numpy()
                    slots = expected[:, [6, 13], :]
                    np.testing.assert_allclose(values.reshape(-1, 2, 8)[..., :4], slots[..., :4], atol=2e-6)
                    actual_q = values.reshape(-1, 2, 8)[..., 4:]
                    np.testing.assert_allclose(np.abs((actual_q * slots[..., 4:]).sum(-1)), 1, atol=2e-6)
                    if family == "agilex":
                        profile = hwm_configs[family].dataset_normalization_config.get(
                            name, hwm_configs[family].default_normalization_config)
                        table = profile["joint_scale_shift"][profile["normalization_method"]]
                    elif family == "interna1":
                        table = hwm_configs[family].ROBOT_PROFILES["AgileX Split Aloha"]["joint_scale_shift"]["min_max"]
                    elif family == "table30v2":
                        table = hwm_configs[family].dataset_config["aloha"]["joint_scale_shift"]["min_max"]
                    else:
                        table = hwm_configs[family].dataset_config["piper"]["joint_scale_shift"]["min_max"]
                    expected_norm = apply_joint_scale_shift(expected.reshape(-1, 112), np.asarray(table, np.float32))
                    expected_norm = expected_norm.reshape(-1, 14, 8)[:, [6, 13], :].reshape(-1, 16)
                    stats = hwm_tcp_normalization(config, family, name, setting)
                    normalized = normalize_action(torch.from_numpy(values), torch.from_numpy(valid), stats).numpy()
                    np.testing.assert_allclose(normalized[:, [0, 8]], expected_norm[:, [0, 8]], atol=2e-5)
                    np.testing.assert_allclose(normalized[:, [1, 2, 3, 9, 10, 11]],
                                               expected_norm[:, [1, 2, 3, 9, 10, 11]], atol=2e-6)
        finally:
            store.close()
