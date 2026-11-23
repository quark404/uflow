"""HWM Piper camera-frame conversion tests. Last modified: 2026-11-23."""

import hashlib
import json
import os
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import lmdb
import numpy as np
import torch
import yaml

from juice.dataloader.common.lmdb_reader import unpack
from juice.dataloader.trajectory.catalog import scan_catalog
from juice.dataloader.trajectory.collection import scan_collection
from juice.dataloader.trajectory.tasks import build_task_dataset
from juice.dataloader.trajectory.common.hwm import HWMTrajectoryAdapter
from juice.dataloader.trajectory.piper.ego import CAMERAS, ROBOTWIN_BASE_TO_WORLD, camera_from_base
from juice.dataloader.trajectory.piper.fk import FK_SOURCES, HWM_URDF_SHA256, hwm_tcp_normalization, validate_conversion
from juice.dataloader.trajectory.common.schema import EpisodeRef
from juice.dataloader.trajectory.common.storage import HWMStore
from juice.model.backbone import MMRiT, MMRiTConfig
from juice.training.checkpoint import check_trajectory_resume
from juice.training.config import TrainConfig
from juice.dataloader.trajectory.loader import (
    TrajectoryStream, encode_prepared_trajectory_batch, prepare_trajectory_batch, validate_training_sources,
)
from juice.training.objectives.vla import TASKS, vla_flow_loss
from tests.helpers.trajectories import FakeImageEncoder, FakeTextEncoder, write_hwm_pack
from tests.dataloader.trajectory.test_piper_fk import synthetic_urdf


def ego_config(path, grip):
    return {
        "type": "hwm_piper_ego_v1", "frame": "hwm_ego_camera", "gripper_source": grip,
        "calibration_provenance": "test_only", "urdf_path": str(path),
        "urdf_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


class HWMEgoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.urdf = self.root / "piper.urdf"
        self.urdf.write_text(synthetic_urdf())
        patched = patch.dict(HWM_URDF_SHA256, {"agilex": hashlib.sha256(self.urdf.read_bytes()).hexdigest()})
        patched.start()
        self.addCleanup(patched.stop)
        self.pack = self.root / "train" / "pack"
        raw = write_hwm_pack(self.pack, "agilex", shard_size=3)
        raw = raw / 100
        self.master = raw + 0.02
        matrices = np.tile(np.eye(4), (6, 1, 1))
        matrices[:, 0, 3] = np.arange(6)
        with lmdb.open(str(self.pack / "meta")) as environment:
            with environment.begin(write=True) as transaction:
                transaction.put(b"episode/extrinsic", pickle.dumps({"front": matrices}))
                for shard in range(2):
                    for field, values in (("joint_positions", raw), ("master_joint_positions", self.master)):
                        key = f"episode/{shard}/observation/robot_state/{field}"
                        transaction.put(key.encode(), pickle.dumps(values[shard * 3:(shard + 1) * 3]))
        self.conversion = ego_config(self.urdf, "master")
        self.source = {
            "version": 1, "name": "horizon_agilex_piper", "adapter": "hwm_lmdb", "split": "train",
            "options": {"family": "agilex", "setting_type": "horizon_agilex_piper"},
            "primary_camera": "top", "paths": [str(self.pack)], "max_episodes": 1,
            "action_conversion": self.conversion,
            "normalization": hwm_tcp_normalization(self.conversion, "agilex", "horizon_agilex_piper",
                                                    "horizon_agilex_piper"),
        }
        self.adapter = HWMTrajectoryAdapter()
        self.ref = self.adapter.discover(self.source)[0]
        self.addCleanup(self.adapter.close)

    def test_anchor_frame_and_hwm_shard_padding(self):
        episode = self.adapter.read_episode(self.ref)
        window = self.adapter.read_window(self.ref, (2, 3), anchor=1)
        self.assertEqual(episode.metadata["camera_anchor"], "each_observation_step_for_episode_validation")
        self.assertEqual(window.metadata["camera_anchor"], 1)
        # HWM reads only this shard when remaining shard size equals pred_steps.
        self.assertTrue(window.action_valid[0].all())
        self.assertFalse(window.action_valid[1].any())
        self.assertAlmostEqual(episode.action_targets[2, 1] - window.action_targets[0, 1], 1, places=5)
        np.testing.assert_allclose(window.action_targets[0, [0, 8]], self.master[2, [6, 13]])
        moving_camera = self.adapter.read_window(self.ref, (3, 4), anchor=2)
        np.testing.assert_allclose(episode.action_targets[[3, 4], 1] - moving_camera.action_targets[:, 1],
                                   [1, 2], atol=1e-5)
        with self.assertRaisesRegex(ValueError, "current image anchor"):
            self.adapter.read_window(self.ref, (2, 3))
        with self.assertRaisesRegex(ValueError, "consecutive"):
            self.adapter.read_window(self.ref, (3, 2), anchor=1)

    def test_inline_catalog_and_collection_train_windows_use_anchor(self):
        cfg = {"version": 1, "sources": [self.source], "cameras": ["top"], "image_size": 8,
               "tasks": [{"name": "action_policy", "horizon": 2}]}
        task = self.root / "task.yaml"
        task.write_text(yaml.safe_dump(cfg))
        dataset = build_task_dataset(task)
        self.addCleanup(dataset.close)
        sample = dataset[1]
        self.assertEqual(sample["anchor_step"], 1)
        self.assertEqual(sample["action_steps"], (2, -1))
        self.assertEqual(sample["action_metadata"]["camera_anchor"], 1)
        expected = self.adapter.read_window(self.ref, (2, 3), anchor=1)
        np.testing.assert_allclose(sample["target"]["action"].numpy(), expected.action_targets)
        np.testing.assert_array_equal(sample["target"]["action_mask"].numpy(), expected.action_valid)
        source = {key: value for key, value in self.source.items() if key not in ("split", "paths", "max_episodes")}
        source.update(catalog=str(self.root / "catalog.sqlite"), splits={"train": {"patterns": [str(self.pack)]}})
        scan_catalog(source, self.root / "scan")
        source_path = self.root / "source.yaml"
        source_path.write_text(yaml.safe_dump(source))
        cfg.pop("sources")
        cfg["episode_config"] = str(source_path)
        task.write_text(yaml.safe_dump(cfg))
        catalog_dataset = build_task_dataset(task)
        self.addCleanup(catalog_dataset.close)
        catalog_sample = catalog_dataset[1]
        np.testing.assert_allclose(catalog_sample["target"]["action"].numpy(), expected.action_targets)
        self.assertEqual(catalog_sample["action_metadata"]["camera_anchor"], 1)
        inventory = {"sources": {self.source["name"]: {
            "dataset_type": "agilex", "setting_type": "horizon_agilex_piper", "path_patterns": [str(self.pack)],
        }}}
        (self.root / "inventory.json").write_text(json.dumps(inventory))
        collection = self.root / "collection.yaml"
        collection.write_text(yaml.safe_dump({
            "version": 1, "kind": "collection", "inventory": "inventory.json",
            "catalog_root": str(self.root / "catalogs"),
            "overrides": {self.source["name"]: {"action_conversion": self.conversion,
                                                "normalization": self.source["normalization"]}},
        }))
        scan_collection(collection, self.root / "collection-scan", workers=1)
        cfg["episode_config"] = str(collection)
        task.write_text(yaml.safe_dump(cfg))
        collection_dataset = build_task_dataset(task)
        self.addCleanup(collection_dataset.close)
        collection_sample = collection_dataset[1]
        np.testing.assert_allclose(collection_sample["target"]["action"].numpy(), expected.action_targets)
        np.testing.assert_array_equal(collection_sample["target"]["action_mask"].numpy(), expected.action_valid)
        self.assertEqual(collection_sample["action_metadata"]["camera_anchor"], 1)

    def test_hwm_shard_boundaries_do_not_create_empty_or_misaligned_samples(self):
        task = self.root / "task.yaml"
        cfg = {"version": 1, "sources": [self.source], "cameras": ["top"], "image_size": 8,
               "tasks": [{"name": "action_policy", "horizon": 1}]}
        task.write_text(yaml.safe_dump(cfg))
        dataset = build_task_dataset(task)
        self.addCleanup(dataset.close)
        self.assertNotIn(2, [dataset.task_reference(i).anchor for i in range(len(dataset))])
        cfg["tasks"] = [{"name": "world_model", "horizon": 2}]
        task.write_text(yaml.safe_dump(cfg))
        world = build_task_dataset(task)
        self.addCleanup(world.close)
        self.assertNotIn(1, [world.task_reference(i).anchor for i in range(len(world))])
        cfg["tasks"] = [{"name": "action_policy", "horizon": 4}]
        task.write_text(yaml.safe_dump(cfg))
        with self.assertRaisesRegex(ValueError, "horizon cannot exceed"):
            build_task_dataset(task)

    def test_training_forward_backward(self):
        task = self.root / "train.yaml"
        task.write_text(yaml.safe_dump({
            "version": 1, "sources": [self.source], "cameras": ["top"], "image_size": 8,
            "tasks": [{"name": "action_policy", "horizon": 2}],
        }))
        validate_training_sources(task, "hwm_affine")
        train = TrainConfig(run_name="hwm_ego_test", trajectory_config=str(task), image_size=8,
                            action_dim=16, action_mode="fixed", action_normalization="hwm_affine",
                            action_horizon=2, text_canvas=8, num_workers=0, micro_batch_size=1,
                            vla_tasks={"action_policy": 1.0})
        stream = TrajectoryStream(train, 0, 1, 0)
        self.addCleanup(stream.dataset.close)
        item = next(iter(stream))
        self.assertEqual(item["action_metadata"]["camera_anchor"], item["anchor_step"])
        prepared = prepare_trajectory_batch([item], train, FakeTextEncoder().tokenizer)
        batch = encode_prepared_trajectory_batch(prepared, "cpu", FakeImageEncoder(), FakeTextEncoder())
        model = MMRiT(MMRiTConfig(image_latent_dim=1152, image_grid=16, text_dim=512,
                                  text_bottleneck_dim=4, hidden_size=16, depth=1,
                                  text_preamble_depth=1, num_heads=2, head_dim=8,
                                  time_tokens=1, action_dim=16, num_objectives=len(TASKS)))
        loss, _ = vla_flow_loss(model, batch, train)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_resume_rejects_changed_normalization_or_ego_horizon(self):
        cfg = TrainConfig(run_name="resume", action_dim=16, action_horizon=48,
                          action_normalization="hwm_affine")
        contracts = {self.source["name"]: self.source["normalization"]}
        payload = {"trajectory_normalization": contracts, "config": cfg.to_dict()}
        check_trajectory_resume(cfg, payload, contracts)
        with self.assertRaisesRegex(ValueError, "normalization"):
            check_trajectory_resume(cfg, {**payload, "trajectory_normalization": {}}, contracts)
        with self.assertRaisesRegex(ValueError, "action_horizon mismatch"):
            check_trajectory_resume(cfg, {**payload, "config": {**payload["config"], "action_horizon": 16}}, contracts)
        with self.assertRaisesRegex(ValueError, "recorded action_horizon"):
            check_trajectory_resume(cfg, {**payload, "config": {}}, contracts)
        legacy = {"source": {"provenance": "existing bounded profile"}}
        check_trajectory_resume(cfg, {"trajectory_normalization": legacy}, legacy)

    def test_incompatible_resume_fails_before_cuda_or_loader(self):
        from juice.training.engine import train

        cfg = TrainConfig(run_name="resume", trajectory_config="not_read.yaml", action_dim=16,
                          action_horizon=48, action_normalization="hwm_affine",
                          batch_size=1, micro_batch_size=1, grad_accum_steps=1)
        contracts = {self.source["name"]: self.source["normalization"]}
        payload = {"step": 1, "model": {}, "trajectory_normalization": contracts, "config": {"action_horizon": 16},
                   "architecture": MMRiTConfig(action_dim=16, action_normalization="hwm_affine").to_dict()}
        with patch.dict(os.environ, {}, clear=True), \
                patch("juice.training.engine.torch.load", return_value=payload), \
                patch("juice.dataloader.trajectory.loader.validate_training_sources", return_value=contracts), \
                patch("torch.cuda.set_device") as cuda, \
                patch("juice.dataloader.vqa.webdataset.make_loader") as loader:
            with self.assertRaisesRegex(ValueError, "action_horizon mismatch"):
                train(cfg, resume="checkpoint.pt")
            cuda.assert_not_called()
            loader.assert_not_called()

    def test_mixed_ego_sources_share_training_contract(self):
        digest = hashlib.sha256(self.urdf.read_bytes()).hexdigest()
        with patch.dict(HWM_URDF_SHA256, {"robotwin": digest}):
            pack = self.root / "train" / "aloha_piper_27tasks_clean_200"
            write_hwm_pack(pack, "robotwin")
            with lmdb.open(str(pack / "meta")) as environment:
                with environment.begin(write=True) as transaction:
                    transaction.put(b"episode/extrinsic", pickle.dumps({"head_camera": np.eye(4)[:3]}))
            conversion = ego_config(self.urdf, "observed")
            robotwin = {
                "version": 1, "name": "robotwin2_0_piper", "adapter": "hwm_lmdb", "split": "train",
                "options": {"family": "robotwin", "setting_type": "piper"}, "primary_camera": "top",
                "paths": [str(pack)], "max_episodes": 1, "action_conversion": conversion,
                "normalization": hwm_tcp_normalization(conversion, "robotwin", "robotwin2_0_piper", "piper"),
            }
            task = self.root / "mixed.yaml"
            cfg = {"version": 1, "sources": [self.source, robotwin], "cameras": ["top"], "image_size": 8,
                   "tasks": [{"name": "action_policy", "horizon": 2}]}
            task.write_text(yaml.safe_dump(cfg))
            validate_training_sources(task, "hwm_affine")
            train = TrainConfig(run_name="mixed_ego_test", trajectory_config=str(task), image_size=8,
                                action_dim=16, action_mode="fixed", action_normalization="hwm_affine",
                                action_horizon=2, text_canvas=8, num_workers=0, micro_batch_size=2,
                                vla_tasks={"action_policy": 1.0})
            stream = TrajectoryStream(train, 0, 1, 0)
            self.addCleanup(stream.dataset.close)
            samples = [stream.dataset[0], stream.dataset[len(stream.dataset) - 1]]
            self.assertEqual({item["source"] for item in samples}, {"horizon_agilex_piper", "robotwin2_0_piper"})
            self.assertEqual(samples[0]["action_semantics"], samples[1]["action_semantics"])
            for item in samples:
                item["normalization"] = stream.dataset.sources[item["source"]]["normalization"]
            prepared = prepare_trajectory_batch(samples, train, FakeTextEncoder().tokenizer)
            self.assertIsNotNone(prepared)
            # A fixed-frame source must not silently share the ego layout label.
            fixed = dict(self.conversion, type="hwm_piper_tcp_v1", common_from_base=np.eye(4).tolist())
            cfg["sources"][0]["action_conversion"] = fixed
            cfg["sources"][0]["normalization"] = hwm_tcp_normalization(
                fixed, "agilex", "horizon_agilex_piper", "horizon_agilex_piper")
            task.write_text(yaml.safe_dump(cfg))
            with self.assertRaisesRegex(ValueError, "cannot be mixed"):
                validate_training_sources(task, "hwm_affine")

    def test_reject_wrong_camera_and_missing_extrinsics(self):
        source = {**self.source, "options": {**self.source["options"], "camera": "left"}}
        adapter = HWMTrajectoryAdapter()
        self.addCleanup(adapter.close)
        ref = adapter.discover(source)[0]
        with self.assertRaisesRegex(ValueError, "HWM primary camera"):
            adapter.read_metadata(ref)
        with self.assertRaisesRegex(ValueError, "missing HWM ego camera extrinsic"):
            camera_from_base(SimpleNamespace(get=lambda *args: {}), self.ref, "agilex", self.conversion, 0)

    def test_out_of_limit_observation_masks_the_complete_action(self):
        self.adapter.close()
        key = b"episode/0/observation/robot_state/joint_positions"
        with lmdb.open(str(self.pack / "meta")) as environment:
            with environment.begin(write=True) as transaction:
                values = pickle.loads(transaction.get(key))
                values[2, 0] = 3.14
                transaction.put(key, pickle.dumps(values))
        window = self.adapter.read_window(self.ref, (2,), anchor=1)
        self.assertFalse(window.action_valid[0].any())
        self.assertFalse(window.action_targets[0].any())

    def test_table30_does_not_require_a_calibration_hash_match(self):
        conversion = {**ego_config(self.urdf, "observed"), "camera_calibration_path": "/tmp/calibration.json",
                      "camera_calibration_sha256": "0" * 64}
        validate_conversion(conversion, "table30v2", "table30v2_aloha", "aloha")


@unittest.skipUnless(os.environ.get("HWM_ROOT") and os.environ.get("HWM_DATA_BASE"),
                     "requires read-only HWM checkout and dataset assets")
class HWMRealEgoTests(unittest.TestCase):
    def test_sources_against_hwm_camera_sampling_fk_and_stats(self):
        from starVLA.config.holobrain_data_configs import (
            config_agilex_dataset, config_interna1_dataset, config_robotwin_dataset, config_table30v2_dataset,
        )
        from starVLA.dataloader.common.kinematics import MultiArmKinematics
        from starVLA.dataloader.holobrain_dataset.horizon_manipulation.horizon_manipulation_dataset import (
            HorizonManipulationLmdbDataset,
        )
        from starVLA.dataloader.holobrain_dataset.interna1.interna1_lmdb_dataset import InternA1LmdbDataset
        from starVLA.dataloader.holobrain_dataset.horizon_manipulation.lmdb_transforms import (
            CalibrationToExtrinsic, MoveEgoToCam, SimpleStateSampling,
        )
        from starVLA.dataloader.holobrain_dataset.robotwin.lmdb_transforms import (
            MoveEgoToCam as RoboMoveEgoToCam, SimpleStateSampling as RoboSampling,
        )
        from starVLA.dataloader.holobrain_scale_shift import apply_joint_scale_shift

        report_root = Path(__file__).parents[3] / "tests/fixtures/kinematics"
        reports = [json.loads((report_root / name).read_text()) for name in
                   ("piper_20261106_v2.json", "piper_expansion_20261106_v2.json")]
        base = Path(os.environ["HWM_DATA_BASE"])
        urdf_paths = {
            "agilex": "agilex/piper/piper_description_dualarm.pruned.urdf",
            "table30v2": "table30v2/aloha/piper_description_dualarm.pruned.urdf",
            "interna1": "interna1/agile_split_aloha/split_aloha_mid_360_with_piper.sanitized.pruned.urdf",
            "robotwin": "robotwin/piper/robotwin2_dual_arm_piper.pruned.urdf",
        }
        table_path = base / "table30v2/lmdb/default_camera_parameters.json"
        table_calibration = json.loads(table_path.read_bytes())["calibration"]["aloha"]
        store = HWMStore()
        self.addCleanup(store.close)
        for name, (family, setting, starts, tcp, _) in FK_SOURCES.items():
            with self.subTest(source=name):
                entry = next(report["sources"][name]["episodes"][0] for report in reports
                             if name in report["sources"])
                ref = EpisodeRef(name, "train", entry["pack"], "", entry["uuid"], "pick object", entry["steps"])
                with store.environment(Path(ref.path) / "index").begin() as transaction:
                    key = next(key.decode() for key, payload in transaction.cursor()
                               if key != b"__len__" and unpack(payload).get("uuid") == ref.uuid)
                ref = EpisodeRef(name, "train", ref.path, key, ref.uuid, ref.task, ref.length)
                shard = store.get(Path(ref.path) / "meta", f"{ref.uuid}/num_steps_per_shard", optional=True)
                observed = store.sequence(ref, "observation/robot_state/joint_positions", shard)
                master = (None if family in ("robotwin", "table30v2") else store.sequence(
                    ref, "observation/robot_state/master_joint_positions", shard, optional=True))
                grip = "master" if master is not None else "observed"
                urdf = base / "urdf/urdf_v20260814" / urdf_paths[family]
                config = ego_config(urdf, grip)
                if family == "table30v2":
                    config.update(camera_calibration_path=str(table_path),
                                  camera_calibration_sha256=hashlib.sha256(table_path.read_bytes()).hexdigest())
                sep = "/" if family == "interna1" else "_"
                links = [[f"{side}{sep}link{i}" for i in range(1, 7)] for side in ("left", "right")]
                kwargs = dict(urdf=str(urdf), arm_link_keys=links,
                              arm_joint_id=[list(range(start, start + 6)) for start in starts],
                              finger_keys=[[key] for key in tcp])
                fk = MultiArmKinematics(**kwargs)
                adapter = HWMTrajectoryAdapter()
                adapter.configure({"name": name, "options": {"family": family, "setting_type": setting},
                                   "primary_camera": "top", "action_conversion": config})
                try:
                    episode = adapter.read_episode(ref)
                    self.assertEqual(episode.action_targets.shape, (ref.length, 16))
                    self.assertEqual(episode.metadata["camera_anchor"], "each_observation_step_for_episode_validation")
                    for anchor in (1, min(ref.length // 2, ref.length - 2), ref.length - 2):
                        horizon = 4
                        steps = tuple(i if i < ref.length else -1 for i in range(anchor + 1, anchor + 1 + horizon))
                        actual = adapter.read_window(ref, steps, anchor=anchor)
                        if shard is None:
                            start, stop = 0, ref.length
                        else:
                            start = anchor // shard * shard
                            stop = min(ref.length, start + shard * (1 + (shard - anchor % shard < horizon)))
                        data = {"joint_state": observed[start:stop].copy(), "step_index": anchor - start}
                        if master is not None:
                            data["master_joint_state"] = master[start:stop].copy()
                        if family == "robotwin":
                            data = RoboSampling(hist_steps=1, pred_steps=horizon)(data)
                        else:
                            data = SimpleStateSampling(hist_steps=1, pred_steps=horizon,
                                                       use_master_gripper=grip == "master",
                                                       gripper_indices=[6, 13], static_threshold=0)(data)
                        camera = CAMERAS[name]
                        if family == "agilex":
                            hwm_camera = config_agilex_dataset.dataset_config[setting]["cam_names"][-1]
                        elif family == "table30v2":
                            hwm_camera = config_table30v2_dataset.dataset_config[setting]["cam_names"][-1]
                        elif family == "interna1":
                            hwm_camera = config_interna1_dataset.get_dataset_lmdb_config()[setting]["cam_names"][-1]
                        else:
                            hwm_camera = config_robotwin_dataset.dataset_config[setting]["cam_names"][-1]
                        self.assertEqual(camera, hwm_camera)
                        if family == "table30v2":
                            calib = CalibrationToExtrinsic(calibration=table_calibration,
                                                           cam_ref_links={camera: None}, **kwargs)
                            cam_data = {"hist_joint_state": torch.from_numpy(data["hist_joint_state"]),
                                        "cam_names": [camera], "T_base2world": torch.eye(4)}
                            world2cam = calib(cam_data)["T_world2cam"].numpy()
                        else:
                            extrinsic = store.get(Path(ref.path) / "meta", f"{ref.uuid}/extrinsic")
                            if family in ("agilex", "interna1"):
                                loader = HorizonManipulationLmdbDataset if family == "agilex" else InternA1LmdbDataset
                                fake = SimpleNamespace(meta_lmdbs=[{f"{ref.uuid}/extrinsic": extrinsic}])
                                world2cam = loader.get_extrinsic(fake, 0, {
                                    "uuid": ref.uuid, "cam_names": [camera], "step_index": anchor,
                                })["T_world2cam"]
                            else:
                                matrix = np.asarray(extrinsic[camera])
                                matrix = matrix[anchor] if matrix.ndim == 3 else matrix
                                padded = np.eye(4)
                                padded[:3] = matrix[:3]
                                world2cam = padded[None]
                        base2world = (np.asarray(config_robotwin_dataset.dataset_config["piper"]["T_base2world"])
                                      if family == "robotwin" else np.eye(4))
                        if family == "robotwin":
                            np.testing.assert_array_equal(ROBOTWIN_BASE_TO_WORLD, base2world)
                        mover = RoboMoveEgoToCam() if family == "robotwin" else MoveEgoToCam()
                        transform = mover({"T_world2cam": world2cam, "T_base2world": base2world})["T_base2ego"]
                        np.testing.assert_allclose(camera_from_base(store, ref, family, config, anchor),
                                                   transform, atol=2e-6)
                        pred = torch.tensor(data["pred_joint_state"])
                        expected = fk.joint_state_to_robot_state(pred, torch.tensor(transform, dtype=torch.float32)).numpy()
                        slots = expected[:, [6, 13], :]
                        mask = np.asarray(data["pred_mask"], dtype=bool)
                        np.testing.assert_array_equal(actual.action_valid[:, 0], mask)
                        np.testing.assert_allclose(actual.action_targets[mask].reshape(-1, 2, 8)[..., :4],
                                                   slots[mask, :, :4], atol=3e-6)
                        q = actual.action_targets[mask].reshape(-1, 2, 8)[..., 4:]
                        np.testing.assert_allclose(np.abs((q * slots[mask, :, 4:]).sum(-1)), 1, atol=3e-6)
                        np.testing.assert_allclose(q, slots[mask, :, 4:], atol=3e-6)
                        stats = hwm_tcp_normalization(config, family, name, setting)
                        table = np.ones((14, 2), np.float32)
                        table[:, 1] = 0
                        table[[6, 13], 0] = np.asarray(stats["scale"])[[0, 8]]
                        table[[6, 13], 1] = np.asarray(stats["shift"])[[0, 8]]
                        normalized = apply_joint_scale_shift(expected.reshape(-1, 112), table)
                        from juice.dataloader.trajectory.common.normalization import normalize_action
                        actual_norm = normalize_action(torch.from_numpy(actual.action_targets),
                                                       torch.from_numpy(actual.action_valid), stats).numpy()
                        norm_slots = normalized.reshape(-1, 14, 8)[mask][:, [6, 13]]
                        np.testing.assert_allclose(actual_norm[mask].reshape(-1, 2, 8)[..., :4],
                                                   norm_slots[..., :4], atol=2e-5)
                finally:
                    adapter.close()
