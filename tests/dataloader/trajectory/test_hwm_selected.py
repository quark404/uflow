"""Selected HWM trajectory source contracts. Last modified: 2026-11-19."""

import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import lmdb
import numpy as np
import torch
import yaml

from scripts.data.trajectory.check_hwm import check
from juice.dataloader.trajectory import build_episode_dataset, build_task_dataset
from juice.dataloader.trajectory.catalog import scan_catalog
from juice.dataloader.trajectory.collection import collection_sources
from juice.dataloader.trajectory.common.normalization import (
    denormalize_action, normalize_episode_actions, resolve_normalization,
)
from juice.dataloader.trajectory.common.schema import EpisodeWindow, make_adapter
from juice.training.config import TrainConfig
from juice.dataloader.trajectory.loader import validate_episode, validate_training_sources
from tests.helpers.trajectories import write_hwm_pack


SELECTED_SOURCES = [
    "challenge", "challenge_finetune", "challenge_self_collect", "horizon_grasp_anything",
    "horizon_beijing", "horizon_beijing_piper_x", "horizon_shanghai",
    "horizon_shanghai_fold_clothes", "robotwin1_0", "robotwin2_0",
    "robotwin2_0_piper",
]
ROOT = Path(__file__).resolve().parents[3]


class SelectedHWMTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def source(self, family="robotwin"):
        pack = self.root / "train" / "pack"
        write_hwm_pack(pack, family, shard_size=4)
        return {
            "version": 1, "name": family, "adapter": "hwm_lmdb",
            "options": {"family": family, "index_length_policy": "actual_records"},
            "primary_camera": "top", "catalog": str(self.root / "catalog.sqlite"),
            "splits": {"train": {"patterns": [str(pack)]}},
        }, pack

    def test_actual_record_policy_retains_valid_episodes_and_reports_stale_lengths(self):
        source, pack = self.source()
        for index, (payload, declared) in enumerate(((pickle.dumps(99), 99), (b"1", 1), (None, None))):
            with self.subTest(payload=payload):
                with lmdb.open(str(pack / "index")) as environment:
                    with environment.begin(write=True) as transaction:
                        if payload is None:
                            transaction.delete(b"__len__")
                        else:
                            transaction.put(b"__len__", payload)
                report = scan_catalog(source, self.root / f"scan-{index}", workers=1)
                self.assertEqual(report["pack_failures"], 0)
                self.assertEqual(report["splits"]["train"]["eligible_episodes"], 1)
                self.assertEqual(report["index_length_policy"], "actual_records")
                self.assertEqual(report["index_length_warnings"], 0 if declared == 1 else 1)
                if declared != 1:
                    self.assertEqual(report["index_length_warning_examples"][0]["declared"], declared)
                dataset = build_episode_dataset(source)
                try:
                    self.assertEqual(len(dataset), 1)
                    self.assertEqual(dataset[0].action_targets.shape, (6, 14))
                finally:
                    dataset.close()

    def test_actual_record_policy_still_excludes_invalid_episodes(self):
        source, pack = self.source()
        with lmdb.open(str(pack / "index")) as environment:
            with environment.begin(write=True) as transaction:
                transaction.put(b"1", pickle.dumps({"uuid": "invalid", "num_steps": 1}))
                transaction.put(b"2", b"corrupt")
                transaction.put(b"__len__", pickle.dumps(999))
        report = scan_catalog(source, self.root / "scan")
        self.assertEqual(report["pack_failures"], 0)
        self.assertEqual(report["splits"]["train"]["index_records"], 3)
        self.assertEqual(report["splits"]["train"]["eligible_episodes"], 1)
        self.assertEqual(report["episode_issues"], 2)

    def test_actual_record_policy_handles_empty_pack_without_inventing_episodes(self):
        source, pack = self.source()
        with lmdb.open(str(pack / "index")) as environment:
            with environment.begin(write=True) as transaction:
                transaction.delete(b"0")
                transaction.put(b"__len__", pickle.dumps(58))
        report = scan_catalog(source, self.root / "scan")
        self.assertEqual(report["pack_failures"], 0)
        self.assertEqual(report["splits"]["train"]["pack_statuses"], {"empty": 1})
        self.assertEqual(report["splits"]["train"]["eligible_episodes"], 0)
        self.assertEqual(report["index_length_warnings"], 1)

    def test_default_length_check_stays_strict_and_unknown_policy_is_rejected(self):
        source, pack = self.source()
        source["options"].pop("index_length_policy")
        with lmdb.open(str(pack / "index")) as environment:
            with environment.begin(write=True) as transaction:
                transaction.put(b"__len__", pickle.dumps(99))
        self.assertEqual(scan_catalog(source, self.root / "strict")["pack_failures"], 1)
        source["options"]["index_length_policy"] = "ignore_everything"
        with self.assertRaisesRegex(ValueError, "index_length_policy"):
            make_adapter("hwm_lmdb", source)

    def test_hwm_profiles_roundtrip_and_pass_padded_training_contract(self):
        for family, profile in (
            ("agilex", "agilex_hwm_min_max"), ("robotwin", "robotwin_aloha_v1_hwm_min_max"),
            ("robotwin", "robotwin_aloha_v2_hwm_min_max"), ("robotwin", "robotwin_piper_hwm_min_max"),
        ):
            with self.subTest(profile=profile):
                directory = self.root / profile
                write_hwm_pack(directory, family, identity=profile)
                source = {"name": profile, "adapter": "hwm_lmdb", "options": {"family": family},
                          "split": "train", "paths": [str(directory)], "max_episodes": 1,
                          "normalization": {"mode": "hwm_affine", "profile": profile}}
                adapter = make_adapter("hwm_lmdb", source)
                try:
                    episode = adapter.read_episode(adapter.discover(source)[0])
                    original = episode.action_targets.copy()
                    normalized = normalize_episode_actions(episode, source["normalization"])
                    restored = denormalize_action(torch.from_numpy(normalized), source["normalization"])
                    np.testing.assert_allclose(restored.numpy(), original, rtol=1e-5, atol=1e-5)
                    np.testing.assert_array_equal(episode.action_targets, original)
                    cfg = TrainConfig(run_name="hwm", action_dim=32, action_mode="padded",
                                      action_normalization="hwm_affine")
                    validate_episode(episode, cfg, {profile: source}, {})
                    resolved = resolve_normalization(source["normalization"])
                    self.assertEqual(len(resolved["scale"]), 14)
                    expected_gripper = {
                        "agilex_hwm_min_max": (0.03857, 0.036329999999999994),
                        "robotwin_aloha_v1_hwm_min_max": (0.0325, 0.0125),
                        "robotwin_aloha_v2_hwm_min_max": (0.5, 0.5),
                        "robotwin_piper_hwm_min_max": (0.5, 0.5),
                    }[profile]
                    self.assertEqual((resolved["scale"][6], resolved["shift"][6]), expected_gripper)
                    self.assertEqual(resolved["provenance"]["normalization_method"], "min_max")
                    resolved["scale"][0] = 999
                    self.assertNotEqual(resolve_normalization(source["normalization"])["scale"][0], 999)
                finally:
                    adapter.close()

    def test_runtime_window_matches_episode_without_reading_unrequested_shards(self):
        for family in ("robotwin", "agilex"):
            for shard_size in (None, 4):
                with self.subTest(family=family, shard_size=shard_size):
                    pack = self.root / f"{family}-{shard_size}"
                    write_hwm_pack(pack, family, identity=family, shard_size=shard_size)
                    source = {"name": family, "options": {"family": family}, "split": "train",
                              "paths": [str(pack)], "max_episodes": 1}
                    adapter = make_adapter("hwm_lmdb", source)
                    try:
                        reference = adapter.discover(source)[0]
                        episode = adapter.read_episode(reference)
                        for steps in ((5, 4, 5, -1), (1, 2), ()):
                            expected = EpisodeWindow.from_episode(episode, steps)
                            with patch.object(adapter, "read_episode", side_effect=AssertionError("full read")):
                                actual = adapter.read_window(reference, steps)
                            np.testing.assert_array_equal(actual.action_targets, expected.action_targets)
                            np.testing.assert_array_equal(actual.action_valid, expected.action_valid)
                            self.assertEqual(actual.action_fields, expected.action_fields)
                            self.assertEqual(actual.action_semantics, expected.action_semantics)
                        if shard_size:
                            with patch.object(adapter.store, "get", wraps=adapter.store.get) as reader:
                                adapter.read_window(reference, (4, 5))
                            self.assertFalse(any("/0/observation/" in call.args[1] for call in reader.call_args_list))
                        with self.assertRaisesRegex(ValueError, "action steps"):
                            adapter.read_window(reference, (reference.length,))
                    finally:
                        adapter.close()

    def test_agilex_without_master_uses_observed_gripper_contract(self):
        source, pack = self.source("agilex")
        with lmdb.open(str(pack / "meta")) as environment:
            with environment.begin(write=True) as transaction:
                for shard in (0, 1):
                    transaction.delete(f"episode/{shard}/observation/robot_state/master_joint_positions".encode())
        source["normalization"] = {"mode": "hwm_affine", "profile": "agilex_observed_hwm_min_max"}
        inline = {**source, "split": "train", "paths": [str(pack)], "max_episodes": 1}
        adapter = make_adapter("hwm_lmdb", inline)
        try:
            reference = adapter.discover(inline)[0]
            episode = adapter.read_episode(reference)
            self.assertEqual(episode.action_semantics, "absolute_observed_joint_target")
            normalized = normalize_episode_actions(episode, source["normalization"])
            self.assertTrue(np.isfinite(normalized).all())
            window = adapter.read_window(reference, (4, 5))
            self.assertEqual(window.action_semantics, episode.action_semantics)
            np.testing.assert_array_equal(window.action_targets, episode.action_targets[4:6])
        finally:
            adapter.close()

    def test_robotwin_language_uses_native_then_hwm_default_not_generic_invention(self):
        source, pack = self.source()
        cases = (
            ("block_hammer_beat", None, "Hit the block with a hammer.", "hwm_default_instruction"),
            ("unknown_task", "Move the medicine boxes.", "Move the medicine boxes.", "index.instruction"),
            ("unknown_task", None, "unknown_task", "index_or_explicit_prefix_map.task_name"),
        )
        for task, instruction, expected, origin in cases:
            with self.subTest(task=task, instruction=instruction):
                with lmdb.open(str(pack / "meta")) as environment:
                    with environment.begin(write=True) as transaction:
                        transaction.delete(b"episode/instructions")
                with lmdb.open(str(pack / "index")) as environment:
                    with environment.begin(write=True) as transaction:
                        record = {"uuid": "episode", "num_steps": 6, "task_name": task}
                        if instruction:
                            record["instruction"] = instruction
                        transaction.put(b"0", pickle.dumps(record))
                inline = {**source, "split": "train", "paths": [str(pack)], "max_episodes": 1}
                adapter = make_adapter("hwm_lmdb", inline)
                try:
                    header = adapter.read_metadata(adapter.discover(inline)[0])
                    self.assertEqual(header["instruction"], expected)
                    self.assertEqual(header["metadata"]["instruction_origin"], origin)
                finally:
                    adapter.close()

    def test_selected_template_uses_only_requested_sources_and_shared_task_rules(self):
        selected = ROOT / "data/trajectory/sources/hwm_selected.yaml"
        inventory = {"sources": {}}
        for name in SELECTED_SOURCES:
            family = "robotwin" if name.startswith("robotwin") else "agilex"
            pack = self.root / "train" / name
            write_hwm_pack(pack, family, identity=name)
            inventory["sources"][name] = {"dataset_type": family, "path_patterns": [str(pack)]}
        inventory_path = self.root / "inventory.json"
        inventory_path.write_text(json.dumps(inventory))
        config = yaml.safe_load(selected.read_text())
        config["inventory"], config["catalog_root"] = str(inventory_path), str(self.root / "catalogs")
        config_path = self.root / "selected.yaml"
        config_path.write_text(yaml.safe_dump(config))
        _, sources, _ = collection_sources(config_path)
        self.assertEqual([source["name"] for source in sources], SELECTED_SOURCES)
        for source in sources:
            self.assertEqual(scan_catalog(source, self.root / "scan" / source["name"])["pack_failures"], 0)
        tasks = yaml.safe_load((ROOT / "data/trajectory/tasks/hwm_selected.yaml").read_text())
        self.assertNotIn("max_episodes", tasks)
        self.assertNotIn("max_episodes_per_source", tasks)
        tasks["episode_config"] = str(config_path)
        tasks["image_size"] = 8
        for rule in tasks["tasks"]:
            if "horizon" in rule:
                rule["horizon"] = 2
        task_path = self.root / "tasks.yaml"
        task_path.write_text(yaml.safe_dump(tasks))
        self.assertEqual(len(validate_training_sources(task_path, "hwm_affine")), len(SELECTED_SOURCES))
        dataset = build_task_dataset(task_path)
        try:
            self.assertEqual(set(dataset.summary()["episodes_per_source"]), set(SELECTED_SOURCES))
            self.assertEqual(sum(dataset.summary()["episodes_per_source"].values()), len(SELECTED_SOURCES))
            self.assertEqual(set(dataset.counts), {"action_policy", "goal_prediction", "world_model", "joint_va"})
            self.assertEqual(dataset[0]["target"]["action"].shape, (2, 14))
        finally:
            dataset.close()

    def test_real_source_checker_can_validate_normalization_and_runtime_windows(self):
        source, pack = self.source()
        inventory_path = self.root / "inventory.json"
        inventory_path.write_text(json.dumps({"sources": {
            "robotwin": {"dataset_type": "robotwin", "path_patterns": [str(pack)]},
        }}))
        config = {"version": 1, "kind": "collection", "inventory": str(inventory_path),
                  "catalog_root": str(self.root / "catalogs"),
                  "normalization": {"mode": "hwm_affine", "profile": "robotwin_aloha_v2_hwm_min_max"}}
        config_path = self.root / "sources.yaml"
        config_path.write_text(yaml.safe_dump(config))
        report = check(config_path, self.root / "check.json", training_contract=True, horizon=2)
        self.assertEqual(report["summary"]["passed"], 1)
        self.assertFalse(report["training_run"])
        evidence = report["sources"]["robotwin"]["episodes"][0]["training_contract"]
        self.assertTrue(evidence["runtime_window_matches_full_episode"])
        self.assertEqual(evidence["native_action_dim"], 14)
        self.assertEqual(evidence["model_action_dim"], 32)
        self.assertEqual(evidence["action_horizon"], 2)


if __name__ == "__main__":
    unittest.main()
