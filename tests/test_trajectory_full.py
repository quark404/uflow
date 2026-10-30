import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import lmdb
import yaml

from data.trajectory_datasets.status import collection_status, main, markdown_status
from juice.data.trajectories import build_episode_dataset, build_task_dataset
from juice.data.trajectories.collection import collection_sources, scan_collection
from juice.data.trajectories.hwm import HWMTrajectoryAdapter
from tests.helpers.trajectories import write_hwm_pack


class FullTrajectoryTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for number in range(3):
            write_hwm_pack(self.root / "train" / "robotwin" / str(number), "robotwin", identity=f"robotwin-{number}")
        for number in range(2):
            write_hwm_pack(self.root / "train" / "droid" / str(number), "droid", identity=f"droid-{number}")
        write_hwm_pack(self.root / "val" / "robotwin" / "0", "robotwin", identity="robotwin-val")
        robotwin = {"dataset_type": "robotwin", "path_patterns": [str(self.root / split / "robotwin" / "*")
                                                                 for split in ("train", "val")]}
        self.inventory = {"sources": {"robotwin": robotwin, "robotwin_alias": robotwin,
                                      "droid": {"dataset_type": "droid", "path_patterns": [str(self.root / "train" / "droid" / "*")]}}}
        (self.root / "inventory.json").write_text(json.dumps(self.inventory))
        self.config = {"version": 1, "kind": "collection", "inventory": "inventory.json",
                       "catalog_root": str(self.root / "catalogs"), "normalization": {"mode": "deferred"}}
        self.collection = self.root / "collection.yaml"
        self.collection.write_text(yaml.safe_dump(self.config))
        template = Path(__file__).resolve().parents[1] / "data/trajectory_tasks/hwm_full.yaml"
        self.tasks_config = yaml.safe_load(template.read_text())
        self.tasks_config["episode_config"] = "collection.yaml"
        for rule in self.tasks_config["tasks"]:
            if "horizon" in rule:
                rule["horizon"] = 2
        self.tasks = self.root / "full.yaml"
        self.tasks.write_text(yaml.safe_dump(self.tasks_config))

    def scan(self, selected_sources=None):
        return scan_collection(self.collection, self.root / "work", workers=1, selected_sources=selected_sources)

    def test_full_selection_loads_every_train_episode_and_deduplicates_aliases(self):
        self.scan()
        episodes = build_episode_dataset(self.collection)
        self.addCleanup(episodes.close)
        self.assertEqual(len(episodes), 5)
        self.assertEqual(episodes.duplicate_alias_rows, 3)
        self.assertEqual([episodes[index].ref.source for index in range(len(episodes))], ["robotwin"] * 3 + ["droid"] * 2)
        episodes.close()
        validation = build_episode_dataset(self.collection, split="val")
        self.addCleanup(validation.close)
        self.assertEqual(len(validation), 1)
        self.assertEqual(validation[0].ref.uuid, "robotwin-val")
        validation.close()
        tasks = build_task_dataset(self.tasks)
        self.addCleanup(tasks.close)
        self.assertEqual(tasks.summary()["episodes_per_source"], {"robotwin": 3, "droid": 2})
        self.assertEqual(tasks.counts["goal_prediction"], 25)
        self.assertEqual(tasks[0]["condition"]["vision"].shape, (1, 3, 224, 224))

    def test_single_source_full_does_not_require_other_catalogs_or_language_stores(self):
        self.inventory["sources"]["unavailable"] = {
            "dataset_type": "agilex", "path_patterns": [str(self.root / "unavailable")],
            "instruction_paths": [str(self.root / "missing_language")],
        }
        (self.root / "inventory.json").write_text(json.dumps(self.inventory))
        report = self.scan(["droid"])
        self.assertEqual(report["requested_sources"], ["droid"])
        episodes = build_episode_dataset(self.collection, selected_sources=["droid"])
        self.addCleanup(episodes.close)
        self.assertEqual(len(episodes), 2)
        self.assertEqual(episodes[1].ref.source, "droid")
        episodes.close()
        tasks = build_task_dataset(self.tasks, selected_sources=["droid"])
        self.addCleanup(tasks.close)
        self.assertEqual(tasks.summary()["episodes_per_source"], {"droid": 2})
        self.assertEqual(tasks[0]["source"], "droid")
        tasks.close()
        self.tasks_config["episode_sources"] = ["droid"]
        self.tasks.write_text(yaml.safe_dump(self.tasks_config))
        configured = build_task_dataset(self.tasks)
        self.addCleanup(configured.close)
        self.assertEqual(len(configured.episodes), 2)
        with self.assertRaisesRegex(ValueError, "conflicts"):
            build_task_dataset(self.tasks, selected_sources=["robotwin"])

    def test_selection_preserves_registry_order_and_cannot_expand_configured_scope(self):
        for invalid in ([], ["droid", "droid"], "droid", [None], ["unknown"]):
            with self.subTest(selection=invalid), self.assertRaises(ValueError):
                collection_sources(self.collection, invalid)
        selected, sources, _ = collection_sources(self.collection, ["droid", "robotwin"])
        self.assertEqual(selected["sources"], ["robotwin", "droid"])
        self.assertEqual([source["name"] for source in sources], ["robotwin", "droid"])
        self.config["sources"] = ["droid"]
        self.collection.write_text(yaml.safe_dump(self.config))
        with self.assertRaisesRegex(ValueError, "subset"):
            collection_sources(self.collection, ["robotwin"])

    def test_all_sources_full_fails_closed_when_a_catalog_is_missing(self):
        self.scan(["droid"])
        with self.assertRaisesRegex(ValueError, "not ready"):
            build_episode_dataset(self.collection)
        with self.assertRaisesRegex(ValueError, "not ready"):
            build_task_dataset(self.tasks)
        report = collection_status(self.collection)
        self.assertEqual(report["catalog_states"], {"missing": 2, "ready": 1})
        self.assertFalse(report["all_train_indexes_ready"])
        self.assertNotIn("eligible_episodes", report["sources"]["robotwin"]["splits"]["train"])

    def test_status_is_metadata_only_and_reports_counts_before_alias_dedup(self):
        self.scan()
        with patch.object(HWMTrajectoryAdapter, "read_episode", side_effect=AssertionError("action read")), \
             patch.object(HWMTrajectoryAdapter, "read_image", side_effect=AssertionError("image read")):
            report = collection_status(self.collection)
        self.assertEqual(report["source_count"], 3)
        self.assertEqual(report["catalog_states"], {"ready": 3})
        self.assertTrue(report["all_train_indexes_ready"])
        self.assertFalse(report["model_training_run"])
        self.assertFalse(report["task_windows_generated"])
        self.assertEqual(report["sources"]["robotwin"]["splits"]["train"]["eligible_episodes"], 3)
        self.assertEqual(report["sources"]["robotwin_alias"]["splits"]["train"]["eligible_episodes"], 3)
        self.assertEqual(report["sources"]["robotwin"]["normalization"], {"mode": "deferred"})
        self.assertIn("| robotwin | robotwin | ready | 3 | 18 | 1 | — | 是 |", markdown_status(report))

    def test_status_blocks_failed_stale_and_unreadable_catalogs(self):
        index = self.root / "train" / "droid" / "0" / "index"
        with lmdb.open(str(index)) as environment:
            with environment.begin(write=True) as transaction:
                transaction.put(b"__len__", pickle.dumps(99))
        self.scan()
        self.config["overrides"] = {"robotwin": {"camera": "other"}}
        self.collection.write_text(yaml.safe_dump(self.config))
        (self.root / "catalogs/robotwin_alias/catalog.sqlite").write_bytes(b"broken")
        report = collection_status(self.collection)
        self.assertEqual(report["catalog_states"], {"stale": 1, "unreadable": 1, "failed": 1})
        self.assertFalse(report["all_train_indexes_ready"])
        self.assertFalse(report["sources"]["droid"]["splits"]["train"]["full_index_ready"])
        self.assertIn("index length mismatch", report["sources"]["droid"]["pack_failure_examples"][0]["error"])
        with self.assertRaisesRegex(ValueError, "failed packs"):
            build_episode_dataset(self.collection, selected_sources=["droid"])

    def test_status_cli_writes_reports_and_fails_readiness_gate(self):
        output = self.root / "status.json"
        arguments = ["status", "--config", str(self.collection), "--sources", "droid", "--output", str(output), "--require-ready"]
        with patch("sys.argv", arguments), self.assertRaisesRegex(SystemExit, "unavailable"):
            main()
        self.assertEqual(json.loads(output.read_text())["source_count"], 1)
        self.assertIn("droid", output.with_suffix(".md").read_text())
        self.scan(["droid"])
        with patch("sys.argv", arguments):
            main()

    def test_repository_full_template_covers_all_sources_without_debug_caps(self):
        root = Path(__file__).resolve().parents[1]
        full = yaml.safe_load((root / "data/trajectory_tasks/hwm_full.yaml").read_text())
        self.assertNotIn("max_episodes", full)
        self.assertNotIn("max_episodes_per_source", full)
        self.assertNotIn("episode_sources", full)
        self.assertEqual(full["cameras"], ["top"])
        self.assertEqual(full["image_size"], 224)
        self.assertTrue(all(rule["anchor_stride"] == 1 for rule in full["tasks"]))
        self.assertEqual({rule["name"] for rule in full["tasks"]},
                         {"action_policy", "goal_prediction", "world_model", "joint_va"})
        source_config = root / "data/trajectory_tasks" / full["episode_config"]
        with patch("juice.data.trajectories.collection.instruction_stamp", return_value=[1, 1]):
            _, sources, _ = collection_sources(source_config)
        self.assertEqual(len(sources), 41)
        self.assertEqual(len({source["options"]["family"] for source in sources}), 12)
        self.assertTrue(all(source["normalization"] == {"mode": "deferred"} for source in sources))


if __name__ == "__main__":
    unittest.main()
