import json
from pathlib import Path
import pickle
import sqlite3
import tempfile
from threading import Barrier, get_ident
import unittest
from unittest.mock import patch

import lmdb
import numpy as np
import yaml

from juice.data.trajectories import build_episode_dataset, build_task_dataset
from juice.data.trajectories.abc130k import ABC130KAdapter
from juice.data.trajectories.catalog import scan_catalog
from juice.data.trajectories.schema import EpisodeWindow
from data.trajectory_datasets.inspect import inspect
from juice.train.config import TrainConfig
from juice.train.vla_data import make_vla_loader
from tests.helpers.trajectories import write_pack


class TrajectoryCatalogTest(unittest.TestCase):
    def test_parallel_preparation_keeps_order_and_bounded_cache(self):
        for number in range(1, 4):
            write_pack(self.root / "train" / "task" / f"chunk_{number:03}", identity=f"parallel-{number}")
        self.scan()
        dataset = build_episode_dataset(self.path, cache_episodes=1)
        self.addCleanup(dataset.close)
        dataset.resources()
        dataset.adapter.store.max_open = 1
        read_episode = dataset.adapter.read_episode
        barrier, threads = Barrier(4, timeout=10), set()

        def read(reference):
            threads.add(get_ident())
            barrier.wait()
            return read_episode(reference)

        with patch.object(dataset.adapter, "read_episode", side_effect=read):
            episodes = dataset.read_many([3, 1, 0, 2, 3], workers=4)
        self.assertEqual([episode.ref.uuid for episode in episodes],
                         ["parallel-3", "parallel-1", "train-1", "parallel-2", "parallel-3"])
        self.assertEqual(len(threads), 4)
        self.assertEqual(len(dataset.cache), 1)
        self.assertEqual(len(dataset.adapter.store.environments), 1)
        self.assertEqual(dataset.read_many([], workers=4), [])
        self.assertTrue(dataset.adapter.store.readahead)
        dataset.close()
        dataset[0]
        self.assertFalse(dataset.adapter.store.readahead)
        dataset.close()
        with patch.object(ABC130KAdapter, "read_episode", side_effect=ValueError("read failure")):
            with self.assertRaisesRegex(ValueError, "read failure"):
                dataset.read_many(range(4), workers=4)
        self.assertFalse(dataset.adapter.store.active)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.pack = self.root / "train" / "task" / "chunk_000"
        write_pack(self.pack, identity="train-1")
        write_pack(self.root / "val" / "task" / "chunk_000", identity="val-1", length=9)
        self.config = {"version": 1, "name": "abc", "adapter": "abc130k_lmdb", "primary_camera": "top",
                       "catalog": str(self.root / "published" / "catalog.sqlite"),
                       "splits": {split: str(self.root / split) for split in ("train", "val")}}
        self.path = self.root / "source.yaml"
        self.save_config()

    def save_config(self):
        self.path.write_text(yaml.safe_dump(self.config))

    def scan(self):
        return scan_catalog(self.path, self.root / "work")

    def test_full_scan_is_task_independent_and_does_not_read_arrays_or_images(self):
        with patch.object(ABC130KAdapter, "read_episode", side_effect=AssertionError("action scan")), \
             patch.object(ABC130KAdapter, "read_image", side_effect=AssertionError("image scan")):
            report = self.scan()
        self.assertEqual(report["splits"]["train"]["eligible_episodes"], 1)
        self.assertEqual(report["splits"]["val"]["timesteps"], 9)
        self.assertFalse(report["all_images_decoded"])
        with patch.object(ABC130KAdapter, "read_metadata", side_effect=AssertionError("rescan")):
            resumed = self.scan()
        self.assertEqual(resumed["episode_issues"], 0)
        self.assertEqual(resumed["pack_failures"], 0)

    def test_runtime_window_bypasses_full_episode_cache_and_keeps_pack_check(self):
        self.scan()
        dataset = build_episode_dataset(self.path, cache_episodes=1)
        self.addCleanup(dataset.close)
        expected = EpisodeWindow.from_episode(dataset[0], (3, 4, -1))
        dataset.close()
        with patch.object(ABC130KAdapter, "read_episode", side_effect=AssertionError("whole episode runtime read")):
            actual = dataset.read_window(0, (3, 4, -1))
        np.testing.assert_array_equal(actual.action_targets, expected.action_targets)
        np.testing.assert_array_equal(actual.action_valid, expected.action_valid)
        self.assertFalse(dataset.cache)
        self.assertIn(str(self.pack), dataset.checked_packs)
        dataset.close()
        with patch("juice.data.trajectories.catalog.fingerprint", return_value="changed"):
            with self.assertRaisesRegex(ValueError, "source pack changed"):
                dataset.read_window(0, ())

    def test_lazy_primary_camera_access_split_and_bounded_cache(self):
        write_pack(self.root / "train" / "task" / "chunk_001", identity="train-2")
        self.scan()
        with patch.object(ABC130KAdapter, "read_episode", side_effect=AssertionError("eager load")):
            dataset = build_episode_dataset(self.path, cache_episodes=1)
        self.addCleanup(dataset.close)
        self.assertEqual(len(dataset), 2)
        self.assertEqual(dataset[0].ref.split, "train")
        self.assertEqual(dataset[1].ref.uuid, "train-2")
        self.assertEqual(len(dataset.cache), 1)
        with dataset.read_image(1, 0) as image:
            self.assertEqual(image.size, (12, 8))
        with self.assertRaisesRegex(ValueError, "primary camera"):
            dataset.read_image(0, 0, "left")
        validation = build_episode_dataset(self.path, split="val")
        self.addCleanup(validation.close)
        self.assertEqual(validation[0].ref.uuid, "val-1")
        with self.assertRaisesRegex(ValueError, "split"):
            build_episode_dataset(self.path, split="test")
        restored = pickle.loads(pickle.dumps(dataset))
        self.addCleanup(restored.close)
        dataset.close()
        self.assertEqual(restored[0].ref.uuid, "train-1")

    def test_duplicate_uuid_is_excluded_from_both_splits(self):
        write_pack(self.root / "train" / "task" / "chunk_001", identity="val-1")
        report = self.scan()
        self.assertEqual(report["duplicate_uuid_rows_excluded"], 2)
        self.assertEqual(report["splits"]["train"]["eligible_episodes"], 1)
        self.assertEqual(report["splits"]["val"]["eligible_episodes"], 0)

    def test_bad_and_empty_packs_are_audited_and_failed_packs_retry(self):
        write_pack(self.root / "train" / "task" / "chunk_bad", identity="bad", bad=True)
        empty = self.root / "train" / "task" / "chunk_empty" / "index"
        empty.mkdir(parents=True)
        with lmdb.open(str(empty), map_size=1024 * 1024) as environment:
            with environment.begin(write=True) as transaction:
                transaction.put(b"__len__", pickle.dumps(0))
        missing = self.root / "train" / "task" / "chunk_missing"
        missing.mkdir()
        report = self.scan()
        self.assertEqual(report["episode_issues"], 1)
        self.assertEqual(report["pack_failures"], 1)
        self.assertEqual(report["splits"]["train"]["pack_statuses"]["empty"], 1)
        with self.assertRaisesRegex(ValueError, "failed packs"):
            build_episode_dataset(self.path)
        missing.rmdir()
        repaired = self.scan()
        self.assertEqual(repaired["pack_failures"], 0)
        self.assertEqual(repaired["episode_issues"], 1)

    def test_stale_pack_and_changed_config_are_rejected(self):
        self.scan()
        dataset = build_episode_dataset(self.path)
        self.addCleanup(dataset.close)
        with lmdb.open(str(self.pack / "meta")) as environment:
            with environment.begin(write=True) as transaction:
                transaction.put(b"new-key", pickle.dumps(True))
        with self.assertRaisesRegex(ValueError, "changed since inventory"):
            dataset[0]
        dataset.close()
        self.scan()
        self.config["primary_camera"] = "left"
        self.save_config()
        with self.assertRaisesRegex(ValueError, "stale"):
            build_episode_dataset(self.path)
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            self.scan()

    def test_tasks_reuse_catalog_and_horizon_changes_do_not_rewrite_source(self):
        self.scan()
        source_before = Path(self.config["catalog"]).read_bytes()
        task_path = self.root / "tasks.yaml"
        config = {"version": 1, "episode_config": "source.yaml", "cameras": ["top"], "image_size": 8,
                  "tasks": [{"name": name, "horizon": 2} for name in
                            ("action_policy", "world_model", "inverse_dynamics", "joint_va", "goal_prediction")]}
        task_path.write_text(yaml.safe_dump(config))
        dataset = build_task_dataset(task_path)
        self.addCleanup(dataset.close)
        self.assertEqual(dataset.counts["action_policy"], 5)
        self.assertTrue(all(isinstance(block[2], range) for block in dataset.blocks))
        self.assertEqual(dataset[0]["condition"]["vision"].shape, (1, 3, 8, 8))
        dataset.close()
        config["tasks"][0]["horizon"] = 3
        task_path.write_text(yaml.safe_dump(config))
        updated = build_task_dataset(task_path)
        self.addCleanup(updated.close)
        self.assertEqual(updated.counts["action_policy"], 4)
        self.assertEqual(source_before, Path(self.config["catalog"]).read_bytes())
        config["sources"] = []
        task_path.write_text(yaml.safe_dump(config))
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            build_task_dataset(task_path)

    def test_missing_primary_camera_and_invalid_headers_are_excluded(self):
        with lmdb.open(str(self.pack / "meta")) as environment:
            with environment.begin(write=True) as transaction:
                transaction.put(b"train-1/camera_names", pickle.dumps(["left"]))
        report = self.scan()
        self.assertEqual(report["splits"]["train"]["eligible_episodes"], 0)
        with sqlite3.connect(self.config["catalog"]) as connection:
            reason = connection.execute("SELECT reason FROM issues").fetchone()[0]
        self.assertEqual(reason, "missing_primary_camera")

    def test_source_config_rejects_tasks_and_split_aliases(self):
        self.config["tasks"] = []
        self.save_config()
        with self.assertRaisesRegex(ValueError, "source-only"):
            self.scan()
        del self.config["tasks"]
        self.config["splits"]["val"] = self.config["splits"]["train"]
        self.save_config()
        with self.assertRaisesRegex(ValueError, "split root"):
            self.scan()

    def test_inspection_is_task_independent_and_writes_failure_report(self):
        self.scan()
        output = self.root / "check.json"
        report = inspect(self.path, output, samples_per_split=1)
        self.assertEqual(len(report["episodes"]), 2)
        self.assertFalse(report["task_windows_generated"])
        self.assertEqual(report["errors"], [])
        with patch.object(ABC130KAdapter, "read_image", side_effect=ValueError("bad image")):
            with self.assertRaisesRegex(ValueError, "failed checks"):
                inspect(self.path, output, samples_per_split=1)
        self.assertEqual(len(json.loads(output.read_text())["errors"]), 2)

    def test_catalog_two_worker_task_loader(self):
        self.config["normalization"] = {"lower": [-4] * 14, "upper": [4] * 14, "provenance": "test-only"}
        self.save_config()
        self.scan()
        task_path = self.root / "tasks.yaml"
        config = {"version": 1, "episode_config": "source.yaml", "cameras": ["top"], "image_size": 8,
                  "tasks": [{"name": name, "horizon": 2} for name in ("action_policy", "goal_prediction", "world_model")]}
        task_path.write_text(yaml.safe_dump(config))
        training = TrainConfig(run_name="catalog-test", trajectory_config=str(task_path), image_size=8,
                               action_dim=14, action_horizon=2, text_canvas=8, num_workers=2,
                               micro_batch_size=2, vla_tasks={"action_policy": 1, "goal_prediction": 1, "world_model": 1})
        loader = make_vla_loader(training, 0, 1)
        self.addCleanup(loader.dataset.dataset.close)
        self.assertIsInstance(loader.dataset.indices_for_slot(0, 2), range)
        iterator = iter(loader)
        try:
            for batch_number in range(4):
                for item in next(iterator):
                    self.assertEqual(item["cameras"], ("top",))
                    self.assertEqual(item["episode_id"], "train-1")
        finally:
            iterator._shutdown_workers()

    def test_index_length_mismatch_blocks_loading_and_retries(self):
        with lmdb.open(str(self.pack / "index")) as environment:
            with environment.begin(write=True) as transaction:
                transaction.put(b"__len__", pickle.dumps(2))
        report = self.scan()
        self.assertEqual(report["pack_failures"], 1)
        with self.assertRaisesRegex(ValueError, "failed packs"):
            build_episode_dataset(self.path)
        with lmdb.open(str(self.pack / "index")) as environment:
            with environment.begin(write=True) as transaction:
                transaction.put(b"__len__", pickle.dumps(1))
        self.assertEqual(self.scan()["pack_failures"], 0)

    def test_catalog_replacement_requires_rebuilding_reader(self):
        self.scan()
        dataset = build_episode_dataset(self.path)
        self.addCleanup(dataset.close)
        self.scan()
        with self.assertRaisesRegex(ValueError, "snapshot changed"):
            dataset[0]


if __name__ == "__main__":
    unittest.main()
