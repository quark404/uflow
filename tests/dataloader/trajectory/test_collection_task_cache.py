"""Per-source trajectory task indexes. Last modified: 2026-11-23."""

import contextlib
import importlib
import io
import os
from pathlib import Path
import socket
import sqlite3
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.multiprocessing as multiprocessing
import yaml

from juice.dataloader.common.preparation import collective_preparation
from juice.dataloader.common.preparation import DataPreparation
from juice.dataloader.trajectory.abc130k.dataset import ABC130KAdapter
from juice.dataloader.trajectory.catalog import CatalogEpisodes, scan_catalog
from juice.dataloader.trajectory.collection import CollectionEpisodes, MergedCatalog
from juice.dataloader.trajectory.loader import validate_episode
from juice.dataloader.trajectory.tasks import TaskRule, TrajectoryTaskDataset
from juice.training.validation import split_trajectory_holdout
from scripts.data.trajectory.merge_catalogs import merge_catalogs
from tests.dataloader.trajectory.test_trajectory_task_cache import tokenizer, training
from tests.helpers.trajectories import write_pack


def distributed_collection_index(rank, port, source_paths, cache):
    from juice.dataloader.trajectory.collection_task_cache import prepare_collection_task_index
    from juice.dataloader.trajectory.task_cache import read_index

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE="2")
    sources = [yaml.safe_load(Path(path).read_text()) for path in source_paths]
    collection = CollectionEpisodes.__new__(CollectionEpisodes)
    collection.merged_catalog = None
    collection.datasets = [CatalogEpisodes(source) for source in sources]
    collection.ends = [sum(len(item) for item in collection.datasets[:index + 1])
                       for index in range(len(sources))]
    collection.sources = {name: source for dataset in collection.datasets for name, source in dataset.sources.items()}
    collection.cameras = ("top",)
    cfg = training(Path(cache).parent / "tasks.yaml", cache)
    cfg.action_mode = "padded"
    layouts = {}
    with collective_preparation(rank, 2, io_threads=2) as preparation:
        with patch("juice.dataloader.trajectory.collection_task_cache.read_index", wraps=read_index) as reads:
            for build in (True, False):
                dataset = prepare_collection_task_index(
                    collection, collection.sources, [TaskRule("action_policy", 2)], ["top"], 8, cfg, tokenizer(),
                    preparation, lambda episode: validate_episode(episode, cfg, collection.sources, layouts),
                    None, build=build, layouts=layouts)
                assert len(dataset) == 20
            assert reads.call_count == (2 if rank == 0 else 0)
    collection.close()


class CollectionTaskCacheTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.sources = []
        for name in ("first", "second"):
            directory = self.root / name / "train"
            for number in range(2):
                write_pack(directory / "test task" / str(number), identity=f"{name}-{number}")
            source = {"version": 1, "name": name, "adapter": "abc130k_lmdb", "primary_camera": "top",
                      "catalog": str(self.root / name / "catalog.sqlite"), "splits": {"train": str(directory)},
                      "normalization": {"lower": [-4] * 14, "upper": [4] * 14, "provenance": "test"}}
            scan_catalog(source, self.root / name / "work")
            self.sources.append(source)
        self.rules = [TaskRule("action_policy", 2), TaskRule("world_model", 2)]
        self.cfg = training(self.root / "tasks.yaml", str(self.root / "cache"))
        self.cfg.action_mode = "padded"

    def collection(self, count):
        collection = CollectionEpisodes.__new__(CollectionEpisodes)
        collection.merged_catalog = None
        collection.datasets = [CatalogEpisodes(source) for source in self.sources[:count]]
        collection.ends = [sum(len(item) for item in collection.datasets[:index + 1])
                           for index in range(count)]
        collection.sources = {name: source for dataset in collection.datasets
                              for name, source in dataset.sources.items()}
        collection.cameras = ("top",)
        return collection

    def build(self, collection, allow_build):
        from juice.dataloader.trajectory.collection_task_cache import prepare_collection_task_index

        layouts = {}
        return prepare_collection_task_index(
            collection, collection.sources, self.rules, ["top"], 8, self.cfg, tokenizer(),
            DataPreparation(), lambda episode: validate_episode(episode, self.cfg, collection.sources, layouts),
            None, build=allow_build)

    def test_build_reuse_and_add_only_new_source(self):
        first = self.collection(1)
        built = self.build(first, True)
        first.close()
        before = list((self.root / "cache" / "first").glob("*.sqlite"))
        self.assertEqual(len(before), 1)

        combined = self.collection(2)
        baseline = TrajectoryTaskDataset(combined, combined.sources, self.rules, ["top"], 8)
        original_read = ABC130KAdapter.read_episode

        def read_new_only(adapter, reference):
            if reference.source == "first":
                raise AssertionError("existing source was rescanned")
            return original_read(adapter, reference)

        with patch.object(ABC130KAdapter, "read_episode", new=read_new_only):
            actual = self.build(combined, True)
        self.assertEqual(len(list((self.root / "cache" / "first").glob("*.sqlite"))), 1)
        self.assertEqual(len(list((self.root / "cache" / "second").glob("*.sqlite"))), 1)
        self.assertEqual(actual.counts, baseline.counts)
        self.assertEqual([actual.task_reference(index) for index in range(len(actual))],
                         [baseline.task_reference(index) for index in range(len(baseline))])
        validation = SimpleNamespace(seed=42, validation_seed=None, validation_trajectory_episodes=1)
        expected_holdout = split_trajectory_holdout(baseline, validation)
        actual_holdout = split_trajectory_holdout(actual, validation)
        self.assertEqual(actual_holdout.identities, expected_holdout.identities)
        self.assertEqual(actual.counts, baseline.counts)
        self.assertFalse({block[0] for block in actual_holdout.dataset.blocks}
                         & {block[0] for block in actual.blocks})
        combined.close()
        self.assertGreater(len(built), 0)

    def test_existing_source_index_does_not_depend_on_runtime_fingerprint(self):
        first = self.collection(1)
        built = self.build(first, True)
        expected = [built.task_reference(index) for index in range(len(built))]
        first.close()
        directory = self.root / "cache" / "first"
        index = directory / "tasks.sqlite"
        with sqlite3.connect(index) as connection:
            connection.execute("DELETE FROM metadata WHERE key IN ('rules', 'episode_identity_sha256')")
            connection.execute("INSERT INTO metadata VALUES ('sha256', 'old-runtime-hash')")
        index.rename(directory / "tasks-legacy-runtime-hash.sqlite")
        collection = self.collection(1)
        self.addCleanup(collection.close)
        output = io.StringIO()
        with patch.object(ABC130KAdapter, "read_episode", side_effect=AssertionError("cache rescanned episodes")), \
                contextlib.redirect_stdout(output):
            actual = self.build(collection, False)
        self.assertEqual(expected, [actual.task_reference(index) for index in range(len(actual))])
        self.assertIn("trajectory_task_index_legacy", output.getvalue())

    def test_index_identity_rejects_equal_length_reordering(self):
        collection = self.collection(1)
        self.addCleanup(collection.close)
        self.build(collection, True)
        source = collection.datasets[0]
        self.assertEqual(len(set(source.lengths)), 1)
        source.ids = source.ids[::-1]
        with self.assertRaisesRegex(RuntimeError, "episode identity"):
            self.build(collection, False)

    def test_explicit_indexes_do_not_need_a_shared_root(self):
        paths = [self.root / name / "version" / "tasks-pinned.sqlite" for name in ("first", "second")]
        self.cfg.trajectory_task_cache_dir = None
        for source, path in zip(self.sources, paths):
            source["task_index"] = str(path)
        collection = self.collection(2)
        self.addCleanup(collection.close)
        expected = self.build(collection, True)
        actual = self.build(collection, False)
        self.assertTrue(all(path.is_file() for path in paths))
        self.assertEqual(actual.counts, expected.counts)
        self.assertEqual(actual[0]["episode_id"], expected[0]["episode_id"])

    def test_multiple_source_indexes_require_explicit_directory(self):
        from juice.dataloader.trajectory.task_cache import index_path

        directory = self.root / "indexes"
        directory.mkdir()
        (directory / "tasks-one.sqlite").touch()
        (directory / "tasks-two.sqlite").touch()
        with self.assertRaisesRegex(ValueError, "multiple trajectory task indexes"):
            index_path(directory)

    def test_training_requires_prepared_sources(self):
        collection = self.collection(2)
        try:
            with self.assertRaisesRegex(RuntimeError, "prepare it offline"):
                self.build(collection, False)
        finally:
            collection.close()

    def test_merged_catalog_reuses_tasks_and_preserves_holdout(self):
        baseline_collection = self.collection(2)
        baseline = self.build(baseline_collection, True)
        path = self.root / "merged.sqlite"
        merge_catalogs(self.sources, path)
        merged_collection = self.collection(2)
        merged_collection.merged_catalog = MergedCatalog(path, self.sources)
        for dataset in merged_collection.datasets:
            dataset.merged_catalog = merged_collection.merged_catalog
        merged = self.build(merged_collection, False)
        self.assertEqual([baseline.task_reference(index) for index in range(len(baseline))],
                         [merged.task_reference(index) for index in range(len(merged))])
        validation = SimpleNamespace(seed=42, validation_seed=None, validation_trajectory_episodes=1)
        baseline_held = split_trajectory_holdout(baseline, validation)
        merged_held = split_trajectory_holdout(merged, validation)
        self.assertEqual(baseline_held.identities, merged_held.identities)
        self.assertEqual(baseline_held.dataset.blocks, merged_held.dataset.blocks)
        self.assertEqual(baseline.blocks, merged.blocks)
        baseline_sample, merged_sample = baseline[0], merged[0]
        for key in ("source", "task", "episode_id", "anchor_step", "action_steps"):
            self.assertEqual(baseline_sample[key], merged_sample[key])
        for group in ("condition", "target"):
            self.assertEqual(baseline_sample[group].keys(), merged_sample[group].keys())
            for key, value in baseline_sample[group].items():
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(value, merged_sample[group][key])
                else:
                    self.assertEqual(value, merged_sample[group][key])
        baseline_collection.close()
        merged_collection.close()

    def test_existing_holdout_identity_survives_source_insertion(self):
        collection = self.collection(2)
        self.addCleanup(collection.close)
        dataset = self.build(collection, True)
        merged_path = self.root / "merged.sqlite"
        merge_catalogs(self.sources, merged_path)
        collection.merged_catalog = MergedCatalog(merged_path, self.sources)
        for part in collection.datasets:
            part.merged_catalog = collection.merged_catalog
        expected = {"episode_number": 0, "source": "second", "episode_id": "second-0"}
        stats = {"validation_seed": 42, "validation_episodes": [expected]}
        for source in collection.sources.values():
            source["representations"] = {"xyz_stats": stats}
        with patch("juice.dataloader.common.trajectory_cache_io.read_index_connection",
                   side_effect=AssertionError("holdout reopened single-source SQLite")):
            held = split_trajectory_holdout(
                dataset, SimpleNamespace(seed=42, validation_seed=None, validation_trajectory_episodes=1))
        self.addCleanup(held.close)
        self.assertEqual(held.identities, [{**expected, "episode_number": 2}])
        self.assertNotIn(2, {block[0] for block in dataset.blocks})

    def test_two_rank_preparation_and_reuse(self):
        source_paths = []
        explicit = self.root / "alternate" / "tasks-pinned.sqlite"
        self.sources[0]["task_index"] = str(explicit)
        for source in self.sources:
            path = self.root / f"{source['name']}.yaml"
            path.write_text(yaml.safe_dump(source))
            source_paths.append(str(path))
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        multiprocessing.spawn(distributed_collection_index, args=(port, source_paths, str(self.root / "cache")),
                              nprocs=2, join=True)
        self.assertTrue(explicit.is_file())
        self.assertEqual(list((self.root / "cache").glob("*/*.sqlite")),
                         [self.root / "cache" / "second" / "tasks.sqlite"])

    def test_full_training_entry_requires_task_cache(self):
        for module in ("deployment.H20.submit.launcher", "deployment.5090.submit.launcher"):
            launcher = importlib.import_module(module)
            arguments = ["train_robotwin2", "--stage", "posttrain", "--action", "joint",
                         "--run-name", "test", "--output-root", str(self.root)]
            with self.subTest(module=module), patch("sys.argv", arguments), contextlib.redirect_stderr(io.StringIO()) as errors:
                with self.assertRaises(SystemExit):
                    (launcher.robotwin_main if module == "deployment.5090.submit.launcher" else launcher.main)()
                self.assertIn("requires --task-cache-dir", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
