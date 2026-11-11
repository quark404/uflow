from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, IterableDataset
import yaml

from juice.data.trajectories import build_task_dataset
from juice.data.trajectories.catalog import scan_catalog
from tests.helpers.trajectories import write_pack
from juice.train.trajectory_data import TrajectoryStream
from training_submit.H20.optimization.benchmark_loader import configure_abc_lmdb
from training_submit.H20.optimization.trajectory_io_experiments import (
    batched_payloads, experimental_iterator, parallel_sample,
)


class ToyStream(IterableDataset):
    def __init__(self, dataset, mode):
        self.dataset, self.mode, self.seed, self.rank, self.world = dataset, mode, 123, 0, 1
        self.cfg = SimpleNamespace(vla_tasks={rule.name: 1 for rule in dataset.rules},
                                   micro_batch_size=4, data_profile_every=0, profile_image_io=False)

    def indices_for_slot(self, worker, workers):
        return range(worker, len(self.dataset), workers)

    def __iter__(self):
        return (TrajectoryStream.__iter__(self) if self.mode == "baseline"
                else experimental_iterator(self, self.mode))


def keep_items(items):
    return items


class TrajectoryIOExperimentsTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        for number in range(2):
            write_pack(root / "train" / "task" / str(number), length=7,
                       shard_size=3 if number == 0 else None, identity=f"episode-{number}")
        source = {"version": 1, "name": "abc", "adapter": "abc130k_lmdb", "primary_camera": "top",
                  "catalog": str(root / "catalog.sqlite"), "splits": {"train": str(root / "train")}}
        source_path = root / "source.yaml"
        source_path.write_text(yaml.safe_dump(source))
        scan_catalog(source_path, root / "work", workers=1)
        config = {"version": 1, "episode_config": "source.yaml", "image_size": 8, "cameras": ["top"],
                  "tasks": [{"name": name, "horizon": 2, "tail": "pad"} for name in
                            ("action_policy", "goal_prediction", "world_model", "joint_va")]}
        task_path = root / "tasks.yaml"
        task_path.write_text(yaml.safe_dump(config))
        self.dataset = build_task_dataset(task_path)
        self.dataset.episodes.set_image_read_mode("batched")
        self.addCleanup(self.dataset.close)

    def assert_sample_equal(self, actual, expected):
        for section in ("condition", "target"):
            actual_section, expected_section = actual.pop(section), expected.pop(section)
            self.assertEqual(actual_section.keys(), expected_section.keys())
            for key, value in actual_section.items():
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(value, expected_section[key], rtol=0, atol=0)
                else:
                    self.assertEqual(value, expected_section[key])
        self.assertEqual(actual, expected)

    def test_batch_reads_match_baseline_for_all_tasks_and_duplicate_samples(self):
        indices = list(range(len(self.dataset))) + [0, 0, len(self.dataset) - 1]
        expected = [self.dataset[index] for index in indices]
        with batched_payloads(self.dataset, indices):
            actual = [self.dataset[index] for index in indices]
        for sample, baseline in zip(actual, expected):
            self.assert_sample_equal(sample, baseline)

    def test_combined_reads_match_baseline_and_overlap(self):
        indices = list(range(len(self.dataset))) + [0, 0]
        expected = [self.dataset[index] for index in indices]
        self.dataset.episodes.resources()
        store = self.dataset.episodes.adapter.store
        original_many = store.get_many
        barrier = Barrier(2, timeout=5)
        seen = set()

        def get_many(path, *args, **kwargs):
            name = Path(path).name
            if name not in seen:
                seen.add(name)
                barrier.wait()
            return original_many(path, *args, **kwargs)

        with ThreadPoolExecutor(max_workers=1) as executor, patch.object(store, "get_many", side_effect=get_many):
            with batched_payloads(self.dataset, indices, executor):
                actual = [self.dataset[index] for index in indices]
        self.assertEqual(seen, {"image", "meta"})
        for sample, baseline in zip(actual, expected):
            self.assert_sample_equal(sample, baseline)

    def test_missing_context_preserves_baseline_samples(self):
        self.dataset.episodes.contexts[0] = None
        indices = list(range(len(self.dataset)))
        expected = [self.dataset[index] for index in indices]
        with ThreadPoolExecutor(max_workers=1) as executor:
            actual_parallel = [parallel_sample(self.dataset, index, executor) for index in indices]
        with batched_payloads(self.dataset, indices):
            actual_batch = [self.dataset[index] for index in indices]
        with ThreadPoolExecutor(max_workers=1) as executor:
            with batched_payloads(self.dataset, indices, executor):
                actual_combined = [self.dataset[index] for index in indices]
        for parallel, batch, combined, baseline in zip(actual_parallel, actual_batch, actual_combined, expected):
            self.assert_sample_equal(parallel, baseline.copy())
            self.assert_sample_equal(batch, baseline.copy())
            self.assert_sample_equal(combined, baseline)

    def test_combined_batch_with_transaction_and_handle_cache(self):
        from juice.data.trajectories import abc130k

        indices = list(range(len(self.dataset)))
        expected = [self.dataset[index] for index in indices]
        self.dataset.episodes.resources()
        adapter = self.dataset.episodes.adapter
        adapter.store.close()
        with patch.object(abc130k, "ReadonlyStore", abc130k.ReadonlyStore):
            configure_abc_lmdb(32, False, reuse_transaction=True)
            adapter.store = abc130k.ReadonlyStore()
            with ThreadPoolExecutor(max_workers=1) as executor:
                with batched_payloads(self.dataset, indices, executor):
                    actual = [self.dataset[index] for index in indices]
            self.assertGreater(len(adapter.store.transactions), 0)
        for sample, baseline in zip(actual, expected):
            self.assert_sample_equal(sample, baseline)

    def test_parallel_reads_match_baseline_and_overlap(self):
        indices = [end - 1 for end in self.dataset.ends]
        expected = [self.dataset[index] for index in indices]
        self.dataset.episodes.resources()
        adapter = self.dataset.episodes.adapter
        original_window, original_images = adapter.read_window, adapter.read_images
        barrier = Barrier(2, timeout=5)

        def window(*args, **kwargs):
            barrier.wait()
            return original_window(*args, **kwargs)

        def images(*args, **kwargs):
            barrier.wait()
            return original_images(*args, **kwargs)

        with ThreadPoolExecutor(max_workers=1) as executor:
            with patch.object(adapter, "read_window", side_effect=window), \
                 patch.object(adapter, "read_images", side_effect=images):
                actual = [parallel_sample(self.dataset, index, executor) for index in indices]
        for sample, baseline in zip(actual, expected):
            self.assert_sample_equal(sample, baseline)

    def test_parallel_failure_restores_methods(self):
        self.dataset.episodes.resources()
        adapter = self.dataset.episodes.adapter
        with ThreadPoolExecutor(max_workers=1) as executor, \
             patch.object(adapter, "read_images", side_effect=ValueError("broken image")):
            with self.assertRaisesRegex(ValueError, "broken image"):
                parallel_sample(self.dataset, 0, executor)
        self.assertNotIn("read_image", self.dataset.episodes.__dict__)
        self.assertNotIn("read_images", self.dataset.episodes.__dict__)
        self.dataset[0]

    def test_stream_sampling_order_matches_baseline(self):
        cfg = SimpleNamespace(vla_tasks={rule.name: 1 for rule in self.dataset.rules},
                              micro_batch_size=4, data_profile_every=0, profile_image_io=False)
        stream = SimpleNamespace(dataset=self.dataset, cfg=cfg, seed=123, rank=0, world=1,
                                 indices_for_slot=lambda worker, workers: range(len(self.dataset)))
        def consume(iterator):
            try:
                result = [next(iterator) for _ in range(12)]
                for item in result:
                    item.pop("_data_profile", None)
                return result
            finally:
                iterator.close()

        baseline = consume(TrajectoryStream.__iter__(stream))
        for mode in ("parallel", "batch", "combined"):
            actual = consume(experimental_iterator(stream, mode))
            for item, expected in zip(actual, baseline):
                self.assert_sample_equal(item, {**expected, "condition": expected["condition"].copy(),
                                                "target": expected["target"].copy()})

    def test_two_fork_workers_keep_batch_sampling_and_outputs(self):
        def consume(mode):
            loader = DataLoader(ToyStream(self.dataset, mode), batch_size=4, num_workers=2,
                                multiprocessing_context="fork", collate_fn=keep_items)
            iterator = iter(loader)
            try:
                batches = [next(iterator) for _ in range(3)]
                for batch in batches:
                    for item in batch:
                        item.pop("_data_profile", None)
                return batches
            finally:
                iterator._shutdown_workers()

        baseline = consume("baseline")
        for mode in ("parallel", "batch", "combined"):
            actual = consume(mode)
            for batch, expected_batch in zip(actual, baseline):
                for item, expected in zip(batch, expected_batch):
                    self.assert_sample_equal(item, {**expected, "condition": expected["condition"].copy(),
                                                    "target": expected["target"].copy()})


if __name__ == "__main__":
    unittest.main()
