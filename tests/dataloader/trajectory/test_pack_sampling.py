"""Pack locality, rank coordination and read-only handles. Last modified: 2026-11-25."""

from bisect import bisect_right
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from itertools import accumulate, islice
import json
from pathlib import Path
import random
import resource
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import lmdb
import numpy as np
import torch

from juice.dataloader.trajectory.abc130k.dataset import ReadonlyStore
from juice.dataloader.trajectory.catalog import CatalogEpisodes
from juice.dataloader.mixed import MixedLoader
from juice.dataloader.trajectory.loader import (
    TrajectoryStream, _PackSlotSampler, _PackWindowIndex, configure_trajectory_nofile,
    make_trajectory_loader, task_partitions, trajectory_worker_init,
)
from juice.training.config import TrainConfig
from juice.training.engine import _log_trajectory_nofile


class Fixture:
    def __init__(self, pack_count=9):
        self.paths = [f"/packs/source-{episode % 3}/pack-{episode}" for episode in range(pack_count)]
        self.episodes = SimpleNamespace(episode_pack_paths=lambda: self.paths)
        self.rules = [SimpleNamespace(name=name) for name in ("action_policy", "joint_va")]
        self.weights = {"action_policy": 5., "joint_va": 1.}
        self.blocks = [(episode, rule, range(16 * (1 + (episode + rule * 3) % 7) + (episode % 4)))
                       for episode in range(pack_count) for rule in range(2)]
        self.ends = list(accumulate(len(anchors) for _, _, anchors in self.blocks))
        self.counts = Counter()
        for _, rule, anchors in self.blocks:
            self.counts[self.rules[rule].name] += len(anchors)
        self.sources = {"fixture": {}}

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        return {"source": "fixture", "index": index}

    def close(self):
        pass

    def labels(self, index):
        pack, rule, _ = self.blocks[bisect_right(self.ends, index)]
        return pack % 3, rule, pack


def sampling_config(scope="rank_shared", batches=4, stagger=0):
    return SimpleNamespace(trajectory_pack_scope=scope, micro_batch_size=3, trajectory_pack_window_batches=batches,
                           trajectory_pack_stagger_batches=stagger)


def sharing_batch(items):
    return torch.multiprocessing.get_sharing_strategy(), torch.stack(items)


class PackSamplingTests(unittest.TestCase):
    def test_startup_telemetry_reports_affinity_quota_shm_and_effective_fd_limits(self):
        output = StringIO()
        with (patch("juice.training.engine.os.sched_getaffinity", return_value=range(48)),
              patch("juice.training.engine.Path.read_text", return_value="2400000 100000\n"),
              patch("juice.training.engine.os.statvfs",
                    return_value=SimpleNamespace(f_bavail=2048, f_frsize=4096)),
              redirect_stdout(output)):
            _log_trajectory_nofile(32768, 32768, 65536)
        self.assertEqual(json.loads(output.getvalue()), {
            "event": "trajectory_nofile", "soft": 32768, "hard": 32768, "target": 65536,
            "cpu_affinity_cores": 48, "cpu_quota_cores": 24.0, "dev_shm_available_bytes": 8388608,
        })

    def test_nofile_target_respects_hard_limit_and_never_lowers_soft_limit(self):
        for soft, hard, target, expected in (
            (1024, 65535, 65536, 65535),
            (1024, resource.RLIM_INFINITY, 65536, 65536),
            (100000, 100000, 65536, 100000),
            (1024, 65535, 0, 1024),
        ):
            with self.subTest(soft=soft, hard=hard, target=target), \
                    patch.object(resource, "getrlimit", return_value=(soft, hard)), \
                    patch.object(resource, "setrlimit") as setrlimit:
                self.assertEqual(configure_trajectory_nofile(target), (expected, hard))
                if expected == soft:
                    setrlimit.assert_not_called()
                else:
                    setrlimit.assert_called_once_with(resource.RLIMIT_NOFILE, (expected, hard))

    def test_persistent_trajectory_workers_reuse_and_release(self):
        for workers, enabled in ((0, True), (1, False), (1, True)):
            with self.subTest(workers=workers, enabled=enabled), \
                    patch("juice.dataloader.trajectory.loader.TrajectoryStream", return_value=torch.arange(4)):
                cfg = TrainConfig(run_name="persistent", micro_batch_size=2, num_workers=workers,
                                  prefetch=8, trajectory_persistent_workers=enabled)
                loader = make_trajectory_loader(cfg, rank=0, world=1)
                self.assertEqual(loader.persistent_workers, bool(workers and enabled))
                self.assertEqual(loader.prefetch_factor, 8 if workers else None)
                if workers and enabled:
                    mixed = MixedLoader({"trajectory": loader}, ["trajectory"])
                    self.addCleanup(mixed.close)
                    first = iter(loader)
                    self.assertIs(iter(loader), first)
                    self.assertEqual(len(next(iter(mixed))["items"]), 2)
                    mixed.close()
                    self.assertIsNone(loader._iterator)
                    self.assertTrue(all(not worker.is_alive() for worker in first._workers))

    def test_file_system_ipc_is_opt_in_and_worker_local(self):
        self.assertIsNone(trajectory_worker_init(TrainConfig(run_name="default")))
        cfg = TrainConfig(run_name="named-ipc", trajectory_worker_sharing_strategy="file_system")
        original = torch.multiprocessing.get_sharing_strategy()
        loader = torch.utils.data.DataLoader(torch.arange(4), batch_size=2, num_workers=1,
                                             collate_fn=sharing_batch, worker_init_fn=trajectory_worker_init(cfg))
        batches = list(loader)
        self.assertEqual([strategy for strategy, _ in batches], ["file_system", "file_system"])
        self.assertTrue(torch.equal(torch.cat([batch for _, batch in batches]), torch.arange(4)))
        self.assertEqual(torch.multiprocessing.get_sharing_strategy(), original)

    def test_weighted_frequency_matches_global_random_for_sources_rules_and_packs(self):
        dataset = Fixture()
        index = _PackWindowIndex(dataset, dataset.weights)
        workers = 4
        draws = 24_000
        for scope, stagger in (("rank_shared", 0), ("rank_shared", 3), ("worker_independent", 0)):
            totals = [(Counter(), Counter()) for _ in range(3)]
            for worker in range(workers):
                with self.subTest(scope=scope, worker=worker):
                    shared = scope == "rank_shared"
                    slots = range(workers) if shared else [worker]
                    plan = index.plan(slots, workers, 4, "shared" if shared else f"worker-{worker}")
                    counts = index.slot(worker, workers)[1]
                    for cdf, groups, group_ids in plan.layouts:
                        mass = np.diff(np.column_stack((np.zeros(len(slots)), cdf)), axis=1)
                        valid = group_ids[index.pack_ids] >= 0
                        original = np.bincount(group_ids[index.pack_ids][valid],
                                               (counts * index.unit_weights)[valid], minlength=len(groups))
                        np.testing.assert_allclose(mass[worker if shared else 0],
                                                   original / original.sum(), atol=1e-14)
                    sampler = _PackSlotSampler(index, plan, worker, worker, workers, workers,
                                               sampling_config(scope, stagger=stagger), random.Random(worker))
                    firsts, sizes, cdf = task_partitions(dataset, dataset.weights,
                                                         range(worker, len(dataset), workers))
                    baseline = random.Random(100 + worker)
                    for number in range(draws):
                        sampler.rotate(number)
                        sampled = sampler.sample()
                        self.assertEqual(sampled % workers, worker)
                        position = bisect_right(cdf, baseline.random() * cdf[-1])
                        comparison = int(firsts[position]) + workers * baseline.randrange(int(sizes[position]))
                        for (actual, expected), observed, reference in zip(
                                totals, dataset.labels(sampled), dataset.labels(comparison)):
                            actual[observed] += 1
                            expected[reference] += 1
            for actual, expected in totals:
                self.assertEqual(actual.keys(), expected.keys())
                for label in actual:
                    self.assertLess(abs(actual[label] - expected[label]) / (workers * draws), 0.02)

    def test_rank_workers_follow_same_logical_window_with_uneven_batch_count(self):
        dataset = Fixture()
        index = _PackWindowIndex(dataset, dataset.weights)
        sequences = []
        for rank in range(2):
            workers, stride = 4, 8
            slots = range(rank * workers, (rank + 1) * workers)
            plan = index.plan(slots, stride, 4, f"seed-resume-{rank}")
            self.assertEqual(len(plan.layouts), 2)
            self.assertNotEqual(plan.layouts[0][1], plan.layouts[1][1])
            samplers = [_PackSlotSampler(index, plan, slot, worker, workers, stride,
                                         sampling_config(batches=7), random.Random(worker))
                        for worker, slot in enumerate(slots)]
            active = [None] * workers
            windows = {}
            for batch in range(70):
                worker = batch % workers
                sampler = samplers[worker]
                active[worker] = sampler.rotate(batch // workers * sampler.batch_size) or active[worker]
                group = active[worker]
                self.assertLessEqual(len(group), 4)
                self.assertEqual(group, windows.setdefault(batch // 7, group))
                self.assertIn(dataset.paths[dataset.labels(sampler.sample())[-1]], group)
            self.assertEqual(windows, {number: plan.window(number, 0)[1] for number in windows})
            sequences.append(windows)
        self.assertNotEqual(*sequences)

    def test_rank_stagger_bounds_overlap_and_spreads_rotations(self):
        dataset = Fixture()
        index = _PackWindowIndex(dataset, dataset.weights)
        workers, window = 4, 16
        cfg = sampling_config(batches=window, stagger=12)
        plan = index.plan(range(workers), workers, 4, "stagger")
        samplers = [_PackSlotSampler(index, plan, worker, worker, workers, workers, cfg, random.Random(worker))
                    for worker in range(workers)]
        rotations = []
        for batch in range(4 * window):
            worker = batch % workers
            sampler = samplers[worker]
            if sampler.rotate(batch // workers * sampler.batch_size) is not None and sampler.number == 1:
                rotations.append(batch)
            numbers = {item.number for item in samplers if item.number >= 0}
            self.assertLessEqual(max(numbers) - min(numbers), 1)
            union = set().union(*(plan.window(number, 0)[1] for number in numbers))
            self.assertLessEqual(len(union), 4 * len(numbers))
            self.assertIn(dataset.paths[dataset.labels(sampler.sample())[-1]], plan.window(sampler.number, worker)[1])
        self.assertEqual(rotations, [16, 21, 26, 31])

    def test_rejects_impossible_rank_cap_without_bias_or_fallback(self):
        dataset = Fixture(pack_count=2)
        dataset.blocks = [(0, 0, range(1)), (1, 0, range(1))]
        dataset.ends = [1, 2]
        dataset.counts = {"action_policy": 2}
        index = _PackWindowIndex(dataset, dataset.weights)
        with self.assertRaisesRegex(ValueError, "preserving worker sampling probabilities"):
            index.plan(range(2), 2, 1, "impossible")
        for worker in range(2):
            self.assertEqual(index.plan([worker], 2, 1, "independent").window(0, 0)[1],
                             {dataset.paths[worker]})

    def test_default_stream_preserves_previous_seeded_sequence(self):
        trajectory = TrajectoryStream.__new__(TrajectoryStream)
        trajectory.dataset = dataset = Fixture()
        trajectory.cfg = SimpleNamespace(vla_tasks=dataset.weights, data_profile_every=0,
                                         profile_image_io=False, trajectory_color_jitter=None)
        trajectory.seed, trajectory.rank, trajectory.world = 231, 1, 2
        rng = random.Random(231 + 104729 * 2)
        indices = range(1, len(dataset), 2)
        firsts, counts, cumulative = task_partitions(dataset, dataset.weights, indices)
        expected = []
        for _ in range(50):
            partition = rng.choices(range(len(firsts)), cum_weights=cumulative, k=1)[0]
            expected.append(int(firsts[partition]) + indices.step * rng.randrange(int(counts[partition])))
        self.assertEqual([item["index"] for item in islice(trajectory, 50)], expected)
        self.assertEqual(TrainConfig(run_name="test").trajectory_sampling, "global_random")
        for setting in ({"trajectory_active_packs": True}, {"trajectory_pack_window_batches": 0},
                        {"trajectory_pack_scope": "bad"}, {"trajectory_sampling": "pack_block_v1"},
                        {"trajectory_pack_stagger_batches": 1},
                        {"trajectory_pack_stagger_batches": -1},
                        {"trajectory_config": "test.yaml", "trajectory_sampling": "pack_block_v1",
                         "trajectory_pack_stagger_batches": 64},
                        {"trajectory_config": "test.yaml", "trajectory_sampling": "pack_block_v1",
                         "trajectory_pack_scope": "worker_independent", "trajectory_pack_stagger_batches": 1},
                        {"trajectory_worker_sharing_strategy": "bad"}):
            with self.assertRaises(ValueError):
                TrainConfig(run_name="test", **setting)

    def test_catalog_mapping_respects_selected_episode_positions(self):
        catalog = CatalogEpisodes.__new__(CatalogEpisodes)
        catalog.raw, catalog.ids = False, np.array([3, 1])
        rows = [(1, "/source/pack1", "key", "uuid", 4), (2, "/source/not-selected", "key", "uuid", 4),
                (3, "/source/pack3", "key", "uuid", 4)]
        with patch.object(catalog, "index_rows", return_value=iter(rows)) as index_rows:
            self.assertEqual(catalog.episode_pack_paths(), ["/source/pack3", "/source/pack1"])
        index_rows.assert_called_once_with()

    def test_pack_eviction_defers_active_handles_and_preserves_other_reader(self):
        with tempfile.TemporaryDirectory() as temporary, self.subTest(root=temporary):
            pack_old, pack_new = (Path(temporary) / name for name in ("old", "new"))
            for pack in (pack_old, pack_new):
                pack.mkdir()
                for kind in ("image", "meta"):
                    with lmdb.open(str(pack / kind)) as environment, environment.begin(write=True) as transaction:
                        transaction.put(b"frame", b"unchanged")
            training, validation = ReadonlyStore(), ReadonlyStore()
            try:
                old_meta = training.environment(pack_old / "meta")
                validation_image = validation.environment(pack_old / "image")
                self.assertIs(validation_image, training.environment(pack_old / "image"))
                new_image = training.environment(pack_new / "image")
                with training.transaction(pack_old / "meta") as transaction:
                    training.retain_packs({str(pack_new)})
                    self.assertEqual(len(training.environments), 2)
                    self.assertEqual(transaction.get(b"frame"), b"unchanged")
                self.assertEqual(list(training.environments), [str(pack_new / "image")])
                with self.assertRaises(lmdb.Error):
                    old_meta.begin()
                self.assertEqual(validation_image.stat()["entries"], 1)
                training.evict_pack(str(pack_new))
                self.assertFalse(training.environments)
                with self.assertRaises(lmdb.Error):
                    new_image.begin()
            finally:
                training.close()
                validation.close()
