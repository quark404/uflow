"""Trajectory loader I/O safeguards and seeded sampling. Last modified: 2026-11-25."""

from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from itertools import accumulate, islice
import json
import random
import resource
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from juice.dataloader.mixed import MixedLoader
from juice.dataloader.trajectory.loader import (
    TrajectoryStream, configure_trajectory_nofile, make_trajectory_loader, task_partitions, trajectory_worker_init,
)
from juice.training.config import TrainConfig
from juice.training.engine import _log_trajectory_nofile


class Fixture:
    def __init__(self):
        self.rules = [SimpleNamespace(name=name) for name in ("action_policy", "joint_va")]
        self.weights = {"action_policy": 5., "joint_va": 1.}
        self.blocks = [(episode, rule, range(16 * (1 + (episode + rule * 3) % 7) + (episode % 4)))
                       for episode in range(9) for rule in range(2)]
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


def sharing_batch(items):
    return torch.multiprocessing.get_sharing_strategy(), torch.stack(items)


class TrajectoryIOTests(unittest.TestCase):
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

    def test_worker_sharing_strategy_rejects_unsupported_value(self):
        with self.assertRaisesRegex(ValueError, "trajectory_worker_sharing_strategy"):
            TrainConfig(run_name="test", trajectory_worker_sharing_strategy="bad")

    def test_stream_preserves_global_seeded_sequence(self):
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
