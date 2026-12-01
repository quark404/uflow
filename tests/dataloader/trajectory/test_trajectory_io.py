"""Trajectory loader I/O safeguards and seeded sampling. Last modified: 2026-12-01."""

from collections import Counter
from contextlib import closing, redirect_stdout
from dataclasses import replace
from io import StringIO
from itertools import accumulate, islice
import json
import os
from pathlib import Path
import random
import resource
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

from juice.dataloader.mixed import MixedLoader
from juice.dataloader.trajectory.catalog import scan_catalog
from juice.dataloader.trajectory.common.hwm import CorruptHWMImageError
from juice.dataloader.trajectory.loader import (
    TrajectoryStream, configure_trajectory_nofile, make_trajectory_loader, task_partitions, trajectory_worker_init,
)
from juice.training.config import TrainConfig
from juice.training.engine import _log_trajectory_nofile
from tests.helpers.trajectories import training_config, write_pack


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
    def test_long_tmpdir_fallback_supports_file_system_sharing(self):
        script = """
import json
import os
import stat
import tempfile

import torch

from juice.training.engine import ensure_short_tmpdir_for_shm

tempfile.gettempdir()
ensure_short_tmpdir_for_shm()
torch.multiprocessing.set_sharing_strategy("file_system")
shared = torch.ones(8).share_memory_()
print(json.dumps({
    "tmpdir": os.environ["TMPDIR"], "python_tmpdir": tempfile.gettempdir(),
    "mode": stat.S_IMODE(os.stat(os.environ["TMPDIR"]).st_mode), "shared": shared.is_shared(),
}))
"""
        names = ("TMPDIR", "TEMP", "TMP")
        with tempfile.TemporaryDirectory() as temporary:
            long_path = Path(temporary) / ("long-training-run-" * 6)
            long_path.mkdir()
            self.assertGreater(len(os.fsencode(long_path)), 90)
            for name in names:
                with self.subTest(variable=name):
                    environment = {key: value for key, value in os.environ.items() if key not in names}
                    environment[name] = str(long_path)
                    result = subprocess.run([sys.executable, "-B", "-c", script], env=environment,
                                            capture_output=True, text=True, timeout=60)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    event, sharing = [json.loads(line) for line in result.stdout.splitlines()]
                    fallback = f"/tmp/u_{os.getuid()}"
                    self.assertEqual(event["event"], "trajectory_shm_tmpdir_fallback")
                    self.assertEqual((event["original"], event["tmpdir"]), (str(long_path), fallback))
                    self.assertEqual(sharing, {"tmpdir": fallback, "python_tmpdir": fallback, "mode": 0o700,
                                               "shared": True})

    def test_short_writable_tmpdir_is_kept(self):
        from juice.training.engine import ensure_short_tmpdir_for_shm

        output = StringIO()
        with (patch.dict(os.environ, {"TMPDIR": "/tmp", "TEMP": "/" + "a" * 100}),
              patch.object(tempfile, "tempdir", "/tmp"), redirect_stdout(output)):
            ensure_short_tmpdir_for_shm()
            self.assertEqual(os.environ["TMPDIR"], "/tmp")
            self.assertEqual(tempfile.tempdir, "/tmp")
            self.assertEqual(output.getvalue(), "")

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

    def test_trajectory_loader_uses_same_defaults_at_each_scale(self):
        cfg = TrainConfig(run_name="defaults")
        for world in (2, 8, 32):
            with self.subTest(world=world), \
                    patch("juice.dataloader.trajectory.loader.TrajectoryStream", return_value=torch.arange(4)):
                loader = make_trajectory_loader(cfg, rank=0, world=world)
                self.assertEqual((loader.num_workers, loader.prefetch_factor, cfg.trajectory_io_threads), (8, 8, 8))
                self.assertTrue(loader.persistent_workers)
                self.assertIsNotNone(loader.worker_init_fn)

    def test_file_system_ipc_is_default_and_worker_local(self):
        self.assertIsNone(trajectory_worker_init(
            TrainConfig(run_name="platform-ipc", trajectory_worker_sharing_strategy="default")))
        cfg = TrainConfig(run_name="named-ipc")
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

    def test_io_threads_reject_invalid_counts(self):
        for value in (-1, True, 4.5, "4"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "trajectory_io_threads"):
                TrainConfig(run_name="test", trajectory_io_threads=value)

    def test_threaded_lmdb_dataloader_preserves_samples_with_same_seed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for index in range(3):
                write_pack(root / "train" / "test task" / f"chunk_{index:03}",
                           identity=f"test task_episode_{index}", length=7 + index)
            source = {"version": 1, "name": "abc", "adapter": "abc130k_lmdb", "primary_camera": "top",
                      "catalog": str(root / "catalog.sqlite"), "splits": {"train": str(root / "train")},
                      "normalization": {"lower": [-4] * 14, "upper": [4] * 14, "provenance": "test"}}
            source_path = root / "source.yaml"
            source_path.write_text(yaml.safe_dump(source))
            scan_catalog(source_path, root / "work", workers=1)
            recipe = root / "tasks.yaml"
            recipe.write_text(yaml.safe_dump({
                "version": 1, "episode_config": source_path.name, "cameras": ["top"], "image_size": 8,
                "tasks": [{"name": name, "horizon": 2} for name in
                          ("action_policy", "goal_prediction", "world_model")],
            }))
            cfg = replace(training_config(recipe, workers=2),
                          trajectory_color_jitter={"prob": 1., "brightness": 0.3})

            def batches(config):
                loader = make_trajectory_loader(config, rank=1, world=2, resume_key=3)
                mixed = MixedLoader({"trajectory": loader}, ["trajectory"])
                try:
                    return [item for batch in islice(mixed, 12) for item in batch["items"]]
                finally:
                    mixed.close()

            serial, threaded = batches(replace(cfg, trajectory_io_threads=0)), batches(cfg)
            self.assertEqual(len(serial), 24)
            for expected, actual in zip(serial, threaded, strict=True):
                self.assert_sample_equal(actual, expected)

    def assert_sample_equal(self, actual, expected):
        if isinstance(expected, torch.Tensor):
            self.assertTrue(torch.equal(actual, expected))
        elif isinstance(expected, np.ndarray):
            np.testing.assert_array_equal(actual, expected)
        elif isinstance(expected, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key in expected:
                self.assert_sample_equal(actual[key], expected[key])
        else:
            self.assertEqual(actual, expected)

    def test_stream_preserves_global_seeded_sequence(self):
        trajectory = TrajectoryStream.__new__(TrajectoryStream)
        trajectory.dataset = dataset = Fixture()
        trajectory.cfg = SimpleNamespace(vla_tasks=dataset.weights, data_profile_every=0,
                                         profile_image_io=False, trajectory_color_jitter=None, trajectory_io_threads=0)
        trajectory.seed, trajectory.rank, trajectory.world = 231, 1, 2
        rng = random.Random(231 + 104729 * 2)
        indices = range(1, len(dataset), 2)
        firsts, counts, cumulative = task_partitions(dataset, dataset.weights, indices)
        expected = []
        for _ in range(50):
            partition = rng.choices(range(len(firsts)), cum_weights=cumulative, k=1)[0]
            expected.append(int(firsts[partition]) + indices.step * rng.randrange(int(counts[partition])))
        self.assertEqual([item["index"] for item in islice(trajectory, 50)], expected)

    def test_stream_resamples_only_bad_hwm_images_with_a_bounded_budget(self):
        def stream(threads):
            trajectory = TrajectoryStream.__new__(TrajectoryStream)
            trajectory.dataset = dataset = Fixture()
            trajectory.cfg = SimpleNamespace(vla_tasks=dataset.weights, data_profile_every=0,
                                             profile_image_io=False, trajectory_color_jitter=None,
                                             trajectory_io_threads=threads)
            trajectory.seed, trajectory.rank, trajectory.world = 231, 1, 2
            dataset.thread_reader = lambda: dataset
            return iter(trajectory)

        with closing(stream(0)) as samples:
            baseline = [sample["index"] for sample in islice(samples, 20)]
        bad = baseline[0]
        original = Fixture.__getitem__

        def read(dataset, index):
            if index == bad:
                raise CorruptHWMImageError("bad frame")
            return original(dataset, index)

        for threads in (0, 2):
            with self.subTest(threads=threads):
                with patch.object(Fixture, "__getitem__", read), closing(stream(threads)) as samples:
                    self.assertEqual([sample["index"] for sample in islice(samples, 10)],
                                     [index for index in baseline if index != bad][:10])
                with patch.object(Fixture, "__getitem__", side_effect=CorruptHWMImageError("bad frame")), \
                        closing(stream(threads)) as samples:
                    with self.assertRaisesRegex(RuntimeError, "9 consecutive unreadable HWM samples"):
                        next(samples)
