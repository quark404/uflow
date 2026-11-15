"""CPU/Gloo regression for cooperative, fresh, in-memory data preparation."""

from collections import Counter
from dataclasses import replace
import hashlib
import os
from pathlib import Path
import pickle
import random
import socket
import tempfile
import unittest
from unittest.mock import patch

import torch
import lmdb
import torch.distributed as dist
import torch.multiprocessing as multiprocessing

from juice.dataloader.vqa.adapters.lmdb_vqa import episode_records, sample_dataset, shuffled_indices
from juice.dataloader.common.lmdb_reader import ImageReader
from juice.dataloader.common.preparation import DataPreparation, collective_preparation, trajectory_chunks
from juice.dataloader.trajectory.tasks import TaskRule, TrajectoryTaskDataset
from juice.dataloader.trajectory.common.schema import LanguageSegment
from tests.helpers.lmdb_vqa import LMDBVQAFixture, Tokenizer
from tests.helpers.trajectories import toy_episode


class CountedEpisodes:
    def __init__(self, values):
        self.values, self.reads = values, []

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        self.reads.append(index)
        return self.values[index]


def legacy_vqa(spec, cfg):
    seed = int.from_bytes(hashlib.sha256(b"fixture").digest()[:8], "big") ^ cfg.seed
    rng, records, stats = random.Random(seed), [], Counter()
    with ImageReader() as reader:
        for index in shuffled_indices(257, rng):
            selected = episode_records("fixture", spec, Path(spec["root"]) / "train", reader,
                                       index, Tokenizer(), cfg, stats)
            rng.shuffle(selected)
            records.extend(selected)
    rng.shuffle(records)
    return records


def distributed_checks(rank, world, port, spec, cfg, worker_ranks=None):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world))
    torch.set_num_threads(1)
    check = unittest.TestCase()
    with collective_preparation(rank, world, io_threads=2, worker_ranks=worker_ranks) as preparation:
        calls = []
        def square(value):
            calls.append(value)
            return value * value

        check.assertEqual(list(preparation.map(square, range(7))), [(value, value * value) for value in range(7)])
        check.assertEqual(sorted(value for peer in preparation.exchange(calls) for value in peer), list(range(7)))
        if rank >= preparation.worker_ranks:
            check.assertEqual(calls, [])
        with check.assertRaisesRegex(RuntimeError, "rank 1.*ZeroDivisionError"):
            list(preparation.map(lambda value: 1 / (value - 1), range(world)))
        with check.assertRaisesRegex(ValueError, "inputs differ"):
            preparation.agree(rank)

        values = [toy_episode(length=20, identity=f"episode-{index}") for index in range(257)]
        for index, episode in enumerate(values):
            episode.language_segments = (LanguageSegment(0, 20, "move the red object", origin="synthetic"),)
            if index < 128:
                episode.instruction = "skip"
        values[180].action_valid[5] = False
        values[200].frame_valid[4] = False
        source = {"toy": {"adapter": "trajectory_test_toy"}}
        names = ("action_policy", "goal_prediction", "world_model", "joint_va", "joint_la", "joint_lv", "joint_lva")
        rules = [TaskRule(name, horizon=2) for name in names]
        text_filter = lambda text: "filtered" if text == "skip" else None
        for iteration in range(2):
            if iteration:
                values[200].instruction = "skip"
            episodes = CountedEpisodes(values)
            dataset = TrajectoryTaskDataset(episodes, source, rules, ["top"], 8,
                                            text_filter=text_filter, preparation=preparation)
            baseline = TrajectoryTaskDataset(values, source, rules, ["top"], 8, text_filter=text_filter)
            reads = [value for peer in preparation.exchange(episodes.reads) for value in peer]
            check.assertEqual(sorted(reads), list(range(257)))
            check.assertEqual(dataset.summary(), baseline.summary())
            check.assertEqual(dataset.ends, baseline.ends)
            check.assertEqual(dataset.language_identities, baseline.language_identities)
            for index in range(0, len(dataset), max(1, len(dataset) // 23)):
                check.assertEqual(dataset.task_reference(index), baseline.task_reference(index))
                check.assertEqual(dataset[index]["task"], baseline[index]["task"])
            dataset.close()
            baseline.close()
        values[-1].ref = values[0].ref
        with check.assertRaisesRegex(ValueError, "duplicate selected episode"):
            TrajectoryTaskDataset(values, source, rules, ["top"], text_filter=text_filter, preparation=preparation)

        expected = legacy_vqa(spec, cfg)
        for limit in (0, 7, 0):
            reads = []
            def counted(*args, **kwargs):
                reads.append(args[4])
                return episode_records(*args, **kwargs)

            with patch("juice.dataloader.vqa.adapters.lmdb_vqa.episode_records", side_effect=counted):
                records, summary = sample_dataset("fixture", spec, limit, Tokenizer(), cfg, preparation=preparation)
            all_reads = [value for peer in preparation.exchange(reads) for value in peer]
            if not limit and rank >= preparation.worker_ranks:
                check.assertEqual(reads, [])
            if not limit:
                check.assertEqual(sorted(all_reads), list(range(257)))
                check.assertEqual(records, expected)
            else:
                baseline, baseline_summary = sample_dataset("fixture", spec, limit, Tokenizer(), cfg)
                check.assertEqual(records, baseline)
                check.assertEqual(summary, baseline_summary)
                check.assertEqual(len(all_reads), summary["episodes_seen"])
            check.assertEqual(summary["selected"], limit or 514)
        check.assertFalse(torch.cuda.is_initialized())
    check.assertFalse(dist.is_initialized())
    with collective_preparation(rank, world) as preparation:
        check.assertEqual(list(preparation.map(square, range(2))), [(0, 0), (1, 1)])
    check.assertFalse(dist.is_initialized())


class DataPreparationTest(unittest.TestCase):
    def test_length_balanced_chunks_cover_every_episode_and_limit_memory(self):
        lengths = [10] * 100 + [1000] * 30 + [10] * 100
        chunks = list(trajectory_chunks(lengths))
        self.assertEqual([index for start, stop in chunks for index in range(start, stop)], list(range(len(lengths))))
        self.assertTrue(all(0 < stop - start <= 64 for start, stop in chunks))
        self.assertEqual(list(trajectory_chunks([])), [])
        self.assertEqual(list(trajectory_chunks([1] * 33)), [(0, 32), (32, 33)])
        uniform_work = max(sum(lengths[start:start + 32]) for start in range(0, len(lengths), 32))
        self.assertLess(max(sum(lengths[start:stop]) for start, stop in chunks), uniform_work)

    def test_local_errors_and_empty_work(self):
        preparation = DataPreparation()
        self.assertEqual(list(preparation.map(int, [])), [])
        with self.assertRaisesRegex(ValueError, "invalid literal"):
            list(preparation.map(int, ["invalid"]))
        preparation = DataPreparation(0, 2)
        with patch.object(preparation, "exchange") as exchange:
            with self.assertRaises(TimeoutError):
                preparation.checked(lambda: (_ for _ in ()).throw(TimeoutError("phase budget")))
            exchange.assert_not_called()
        for value in (0, 17, True, 1.5):
            with self.assertRaisesRegex(ValueError, "I/O threads"):
                DataPreparation(io_threads=value)
        for value in (0, 4, True, 1.5):
            with self.assertRaisesRegex(ValueError, "worker_ranks"):
                DataPreparation(world=3, worker_ranks=value)

    def test_three_rank_equivalence_single_scan_errors_and_restart(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = LMDBVQAFixture(Path(temporary))
            records = {component: {} for component in ("index", "labels", "meta", "image")}
            for index in range(12, 257):
                identity = f"fixture:train:{index}"
                records["index"][str(index)] = {"uuid": identity, "num_steps": 1,
                                                "source_split": "train", "task_name": "fixture"}
                records["labels"][f"{identity}/question_answer"] = [(0, [(f"Color {index}?", "red"), (f"Number {index}?", "two")])]
                records["meta"][f"{identity}/camera_names"] = ["image"]
                records["image"][f"{identity}/image/0"] = fixture.buffers["red"]
            for component, entries in records.items():
                with lmdb.open(str(fixture.directory / component), map_size=4 * 1024 * 1024) as environment:
                    with environment.begin(write=True) as transaction:
                        for key, value in entries.items():
                            transaction.put(key.encode(), pickle.dumps(value, protocol=4))
            fixture.write_marker(images=257, questions=514)
            before = fixture.snapshot()
            for worker_ranks in (None, 2):
                with socket.socket() as listener:
                    listener.bind(("127.0.0.1", 0))
                    port = listener.getsockname()[1]
                multiprocessing.spawn(distributed_checks,
                                      args=(3, port, fixture.spec, replace(fixture.cfg, train_dataset_samples=[0]), worker_ranks),
                                      nprocs=3, join=True)
            self.assertEqual(fixture.snapshot(), before)


if __name__ == "__main__":
    unittest.main()
