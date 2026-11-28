"""Trajectory window and sampling regressions. Last modified: 2026-11-28."""

from pathlib import Path
from itertools import accumulate
import pickle
import random
import tempfile
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import lmdb
import numpy as np
import torch

from juice.dataloader.trajectory.abc130k.dataset import ABC130KAdapter
from juice.dataloader.trajectory.tasks import SUPPORTED_TASKS, TaskRule, TrajectoryTaskDataset
from juice.dataloader.trajectory.common.schema import EpisodeWindow, LanguageSegment
from juice.dataloader.trajectory import loader as trajectory_data
from juice.dataloader.trajectory.loader import task_partitions
from juice.training.config import TrainConfig
from tests.helpers.trajectories import source_config, write_pack


class TrajectoryWindowTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.pack = self.root / "train" / "task" / "chunk_000"
        write_pack(self.pack, length=11)
        self.adapter = ABC130KAdapter()
        self.addCleanup(self.adapter.close)
        self.source = source_config(self.pack)
        self.reference = self.adapter.discover(self.source)[0]

    def test_window_matches_full_for_order_duplicates_padding_and_unsharded(self):
        for shard_size in (None, 3, 64):
            pack = self.root / str(shard_size)
            write_pack(pack, length=11, shard_size=shard_size)
            reference = self.adapter.discover(source_config(pack))[0]
            episode = self.adapter.read_episode(reference)
            for steps in ((), (-1, -1), (0, 10, 4, 4, -1, 2), tuple(range(1, 11))):
                with self.subTest(shard_size=shard_size, steps=steps):
                    expected = EpisodeWindow.from_episode(episode, steps)
                    actual = self.adapter.read_window(reference, steps)
                    np.testing.assert_array_equal(actual.action_targets, expected.action_targets)
                    np.testing.assert_array_equal(actual.action_valid, expected.action_valid)
                    for field in ("ref", "instruction", "cameras", "action_fields", "action_semantics", "metadata"):
                        self.assertEqual(getattr(actual, field), getattr(expected, field))

    def test_only_requested_shards_are_read(self):
        with patch.object(self.adapter.store, "get_many", wraps=self.adapter.store.get_many) as reads:
            self.adapter.read_window(self.reference, (3, 4, 5, 3, -1))
        keys = [key for call in reads.call_args_list for key in call.args[1]]
        self.assertEqual(len(keys), 4)
        self.assertTrue(all(key.split("/")[1] in ("0", "1") for key in keys))
        with patch.object(self.adapter.store, "get_many", side_effect=AssertionError("unneeded action read")):
            self.adapter.read_window(self.reference, ())
            self.adapter.read_window(self.reference, (-1, -1))

    def test_full_validation_batches_both_action_fields_in_shard_order(self):
        with patch.object(self.adapter.store, "get_many", wraps=self.adapter.store.get_many) as reads:
            actual = self.adapter.read_episode(self.reference)
        self.assertEqual(reads.call_count, 1)
        keys = reads.call_args.args[1]
        self.assertEqual(len(keys), 6)
        self.assertEqual([key.split("/")[1] for key in keys], ["0", "0", "1", "1", "2", "2"])
        self.assertTrue(all(keys[position].endswith("/joint_positions") for position in range(0, 6, 2)))
        self.assertTrue(all(keys[position].endswith("/master_joint_positions") for position in range(1, 6, 2)))
        expected = self.adapter.read_window(self.reference, tuple(range(self.reference.length)))
        np.testing.assert_array_equal(actual.action_targets, expected.action_targets)
        np.testing.assert_array_equal(actual.action_valid, expected.action_valid)

    def test_invalid_indices_rejected_before_io(self):
        for steps in ((11,), (-2,), (True,), (1.0,), ("1",)):
            with self.subTest(steps=steps), patch.object(self.adapter.store, "transaction") as transaction:
                with self.assertRaisesRegex(ValueError, "action steps"):
                    self.adapter.read_window(self.reference, steps)
                transaction.assert_not_called()

    def replace_array(self, key, value):
        self.adapter.close()
        with lmdb.open(str(self.pack / "meta")) as environment:
            with environment.begin(write=True) as transaction:
                transaction.put(key.encode(), pickle.dumps(value))

    def test_nonfinite_actions_are_zero_and_masked(self):
        values = np.ones((4, 14), dtype=np.float32)
        values[1, 0] = np.nan
        values[2, 1] = np.inf
        self.replace_array("episode-1/0/observation/robot_state/joint_positions", values)
        window = self.adapter.read_window(self.reference, (1, 2, -1))
        expected = EpisodeWindow.from_episode(self.adapter.read_episode(self.reference), (1, 2, -1))
        np.testing.assert_array_equal(window.action_targets, expected.action_targets)
        np.testing.assert_array_equal(window.action_valid, expected.action_valid)
        self.assertTrue(np.isfinite(window.action_targets).all())
        self.assertFalse(window.action_valid[0, 0])
        self.assertFalse(window.action_valid[1, 1])

    def test_full_validation_still_reads_unrequested_corrupt_shards(self):
        self.replace_array("episode-1/2/observation/robot_state/joint_positions", np.zeros((1, 14)))
        self.adapter.read_window(self.reference, (1, 2))
        with self.assertRaisesRegex(ValueError, "wrong shape"):
            self.adapter.read_window(self.reference, (9,))
        with self.assertRaisesRegex(ValueError, "wrong shape"):
            self.adapter.read_episode(self.reference)

    def test_all_task_samples_match_full_episode_path(self):
        episode = self.adapter.read_episode(self.reference)
        segments = (LanguageSegment(0, 11, "Pick up the object.", origin="test"),)
        episode.language_segments = segments
        adapter = self.adapter
        reference = self.reference

        class WindowEpisodes(list):
            def read_window(self, index, steps):
                window = adapter.read_window(reference, steps)
                window.language_segments = segments
                return window

            def read_image(self, index, step, camera):
                return adapter.read_image(reference, step, camera)

        source = {"abc_fixture": self.source}
        rules = [TaskRule(name, horizon=2) for name in sorted(SUPPORTED_TASKS)]
        expected = TrajectoryTaskDataset([episode], source, rules, ["top"], 8)
        actual = TrajectoryTaskDataset(WindowEpisodes([episode]), source, rules, ["top"], 8)
        self.addCleanup(expected.close)
        self.addCleanup(actual.close)
        expected.adapters["abc_fixture"] = adapter
        self.assertEqual(actual.summary(), expected.summary())
        for index in range(len(expected)):
            first, second = expected[index], actual[index]
            for section in ("condition", "target"):
                first_section, second_section = first.pop(section), second.pop(section)
                self.assertEqual(first_section.keys(), second_section.keys())
                for key in first_section:
                    if isinstance(first_section[key], torch.Tensor):
                        torch.testing.assert_close(first_section[key], second_section[key], rtol=0, atol=0)
                    else:
                        self.assertEqual(first_section[key], second_section[key])
            self.assertEqual(first, second)


class TaskPartitionTests(unittest.TestCase):
    def test_source_weight_config_rejects_negative_nonfinite_or_zero_total(self):
        cfg = TrainConfig(run_name="weights", trajectory_config="tasks.yaml",
                          mixed_training=True, trajectory_only_training=True,
                          mixed_domain_cycle=["trajectory"], tensorboard=True,
                          action_dim=16, action_mode="padded", validation_every=1000)
        self.assertEqual(cfg.trajectory_source_weights, {})
        self.assertEqual(replace(cfg, trajectory_source_weights={"first": 0., "second": 1.})
                         .trajectory_source_weights, {"first": 0., "second": 1.})
        for invalid in (-1., float("nan"), float("inf"), True):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "finite nonnegative"):
                replace(cfg, trajectory_source_weights={"first": invalid, "second": 1.})
        with self.assertRaisesRegex(ValueError, "positive total"):
            replace(cfg, trajectory_source_weights={"first": 0., "second": 0.})

    def test_source_weighted_windows_preserve_source_mass_and_worker_probabilities(self):
        episodes = SimpleNamespace(ends=[2, 3], datasets=[
            SimpleNamespace(config={"name": name}) for name in ("large", "small")])
        dataset = SimpleNamespace(
            episodes=episodes, sources={"large": {}, "small": {}},
            blocks=[(0, 0, range(100)), (1, 1, range(12)), (2, 0, range(4))],
            ends=[100, 112, 116], rules=[TaskRule("action_policy"), TaskRule("goal_prediction")],
            counts={"action_policy": 104, "goal_prediction": 12})
        weights = {"action_policy": 3., "goal_prediction": 1.}
        rates = trajectory_data.source_weighted_window_rates(dataset, weights, {"large": 2., "small": 1.})
        _, _, cumulative = task_partitions(dataset, weights, range(116), rates)
        np.testing.assert_allclose(np.diff(np.r_[0., cumulative]), [.75, .25, .5])
        proposal = trajectory_data._SharedTaskProposal(dataset, weights, 3, rates)
        np.testing.assert_allclose(np.diff(np.r_[0., proposal.cumulative]) / proposal.max_counts, rates)
        for slot in range(3):
            indices = range(slot, 116, 3)
            _, sizes, cumulative = task_partitions(dataset, weights, indices, rates)
            np.testing.assert_allclose(np.diff(np.r_[0., cumulative]) / sizes, rates)
        with self.assertRaisesRegex(ValueError, "match every source"):
            trajectory_data.source_weighted_window_rates(dataset, weights, {"large": 2.})
        with self.assertRaisesRegex(ValueError, "no enabled task windows.*small"):
            trajectory_data.source_weighted_window_rates(
                dataset, {"action_policy": 0., "goal_prediction": 1.}, {"large": 2., "small": 1.})
        rates = trajectory_data.source_weighted_window_rates(
            dataset, {"action_policy": 0., "goal_prediction": 1.}, {"large": 2., "small": 0.})
        np.testing.assert_allclose(rates, [0., 1 / 12, 0.])
        trajectory_data.validate_weighted_slots(dataset.ends, rates, 12)
        with self.assertRaisesRegex(ValueError, "slots without positive windows"):
            trajectory_data.validate_weighted_slots(dataset.ends, rates, 13)

    def test_task_ratio_is_not_changed_by_candidate_counts(self):
        dataset = SimpleNamespace(
            blocks=[(0, 0, range(2)), (1, 1, range(20)), (2, 0, range(4))],
            ends=[2, 22, 26],
            rules=[TaskRule("action_policy"), TaskRule("world_model_no_language")],
            counts={"action_policy": 6, "world_model_no_language": 20})
        weights = {"action_policy": 3., "world_model_no_language": 1.}
        firsts, sizes, cumulative = task_partitions(dataset, weights, range(26))
        np.testing.assert_array_equal(firsts, [0, 2, 22])
        np.testing.assert_array_equal(sizes, [2, 20, 4])
        np.testing.assert_allclose(np.diff(np.r_[0., cumulative]), [1., 1., 2.])
        self.assertAlmostEqual(cumulative[-1], 4.)

    def test_shared_proposal_matches_partition_probabilities(self):
        names = ("action_policy", "goal_prediction", "joint_va", "joint_la")
        lengths, rules = (2, 13, 1, 25, 4, 17, 7), (0, 1, 2, 0, 1, 2, 0)
        counts = {name: sum(length for length, rule in zip(lengths, rules) if names[rule] == name)
                  for name in names}
        dataset = SimpleNamespace(blocks=[(number, rule, range(length))
                                          for number, (rule, length) in enumerate(zip(rules, lengths))],
                                  ends=list(accumulate(lengths)), rules=[TaskRule(name) for name in names], counts=counts)
        weights = dict(zip(names, (0.3, 1.7, 2.0, 0.0)))
        self.assertTrue(hasattr(trajectory_data, "_SharedTaskProposal"))
        for stride in (1, 2, 8, 32):
            proposal = trajectory_data._SharedTaskProposal(dataset, weights, stride)
            for slot in range(stride):
                firsts, sizes, cumulative = task_partitions(dataset, weights, range(slot, dataset.ends[-1], stride))
                expected, actual = {}, {}
                previous = 0.
                for first, count, value in zip(firsts, sizes, cumulative):
                    for offset in range(int(count)):
                        expected[int(first) + offset * stride] = (value - previous) / int(count)
                    previous = value
                previous, start = 0., 0
                for end, maximum, value in zip(proposal.ends, proposal.max_counts, proposal.cumulative):
                    first = start + (slot - start) % stride
                    for index in range(first, int(end), stride):
                        actual[index] = (value - previous) / int(maximum)
                    previous, start = value, int(end)
                self.assertEqual(expected.keys(), actual.keys())
                for index in expected:
                    self.assertAlmostEqual(expected[index], actual[index], places=13)

    def test_shared_proposal_fallback_and_reproducibility(self):
        size = 512
        dataset = SimpleNamespace(blocks=[(number, 0, range(1)) for number in range(size)],
                                  ends=list(range(1, size + 1)), rules=[TaskRule("action_policy")],
                                  counts={"action_policy": size})
        weights = {"action_policy": 1.}
        self.assertTrue(hasattr(trajectory_data, "_SharedTaskProposal"))
        proposal = trajectory_data._SharedTaskProposal(dataset, weights, size)
        first = trajectory_data._TaskSlotSampler(proposal, dataset, weights, range(size - 1, size, size),
                                                random.Random(17), max_attempts=1)
        second = trajectory_data._TaskSlotSampler(proposal, dataset, weights, range(size - 1, size, size),
                                                 random.Random(17), max_attempts=1)
        self.assertEqual([first.sample() for _ in range(100)], [second.sample() for _ in range(100)])
        self.assertIsNotNone(first.fallback)
        self.assertTrue(proposal.matches(dataset, weights, size))
        self.assertFalse(proposal.matches(dataset, {"action_policy": 2.}, size))
        self.assertFalse(proposal.matches(dataset, weights, size - 1))

    def test_vectorized_partitions_preserve_weights_order_and_random_draws(self):
        randomizer = random.Random(123)
        names = ("action_policy", "goal_prediction", "joint_va")
        blocks = [(position, position % 3, range(randomizer.randint(1, 500))) for position in range(1000)]
        counts = {name: sum(len(anchors) for _, rule, anchors in blocks if names[rule] == name) for name in names}
        dataset = SimpleNamespace(blocks=blocks, ends=list(accumulate(len(anchors) for _, _, anchors in blocks)),
                                  rules=[TaskRule(name) for name in names], counts=counts)
        weights = dict(zip(names, (1.0, .25, 2.3)))
        for workers in (1, 4, 32):
            for slot in range(workers):
                indices = range(slot, dataset.ends[-1], workers)
                partitions, expected_weights = [], []
                start = 0
                for (_, rule, _), end in zip(blocks, dataset.ends):
                    first = start + (indices.start - start) % indices.step
                    partition = range(first, end, indices.step)
                    start = end
                    if partition:
                        partitions.append(partition)
                        expected_weights.append(len(partition) * weights[names[rule]] / counts[names[rule]])
                firsts, sizes, cumulative = task_partitions(dataset, weights, indices)
                np.testing.assert_array_equal(firsts, [partition.start for partition in partitions])
                np.testing.assert_array_equal(sizes, [len(partition) for partition in partitions])
                np.testing.assert_array_equal(cumulative, list(accumulate(expected_weights)))
                original, vectorized = random.Random(slot), random.Random(slot)
                for _ in range(1000):
                    partition = original.choices(partitions, cum_weights=list(accumulate(expected_weights)), k=1)[0]
                    expected = partition[original.randrange(len(partition))]
                    selected = vectorized.choices(range(len(firsts)), cum_weights=cumulative, k=1)[0]
                    actual = int(firsts[selected]) + indices.step * vectorized.randrange(int(sizes[selected]))
                    self.assertEqual(actual, expected)
