"""Trajectory task and ABC adapter regressions.

Last modified: 2026-11-30
"""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pickle
import tempfile
from threading import Barrier
import unittest
from unittest.mock import patch

import lmdb
import numpy as np
import torch
import yaml

from juice.dataloader.trajectory import build_task_dataset
from juice.dataloader.trajectory.abc130k.dataset import ABC130KAdapter, ReadonlyStore, unpack_array
from juice.dataloader.trajectory.common.storage import HWMStore
from juice.dataloader.trajectory.tasks import TaskRule
from juice.training.config import TrainConfig
from juice.dataloader.trajectory.loader import encode_trajectory_batch, normalize_action, tile_views, TrajectoryStream, validate_dataset
from juice.training.objectives.vla import vla_flow_loss
from juice.dataloader.vla import make_vla_loader
from tests.helpers.trajectories import (
    FakeImageEncoder, FakeTextEncoder, source_config, toy_dataset, toy_episode, training_config, write_config, write_pack,
)


class TrajectoryTaskTest(unittest.TestCase):
    def test_counts_and_exact_destination_alignment(self):
        dataset = toy_dataset([TaskRule(name, horizon=2) for name in ("action_policy", "goal_prediction", "world_model")])
        self.addCleanup(dataset.close)
        self.assertEqual(dataset.counts, {"action_policy": 4, "goal_prediction": 5, "world_model": 4})
        policy = dataset[0]
        self.assertEqual(set(policy["condition"]), {"vision", "instruction"})
        self.assertEqual(set(policy["target"]), {"action", "action_mask"})
        self.assertEqual(policy["action_steps"], (1, 2))
        torch.testing.assert_close(policy["target"]["action"], torch.tensor([[2., 3.], [4., 5.]]))
        goal = dataset[4]
        self.assertEqual(goal["target_step"], 5)
        self.assertNotIn("action", goal["target"])
        world = dataset[9]
        self.assertEqual(world["target_step"], 2)
        self.assertIn("action", world["condition"])
        self.assertNotIn("action", world["target"])
        self.assertEqual(policy["condition"]["vision"].shape, (1, 3, 8, 8))

    def test_tail_padding_is_masked_not_repeated_as_truth(self):
        dataset = toy_dataset([TaskRule("world_model", horizon=4, tail="pad")])
        self.addCleanup(dataset.close)
        item = dataset[len(dataset) - 1]
        self.assertEqual(item["action_steps"], (5, -1, -1, -1))
        self.assertEqual(item["target_step"], 5)
        self.assertEqual(item["condition"]["action_mask"].sum(), 2)
        self.assertEqual(item["condition"]["action"][1:].abs().sum(), 0)

    def test_stride_and_distinct_horizons(self):
        dataset = toy_dataset([TaskRule("action_policy", horizon=3, anchor_stride=2),
                               TaskRule("world_model", horizon=1)])
        self.assertEqual(dataset.counts, {"action_policy": 2, "world_model": 5})
        self.assertEqual(dataset.task_reference(1).anchor, 2)
        self.assertEqual(dataset.task_reference(2).target_step, 1)

    def test_vectorized_chunks_preserve_masks_padding_and_episode_storage(self):
        episode = toy_episode(length=8, width=3)
        episode.action_valid[2, 1] = False
        episode.action_targets[2, 1] = np.nan
        episode.action_valid[5] = False
        rules = [TaskRule(name, horizon=4, tail="pad")
                 for name in ("action_policy", "world_model", "joint_va", "inverse_dynamics")]
        dataset = toy_dataset(rules, [episode])
        self.addCleanup(dataset.close)
        for index in range(len(dataset)):
            item = dataset[index]
            group = item["condition"] if item["task"] == "world_model" else item["target"]
            expected = np.zeros((4, 3), dtype=np.float32)
            mask = np.zeros((4, 3), dtype=bool)
            for offset, step in enumerate(item["action_steps"]):
                if step >= 0:
                    mask[offset] = episode.action_valid[step]
                    expected[offset] = np.where(mask[offset], episode.action_targets[step], 0)
            torch.testing.assert_close(group["action"], torch.from_numpy(expected))
            torch.testing.assert_close(group["action_mask"], torch.from_numpy(mask))
            group["action"].fill_(-123)
            group["action_mask"].fill_(False)
        self.assertTrue(np.isnan(episode.action_targets[2, 1]))
        self.assertEqual(episode.action_targets[7, 2], 23)
        self.assertTrue(episode.action_valid[7, 2])

    def test_episode_boundaries_and_extra_objectives(self):
        dataset = toy_dataset([TaskRule("inverse_dynamics", horizon=2), TaskRule("joint_va", horizon=2)],
                               [toy_episode(), toy_episode(length=4, identity="other")])
        self.addCleanup(dataset.close)
        for index in range(len(dataset)):
            reference = dataset.task_reference(index)
            self.assertLess(max(reference.action_steps), dataset.episodes[reference.episode].ref.length)
        inverse = dataset[0]
        self.assertIn("future_vision", inverse["condition"])
        self.assertNotIn("future_vision", inverse["target"])
        joint = dataset[4]
        self.assertIn("future_vision", joint["target"])

    def test_invalid_actions_and_terminal_frames(self):
        episode = toy_episode()
        episode.action_targets[2, 0] = np.nan
        episode.action_valid[2, 0] = False
        episode.frame_valid[-1] = False
        dataset = toy_dataset([TaskRule(name, horizon=2) for name in ("action_policy", "world_model", "goal_prediction")], [episode])
        self.addCleanup(dataset.close)
        self.assertEqual(dataset.counts, {"action_policy": 4, "world_model": 1})
        item = dataset[0]
        self.assertFalse(item["target"]["action_mask"][1, 0])
        self.assertTrue(torch.isfinite(item["target"]["action"]).all())

    def test_unknown_success_is_not_success_and_no_zero_length_task(self):
        with self.assertRaisesRegex(ValueError, "no eligible"):
            toy_dataset([TaskRule("goal_prediction", require_success=True)])
        episode = toy_episode()
        episode.success = True
        dataset = toy_dataset([TaskRule("goal_prediction", require_success=True)], [episode])
        self.assertEqual(len(dataset), 5)
        with self.assertRaises(IndexError):
            dataset.task_reference(-1)
        for kwargs in ({"horizon": 0}, {"anchor_stride": True}, {"tail": "repeat"}):
            with self.assertRaises(ValueError):
                TaskRule("action_policy", **kwargs)

    def test_multiple_native_widths_are_preserved_in_raw_dataset(self):
        dataset = toy_dataset([TaskRule("action_policy", horizon=2)],
                               [toy_episode(), toy_episode(identity="second", source="other", width=3)])
        self.addCleanup(dataset.close)
        self.assertEqual(dataset[0]["target"]["action"].shape, (2, 2))
        self.assertEqual(dataset[4]["target"]["action"].shape, (2, 3))

    def test_no_action_labels_still_allow_terminal_visual_task(self):
        episode = toy_episode(width=0)
        dataset = toy_dataset([TaskRule("goal_prediction"), TaskRule("action_policy")], [episode])
        self.addCleanup(dataset.close)
        self.assertEqual(dataset.counts, {"goal_prediction": 5})
        self.assertNotIn("action", dataset[0]["target"])


class ABCAdapterTest(unittest.TestCase):
    def test_multiple_readonly_stores_share_environment_until_last_close(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "instructions"
            path.mkdir()
            with lmdb.open(str(path), map_size=1024 * 1024) as environment:
                with environment.begin(write=True) as transaction:
                    transaction.put(b"instruction", pickle.dumps("move the object"))
            alias = Path(temporary) / "alias"
            alias.symlink_to(path, target_is_directory=True)
            first, second = ReadonlyStore(max_open=1), ReadonlyStore(max_open=1)
            try:
                self.assertEqual(first.get(path, "instruction"), "move the object")
                self.assertEqual(second.get(alias, "instruction"), "move the object")
                self.assertIs(next(iter(first.environments.values())), next(iter(second.environments.values())))
                first.close()
                self.assertEqual(second.get(path, "instruction"), "move the object")
                first.get(path, "instruction")
                second.close()
                self.assertEqual(first.get(path, "instruction"), "move the object")
            finally:
                first.close()
                second.close()
            with lmdb.open(str(path), readonly=True, lock=False) as reopened:
                self.assertIsNotNone(reopened)

    def test_shared_environment_remains_open_across_overlapping_store_transactions(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "instructions"
            path.mkdir()
            with lmdb.open(str(path), map_size=1024 * 1024) as environment:
                with environment.begin(write=True) as transaction:
                    transaction.put(b"instruction", pickle.dumps("move the object"))
            first, second = ReadonlyStore(), ReadonlyStore()
            try:
                with second.transaction(path) as transaction:
                    self.assertEqual(first.get(path, "instruction"), "move the object")
                    first.close()
                    self.assertEqual(second.get(path, "instruction", transaction=transaction), "move the object")
                second.close()
                self.assertEqual(first.get(path, "instruction"), "move the object")
            finally:
                first.close()
                second.close()

    def test_child_process_can_reopen_parent_store_path_after_fork(self):
        import multiprocessing

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "instructions"
            path.mkdir()
            with lmdb.open(str(path), map_size=1024 * 1024) as environment:
                with environment.begin(write=True) as transaction:
                    transaction.put(b"instruction", pickle.dumps("move the object"))
            parent = ReadonlyStore()
            self.addCleanup(parent.close)
            self.assertEqual(parent.get(path, "instruction"), "move the object")
            receiver, sender = multiprocessing.get_context("fork").Pipe(duplex=False)

            def read_in_child():
                child = ReadonlyStore()
                try:
                    sender.send(("ok", child.get(path, "instruction")))
                except Exception as error:
                    sender.send(("error", repr(error)))
                finally:
                    child.close()
                    sender.close()

            process = multiprocessing.get_context("fork").Process(target=read_in_child)
            process.start()
            sender.close()
            self.assertTrue(receiver.poll(10))
            result = receiver.recv()
            process.join(10)
            self.assertEqual(process.exitcode, 0)
            self.assertEqual(result, ("ok", "move the object"))
            self.assertEqual(parent.get(path, "instruction"), "move the object")

    def test_random_trajectory_reads_disable_readahead(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "pack"
            write_pack(root)
            for store_type in (ReadonlyStore, HWMStore):
                with self.subTest(store=store_type.__name__):
                    store = store_type()
                    try:
                        with patch.object(lmdb, "open", wraps=lmdb.open) as opened:
                            for component in ("meta", "image"):
                                store.environment(root / component)
                        self.assertEqual(
                            [call.kwargs for call in opened.call_args_list],
                            [dict(readonly=True, lock=False, create=False, readahead=False)] * 2,
                        )
                    finally:
                        store.close()

    def test_scan_readahead_is_metadata_only_and_cannot_change_active_handles(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "pack"
            write_pack(root)
            store = ReadonlyStore()
            try:
                with patch.object(lmdb, "open", wraps=lmdb.open) as opened:
                    store.set_readahead(True)
                    store.get(root / "meta", "episode-1/meta_data")
                    store.get(root / "image", "episode-1/top/0", array=True)
                self.assertEqual([call.kwargs["readahead"] for call in opened.call_args_list], [True, False])
                with store.transaction(root / "meta"):
                    with self.assertRaisesRegex(RuntimeError, "transactions are active"):
                        store.set_readahead(False)
                store.set_readahead(False)
                self.assertFalse(store.environments)
                with patch.object(lmdb, "open", wraps=lmdb.open) as opened:
                    store.get(root / "meta", "episode-1/meta_data")
                self.assertFalse(opened.call_args.kwargs["readahead"])
            finally:
                store.close()

    def test_parallel_transactions_pin_environments_until_reads_finish(self):
        with tempfile.TemporaryDirectory() as temporary:
            paths = [Path(temporary) / str(number) for number in range(4)]
            for number, path in enumerate(paths):
                path.mkdir()
                with lmdb.open(str(path), map_size=1024 * 1024) as environment:
                    with environment.begin(write=True) as transaction:
                        transaction.put(b"value", pickle.dumps(number))
            store, barrier = ReadonlyStore(max_open=1), Barrier(4, timeout=10)
            try:
                def read(path):
                    with store.transaction(path) as transaction:
                        barrier.wait()
                        value = store.get(path, "value", transaction=transaction)
                        barrier.wait()
                        return value

                with ThreadPoolExecutor(max_workers=4) as executor:
                    self.assertEqual(list(executor.map(read, paths)), list(range(4)))
                    self.assertEqual(list(executor.map(read, [paths[0]] * 4)), [0] * 4)
                self.assertEqual(len(store.environments), 1)
                self.assertFalse(store.active)
                with self.assertRaisesRegex(ValueError, "missing trajectory key"):
                    store.get(paths[0], "missing")
                self.assertFalse(store.active)
            finally:
                store.close()

    def test_idle_trajectory_maps_respect_byte_budget_without_evicting_active_readers(self):
        with tempfile.TemporaryDirectory() as temporary:
            paths = [Path(temporary) / name for name in ("first", "second", "large")]
            for path in paths:
                with lmdb.open(str(path), map_size=32 * 1024**2) as environment:
                    with environment.begin(write=True) as transaction:
                        transaction.put(b"value", pickle.dumps(path.name))
                        if path.name == "large":
                            transaction.put(b"large", bytes(16 * 1024**2))
            store = ReadonlyStore(max_open=64, max_mapped_bytes=12 * 1024**2)
            self.addCleanup(store.close)
            with store.transaction(paths[0]) as first:
                self.assertEqual(store.get(paths[1], "value"), "second")
                self.assertEqual(first.get(b"value"), pickle.dumps("first"))
            self.assertEqual(list(store.environments), [str(paths[0])])
            self.assertEqual(store.get(paths[2], "value"), "large")
            self.assertEqual(list(store.environments), [str(paths[0])])

    def test_batched_keys_keep_order_duplicates_and_missing_key_errors(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "meta"
            path.mkdir()
            with lmdb.open(str(path), map_size=8 * 1024 * 1024) as environment:
                with environment.begin(write=True) as transaction:
                    for number in range(260):
                        transaction.put(str(number).encode(), pickle.dumps(np.array([number], dtype=np.float32)))
                    transaction.put(b"invalid", pickle.dumps({"not": "an array"}))
            store = ReadonlyStore()
            try:
                keys = [str(number) for number in reversed(range(260))] + ["1", "1"]
                with patch.object(store, "transaction", wraps=store.transaction) as transactions:
                    values = store.get_many(path, keys, array=True)
                self.assertEqual(transactions.call_count, 1)
                self.assertEqual([int(value[0]) for value in values], [int(key) for key in keys])
                self.assertEqual(store.get_many(path, [], array=True), [])
                with self.assertRaisesRegex(ValueError, "missing trajectory key.*missing"):
                    store.get_many(path, ["0", "missing"], array=True)
                with self.assertRaisesRegex(ValueError, "only bounded numeric arrays"):
                    store.get_many(path, ["invalid"], array=True)
                self.assertIsNone(store.get(path, "missing", optional=True))
            finally:
                store.close()

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "train" / "pack"
        self.positions, self.master = write_pack(self.root)
        self.path = Path(self.temporary.name) / "tasks.yaml"
        self.source = source_config(self.root)
        write_config(self.path, self.source)

    def test_main_view_selection_ignores_unselected_missing_cameras(self):
        with lmdb.open(str(self.root / "meta")) as environment:
            with environment.begin(write=True) as transaction:
                transaction.put(b"episode-1/camera_names", pickle.dumps(["top", "left", "right"], protocol=4))
        dataset = build_task_dataset(self.path)
        self.addCleanup(dataset.close)
        self.assertEqual(dataset.episodes[0].cameras, ("top", "left", "right"))
        self.assertEqual(dataset.cameras, ("top",))
        self.assertEqual(dataset.counts, {"action_policy": 5, "goal_prediction": 6, "world_model": 5})
        for index in (0, dataset.ends[0], dataset.ends[1]):
            item = dataset[index]
            self.assertEqual(item["cameras"], ("top",))
            groups = (item["condition"], item["target"])
            for group in groups:
                for key in ("vision", "future_vision"):
                    if key in group:
                        views = group[key]
                        self.assertEqual(views.shape, (1, 3, 8, 8))
                        torch.testing.assert_close(tile_views(views), views[0].float() / 255)

    def test_shards_primitive_images_fields_and_readonly(self):
        before = {path: path.stat().st_mtime_ns for path in self.root.glob("*/data.mdb")}
        dataset = build_task_dataset(self.path)
        self.addCleanup(dataset.close)
        episode = dataset.episodes[0]
        np.testing.assert_equal(episode.action_targets[:, [6, 13]], self.master[:, [6, 13]])
        np.testing.assert_equal(episode.action_targets[:, [0, 7]], self.positions[:, [0, 7]])
        self.assertEqual(episode.ref.length, 7)
        self.assertIsNone(episode.success)
        for step in (0, 1, 3, 4, 6):
            views = dataset.vision(0, step)
            self.assertEqual(views.dtype, torch.uint8)
            self.assertGreater(int(views.max()), 0)
        dataset.close()
        self.assertEqual(before, {path: path.stat().st_mtime_ns for path in before})

    def test_unsharded_arrays(self):
        root = Path(self.temporary.name) / "flat" / "pack"
        write_pack(root, shard_size=None)
        adapter = ABC130KAdapter()
        self.addCleanup(adapter.close)
        episode = adapter.read_episode(adapter.discover(source_config(root))[0])
        self.assertEqual(episode.action_targets.shape, (7, 14))

    def test_split_isolation_duplicates_and_missing_requests(self):
        config = write_config(self.path, {**self.source, "split": "val"})
        with self.assertRaisesRegex(ValueError, "split"):
            build_task_dataset(self.path)
        config["sources"] = [self.source, {**self.source, "name": "alias"}]
        self.path.write_text(yaml.safe_dump(config))
        with self.assertRaisesRegex(ValueError, "same physical episode"):
            build_task_dataset(self.path)
        write_config(self.path, {**self.source, "episode_ids": ["missing"]})
        with self.assertRaisesRegex(ValueError, "missing"):
            build_task_dataset(self.path)
        val = Path(self.temporary.name) / "val" / "pack"
        write_pack(val)
        alias = Path(self.temporary.name) / "alias"
        alias.symlink_to(val)
        write_config(self.path, {**self.source, "paths": [str(alias)]})
        with self.assertRaisesRegex(ValueError, "validation/test"):
            build_task_dataset(self.path)

    def test_missing_images_are_errors_not_silently_replaced(self):
        root = Path(self.temporary.name) / "missing" / "pack"
        write_pack(root, missing_image=True)
        write_config(self.path, source_config(root))
        dataset = build_task_dataset(self.path)
        self.addCleanup(dataset.close)
        with self.assertRaisesRegex(ValueError, "missing trajectory key"):
            dataset.vision(0, 6)

    def test_two_worker_loader_and_deterministic_rank_partition(self):
        cfg = training_config(self.path)
        first = TrajectoryStream(cfg, 0, 2, 0)
        second = TrajectoryStream(cfg, 1, 2, 0)
        first_indices = first.indices_for_slot(0, 1)
        second_indices = second.indices_for_slot(0, 1)
        self.assertFalse(set(first_indices) & set(second_indices))
        self.assertEqual(set(first_indices) | set(second_indices), set(range(len(first.dataset))))
        self.assertEqual(first_indices, first.indices_for_slot(0, 1))
        loader = make_vla_loader(training_config(self.path, workers=2), 0, 1)
        iterator = iter(loader)
        try:
            for _ in range(3):
                items = next(iterator)
                self.assertEqual(len(items), 2)
                self.assertEqual(items[0]["condition"]["vision"].shape, (1, 3, 8, 8))
        finally:
            iterator._shutdown_workers()

    def test_shared_sampler_workers_preserve_partition_and_are_reproducible(self):
        import multiprocessing
        from juice.dataloader.trajectory.tasks import TrajectoryTaskDataset
        from juice.dataloader.trajectory import loader as trajectory_data

        if multiprocessing.get_context().get_start_method() != "fork":
            self.skipTest("shared sampler requires fork")
        cfg = training_config(self.path, workers=2)
        stream = TrajectoryStream(cfg, 0, 1, 0)
        self.addCleanup(stream.dataset.close)
        self.assertIsNotNone(getattr(stream, "_sampling_proposal", None))
        original_item = TrajectoryTaskDataset.__getitem__

        def marked(dataset, index):
            item = original_item(dataset, index)
            item["_test_index"] = index
            return item

        def consume():
            loader = torch.utils.data.DataLoader(stream, batch_size=2, num_workers=2, prefetch_factor=2,
                                                 collate_fn=trajectory_data.collate_tasks, drop_last=True)
            with patch("juice.dataloader.trajectory.loader.task_partitions",
                       side_effect=AssertionError("unexpected worker-wide partition scan")), \
                 patch.object(TrajectoryTaskDataset, "__getitem__", side_effect=marked, autospec=True):
                iterator = iter(loader)
                try:
                    batches = [next(iterator) for _ in range(6)]
                finally:
                    iterator._shutdown_workers()
            for batch_number, batch in enumerate(batches):
                self.assertTrue(all(item["_test_index"] % 2 == batch_number % 2 for item in batch))
            return [[(item["_test_index"], item["episode_id"], item["task"], item["anchor_step"], item["target_step"])
                     for item in batch] for batch in batches]

        self.assertEqual(consume(), consume())
        restored = pickle.loads(pickle.dumps(stream))
        self.addCleanup(restored.dataset.close)
        self.assertIsNone(restored._sampling_proposal)

    def test_shared_sampler_falls_back_after_task_weight_change(self):
        import multiprocessing
        from types import SimpleNamespace
        from juice.dataloader.trajectory import loader as trajectory_data

        if multiprocessing.get_context().get_start_method() != "fork":
            self.skipTest("shared sampler requires fork")
        cfg = training_config(self.path, workers=2)
        stream = TrajectoryStream(cfg, 0, 1, 0)
        self.addCleanup(stream.dataset.close)
        self.assertIsNotNone(stream._sampling_proposal)
        cfg.vla_tasks["action_policy"] = 2.
        original = trajectory_data.task_partitions
        with patch("juice.dataloader.trajectory.loader.get_worker_info", return_value=SimpleNamespace(id=0, num_workers=2)), \
             patch("juice.dataloader.trajectory.loader.task_partitions", wraps=original) as partitions:
            iterator = iter(stream)
            try:
                next(iterator)
            finally:
                iterator.close()
        self.assertEqual(partitions.call_count, 1)

    def test_shared_sampler_spawn_loader_uses_original_fallback(self):
        from juice.dataloader.trajectory.loader import collate_tasks

        cfg = training_config(self.path, workers=2)
        stream = TrajectoryStream(cfg, 0, 1, 0)
        self.addCleanup(stream.dataset.close)
        loader = torch.utils.data.DataLoader(stream, batch_size=2, num_workers=2, prefetch_factor=2,
                                             multiprocessing_context="spawn",
                                             collate_fn=collate_tasks, drop_last=True)
        iterator = iter(loader)
        try:
            batch = next(iterator)
            self.assertEqual(len(batch), 2)
        finally:
            iterator._shutdown_workers()

    def test_regeneration_and_bridge_configuration_guards(self):
        first = build_task_dataset(self.path)
        write_config(self.path, self.source, horizon=3)
        second = build_task_dataset(self.path)
        self.assertNotEqual(len(first), len(second))
        with self.assertRaisesRegex(ValueError, "horizon"):
            TrajectoryStream(training_config(self.path), 0, 1, 0)
        cfg = TrainConfig.from_yaml("tests/fixtures/data/trajectory/train_debug.yaml")
        self.assertEqual(cfg.action_dim, 14)
        task_config = yaml.safe_load(Path(cfg.trajectory_config).read_text())
        self.assertEqual(task_config["cameras"], ["top"])
        self.assertEqual(task_config["sources"][0]["max_episodes"], 1)
        cfg.train_datasets = ["bucket_vqav2_train"]
        with self.assertRaisesRegex(ValueError, "cannot be mixed"):
            cfg.__post_init__()

    def test_raw_to_latent_bridge_and_explicit_three_task_backward(self):
        from juice.model.backbone import MMRiT, MMRiTConfig

        dataset = build_task_dataset(self.path)
        self.addCleanup(dataset.close)
        cfg = training_config(self.path)
        items = [dataset[index] for index in (0, dataset.ends[0], dataset.ends[1])]
        for item in items:
            item["normalization"] = self.source["normalization"]
        encoded = encode_trajectory_batch(items, cfg, "cpu", FakeImageEncoder(), FakeTextEncoder())
        self.assertEqual(encoded["current_vision"].shape, (3, 256, 1152))
        self.assertEqual(encoded["A"].shape, (3, 2, 14))
        self.assertEqual(encoded["goal_present"].tolist(), [False, True, False])
        self.assertEqual(encoded["present"]["V"].tolist(), [False, False, True])
        self.assertEqual(encoded["V"][0].abs().sum(), 0)
        model = MMRiT(MMRiTConfig(image_latent_dim=1152, image_grid=16, text_dim=512,
            text_bottleneck_dim=4, hidden_size=16, depth=1, text_preamble_depth=1,
            num_heads=2, head_dim=8, time_tokens=1, action_dim=14))
        loss, metrics = vla_flow_loss(model, encoded, cfg)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for name in cfg.vla_tasks:
            self.assertEqual(int(metrics[f"rows_{name}"]), 1)
        self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))
        encoded["task_ids"][0] = -1
        with self.assertRaisesRegex(ValueError, "eligible"):
            vla_flow_loss(model, encoded, cfg)

    def test_raw_batch_only_marks_locally_created_zero_placeholders(self):
        from juice.dataloader.trajectory import loader as trajectory_data

        dataset = build_task_dataset(self.path)
        self.addCleanup(dataset.close)
        cfg = training_config(self.path)
        items = [dataset[index] for index in (0, dataset.ends[0], dataset.ends[1])]
        for item in items:
            item["normalization"] = self.source["normalization"]
        original = trajectory_data.prepare_record
        observed = []

        def capture(record, config, **kwargs):
            known = kwargs.get("_known_finite")
            self.assertIsNotNone(known)
            self.assertEqual(len(known), 2)
            self.assertIs(record["current_vision"], known[0])
            self.assertIs(record["instruction"], known[1])
            self.assertTrue(all(torch.count_nonzero(value) == 0 for value in known))
            observed.append(known)
            return original(record, config, **kwargs)

        with patch("juice.dataloader.trajectory.loader.prepare_record", side_effect=capture):
            trajectory_data.prepare_trajectory_batch(items, cfg, FakeTextEncoder().tokenizer)
        self.assertEqual(len(observed), len(items))

    def test_internal_placeholder_optimization_preserves_loss_and_gradients(self):
        from juice.model.backbone import MMRiT, MMRiTConfig
        from juice.dataloader.trajectory import loader as trajectory_data

        dataset = build_task_dataset(self.path)
        self.addCleanup(dataset.close)
        cfg = training_config(self.path)
        items = [dataset[index] for index in (0, dataset.ends[0], dataset.ends[1])]
        for item in items:
            item["normalization"] = self.source["normalization"]
        original = trajectory_data.prepare_record
        text_encoder, image_encoder = FakeTextEncoder(), FakeImageEncoder()

        def baseline(record, config, **kwargs):
            return original(record, config)

        with patch("juice.dataloader.trajectory.loader.prepare_record", side_effect=baseline):
            before = trajectory_data.prepare_trajectory_batch(items, cfg, text_encoder.tokenizer)
        after = trajectory_data.prepare_trajectory_batch(items, cfg, text_encoder.tokenizer)
        before = trajectory_data.encode_prepared_trajectory_batch(before, "cpu", image_encoder, text_encoder)
        after = trajectory_data.encode_prepared_trajectory_batch(after, "cpu", image_encoder, text_encoder)
        model = MMRiT(MMRiTConfig(image_latent_dim=1152, image_grid=16, text_dim=512,
            text_bottleneck_dim=4, hidden_size=16, depth=1, text_preamble_depth=1,
            num_heads=2, head_dim=8, time_tokens=1, action_dim=14))
        torch.manual_seed(92)
        before_loss, _ = vla_flow_loss(model, before, cfg)
        before_loss.backward()
        gradients = [None if parameter.grad is None else parameter.grad.clone() for parameter in model.parameters()]
        model.zero_grad(set_to_none=True)
        torch.manual_seed(92)
        after_loss, _ = vla_flow_loss(model, after, cfg)
        after_loss.backward()
        torch.testing.assert_close(before_loss, after_loss, rtol=0, atol=0)
        for expected, parameter in zip(gradients, model.parameters()):
            if expected is None:
                self.assertIsNone(parameter.grad)
            else:
                torch.testing.assert_close(expected, parameter.grad, rtol=0, atol=0)

    def test_joint_va_raw_targets_and_explicit_joint_backward(self):
        from juice.model.backbone import MMRiT, MMRiTConfig

        config = write_config(self.path, self.source)
        config["tasks"] = [{"name": "joint_va", "horizon": 2}]
        self.path.write_text(yaml.safe_dump(config))
        dataset = build_task_dataset(self.path)
        self.addCleanup(dataset.close)
        cfg = training_config(self.path)
        cfg.vla_tasks = {"joint_va": 1}
        validate_dataset(dataset, cfg)
        item = dataset[0]
        self.assertEqual(set(item["condition"]), {"vision", "instruction"})
        self.assertEqual(set(item["target"]), {"future_vision", "action", "action_mask"})
        self.assertEqual(item["target_step"], item["anchor_step"] + 2)
        self.assertEqual(item["action_steps"], (1, 2))
        torch.testing.assert_close(item["target"]["future_vision"], dataset.vision(0, 2))
        torch.testing.assert_close(item["target"]["action"], torch.from_numpy(dataset.episodes[0].action_targets[1:3]))
        item["normalization"] = self.source["normalization"]
        encoded = encode_trajectory_batch([item], cfg, "cpu", FakeImageEncoder(), FakeTextEncoder())
        self.assertTrue(encoded["present"]["V"].all())
        self.assertTrue(encoded["present"]["A"].all())
        self.assertFalse(encoded["present"]["L"].any())
        model = MMRiT(MMRiTConfig(image_latent_dim=1152, image_grid=16, text_dim=512,
            text_bottleneck_dim=4, hidden_size=16, depth=1, text_preamble_depth=1,
            num_heads=2, head_dim=8, time_tokens=1, action_dim=14))
        loss, metrics = vla_flow_loss(model, encoded, cfg)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertEqual(int(metrics["rows_joint_va"]), 1)
        self.assertGreater(int(metrics["active_V"]), 0)
        self.assertGreater(int(metrics["active_A"]), 0)
        self.assertEqual(int(metrics["active_L"]), 0)
        self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))

    def test_default_configs_enable_joint_va_and_match_debug_training_weights(self):
        for filename in (
            "data/trajectory/tasks/hwm.yaml",
            "tests/fixtures/data/trajectory/hwm_debug.yaml",
            "tests/fixtures/data/trajectory/abc130k_full.yaml",
            "tests/fixtures/data/trajectory/abc130k_debug.yaml",
        ):
            config = yaml.safe_load(Path(filename).read_text())
            joint = next(rule for rule in config["tasks"] if rule["name"] == "joint_va")
            self.assertEqual(joint, {"name": "joint_va", "horizon": 16, "anchor_stride": 1, "tail": "drop"})
        cfg = TrainConfig.from_yaml("tests/fixtures/data/trajectory/train_debug.yaml")
        config = yaml.safe_load(Path(cfg.trajectory_config).read_text())
        self.assertEqual({name for name, weight in cfg.vla_tasks.items() if weight > 0},
                         {rule["name"] for rule in config["tasks"]})

    def test_bridge_rejects_partial_dimensions_and_semantic_aliases(self):
        dataset = build_task_dataset(self.path)
        cfg = training_config(self.path)
        dataset.episodes[0].action_valid[1, 0] = False
        with self.assertRaisesRegex(ValueError, "partial per-field"):
            validate_dataset(dataset, cfg)
        dataset.episodes[0].action_valid[1, 0] = True
        other = toy_episode(source="other", identity="other", width=14)
        dataset.episodes.append(other)
        with self.assertRaisesRegex(ValueError, "layouts/semantics"):
            validate_dataset(dataset, cfg)


class TrajectorySafetyTest(unittest.TestCase):
    def test_single_view_avoids_resampling_without_changing_pixels(self):
        for height, width in ((1, 1), (8, 12), (224, 224), (224, 320)):
            pixels = (torch.arange(height * width * 3) % 256).to(torch.uint8).reshape(1, height, width, 3)
            views = pixels.permute(0, 3, 1, 2)
            expected = torch.nn.functional.interpolate(views.float() / 255, size=(height, width),
                                                       mode="bilinear", align_corners=False)[0]
            with self.subTest(height=height, width=width), \
                 patch("juice.dataloader.trajectory.loader.functional.interpolate", side_effect=AssertionError("resampling")):
                actual = tile_views(views)
                self.assertTrue(actual.is_contiguous())
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_single_view_preserves_nondefault_dtype_and_empty_input_behavior(self):
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            views = torch.arange(24, dtype=torch.uint8).reshape(1, 3, 2, 4)
            result = tile_views(views)
            self.assertEqual(result.dtype, torch.float64)
            torch.testing.assert_close(result, (views[0].float() / 255).double(), rtol=0, atol=0)
        finally:
            torch.set_default_dtype(previous)
        with self.assertRaises((ValueError, RuntimeError)):
            tile_views(torch.empty((1, 3, 0, 1), dtype=torch.uint8))

    def test_numeric_pickle_protocols_and_forbidden_globals(self):
        array = np.arange(12, dtype=np.float32).reshape(3, 4)
        for protocol in (4, 5):
            np.testing.assert_equal(unpack_array(pickle.dumps(array, protocol=protocol)), array)
        with self.assertRaises(ValueError):
            unpack_array(pickle.dumps(np.array(["not numeric"])))
        with self.assertRaises(ValueError):
            unpack_array(pickle.dumps(np.array([object()], dtype=object)))
        with tempfile.TemporaryDirectory() as temporary:
            marker = Path(temporary) / "must-not-exist"
            payload = f"cos\nsystem\n(S'touch {marker}'\ntR.".encode()
            with self.assertRaises(ValueError):
                unpack_array(payload)
            self.assertFalse(marker.exists())

    def test_normalization_masks_no_silent_clipping_and_view_layout(self):
        bounds = {"lower": [-2, 0], "upper": [2, 1], "provenance": "unit_test"}
        action = torch.tensor([[1., .5], [100., 100.]])
        mask = torch.tensor([[True, True], [False, False]])
        torch.testing.assert_close(normalize_action(action, mask, bounds), torch.tensor([[.5, 0.], [0., 0.]]))
        with self.assertRaisesRegex(ValueError, "outside"):
            normalize_action(action, torch.ones_like(mask), bounds)
        views = torch.full((3, 3, 8, 8), 255, dtype=torch.uint8)
        tiled = tile_views(views)
        self.assertEqual(tiled.shape, (3, 8, 8))
        self.assertEqual(float(tiled[:, 6:, 6:].sum()), 0)


if __name__ == "__main__":
    unittest.main()
