"""Trajectory task cache tests. Last modified: 2026-11-19."""

import hashlib
import os
from dataclasses import replace
from pathlib import Path
import random
import socket
import sqlite3
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.multiprocessing as multiprocessing
import yaml
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from juice.dataloader.common.preparation import collective_preparation
from juice.dataloader.trajectory.abc130k.dataset import ABC130KAdapter
from juice.dataloader.trajectory.catalog import scan_catalog
from juice.model.representations import load_tokenizer
from juice.training.config import TrainConfig
from juice.dataloader.trajectory.loader import TrajectoryStream, _TaskSlotSampler
from juice.training.validation import split_trajectory_holdout
from tests.helpers.mixed_training import MixedDataTestCase
from tests.helpers.trajectories import write_pack


def tokenizer():
    backend = Tokenizer(models.WordLevel({"[UNK]": 0, "test": 1, "task": 2}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")


def training(path, cache=None):
    return TrainConfig(run_name="cache-test", trajectory_config=str(path), trajectory_task_cache_dir=cache,
                       image_size=8, action_dim=14, action_horizon=2, text_canvas=8, num_workers=2,
                       micro_batch_size=2, vla_tasks={"action_policy": 1, "goal_prediction": 1, "world_model": 1})


def distributed_cache(rank, port, path, cache):
    from juice.dataloader.trajectory.task_cache import read_index
    from juice.dataloader.common.trajectory_cache_io import read_once

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE="2")
    torch.set_num_threads(1)
    cfg = training(path, cache)
    with collective_preparation(rank, 2, io_threads=2) as preparation:
        stream = TrajectoryStream(cfg, rank, 2, 0, tokenizer(), preparation, build_task_cache=True)
        first = stream.dataset.task_reference(0)
        count = len(stream.dataset)
        stream.dataset.close()
    with patch.object(ABC130KAdapter, "read_episode", side_effect=AssertionError("cache rescanned episodes")), \
            patch("juice.dataloader.trajectory.task_cache.read_index", wraps=read_index) as reads:
        with collective_preparation(rank, 2, io_threads=2) as preparation:
            stream = TrajectoryStream(cfg, rank, 2, 0, tokenizer(), preparation)
            assert stream.dataset._index_generation == "loaded_persisted_task_index"
            assert stream.dataset.task_reference(0) == first
            assert len(stream.dataset) == count
            stream.dataset.close()
        assert reads.call_count == int(rank == 0), (rank, reads.call_count)
    with collective_preparation(rank, 2, io_threads=2) as preparation:
        def broken_read():
            raise ValueError("unreadable index")

        try:
            read_once(preparation, broken_read)
        except RuntimeError as error:
            assert "unreadable index" in str(error)
        else:
            raise AssertionError("leader read failure was not propagated")
        assert read_once(preparation, lambda: {"reader": rank}) == {"reader": 0}


class TrajectoryTaskCacheTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for index in range(4):
            write_pack(self.root / "train" / "test task" / f"chunk_{index:03}",
                       identity=f"test task_episode_{index}", length=7 + index)
        source = {"version": 1, "name": "abc", "adapter": "abc130k_lmdb", "primary_camera": "top",
                  "catalog": str(self.root / "catalog.sqlite"), "splits": {"train": str(self.root / "train")},
                  "normalization": {"lower": [-4] * 14, "upper": [4] * 14, "provenance": "test"}}
        self.source = self.root / "source.yaml"
        self.source.write_text(yaml.safe_dump(source))
        scan_catalog(self.source, self.root / "work")
        self.task = self.root / "task.yaml"
        self.task.write_text(yaml.safe_dump({
            "version": 1, "episode_config": "source.yaml", "cameras": ["top"], "image_size": 8,
            "tasks": [{"name": name, "horizon": 2} for name in
                      ("action_policy", "goal_prediction", "world_model")]}))
        self.cache = str(self.root / "cache")

    def assert_value_equal(self, actual, expected):
        if isinstance(expected, torch.Tensor):
            self.assertTrue(torch.equal(actual, expected))
        elif isinstance(expected, np.ndarray):
            np.testing.assert_array_equal(actual, expected)
        elif isinstance(expected, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key in expected:
                self.assert_value_equal(actual[key], expected[key])
        elif isinstance(expected, (list, tuple)):
            self.assertEqual(type(actual), type(expected))
            self.assertEqual(len(actual), len(expected))
            for left, right in zip(actual, expected):
                self.assert_value_equal(left, right)
        else:
            self.assertEqual(actual, expected)

    def test_zero_weight_reuses_index_and_excludes_task_from_training_and_validation(self):
        baseline = training(self.task, self.cache)
        built = TrajectoryStream(baseline, 0, 1, 0, tokenizer(), build_task_cache=True)
        built.dataset.close()
        cfg = replace(baseline, vla_tasks={"action_policy": .75, "goal_prediction": 0., "world_model": .25},
                      validation_every=10, validation_trajectory_episodes=1, mixed_training=True,
                      trajectory_only_training=True, action_mode="padded", mixed_domain_cycle=["trajectory"])
        with patch.object(ABC130KAdapter, "read_episode", side_effect=AssertionError("index was rescanned")):
            stream = TrajectoryStream(cfg, 0, 1, 0, tokenizer())
        self.addCleanup(stream.dataset.close)
        self.addCleanup(stream.validation.close)
        self.assertEqual(stream.dataset._index_generation, "loaded_persisted_task_index")
        self.assertEqual(set(stream.validation.dataset.counts), {"action_policy", "world_model"})
        self.assertFalse({block[0] for block in stream.validation.dataset.blocks}
                         & {block[0] for block in stream.dataset.blocks})
        sampler = _TaskSlotSampler(stream._sampling_proposal, stream.dataset, cfg.vla_tasks,
                                   range(0, len(stream.dataset), cfg.num_workers), random.Random(42))
        names = {stream.dataset.rules[stream.dataset.task_reference(sampler.sample()).rule].name
                 for _ in range(500)}
        self.assertEqual(names, {"action_policy", "world_model"})

    def test_catalog_reuse_checks_data_source_not_config_hash(self):
        from juice.dataloader.trajectory.catalog import CatalogEpisodes

        source = yaml.safe_load(self.source.read_text())
        changed = {**source, "options": {"adapter_version": 2}}
        with patch("juice.dataloader.trajectory.catalog.signature",
                   side_effect=AssertionError("runtime config must not be hashed")):
            episodes = CatalogEpisodes(changed)
            self.addCleanup(episodes.close)
            self.assertEqual(len(episodes), 4)
            with self.assertRaisesRegex(ValueError, "source"):
                CatalogEpisodes({**changed, "name": "another_dataset"})

    def test_five_tasks_require_new_cache_and_keep_holdout_disjoint(self):
        old = TrajectoryStream(training(self.task, self.cache), 0, 1, 0, tokenizer(), build_task_cache=True)
        old.dataset.close()
        names = ("action_policy", "goal_prediction", "world_model", "joint_va", "world_model_no_language")
        task = yaml.safe_load(self.task.read_text())
        task["tasks"] = [{"name": name, "horizon": 2} for name in names]
        self.task.write_text(yaml.safe_dump(task))
        cfg = replace(training(self.task, self.cache), vla_tasks=dict.fromkeys(names, 1.))
        with self.assertRaisesRegex(RuntimeError, "prepare it offline"):
            TrajectoryStream(cfg, 0, 1, 0, tokenizer())
        baseline = TrajectoryStream(replace(cfg, trajectory_task_cache_dir=None), 0, 1, 0, tokenizer())
        self.addCleanup(baseline.dataset.close)
        built = TrajectoryStream(cfg, 0, 1, 0, tokenizer(), build_task_cache=True)
        built.dataset.close()
        with patch.object(ABC130KAdapter, "read_episode", side_effect=AssertionError("cache rescanned episodes")):
            loaded = TrajectoryStream(cfg, 0, 1, 0, tokenizer())
        self.addCleanup(loaded.dataset.close)
        self.assertEqual(set(loaded.dataset.counts), set(names))
        self.assertEqual(loaded.dataset.counts, baseline.dataset.counts)
        for index in range(len(loaded.dataset)):
            self.assertEqual(loaded.dataset.task_reference(index), baseline.dataset.task_reference(index))
            self.assert_value_equal(loaded.dataset[index], baseline.dataset[index])
        holdout = SimpleNamespace(seed=19, validation_seed=None, validation_trajectory_episodes=1)
        held = split_trajectory_holdout(loaded.dataset, holdout)
        self.addCleanup(held.close)
        self.assertEqual(set(held.dataset.counts), set(names))
        self.assertEqual(set(loaded.dataset.counts), set(names))
        self.assertFalse({block[0] for block in held.dataset.blocks}
                         & {block[0] for block in loaded.dataset.blocks})
        for index in range(len(held)):
            item = held[index]
            if item["task"] == "world_model_no_language":
                self.assertNotIn("instruction", item["condition"])

    def test_build_reuse_sampling_holdout_and_corruption(self):
        cfg = training(self.task)
        baseline = TrajectoryStream(cfg, 0, 1, 0, tokenizer())
        self.addCleanup(baseline.dataset.close)
        cached_cfg = training(self.task, self.cache)
        with patch.object(ABC130KAdapter, "read_episode", side_effect=AssertionError("training rescanned episodes")):
            with self.assertRaisesRegex(RuntimeError, "prepare it offline"):
                TrajectoryStream(cached_cfg, 0, 1, 0, tokenizer())
        built = TrajectoryStream(cached_cfg, 0, 1, 0, tokenizer(), build_task_cache=True)
        self.addCleanup(built.dataset.close)
        files = list(Path(self.cache).glob("*.sqlite"))
        self.assertEqual(len(files), 1)
        with patch.object(ABC130KAdapter, "read_episode", side_effect=AssertionError("cache rescanned episodes")), \
             patch("juice.dataloader.trajectory.catalog.writable_output", side_effect=AssertionError("cache was written")):
            loaded = TrajectoryStream(cached_cfg, 0, 1, 0, tokenizer())
            changed_batch = TrajectoryStream(replace(cached_cfg, micro_batch_size=1, num_workers=1),
                                             0, 1, 0, tokenizer())
            changed_batch.dataset.close()
        self.addCleanup(loaded.dataset.close)
        self.assertEqual(loaded.dataset._index_generation, "loaded_persisted_task_index")
        self.assertEqual(loaded.dataset.counts, baseline.dataset.counts)
        self.assertEqual(loaded.dataset.source_counts, baseline.dataset.source_counts)
        self.assertEqual(loaded.dataset.filtered_counts, baseline.dataset.filtered_counts)
        self.assertEqual(loaded.dataset.config_signature, baseline.dataset.config_signature)
        self.assertEqual(len(loaded.dataset), len(baseline.dataset))
        for index in range(len(loaded.dataset)):
            self.assertEqual(loaded.dataset.task_reference(index), baseline.dataset.task_reference(index))
            self.assert_value_equal(loaded.dataset[index], baseline.dataset[index])
        for slot in range(2):
            indices = loaded.indices_for_slot(slot, 2)
            self.assertEqual(indices, baseline.indices_for_slot(slot, 2))
            streams = [baseline, loaded]
            samples = []
            for stream in streams:
                sampler = _TaskSlotSampler(stream._sampling_proposal, stream.dataset, cfg.vla_tasks,
                                           indices, random.Random(12))
                samples.append([sampler.sample() for _ in range(100)])
            self.assertEqual(*samples)
        with sqlite3.connect(files[0]) as connection:
            self.assertIsNone(connection.execute(
                "SELECT value FROM metadata WHERE key='sha256'").fetchone())
            connection.execute("INSERT OR REPLACE INTO metadata VALUES ('sha256', 'not-checked')")
        unchecked = TrajectoryStream(cached_cfg, 0, 1, 0, tokenizer())
        self.addCleanup(unchecked.dataset.close)
        self.assertEqual(unchecked.dataset.task_reference(0), loaded.dataset.task_reference(0))
        holdout = SimpleNamespace(seed=19, validation_seed=None, validation_trajectory_episodes=1)
        left = split_trajectory_holdout(baseline.dataset, holdout)
        right = split_trajectory_holdout(loaded.dataset, holdout)
        self.assertEqual(left.identities, right.identities)
        self.assertEqual(left.excluded_tasks, right.excluded_tasks)
        self.assertEqual(left.dataset.blocks, right.dataset.blocks)
        self.assertEqual(baseline.dataset.blocks, loaded.dataset.blocks)
        built.dataset.close()
        with sqlite3.connect(files[0]) as connection:
            connection.execute("UPDATE blocks SET start=-1 WHERE position=0")
        with self.assertRaisesRegex(RuntimeError, "missing or invalid"):
            TrajectoryStream(cached_cfg, 0, 1, 0, tokenizer())
        rebuilt = TrajectoryStream(cached_cfg, 0, 1, 0, tokenizer(), build_task_cache=True)
        self.addCleanup(rebuilt.dataset.close)
        self.assertNotEqual(getattr(rebuilt.dataset, "_index_generation", None), "loaded_persisted_task_index")
        self.assertEqual(rebuilt.dataset.task_reference(0), built.dataset.task_reference(0))

    def test_index_loading_avoids_sqlite_page_reads_from_storage(self):
        from juice.dataloader.trajectory.task_cache import read_index

        built = TrajectoryStream(training(self.task, self.cache), 0, 1, 0, tokenizer(), build_task_cache=True)
        self.addCleanup(built.dataset.close)
        path, = Path(self.cache).glob("*.sqlite")
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        with patch("juice.dataloader.trajectory.catalog.connect_readonly",
                   side_effect=AssertionError("SQLite is still reading storage in small pages")):
            result = read_index(path, built.dataset.episodes, built.dataset.rules)
        self.assert_value_equal(result["blocks"], built.dataset.blocks)
        self.assertEqual(result["counts"], built.dataset.counts)
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)

    def test_sequential_index_connection_is_memory_only_and_read_only(self):
        from juice.dataloader.common.trajectory_cache_io import read_index_connection

        path = self.root / "example.sqlite"
        with sqlite3.connect(path) as connection:
            connection.execute("CREATE TABLE example (value INTEGER)")
            connection.execute("INSERT INTO example VALUES (7)")
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        with read_index_connection(path) as connection:
            self.assertEqual(connection.execute("PRAGMA database_list").fetchone()[2], "")
            self.assertEqual(connection.execute("SELECT value FROM example").fetchone()[0], 7)
        with self.assertRaisesRegex(sqlite3.DatabaseError, "readonly"):
            with read_index_connection(path) as connection:
                connection.execute("UPDATE example SET value=8")
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)

    def test_sequential_index_database_errors_use_sqlite_error_contract(self):
        from juice.dataloader.common.trajectory_cache_io import read_index_connection

        path = self.root / "corrupt.sqlite"
        path.write_bytes(b"not a SQLite database")
        with self.assertRaises(sqlite3.DatabaseError):
            with read_index_connection(path) as connection:
                connection.execute("PRAGMA quick_check").fetchone()

    def test_annotation_changes_do_not_rebuild_index_automatically(self):
        source = yaml.safe_load(self.source.read_text())
        annotations = self.root / "annotations"
        annotations.mkdir()
        source["annotations"] = {"format": "abc130k_wam_v2", "root": str(annotations), "on_error": "skip"}
        self.source.write_text(yaml.safe_dump(source))
        cfg = training(self.task, self.cache)
        first = TrajectoryStream(cfg, 0, 1, 0, tokenizer(), build_task_cache=True)
        first.dataset.close()
        annotation = annotations / "test task" / "chunk_000" / "episode_0" / "episode_annotation.json"
        annotation.parent.mkdir(parents=True)
        annotation.write_text("{invalid")
        with patch.object(ABC130KAdapter, "read_episode", side_effect=AssertionError("cache rescanned episodes")):
            updated = TrajectoryStream(cfg, 0, 1, 0, tokenizer())
        updated.dataset.close()
        self.assertEqual(len(list(Path(self.cache).glob("*.sqlite"))), 1)
        task = yaml.safe_load(self.task.read_text())
        task["tasks"][0]["horizon"] = 3
        self.task.write_text(yaml.safe_dump(task))
        with self.assertRaisesRegex(ValueError, "action_horizon"):
            TrajectoryStream(cfg, 0, 1, 0, tokenizer(), build_task_cache=True)
        self.assertEqual(len(list(Path(self.cache).glob("*.sqlite"))), 1)

    def test_cpu_preparation_cli_populates_training_cache(self):
        tokenizer_dir = self.root / "tokenizer"
        tokenizer().save_pretrained(tokenizer_dir)
        config_path = self.root / "training.yaml"
        config_path.write_text(yaml.safe_dump(training(self.task).to_dict()))
        env = {**os.environ, "JUICE_T5_DIR": str(tokenizer_dir), "TOKENIZERS_PARALLELISM": "false"}
        command = [sys.executable, "-m", "scripts.train.prepare_trajectory_cache",
                   "--config", str(config_path), "--cache-dir", self.cache]
        result = subprocess.run(command, env=env, text=True, capture_output=True, check=True)
        self.assertIn('"event": "trajectory_cache_preparation_finished"', result.stdout)
        with patch.dict(os.environ, {"JUICE_T5_DIR": str(tokenizer_dir)}), \
             patch.object(ABC130KAdapter, "read_episode", side_effect=AssertionError("cache rescanned episodes")):
            stream = TrajectoryStream(training(self.task, self.cache), 0, 1, 0, load_tokenizer(canvas=8))
            self.addCleanup(stream.dataset.close)
            self.assertEqual(stream.dataset._index_generation, "loaded_persisted_task_index")

    def test_two_rank_preparation_and_reuse(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        multiprocessing.spawn(distributed_cache, args=(port, str(self.task), self.cache), nprocs=2, join=True)

    def test_tokenizer_change_reuses_index_without_pack_fingerprint(self):
        cfg = training(self.task, self.cache)
        first = TrajectoryStream(cfg, 0, 1, 0, tokenizer(), build_task_cache=True)
        first.dataset.close()
        changed = tokenizer()
        changed.add_tokens(["new-token"])
        with patch.object(ABC130KAdapter, "read_episode", side_effect=AssertionError("cache rescanned episodes")):
            second = TrajectoryStream(cfg, 0, 1, 0, changed)
        second.dataset.close()
        self.assertEqual(len(list(Path(self.cache).glob("*.sqlite"))), 1)
        data_file = self.root / "train" / "test task" / "chunk_000" / "meta" / "data.mdb"
        stamp = data_file.stat().st_mtime_ns
        os.utime(data_file, ns=(stamp, stamp + 1_000_000_000))
        stream = TrajectoryStream(cfg, 0, 1, 0, tokenizer())
        self.addCleanup(stream.dataset.close)
        self.assertEqual(stream.dataset[0]["source"], "abc")

    def test_config_rejects_nonabsolute_or_missing_trajectory(self):
        with self.assertRaisesRegex(ValueError, "absolute path"):
            training(self.task, "relative")
        with self.assertRaisesRegex(ValueError, "trajectory_config"):
            TrainConfig(run_name="bad", trajectory_task_cache_dir=self.cache)


class MixedTrajectoryCacheTest(MixedDataTestCase):
    def test_two_cpu_steps_match_without_and_with_cached_index(self):
        from juice.dataloader.mixed import make_mixed_loader, prepare_mixed_window
        from juice.training.engine import build_model
        from juice.dataloader.trajectory.loader import encode_prepared_trajectory_batch
        from juice.training.objectives.vla import vla_flow_loss

        for index in (1, 2):
            write_pack(self.root / "trajectory/train/task" / f"chunk_{index:03}", identity=f"episode-{index}")
        source = self.root / "catalog-source.yaml"
        source.write_text(yaml.safe_dump({
            "version": 1, "name": self.source["name"], "adapter": "abc130k_lmdb",
            "primary_camera": "top", "catalog": str(self.root / "trajectory.sqlite"),
            "splits": {"train": str(self.root / "trajectory/train")}, "normalization": self.source["normalization"]}))
        scan_catalog(source, self.root / "scan")
        task = yaml.safe_load(self.path.read_text())
        task.pop("sources")
        task["episode_config"] = source.name
        self.path.write_text(yaml.safe_dump(task))

        def make_tokenizer():
            words = ["[PAD]", "[EOS]", "[UNK]", "Question", "Answer", ":", "Color", "Number", "?",
                     "red", "two", "test", "task", *(str(index) for index in range(12))]
            backend = Tokenizer(models.WordLevel({word: index for index, word in enumerate(words)}, unk_token="[UNK]"))
            backend.pre_tokenizer = pre_tokenizers.Whitespace()
            backend.post_processor = processors.TemplateProcessing(single="$A [EOS]", special_tokens=[("[EOS]", 1)])
            return PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", eos_token="[EOS]",
                                           unk_token="[UNK]")

        def run(cfg):
            torch.manual_seed(17)
            self.text_encoder.tokenizer = make_tokenizer()
            loader = make_mixed_loader(cfg, 0, 1, self.text_encoder.tokenizer)
            iterator = iter(loader)
            model = build_model(cfg)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
            losses, identities = [], []
            try:
                for _ in range(2):
                    optimizer.zero_grad(set_to_none=True)
                    batches = [next(iterator) for _ in range(cfg.grad_accum_steps)]
                    identities.append([(item.get("sample_id"), item.get("episode_id"), item.get("anchor_step"))
                                       for batch in batches for item in batch["items"]])
                    window = prepare_mixed_window(batches, cfg, self.text_encoder.tokenizer, "cpu")
                    for prepared, normalization in window:
                        encoded = encode_prepared_trajectory_batch(
                            prepared, "cpu", self.image_encoder, self.text_encoder)
                        loss, _ = vla_flow_loss(model, encoded, cfg, loss_normalization=normalization)
                        self.assertTrue(torch.isfinite(loss))
                        losses.append(loss.item())
                        (loss / cfg.grad_accum_steps).backward()
                    optimizer.step()
            finally:
                iterator.close()
                loader.loaders["trajectory"].dataset.dataset.close()
            return losses, identities, {name: value.detach().clone() for name, value in model.state_dict().items()}

        base = replace(self.cfg, num_workers=0)
        cached = replace(base, trajectory_task_cache_dir=str(self.root / "task-cache"))
        expected = run(base)
        prepared = TrajectoryStream(cached, 0, 1, 0, make_tokenizer(), build_task_cache=True)
        prepared.dataset.close()
        with patch.object(ABC130KAdapter, "read_episode", side_effect=AssertionError("cache rescanned episodes")):
            actual = run(cached)
        self.assertEqual(expected[:2], actual[:2])
        for name in expected[2]:
            self.assertTrue(torch.equal(expected[2][name], actual[2][name]), name)


if __name__ == "__main__":
    unittest.main()
