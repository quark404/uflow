"""Collection loading and image read modes. Last modified: 2026-11-17."""

import json
from pathlib import Path
import pickle
import tempfile
from threading import Barrier, Event, get_ident
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import lmdb
import numpy as np
import torch
import yaml

from scripts.data.trajectory.status import collection_status, main, markdown_status
from juice.dataloader.trajectory import build_episode_dataset, build_task_dataset
from juice.dataloader.trajectory.catalog import CatalogEpisodes
from juice.dataloader.trajectory.collection import collection_sources, scan_collection
from juice.dataloader.trajectory.common.hwm import HWMTrajectoryAdapter
from tests.helpers.trajectories import write_hwm_pack


class FullTrajectoryTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for number in range(3):
            write_hwm_pack(self.root / "train" / "robotwin" / str(number), "robotwin", identity=f"robotwin-{number}")
        for number in range(2):
            write_hwm_pack(self.root / "train" / "droid" / str(number), "droid", identity=f"droid-{number}")
        write_hwm_pack(self.root / "val" / "robotwin" / "0", "robotwin", identity="robotwin-val")
        robotwin = {"dataset_type": "robotwin", "path_patterns": [str(self.root / split / "robotwin" / "*")
                                                                 for split in ("train", "val")]}
        self.inventory = {"sources": {"robotwin": robotwin, "robotwin_alias": robotwin,
                                      "droid": {"dataset_type": "droid", "path_patterns": [str(self.root / "train" / "droid" / "*")]}}}
        (self.root / "inventory.json").write_text(json.dumps(self.inventory))
        self.config = {"version": 1, "kind": "collection", "inventory": "inventory.json",
                       "catalog_root": str(self.root / "catalogs"), "normalization": {"mode": "deferred"}}
        self.collection = self.root / "collection.yaml"
        self.collection.write_text(yaml.safe_dump(self.config))
        template = Path(__file__).resolve().parents[3] / "data/trajectory/tasks/hwm.yaml"
        self.tasks_config = yaml.safe_load(template.read_text())
        self.tasks_config["episode_config"] = "collection.yaml"
        for rule in self.tasks_config["tasks"]:
            if "horizon" in rule:
                rule["horizon"] = 2
        self.tasks = self.root / "full.yaml"
        self.tasks.write_text(yaml.safe_dump(self.tasks_config))

    def scan(self, selected_sources=None):
        return scan_collection(self.collection, self.root / "work", workers=1, selected_sources=selected_sources)

    def test_collection_keeps_all_sources_open_and_closes_them(self):
        self.scan(["robotwin"])
        episodes = build_episode_dataset(self.collection, selected_sources=["robotwin"])
        self.addCleanup(episodes.close)
        first = episodes.datasets[0]
        episodes.datasets.extend(CatalogEpisodes(first.config) for _ in range(19))
        episodes.ends = [len(first) * (index + 1) for index in range(20)]
        for index in range(19):
            with episodes.read_image(index * len(first), 0, "top"):
                pass
        self.assertTrue(all(dataset.adapter is not None for dataset in episodes.datasets[:19]))
        adapter, connection = first.adapter, first.connection
        environments = dict(adapter.store.environments)
        self.assertTrue(environments)
        with episodes.read_image(0, 0, "top"):
            pass
        self.assertIs(first.adapter, adapter)
        self.assertIs(first.connection, connection)
        self.assertEqual(adapter.store.environments, environments)

        with episodes.read_image(19 * len(first), 0, "top"):
            pass
        self.assertTrue(all(dataset.adapter is not None for dataset in episodes.datasets))
        self.assertIs(first.adapter, adapter)
        episodes.close()
        self.assertTrue(all(dataset.adapter is None and dataset.connection is None for dataset in episodes.datasets))
        self.assertFalse(adapter.store.environments)

    def test_native_bulk_reads_use_threads_and_preserve_duplicate_request_order(self):
        self.scan(["robotwin"])
        episodes = build_episode_dataset(self.collection, selected_sources=["robotwin"])
        self.addCleanup(episodes.close)
        dataset = episodes.datasets[0]
        dataset.resources()
        original = dataset.adapter.read_episode
        barrier = Barrier(3)
        threads = set()

        def read(reference):
            threads.add(get_ident())
            barrier.wait(timeout=5)
            return original(reference)

        with patch.object(dataset.adapter, "read_episode", side_effect=read):
            loaded = episodes.read_many([2, 0, 1, 0], workers=3)
        self.assertEqual(len(threads), 3)
        self.assertEqual([episode.ref.uuid for episode in loaded],
                         ["robotwin-2", "robotwin-0", "robotwin-1", "robotwin-0"])
        self.assertIs(loaded[1], loaded[3])

    def test_collection_two_frame_reads_match_sequential_for_distinct_sources(self):
        self.scan()
        episodes = build_episode_dataset(self.collection)
        self.addCleanup(episodes.close)
        for index in (0, 3):
            expected = []
            for step in (0, 3):
                with episodes.read_image(index, step, "top") as image:
                    expected.append(image.tobytes())
            images = episodes.read_images(index, (0, 3), "top")
            try:
                self.assertEqual([image.tobytes() for image in images], expected)
            finally:
                for image in images:
                    image.close()
            dataset, _ = episodes.locate(index)
            self.assertIsNone(dataset.image_executor)

    def test_collection_batched_mode_reaches_every_selected_adapter(self):
        self.scan()
        episodes = build_episode_dataset(self.collection)
        self.addCleanup(episodes.close)
        episodes.set_image_read_mode("batched")
        for index in (0, 3):
            dataset, _ = episodes.locate(index)
            self.assertEqual(dataset.image_read_mode, "batched")
            dataset.resources()
            with patch.object(dataset.adapter, "read_images", wraps=dataset.adapter.read_images) as batch:
                images = episodes.read_images(index, (3, 0), "top")
            for image in images:
                image.close()
            self.assertEqual(batch.call_count, 1)

    def test_collection_overlaps_window_and_images_without_changing_samples(self):
        self.scan(["robotwin"])
        episodes = build_episode_dataset(self.collection, selected_sources=["robotwin"])
        self.addCleanup(episodes.close)
        episodes.set_image_read_mode("batched")
        dataset, _ = episodes.locate(0)
        expected = episodes.read_window(0, (1, 2, -1))
        images = episodes.read_images(0, (0, 3), "top")
        expected_pixels = [image.tobytes() for image in images]
        for image in images:
            image.close()
        barrier = Barrier(2)
        threads = set()
        window_read, image_read = dataset.adapter.read_window, dataset.adapter.read_images

        def wait_then_read(function, *args, **kwargs):
            threads.add(get_ident())
            barrier.wait(timeout=5)
            return function(*args, **kwargs)

        with patch.object(dataset.adapter, "read_window",
                          side_effect=lambda *args, **kwargs: wait_then_read(window_read, *args, **kwargs)), \
             patch.object(dataset.adapter, "read_images",
                          side_effect=lambda *args, **kwargs: wait_then_read(image_read, *args, **kwargs)):
            actual, images = episodes.read_window_and_images(0, (1, 2, -1), (0, 3), "top")
        try:
            self.assertEqual(len(threads), 2)
            self.assertEqual([image.tobytes() for image in images], expected_pixels)
            self.assertEqual(actual.ref, expected.ref)
            self.assertEqual(actual.instruction, expected.instruction)
            self.assertEqual(actual.action_fields, expected.action_fields)
            self.assertEqual(actual.action_semantics, expected.action_semantics)
            self.assertEqual(actual.metadata, expected.metadata)
            np.testing.assert_array_equal(actual.action_targets, expected.action_targets)
            np.testing.assert_array_equal(actual.action_valid, expected.action_valid)
        finally:
            for image in images:
                image.close()

    def test_overlapping_reads_close_images_when_window_fails(self):
        self.scan(["robotwin"])
        episodes = build_episode_dataset(self.collection, selected_sources=["robotwin"])
        self.addCleanup(episodes.close)
        episodes.set_image_read_mode("batched")
        dataset, _ = episodes.locate(0)
        dataset.resources()
        original = dataset.adapter.read_images
        ready = Event()
        loaded = []

        def images(*args):
            loaded.extend(original(*args))
            ready.set()
            return loaded

        def fail(*args, **kwargs):
            self.assertTrue(ready.wait(5))
            raise RuntimeError("window failed")

        with patch.object(dataset.adapter, "read_images", side_effect=images), \
             patch.object(dataset.adapter, "read_window", side_effect=fail), \
             self.assertRaisesRegex(RuntimeError, "window failed"):
            episodes.read_window_and_images(0, (1, 2), (0, 3), "top")
        self.assertEqual(len(loaded), 2)
        for image in loaded:
            with self.assertRaises(ValueError):
                image.getpixel((0, 0))

    def test_overlapping_single_image_propagates_read_failure(self):
        self.scan(["robotwin"])
        episodes = build_episode_dataset(self.collection, selected_sources=["robotwin"])
        self.addCleanup(episodes.close)
        dataset, _ = episodes.locate(0)
        dataset.resources()
        with patch.object(dataset.adapter, "read_image", side_effect=RuntimeError("image failed")), \
             self.assertRaisesRegex(RuntimeError, "image failed"):
            episodes.read_window_and_images(0, (1, 2), (0,), "top")

    def test_hwm_task_index_key_does_not_hash_source_code(self):
        from juice.dataloader.trajectory.task_cache import _file_hash, snapshot_key

        self.scan(["robotwin"])
        tasks = build_task_dataset(self.tasks, selected_sources=["robotwin"])
        self.addCleanup(tasks.close)
        source = tasks.episodes.datasets[0]
        config = SimpleNamespace(action_mode="padded", action_dim=14, action_normalization="none",
                                 text_canvas=128, state_dim=0)
        preparation = SimpleNamespace(checked=lambda fn: fn(), agree=lambda value: None, rank=0)
        args = (source, {source.config["name"]: tasks.sources[source.config["name"]]},
                tasks.rules, tasks.cameras, tasks.image_size, config, None, preparation)
        actual = snapshot_key(*args)

        def data_hash(path):
            if Path(path).suffix == ".py":
                raise AssertionError(f"source code must not be hashed: {path}")
            return _file_hash(path)

        with patch("juice.dataloader.trajectory.task_cache._file_hash", side_effect=data_hash):
            self.assertEqual(actual, snapshot_key(*args))
            config.state_dim = 1
            self.assertNotEqual(actual, snapshot_key(*args))

    def test_all_task_samples_match_sequential_reads(self):
        self.scan(["robotwin"])
        tasks = build_task_dataset(self.tasks, selected_sources=["robotwin"])
        self.addCleanup(tasks.close)
        tasks.episodes.set_image_read_mode("batched")

        def sequential(index, action_steps, steps, camera, *, anchor):
            episode = tasks.episodes.read_window(index, action_steps, anchor=anchor)
            images = (tasks.episodes.read_images(index, steps, camera) if len(steps) == 2
                      else [tasks.episodes.read_image(index, steps[0], camera)])
            return episode, images

        def equal(actual, expected):
            if isinstance(expected, torch.Tensor):
                self.assertTrue(torch.equal(actual, expected))
            elif isinstance(expected, np.ndarray):
                np.testing.assert_array_equal(actual, expected)
            elif isinstance(expected, dict):
                self.assertEqual(actual.keys(), expected.keys())
                for key in expected:
                    equal(actual[key], expected[key])
            else:
                self.assertEqual(actual, expected)

        seen = set()
        for index in range(len(tasks)):
            name = tasks.rules[tasks.task_reference(index).rule].name
            if name in seen:
                continue
            seen.add(name)
            actual = tasks[index]
            with patch.object(tasks.episodes, "read_window_and_images", side_effect=sequential):
                expected = tasks[index]
            equal(actual, expected)
        self.assertEqual(seen, {rule.name for rule in tasks.rules})

    def test_source_switching_reuses_readers_until_the_bounded_cache_evicts(self):
        from juice.dataloader.trajectory.common.schema import make_adapter

        self.scan()
        episodes = build_episode_dataset(self.collection)
        self.addCleanup(episodes.close)
        with patch("juice.dataloader.trajectory.catalog.make_adapter", wraps=make_adapter) as factory:
            episodes[0]
            episodes[3]
            episodes[0]
        self.assertEqual(factory.call_count, 2)
        self.assertIsNotNone(episodes.datasets[0].adapter)
        self.assertIsNotNone(episodes.datasets[2].adapter)
        episodes.close()
        self.assertTrue(all(dataset.adapter is None for dataset in episodes.datasets))

    def test_multiple_sources_can_reuse_one_external_instruction_lmdb(self):
        instruction_path = self.root / "shared_instructions"
        with lmdb.open(str(instruction_path), map_size=1024 * 1024) as environment:
            with environment.begin(write=True) as transaction:
                transaction.put(b"robotwin-0/instruction", pickle.dumps("Move the robotwin object."))
                transaction.put(b"droid-0/instruction", pickle.dumps("Move the droid object."))
        for family in ("robotwin", "droid"):
            self.inventory["sources"][family]["instruction_paths"] = [str(instruction_path)]
            pack = self.root / "train" / family / "0"
            with lmdb.open(str(pack / "meta")) as environment:
                with environment.begin(write=True) as transaction:
                    transaction.delete(f"{family}-0/instructions".encode())
        (self.root / "inventory.json").write_text(json.dumps(self.inventory))
        self.scan()
        episodes = build_episode_dataset(self.collection)
        self.addCleanup(episodes.close)
        self.assertEqual(episodes[0].instruction, "Move the robotwin object.")
        self.assertEqual(episodes[3].instruction, "Move the droid object.")
        first = episodes.datasets[0].adapter.store.environments[str(instruction_path.resolve())]
        second = episodes.datasets[2].adapter.store.environments[str(instruction_path.resolve())]
        self.assertIs(first, second)
        episodes.datasets[0].close()
        self.assertEqual(episodes[3].instruction, "Move the droid object.")

    def test_source_readers_remain_open_when_more_sources_are_loaded(self):
        for number in range(4):
            pack = self.root / "train" / f"extra-{number}" / "0"
            write_hwm_pack(pack, "robotwin", identity=f"extra-{number}")
            self.inventory["sources"][f"extra_{number}"] = {
                "dataset_type": "robotwin", "path_patterns": [str(pack)]}
        (self.root / "inventory.json").write_text(json.dumps(self.inventory))
        self.scan()
        episodes = build_episode_dataset(self.collection)
        self.addCleanup(episodes.close)
        for index in (0, 3, 5, 6, 7, 8):
            episodes[index]
        self.assertIsNotNone(episodes.datasets[0].adapter)
        self.assertIsNotNone(episodes.datasets[2].adapter)
        episodes[0]
        self.assertIsNotNone(episodes.datasets[0].adapter)
        self.assertEqual(sum(dataset.adapter is not None for dataset in episodes.datasets), 6)

    def test_repeated_episode_context_uses_one_catalog_row_and_fresh_public_headers(self):
        self.scan(["robotwin"])
        episodes = build_episode_dataset(self.collection, selected_sources=["robotwin"])
        self.addCleanup(episodes.close)
        dataset = episodes.datasets[0]
        dataset.resources()
        queries = []
        dataset.connection.set_trace_callback(queries.append)
        _, header = dataset.descriptor(0)
        header["instruction"] = "changed by caller"
        self.assertNotEqual(dataset.descriptor(0)[1]["instruction"], "changed by caller")
        dataset.read_window(0, (1, 2))
        with dataset.read_image(0, 0):
            pass
        self.assertEqual(sum("SELECT * FROM episodes" in query for query in queries), 1)

    def test_immutable_catalog_header_does_not_replace_current_metadata(self):
        self.scan(["robotwin"])
        episodes = build_episode_dataset(self.collection, selected_sources=["robotwin"])
        self.addCleanup(episodes.close)
        dataset = episodes.datasets[0]
        dataset.resources()
        adapter = dataset.adapter
        reference, expected_header = dataset.descriptor(0)
        expected = adapter.read_window(reference, (1, 2, -1))
        with adapter.read_image(reference, 0, "top") as image:
            expected_image = image.tobytes()
        adapter.headers.clear()
        stale = {**expected_header, "instruction": "stale catalog instruction"}
        dataset.references[int(dataset.ids[0])] = reference, json.dumps(stale)
        with patch("juice.dataloader.trajectory.catalog.is_immutable_pack", return_value=True), \
             patch.object(adapter.store, "get", wraps=adapter.store.get) as get:
            actual = episodes.read_window(0, (1, 2, -1))
            with episodes.read_image(0, 0, "top") as image:
                self.assertEqual(image.tobytes(), expected_image)
            self.assertEqual(dataset.descriptor(0)[1], stale)
        np.testing.assert_array_equal(actual.action_targets, expected.action_targets)
        np.testing.assert_array_equal(actual.action_valid, expected.action_valid)
        self.assertEqual(actual.action_semantics, expected.action_semantics)
        self.assertEqual(actual.instruction, expected.instruction)
        keys = [call.args[1] for call in get.call_args_list]
        self.assertTrue(any(key.endswith("camera_names") for key in keys), keys)

    def test_full_selection_loads_every_train_episode_and_deduplicates_aliases(self):
        self.scan()
        episodes = build_episode_dataset(self.collection)
        self.addCleanup(episodes.close)
        self.assertEqual(len(episodes), 5)
        self.assertEqual(episodes.duplicate_alias_rows, 3)
        self.assertEqual([episodes[index].ref.source for index in range(len(episodes))], ["robotwin"] * 3 + ["droid"] * 2)
        episodes.close()
        validation = build_episode_dataset(self.collection, split="val")
        self.addCleanup(validation.close)
        self.assertEqual(len(validation), 1)
        self.assertEqual(validation[0].ref.uuid, "robotwin-val")
        validation.close()
        tasks = build_task_dataset(self.tasks)
        self.addCleanup(tasks.close)
        self.assertEqual(tasks.summary()["episodes_per_source"], {"robotwin": 3, "droid": 2})
        self.assertEqual(tasks.counts["goal_prediction"], 25)
        self.assertEqual(tasks[0]["condition"]["vision"].shape, (1, 3, 224, 224))

    def test_single_source_full_does_not_require_other_catalogs_or_language_stores(self):
        self.inventory["sources"]["unavailable"] = {
            "dataset_type": "agilex", "path_patterns": [str(self.root / "unavailable")],
            "instruction_paths": [str(self.root / "missing_language")],
        }
        (self.root / "inventory.json").write_text(json.dumps(self.inventory))
        report = self.scan(["droid"])
        self.assertEqual(report["requested_sources"], ["droid"])
        episodes = build_episode_dataset(self.collection, selected_sources=["droid"])
        self.addCleanup(episodes.close)
        self.assertEqual(len(episodes), 2)
        self.assertEqual(episodes[1].ref.source, "droid")
        episodes.close()
        tasks = build_task_dataset(self.tasks, selected_sources=["droid"])
        self.addCleanup(tasks.close)
        self.assertEqual(tasks.summary()["episodes_per_source"], {"droid": 2})
        self.assertEqual(tasks[0]["source"], "droid")
        tasks.close()
        self.tasks_config["episode_sources"] = ["droid"]
        self.tasks.write_text(yaml.safe_dump(self.tasks_config))
        configured = build_task_dataset(self.tasks)
        self.addCleanup(configured.close)
        self.assertEqual(len(configured.episodes), 2)
        with self.assertRaisesRegex(ValueError, "conflicts"):
            build_task_dataset(self.tasks, selected_sources=["robotwin"])

    def test_selection_preserves_registry_order_and_cannot_expand_configured_scope(self):
        for invalid in ([], ["droid", "droid"], "droid", [None], ["unknown"]):
            with self.subTest(selection=invalid), self.assertRaises(ValueError):
                collection_sources(self.collection, invalid)
        selected, sources, _ = collection_sources(self.collection, ["droid", "robotwin"])
        self.assertEqual(selected["sources"], ["robotwin", "droid"])
        self.assertEqual([source["name"] for source in sources], ["robotwin", "droid"])
        self.config["sources"] = ["droid"]
        self.collection.write_text(yaml.safe_dump(self.config))
        with self.assertRaisesRegex(ValueError, "subset"):
            collection_sources(self.collection, ["robotwin"])

    def test_all_sources_full_fails_closed_when_a_catalog_is_missing(self):
        self.scan(["droid"])
        with self.assertRaisesRegex(ValueError, "not ready"):
            build_episode_dataset(self.collection)
        with self.assertRaisesRegex(ValueError, "not ready"):
            build_task_dataset(self.tasks)
        report = collection_status(self.collection)
        self.assertEqual(report["catalog_states"], {"missing": 2, "ready": 1})
        self.assertFalse(report["all_train_indexes_ready"])
        self.assertNotIn("eligible_episodes", report["sources"]["robotwin"]["splits"]["train"])

    def test_status_is_metadata_only_and_reports_counts_before_alias_dedup(self):
        self.scan()
        with patch.object(HWMTrajectoryAdapter, "read_episode", side_effect=AssertionError("action read")), \
             patch.object(HWMTrajectoryAdapter, "read_image", side_effect=AssertionError("image read")):
            report = collection_status(self.collection)
        self.assertEqual(report["source_count"], 3)
        self.assertEqual(report["catalog_states"], {"ready": 3})
        self.assertTrue(report["all_train_indexes_ready"])
        self.assertFalse(report["model_training_run"])
        self.assertFalse(report["task_windows_generated"])
        self.assertEqual(report["sources"]["robotwin"]["splits"]["train"]["eligible_episodes"], 3)
        self.assertEqual(report["sources"]["robotwin_alias"]["splits"]["train"]["eligible_episodes"], 3)
        self.assertEqual(report["sources"]["robotwin"]["normalization"], {"mode": "deferred"})
        self.assertIn("| robotwin | robotwin | ready | 3 | 18 | 1 | — | 是 |", markdown_status(report))

    def test_status_blocks_failed_stale_and_unreadable_catalogs(self):
        index = self.root / "train" / "droid" / "0" / "index"
        with lmdb.open(str(index)) as environment:
            with environment.begin(write=True) as transaction:
                transaction.put(b"__len__", pickle.dumps(99))
        self.scan()
        self.config["overrides"] = {"robotwin": {"camera": "other"}}
        self.collection.write_text(yaml.safe_dump(self.config))
        (self.root / "catalogs/robotwin_alias/catalog.sqlite").write_bytes(b"broken")
        report = collection_status(self.collection)
        self.assertEqual(report["catalog_states"], {"stale": 1, "unreadable": 1, "failed": 1})
        self.assertFalse(report["all_train_indexes_ready"])
        self.assertFalse(report["sources"]["droid"]["splits"]["train"]["full_index_ready"])
        self.assertIn("index length mismatch", report["sources"]["droid"]["pack_failure_examples"][0]["error"])
        with self.assertRaisesRegex(ValueError, "failed packs"):
            build_episode_dataset(self.collection, selected_sources=["droid"])

    def test_status_cli_writes_reports_and_fails_readiness_gate(self):
        output = self.root / "status.json"
        arguments = ["status", "--config", str(self.collection), "--sources", "droid", "--output", str(output), "--require-ready"]
        with patch("sys.argv", arguments), self.assertRaisesRegex(SystemExit, "unavailable"):
            main()
        self.assertEqual(json.loads(output.read_text())["source_count"], 1)
        self.assertIn("droid", output.with_suffix(".md").read_text())
        self.scan(["droid"])
        with patch("sys.argv", arguments):
            main()

    def test_repository_full_template_covers_all_sources_without_debug_caps(self):
        root = Path(__file__).resolve().parents[3]
        full = yaml.safe_load((root / "data/trajectory/tasks/hwm.yaml").read_text())
        self.assertNotIn("max_episodes", full)
        self.assertNotIn("max_episodes_per_source", full)
        self.assertNotIn("episode_sources", full)
        self.assertEqual(full["cameras"], ["top"])
        self.assertEqual(full["image_size"], 224)
        self.assertTrue(all(rule["anchor_stride"] == 1 for rule in full["tasks"]))
        self.assertEqual({rule["name"] for rule in full["tasks"]},
                         {"action_policy", "goal_prediction", "world_model", "joint_va"})
        source_config = root / "data/trajectory/tasks" / full["episode_config"]
        with patch("juice.dataloader.trajectory.collection.instruction_stamp", return_value=[1, 1]):
            _, sources, _ = collection_sources(source_config)
        self.assertEqual(len(sources), 41)
        self.assertEqual(len({source["options"]["family"] for source in sources}), 12)
        self.assertTrue(all(source["normalization"] == {"mode": "deferred"} for source in sources))


if __name__ == "__main__":
    unittest.main()
