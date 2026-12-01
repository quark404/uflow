"""HWM trajectory contracts and batched image reads. Last modified: 2026-12-01."""

import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import lmdb
import numpy as np
import torch
import yaml

from juice.dataloader.trajectory import build_episode_dataset, build_task_dataset, normalize_episode_actions
from juice.dataloader.trajectory.catalog import discover_packs, load_source_config, scan_catalog
from juice.dataloader.trajectory.collection import collection_sources, scan_collection
from juice.dataloader.trajectory.tasks import TaskRule, TrajectoryTaskDataset
from juice.dataloader.trajectory.common.hwm import CorruptHWMImageError, HWMTrajectoryAdapter, PRIMARY_CAMERAS
from juice.dataloader.trajectory.common.normalization import NORMALIZERS, register_action_normalizer
from juice.dataloader.trajectory.common.schema import make_adapter
from juice.dataloader.trajectory.common.storage import unpack_numeric
from juice.dataloader.trajectory.loader import normalize_action
from tests.helpers.trajectories import write_hwm_pack


class HWMTrajectoryTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_worker_reuses_lmdb_handles_across_packs(self):
        paths = []
        for number in range(8):
            for kind in ("meta", "image"):
                path = self.root / str(number) / kind
                path.mkdir(parents=True)
                with lmdb.open(str(path), map_size=1024 * 1024) as environment:
                    with environment.begin(write=True) as transaction:
                        transaction.put(b"key", pickle.dumps(f"{number}/{kind}"))
                paths.append((path, f"{number}/{kind}"))
        adapter = HWMTrajectoryAdapter()
        self.addCleanup(adapter.close)
        with patch("lmdb.open", wraps=lmdb.open) as open_environment:
            for _ in range(2):
                for path, expected in paths:
                    self.assertEqual(adapter.store.get(path, "key"), expected)
            self.assertEqual(open_environment.call_count, len(paths))

    def source(self, family, name=None, shard_size=None, **kwargs):
        name = name or family
        pack = self.root / "train" / name
        joints = write_hwm_pack(pack, family, identity=name, shard_size=shard_size, **kwargs)
        source = {"version": 1, "name": name, "adapter": "hwm_lmdb", "options": {"family": family},
                  "primary_camera": "top", "catalog": str(self.root / name / "catalog.sqlite"),
                  "splits": {"train": {"patterns": [str(pack)]}}, "normalization": {"mode": "deferred"},
                  "split": "train", "paths": [str(pack)], "max_episodes": 1}
        return source, joints

    def read(self, source):
        adapter = make_adapter("hwm_lmdb", source)
        self.addCleanup(adapter.close)
        reference = adapter.discover(source)[0]
        return adapter, adapter.read_episode(reference)

    def catalog_config(self, source):
        return {key: value for key, value in source.items() if key not in ("paths", "split", "max_episodes")}

    def test_every_family_reads_native_episodes_primary_images_and_tasks(self):
        for family in PRIMARY_CAMERAS:
            with self.subTest(family=family):
                source, _ = self.source(family, shard_size=4)
                adapter, episode = self.read(source)
                self.assertEqual(episode.cameras, ("top",))
                self.assertEqual(episode.instruction, "pick object")
                with adapter.read_image(episode.ref, 0, "top") as image:
                    self.assertEqual(image.size, (12, 8))
                    self.assertEqual(image.getpixel((0, 0)), (0, 0, 255) if family == "libero" else (255, 0, 0))
                with self.assertRaisesRegex(ValueError, "primary camera"):
                    adapter.read_image(episode.ref, 0, "wrist")
                adapter.close()
                tasks = TrajectoryTaskDataset([episode], {source["name"]: source},
                                              [TaskRule("action_policy", 2), TaskRule("world_model", 2), TaskRule("goal_prediction")], ["top"], 8)
                try:
                    self.assertEqual(set(tasks.counts), {"action_policy", "world_model", "goal_prediction"})
                    self.assertEqual(tasks[0]["condition"]["vision"].shape, (1, 3, 8, 8))
                finally:
                    tasks.close()

    def test_batched_images_preserve_every_family_pixels_order_and_duplicates(self):
        for family in PRIMARY_CAMERAS:
            with self.subTest(family=family):
                source, _ = self.source(family)
                adapter, episode = self.read(source)
                steps = (3, 0, 3)
                expected = []
                for step in steps:
                    with adapter.read_image(episode.ref, step, "top") as image:
                        expected.append(image.tobytes())
                with patch.object(adapter.store, "transaction", wraps=adapter.store.transaction) as transaction:
                    images = adapter.read_images(episode.ref, steps, "top")
                try:
                    self.assertEqual([image.tobytes() for image in images], expected)
                    self.assertEqual(transaction.call_count, 1)
                finally:
                    for image in images:
                        image.close()

    def test_batched_images_close_partial_results_on_decode_failure(self):
        source, _ = self.source("robotwin")
        adapter, episode = self.read(source)
        returned = []
        original = adapter.decode_image

        def decode(payload, reference, step, camera):
            if step == 3:
                raise ValueError("bad future image")
            image = original(payload, reference, step, camera)
            returned.append(image)
            return image

        with patch.object(adapter, "decode_image", side_effect=decode):
            with self.assertRaisesRegex(ValueError, "bad future image"):
                adapter.read_images(episode.ref, (0, 3), "top")
        self.assertFalse(adapter.store.active)
        with self.assertRaises(ValueError):
            returned[0].getpixel((0, 0))

    def test_bad_image_rereads_only_failed_key_and_logs_persistent_failure(self):
        from PIL import ImageFile

        source, _ = self.source("robotwin")
        adapter, episode = self.read(source)
        ref = episode.ref
        original_load = ImageFile.ImageFile.load
        calls = []

        def load(image):
            calls.append(image)
            if len(calls) <= 2:
                raise OSError("broken data stream")
            return original_load(image)

        with patch.object(ImageFile.ImageFile, "load", load), patch.object(adapter.store, "get", wraps=adapter.store.get) as read:
            images = adapter.read_images(ref, (3,), "top")
            self.assertEqual(len(read.call_args_list), 4)
            self.assertTrue(all(call.args[1] == f"{ref.uuid}/head_camera/3" for call in read.call_args_list))
            images[0].close()

        with patch.object(adapter, "decode_image", side_effect=OSError("truncated image")) as decode, \
                patch.dict("os.environ", {"RANK": "11"}), \
                patch("juice.dataloader.trajectory.common.hwm.get_worker_info", return_value=type("Worker", (), {"id": 1})()), \
                self.assertLogs("juice.dataloader.trajectory.common.hwm", level="WARNING") as logs:
            with self.assertRaises(CorruptHWMImageError):
                adapter.read_image(ref, 4, "top")
        self.assertEqual(decode.call_count, 3)
        self.assertEqual(len(logs.output), 1)
        for value in (f"source={ref.source}", f"shard={ref.path}/image", f"episode={ref.uuid}", "frame=4", "rank=11", "worker=1"):
            self.assertIn(value, logs.output[0])

    def test_native_values_are_not_clipped_or_normalized(self):
        source, joints = self.source("robotwin")
        _, episode = self.read(source)
        np.testing.assert_array_equal(episode.action_targets, joints)
        self.assertGreater(episode.action_targets.max(), np.pi)
        with self.assertRaisesRegex(ValueError, "deferred"):
            normalize_episode_actions(episode, source["normalization"])
        with self.assertRaisesRegex(ValueError, "deferred"):
            normalize_action(torch.from_numpy(joints), torch.ones(joints.shape, dtype=torch.bool), source["normalization"])

    def test_master_gripper_and_tensor_shards_preserve_native_columns(self):
        source, joints = self.source("interna1", shard_size=4)
        _, episode = self.read(source)
        expected = joints.copy()
        expected[:, [6, 13]] += 100
        np.testing.assert_array_equal(episode.action_targets, expected)

    def test_interna1_window_matches_episode_without_loading_all_shards(self):
        from juice.dataloader.trajectory.common.schema import EpisodeWindow

        source, _ = self.source("interna1", shard_size=4)
        adapter, episode = self.read(source)
        for steps in ((0, 3, 4, 5, -1), (2, 2, -1), ()):
            with self.subTest(steps=steps):
                expected = EpisodeWindow.from_episode(episode, steps)
                with patch.object(adapter, "read_episode", side_effect=AssertionError("whole episode")):
                    actual = adapter.read_window(episode.ref, steps)
                np.testing.assert_array_equal(actual.action_targets, expected.action_targets)
                np.testing.assert_array_equal(actual.action_valid, expected.action_valid)
                self.assertEqual(actual.action_fields, expected.action_fields)
                self.assertEqual(actual.action_semantics, expected.action_semantics)

    def test_command_at_anchor_is_aligned_to_next_observation(self):
        for family in ("libero", "robocasa"):
            source, joints = self.source(family)
            adapter, episode = self.read(source)
            np.testing.assert_array_equal(episode.action_targets[1:], joints[:-1, :7])
            self.assertFalse(episode.action_valid[0].any())
            adapter.close()
            tasks = TrajectoryTaskDataset([episode], {source["name"]: source}, [TaskRule("action_policy", 2)], ["top"], 8)
            try:
                np.testing.assert_array_equal(tasks[0]["target"]["action"].numpy(), joints[:2, :7])
            finally:
                tasks.close()

    def test_skip_action_masks_without_compressing_frames(self):
        source, _ = self.source("droid")
        _, episode = self.read(source)
        self.assertEqual(episode.ref.length, 6)
        self.assertFalse(episode.action_valid[2].any())
        self.assertTrue(episode.frame_valid.all())

    def test_egodex_names_come_from_global_meta_key(self):
        source, _ = self.source("egodex")
        _, episode = self.read(source)
        self.assertEqual(episode.action_fields[:3], ("leftHand.x", "leftHand.y", "leftHand.z"))
        self.assertEqual(episode.observations["joint_state/transforms"].shape, (6, 2, 4, 4))

    def test_rh20t_excludes_wrist_and_masks_bad_timestamp_alignment(self):
        source, _ = self.source("rh20t")
        _, episode = self.read(source)
        self.assertEqual(episode.metadata["camera_mapping"], {"top": "external"})
        self.assertFalse(episode.frame_valid[2, 0])

    def test_safe_tensor_and_metadata_pickle(self):
        value = unpack_numeric(pickle.dumps({"tensor": torch.arange(4), "names": ["head"]}, protocol=4))
        self.assertEqual(value["tensor"].device.type, "cpu")
        with self.assertRaisesRegex(ValueError, "forbidden"):
            unpack_numeric(pickle.dumps(Path("unsafe")))

    def test_normalization_port_preserves_raw_values_and_validity(self):
        source, _ = self.source("robotwin")
        _, episode = self.read(source)
        original = episode.action_targets.copy()
        register_action_normalizer("unit_test", lambda values, valid, **context: values / 10)
        self.addCleanup(NORMALIZERS.pop, "unit_test")
        normalized = normalize_episode_actions(episode, {"mode": "unit_test", "provenance": "test_v1"})
        np.testing.assert_array_equal(normalized, original / 10)
        np.testing.assert_array_equal(episode.action_targets, original)

    def test_catalog_supports_source_filters_shards_and_lazy_loading(self):
        source, _ = self.source("robocasa", mobile=True)
        config = self.catalog_config(source)
        config["options"]["record_filters"] = {"if_mobile": False}
        report = scan_catalog(config, self.root / "scan")
        self.assertEqual(report["episode_issues"], 0)
        self.assertEqual(report["splits"]["train"]["eligible_episodes"], 0)
        self.assertEqual(report["splits"]["train"]["index_records"], 1)

    def test_split_globs_and_symlinks_cannot_import_test_into_train(self):
        source, _ = self.source("robotwin")
        config = self.catalog_config(source)
        config["splits"]["train"]["patterns"] = [str(self.root / "test" / "*")]
        with self.assertRaisesRegex(ValueError, "split"):
            load_source_config(config)
        outside = self.root / "test" / "pack"
        outside.mkdir(parents=True)
        alias = self.root / "alias"
        alias.symlink_to(outside, target_is_directory=True)
        config["splits"]["train"]["patterns"] = [str(alias)]
        with self.assertRaisesRegex(ValueError, "split"):
            discover_packs(load_source_config(config))

    def test_shared_language_catalog_uses_safe_single_thread_scan(self):
        first, _ = self.source("agilex")
        second, _ = self.source("agilex", name="second")
        directory = self.root / "language"
        with lmdb.open(str(directory), map_size=1024 * 1024) as environment:
            with environment.begin(write=True) as transaction:
                for source in (first, second):
                    transaction.put(f"{source['name']}/instruction".encode(), pickle.dumps("external task"))
        for source in (first, second):
            with lmdb.open(str(Path(source["paths"][0]) / "meta")) as environment:
                with environment.begin(write=True) as transaction:
                    transaction.delete(f"{source['name']}/instructions".encode())
        config = self.catalog_config(first)
        config["splits"]["train"]["patterns"] += second["paths"]
        config["options"]["instruction_paths"] = [str(directory)]
        report = scan_catalog(config, self.root / "work", workers=2)
        self.assertEqual(report["workers"], 1)
        self.assertEqual(report["requested_workers"], 2)
        self.assertEqual(report["splits"]["train"]["eligible_episodes"], 2)
        self.assertEqual(report["episode_issues"], 0)

    def test_collection_deduplicates_aliases_and_reuses_task_generation(self):
        first, _ = self.source("robotwin")
        second, _ = self.source("libero")
        inventory = {"sources": {"robotwin": {"dataset_type": "robotwin", "path_patterns": first["paths"]},
                                 "robotwin_alias": {"dataset_type": "robotwin", "path_patterns": first["paths"]},
                                 "libero": {"dataset_type": "libero", "path_patterns": second["paths"]}}}
        (self.root / "inventory.json").write_text(json.dumps(inventory))
        collection = self.root / "collection.yaml"
        collection.write_text(yaml.safe_dump({"version": 1, "kind": "collection", "inventory": "inventory.json",
                                             "catalog_root": str(self.root / "catalogs"), "normalization": {"mode": "deferred"}}))
        report = scan_collection(collection, self.root / "work", workers=1)
        self.assertEqual(report["status"], "complete")
        dataset = build_episode_dataset(collection)
        try:
            self.assertEqual(len(dataset), 2)
            self.assertEqual(dataset.duplicate_alias_rows, 1)
            self.assertEqual({dataset[index].ref.source for index in range(len(dataset))}, {"robotwin", "libero"})
            restored = pickle.loads(pickle.dumps(dataset))
            dataset.close()
            self.assertEqual(restored[0].cameras, ("top",))
            restored.close()
        finally:
            dataset.close()
        tasks_path = self.root / "tasks.yaml"
        tasks_path.write_text(yaml.safe_dump({"version": 1, "episode_config": "collection.yaml", "cameras": ["top"],
                                             "tasks": [{"name": "action_policy", "horizon": 2}], "image_size": 8}))
        tasks = build_task_dataset(tasks_path)
        try:
            self.assertEqual(tasks[0]["target"]["action"].shape[-1], 14)
            self.assertEqual(tasks[len(tasks) - 1]["target"]["action"].shape[-1], 7)
            tasks.close()
            loader = torch.utils.data.DataLoader(tasks, batch_size=1, num_workers=2, collate_fn=list)
            iterator = iter(loader)
            try:
                self.assertEqual({item[0]["target"]["action"].shape[-1] for item in iterator}, {7, 14})
            finally:
                iterator._shutdown_workers()
        finally:
            tasks.close()

    def test_libero_raw_bgr_is_flipped_and_converted_to_rgb(self):
        source, _ = self.source("libero")
        pack = Path(source["paths"][0])
        pixels = np.zeros((8, 12, 3), np.uint8)
        pixels[4:, :, 2] = 255
        with lmdb.open(str(pack / "image")) as environment:
            with environment.begin(write=True) as transaction:
                transaction.put(b"libero/agentview/0", pickle.dumps(pixels))
        adapter, episode = self.read(source)
        with adapter.read_image(episode.ref, 0, "top") as image:
            self.assertEqual(image.getpixel((0, 0)), (255, 0, 0))

    def test_egodex_stale_raw_length_requires_actual_sequences_to_match_index(self):
        source, _ = self.source("egodex")
        with lmdb.open(str(Path(source["paths"][0]) / "meta")) as environment:
            with environment.begin(write=True) as transaction:
                transaction.put(b"egodex/meta_data", pickle.dumps({"num_steps": 18}))
        _, episode = self.read(source)
        self.assertEqual(episode.ref.length, 6)
        self.assertEqual(episode.metadata["source_metadata_length"], 18)

    def test_external_instruction_lmdb_supplies_missing_episode_language(self):
        source, _ = self.source("agilex")
        with lmdb.open(str(Path(source["paths"][0]) / "meta")) as environment:
            with environment.begin(write=True) as transaction:
                transaction.delete(b"agilex/instructions")
        directory = self.root / "instructions"
        with lmdb.open(str(directory), map_size=1024 * 1024) as environment:
            with environment.begin(write=True) as transaction:
                transaction.put(b"agilex/instruction", pickle.dumps(["external language"]))
        source["options"]["instruction_paths"] = [str(directory)]
        _, episode = self.read(source)
        self.assertEqual(episode.instruction, "external language")
        self.assertTrue(episode.metadata["instruction_origin"].startswith("instruction_lmdb:"))

    def test_explicit_task_prefix_mapping_uses_language_table_not_uuid_as_prompt(self):
        source, _ = self.source("agilex")
        source["options"]["task_name_prefix_map"] = {"agilex": "known_task"}
        adapter = make_adapter("hwm_lmdb", source)
        self.addCleanup(adapter.close)
        reference = adapter.discover(source)[0]
        adapter.close()
        from dataclasses import replace

        reference = replace(reference, task="")
        with lmdb.open(str(Path(source["paths"][0]) / "meta")) as environment:
            with environment.begin(write=True) as transaction:
                transaction.delete(b"agilex/instructions")
        self.assertEqual(adapter.read_episode(reference).instruction, "known_task")

    def test_real_registry_covers_all_41_configs_and_keeps_test_separate(self):
        _, sources, _ = collection_sources("data/trajectory/sources/hwm.yaml")
        self.assertEqual(len(sources), 41)
        self.assertEqual({source["options"]["family"] for source in sources}, set(PRIMARY_CAMERAS))
        egodex = next(source for source in sources if source["name"] == "egodex")
        self.assertEqual(len(egodex["splits"]["test"]["patterns"]), 1)
        self.assertNotIn(egodex["splits"]["test"]["patterns"][0], egodex["splits"]["train"]["patterns"])


if __name__ == "__main__":
    unittest.main()
