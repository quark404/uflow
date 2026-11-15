from copy import deepcopy
from dataclasses import asdict
import json
import os
from pathlib import Path
import pickle
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import lmdb
import numpy as np
import torch
import yaml

from juice.dataloader.common.preparation import DataPreparation
from juice.dataloader.trajectory import build_task_dataset
from juice.dataloader.trajectory.abc130k.dataset import ABC130KAdapter
from juice.dataloader.trajectory.abc130k.annotations import align_annotation, annotation_config, annotation_path, attach_annotations, check_annotation_snapshot
from juice.dataloader.trajectory.catalog import scan_catalog, signature
from juice.dataloader.trajectory.tasks import LANGUAGE_TASKS, TaskRule, TrajectoryTaskDataset
from juice.dataloader.trajectory.common.hwm import HWMTrajectoryAdapter
from juice.dataloader.trajectory.common.schema import EpisodeWindow, LanguageSegment
from juice.dataloader.trajectory.common.language import require_english_text
from juice.dataloader.trajectory.loader import encode_trajectory_batch
from juice.training.objectives.vla import vla_flow_loss
from tests.helpers.trajectories import FakeImageEncoder, FakeTextEncoder, toy_episode, training_config, write_pack


def language_segment(start, end, text="Pick up the towel."):
    return LanguageSegment(start, end, text, (text,), origin="synthetic-wam")


def task_dataset(episode, names, horizon=2, stride=1):
    return TrajectoryTaskDataset([episode], {episode.ref.source: {"adapter": "trajectory_test_toy"}},
                                 [TaskRule(name, horizon, stride) for name in names], ["top"], 8)


class WAMAnnotationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.pack = self.root / "train" / "test_task" / "chunk_000"
        self.identity = "test_task_episode_123"
        write_pack(self.pack, length=7, identity=self.identity)
        self.times = 1_750_000_000_000_000_000 + np.array([0, 1, 2, 5, 6, 7, 8], dtype=np.int64) * 33_333_333
        with lmdb.open(str(self.pack / "index")) as environment:
            with environment.begin(write=True) as transaction:
                transaction.put(b"0", pickle.dumps({"uuid": self.identity, "task_name": "test_task", "num_steps": 7}))
        with lmdb.open(str(self.pack / "meta")) as environment:
            with environment.begin(write=True) as transaction:
                for shard, start in enumerate((0, 4)):
                    transaction.put(f"{self.identity}/{shard}/timestamp".encode(), pickle.dumps(self.times[start:start + 4]))
        self.adapter = ABC130KAdapter()
        self.addCleanup(self.adapter.close)
        self.source = {"name": "abc", "split": "train", "paths": [str(self.pack)], "max_episodes": 1}
        self.reference = self.adapter.discover(self.source)[0]
        self.annotation_root = self.root / "annotations"
        self.path = annotation_path(self.annotation_root, self.reference)
        self.path.parent.mkdir(parents=True)
        self.document = {"meta_information": {"schema_name": "episode_annotation", "schema_version": "2.0.0"},
                         "episode_records": [{"episode_name": "episode_123", "task_name": "test_task",
                                              "data_source": str(self.pack), "stream": "camera.top.rgb",
                                              "subtask_segments": [self.segment(0, 3), self.segment(3, 7)]}]}
        self.config = {"format": "abc130k_wam_v2", "language": "en", "root": str(self.annotation_root), "on_error": "raise"}

    def segment(self, start, end):
        return {"index_range": [start, end],
                "time_range": [int(self.times[start]), int(self.times[end]) if end < 7 else int(self.times[-1]) + 33_333_333],
                "instruction_variants": {"zh": ["拿起毛巾。", "抓起毛巾。"], "en": ["Pick up the towel.", "Grasp the towel."]},
                "scene_transition": {"zh": "毛巾被拿起。", "en": "The towel is lifted."},
                "keyframe_grounding": {"source_frame_index": start, "timestamp_ns": int(self.times[start])}}

    def align(self, document=None, timestamps=None):
        return align_annotation(self.document if document is None else document, self.reference,
                                self.times if timestamps is None else timestamps, str(self.path))

    def catalog_dataset(self, preparation=None):
        self.path.write_text(json.dumps(self.document))
        self.adapter.close()
        source = {"version": 1, "name": "abc", "adapter": "abc130k_lmdb", "primary_camera": "top",
                  "catalog": str(self.root / "catalog.sqlite"), "splits": {"train": str(self.root / "train")},
                  "annotations": self.config}
        source_path = self.root / "source.yaml"
        source_path.write_text(yaml.safe_dump(source))
        scan_catalog(source_path, self.root / "work")
        task_path = self.root / "tasks.yaml"
        names = ("action_policy", "goal_prediction", "world_model", "joint_va", "joint_la", "joint_lv", "joint_lva")
        task_path.write_text(yaml.safe_dump({"version": 1, "episode_config": "source.yaml", "cameras": ["top"],
                                           "image_size": 8, "tasks": [{"name": name, "horizon": 2} for name in names]}))
        dataset = build_task_dataset(task_path, preparation=preparation)
        self.addCleanup(dataset.close)
        return dataset

    def test_prepared_catalog_reuses_context_after_close_and_pickle(self):
        dataset = self.catalog_dataset(DataPreparation(io_threads=2))
        dataset.close()
        restored = pickle.loads(pickle.dumps(dataset))
        self.addCleanup(restored.close)
        seen = set()
        with patch.object(ABC130KAdapter, "read_metadata", side_effect=AssertionError("repeated episode header")), \
             patch.object(ABC130KAdapter, "read_timestamps", side_effect=AssertionError("repeated full timestamps")):
            for index in range(len(restored)):
                item = restored[index]
                seen.add(item["task"])
                self.assertEqual(item["condition"]["instruction"], "test task")
                if item["task"] in LANGUAGE_TASKS:
                    self.assertEqual(item["target"]["language_plan"], "Pick up the towel.")
            item["action_metadata"]["language_annotation"]["sha256"] = "modified by consumer"
            self.assertNotEqual(restored[0]["action_metadata"]["language_annotation"]["sha256"], "modified by consumer")
        self.assertEqual(seen, set(dataset.counts))

    def test_prepared_context_rejects_changed_annotation_even_for_action_only(self):
        dataset = self.catalog_dataset()
        self.assertEqual(dataset.task_reference(0).rule, 0)
        self.document["episode_records"][0]["subtask_segments"][0]["instruction_variants"]["en"] = ["Move the towel."]
        self.path.write_text(json.dumps(self.document))
        with patch.object(dataset, "vision", side_effect=AssertionError("images read before stale annotation check")):
            with self.assertRaisesRegex(ValueError, "annotations changed"):
                dataset[0]

    def test_mutable_annotation_change_with_preserved_size_and_mtime_is_rejected(self):
        dataset = self.catalog_dataset()
        original = self.path.read_text()
        info = self.path.stat()
        changed = original.replace("Pick up the towel.", "Lift up the towel.")
        self.assertNotEqual(changed, original)
        self.assertEqual(len(changed.encode()), len(original.encode()))
        self.path.write_text(changed)
        os.utime(self.path, ns=(info.st_atime_ns, info.st_mtime_ns))
        with patch.object(dataset, "vision", side_effect=AssertionError("stale annotation accepted")):
            with self.assertRaisesRegex(ValueError, "annotations changed"):
                dataset[0]

    def test_immutable_bucket_annotation_snapshot_needs_no_per_sample_stat(self):
        metadata = {"language_annotation": {"origin": "/horizon-bucket/robot_lab/example/episode_annotation.json",
                                             "status": "aligned", "file_signature": [33188, 32, 1234, 42],
                                             "immutable_origin": True}}
        with patch.object(Path, "stat", side_effect=AssertionError("repeated annotation stat")):
            check_annotation_snapshot(metadata)

    def test_normalized_bucket_path_does_not_trust_escaped_mutable_annotation(self):
        metadata = {"language_annotation": {"origin": "/horizon-bucket/../tmp/example",
                                             "status": "aligned", "file_signature": [33188, 32, 1234, 42],
                                             "immutable_origin": True}}
        with patch.object(Path, "stat", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(ValueError, "annotations changed"):
                check_annotation_snapshot(metadata)

    def test_bucket_alias_to_mutable_path_does_not_get_immutable_trust(self):
        from juice.dataloader.trajectory.abc130k.annotations import immutable_annotation_path

        with patch.object(Path, "resolve", return_value=self.root / "mutable.json"):
            self.assertFalse(immutable_annotation_path(Path("/horizon-bucket/robot_lab/alias.json")))

    def test_half_open_retained_timestamps_survive_nonuniform_static_filter(self):
        segments, report = self.align()
        self.assertEqual([(segment.start_step, segment.end_step_exclusive) for segment in segments], [(0, 3), (3, 7)])
        self.assertEqual(report["covered_steps"], 7)
        self.assertFalse(report["human_verified"])
        self.assertEqual(segments[0].variants, ("Pick up the towel.", "Grasp the towel."))
        self.assertEqual(segments[0].language, "en")
        self.assertEqual(report["language"], "en")
        serialized = json.dumps([asdict(segment) for segment in segments], ensure_ascii=False)
        self.assertNotRegex(serialized, "[\u4e00-\u9fff]")
        self.assertNotIn('"zh"', serialized)

    def test_window_preserves_annotation_alignment_and_detects_mutation(self):
        self.path.write_text(json.dumps(self.document))
        self.adapter.configure({"annotations": self.config})
        expected = EpisodeWindow.from_episode(self.adapter.read_episode(self.reference), (1, 4))
        actual = self.adapter.read_window(self.reference, (1, 4))
        self.assertEqual(actual.metadata, expected.metadata)
        self.assertEqual(actual.language_segments, expected.language_segments)
        np.testing.assert_array_equal(actual.action_targets, expected.action_targets)
        self.document["episode_records"][0]["subtask_segments"][0]["instruction_variants"]["en"] = ["Move the towel."]
        self.path.write_text(json.dumps(self.document))
        updated = self.adapter.read_window(self.reference, ())
        self.assertNotEqual(updated.metadata, actual.metadata)
        self.assertEqual(updated.language_segments[0].text, "Move the towel.")

    def test_equal_pack_paths_need_no_resolution_but_aliases_still_checked(self):
        with patch.object(Path, "resolve", side_effect=AssertionError("redundant path resolution")):
            self.assertEqual(len(self.align()[0]), 2)
        alias = self.pack.parent / "chunk_alias"
        alias.symlink_to(self.pack, target_is_directory=True)
        document = deepcopy(self.document)
        document["episode_records"][0]["data_source"] = str(alias)
        self.assertEqual(len(self.align(document)[0]), 2)

    def test_annotation_size_limit_and_nonfiles_preserve_checks(self):
        episode = self.adapter.read_episode(self.reference)
        self.path.mkdir()
        attach_annotations(episode, self.config, lambda: self.fail("directory must not read timestamps"))
        self.assertEqual(episode.metadata["language_annotation"]["status"], "missing")
        self.path.rmdir()
        with self.path.open("wb") as handle:
            handle.truncate(8 * 1024 * 1024 + 1)
        with self.assertRaisesRegex(ValueError, "oversized annotation JSON"):
            attach_annotations(episode, self.config, lambda: self.fail("oversized JSON must not read timestamps"))

    def test_identity_split_camera_schema_and_raw_frame_mismatches_rejected(self):
        mutations = [lambda rec: rec.update(episode_name="episode_wrong"),
                     lambda rec: rec.update(task_name="wrong"),
                     lambda rec: rec.update(data_source=str(self.root / "val/test_task/chunk_000")),
                     lambda rec: rec.update(stream="camera.left.rgb"),
                     lambda rec: rec["subtask_segments"][1].update(index_range=[5, 7]),
                     lambda rec: rec["subtask_segments"][0]["keyframe_grounding"].update(timestamp_ns=17),
                     lambda rec: rec["subtask_segments"][1].update(index_range=[2, 7])]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                document = deepcopy(self.document)
                mutate(document["episode_records"][0])
                with self.assertRaises(ValueError):
                    self.align(document)
        for times in (self.times.astype(np.float64), self.times[::-1], self.times[:-1], np.zeros(7, dtype=np.int64)):
            with self.assertRaises(ValueError):
                self.align(timestamps=times)
        document = deepcopy(self.document)
        document["meta_information"]["schema_version"] = "3.0.0"
        with self.assertRaises(ValueError):
            self.align(document)

    def test_empty_english_does_not_fallback_to_global_or_chinese(self):
        self.document["episode_records"][0]["subtask_segments"][0]["instruction_variants"] = {"en": ["", "null"], "zh": ["拿起毛巾。"]}
        segments, report = self.align()
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].start_step, 3)
        self.assertEqual(report["covered_steps"], 4)

    def test_missing_corrupt_or_wrong_annotation_preserves_va_and_reports_failure(self):
        episode = self.adapter.read_episode(self.reference)
        attach_annotations(episode, self.config, lambda: self.fail("missing JSON must not read timestamps"))
        self.assertEqual(episode.metadata["language_annotation"]["status"], "missing")
        self.path.write_text("{broken")
        attach_annotations(episode, {**self.config, "on_error": "skip"}, lambda: self.times)
        self.assertEqual(episode.metadata["language_annotation"]["status"], "rejected")
        self.assertFalse(episode.language_segments)
        with self.assertRaisesRegex(ValueError, "invalid ABC WAM"):
            attach_annotations(episode, self.config, lambda: self.times)
        episode.validate()

    def test_real_lmdb_api_attaches_without_replacing_instruction(self):
        self.path.write_text(json.dumps(self.document, ensure_ascii=False))
        self.adapter.configure({**self.source, "annotations": self.config})
        with patch.object(self.adapter.store, "transaction", wraps=self.adapter.store.transaction) as transactions:
            episode = self.adapter.read_episode(self.reference)
        self.assertEqual(transactions.call_count, 1)
        self.assertEqual(episode.instruction, "test task")
        self.assertEqual(len(episode.language_segments), 2)
        self.assertEqual(len(episode.metadata["language_annotation"]["sha256"]), 64)
        self.adapter.close()
        hwm = HWMTrajectoryAdapter()
        self.addCleanup(hwm.close)
        hwm.configure({**self.source, "options": {"family": "abc130k"}, "annotations": self.config})
        hwm_episode = hwm.read_episode(self.reference)
        self.assertEqual(hwm_episode.language_segments, episode.language_segments)
        np.testing.assert_array_equal(hwm_episode.action_targets, episode.action_targets)

    def test_annotations_do_not_invalidate_existing_action_catalog(self):
        config = {"version": 1, "name": "abc", "adapter": "abc130k_lmdb", "splits": {"train": "/train"}, "primary_camera": "top"}
        self.assertEqual(signature(config), signature({**config, "annotations": self.config}))
        self.assertEqual(annotation_config({"annotations": self.config}), self.config)
        with self.assertRaises(ValueError):
            annotation_config({"annotations": {**self.config, "root": "relative"}})
        with self.assertRaisesRegex(ValueError, "English-only"):
            annotation_config({"annotations": {**self.config, "language": "zh"}})
        hwm = HWMTrajectoryAdapter()
        self.addCleanup(hwm.close)
        with self.assertRaisesRegex(ValueError, "only for ABC"):
            hwm.configure({"options": {"family": "agibot"}, "annotations": self.config})

    def test_inventory_distinguishes_directory_coverage_from_json_success(self):
        from scripts.data.trajectory.audit_abc_wam import audit

        self.path.write_text(json.dumps(self.document))
        missing = self.path.parent.parent / "episode_missing"
        missing.mkdir()
        catalog_path = self.root / "catalog.sqlite"
        with sqlite3.connect(catalog_path) as connection:
            connection.execute("CREATE TABLE episodes (task, pack, uuid, status, split, key, length)")
            for identity in (self.identity, "test_task_episode_missing"):
                connection.execute("INSERT INTO episodes VALUES (?, ?, ?, ?, ?, ?, ?)",
                                   ("test_task", str(self.pack), identity, "ready", "train", "0", 7))
        config = {"version": 1, "name": "abc", "adapter": "abc130k_lmdb", "primary_camera": "top",
                  "catalog": str(catalog_path), "splits": {"train": str(self.pack.parents[1])}}
        report = audit(self.annotation_root, config, self.root / "audit.json", samples=2)
        self.assertEqual(report["counts"]["catalog_matched_train"], 2)
        self.assertNotIn("annotation_files", report["counts"])
        self.assertEqual(report["sample_counts"], {"aligned": 1, "rejected": 1})
        report = audit(self.annotation_root, config, self.root / "audit-files.json", samples=2, check_files=True)
        self.assertEqual(report["counts"]["annotation_files"], 1)
        self.assertEqual(report["counts"]["missing_json"], 1)
        self.assertEqual(report["sample_counts"], {"aligned": 1})

    def test_chinese_inside_english_field_and_global_instruction_is_rejected(self):
        for text in ("Pick up 毛巾.", "拿起毛巾。", "Pick up the towel. 请小心"):
            document = deepcopy(self.document)
            document["episode_records"][0]["subtask_segments"][0]["instruction_variants"]["en"].append(text)
            with self.assertRaises(ValueError):
                self.align(document)
        self.document["episode_records"][0]["global_task_instruction"] = "roll 毛巾"
        with self.assertRaises(ValueError):
            self.align()
        episode = self.adapter.read_episode(self.reference)
        episode.instruction = "roll 毛巾"
        with self.assertRaises(ValueError):
            attach_annotations(episode, {**self.config, "on_error": "skip"}, lambda: self.times)


class WAMTaskTests(unittest.TestCase):
    def test_every_valid_anchor_within_segment_and_no_boundary_crossing(self):
        episode = toy_episode(12)
        episode.language_segments = (language_segment(0, 5), language_segment(6, 12, "Put down the towel."))
        dataset = task_dataset(episode, LANGUAGE_TASKS)
        self.addCleanup(dataset.close)
        self.assertEqual(dict(dataset.counts), {name: 7 for name in LANGUAGE_TASKS})
        for index in range(len(dataset)):
            item = dataset[index]
            self.assertIn(item["anchor_step"], (0, 1, 2, 6, 7, 8, 9))
            self.assertEqual(item["condition"]["instruction"], "move the object")
            self.assertNotIn("language_plan", item["condition"])
            self.assertIn("language_plan", item["target"])
            self.assertEqual("action" in item["target"], item["task"] != "joint_lv")
            self.assertEqual("future_vision" in item["target"], item["task"] != "joint_la")
            if item["task"] != "joint_lv":
                self.assertEqual(item["action_steps"], (item["anchor_step"] + 1, item["anchor_step"] + 2))

    def test_stride_and_missing_language_keep_va_only(self):
        episode = toy_episode(12)
        episode.language_segments = (language_segment(1, 12),)
        dataset = task_dataset(episode, ["joint_lva"], stride=3)
        self.addCleanup(dataset.close)
        self.assertEqual([dataset.task_reference(index).anchor for index in range(len(dataset))], [3, 6, 9])
        missing = task_dataset(toy_episode(), ["joint_lva", "joint_va"])
        self.addCleanup(missing.close)
        self.assertEqual(set(missing.counts), {"joint_va"})
        with self.assertRaises(ValueError):
            TaskRule("joint_lva", tail="pad")

    def test_joint_inspector_lookup_and_full_catalog_guard(self):
        from scripts.data.trajectory_tasks.inspect import inspect_joint, task_index

        episode = toy_episode(12)
        episode.language_segments = (language_segment(0, 5), language_segment(6, 12))
        episode.frame_valid[1] = False
        dataset = task_dataset(episode, ["joint_va", "joint_lva"])
        self.addCleanup(dataset.close)
        for anchor in (0, 2, 6, 7, 8, 9):
            index = task_index(dataset, "joint_lva", anchor)
            self.assertIsNotNone(index)
            self.assertEqual(dataset.task_reference(index).anchor, anchor)
        self.assertIsNone(task_index(dataset, "joint_lva", 3))
        self.assertIsNone(task_index(dataset, "joint_lva", 5))
        self.assertIsNotNone(task_index(dataset, "joint_va", 3))
        with self.assertRaisesRegex(ValueError, "one inline source"):
            inspect_joint("data/trajectory/tasks/abc130k.yaml", "not-created")

    def test_lv_needs_no_actions_but_requires_future_frame(self):
        episode = toy_episode()
        episode.language_segments = (language_segment(0, 6),)
        episode.action_valid[:] = False
        episode.frame_valid[3] = False
        dataset = task_dataset(episode, ["joint_lv", "joint_la", "joint_lva"])
        self.addCleanup(dataset.close)
        self.assertEqual(dict(dataset.counts), {"joint_lv": 2})
        self.assertEqual([dataset.task_reference(index).anchor for index in range(len(dataset))], [0, 2])

    def test_schema_overlap_and_annotation_mutation_are_rejected(self):
        episode = toy_episode()
        episode.language_segments = (language_segment(0, 4), language_segment(3, 6))
        with self.assertRaises(ValueError):
            episode.validate()
        episode.language_segments = (language_segment(0, 6),)
        dataset = task_dataset(episode, ["joint_la"])
        self.addCleanup(dataset.close)
        episode.language_segments = (language_segment(0, 6, "A different target."),)
        with patch.object(dataset, "vision") as vision:
            with self.assertRaisesRegex(ValueError, "changed"):
                dataset[0]
            vision.assert_not_called()

    def test_unknown_tokens_still_fail_before_encoding(self):
        class UnknownTokenizer:
            unk_token_id = 2

            def __call__(self, texts, max_length, **kwargs):
                result = FakeTextEncoder().tokenizer(texts, max_length, **kwargs)
                result["input_ids"][:, 0] = 2
                return result

        episode = toy_episode(width=14)
        episode.language_segments = (language_segment(0, 6),)
        dataset = task_dataset(episode, ["joint_la"])
        self.addCleanup(dataset.close)
        encoder = FakeTextEncoder()
        encoder.tokenizer = UnknownTokenizer()
        cfg = training_config("unused.yaml")
        cfg.vla_tasks = {"joint_la": 1}
        with self.assertRaisesRegex(ValueError, "unknown tokens"):
            encode_trajectory_batch([dataset[0]], cfg, "cpu", FakeImageEncoder(), encoder)

    def test_task_and_bridge_reject_chinese_inputs_or_targets(self):
        for text in ("移动物体。", "Move 物体."):
            episode = toy_episode(width=14)
            episode.instruction = text
            with self.assertRaises(ValueError):
                task_dataset(episode, ["joint_va"])
            episode.instruction = "Move the object."
            episode.language_segments = (language_segment(0, 6, text),)
            with self.assertRaises(ValueError):
                task_dataset(episode, ["joint_la"])
        episode = toy_episode(width=14)
        episode.language_segments = (language_segment(0, 6),)
        dataset = task_dataset(episode, ["joint_la"])
        self.addCleanup(dataset.close)
        cfg = training_config("unused.yaml")
        cfg.vla_tasks = {"joint_la": 1}
        for group, key in (("condition", "instruction"), ("target", "language_plan")):
            item = dataset[0]
            item[group][key] = "Move 物体."
            with self.assertRaises(ValueError):
                encode_trajectory_batch([item], cfg, "cpu", FakeImageEncoder(), FakeTextEncoder())
        require_english_text("Put the towel on the table’s left-hand side.", "test")

    def test_separate_language_encoding_and_all_joint_losses_backward(self):
        from juice.model.backbone import MMRiT, MMRiTConfig

        class TrackingEncoder(FakeTextEncoder):
            def __init__(self):
                self.calls = []

            def tokenizer(self, texts, max_length, **kwargs):
                self.calls.append(list(texts))
                result = super().tokenizer(texts, max_length, **kwargs)
                if len(self.calls) == 2:
                    result["input_ids"][:, 0] = 9
                return result

        episode = toy_episode(6, width=14)
        episode.language_segments = (language_segment(0, 6),)
        names = ["joint_la", "joint_lv", "joint_lva", "action_policy"]
        dataset = task_dataset(episode, names)
        self.addCleanup(dataset.close)
        items = [dataset[index * 4] for index in range(4)]
        for item in items:
            item["normalization"] = {"lower": [-100] * 14, "upper": [100] * 14, "provenance": "synthetic_only"}
        cfg = training_config("unused.yaml")
        cfg.vla_tasks = {name: 1 for name in names}
        text_encoder = TrackingEncoder()
        encoded = encode_trajectory_batch(items, cfg, "cpu", FakeImageEncoder(), text_encoder)
        self.assertEqual(text_encoder.calls, [["move the object"] * 4, ["Pick up the towel."] * 3])
        self.assertEqual(encoded["present"]["L"].tolist(), [True, True, True, False])
        self.assertEqual(encoded["present"]["A"].tolist(), [True, False, True, True])
        self.assertEqual(encoded["present"]["V"].tolist(), [False, True, True, False])
        self.assertFalse(torch.equal(encoded["instruction"][0], encoded["L"][0]))
        model = MMRiT(MMRiTConfig(image_latent_dim=1152, image_grid=16, text_dim=512,
            text_bottleneck_dim=4, hidden_size=16, depth=1, text_preamble_depth=1,
            num_heads=2, head_dim=8, time_tokens=1, action_dim=14))
        loss, metrics = vla_flow_loss(model, encoded, cfg)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for name in names:
            self.assertEqual(int(metrics["rows_" + name]), 1)
        for group in "LVA":
            self.assertGreater(int(metrics["active_" + group]), 0)
