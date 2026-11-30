"""Native LMDB schema, read-only access, data isolation and actual worker tests. Last modified: 2026-11-30."""

from collections import Counter
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import tempfile
import threading
import unittest
from unittest import mock

import torch
from PIL import Image

try:
    import lmdb
except ImportError:
    lmdb = None

from juice.dataloader.vqa.adapters.lmdb_vqa import checked_source, checked_sources, episode_records, read_episode, sample_dataset, shuffled_indices
from juice.dataloader.vqa.catalog import load_image_captions
from juice.dataloader.common.lmdb_reader import ImageReader, LMDBImage, unpack
from juice.dataloader.common.preparation import DataPreparation
from juice.dataloader.vqa.webdataset import ImageTextProcessor, collate, make_loader
from juice.dataloader.vqa.raw import ImageCaptionStream
from scripts.data.check_dataset import check_image
from tests.helpers.lmdb_vqa import LMDBVQAFixture


@unittest.skipIf(lmdb is None, "install juice[train] for native LMDB tests")
class LMDBVQATest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.fixture = LMDBVQAFixture(Path(temporary.name))
    def put(self, component, key, value):
        directory = self.fixture.directory / component
        directory.mkdir(parents=True, exist_ok=True)
        with lmdb.open(str(directory), map_size=4 * 1024 * 1024) as environment:
            with environment.begin(write=True) as transaction:
                transaction.put(key.encode(), pickle.dumps(value, protocol=4))

    def write_marker(self, **updates):
        files = {f"{component}/data.mdb": {"bytes": (self.fixture.directory / component / "data.mdb").stat().st_size}
                 for component in ("index", "meta", "image", "labels")}
        marker = {"status": "complete", "format": "grouped_image_vqa_v2", "dataset": "fixture",
                  "split": "train", "images": 12, "questions": 24, "files": files, **updates}
        (self.fixture.directory / "COMPLETED.json").write_text(json.dumps(marker))

    def snapshot(self):
        return {str(path): (path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest())
                for path in self.fixture.dataset.rglob("*") if path.is_file()}

    def test_all_questions_not_one_caption_per_image(self):
        records, summaries = load_image_captions(replace(self.fixture.cfg, train_dataset_samples=[0]), self.fixture.tokenizer)
        self.assertEqual(len(records), 24)
        self.assertEqual(len({record.image for record in records}), 12)
        self.assertTrue(summaries[0]["complete_scan"])
        self.assertTrue(all(record.metadata["split"] == "train" for record in records))

    def test_threaded_full_scan_preserves_order_filters_and_read_only_inputs(self):
        self.fixture.put("labels", "fixture:train:0/question_answer", [(0, [
            ("Color?", "red"), ("Color?", "red"), ("", "red"), ("Long?", "word " * 128),
        ])])
        self.fixture.write_marker()
        before = self.fixture.snapshot()
        args = ("fixture", self.fixture.spec, 0, self.fixture.tokenizer, self.fixture.cfg)
        baseline = sample_dataset(*args)
        barrier = threading.Barrier(2)
        worker_names = set()

        def read(*args):
            worker_names.add(threading.current_thread().name)
            if args[2] < 2:
                barrier.wait(timeout=10)
            return read_episode(*args)

        with mock.patch("juice.dataloader.vqa.adapters.lmdb_vqa.read_episode", side_effect=read):
            actual = sample_dataset(*args, preparation=DataPreparation(io_threads=2))
        self.assertEqual(actual, baseline)
        self.assertEqual(len(worker_names), 2)
        self.assertEqual(self.fixture.snapshot(), before)

    def test_threaded_read_failure_closes_handles_and_can_retry(self):
        args = ("fixture", self.fixture.spec, 0, self.fixture.tokenizer, self.fixture.cfg)
        with mock.patch("juice.dataloader.vqa.adapters.lmdb_vqa.read_episode", side_effect=ValueError("bad episode")):
            with self.assertRaisesRegex(ValueError, "bad episode"):
                sample_dataset(*args, preparation=DataPreparation(io_threads=2))
        records, summary = sample_dataset(*args, preparation=DataPreparation(io_threads=2))
        self.assertEqual(len(records), 24)
        self.assertTrue(summary["complete_scan"])

    def test_lazy_sampling_is_deterministic_and_bounded(self):
        first, summaries = load_image_captions(self.fixture.cfg, self.fixture.tokenizer)
        second, _ = load_image_captions(self.fixture.cfg, self.fixture.tokenizer)
        other, _ = load_image_captions(replace(self.fixture.cfg, seed=17), self.fixture.tokenizer)
        self.assertEqual(first, second)
        self.assertNotEqual({record.source_id for record in first}, {record.source_id for record in other})
        self.assertEqual(summaries[0]["episodes_seen"], 4)
        self.assertFalse(summaries[0]["complete_scan"])

    def test_shuffled_indices_are_a_permutation(self):
        for count in (0, 1, 2, 13, 200):
            self.assertEqual(sorted(shuffled_indices(count, random.Random(7))), list(range(count)))

    def test_missing_and_mismatched_markers_fail(self):
        for updates in ({"status": "partial"}, {"dataset": "wrong"}, {"format": "unknown"}, {"split": "val"}):
            with self.subTest(updates=updates):
                self.fixture.write_marker(**updates)
                with self.assertRaises(ValueError):
                    checked_source(self.fixture.spec)
        (self.fixture.directory / "COMPLETED.json").unlink()
        with self.assertRaises(FileNotFoundError):
            checked_source(self.fixture.spec)

    def test_size_mismatch_fails(self):
        self.fixture.write_marker(files={"index/data.mdb": {"bytes": 1}})
        with self.assertRaisesRegex(ValueError, "file size"):
            checked_source(self.fixture.spec)

    def test_evaluation_only_marker_and_registry_are_blocked(self):
        self.fixture.write_marker(usage="evaluation_only")
        with self.assertRaisesRegex(ValueError, "evaluation/non-train"):
            checked_source(self.fixture.spec)
        checked_source(self.fixture.spec, training=False)
        self.fixture.write_marker()
        with self.assertRaisesRegex(ValueError, "evaluation/non-train"):
            checked_source(dict(self.fixture.spec, usage="evaluation_only"))

    def test_unselected_train_requires_explicit_approval(self):
        self.fixture.write_marker(usage="not_selected")
        with self.assertRaisesRegex(ValueError, "evaluation/non-train"):
            checked_source(self.fixture.spec)
        checked_source(dict(self.fixture.spec, training_approved=True))
        for usage in ("review_only", "evaluation_only"):
            self.fixture.write_marker(usage=usage)
            with self.assertRaisesRegex(ValueError, "evaluation/non-train"):
                checked_source(dict(self.fixture.spec, training_approved=True))

    def collection_spec(self, members):
        path = self.fixture.root / "collection.json"
        path.write_text(json.dumps({
            "format": "canonical_image_text_lmdb_v1",
            "families": {"fixture": {"members": members}},
        }))
        return dict(self.fixture.spec, root=str(self.fixture.root), collection="collection.json",
                    training_approved=True)

    def test_collection_sampling_reuses_all_members_without_source_writes(self):
        (self.fixture.root / "other").mkdir()
        other = LMDBVQAFixture(self.fixture.root / "other")
        members = [{"kind": "vqa", "spec": fixture.spec, "images": 12, "pairs": 24}
                   for fixture in (self.fixture, other)]
        spec = self.collection_spec(members)
        before = self.fixture.snapshot(), other.snapshot()
        records, summary = sample_dataset("collection", spec, 10, self.fixture.tokenizer, self.fixture.cfg)
        self.assertEqual(len(records), 10)
        self.assertEqual(summary["source_questions"], 48)
        self.assertEqual(summary["index_episodes"], 24)
        self.assertEqual(summary["physical_shards"], 2)
        self.assertEqual(before, (self.fixture.snapshot(), other.snapshot()))
        all_records, full = sample_dataset("collection", spec, 0, self.fixture.tokenizer, self.fixture.cfg)
        self.assertEqual(len(all_records), 48)
        self.assertTrue(full["complete_scan"])

    def test_collection_cannot_promote_review_or_wrong_kind(self):
        member = {"kind": "vqa", "spec": self.fixture.spec, "images": 12, "pairs": 24}
        for changed in (dict(member, kind="caption"),
                        dict(member, spec=dict(self.fixture.spec, usage="review_only"))):
            spec = self.collection_spec([changed])
            with self.assertRaises(ValueError):
                sample_dataset("collection", spec, 4, self.fixture.tokenizer, self.fixture.cfg)

    def test_bounded_collection_only_opens_sampled_index_stores(self):
        (self.fixture.root / "other").mkdir()
        other = LMDBVQAFixture(self.fixture.root / "other")
        members = [{"kind": "vqa", "spec": fixture.spec, "images": 12, "pairs": 24}
                   for fixture in (self.fixture, other)]
        spec = self.collection_spec(members)
        opened = set()
        original = ImageReader.environment

        def environment(reader, directory):
            if Path(directory).name == "index":
                opened.add(str(directory))
            return original(reader, directory)

        with mock.patch.object(ImageReader, "environment", new=environment):
            records, _ = sample_dataset("collection", spec, 1, self.fixture.tokenizer, self.fixture.cfg)
        self.assertEqual(len(records), 1)
        self.assertEqual(len(opened), 1)

    def test_collection_rejects_duplicate_members_and_changed_counts(self):
        member = {"kind": "vqa", "spec": self.fixture.spec, "images": 12, "pairs": 24}
        for members in ([member, member], [dict(member, images=13)]):
            spec = self.collection_spec(members)
            with self.assertRaises(ValueError):
                sample_dataset("collection", spec, 4, self.fixture.tokenizer, self.fixture.cfg)
        spec = self.collection_spec([dict(member, marker_sha256="0" * 64)])
        records, _ = sample_dataset("collection", spec, 4, self.fixture.tokenizer, self.fixture.cfg)
        self.assertEqual(len(records), 4)

    def test_collection_selects_kind_and_split_without_opening_excluded_sources(self):
        member = {"kind": "vqa", "spec": self.fixture.spec, "images": 12, "pairs": 24}
        review = dict(member, spec=dict(self.fixture.spec, root="/not-opened/review", split="review",
                                       usage="review_only"))
        caption = dict(member, kind="caption", spec=dict(self.fixture.spec, adapter="lmdb_caption",
                                                        root="/not-opened/caption"))
        spec = self.collection_spec([member, review, caption])
        records, summary = sample_dataset("collection", spec, 4, self.fixture.tokenizer, self.fixture.cfg)
        self.assertEqual(len(records), 4)
        self.assertEqual(summary["source_questions"], 24)

    def test_collection_rejects_malformed_members(self):
        for members in ([None], [{"kind": "vqa", "spec": None}]):
            spec = self.collection_spec(members)
            with self.assertRaises(ValueError):
                sample_dataset("collection", spec, 4, self.fixture.tokenizer, self.fixture.cfg)

    def test_collection_caption_uses_caption_adapter_and_native_targets(self):
        self.fixture.spec["adapter"] = "lmdb_caption"
        self.fixture.write_marker(sample_kind="caption", usage="not_selected")
        member = {"kind": "caption", "spec": self.fixture.spec, "images": 12, "pairs": 24}
        spec = self.collection_spec([member])
        records, _ = sample_dataset("collection", spec, 4, self.fixture.tokenizer, self.fixture.cfg)
        self.assertEqual(len(records), 4)
        self.assertTrue(all(record.metadata["sample_kind"] == "caption" for record in records))
        self.assertTrue(all(not record.caption.startswith("Question:") for record in records))

    def test_explicit_english_policy_applies_without_mixed_training(self):
        self.fixture.put("labels", "fixture:train:0/question_answer",
                         [(0, [("这是啥?", "red"), ("Color?", "red")])])
        counts = Counter()
        with ImageReader() as reader:
            records = episode_records(
                "fixture", dict(self.fixture.spec, english_only=True), self.fixture.directory,
                reader, 0, self.fixture.tokenizer, self.fixture.cfg, counts)
        self.assertEqual(len(records), 1)
        self.assertEqual(counts["mixed_question_language_filtered"], 1)

    def test_collection_caption_truncation_is_explicit_and_preserves_eos(self):
        self.fixture.spec["adapter"] = "lmdb_caption"
        self.fixture.put("labels", "fixture:train:0/question_answer",
                         [(0, [("Caption", "red " * 200), ("Caption", "blue")])])
        self.fixture.write_marker(sample_kind="caption", usage="not_selected")
        member = {"kind": "caption", "spec": self.fixture.spec, "images": 12, "pairs": 24}
        spec = self.collection_spec([member])
        for policy, expected in (("reject", 1), ("truncate", 2)):
            with self.subTest(policy=policy):
                _, _, members = checked_sources(dict(spec, caption_overflow=policy))
                directory, child, _ = members[0]
                counts = Counter()
                with ImageReader() as reader:
                    records = episode_records("fixture", child, directory, reader, 0,
                                              self.fixture.tokenizer, self.fixture.cfg, counts)
                self.assertEqual(len(records), expected)
                if policy == "truncate":
                    self.assertEqual(counts["text_canvas_truncated"], 1)
                    sample = ImageTextProcessor(self.fixture.cfg, self.fixture.tokenizer)(
                        {"png": Image.new("RGB", (24, 24)), "txt": records[0].caption,
                         "json": records[0].metadata})
                    self.assertEqual(sample["input_ids"].shape, (128,))
                    self.assertEqual(sample["input_ids"][-1].item(), 1)
                    self.assertEqual(sample["answer_tok_start"], -1)
        _, _, members = checked_sources(spec)
        self.assertEqual(members[0][1]["caption_overflow"], "reject")
        with self.assertRaisesRegex(ValueError, "caption_overflow"):
            checked_sources(dict(spec, caption_overflow="silent"))

    def test_validation_split_and_escaping_paths_are_blocked(self):
        self.fixture.directory.rename(self.fixture.dataset / "validation")
        marker = self.fixture.dataset / "validation/COMPLETED.json"
        marker.write_text(json.dumps(dict(json.loads(marker.read_text()), split="validation")))
        with self.assertRaisesRegex(ValueError, "evaluation/non-train"):
            checked_source(dict(self.fixture.spec, split="validation"))
        for split in ("../validation", "..", "/validation"):
            with self.assertRaises(ValueError):
                checked_source(dict(self.fixture.spec, split=split))

    def test_index_split_mismatch_and_missing_keys_fail(self):
        self.fixture.put("index", "0", {"uuid": "wrong", "num_steps": 1, "source_split": "validation", "task_name": "fixture"})
        with ImageReader() as reader:
            with self.assertRaisesRegex(ValueError, "identity/steps"):
                read_episode(reader, self.fixture.directory, 0, self.fixture.spec)
            with self.assertRaisesRegex(ValueError, "missing LMDB key"):
                reader.get(self.fixture.directory / "image", "not-present")

    def test_pickle_globals_are_never_executed(self):
        with self.assertRaisesRegex(ValueError, "unsafe LMDB pickle"):
            unpack(b"cos\nsystem\n(S'echo forbidden'\ntR.")
        for payload in (None, b"", b"not-pickle", b"\x80\x02\x82\x01."):
            with self.assertRaises(ValueError):
                unpack(payload)

    def test_generic_checker_accepts_lmdb(self):
        records, _ = load_image_captions(self.fixture.cfg, self.fixture.tokenizer)
        self.assertIsNone(check_image(records[0]))

    def test_duplicates_invalid_pairs_and_length_filters(self):
        self.fixture.put("labels", "fixture:train:0/question_answer", [(0, [
            ("Color?", "red"), ("Color?", "red"), ("", "red"), ("Long?", "word " * 32),
            ("word " * 128, "yes"), ("Explain?", "one two three four five six seven eight nine"),
        ])])
        counts = Counter()
        with ImageReader() as reader:
            records = episode_records("fixture", self.fixture.spec, self.fixture.directory, reader, 0,
                                      self.fixture.tokenizer, self.fixture.cfg, counts)
        self.assertEqual(len(records), 2)
        self.assertEqual(counts["duplicate_pairs"], 1)
        self.assertEqual(counts["invalid_pairs"], 1)
        self.assertEqual(counts["answer_window_filtered"], 1)
        self.assertEqual(counts["text_canvas_filtered"], 1)

    def test_multiple_frames_require_policy_and_keep_chronology(self):
        uuid = "fixture:train:0"
        self.fixture.put("meta", f"{uuid}/camera_names", ["reference_000", "reference_001"])
        self.fixture.put("meta", f"{uuid}/source_metadata", {"selected_frame_indices": [9, 0]})
        self.fixture.put("image", f"{uuid}/reference_000/0", self.fixture.buffers["red"])
        self.fixture.put("image", f"{uuid}/reference_001/0", self.fixture.buffers["blue"])
        spec = dict(self.fixture.spec, image_policy="chronological_grid")
        with ImageReader() as reader:
            with self.assertRaisesRegex(ValueError, "explicit image policy"):
                read_episode(reader, self.fixture.directory, 0, self.fixture.spec)
            _, _, source, frame_indices = read_episode(reader, self.fixture.directory, 0, spec)
            self.assertEqual(frame_indices, [0, 9])
            with reader.read(source) as image:
                self.assertEqual(image.size, (96, 16))
                self.assertEqual(image.getpixel((0, 0)), (0, 0, 255))
                self.assertEqual(image.getpixel((95, 0)), (255, 0, 0))
            records = episode_records("fixture", spec, self.fixture.directory, reader, 0, self.fixture.tokenizer, self.fixture.cfg, Counter())
            self.assertIn("earliest to latest", records[0].caption)

    def test_invalid_multiframe_metadata_fails(self):
        uuid = "fixture:train:0"
        self.fixture.put("meta", f"{uuid}/camera_names", ["reference_000", "reference_001"])
        self.fixture.put("meta", f"{uuid}/source_metadata", {"selected_frame_indices": [0]})
        with ImageReader() as reader, self.assertRaisesRegex(ValueError, "chronological"):
            read_episode(reader, self.fixture.directory, 0, dict(self.fixture.spec, image_policy="chronological_grid"))

    def test_corrupt_images_and_nonzero_timesteps_fail(self):
        self.fixture.put("image", "fixture:train:0/image/0", b"broken")
        with ImageReader() as reader, self.assertRaises(OSError):
            reader.read(LMDBImage(self.fixture.directory / "image", ("fixture:train:0/image/0",)))
        self.fixture.put("labels", "fixture:train:0/question_answer", [(1, [("Color?", "red")])])
        with ImageReader() as reader, self.assertRaisesRegex(ValueError, "timestep"):
            read_episode(reader, self.fixture.directory, 0, self.fixture.spec)

    def test_worker_reading_is_read_only_and_pickleable(self):
        before = self.fixture.snapshot()
        loader = make_loader(replace(self.fixture.cfg, num_workers=2), 0, 1, self.fixture.tokenizer)
        pickle.dumps(loader.dataset)
        iterator = iter(loader)
        try:
            for _ in range(4):
                batch = next(iterator)
                self.assertEqual(tuple(batch["pixel_values"].shape), (2, 3, 24, 24))
                self.assertTrue(bool((batch["answer_tok_start"] > 0).all()))
                self.assertTrue(bool((batch["qa_window"] == 32).all()))
        finally:
            iterator._shutdown_workers()
        self.assertEqual(before, self.fixture.snapshot())

    def test_spawn_workers_can_reopen_lmdb(self):
        dataset = ImageCaptionStream(self.fixture.cfg, 0, 1, self.fixture.tokenizer)
        loader = torch.utils.data.DataLoader(dataset, batch_size=2, num_workers=1,
                                            multiprocessing_context="spawn", collate_fn=collate)
        iterator = iter(loader)
        try:
            self.assertEqual(tuple(next(iterator)["pixel_values"].shape), (2, 3, 24, 24))
        finally:
            iterator._shutdown_workers()

    def test_distributed_worker_slots_are_disjoint(self):
        cfg = replace(self.fixture.cfg, num_workers=2)
        streams = [ImageCaptionStream(cfg, rank, 2, self.fixture.tokenizer) for rank in range(2)]
        slots = [set(stream.indices_for_slot(worker, 2)) for stream in streams for worker in range(2)]
        self.assertEqual(set.union(*slots), set(range(8)))
        self.assertEqual(sum(map(len, slots)), 8)

    def test_reader_reuses_and_closes_handles(self):
        reader = ImageReader(max_open=1)
        first = reader.environment(self.fixture.directory / "image")
        self.assertIs(first, reader.environment(self.fixture.directory / "image"))
        reader.environment(self.fixture.directory / "meta")
        self.assertEqual(len(reader.environments), 1)
        with self.assertRaises(lmdb.Error):
            first.stat()
        with mock.patch("os.getpid", return_value=os.getpid() + 1), self.assertRaisesRegex(RuntimeError, "each worker"):
            reader.environment(self.fixture.directory / "image")
        reader.close()
        self.assertFalse(reader.environments)

    def test_reader_evicts_oversized_mapping_only_after_last_transaction(self):
        directory = self.fixture.directory / "image"
        key = "fixture:train:0/image/0"
        with ImageReader(max_mapped_bytes=1024**2) as reader:
            with reader.transaction(directory) as pending:
                environment = reader.environment(directory)
                self.assertGreater(environment.info()["map_size"], reader.max_mapped_bytes)
                self.assertEqual(reader.get(directory, key), self.fixture.buffers["red"])
                self.assertEqual(pickle.loads(pending.get(key.encode())), self.fixture.buffers["red"])
            with self.assertRaises(lmdb.Error):
                environment.stat()
            self.assertEqual(reader.get(directory, key), self.fixture.buffers["red"])
            self.assertFalse(reader.environments)
            self.assertEqual(reader.mapped_bytes, 0)

    def test_reader_can_opt_out_of_handle_count_limit(self):
        directories = [self.fixture.root / f"environment-{index}" for index in range(70)]
        for directory in directories:
            with lmdb.open(str(directory), map_size=1024 * 1024):
                pass
        with ImageReader(max_open=None) as reader:
            first = reader.environment(directories[0])
            for directory in directories[1:]:
                reader.environment(directory)
            self.assertEqual(len(reader.environments), len(directories))
            self.assertIs(reader.environment(directories[0]), first)
            first.stat()
        with self.assertRaises(lmdb.Error):
            first.stat()

    def test_cached_canonical_path_does_not_repeat_filesystem_resolution(self):
        directory = (self.fixture.directory / "image").resolve()
        with ImageReader() as reader:
            first = reader.environment(directory)
            with mock.patch.object(Path, "resolve", side_effect=AssertionError("repeated resolution")):
                self.assertIs(first, reader.environment(directory))
            alias = self.fixture.root / "image_alias"
            alias.symlink_to(directory, target_is_directory=True)
            self.assertIs(first, reader.environment(alias))
            self.assertEqual(len(reader.environments), 1)

    def test_full_image_not_center_cropped(self):
        image = Image.new("RGB", (96, 24), "red")
        image.paste("blue", (0, 0, 24, 24))
        processor = ImageTextProcessor(self.fixture.cfg, self.fixture.tokenizer)
        stretched = processor({"png": image, "txt": "hello", "json": {"image_resize": "stretch"}})
        cropped = processor({"png": image, "txt": "hello"})
        self.assertGreater(int(stretched["pixel_values"][2, 12, 0]), 200)
        self.assertEqual(int(cropped["pixel_values"][2, 12, 0]), 0)

    def test_legacy_caption_can_mix_without_cambrian(self):
        image = self.fixture.root / "raw.png"
        Image.new("RGB", (24, 24)).save(image)
        annotation = self.fixture.root / "raw.json"
        annotation.write_text(json.dumps([{"image": "raw.png", "caption": "a caption"}]))
        raw = {"adapter": "image_caption", "root": str(self.fixture.root), "annotation": "raw.json"}
        self.fixture.catalog.write_text(json.dumps({"version": 1, "datasets": {"fixture": self.fixture.spec, "raw": raw}}))
        cfg = replace(self.fixture.cfg, train_datasets=["fixture", "raw"], train_dataset_samples=[3, 1])
        loader = make_loader(cfg, 0, 1, self.fixture.tokenizer)
        self.assertEqual(len(loader.dataset.records), 4)
        samples = []
        iterator = iter(loader)
        try:
            for _ in range(2):
                samples.extend(next(iterator)["answer_tok_start"].tolist())
        finally:
            iterator._dataset_fetcher.dataset_iter.close()
        self.assertEqual(sum(span == -1 for span in samples), 1)


if __name__ == "__main__":
    unittest.main()
