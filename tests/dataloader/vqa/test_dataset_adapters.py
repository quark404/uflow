"""CPU tests for read-only dataset adapters, sampling and loader compatibility."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import torch
from PIL import Image

from juice.dataloader.vqa.adapters.allava import allava_caption
from juice.dataloader.vqa.adapters import ADAPTERS, DatasetAdapter
from juice.dataloader.vqa.adapters.image_caption import image_caption
from juice.dataloader.vqa.catalog import load_catalog, load_image_captions, load_inventory, sample_dataset, source_path
from juice.dataloader.common.json_reader import iter_annotations, iter_json_array
from juice.training.config import TrainConfig
from juice.dataloader.vqa.webdataset import make_loader
from juice.dataloader.vqa.raw import ImageCaptionStream
from scripts.data.reports import report_path, write_report


class DataCheckCLITest(unittest.TestCase):
    def test_report_defaults_to_stdout_without_files(self):
        report = {"state": "complete", "note": "只读检查"}
        with mock.patch("sys.stdout", new_callable=io.StringIO) as output, \
                mock.patch.object(Path, "mkdir") as mkdir, mock.patch.object(Path, "write_text") as write:
            write_report(report)
        self.assertEqual(json.loads(output.getvalue()), report)
        mkdir.assert_not_called()
        write.assert_not_called()

    def test_report_rejects_home_bucket_and_traversal(self):
        for path in (str(Path.home() / "uflow-report-test.json"), "/horizon-bucket/report.json",
                     "/jfs-public-other/report.json", "/jfs-public/../tmp/report.json"):
            with self.subTest(path=path), self.assertRaises(argparse.ArgumentTypeError):
                report_path(path)

    def test_report_checks_resolved_symlink_destination(self):
        with mock.patch.object(Path, "resolve", return_value=Path("/horizon-bucket/report.json")):
            with self.assertRaises(argparse.ArgumentTypeError):
                report_path("/jfs-public/linked-source/report.json")

    def test_report_accepts_jfs_and_rechecks_before_writing(self):
        path = Path("/jfs-public/uflow-report-test/report.json")
        with mock.patch.object(Path, "resolve", return_value=path):
            self.assertEqual(report_path(str(path)), path)
        with self.assertRaises(argparse.ArgumentTypeError):
            write_report({}, Path("/tmp/report.json"))
        with mock.patch("scripts.data.reports.report_path", return_value=path) as check, \
                mock.patch.object(Path, "mkdir") as mkdir, mock.patch.object(Path, "write_text") as write, \
                mock.patch("builtins.print"):
            write_report({"state": "complete"}, path)
        check.assert_called_once_with(path)
        mkdir.assert_called_once_with(parents=True, exist_ok=True)
        self.assertEqual(json.loads(write.call_args.args[0]), {"state": "complete"})

    def test_both_vqa_entries_share_validation_and_keep_defaults(self):
        from scripts.data.vqa.check_loading import main as bucket_main
        from scripts.data.vqa.pretrain import check_loading

        config = TrainConfig(run_name="test", train_datasets=["fixture"])
        for entry, filename, batches in ((check_loading.main, "data/vqa/configs/load.yaml", 16),
                                        (bucket_main, "data/vqa/configs/load.yaml", 32)):
            for state in ("complete", "failed"):
                with self.subTest(filename=filename, state=state), \
                        mock.patch.object(TrainConfig, "from_yaml", return_value=config) as load, \
                        mock.patch.object(check_loading, "validate_loading", return_value={"state": state}) as validate, \
                        mock.patch.object(check_loading, "write_report") as write:
                    self.assertEqual(entry([]), int(state != "complete"))
                    load.assert_called_once_with(filename)
                    validate.assert_called_once_with(config, 32, batches)
                    write.assert_called_once_with({"state": state}, None)

    def test_loading_rejects_invalid_arguments_before_reading_data(self):
        from scripts.data.vqa.pretrain import check_loading

        for arguments in (["--batches", "0"], ["--images-per-dataset", "-1"],
                          ["--report", "/horizon-bucket/report.json"]):
            with self.subTest(arguments=arguments), mock.patch("sys.stderr", new_callable=io.StringIO), \
                    mock.patch.object(check_loading, "validate_loading") as validate:
                with self.assertRaises(SystemExit):
                    check_loading.main(arguments)
                validate.assert_not_called()

    def test_inspection_uses_the_same_optional_report(self):
        from scripts.data.vqa import inspect_sources

        report = {"state": "complete", "partitions": [], "errors": []}
        with mock.patch.object(inspect_sources, "inspect_sources", return_value=report) as inspect, \
                mock.patch.object(inspect_sources, "write_report") as write:
            self.assertEqual(inspect_sources.main([]), 0)
            inspect.assert_called_once_with("data/vqa/datasets.json", 8, 4242)
            write.assert_called_once_with(report, None)


class GroupedCatalogTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = self.root / "dataset_info.json"
        self.reader = {"adapter": "lmdb_vqa", "source": "sat", "format": "grouped_image_vqa_v2"}
        self.registry = {
            "version": 2, "processing_info": "processing_info.json",
            "datasets": {"sat": {
                "locations": {"bucket": "/bucket/sat", "jfs": "/jfs/sat"},
                "reader": self.reader,
                "partitions": {"images_01/train": {
                    "path": "images_01/vqa",
                    "names": {"bucket": "bucket_sat_train", "jfs": "jfs_sat_train"},
                    "reader": {"split": "train", "usage": "train", "image_policy": "single"}}}}}}

    def write_registry(self):
        self.path.write_text(json.dumps(self.registry))

    def test_grouped_locations_expand_to_existing_training_names(self):
        self.write_registry()
        entries = load_catalog(self.path)
        self.assertEqual(set(entries), {"bucket_sat_train", "jfs_sat_train"})
        for location, name in (("bucket", "bucket_sat_train"), ("jfs", "jfs_sat_train")):
            self.assertEqual(entries[name], {
                **self.reader, "root": f"/{location}/sat/images_01/vqa",
                "split": "train", "usage": "train", "image_policy": "single"})
        self.assertFalse((self.root / "processing_info.json").exists())

    def test_legacy_flat_catalog_remains_supported(self):
        expected = {"fixture": {**self.reader, "root": "/source/sat", "split": "train", "usage": "train"}}
        self.registry = {"version": 1, "datasets": expected}
        self.write_registry()
        self.assertEqual(load_catalog(self.path), expected)

    def test_legacy_catalog_checks_entry_objects_at_the_boundary(self):
        self.registry = {"version": 1, "datasets": {"fixture": []}}
        self.write_registry()
        with self.assertRaisesRegex(ValueError, "dataset entry must be an object"):
            load_catalog(self.path)

    def test_processing_metadata_is_separate_and_supports_old_inventories(self):
        self.write_registry()
        expected = {"version": 1, "raw_collections": {"source": {"root": "/owned/raw"}}}
        metadata = self.root / "processing_info.json"
        metadata.write_text(json.dumps(expected))
        self.assertEqual(load_inventory(self.path), expected)
        self.assertEqual(load_inventory(metadata), expected)
        metadata.write_text(json.dumps({"raw_collections": expected["raw_collections"]}))
        self.assertEqual(load_inventory(metadata), {"raw_collections": expected["raw_collections"]})

    def test_metadata_only_datasets_are_not_silently_registered_for_training(self):
        self.registry["datasets"]["docmatix"] = {
            "task": "vqa", "locations": {"bucket": "/bucket/docmatix"}, "usage": "not_selected"}
        self.write_registry()
        self.assertNotIn("docmatix", load_catalog(self.path))
        self.registry["datasets"]["docmatix"]["partitions"] = {"train": {}}
        self.write_registry()
        with self.assertRaisesRegex(ValueError, "need a reader"):
            load_catalog(self.path)

    def test_duplicate_names_and_unknown_locations_are_rejected(self):
        names = self.registry["datasets"]["sat"]["partitions"]["images_01/train"]["names"]
        names["jfs"] = names["bucket"]
        self.write_registry()
        with self.assertRaisesRegex(ValueError, "duplicate name"):
            load_catalog(self.path)
        names.clear()
        names["unknown"] = "fixture"
        self.write_registry()
        with self.assertRaisesRegex(ValueError, "invalid location"):
            load_catalog(self.path)

    def test_partition_and_processing_paths_cannot_escape(self):
        self.registry["datasets"]["sat"]["partitions"]["images_01/train"]["path"] = "../../outside"
        self.write_registry()
        with self.assertRaisesRegex(ValueError, "escapes"):
            load_catalog(self.path)
        self.registry["processing_info"] = "../outside.json"
        self.write_registry()
        with self.assertRaisesRegex(ValueError, "escapes"):
            load_inventory(self.path)

    def test_repository_has_one_logical_entry_per_dataset_without_old_cambrian(self):
        path = Path(__file__).resolve().parents[3] / "data/vqa/datasets.json"
        grouped = json.loads(path.read_text())
        self.assertIn("sat", grouped["datasets"])
        self.assertNotIn("bucket_sat_vqa_images01_train", grouped["datasets"])
        entries = load_catalog(path)
        self.assertFalse(any(name.startswith("cambrian_") for name in entries))
        self.assertEqual(entries["bucket_sat_vqa_images02_train"]["usage"], "not_selected")
        self.assertEqual(entries["bucket_infovqa_vqa_images01_review"]["usage"], "review_only")
        self.assertEqual(entries["bucket_robovqa_train"]["image_policy"], "chronological_grid")

    def test_repository_processing_reference_is_not_a_training_dependency(self):
        path = Path(__file__).resolve().parents[3] / "data/vqa/datasets.json"
        inventory = load_inventory(path)
        self.assertEqual(inventory["version"], 1)
        self.assertIn("raw_collections", inventory)
        self.assertEqual(inventory["trajectory_inventory"]["catalog"], "data/trajectory/inventory.json")


class TinyTokenizer:
    def __call__(self, text, max_length, **kwargs):
        tokens = [sum(word.encode()) % 100 + 2 for word in text.split()][:max_length - 1] + [1]
        mask = [1] * len(tokens) + [0] * (max_length - len(tokens))
        tokens += [0] * (max_length - len(tokens))
        return {"input_ids": torch.tensor([tokens]), "attention_mask": torch.tensor([mask])}


class JsonReaderTest(unittest.TestCase):
    def test_chunk_boundaries_and_unicode(self):
        rows = [{"caption": "图文 with \\\" escapes", "nested": [1, {"key": "value"}]}, {"image": "a.png"}]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "source.json"
            path.write_text("\ufeff " + json.dumps(rows, ensure_ascii=False) + "\n", encoding="utf-8")
            for chunk_size in (1, 2, 7, 64, 1024):
                with self.subTest(chunk_size=chunk_size):
                    self.assertEqual(list(iter_json_array(path, chunk_size)), rows)

    def test_empty_array(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "source.json"
            path.write_text(" [ ] \n")
            self.assertEqual(list(iter_json_array(path, 1)), [])

    def test_invalid_array_fails(self):
        invalid = ("", "{}", "[{}", "[{},]", "[{} {}]", "[3]", "[{}] extra", '[{"bad":]')
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "source.json"
            for payload in invalid:
                with self.subTest(payload=payload):
                    path.write_text(payload)
                    with self.assertRaises(ValueError):
                        list(iter_json_array(path, 2))

    def test_jsonl_and_invalid_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "source.jsonl"
            path.write_text('\n{"image":"a.png"}\n\n{"caption":"text"}\n')
            self.assertEqual(len(list(iter_annotations(path))), 2)
            for payload in ('{"broken":', '[]'):
                path.write_text(payload)
                with self.assertRaises(ValueError):
                    list(iter_annotations(path))


class AdapterTest(unittest.TestCase):
    def test_allava_caption_precedes_prompt_and_answer(self):
        row = {"image": "a.png", "caption": " actual caption ", "conversations": [
            {"from": "human", "value": "<image> Describe this"}, {"from": "gpt", "value": "other answer"}]}
        self.assertEqual(allava_caption(row), ("a.png", "actual caption"))

    def test_single_assistant_fallback(self):
        row = {"image": "a.png", "conversations": [
            {"from": "human", "value": "<image> Describe this"}, {"from": "gpt", "value": "a cat"}]}
        self.assertEqual(allava_caption(row), ("a.png", "a cat"))
        row["conversations"].append({"from": "gpt", "value": "second turn"})
        self.assertIsNone(allava_caption(row))

    def test_invalid_captions_are_not_stringified(self):
        for caption in (None, [], {}, "", "   "):
            self.assertIsNone(allava_caption({"image": "a.png", "caption": caption}))

    def test_source_path_cannot_escape_root(self):
        with self.assertRaises(ValueError):
            source_path(Path("/data/source"), "../../elsewhere/image.png")


class DirectDataTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.rows = []
        for index in range(16):
            image_path = self.source / f"image_{index}.png"
            Image.new("RGB", (40, 32), (index, 20, 30)).save(image_path)
            self.rows.append({"id": str(index), "image": image_path.name, "caption": f"image number {index}"})
        self.annotation = self.source / "captions.json"
        self.annotation.write_text(json.dumps(self.rows))
        self.spec = {"adapter": "allava_caption", "root": str(self.source),
                     "annotation": "captions.json", "image_root": "."}
        self.catalog = self.root / "dataset_info.json"
        self.catalog.write_text(json.dumps({"version": 1, "datasets": {"example": self.spec}}))
        self.cfg = TrainConfig(run_name="test", dataset_info_path=str(self.catalog),
                               train_datasets=["example"], train_dataset_samples=[8],
                               num_workers=0, micro_batch_size=2, image_size=24, text_canvas=8)

    def test_seeded_sampling_and_full_dataset(self):
        first, summary = sample_dataset("example", self.spec, 8, 123)
        again, _ = sample_dataset("example", self.spec, 8, 123)
        different, _ = sample_dataset("example", self.spec, 8, 456)
        self.assertEqual(first, again)
        self.assertNotEqual(first, different)
        self.assertEqual(summary["selected"], 8)
        self.assertEqual(summary["eligible"], 16)
        self.assertEqual(len(sample_dataset("example", self.spec, 0, 123)[0]), 16)
        with self.assertRaises(ValueError):
            sample_dataset("example", self.spec, 17, 123)

    def test_filter_invalid_and_duplicate_paths(self):
        self.annotation.write_text(json.dumps(self.rows + [self.rows[0], {"image": "other.png", "caption": None}]))
        records, summary = sample_dataset("example", self.spec, 0, 1)
        self.assertEqual(len(records), 16)
        self.assertEqual(summary["duplicate_paths"], 1)
        self.assertEqual(summary["invalid"], 1)

    def test_vflan_image_root_and_plain_jsonl(self):
        nested = self.source / "vflan"
        nested.mkdir()
        annotation = nested / "captions.jsonl"
        annotation.write_text(json.dumps({"image": "images/a.png", "caption": "plain caption"}) + "\n")
        spec = dict(self.spec, adapter="image_caption", annotation="vflan/captions.jsonl", image_root="vflan")
        records, _ = sample_dataset("vflan", spec, 0, 1)
        self.assertEqual(records[0].image, nested / "images/a.png")

    def test_unknown_dataset_adapter_and_bad_catalog(self):
        with self.assertRaisesRegex(ValueError, "unknown dataset"):
            load_image_captions(replace(self.cfg, train_datasets=["missing"]))
        with self.assertRaisesRegex(ValueError, "unknown adapter"):
            sample_dataset("example", dict(self.spec, adapter="missing"), 1, 1)
        self.catalog.write_text('{"version": 3, "datasets": {}}')
        with self.assertRaisesRegex(ValueError, "version"):
            load_image_captions(self.cfg)

    def test_adapter_can_read_a_different_file_format(self):
        annotation = self.source / "captions.csv"
        annotation.write_text("image,caption\nimage_0.png,a caption\n")

        def read_csv(path):
            with path.open(encoding="utf-8", newline="") as source:
                yield from csv.DictReader(source)

        spec = dict(self.spec, adapter="csv_example", annotation="captions.csv")
        with mock.patch.dict(ADAPTERS, {"csv_example": DatasetAdapter(read_csv, image_caption)}):
            records, _ = sample_dataset("example", spec, 0, 1)
        self.assertEqual(records[0].image, self.source / "image_0.png")
        self.assertEqual(records[0].caption, "a caption")

    def test_rank_worker_partition_and_resume_membership(self):
        cfg = replace(self.cfg, train_dataset_samples=[16], num_workers=2)
        streams = [ImageCaptionStream(cfg, rank, 2, TinyTokenizer()) for rank in range(2)]
        partitions = [set(stream.indices_for_slot(worker, 2)) for stream in streams for worker in range(2)]
        self.assertEqual(set.union(*partitions), set(range(16)))
        self.assertEqual(sum(map(len, partitions)), 16)
        resumed = ImageCaptionStream(cfg, 0, 2, TinyTokenizer(), resume_key=50)
        self.assertEqual(streams[0].records, resumed.records)
        self.assertNotEqual(streams[0].indices_for_slot(0, 2), resumed.indices_for_slot(0, 2))

    def test_too_few_samples_for_workers(self):
        with self.assertRaisesRegex(ValueError, "slots"):
            ImageCaptionStream(replace(self.cfg, num_workers=8), 0, 2, TinyTokenizer())

    def test_real_dataloader_workers(self):
        cfg = replace(self.cfg, num_workers=2)
        iterator = iter(make_loader(cfg, 0, 1, TinyTokenizer()))
        try:
            for _ in range(3):
                self.assertEqual(tuple(next(iterator)["pixel_values"].shape), (2, 3, 24, 24))
        finally:
            iterator._shutdown_workers()

    def test_read_only_loading_and_repetition(self):
        before = {path.relative_to(self.root): (path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest())
                  for path in self.root.rglob("*") if path.is_file()}
        loader = make_loader(self.cfg, 0, 1, TinyTokenizer())
        iterator = iter(loader)
        for _ in range(6):
            batch = next(iterator)
            self.assertEqual(tuple(batch["pixel_values"].shape), (2, 3, 24, 24))
            self.assertEqual(tuple(batch["input_ids"].shape), (2, 8))
            self.assertTrue((batch["answer_tok_start"] == -1).all())
        after = {path.relative_to(self.root): (path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest())
                 for path in self.root.rglob("*") if path.is_file()}
        self.assertEqual(before, after)

    def test_missing_image_reports_original_path(self):
        self.annotation.write_text(json.dumps([{"image": "missing.png", "caption": "missing image"}]))
        cfg = replace(self.cfg, train_dataset_samples=[1])
        with self.assertRaisesRegex(FileNotFoundError, "missing.png"):
            next(iter(make_loader(cfg, 0, 1, TinyTokenizer())))

    def test_corrupt_image_reports_original_path(self):
        (self.source / "broken.png").write_bytes(b"invalid image bytes")
        self.annotation.write_text(json.dumps([{"image": "broken.png", "caption": "broken image"}]))
        cfg = replace(self.cfg, train_dataset_samples=[1])
        with self.assertRaisesRegex(OSError, "broken.png"):
            next(iter(make_loader(cfg, 0, 1, TinyTokenizer())))

    def test_direct_and_webdataset_batches_match(self):
        self.annotation.write_text(json.dumps(self.rows[:1]))
        shard = self.root / "data.tar"
        with tarfile.open(shard, "w") as archive:
            for suffix, content in (("png", (self.source / self.rows[0]["image"]).read_bytes()),
                                    ("txt", self.rows[0]["caption"].encode())):
                member = tarfile.TarInfo(f"sample.{suffix}")
                member.size = len(content)
                archive.addfile(member, io.BytesIO(content))
        manifest = self.root / "manifest.txt"
        manifest.write_text("data.tar\n")
        direct_cfg = replace(self.cfg, train_dataset_samples=[1], micro_batch_size=1)
        shard_cfg = replace(direct_cfg, train_datasets=[], train_dataset_samples=[],
                            train_manifests=[str(manifest)], train_manifest_counts=[1])
        direct = next(iter(make_loader(direct_cfg, 0, 1, TinyTokenizer())))
        packed = next(iter(make_loader(shard_cfg, 0, 1, TinyTokenizer())))
        self.assertEqual(set(direct), set(packed))
        for key in direct:
            torch.testing.assert_close(direct[key], packed[key])

    def test_multiple_datasets_and_no_sample_limit(self):
        other = dict(self.spec, adapter="image_caption")
        self.catalog.write_text(json.dumps({"version": 1, "datasets": {"example": self.spec, "other": other}}))
        records, summaries = load_image_captions(replace(self.cfg, train_datasets=["example", "other"],
                                                        train_dataset_samples=[4, 2]))
        self.assertEqual(len(records), 6)
        self.assertEqual([summary["selected"] for summary in summaries], [4, 2])
        records, _ = load_image_captions(replace(self.cfg, train_dataset_samples=[]))
        self.assertEqual(len(records), 16)

    def test_invalid_training_combinations(self):
        invalid = ({"train_manifests": ["data.txt"], "train_manifest_counts": [1]},
                   {"train_dataset_samples": [1, 2]}, {"train_dataset_samples": [-1]},
                   {"train_dataset_samples": [True]}, {"train_dataset_samples": [1.5]},
                   {"train_datasets": ["example", "example"], "train_dataset_samples": [1, 1]},
                   {"train_datasets": "example"}, {"train_dataset_samples": False},
                   {"dataset_info_path": ""},
                   {"action_dim": 7}, {"img_known_inpaint": True})
        for updates in invalid:
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                replace(self.cfg, **updates)


if __name__ == "__main__":
    unittest.main()
