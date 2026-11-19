"""VQA deduplication index tests. Last modified: 2026-11-18."""

import json
import sqlite3
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from juice.dataloader.vqa.catalog import ImageCaption
from juice.dataloader.vqa.deduplication import DedupIndex
from scripts.data.vqa import deduplicate
from scripts.data.vqa.deduplicate import build_index
from tests.helpers.lmdb_vqa import LMDBVQAFixture


class DeduplicationTests(unittest.TestCase):
    def test_global_pairs_and_shared_image_holdout(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            images = []
            for name, compression in (("first", 0), ("second", 9)):
                path = root / f"{name}.png"
                Image.new("RGB", (8, 8), "red").save(path, compress_level=compression)
                images.append(path)
            def records():
                for name, image in zip(("first", "second"), images):
                    for question_index, question in enumerate(("Color?", "Where?")):
                        yield name, str(root / name), 0, question_index, ImageCaption(
                            name, f"{name}:{question_index}", image, "red",
                            {"question": question, "answer": "red", "question_index": question_index})
                yield "caption", str(root / "caption"), 0, 0, ImageCaption(
                    "caption", "caption:0", images[0], "red",
                    {"sample_kind": "caption", "question_index": 0})
            path = root / "dedup.sqlite"
            report = build_index(path, records(), {"recipe": "test"}, working_directory=root / "scratch")
            self.assertEqual(report["pairs_seen"], 5)
            self.assertEqual(report["duplicate_pairs"], 2)
            with DedupIndex(path) as index:
                first = index.member("first", str(root / "first"))
                second = index.member("second", str(root / "second"))
                caption = index.member("caption", str(root / "caption"))
                self.assertTrue(first.keep(0, 0))
                self.assertTrue(first.keep(0, 1))
                self.assertFalse(second.keep(0, 0))
                self.assertEqual(list(second.image_indices(1, 0, 1)), [])
                self.assertEqual(first.image_key(0), second.image_key(0))
                self.assertEqual(first.image_key(0), caption.image_key(0))
                index.require_members({name: [(root / name,)] for name in ("first", "second", "caption")})
                with self.assertRaisesRegex(ValueError, "dataset directories"):
                    index.require_members({"first": [(root / "first",)]})
            with self.assertRaises(FileExistsError):
                build_index(path, records(), {"recipe": "test"})
            from scripts.data.vqa import transfer
            from scripts.data.vqa.deduplicate import publish_index

            with patch.object(transfer, "BUCKET_ROOT", root / "bucket"):
                target = root / "bucket/juice_artifacts/vqa_extended/fresh"
                copied = publish_index(path, target)
                self.assertEqual(copied.read_bytes(), path.read_bytes())
                self.assertTrue((target / "PUBLISHED.json").is_file())
                with self.assertRaises(FileExistsError):
                    publish_index(path, target)

    def test_caption_partition_keeps_native_indices_after_duplicates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = root / "image.png"
            Image.new("RGB", (8, 8), "blue").save(image)
            def records():
                for number, caption in enumerate(("first", "first", "second", "second", "third", "third")):
                    yield "allava", str(root / "train"), number, 0, ImageCaption(
                        "allava", str(number), image, caption,
                        {"sample_kind": "caption"})
            path = root / "dedup.sqlite"
            build_index(path, records(), {"allava": "test"})
            with DedupIndex(path) as index:
                selection = index.member("allava", str(root / "train"))
                partitions = [list(selection.image_indices(6, part, 2)) for part in range(2)]
            self.assertEqual(partitions, [[0, 4], [2]])


    def test_native_index_keeps_long_answers_without_a_language_policy(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = root / "image.png"
            Image.new("RGB", (8, 8), "red").save(image)
            recipe = {"first": "source", "second": "source"}
            answer = " ".join(["long"] * 200)
            records = [
                (name, str(root / name), 0, 0, ImageCaption(name, name, image, answer, {
                    "sample_kind": "vqa", "question": "Describe?", "answer": answer}))
                for name in recipe]
            path = root / "index.sqlite"
            report = build_index(path, records, recipe)
            self.assertNotIn("filtering", report)
            self.assertEqual(report["duplicate_pairs"], 1)
            self.assertEqual(report["unique_pairs"], 1)
            with DedupIndex(path) as index:
                self.assertEqual(index.counts["first", str(root / "first")][1:], (1, 1))
                self.assertEqual(index.counts["second", str(root / "second")][1:], (0, 0))


class DatasetDedupCacheTests(unittest.TestCase):
    def test_existing_index_reuses_legacy_name_and_checks_data_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "first").mkdir()
            (root / "second").mkdir()
            first = LMDBVQAFixture(root / "first")
            second = LMDBVQAFixture(root / "second")
            cache = root / "cache"
            index = deduplicate.prepare_dataset_cache("first", first.spec, cache)
            with self.assertRaisesRegex(ValueError, "different data"):
                deduplicate.prepare_dataset_cache("first", second.spec, cache)
            with sqlite3.connect(index) as connection:
                connection.execute("DELETE FROM metadata WHERE key='members'")
                connection.execute("INSERT INTO metadata VALUES ('key', 'legacy-hash')")
            legacy = index.rename(index.with_name("legacy-hash.sqlite"))
            with patch.object(deduplicate, "native_records", side_effect=AssertionError("unexpected rescan")):
                self.assertEqual(deduplicate.prepare_dataset_cache("first", first.spec, cache), legacy)
            legacy.with_name("another.sqlite").touch()
            with self.assertRaisesRegex(ValueError, "multiple dataset indexes"):
                deduplicate.prepare_dataset_cache("first", first.spec, cache)

    def test_dataset_reuse_selection_and_global_equivalence(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "first").mkdir()
            (root / "second").mkdir()
            first = LMDBVQAFixture(root / "first")
            second = LMDBVQAFixture(root / "second")
            catalog = {"first": first.spec, "second": second.spec}
            cache = root / "cache"
            baseline = root / "baseline.sqlite"
            deduplicate.build_index(baseline, deduplicate.native_records(catalog), catalog)
            first_recipe = {"first": first.spec}
            deduplicate.build_index(
                root / "first.sqlite", deduplicate.cached_native_records(first_recipe, cache), first_recipe)
            with patch.object(deduplicate, "native_records", wraps=deduplicate.native_records) as scan:
                combined = root / "combined.sqlite"
                deduplicate.build_index(combined, deduplicate.cached_native_records(catalog, cache), catalog)
                self.assertEqual([list(call.args[0]) for call in scan.call_args_list], [["second"]])
            with sqlite3.connect(baseline) as original, sqlite3.connect(combined) as actual:
                for table in ("excluded", "discarded_images", "members", "shared_images"):
                    self.assertEqual(
                        original.execute(f"SELECT * FROM {table} ORDER BY 1, 2, 3").fetchall(),
                        actual.execute(f"SELECT * FROM {table} ORDER BY 1, 2, 3").fetchall())
            with DedupIndex(combined) as index:
                self.assertEqual(index.report["duplicate_pairs"], 24)
            with patch.object(deduplicate, "native_records", side_effect=AssertionError("unexpected rescan")):
                selected = {"second": second.spec}
                path = root / "second.sqlite"
                deduplicate.build_index(path, deduplicate.cached_native_records(selected, cache), selected)
                with DedupIndex(path) as index:
                    self.assertEqual(index.report["unique_pairs"], 24)
                    self.assertEqual(index.report.get("duplicate_pairs", 0), 0)
            changed = {"first": {**first.spec, "english_only": True}}
            with patch.object(deduplicate, "native_records", side_effect=AssertionError("unexpected rescan")):
                deduplicate.build_index(
                    root / "changed.sqlite", deduplicate.cached_native_records(changed, cache), changed)
            first.write_marker(revision="changed")
            with patch.object(deduplicate, "native_records", side_effect=AssertionError("unexpected rescan")):
                deduplicate.build_index(
                    root / "changed-marker.sqlite", deduplicate.cached_native_records(first_recipe, cache),
                    first_recipe)

    def test_incomplete_dataset_cache_is_not_reused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "first").mkdir()
            fixture = LMDBVQAFixture(root / "first")
            catalog = {"first": fixture.spec}
            original = deduplicate.native_records

            def interrupted(*args, **kwargs):
                yield next(iter(original(*args, **kwargs)))
                raise RuntimeError("interrupted")

            with patch.object(deduplicate, "native_records", side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    list(deduplicate.cached_native_records(catalog, root / "cache"))
            self.assertEqual(list((root / "cache").rglob("*.sqlite")), [])
            self.assertEqual(len(list(deduplicate.cached_native_records(catalog, root / "cache"))), 24)

    def test_multi_rank_threaded_cache_matches_serial(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "first").mkdir()
            (root / "second").mkdir()
            first = LMDBVQAFixture(root / "first")
            second = LMDBVQAFixture(root / "second")
            second.write_marker(sample_kind="caption")
            second.spec["adapter"] = "lmdb_caption"
            catalog = {"first": first.spec, "second": second.spec}
            serial = root / "serial.sqlite"
            parallel = root / "parallel.sqlite"
            deduplicate.build_index(serial, deduplicate.native_records(catalog), catalog)
            deduplicate.build_index(
                parallel,
                deduplicate.cached_native_records(catalog, root / "cache", chunk_size=2, ranks=2, io_threads=2),
                catalog)
            with sqlite3.connect(serial) as expected, sqlite3.connect(parallel) as actual:
                for table in ("excluded", "discarded_images", "members", "shared_images"):
                    self.assertEqual(
                        expected.execute(f"SELECT * FROM {table} ORDER BY 1, 2, 3").fetchall(),
                        actual.execute(f"SELECT * FROM {table} ORDER BY 1, 2, 3").fetchall())

    def test_cli_selects_and_reuses_sources(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "first").mkdir()
            (root / "second").mkdir()
            first = LMDBVQAFixture(root / "first")
            second = LMDBVQAFixture(root / "second")
            catalog = {"first": first.spec, "second": second.spec}
            catalog_path = root / "catalog.json"
            catalog_path.write_text(json.dumps({"version": 1, "datasets": catalog}))
            command = [sys.executable, "-m", "scripts.data.vqa.deduplicate",
                       "--catalog", str(catalog_path), "--cache-dir", str(root / "cache"),
                       "--ranks", "2", "--io-threads", "2", "--chunk-size", "2"]
            prepared = subprocess.run(command + ["--prepare-only", "--datasets", "first"],
                                      check=True, capture_output=True, text=True)
            self.assertIn("dataset_cache_complete", prepared.stdout)
            self.assertFalse((root / "cache" / "second").exists())
            output = root / "combined.sqlite"
            combined = subprocess.run(command + ["--output", str(output), "--datasets", "first", "second"],
                                      check=True, capture_output=True, text=True)
            self.assertIn("dataset_cache_reuse", combined.stdout)
            self.assertIn('"dataset": "second"', combined.stdout)
            with DedupIndex(output) as index:
                self.assertEqual(index.report["duplicate_pairs"], 24)
            reused = subprocess.run(command + ["--output", str(output), "--datasets", "first", "second"],
                                    check=True, capture_output=True, text=True)
            self.assertIn("combined_index_reuse", reused.stdout)


if __name__ == "__main__":
    unittest.main()
