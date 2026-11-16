"""VQA dataset-index reuse and cross-source isolation. Last modified: 2026-11-16."""

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from juice.dataloader.vqa.deduplication import DedupIndex
from scripts.data.vqa import deduplicate
from tests.helpers.lmdb_vqa import LMDBVQAFixture


class DatasetDedupCacheTests(unittest.TestCase):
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
            with DedupIndex(combined, catalog) as index:
                self.assertEqual(index.report["duplicate_pairs"], 24)

            with patch.object(deduplicate, "native_records", side_effect=AssertionError("unexpected rescan")):
                selected = {"second": second.spec}
                path = root / "second.sqlite"
                deduplicate.build_index(path, deduplicate.cached_native_records(selected, cache), selected)
                with DedupIndex(path, selected) as index:
                    self.assertEqual(index.report["unique_pairs"], 24)
                    self.assertEqual(index.report.get("duplicate_pairs", 0), 0)

            changed = {"first": {**first.spec, "english_only": True}}
            with patch.object(deduplicate, "native_records", wraps=deduplicate.native_records) as scan:
                deduplicate.build_index(
                    root / "changed.sqlite", deduplicate.cached_native_records(changed, cache), changed)
                self.assertEqual(scan.call_count, 1)
            first.write_marker(revision="changed")
            with patch.object(deduplicate, "native_records", wraps=deduplicate.native_records) as scan:
                deduplicate.build_index(
                    root / "changed-marker.sqlite", deduplicate.cached_native_records(first_recipe, cache),
                    first_recipe)
                self.assertEqual(scan.call_count, 1)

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
            with DedupIndex(output, catalog) as index:
                self.assertEqual(index.report["duplicate_pairs"], 24)
            reused = subprocess.run(command + ["--output", str(output), "--datasets", "first", "second"],
                                    check=True, capture_output=True, text=True)
            self.assertIn("combined_index_reuse", reused.stdout)


if __name__ == "__main__":
    unittest.main()
