"""Merged trajectory catalog. Last modified: 2026-11-17."""

import json
import hashlib
import multiprocessing
import pickle
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from juice.dataloader.trajectory.catalog import CatalogEpisodes, initialize, signature
from juice.dataloader.trajectory.collection import CollectionEpisodes, MergedCatalog
from juice.dataloader.trajectory.task_cache import snapshot_key
from scripts.data.trajectory.merge_catalogs import TABLES, merge_catalogs


def read_catalog_in_child(merged, queue):
    queue.put((merged.pid, merged.get().execute("SELECT value FROM manifest WHERE key='status'").fetchone()[0],
               merged.pid))
    merged.close()


class MergedCatalogTest(unittest.TestCase):
    def test_collection_initializes_from_merged_catalog_without_opening_source_catalogs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = []
            for name in ("first", "second"):
                source = {"version": 1, "name": name, "adapter": "hwm_lmdb",
                          "splits": {"train": str(root)}, "primary_camera": "top",
                          "catalog": str(root / f"{name}.sqlite")}
                with sqlite3.connect(source["catalog"]) as connection:
                    initialize(connection, source)
                    report = {"source": name, "signature": signature(source), "status": "complete",
                              "pack_failures": 0}
                    connection.execute("INSERT INTO metadata VALUES ('report', ?)", (json.dumps(report),))
                    for number, pack in enumerate(("/shared", f"/{name}"), 1):
                        connection.execute("INSERT INTO packs VALUES (?, 'train', '{}', 'scanned', 1, 1, NULL)",
                                           (pack,))
                        connection.execute("INSERT INTO episodes VALUES (?, ?, 'train', ?, ?,"
                                           " 'task', 12, '{\"camera\": \"top\"}', 'ready')",
                                           (number, pack, f"key-{number}", "shared" if pack == "/shared" else name))
                source["representations"] = {"xyz_stats": {
                    "catalog_sha256": hashlib.sha256(Path(source["catalog"]).read_bytes()).hexdigest()}}
                sources.append(source)
            output = root / "merged.sqlite"
            merge_catalogs(sources, output)
            configuration = {"kind": "collection", "merged_catalog": str(output)}
            with patch("juice.dataloader.trajectory.collection.collection_sources",
                       return_value=({}, sources, "inventory")):
                baseline = CollectionEpisodes("unused")
            try:
                with patch("juice.dataloader.trajectory.collection.collection_sources",
                           return_value=(configuration, sources, "inventory")), \
                     patch("juice.dataloader.trajectory.catalog.read_index_connection",
                           side_effect=AssertionError("source catalog read")), \
                     patch("juice.dataloader.trajectory.collection.connect_readonly",
                           wraps=__import__("juice.dataloader.trajectory.catalog", fromlist=["connect_readonly"]).connect_readonly) as connect:
                    merged = CollectionEpisodes("unused")
                try:
                    self.assertEqual(connect.call_count, 1)
                    self.assertEqual(merged.duplicate_alias_rows, baseline.duplicate_alias_rows)
                    self.assertEqual([dataset.ids.tolist() for dataset in merged.datasets],
                                     [dataset.ids.tolist() for dataset in baseline.datasets])
                    self.assertEqual(merged.lengths.tolist(), baseline.lengths.tolist())
                    self.assertEqual(merged.ends, baseline.ends)
                    cfg = SimpleNamespace(action_mode="padded", action_dim=16, action_normalization="hwm_affine",
                                          text_canvas=128, state_dim=0)
                    preparation = SimpleNamespace(checked=lambda fn: fn(), agree=lambda value: None, rank=1)
                    arguments = ({}, [], ("top",), 8, cfg, None, preparation)
                    expected = snapshot_key(baseline.datasets[0], *arguments)
                    with patch("juice.dataloader.trajectory.task_cache.read_index_connection",
                               side_effect=AssertionError("source catalog read")), \
                         patch("juice.dataloader.trajectory.task_cache._file_hash",
                               side_effect=AssertionError("source catalog hash")), \
                         patch("juice.dataloader.trajectory.task_cache.fingerprint", return_value="{}"):
                        self.assertEqual(snapshot_key(merged.datasets[0], *arguments), expected)
                        preparation.rank = 0
                        self.assertEqual(snapshot_key(merged.datasets[0], *arguments), expected)
                finally:
                    merged.close()
            finally:
                baseline.close()

    def test_runtime_uses_one_connection_and_keeps_source_local_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = []
            for name in ("first", "second"):
                source = {"version": 1, "name": name, "adapter": "hwm_lmdb",
                          "splits": {"train": str(root)}, "primary_camera": "top",
                          "catalog": str(root / f"{name}.sqlite")}
                with sqlite3.connect(source["catalog"]) as connection:
                    initialize(connection, source)
                    report = {"source": name, "signature": signature(source), "status": "complete",
                              "pack_failures": 0}
                    connection.execute("INSERT INTO metadata VALUES ('report', ?)", (json.dumps(report),))
                    connection.execute("INSERT INTO packs VALUES (?, 'train', '{}', 'scanned', 1, 1, NULL)",
                                       (f"/{name}",))
                    connection.execute("INSERT INTO episodes VALUES (1, ?, 'train', 'key', ?,"
                                       " 'task', 12, '{\"camera\": \"top\"}', 'ready')",
                                       (f"/{name}", f"uuid-{name}"))
                sources.append(source)
            output = root / "merged.sqlite"
            merge_catalogs(sources, output)
            merged = MergedCatalog(output, sources)
            with self.assertRaisesRegex(ValueError, "snapshot differs"):
                merged.verify_report("first", {"status": "different"})
            with patch("juice.dataloader.trajectory.catalog.make_adapter"):
                originals = [CatalogEpisodes(source) for source in sources]
                datasets = [CatalogEpisodes(source, merged_catalog=merged) for source in sources]
                for original, dataset in zip(originals, datasets):
                    self.assertEqual(original.ids.tolist(), dataset.ids.tolist())
                    self.assertEqual(original.lengths.tolist(), dataset.lengths.tolist())
                    self.assertEqual(original.descriptor(0), dataset.descriptor(0))
                self.assertIs(datasets[0].connection, datasets[1].connection)
                self.assertEqual(datasets[0].descriptor(0)[0].uuid, "uuid-first")
                self.assertEqual(datasets[1].descriptor(0)[0].uuid, "uuid-second")
                datasets[0].close()
                self.assertEqual(datasets[1].descriptor(0)[0].uuid, "uuid-second")
                for dataset in originals + datasets:
                    dataset.close()
                merged.close()

    def test_connections_reopen_after_close_pickle_and_fork(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "merged.sqlite"
            with sqlite3.connect(path) as connection:
                connection.executescript(
                    "CREATE TABLE manifest (key TEXT PRIMARY KEY, value TEXT);"
                    "INSERT INTO manifest VALUES ('status', 'complete');"
                    "CREATE TABLE sources (name TEXT, catalog TEXT);")
            merged = MergedCatalog(path, [])
            original = merged.get()
            restored = pickle.loads(pickle.dumps(merged))
            self.assertIsNone(restored.connection)
            self.assertEqual(restored.get().execute("SELECT value FROM manifest").fetchone()[0], "complete")
            context = multiprocessing.get_context("fork")
            queue = context.Queue()
            child = context.Process(target=read_catalog_in_child, args=(merged, queue))
            child.start()
            parent_pid, status, child_pid = queue.get(timeout=10)
            child.join(timeout=10)
            self.assertEqual(child.exitcode, 0)
            self.assertEqual(parent_pid, merged.pid)
            self.assertEqual(child_pid, child.pid)
            self.assertEqual(status, "complete")
            self.assertEqual(original.execute("SELECT value FROM manifest").fetchone()[0], "complete")
            merged.close()
            self.assertEqual(merged.get().execute("SELECT value FROM manifest").fetchone()[0], "complete")
            merged.close()
            restored.close()

    def test_preserves_source_local_ids_rows_and_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = []
            for name in ("first", "second"):
                source = {"version": 1, "name": name, "adapter": "hwm_lmdb", "splits": {"train": {}},
                          "primary_camera": "top", "catalog": str(root / f"{name}.sqlite")}
                with sqlite3.connect(source["catalog"]) as connection:
                    initialize(connection, source)
                    report = {"source": name, "signature": signature(source), "status": "complete",
                              "pack_failures": 0}
                    connection.execute("INSERT INTO metadata VALUES ('report', ?)", (json.dumps(report),))
                    connection.execute("INSERT INTO packs VALUES (?, 'train', '{}', 'scanned', 1, 1, NULL)",
                                       ("/shared",))
                    connection.execute("INSERT INTO episodes VALUES (1, '/shared', 'train', 'key', 'uuid',"
                                       " 'task', 12, '{\"camera\": \"top\"}', 'ready')")
                    connection.execute("INSERT INTO issues VALUES ('/shared', 'bad', 'bad record')")
                sources.append(source)
            output = root / "merged.sqlite"
            result = merge_catalogs(sources, output)
            self.assertEqual(result["sources"], 2)
            with sqlite3.connect(output) as connection:
                self.assertEqual(connection.execute(
                    "SELECT source,id,pack,uuid,header FROM episodes ORDER BY source").fetchall(),
                    [('first', 1, '/shared', 'uuid', '{"camera": "top"}'),
                     ('second', 1, '/shared', 'uuid', '{"camera": "top"}')])
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM packs").fetchone()[0], 2)
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM issues").fetchone()[0], 2)
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM metadata").fetchone()[0], 4)
                self.assertEqual(connection.execute("SELECT value FROM manifest WHERE key='status'").fetchone()[0],
                                 "complete")
                for source in sources:
                    with sqlite3.connect(source["catalog"]) as original:
                        for table, columns in TABLES.items():
                            fields = ",".join(columns)
                            expected = original.execute(f"SELECT {fields} FROM {table}").fetchall()
                            actual = connection.execute(
                                f"SELECT {fields} FROM {table} WHERE source=?", (source["name"],)).fetchall()
                            self.assertCountEqual(actual, expected)
            with self.assertRaises(FileExistsError):
                merge_catalogs(sources, output)
            incomplete = root / "incomplete.sqlite"
            with self.assertRaisesRegex(ValueError, "does not match source"):
                merge_catalogs([{**sources[0], "name": "wrong"}], incomplete)
            with sqlite3.connect(incomplete) as connection:
                self.assertEqual(connection.execute("SELECT value FROM manifest WHERE key='status'").fetchone()[0],
                                 "building")


if __name__ == "__main__":
    unittest.main()
