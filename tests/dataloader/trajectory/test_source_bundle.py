"""Portable source bundles and offline validation. Last modified: 2026-11-23."""

from collections import Counter
from contextlib import closing, redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest

import yaml

from juice.dataloader.trajectory.catalog import CatalogEpisodes, initialize
from juice.dataloader.trajectory.collection import CollectionEpisodes, collection_sources
from juice.dataloader.trajectory.common.conversion import source_contract
from juice.dataloader.trajectory.sources import get_source
from juice.dataloader.trajectory.task_cache import write_index
from juice.dataloader.trajectory.tasks import TaskRule
from scripts.data.trajectory import bundle
from scripts.data.trajectory.merge_catalogs import merge_catalogs


class SourceBundleTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.names = ("robotwin1_0", "robotwin2_clean_2500")
        self.inventory = self.root / "inventory.json"
        self.inventory.write_text(json.dumps({"sources": {
            name: {"dataset_type": get_source(name).family, "path_patterns": [str(self.root / name / "*")]}
            for name in self.names}}))
        self.rules = [TaskRule("action_policy", horizon=2)]
        self.source_paths = [self.make_source(name, held=(index == 0)) for index, name in enumerate(self.names)]

    def make_source(self, name, *, held):
        directory = self.root / name
        directory.mkdir()
        catalog = directory / "catalog.sqlite"
        task_index = directory / "tasks.sqlite"
        pack = str(directory / "pack")
        config = {"version": 1, "name": name, "adapter": "hwm_lmdb", "primary_camera": "top",
                  "catalog": str(catalog), "splits": {"train": {"patterns": [pack]}}}
        with closing(sqlite3.connect(catalog)) as connection, connection:
            initialize(connection, config)
            report = {"source": name, "primary_camera": "top", "status": "complete", "pack_failures": 0}
            connection.execute("INSERT INTO metadata VALUES ('report', ?)", (json.dumps(report),))
            connection.execute("INSERT INTO packs VALUES (?, 'train', '', 'scanned', 3, 3, NULL)", (pack,))
            connection.executemany("INSERT INTO episodes VALUES (?, ?, 'train', ?, ?, '', 4, '{}', 'ready')",
                                   [(index + 1, pack, str(index), f"{name}-{index}") for index in range(3)])
        episodes = CatalogEpisodes(config)
        try:
            write_index(task_index, SimpleNamespace(
                episodes=episodes, rules=self.rules, blocks=[(index, 0, range(2)) for index in range(3)],
                episode_lengths=[4] * 3, language_identities=[[]] * 3, episode_contexts=[None] * 3,
                counts=Counter(action_policy=6), filtered_counts={}, source_counts={name: 3},
                prepared_packs={name: {pack}}))
        finally:
            episodes.close()
        holdout = [{"source": name, "episode_id": f"{name}-0"}] if held else []
        (directory / "holdout.yaml").write_text(yaml.safe_dump(holdout))
        (directory / "xyz.json").write_text(json.dumps({
            "version": 1, "method": "train_catalog_full_frame_xyz_minmax_v1", "source": name,
            "frame": "base", "representation": "eef8", "validation_seed": 42, "validation_scope": "source",
            "validation_episodes": holdout, "excluded_validation_episodes": len(holdout),
            "minimum": [[-1, -2, -3]] * 2, "maximum": [[1, 2, 3]] * 2,
            "urdf_sha256": source_contract(name)["kinematics"]["urdf_sha256"],
        }))
        return directory / "source.yaml"

    def build(self, path, *, held):
        source = path.parent.name
        return self.run_cli("build", "--source", source, "--catalog", path.parent / "catalog.sqlite",
                            "--task-index", path.parent / "tasks.sqlite", "--xyz-stats", path.parent / "xyz.json",
                            "--output", path, *(("--holdout", path.parent / "holdout.yaml") if held else ("--train-only",)))

    def run_cli(self, *args):
        with redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()):
            bundle.main([str(arg) for arg in args])
        return output.getvalue()

    def test_build_move_compose_and_verify(self):
        self.build(self.source_paths[0], held=True)
        self.build(self.source_paths[1], held=False)
        manifest = yaml.safe_load(self.source_paths[0].read_text())
        self.assertEqual(manifest["task_index"], "tasks.sqlite")
        self.assertEqual(manifest["representations"]["xyz_stats"], "xyz.json")
        self.assertEqual(yaml.safe_load(self.source_paths[1].read_text())["validation_episodes"], [])
        moved = self.root / "assets" / self.names[0]
        moved.parent.mkdir()
        shutil.move(self.source_paths[0].parent, moved)
        collection = self.root / "recipes" / "collection.yaml"
        self.run_cli("compose", "--inventory", self.inventory, "--output", collection,
                     moved / "source.yaml", self.source_paths[1])
        rendered = yaml.safe_load(collection.read_text())
        self.assertEqual(set(rendered), {"version", "kind", "inventory", "source_bundles"})
        self.assertEqual(rendered["source_bundles"][0], f"../assets/{self.names[0]}/source.yaml")
        _, sources, _ = collection_sources(collection)
        self.assertEqual(sources[0]["task_index"], str(moved / "tasks.sqlite"))
        self.assertEqual(sources[0]["representations"]["xyz_stats"]["source"], self.names[0])
        self.assertEqual(sources[1]["validation_episodes"], [])
        addendum = self.run_cli("verify", collection)
        self.assertIn('"validation_episodes": 1', addendum)
        self.assertIn('"excluded_windows": 2', addendum)
        self.assertIn('"training_windows": 10', addendum)
        self.assertIn('"identity": "verified"', addendum)

    def test_mapping_with_overrides_and_merged_catalog(self):
        for index, path in enumerate(self.source_paths):
            self.build(path, held=(index == 0))
        config = {"version": 1, "kind": "collection", "inventory": "inventory.json", "sources": list(self.names),
                  "source_bundles": {self.names[0]: f"{self.names[0]}/source.yaml"},
                  "overrides": {self.names[0]: {"index_length_policy": "actual_records"},
                                self.names[1]: {"catalog": str(self.source_paths[1].parent / "catalog.sqlite"),
                                                "task_index": str(self.source_paths[1].parent / "tasks.sqlite")}}}
        path = self.root / "collection.yaml"
        path.write_text(yaml.safe_dump(config))
        _, sources, _ = collection_sources(path)
        self.assertEqual(sources[0]["options"]["index_length_policy"], "actual_records")
        merged = self.root / "merged.sqlite"
        merge_catalogs(sources, merged)
        config["merged_catalog"] = str(merged)
        path.write_text(yaml.safe_dump(config))
        episodes = CollectionEpisodes(path)
        self.addCleanup(episodes.close)
        self.assertEqual(len(episodes), 6)
        self.assertEqual(episodes.sources[self.names[0]]["task_index"], sources[0]["task_index"])
        self.assertIn('"training_windows": 10', self.run_cli("verify", path))
        config["overrides"][self.names[0]]["task_index"] = sources[0]["task_index"]
        path.write_text(yaml.safe_dump(config))
        with self.assertRaisesRegex(ValueError, "cannot replace bundled fields"):
            collection_sources(path)

    def test_invalid_paths_holdouts_and_duplicate_sources_are_rejected(self):
        path = self.source_paths[0]
        stats_path = path.parent / "xyz.json"
        stats = json.loads(stats_path.read_text())
        stats_path.write_text(json.dumps({**stats, "validation_episodes": []}))
        with self.assertRaisesRegex(ValueError, "holdout"):
            bundle.build_bundle(self.build_spec(path, held=True), path)
        self.assertFalse(path.exists())
        stats_path.write_text(json.dumps(stats))
        self.build(path, held=True)
        with self.assertRaisesRegex(SystemExit, "2"):
            self.run_cli("compose", "--inventory", self.inventory, "--output", self.root / "bad.yaml", path, path)
        self.assertFalse((self.root / "bad.yaml").exists())
        stats_path.unlink()
        with self.assertRaisesRegex(SystemExit, "2"):
            self.run_cli("verify", path)

    def test_verify_distinguishes_stale_episode_order_from_legacy_length_checks(self):
        path = self.source_paths[0]
        self.build(path, held=True)
        catalog = path.parent / "catalog.sqlite"
        with closing(sqlite3.connect(catalog)) as connection, connection:
            connection.execute("UPDATE episodes SET key='temporary' WHERE id=2")
            connection.execute("UPDATE episodes SET key='1' WHERE id=3")
            connection.execute("UPDATE episodes SET key='2' WHERE id=2")
        with self.assertRaisesRegex(SystemExit, "2"):
            self.run_cli("verify", path)
        with closing(sqlite3.connect(path.parent / "tasks.sqlite")) as connection, connection:
            connection.execute("DELETE FROM metadata WHERE key IN ('rules', 'episode_identity_sha256')")
        self.assertIn('"identity": "legacy_lengths_only"', self.run_cli("verify", path))

    def test_build_pins_whole_pack_exclusions_from_legacy_collection(self):
        first, second = self.source_paths
        shared_pack = first.parent / "pack"
        with closing(sqlite3.connect(second.parent / "catalog.sqlite")) as connection, connection:
            connection.execute("INSERT INTO packs VALUES (?, 'train', '', 'scanned', 3, 3, NULL)", (str(shared_pack),))
            connection.executemany("INSERT INTO episodes VALUES (?, ?, 'train', ?, ?, '', 4, '{}', 'ready')",
                                   [(index + 4, str(shared_pack), str(index), f"{self.names[0]}-{index}")
                                    for index in range(3)])
        legacy = self.root / "legacy.yaml"
        legacy.write_text(yaml.safe_dump({"version": 1, "kind": "collection", "inventory": "inventory.json",
                                         "catalog_root": str(self.root), "sources": list(self.names)}))
        with self.assertRaisesRegex(SystemExit, "2"):
            self.build(second, held=False)
        self.run_cli("build", "--source", self.names[1], "--catalog", second.parent / "catalog.sqlite",
                     "--task-index", second.parent / "tasks.sqlite", "--xyz-stats", second.parent / "xyz.json",
                     "--train-only", "--output", second, "--from-collection", legacy)
        self.assertEqual(yaml.safe_load(second.read_text())["excluded_packs"], [f"../{self.names[0]}/pack"])
        self.assertIn('"training_episodes": 3', self.run_cli("verify", second))
        self.build(first, held=True)
        composed = self.root / "composed.yaml"
        self.run_cli("compose", "--inventory", self.inventory, "--output", composed, second, first)
        self.assertIn('"training_windows": 10', self.run_cli("verify", composed))

    def build_spec(self, path, *, held):
        return {"schema_version": 1, "source": path.parent.name, "catalog": "catalog.sqlite",
                "task_index": "tasks.sqlite", "validation_episodes": "holdout.yaml" if held else [],
                "representations": {"action": "eef8", "state": "eef8", "calibration_provenance": "test",
                                    "xyz_stats": "xyz.json"}}
