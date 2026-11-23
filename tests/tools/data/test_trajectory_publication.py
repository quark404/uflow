"""Trajectory catalog publication checks. Last modified: 2026-11-23."""

import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import lmdb
import yaml

from scripts.data.trajectory import publish as publication
from juice.dataloader.trajectory import build_episode_dataset
from juice.dataloader.trajectory.catalog import scan_catalog
from juice.dataloader.trajectory.collection import scan_collection
from tests.helpers.trajectories import write_hwm_pack, write_pack


OWNED_CATALOG_ROOT = publication.BUCKET_CATALOG_ROOT


class TrajectoryPublicationTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bucket = self.root / "bucket" / "catalog"
        self.guard = patch.object(publication, "BUCKET_CATALOG_ROOT", self.bucket)
        self.guard.start()
        self.addCleanup(self.guard.stop)
        pack = self.root / "train" / "pack"
        write_hwm_pack(pack, "robotwin")
        inventory = {"sources": {
            "robotwin": {"dataset_type": "robotwin", "path_patterns": [str(pack)]},
            "robotwin_alias": {"dataset_type": "robotwin", "path_patterns": [str(pack)]},
        }}
        (self.root / "inventory.json").write_text(json.dumps(inventory))
        self.config = {
            "version": 1, "kind": "collection", "inventory": str(self.root / "inventory.json"),
            "catalog_root": str(self.root / "catalogs"), "normalization": {"mode": "deferred"},
        }
        self.path = self.root / "collection.yaml"
        self.path.write_text(yaml.safe_dump(self.config))
        scan_collection(self.path, self.root / "work", workers=1)
        self.target = self.bucket / "hwm" / "v1_fixture"

    def test_collection_publication_preserves_bytes_counts_and_alias_dedup(self):
        manifest = publication.publish(self.path, self.target)
        self.assertEqual(manifest["format"], "uflow_trajectory_catalog_publication_v1")
        self.assertEqual(set(manifest["sources"]), {"robotwin", "robotwin_alias"})
        self.assertEqual(json.loads((self.target / "PUBLISHED.json").read_text()), manifest)
        inventory = self.root / "inventory.json"
        self.assertEqual(inventory.read_bytes(), (self.target / "inventory.json").read_bytes())
        self.assertEqual(manifest["inventory"]["sha256"], publication.digest(inventory))
        for name, member in manifest["sources"].items():
            for filename in ("catalog.sqlite", "catalog.json"):
                source = self.root / "catalogs" / name / filename
                copied = self.target / name / filename
                self.assertEqual(source.read_bytes(), copied.read_bytes())
                self.assertEqual(member["files"][filename]["bytes"], copied.stat().st_size)
            self.assertEqual(member["splits"]["train"]["eligible_episodes"], 1)
        self.config["catalog_root"] = str(self.target)
        self.config["inventory"] = manifest["inventory"]["path"]
        self.path.write_text(yaml.safe_dump(self.config))
        dataset = build_episode_dataset(self.path)
        try:
            self.assertEqual(len(dataset), 1)
            self.assertEqual(dataset.duplicate_alias_rows, 1)
            self.assertEqual(dataset[0].action_targets.shape, (6, 14))
        finally:
            dataset.close()
        self.assertFalse(list(self.target.rglob("*-wal")))
        self.assertFalse(list(self.target.rglob("*-journal")))

    def test_single_abc_publication_uses_version_root_and_keeps_split_isolation(self):
        pack = self.root / "abc" / "train" / "task" / "chunk_000"
        write_pack(pack)
        source = {
            "version": 1, "name": "abc130k", "adapter": "abc130k_lmdb", "primary_camera": "top",
            "splits": {"train": str(pack.parents[1])}, "catalog": str(self.root / "abc/catalog.sqlite"),
        }
        source_path = self.root / "abc.yaml"
        source_path.write_text(yaml.safe_dump(source))
        scan_catalog(source_path, self.root / "abc-work", workers=1)
        target = self.bucket / "abc130k" / "v1_fixture"
        manifest = publication.publish(source_path, target)
        source["catalog"] = str(target / "catalog.sqlite")
        self.assertEqual(manifest["sources"]["abc130k"]["catalog"], source["catalog"])
        dataset = build_episode_dataset(source)
        try:
            self.assertEqual(len(dataset), 1)
            self.assertEqual(dataset[0].ref.split, "train")
        finally:
            dataset.close()

    def test_existing_version_is_never_overwritten(self):
        publication.publish(self.path, self.target)
        before = {str(path): path.read_bytes() for path in self.target.rglob("*") if path.is_file()}
        with self.assertRaises(FileExistsError):
            publication.publish(self.path, self.target)
        self.assertEqual(before, {str(path): path.read_bytes() for path in self.target.rglob("*") if path.is_file()})

    def test_destination_must_be_canonical_owned_bucket_catalog(self):
        for target in (self.root / "outside", Path("relative/catalog"), self.bucket / "../outside"):
            with self.subTest(target=target), self.assertRaises(ValueError):
                publication.publish(self.path, target)
        alias = self.root / "alias"
        alias.symlink_to(self.root / "outside", target_is_directory=True)
        with self.assertRaises(ValueError):
            publication.publish(self.path, alias / "version")

    def test_stale_failed_or_inconsistent_source_never_creates_destination(self):
        self.config["overrides"] = {"robotwin": {"camera": "other"}}
        self.path.write_text(yaml.safe_dump(self.config))
        with self.assertRaisesRegex(ValueError, "stale"):
            publication.publish(self.path, self.target)
        self.assertFalse(self.target.exists())
        self.config.pop("overrides")
        self.path.write_text(yaml.safe_dump(self.config))
        report_path = self.root / "catalogs/robotwin/catalog.json"
        report = json.loads(report_path.read_text())
        report["splits"]["train"]["eligible_episodes"] = 99
        report_path.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "report"):
            publication.publish(self.path, self.target)
        self.assertFalse(self.target.exists())
        with lmdb.open(str(self.root / "train/pack/index")) as environment:
            with environment.begin(write=True) as transaction:
                transaction.put(b"__len__", pickle.dumps(99))
        scan_collection(self.path, self.root / "changed-source-work", workers=1)
        with self.assertRaisesRegex(ValueError, "failed"):
            publication.publish(self.path, self.target)
        self.assertFalse(self.target.exists())

    def test_source_mutation_during_copy_prevents_publication_marker(self):
        copy = publication.copy_file

        def change_source(source, destination):
            checksum = copy(source, destination)
            if source.name == "catalog.json":
                source.write_text(source.read_text() + "\n")
            return checksum

        with patch.object(publication, "copy_file", side_effect=change_source):
            with self.assertRaisesRegex(ValueError, "changed"):
                publication.publish(self.path, self.target)
        self.assertFalse((self.target / "PUBLISHED.json").exists())

    def test_corrupted_copy_prevents_publication_marker(self):
        copy = publication.copy_file

        def corrupt_copy(source, destination):
            checksum = copy(source, destination)
            if destination.name == "catalog.json":
                destination.write_bytes(b"corrupt")
            return checksum

        with patch.object(publication, "copy_file", side_effect=corrupt_copy):
            with self.assertRaisesRegex(ValueError, "SHA256"):
                publication.publish(self.path, self.target)
        self.assertFalse((self.target / "PUBLISHED.json").exists())

    def test_inventory_mutation_prevents_publication_marker(self):
        copy = publication.copy_file

        def change_inventory(source, destination):
            checksum = copy(source, destination)
            if destination.name == "inventory.json":
                source.write_text(source.read_text() + "\n")
            return checksum

        with patch.object(publication, "copy_file", side_effect=change_inventory):
            with self.assertRaisesRegex(ValueError, "inventory SHA256"):
                publication.publish(self.path, self.target)
        self.assertFalse((self.target / "PUBLISHED.json").exists())

    def test_only_published_files_are_reopened_for_hashing(self):
        with patch.object(publication, "digest", wraps=publication.digest) as digest:
            manifest = publication.publish(self.path, self.target)
        paths = [call.args[0] for call in digest.call_args_list]
        expected = [self.target / "inventory.json"]
        for source in manifest["sources"].values():
            expected.extend(Path(source["catalog"]).parent / name for name in source["files"])
        self.assertCountEqual(paths, expected)

    def test_active_trajectory_configs_use_pinned_bucket_versions(self):
        root = Path(__file__).resolve().parents[3]
        abc_paths = []
        for filename in ("abc130k.yaml", "abc130k_subtasks.yaml"):
            config = yaml.safe_load((root / "data/trajectory/sources" / filename).read_text())
            catalog = Path(config["catalog"])
            self.assertTrue(catalog.is_relative_to(OWNED_CATALOG_ROOT / "abc130k"))
            self.assertEqual(catalog.name, "catalog.sqlite")
            self.assertTrue(catalog.parent.name.startswith("v1_"))
            abc_paths.append(catalog)
        self.assertEqual(abc_paths[0], abc_paths[1])
        selected = yaml.safe_load((root / "data/trajectory/sources/hwm_selected.yaml").read_text())
        catalog_root = Path(selected["catalog_root"])
        self.assertTrue(catalog_root.is_relative_to(OWNED_CATALOG_ROOT / "hwm_selected"))
        self.assertTrue(catalog_root.name.startswith("v1_"))


if __name__ == "__main__":
    unittest.main()
