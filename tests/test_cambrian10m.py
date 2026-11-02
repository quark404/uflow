"""The full native annotation, not a relabelled Cambrian7M subset, is authoritative."""

import hashlib
import io
import json
from pathlib import Path
import sqlite3
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from data.image_text_lmdb.cambrian10m import ArchiveParts, REVISION, apply_protected_images, build_package, connection, index_annotations
from juice.data.lmdb_reader import ImageReader


class Cambrian10MTest(unittest.TestCase):
    def test_native_dialogues_zero_images_and_duplicate_pairs_are_retained(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            row = {"id": "one", "image": "source/image.jpg", "source": "native",
                   "conversations": [{"from": "human", "value": "<image>\nColor?"},
                                     {"from": "gpt", "value": "red"}]}
            text = {"id": "text", "conversations": [{"from": "human", "value": "Hello"},
                                                   {"from": "gpt", "value": "Hi"}]}
            pair = dict(row, id="pair", image=["source/one.jpg", "source/two.jpg"])
            payload = "".join(json.dumps(value) + "\n" for value in (row, row, text, pair)).encode()
            annotation = root / "Cambrian10M.jsonl"
            annotation.write_bytes(payload)
            with patch("data.image_text_lmdb.plan.ALLOWED_ROOT", root), \
                    patch("data.image_text_lmdb.cambrian10m.ANNOTATION_SHA256", hashlib.sha256(payload).hexdigest()):
                report = index_annotations(annotation, root / "work")
            self.assertEqual(report["counts"]["rows"], 4)
            self.assertEqual(report["counts"]["images_00_rows"], 1)
            self.assertEqual(report["counts"]["images_02_rows"], 1)
            self.assertEqual(report["unique_pairs_by_kind"]["vqa"], 2)
            database = connection(root / "work/annotations.sqlite", readonly=True)
            try:
                self.assertEqual(database.execute("SELECT COUNT(*) FROM dialogues").fetchone()[0], 3)
                self.assertEqual(database.execute("SELECT MAX(occurrences) FROM pairs").fetchone()[0], 2)
                self.assertEqual(database.execute("SELECT COUNT(*) FROM text_only").fetchone()[0], 1)
            finally:
                database.close()

    def test_wrong_annotation_hash_cannot_publish_completion(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            annotation = root / "not-the-full-source.jsonl"
            annotation.write_text(json.dumps({"conversations": []}) + "\n")
            with patch("data.image_text_lmdb.plan.ALLOWED_ROOT", root):
                with self.assertRaisesRegex(ValueError, "SHA256"):
                    index_annotations(annotation, root / "work")
            self.assertFalse((root / "work/ANNOTATIONS_COMPLETED.json").exists())

    def test_native_full_package_merges_subsources_and_keeps_zero_image_dialogues(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            original = root / "raw"
            original.mkdir()
            buffers = {}
            for color in ("red", "blue"):
                image = io.BytesIO()
                Image.new("RGB", (16, 8), color).save(image, "PNG")
                buffers[color] = image.getvalue()
            rows = []
            repository = {"revision": REVISION, "files": []}
            sources = {"scienceqa": [("scienceqa/one.png", "red"), ("scienceqa/two.png", "blue")],
                       "coco": [("coco/one.png", "red")]}
            for prefix, members in sources.items():
                archive_path = original / f"{prefix}.tar.gz"
                with tarfile.open(archive_path, "w:gz") as archive:
                    for name, color in members:
                        member = tarfile.TarInfo(name)
                        member.size = len(buffers[color])
                        archive.addfile(member, io.BytesIO(buffers[color]))
                        rows.append({"id": name, "image": name, "source": prefix,
                                     "conversations": [{"from": "human", "value": "Color?"},
                                                       {"from": "gpt", "value": color}]})
                repository["files"].append({"filename": archive_path.name, "bytes": archive_path.stat().st_size,
                                            "sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest()})
            rows.append({"id": "language", "conversations": [{"from": "human", "value": "Hello"},
                                                           {"from": "gpt", "value": "Hi"}]})
            payload = "".join(json.dumps(row) + "\n" for row in rows).encode()
            annotation = root / "Cambrian10M.jsonl"
            annotation.write_bytes(payload)
            inventory = root / "inventory.json"
            inventory.write_text(json.dumps({
                "derived_collections": {"cambrian_lmdb_v1": {"raw_root": str(original)}},
                "raw_collections": {"cambrian_media_expansion": {"root": str(root / "extra")}},
                "datasets": {"native": {"adapter": "lmdb_vqa", "source": "cambrian_scienceqa", "split": "train"}}}))
            repository_path = root / "repository.json"
            repository_path.write_text(json.dumps(repository))
            with patch("data.image_text_lmdb.plan.ALLOWED_ROOT", root), \
                    patch("data.image_text_lmdb.cambrian10m.NEW_MEDIA_ROOT", root / "new"), \
                    patch("data.image_text_lmdb.cambrian10m.ANNOTATION_SHA256", hashlib.sha256(payload).hexdigest()):
                index_annotations(annotation, root / "work")
                report = build_package(root / "work", root / "package", inventory, repository_path,
                                       metadata_scratch=root)
            self.assertEqual(sum(part["questions"] for part in report["partitions"]), 2)
            splits = {part["spec"]["split"]: part["questions"] for part in report["partitions"]}
            self.assertEqual(splits, {"review": 1, "train": 1})
            self.assertTrue(all(part["spec"]["source"] == "cambrian10m" for part in report["partitions"]))
            self.assertTrue((root / "package/validation.json").is_file())
            dialogue_count = 0
            with ImageReader() as reader:
                for partition in report["partitions"]:
                    directory = Path(partition["spec"]["root"]) / partition["spec"]["split"]
                    entry = reader.get(directory / "index", "0")
                    metadata = reader.get(directory / "meta", f'{entry["uuid"]}/source_metadata')
                    self.assertNotIn("raw_dialogues", metadata)
                    dialogue_count += len(reader.get(directory / "meta", f'{entry["uuid"]}/raw_dialogues'))
            self.assertEqual(dialogue_count, 3)
            text = json.loads((root / "package/cambrian10m/images_00/text/review/COMPLETED.json").read_text())
            self.assertEqual(text["dialogues"], 1)
            coverage = json.loads((root / "package/native_coverage.json").read_text())
            self.assertEqual(coverage["annotation_rows"], 4)
            self.assertEqual(coverage["image_groups_by_status"], {"1": 3})

    def test_archive_parts_hash_every_part_and_preserve_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            parts = []
            for index, content in enumerate((b"first", b"second")):
                path = root / str(index)
                path.write_bytes(content)
                parts.append({"path": str(path), "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()})
            with patch("data.image_text_lmdb.plan.ALLOWED_ROOT", root):
                with ArchiveParts(parts) as stream:
                    self.assertEqual(stream.read(), b"firstsecond")
                parts[1]["sha256"] = "0" * 64
                with ArchiveParts(parts) as stream:
                    with self.assertRaisesRegex(ValueError, "SHA256"):
                        stream.read()

    def test_curated_probe_images_remain_protected_without_an_exact_dialogue_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            database = sqlite3.connect(root / "conversion.sqlite")
            try:
                database.execute("CREATE TABLE groups(asset TEXT PRIMARY KEY, heldout INTEGER)")
                path = "dvqa/images/probe.png"
                asset = hashlib.sha256(json.dumps([path], ensure_ascii=False).encode()).hexdigest()
                database.execute("INSERT INTO groups VALUES (?,0)", (asset,))
                database.commit()
                report = apply_protected_images(database, [path])
                self.assertEqual(report["newly_protected"], 1)
                self.assertEqual(database.execute("SELECT heldout FROM groups").fetchone()[0], 1)
                self.assertEqual(apply_protected_images(database, [path])["already_protected"], 1)
            finally:
                database.close()


if __name__ == "__main__":
    unittest.main()
