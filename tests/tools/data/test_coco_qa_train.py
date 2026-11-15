import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from PIL import Image

from scripts.data.vqa.coco_qa_train import build, eligible_coco_images
from juice.dataloader.common.lmdb_reader import ImageReader


class CocoQATrainTest(unittest.TestCase):
    def test_only_train14_ids_outside_both_validation_sets_and_probes(self):
        groups = [
            ("asset1", ["coco/train2017/000000000001.jpg"], 0),
            ("asset2", ["coco/train2017/000000000002.jpg"], 0),
            ("asset3", ["coco/train2017/000000000003.jpg"], 0),
            ("asset4", ["coco/train2017/000000000004.jpg"], 1),
            ("asset5", ["coco/train2017/000000000005.jpg"], 0),
            ("asset6", ["coco/train2017/000000000006.jpg"], 0),
        ]
        chosen, counts = eligible_coco_images(
            groups, {1, 2, 3, 4, 5, 6}, {2}, {3},
            ["coco/train2017/000000000005.jpg"],
        )
        self.assertEqual(chosen, {1: ["asset1"], 4: ["asset4"], 6: ["asset6"]})
        self.assertEqual(counts["excluded_val2014"], 1)
        self.assertEqual(counts["excluded_val2017"], 1)
        self.assertEqual(counts["excluded_probe"], 1)
        default_chosen, _ = eligible_coco_images(groups, {1, 2, 3, 4, 5, 6}, {2}, {3})
        self.assertEqual(default_chosen, {1: ["asset1"], 4: ["asset4"], 5: ["asset5"], 6: ["asset6"]})

    def test_unknown_and_multiple_image_paths_fail_closed(self):
        for paths in (["coco/unknown/000000000001.jpg"],
                      ["coco/train2017/000000000001.jpg", "coco/train2017/000000000002.jpg"]):
            with self.subTest(paths=paths), self.assertRaises(ValueError):
                eligible_coco_images([("asset", paths, 0)], {1}, set(), set(), [])

    def test_build_writes_only_selected_vqa_and_deduplicates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            database_path = root / "annotations.sqlite"
            database = sqlite3.connect(database_path)
            database.executescript("""
                CREATE TABLE groups(asset TEXT, paths TEXT, image_count INTEGER, prefix TEXT, heldout INTEGER);
                CREATE TABLE pairs(asset TEXT, kind TEXT, question TEXT, answer TEXT, line INTEGER,
                                   turn INTEGER, origin TEXT, original_id TEXT, occurrences INTEGER);
            """)
            for identity in (1, 2):
                database.execute("INSERT INTO groups VALUES (?,?,?,?,?)",
                                 (f"asset{identity}", json.dumps([f"coco/train2017/{identity:012d}.jpg"]),
                                  1, "coco", 0))
            database.executemany("INSERT INTO pairs VALUES (?,?,?,?,?,?,?,?,?)", [
                ("asset1", "vqa", "Color?", "red", 1, 0, "source", "1", 1),
                ("asset1", "vqa", "Color?", "red", 2, 0, "source", "2", 1),
                ("asset1", "caption", "Describe", "red image", 3, 0, "source", "3", 1),
                ("asset2", "vqa", "Private?", "heldout", 4, 0, "source", "4", 1),
            ])
            database.commit()
            database.close()
            images = root / "images.zip"
            image_buffer = io.BytesIO()
            Image.new("RGB", (4, 4), "red").save(image_buffer, format="JPEG")
            with zipfile.ZipFile(images, "w") as archive:
                for identity in (1, 2):
                    archive.writestr(f"train2014/COCO_train2014_{identity:012d}.jpg", image_buffer.getvalue())
            with patch("scripts.data.vqa.plan.ALLOWED_ROOT", root):
                result = build(database_path, images, root / "out", {1, 2}, {2}, set(), [],
                               metadata_scratch=root)
            self.assertEqual(result["images"], 1)
            self.assertEqual(result["questions"], 1)
            self.assertEqual(result["counts"]["excluded_val2014"], 1)
            self.assertEqual(result["counts"]["duplicate_pairs"], 1)
            directory = root / "out/coco_qa/images_01/vqa/train"
            with ImageReader() as reader:
                entry = reader.get(directory / "index", "0")
                pairs = reader.get(directory / "labels", f'{entry["uuid"]}/question_answer')
                self.assertEqual(pairs, [(0, [("Color?", "red")])])


if __name__ == "__main__":
    unittest.main()
