import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from juice.dataloader.vqa.catalog import ImageCaption
from juice.dataloader.vqa.deduplication import DedupIndex
from scripts.data.vqa.deduplicate import build_index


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
            with DedupIndex(path, {"recipe": "test"}) as index:
                first = index.member("first", str(root / "first"))
                second = index.member("second", str(root / "second"))
                caption = index.member("caption", str(root / "caption"))
                self.assertTrue(first.keep(0, 0))
                self.assertTrue(first.keep(0, 1))
                self.assertFalse(second.keep(0, 0))
                self.assertEqual(list(second.image_indices(1, 0, 1)), [])
                self.assertEqual(first.image_key(0), second.image_key(0))
                self.assertEqual(first.image_key(0), caption.image_key(0))
            with self.assertRaisesRegex(ValueError, "recipe"):
                DedupIndex(path, {"recipe": "changed"})
            with self.assertRaises(FileExistsError):
                build_index(path, records(), {"recipe": "test"})
            from scripts.data.vqa import transfer
            from scripts.data.vqa.deduplicate import publish_index

            with patch.object(transfer, "BUCKET_ROOT", root / "bucket"):
                target = root / "bucket/juice_artifacts/vqa_extended/fresh"
                copied = publish_index(path, target, {"recipe": "test"})
                self.assertEqual(copied.read_bytes(), path.read_bytes())
                self.assertTrue((target / "PUBLISHED.json").is_file())
                with self.assertRaises(FileExistsError):
                    publish_index(path, target, {"recipe": "test"})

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
            with DedupIndex(path, {"allava": "test"}) as index:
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
            with DedupIndex(path, recipe) as index:
                self.assertEqual(index.counts["first", str(root / "first")][1:], (1, 1))
                self.assertEqual(index.counts["second", str(root / "second")][1:], (0, 0))


if __name__ == "__main__":
    unittest.main()
