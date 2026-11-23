"""Caption conversion uses self-downloaded media. Last modified: 2026-11-23."""

from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from PIL import Image

from scripts.data.vqa.pretrain.prepare_captions import caption_sources, convert_source, publish_catalog, specification
from juice.dataloader.vqa.adapters.lmdb_vqa import checked_source, episode_records, read_episode
from juice.dataloader.vqa.catalog import load_image_captions
from juice.dataloader.common.lmdb_reader import ImageReader
from juice.training.config import TrainConfig
from juice.dataloader.vqa.raw import ImageCaptionStream
from tests.helpers.lmdb_vqa import Tokenizer


class CaptionConversionTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / "raw"
        self.collection = self.base / "derived"
        self.collection.mkdir()
        (self.collection / "captions").mkdir()
        (self.collection / "dataset_info.json").write_text(json.dumps({"version": 1, "datasets": {}}))
        self.source = "fixture"
        self.media = self.root / "extracted" / self.source
        self.media.mkdir(parents=True)
        buffer = io.BytesIO()
        Image.new("RGB", (12, 8), "red").save(buffer, "PNG")
        self.payload = buffer.getvalue()
        (self.media / "one.png").write_bytes(self.payload)
        (self.root / "fixture.tar.gz").write_bytes(b"fixture archive")
        (self.root / "download_manifest.json").write_text(json.dumps({"revision": "pinned", "files": [
            {"filename": "fixture.tar.gz", "sha256": "known", "bytes": 15}]}))
        (self.media / ".juice_extraction_complete.json").write_text(json.dumps({"revision": "pinned", "sha256": "known"}))

    def row(self, **updates):
        return {"id": "example", "source": self.source, "image": f"{self.source}/one.png", "kind": "caption",
                "text": "A red square.", "prompt": "Describe the image.", **updates}

    def convert(self, rows):
        (self.collection / "captions/caption.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        return convert_source(self.root, self.collection, self.source, "signature", io_workers=2)

    def test_source_discovery_verifies_exact_annotation_bytes(self):
        path = self.collection / "captions/caption.jsonl"
        payload = b'\xef\xbb\xbf{"source":"coco"}\r\n\n{"source":"fixture"}\n'
        path.write_bytes(payload)
        checksum = hashlib.sha256(payload).hexdigest()
        self.assertEqual(caption_sources(path, checksum), ["fixture", "coco"])
        path.write_bytes(payload + b"\n")
        with self.assertRaisesRegex(ValueError, "completion marker"):
            caption_sources(path, checksum)

    def test_roundtrip_grouping_and_dedup_without_changing_original_images(self):
        before = (self.media / "one.png").stat().st_mtime_ns
        marker = self.convert([self.row(), self.row(), self.row(id="second", text="Another description.")])
        self.assertEqual((marker["images"], marker["captions"]), (1, 2))
        self.assertEqual(marker["counts"]["duplicate_pairs"], 1)
        self.assertEqual((self.media / "one.png").stat().st_mtime_ns, before)
        self.assertEqual(convert_source(self.root, self.collection, self.source, "signature"), marker)
        spec = specification(self.collection, self.source)
        directory, _ = checked_source(spec)
        with ImageReader() as reader:
            _, pairs, image, _ = read_episode(reader, directory, 0, spec)
            self.assertEqual(len(pairs), 2)
            with reader.read(image) as decoded:
                self.assertEqual(decoded.size, (12, 8))

    def test_bucket_is_rejected_before_source_reads_or_writes(self):
        for root, output in [(Path("/horizon-bucket/anything"), self.collection),
                             (self.root, Path("/horizon-bucket/output"))]:
            with self.assertRaisesRegex(ValueError, "never reads or copies bucket"):
                convert_source(root, output, "fixture", "signature")

    def test_symlink_cannot_escape_own_downloads(self):
        outside = self.base / "outside.png"
        outside.write_bytes(self.payload)
        (self.media / "link.png").symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "escapes"):
            self.convert([self.row(image="fixture/link.png")])

    def test_absent_own_archive_is_not_replaced_by_bucket_fallback(self):
        marker = convert_source(self.root, self.collection, "allava", "signature")
        self.assertEqual(marker["state"], "awaiting_own_download")
        self.assertFalse((self.collection / "caption_lmdb/allava").exists())

    def test_extraction_identity_is_required(self):
        (self.media / ".juice_extraction_complete.json").write_text(json.dumps({"sha256": "wrong"}))
        with self.assertRaisesRegex(ValueError, "identity"):
            self.convert([self.row()])

    def test_failed_image_conversion_is_never_published(self):
        with self.assertRaises(FileNotFoundError):
            self.convert([self.row(image="fixture/missing.png")])
        self.assertFalse((self.collection / "caption_lmdb/fixture/train/COMPLETED.json").exists())
        with self.assertRaises(FileExistsError):
            convert_source(self.root, self.collection, self.source, "signature")

    def test_probe_exclusion_and_no_text_truncation(self):
        marker = self.convert([self.row(probe_image=True), self.row(text="word " * 1000)])
        self.assertEqual(marker["counts"]["excluded_probe_pairs"], 1)
        self.assertEqual(marker["captions"], 1)

    def test_caption_cannot_be_loaded_as_vqa_or_mixed_without_explicit_recipe(self):
        self.convert([self.row()])
        spec = specification(self.collection, self.source)
        with self.assertRaisesRegex(ValueError, "caption/VQA"):
            checked_source(dict(spec, adapter="lmdb_vqa"))
        publish_catalog(self.collection)
        cfg = TrainConfig(run_name="fixture", dataset_info_path=str(self.collection / "image_text_dataset_info.json"),
                          train_datasets=[spec["source"]], train_dataset_samples=[0], micro_batch_size=1,
                          num_workers=0, image_size=16, text_canvas=64, qa_answer_window=1)
        records, _ = load_image_captions(cfg, Tokenizer())
        self.assertEqual(records[0].caption, "A red square.")
        self.assertNotIn("answer_tok_start", records[0].metadata)
        iterator = iter(ImageCaptionStream(cfg, 0, 1, Tokenizer()))
        try:
            self.assertEqual(next(iterator)["answer_tok_start"], -1)
        finally:
            iterator.close()
        with self.assertRaisesRegex(ValueError, "explicit caption"):
            load_image_captions(SimpleNamespace(**{**vars(cfg), "mixed_training": True}), Tokenizer())

    def test_caption_length_is_checked_on_load(self):
        self.convert([self.row()])
        spec = specification(self.collection, self.source)
        directory, _ = checked_source(spec)
        with ImageReader() as reader:
            counts = Counter()
            selected = episode_records("fixture", spec, directory, reader, 0, Tokenizer(),
                                       TrainConfig(run_name="test", text_canvas=2), counts)
        self.assertFalse(selected)
        self.assertEqual(counts["text_canvas_filtered"], 1)

    def test_changed_signature_does_not_overwrite_complete_output(self):
        self.convert([self.row()])
        with self.assertRaisesRegex(ValueError, "changed"):
            convert_source(self.root, self.collection, self.source, "changed")

    def test_coco_is_explicitly_review_only(self):
        spec = specification(self.collection, "coco")
        self.assertEqual((spec["split"], spec["usage"]), ("review", "review_only"))


if __name__ == "__main__":
    unittest.main()
