"""LLaVA conversion regression tests. Last modified: 2026-11-17."""

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from PIL import Image, UnidentifiedImageError

from juice.dataloader.common.lmdb_reader import ImageReader
from juice.dataloader.vqa.adapters.lmdb_vqa import checked_source, episode_records
from juice.dataloader.vqa.datasets import get_source
from juice.training.config import TrainConfig
from scripts.data.vqa.convert_llava import convert_dataset
from tests.helpers.lmdb_vqa import Tokenizer


class LlavaConversionTests(unittest.TestCase):
    def test_full_lmdb_retains_text_that_the_128_12_reader_filters(self):
        from collections import Counter
        from dataclasses import replace
        from juice.dataloader.vqa.adapters.lmdb_vqa import read_episode

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            Image.new("RGB", (24, 12), "red").save(root / "image.png")
            long_answer = " ".join(["red"] * 20)
            long_question = " ".join(["color"] * 130) + "?"
            pairs = [("Color?", "red"), ("Describe?", long_answer), (long_question, "red")]
            turns = [turn for question, answer in pairs for turn in (
                {"from": "human", "value": question}, {"from": "gpt", "value": answer})]
            (root / "rows.json").write_text(json.dumps([
                {"id": "native", "image": "image.png", "conversations": turns}]))
            definition = {"source": "okvqa", "kind": "vqa", "root": str(root),
                          "annotation": "rows.json", "image_root": "."}
            marker = convert_dataset("okvqa", definition, root / "converted")
            self.assertEqual(marker["questions"], 3)
            spec = get_source("okvqa").reader_spec({
                "root": str(root / "converted/okvqa"), "split": "train", "usage": "train"})
            directory = Path(spec["root"]) / "train"
            cfg = TrainConfig(run_name="test", language_protocol="pre", text_canvas=128, qa_answer_window=12)
            snapshot = {str(path): path.read_bytes() for path in directory.rglob("*") if path.is_file()}
            with ImageReader() as reader:
                self.assertEqual(read_episode(reader, directory, 0, spec)[1], list(enumerate(pairs)))
                counts = Counter()
                records = episode_records("okvqa", spec, directory, reader, 0, Tokenizer(), cfg, counts)
                self.assertEqual([record.metadata["question_index"] for record in records], [0])
                self.assertEqual((counts["answer_window_filtered"], counts["text_canvas_filtered"]), (1, 1))
                expanded = replace(cfg, text_canvas=256, qa_answer_window=32)
                records = episode_records("okvqa", spec, directory, reader, 0, Tokenizer(), expanded, Counter())
                self.assertEqual(len(records), 3)
            self.assertEqual(snapshot, {str(path): path.read_bytes()
                                        for path in directory.rglob("*") if path.is_file()})

    def test_full_conversion_to_shared_lmdb_preserves_qa_and_excludes_val(self):
        from collections import Counter

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "media.zip"
            payload = io.BytesIO()
            Image.new("RGB", (24, 12), "red").save(payload, "PNG")
            with zipfile.ZipFile(archive, "w") as stream:
                stream.writestr("train2014/image.png", payload.getvalue())
            turns = [{"from": "human", "value": "<image>\nColor?"},
                     {"from": "gpt", "value": "red"},
                     {"from": "human", "value": "Number?"},
                     {"from": "gpt", "value": "two"}]
            rows = [{"id": index, "image": "train2014/image.png", "conversations": turns} for index in range(2)]
            rows.append({"id": "validation", "image": "val2014/missing.png", "conversations": turns})
            (root / "rows.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
            definition = {"source": "okvqa", "kind": "vqa", "root": str(root), "annotation": "rows.jsonl",
                          "archives": [str(archive)], "training_prefixes": ["train2014/"],
                          "excluded_prefixes": ["val2014/"]}
            result = convert_dataset("okvqa", definition, root / "converted", io_threads=2)
            self.assertEqual((result["images"], result["questions"]), (1, 2))
            self.assertEqual(result["counts"]["rows"], 3)
            self.assertEqual(result["counts"]["excluded_split"], 1)
            self.assertEqual(result["counts"]["duplicate_pairs"], 2)
            spec = get_source("okvqa").reader_spec({"root": str(root / "converted/okvqa"),
                                                   "split": "train", "usage": "train"})
            checked_source(spec)
            cfg = TrainConfig(run_name="test", language_protocol="pre", text_canvas=128, qa_answer_window=12)
            with ImageReader() as reader:
                records = episode_records("okvqa", spec, Path(spec["root"]) / "train",
                                          reader, 0, Tokenizer(), cfg, Counter())
                self.assertEqual(records[0].caption, "Question: Color? Answer: red")
                self.assertEqual(records[0].metadata["storage"], "lmdb")
                with reader.read(records[0].image) as image:
                    self.assertEqual(image.size, (24, 12))
            with self.assertRaises(FileExistsError):
                convert_dataset("okvqa", definition, root / "converted")

    def test_allava_keeps_caption_supervision_in_lmdb(self):
        from juice.dataloader.vqa.adapters.lmdb_vqa import read_episode

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            Image.new("RGB", (24, 12), "blue").save(root / "image.png")
            (root / "caption.json").write_text(json.dumps([{"id": "native", "image": "image.png", "conversations": [
                {"from": "human", "value": "A caption prompt, not a question."},
                {"from": "gpt", "value": "A blue image."}]}]))
            definition = {"source": "allava", "kind": "caption", "root": str(root),
                          "annotation": "caption.json", "image_root": "."}
            convert_dataset("allava_laion", definition, root / "converted")
            spec = get_source("allava").reader_spec({"root": str(root / "converted/allava_laion"),
                                                    "split": "train", "usage": "train"})
            checked_source(spec)
            self.assertEqual(spec["adapter"], "lmdb_caption")
            with ImageReader() as reader:
                _, pairs, _, _ = read_episode(reader, Path(spec["root"]) / "train", 0, spec)
            self.assertEqual(pairs, [(0, ("Describe the image.", "A blue image."))])

    def test_missing_images_are_skipped_and_counted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            Image.new("RGB", (24, 12), "blue").save(root / "image.png")
            turns = [{"from": "human", "value": "Describe."},
                     {"from": "gpt", "value": "A blue image."}]
            rows = [{"id": name, "image": name, "conversations": turns}
                    for name in ("image.png", "missing1.png", "missing2.png", "missing1.png")]
            (root / "caption.json").write_text(json.dumps(rows))
            definition = {"source": "allava", "kind": "caption", "root": str(root),
                          "annotation": "caption.json", "image_root": "."}
            marker = convert_dataset("allava_laion", definition, root / "converted")
            self.assertEqual((marker["images"], marker["questions"]), (1, 1))
            self.assertEqual(marker["counts"]["excluded_missing_images"], 3)
            self.assertEqual(marker["excluded_images"], {"missing1.png": 2, "missing2.png": 1})

    def test_missing_archive_members_are_skipped(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            Image.new("RGB", (24, 12), "blue").save(root / "image.png")
            archive = root / "images.zip"
            with zipfile.ZipFile(archive, "w") as images:
                images.write(root / "image.png", "train/image.png")
            turns = [{"from": "human", "value": "Describe."},
                     {"from": "gpt", "value": "A blue image."}]
            (root / "caption.json").write_text(json.dumps([
                {"id": name, "image": name, "conversations": turns}
                for name in ("train/image.png", "train/missing.png")]))
            definition = {"source": "allava", "kind": "caption", "root": str(root),
                          "annotation": "caption.json", "archives": [str(archive)],
                          "training_prefixes": ["train/"], "excluded_prefixes": []}
            marker = convert_dataset("allava_zip", definition, root / "converted")
            self.assertEqual((marker["images"], marker["questions"]), (1, 1))
            self.assertEqual(marker["counts"]["excluded_missing_images"], 1)
            self.assertEqual(marker["excluded_images"], {"train/missing.png": 1})

    def test_laion_skips_missing_and_corrupt_images_with_all_their_pairs(self):
        from juice.dataloader.vqa.adapters.lmdb_vqa import read_episode

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            Image.new("RGB", (24, 12), "blue").save(root / "good.png")
            (root / "bad.png").write_bytes(b"not an image")
            turns = [{"from": "human", "value": "Describe."},
                     {"from": "gpt", "value": "A blue image."},
                     {"from": "human", "value": "Describe again."},
                     {"from": "gpt", "value": "Another caption."}]
            rows = [
                {"id": name, "image": name, "conversations": turns}
                for name in ("good.png", "missing.png", "bad.png", "bad.png")]
            rows.append({"id": "bad-label", "image": "bad.png", "conversations": [
                {"from": "invalid"}, {"from": "invalid"}]})
            (root / "caption.json").write_text(json.dumps(rows))
            definition = {"source": "allava", "kind": "caption", "root": str(root),
                          "annotation": "caption.json", "image_root": ".", "variant": "laion"}
            marker = convert_dataset("allava_laion", definition, root / "converted")
            self.assertEqual((marker["images"], marker["questions"]), (1, 2))
            self.assertEqual(marker["counts"]["excluded_missing_images"], 1)
            self.assertEqual(marker["counts"]["excluded_missing_pairs"], 2)
            self.assertEqual(marker["counts"]["excluded_corrupt_images"], 3)
            self.assertEqual(marker["counts"]["excluded_corrupt_pairs"], 5)
            self.assertEqual(marker["excluded_images"], {"missing.png": 1, "bad.png": 3})
            spec = get_source("allava").reader_spec({"root": str(root / "converted/allava_laion"),
                                                    "split": "train", "usage": "train"})
            with ImageReader() as reader:
                _, pairs, _, _ = read_episode(reader, Path(spec["root"]) / "train", 0, spec)
            self.assertEqual([pair[1][1] for pair in pairs], ["A blue image.", "Another caption."])

    def test_other_sources_still_fail_on_corrupt_image(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "image.png").write_bytes(b"corrupt")
            (root / "caption.json").write_text(json.dumps([{
                "id": "native", "image": "image.png", "conversations": [
                    {"from": "human", "value": "Describe."},
                    {"from": "gpt", "value": "A blue image."}]}]))
            definition = {"source": "okvqa", "kind": "vqa", "root": str(root),
                          "annotation": "caption.json", "image_root": "."}
            with self.assertRaisesRegex(UnidentifiedImageError, "image.png"):
                convert_dataset("okvqa_bad", definition, root / "converted")

    def test_laion_does_not_hide_storage_permission_errors(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "caption.json").write_text(json.dumps([{
                "id": "native", "image": "image.png", "conversations": [
                    {"from": "human", "value": "Describe."},
                    {"from": "gpt", "value": "A blue image."}]}]))
            definition = {"source": "allava", "kind": "caption", "root": str(root),
                          "annotation": "caption.json", "image_root": ".", "variant": "laion"}
            with patch.object(Path, "read_bytes", side_effect=PermissionError("bucket unavailable")):
                with self.assertRaisesRegex(PermissionError, "bucket unavailable"):
                    convert_dataset("allava_laion", definition, root / "converted")

    def test_validation_only_annotations_are_saved_full_but_not_promoted_to_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            Image.new("RGB", (24, 12), "blue").save(root / "image.png")
            caption = " ".join(["blue"] * 200)
            (root / "rows.json").write_text(json.dumps([{"id": "native", "image": "image.png", "conversations": [
                {"from": "human", "value": "Describe."}, {"from": "gpt", "value": caption}]}]))
            definition = {"source": "coco_karpathy", "kind": "caption", "root": str(root),
                          "annotation": "rows.json", "image_root": "."}
            marker = convert_dataset("coco_karpathy_full", definition, root / "converted", split="validation")
            self.assertEqual((marker["images"], marker["questions"]), (1, 1))
            spec = get_source("coco_karpathy").reader_spec({
                "root": str(root / "converted/coco_karpathy_full"), "split": "validation",
                "usage": "evaluation_only"})
            checked_source(spec, training=False)
            with self.assertRaisesRegex(ValueError, "non-train"):
                checked_source(dict(spec, usage="train", training_approved=True))

    def test_every_new_dataset_has_a_dataset_owned_lmdb_source(self):
        from juice.dataloader.vqa.datasets import SOURCE_MODULES

        for name in ("coco_internvl", "coco_karpathy", "cocorem", "cocotextv2",
                     "cocotextv2_gpt4o", "okvqa", "tallyqa", "allava"):
            self.assertTrue(get_source(name).reader_spec({})["adapter"].startswith("lmdb_"))
            self.assertNotIn(".datasets.", SOURCE_MODULES[name])

    def test_verified_publication_preserves_jfs_and_never_reuses_a_destination(self):
        from scripts.data.vqa import transfer
        from scripts.data.vqa.publish_converted import publish_dataset

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source_root, bucket = root / "jfs", root / "bucket"
            source_root.mkdir()
            bucket.mkdir()
            Image.new("RGB", (24, 12), "blue").save(root / "image.png")
            (root / "caption.json").write_text(json.dumps([{
                "id": "native", "image": "image.png", "conversations": [
                    {"from": "human", "value": "Describe."}, {"from": "gpt", "value": "A blue image."}]}]))
            definition = {"source": "allava", "kind": "caption", "root": str(root),
                          "annotation": "caption.json", "image_root": "."}
            convert_dataset("allava_laion", definition, source_root)
            target = bucket / "uflow-data/images_01/fresh"
            with patch.object(transfer, "SOURCE_ROOT", source_root), patch.object(transfer, "BUCKET_ROOT", bucket):
                result = publish_dataset("allava_laion", definition, source_root, target, 65536)
                with self.assertRaises(FileExistsError):
                    publish_dataset("allava_laion", definition, source_root, target, 65536)
            self.assertTrue(result["source_preserved"])
            checked_source(result["target_spec"])
            self.assertEqual(
                (source_root / "allava_laion/train/COMPLETED.json").read_bytes(),
                (target / "allava_laion/train/COMPLETED.json").read_bytes())
            self.assertTrue((source_root / "allava_laion/publication.json").is_file())

    def test_publication_restart_reuses_only_verified_matching_receipts(self):
        from scripts.data.vqa import transfer
        from scripts.data.vqa.publish_converted import publish_ready

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source_root, bucket = root / "jfs", root / "bucket"
            source_root.mkdir()
            bucket.mkdir()
            Image.new("RGB", (24, 12), "blue").save(root / "image.png")
            (root / "caption.json").write_text(json.dumps([{
                "id": "native", "image": "image.png", "conversations": [
                    {"from": "human", "value": "Describe."}, {"from": "gpt", "value": "A blue image."}]}]))
            definition = {"source": "allava", "kind": "caption", "root": str(root),
                          "annotation": "caption.json", "image_root": "."}
            convert_dataset("allava_vflan", definition, source_root)
            config = {"output_root": str(source_root), "bucket_root": str(bucket / "uflow-data/images_01/fresh"),
                      "datasets": {"allava_vflan": definition}}
            with patch.object(transfer, "SOURCE_ROOT", source_root), patch.object(transfer, "BUCKET_ROOT", bucket):
                first = publish_ready(config, source_root / "first")
                with patch.object(transfer, "copy_one", side_effect=AssertionError("must not republish")):
                    second = publish_ready(config, source_root / "restart")
                self.assertEqual(first, second)
                changed = dict(config, bucket_root=str(bucket / "uflow-data/images_01/other"))
                with self.assertRaisesRegex(RuntimeError, "receipt"):
                    publish_ready(changed, source_root / "changed")
                marker_path = Path(config["bucket_root"]) / "allava_vflan/train/COMPLETED.json"
                marker = json.loads(marker_path.read_text())
                marker["annotation"] = "changed"
                marker_path.write_text(json.dumps(marker))
                with self.assertRaisesRegex(RuntimeError, "identity changed"):
                    publish_ready(config, source_root / "tampered")

    def test_failed_conversion_is_not_silently_skipped(self):
        from scripts.data.vqa import transfer
        from scripts.data.vqa.publish_converted import publish_ready

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            (root / "allava_laion").mkdir()
            (root / "allava_laion/conversion_status.json").write_text(json.dumps({
                "state": "failed", "error": "missing image"}))
            config = {"output_root": str(root), "bucket_root": str(root / "bucket"),
                      "datasets": {"allava_laion": {"source": "allava"}}}
            with patch.object(transfer, "SOURCE_ROOT", root):
                with self.assertRaisesRegex(RuntimeError, "missing image"):
                    publish_ready(config, root / "evidence", wait_for_conversion=True)


if __name__ == "__main__":
    unittest.main()
