"""Dataset grouping, immutable publication and image/text preservation. Last modified: 2026-12-01."""

from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from PIL import Image
import pyarrow as arrow
import pyarrow.parquet as parquet

from scripts.data.vqa.convert import convert_job, digest, load_receipts, publish, run, specification, verified_inputs
from scripts.data.vqa.plan import FAMILIES, checked_path, job_for
from scripts.data.vqa.readers import coco_captions, parquet_records, robopoint_records, tar_captions
from juice.dataloader.vqa.adapters.lmdb_vqa import checked_source, episode_records, read_episode
from juice.dataloader.common.lmdb_reader import ImageReader
from tests.helpers.lmdb_vqa import LMDBVQAFixture


class ImageTextConversionTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.raw = self.base / "raw"
        self.output = self.base / "converted"
        self.raw.mkdir()
        self.output.mkdir()
        allowed = patch("scripts.data.vqa.plan.ALLOWED_ROOT", self.base)
        allowed.start()
        self.addCleanup(allowed.stop)
        buffer = io.BytesIO()
        Image.new("RGB", (12, 8), "red").save(buffer, "PNG")
        self.image = buffer.getvalue()

    def archive(self, members, name="shard.tar"):
        path = self.raw / name
        with tarfile.open(path, "w") as archive:
            for name, value in members:
                payload = value.encode() if isinstance(value, str) else value
                member = tarfile.TarInfo(name)
                member.size = len(payload)
                archive.addfile(member, io.BytesIO(payload))
        return path

    def make_job(self, path, family="pixelprose", reader="tar_caption", kind="caption", usage="train_candidate"):
        entry = {"source": family, "filename": path.name, "relative_path": path.name,
                 "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                 "usage": usage, "split": "train", "transport": "hf"}
        job = job_for(self.raw, [entry], family, kind, reader)
        proof = {"path": str(path), "bytes": entry["bytes"], "sha256": entry["sha256"],
                 "mtime_ns": path.stat().st_mtime_ns, "split": "train"}
        return job, [proof]

    def test_caption_roundtrip_grouping_dedup_and_full_text(self):
        text = "word " * 1000
        path = self.archive([("first.png", self.image), ("first.txt", text),
                             ("second.png", self.image), ("second.txt", text),
                             ("third.png", self.image), ("third.txt", "Another description.")])
        job, proofs = self.make_job(path)
        marker = convert_job(self.output, job, proofs, "fixture")
        self.assertEqual((marker["images"], marker["questions"], marker["counts"]["duplicate_pairs"]), (1, 2, 1))
        self.assertEqual(convert_job(self.output, job, proofs, "fixture"), marker)
        spec = specification(self.output, job)
        directory, _ = checked_source(spec, training=False)
        with self.assertRaisesRegex(ValueError, "non-train"):
            checked_source(dict(spec, usage="train"))
        with ImageReader() as reader:
            _, pairs, image, frames = read_episode(reader, directory, 0, spec)
            self.assertIsNone(frames)
            self.assertEqual(pairs[0][1][1], text.strip())
            with reader.read(image) as decoded:
                self.assertEqual(decoded.size, (12, 8))
        self.assertEqual(path.stat().st_mtime_ns, proofs[0]["mtime_ns"])

    def test_pixelprose_uses_dense_json_caption_not_original_txt(self):
        path = self.archive([("one.png", self.image), ("one.txt", "original"),
                             ("one.json", json.dumps({"vlm_caption": "dense", "uid": "source-id"}))])
        record = next(tar_captions(path, pixelprose=True))
        self.assertEqual(record.pairs[0][1], "dense")
        self.assertEqual(record.metadata["original_caption"], "original")
        self.assertEqual(record.metadata["upstream"]["uid"], "source-id")

    def test_unpaired_tar_and_noncontiguous_keys_are_not_published(self):
        path = self.archive([("one.png", self.image)])
        job, proofs = self.make_job(path)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            convert_job(self.output, job, proofs, "fixture")
        self.assertFalse((Path(specification(self.output, job)["root"]) / "train/COMPLETED.json").exists())
        path = self.archive([("one.png", self.image), ("one.txt", "one"),
                             ("two.png", self.image), ("two.txt", "two"), ("one.txt", "again")], "duplicate.tar")
        with self.assertRaisesRegex(ValueError, "noncontiguous"):
            list(tar_captions(path))

    def test_corrupt_image_rejections_are_explicit_and_do_not_touch_raw(self):
        path = self.archive([("good.png", self.image), ("good.txt", "A square."),
                             ("bad.jpg", b"bad image"), ("bad.txt", "Broken.")])
        job, proofs = self.make_job(path)
        marker = convert_job(self.output, job, proofs, "fixture")
        self.assertEqual(marker["counts"]["rejected_records"], 1)
        self.assertEqual(marker["counts"]["records_seen"], 2)
        report = Path(specification(self.output, job)["root"]) / "train/rejected_records.jsonl"
        self.assertEqual(json.loads(report.read_text())["record"], "bad")
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), proofs[0]["sha256"])

    def test_zero_byte_jpeg_is_rejected_without_losing_good_archive_records(self):
        path = self.archive([("good.png", self.image), ("good.txt", "A square."),
                             ("empty.jpg", b""), ("empty.txt", "Missing image.")])
        job, proofs = self.make_job(path)
        marker = convert_job(self.output, job, proofs, "fixture")
        self.assertEqual(marker["questions"], 1)
        self.assertEqual(marker["counts"]["records_seen"], 2)
        self.assertEqual(marker["counts"]["rejected_records"], 1)
        self.assertEqual(marker["counts"]["rejected_pairs"], 1)
        path = Path(specification(self.output, job)["root"]) / "train/rejected_records.jsonl"
        self.assertEqual(json.loads(path.read_text())["record"], "empty")

    def test_compatible_fix_reuses_only_explicitly_reviewed_completed_shards(self):
        path = self.archive([("one.png", self.image), ("one.txt", "caption")])
        job, proofs = self.make_job(path)
        marker = convert_job(self.output, job, proofs, "previous")
        with self.assertRaisesRegex(ValueError, "identity changed"):
            convert_job(self.output, job, proofs, "current")
        self.assertEqual(convert_job(self.output, job, proofs, "current", ["previous"]), marker)
        changed = dict(job, subset="different")
        with self.assertRaisesRegex(ValueError, "identity changed"):
            convert_job(self.output, changed, proofs, "current", ["previous"])

    def test_review_and_changed_identity_stay_isolated(self):
        path = self.archive([("one.png", self.image), ("one.txt", "caption")])
        job, proofs = self.make_job(path, usage="review_only")
        marker = convert_job(self.output, job, proofs, "fixture")
        self.assertEqual((marker["split"], marker["usage"]), ("review", "review_only"))
        with self.assertRaisesRegex(ValueError, "identity changed"):
            convert_job(self.output, job, proofs, "different")
        path.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "input changed"):
            convert_job(self.output, job, proofs, "fixture")

    def test_bucket_symlink_and_unsafe_tar_paths_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "JFS"):
            checked_path("/horizon-bucket/data")
        link = self.base / "link"
        link.symlink_to(self.raw, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink"):
            checked_path(link)
        path = self.archive([("../one.png", self.image)])
        with self.assertRaisesRegex(ValueError, "unsafe"):
            list(tar_captions(path))

    def test_parquet_docmatix_keeps_all_pages_and_all_questions(self):
        path = self.raw / "doc.parquet"
        row = {"images": [{"bytes": self.image, "path": None}] * 2,
               "texts": [{"user": "Page one?", "assistant": "A.", "source": "first"},
                         {"user": "Page two?", "assistant": "B.", "source": "second"}]}
        parquet.write_table(arrow.Table.from_pylist([row]), path)
        job, proofs = self.make_job(path, family="docmatix", reader="parquet", kind="vqa")
        job["raw_source"] = "docmatix_train_subset"
        marker = convert_job(self.output, job, proofs, "fixture")
        self.assertEqual((marker["images"], marker["questions"], marker["counts"]["image_payloads"]), (1, 2, 2))
        spec = specification(self.output, job)
        directory, _ = checked_source(spec, training=False)
        with ImageReader() as reader:
            _, pairs, image, frames = read_episode(reader, directory, 0, spec)
            self.assertEqual(len(image.keys), 2)
            self.assertEqual(len(pairs), 2)
            self.assertIsNone(frames)
            with reader.read(image) as decoded:
                self.assertEqual(decoded.size, (24, 8))

    def test_reference_images_do_not_get_a_video_prompt(self):
        fixture_root = self.base / "reader_fixture"
        fixture_root.mkdir()
        fixture = LMDBVQAFixture(fixture_root)
        uuid = "fixture:train:0"
        fixture.put("meta", f"{uuid}/camera_names", ["reference_000", "reference_001"])
        fixture.put("meta", f"{uuid}/source_metadata", {"reference_order": [0, 1]})
        for position in range(2):
            fixture.put("image", f"{uuid}/reference_{position:03d}/0", self.image)
        spec = dict(fixture.spec, image_policy="reference_grid")
        with ImageReader() as reader:
            selected = episode_records("fixture", spec, fixture.directory, reader, 0,
                                       fixture.tokenizer, fixture.cfg, Counter())
        self.assertTrue(selected)
        self.assertNotIn("earliest to latest", selected[0].caption)

    def test_sat_preserves_options_and_correct_answer(self):
        path = self.raw / "sat.parquet"
        parquet.write_table(arrow.Table.from_pylist([{"images": [{"bytes": self.image, "path": None}],
            "question": "How many?", "answers": ["1", "2"], "correct_answer": "2", "question_type": "count"}]), path)
        record = next(parquet_records(path, "sat_spatial_train"))
        self.assertEqual(record.pairs, [("How many?\nOptions:\n1\n2", "2")])

    def test_coco_reads_only_train_and_groups_captions(self):
        annotation_path = self.raw / "annotations.zip"
        image_path = self.raw / "images.zip"
        payload = {"images": [{"id": 1, "file_name": "one.png"}],
                   "annotations": [{"id": 10, "image_id": 1, "caption": "first"},
                                   {"id": 11, "image_id": 1, "caption": "second"}]}
        with zipfile.ZipFile(annotation_path, "w") as archive:
            archive.writestr("annotations/captions_train2014.json", json.dumps(payload))
            archive.writestr("annotations/captions_val2014.json", "invalid and must never be read")
        with zipfile.ZipFile(image_path, "w") as archive:
            archive.writestr("train2014/one.png", self.image)
        result = list(coco_captions(annotation_path, image_path))
        self.assertEqual(len(result), 1)
        self.assertEqual(len(result[0].pairs), 2)

    def test_robopoint_reads_split_gzip_without_joined_copy(self):
        annotation = self.raw / "annotations.json"
        conversation = [{"from": "human", "value": "<image>\nWhere?"}, {"from": "gpt", "value": "[(0.1, 0.2)]"}]
        annotation.write_text(json.dumps([{"id": "one", "image": "object_ref/one.png", "conversations": conversation},
                                         {"id": "old", "image": "coco/old.png", "conversations": conversation}]))
        archive = self.archive([("object_ref/one.png", self.image)])
        compressed = gzip.compress(archive.read_bytes())
        parts = [self.raw / f"part_{position}" for position in range(3)]
        for position, path in enumerate(parts):
            path.write_bytes(compressed[len(compressed) * position // 3:len(compressed) * (position + 1) // 3])
        result = list(robopoint_records(annotation, parts, "object_ref"))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].pairs[0][0], "Where?")
        self.assertEqual(result[0].images[0], self.image)

    def test_receipts_require_matching_file_identity_and_allow_only_trailing_partial_line(self):
        path = self.archive([("one.png", self.image), ("one.txt", "caption")])
        job, proofs = self.make_job(path)
        receipt = {"file": job["inputs"][0]["entry"], "sha256": proofs[0]["sha256"], "mtime_ns": proofs[0]["mtime_ns"]}
        receipt_path = self.raw / "verified_files.jsonl"
        receipt_path.write_text(json.dumps(receipt) + '\n{"incomplete":')
        receipts = {str(self.raw): load_receipts(self.raw)}
        self.assertEqual(verified_inputs(job, receipts), proofs)
        receipt_path.write_text('{broken}\n' + json.dumps(receipt) + '\n')
        with self.assertRaises(json.JSONDecodeError):
            load_receipts(self.raw)
        path.write_bytes(b"changed")
        self.assertIsNone(verified_inputs(job, receipts))

    def test_family_catalog_merges_subsets_not_different_juice_sources(self):
        first = self.archive([("one.png", self.image), ("one.txt", "first")], "part1.tar")
        second = self.archive([("two.png", self.image), ("two.txt", "second")], "part2.tar")
        jobs, markers, states = [], {}, {}
        for path in [first, second]:
            job, proofs = self.make_job(path)
            jobs.append(job)
            markers[job["id"]] = convert_job(self.output, job, proofs, "fixture")
            states[job["id"]] = {"state": "complete"}
        plan = {"families": {"pixelprose": {"name": "PixelProse"}}, "jobs": jobs, "existing_members": []}
        publish(self.output, plan, digest(plan), states, markers, "fixture")
        collection = json.loads((self.output / "collection.json").read_text())
        self.assertEqual(list(collection["families"]), ["pixelprose"])
        self.assertEqual(len(collection["families"]["pixelprose"]["members"]), 2)
        self.assertEqual(collection["families"]["pixelprose"]["counts"]["caption_train_pairs"], 2)
        self.assertNotEqual(FAMILIES["BLIP3o-Pretrain-Long-Caption"][0], FAMILIES["BLIP3o-Pretrain-Short-Caption"][0])

    def test_dispatcher_reports_terminal_failure_not_running(self):
        path = self.archive([("one.png", self.image)])
        job, proofs = self.make_job(path)
        receipt = {"file": job["inputs"][0]["entry"], "sha256": proofs[0]["sha256"], "mtime_ns": proofs[0]["mtime_ns"]}
        (self.raw / "verified_files.jsonl").write_text(json.dumps(receipt) + "\n")
        plan = {"root": str(self.output), "families": {"pixelprose": {"name": "PixelProse"}},
                "jobs": [job], "existing_members": []}
        self.assertEqual(run(plan, workers=1), 1)
        self.assertEqual(json.loads((self.output / "conversion_status.json").read_text())["state"], "incomplete")


if __name__ == "__main__":
    unittest.main()
