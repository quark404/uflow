"""Offline conversion and bucket-loader round trips. Last modified: 2026-11-23."""

import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from PIL import Image

from juice.dataloader.vqa.adapters.cambrian_vqa import normalized_row
from juice.dataloader.vqa.adapters.lmdb_vqa import checked_source, read_episode
from juice.dataloader.common.lmdb_reader import ImageReader


SPEC = importlib.util.spec_from_file_location(
    "cambrian_conversion", Path(__file__).resolve().parents[3] / "scripts/data/vqa/pretrain/prepare_lmdb.py"
)
conversion = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(conversion)


def row(image="fixture/images/one.png", question="Which color?", answer="red"):
    return {"id": "original", "image": image, "source": "original.json",
            "conversations": [{"from": "human", "value": "<image>\n" + question},
                              {"from": "gpt", "value": answer}]}


class CambrianConversionTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / "raw"
        (self.root / "jsons").mkdir(parents=True)
        self.output = self.base / "derived"
        self.output.mkdir()
        self.probes = self.base / "probes"
        self.probes.write_text("")
        buffer = io.BytesIO()
        Image.new("RGB", (12, 8), "red").save(buffer, "PNG")
        self.payload = buffer.getvalue()

    def fixture(self, rows, source="fixture", members=None):
        annotation = self.root / "jsons/Cambrian7M.jsonl"
        annotation.write_text("".join(json.dumps(record) + "\n" for record in rows))
        archive = self.root / f"{source}.tar.gz"
        with tarfile.open(archive, "w:gz") as packed:
            for name, payload in members if members is not None else [(f"{source}/images/one.png", self.payload)]:
                member = tarfile.TarInfo(name)
                if isinstance(payload, str):
                    member.type = tarfile.SYMTYPE
                    member.linkname = payload
                    packed.addfile(member)
                else:
                    member.size = len(payload)
                    packed.addfile(member, io.BytesIO(payload))
        files = [{"filename": str(path.relative_to(self.root)), "bytes": path.stat().st_size,
                  "sha256": conversion.digest_file(path)} for path in (annotation, archive)]
        conversion.write_json(self.root / "download_manifest.json", {"repo_id": "fixture", "revision": "pinned", "files": files})
        return conversion.prepare(self.root, self.output, self.probes)

    def test_grouping_caption_separation_dedup_and_source_immutability(self):
        long_answer = "This is a real answer explaining why the object has that unusual color in considerable detail."
        prepared = self.fixture([row(), row(), row(question="Why is it red?", answer=long_answer),
                                 row(question="Describe the following image.", answer="A red canvas."),
                                 row(question="Invent an unusual caption", answer="Painting in red")])
        self.assertEqual(prepared["counts"]["duplicate_pairs"], 1)
        original = {str(path): (path.stat().st_size, path.stat().st_mtime_ns) for path in self.root.rglob("*") if path.is_file()}
        captions = conversion.export_captions(self.root, self.output, prepared)
        self.assertEqual(captions["counts"]["caption_pairs"], 1)
        self.assertEqual(captions["counts"]["review_pairs"], 1)
        self.assertFalse(captions["media_materialized"])
        completed = conversion.export_source(self.root, self.output, "fixture", prepared)
        self.assertEqual((completed["images"], completed["questions"]), (1, 2))
        spec = conversion.specification(self.output, "fixture")
        directory, _ = checked_source(spec)
        with ImageReader() as reader:
            entry, pairs, image, _ = read_episode(reader, directory, 0, spec)
            self.assertEqual([pair for _, pair in pairs], [("Which color?", "red"), ("Why is it red?", long_answer)])
            with reader.read(image) as decoded:
                self.assertEqual(decoded.size, (12, 8))
            metadata = reader.get(directory / "meta", entry["uuid"] + "/source_metadata")
            self.assertEqual(metadata["qa_provenance"][0]["occurrences"], 2)
        self.assertEqual(original, {str(path): (path.stat().st_size, path.stat().st_mtime_ns)
                                    for path in self.root.rglob("*") if path.is_file()})
        self.assertEqual(conversion.export_source(self.root, self.output, "fixture", prepared), completed)
        self.assertEqual(conversion.prepare(self.root, self.output, self.probes), prepared)
        self.assertEqual(len(conversion.publish_catalog(self.output)["datasets"]), 1)

    def test_prompt_not_length_controls_caption_classification(self):
        for question in ("Why is the person upset?", "Describe the quality of the image, and the provide a final evaluation",
                         "Describe the girl's hair color and clothing.", "What can be seen in the background of the image?"):
            self.assertEqual(conversion.classify(question), "vqa")
        self.assertEqual(conversion.classify("Write a detailed description of the given image."), "caption")
        self.assertEqual(conversion.classify("Write a detailed description of the given image. With a painterly approach."), "caption")
        self.assertEqual(conversion.classify("Describe the following image. Through the lens of an artist."), "caption")
        self.assertEqual(conversion.classify("Generate text description for the given face image."), "caption")
        self.assertEqual(conversion.classify("Provide a one-sentence caption for the provided image.\nReference OCR token:\nhello"), "caption")
        self.assertEqual(conversion.classify("Does this caption fit?"), "review")

    def test_probe_image_excludes_duplicate_and_other_questions(self):
        heldout = row()
        digest = hashlib.sha1((json.dumps(normalized_row(heldout), ensure_ascii=False) + "\n").encode()).hexdigest()
        self.probes.write_text(digest + "\n")
        prepared = self.fixture([heldout, row(question="Another question?"), row(image="fixture/images/two.png")],
                                members=[("fixture/images/one.png", self.payload), ("fixture/images/two.png", self.payload)])
        self.assertEqual(prepared["heldout_images"], 1)
        completed = conversion.export_source(self.root, self.output, "fixture", prepared)
        self.assertEqual((completed["images"], completed["questions"], completed["excluded_probe_questions"]), (1, 1, 2))

    def test_default_prepare_has_no_probe_dependency(self):
        self.fixture([row()])
        self.probes.unlink()
        destination = self.base / "without-probes"
        destination.mkdir()
        prepared = conversion.prepare(self.root, destination)
        self.assertEqual(prepared["heldout_images"], 0)
        self.assertEqual(prepared["probe_audit"]["expected_hashes"], 0)

    def test_coco_is_review_not_training(self):
        prepared = self.fixture([row(image="coco/train2017/000000000001.jpg")], source="coco",
                                members=[("coco/train2017/000000000001.jpg", self.payload)])
        completed = conversion.export_source(self.root, self.output, "coco", prepared)
        self.assertEqual(completed["split"], "review")
        with self.assertRaisesRegex(ValueError, "non-train"):
            checked_source(conversion.specification(self.output, "coco"))
        self.assertFalse(conversion.publish_catalog(self.output)["datasets"])

    def test_missing_image_never_publishes_and_restarts_partial(self):
        prepared = self.fixture([row(image="fixture/missing.png")])
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "required images missing"):
                conversion.export_source(self.root, self.output, "fixture", prepared)
            self.assertFalse((self.output / "vqa/fixture/train/COMPLETED.json").exists())
        self.assertFalse(conversion.publish_catalog(self.output)["datasets"])

    def test_corrupt_image_fails_closed(self):
        prepared = self.fixture([row()], members=[("fixture/images/one.png", b"not an image")])
        with self.assertRaises(OSError):
            conversion.export_source(self.root, self.output, "fixture", prepared)
        self.assertFalse((self.output / "vqa/fixture/train/COMPLETED.json").exists())

    def test_nonregular_members_are_not_followed(self):
        prepared = self.fixture([row()], members=[("fixture/images/one.png", self.payload),
                                                 ("fixture/unused", "/etc/passwd")])
        completed = conversion.export_source(self.root, self.output, "fixture", prepared)
        self.assertEqual(completed["skipped_nonregular_members"], 1)

    def test_required_symlink_is_missing_not_followed(self):
        prepared = self.fixture([row()], members=[("fixture/images/one.png", "/etc/passwd")])
        with self.assertRaisesRegex(ValueError, "required images missing"):
            conversion.export_source(self.root, self.output, "fixture", prepared)

    def test_unsafe_paths_are_rejected(self):
        for path in ("/etc/passwd", "fixture/../../escape.png", "", "fixture\\escape.png"):
            with self.assertRaises(ValueError):
                conversion.safe_path(path)
        prepared = self.fixture([row()], members=[("../escape", self.payload)])
        with self.assertRaisesRegex(ValueError, "unsafe relative path"):
            conversion.export_source(self.root, self.output, "fixture", prepared)

    def test_pending_archive_captions_are_preserved_not_declared_loadable(self):
        prepared = self.fixture([row(image="unavailable/image.png", question="Describe the following image.")])
        with mock.patch.object(conversion, "digest_file", side_effect=AssertionError("unexpected reread")):
            result = conversion.export_captions(self.root, self.output, prepared)
        self.assertEqual(result["counts"]["caption_archive_not_downloaded"], 1)
        exported = json.loads((self.output / "captions/caption.jsonl").read_text())
        self.assertEqual(exported["media"]["state"], "archive_not_downloaded")
        for filename, entry in result["files"].items():
            payload = (self.output / "captions" / filename).read_bytes()
            self.assertEqual(entry, {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()})
        pending = conversion.export_source(self.root, self.output, "unavailable", prepared)
        self.assertEqual(pending["state"], "awaiting_archive")

    def test_manifest_corruption_and_policy_change_are_rejected(self):
        self.fixture([row()])
        self.probes.write_text("new-policy\n")
        with self.assertRaisesRegex(ValueError, "policy/input changed"):
            conversion.prepare(self.root, self.output, self.probes)

    def test_archive_checksum_mismatch_never_publishes(self):
        prepared = self.fixture([row()])
        manifest_path = self.root / "download_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["files"][1]["sha256"] = "0" * 64
        conversion.write_json(manifest_path, manifest)
        with self.assertRaisesRegex(ValueError, "archive SHA256 mismatch"):
            conversion.export_source(self.root, self.output, "fixture", prepared)
        self.assertFalse((self.output / "vqa/fixture/train/COMPLETED.json").exists())

    def test_annotation_checksum_mismatch_never_publishes(self):
        self.fixture([row()])
        manifest_path = self.root / "download_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["files"][0]["sha256"] = "0" * 64
        conversion.write_json(manifest_path, manifest)
        destination = self.base / "bad-index"
        with self.assertRaisesRegex(ValueError, "annotation SHA256 mismatch"):
            conversion.prepare(self.root, destination, self.probes)
        self.assertFalse((destination / "annotations/COMPLETED.json").exists())

    def test_scratch_is_persisted_then_cleaned(self):
        self.fixture([row()])
        scratch = self.base / "scratch"
        scratch.mkdir()
        destination = self.base / "scratch-output"
        with mock.patch.object(conversion.shutil, "disk_usage", return_value=SimpleNamespace(free=100 << 30)):
            prepared = conversion.prepare(self.root, destination, self.probes, scratch=scratch)
        self.assertEqual(prepared["counts"]["unique_pairs"], 1)
        self.assertTrue((destination / "annotations/pairs.sqlite").is_file())
        self.assertEqual(list(scratch.iterdir()), [])

    def test_cli_uses_and_cleans_readonly_scratch_cache(self):
        self.fixture([row()])
        scratch = self.base / "cli-scratch"
        scratch.mkdir()
        destination = self.base / "cli-output"
        arguments = ["prepare_lmdb", "--root", str(self.root), "--output", str(destination),
                     "--probes", str(self.probes), "--scratch", str(scratch)]
        with mock.patch("sys.argv", arguments), mock.patch.object(
                conversion.shutil, "disk_usage", return_value=SimpleNamespace(free=100 << 30)):
            self.assertEqual(conversion.main(), 0)
        self.assertEqual(list(scratch.iterdir()), [])
        catalog = json.loads((destination / "dataset_info.json").read_text())
        self.assertEqual(list(catalog["datasets"]), ["cambrian_lmdb_fixture_train"])
        status = json.loads((destination / "conversion_status.json").read_text())
        self.assertEqual(status["state"], "complete")


if __name__ == "__main__":
    unittest.main()
