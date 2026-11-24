"""Immutable bucket publishing preserves multi-image records. Last modified: 2026-11-24."""

import hashlib
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from scripts.data.vqa import transfer
from scripts.data.vqa.media_groups import classify, media_group
from juice.dataloader.vqa.adapters.lmdb_vqa import checked_source, read_episode
from juice.dataloader.common.lmdb_reader import ImageReader, unpack
from juice.dataloader.common.lmdb_writer import Writer
from tests.helpers.lmdb_vqa import ImageTextFixture


class TransferTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.source = self.root / "source"
        self.bucket = self.root / "bucket"
        self.source.mkdir()
        self.bucket.mkdir()
        self.evidence = self.source / "evidence"
        self.evidence.mkdir()
        self.patch_source = mock.patch.object(transfer, "SOURCE_ROOT", self.source)
        self.patch_bucket = mock.patch.object(transfer, "BUCKET_ROOT", self.bucket)
        self.patch_source.start()
        self.patch_bucket.start()
        self.addCleanup(self.patch_source.stop)
        self.addCleanup(self.patch_bucket.stop)
        member = ImageTextFixture(self.source).shard(
            "input", "docmatix", [{"question": "What color?", "answers": ["red"]}],
            colors=("red", "blue"))
        spec = member["spec"]
        self.marker = Path(spec["root"]) / "train/COMPLETED.json"
        self.target = dict(spec, root=str(self.bucket / "docmatix/images_02/vqa/shards/first"))
        self.plan = {"format": "uflow_lmdb_bucket_transfer_plan_v1", "scope": "test snapshot",
                     "source_snapshot": {}, "evidence": str(self.evidence),
                     "jobs": [{"family": "docmatix", "name": "bucket_docmatix_first_train",
                               "source_spec": spec, "target_spec": self.target,
                               "marker_sha256": hashlib.sha256(self.marker.read_bytes()).hexdigest(),
                               "images": member["images"], "pairs": member["pairs"], "member": member}]}
        self.path = self.evidence / "plan.json"
        self.write_plan()

    def write_plan(self):
        self.path.write_text(json.dumps(self.plan))

    def test_transfer_preserves_multi_image_policy_and_publishes_last(self):
        result = transfer.transfer(self.path, workers=1)
        self.assertEqual(result["status"], "complete")
        directory, marker = checked_source(self.target, training=False)
        self.assertEqual(marker["usage"], "not_selected")
        self.assertEqual((directory / "COMPLETED.json").read_bytes(), self.marker.read_bytes())
        with ImageReader() as reader:
            self.assertEqual(len(read_episode(reader, directory, 0, self.target)[2].keys), 2)
        collection = json.loads((self.bucket / "docmatix/collection.json").read_text())
        self.assertFalse(collection["training_ready"])
        self.assertEqual(collection["families"]["docmatix"]["members"][0]["spec"], self.target)
        self.assertTrue((self.bucket / "docmatix/TRANSFER_COMPLETED.json").exists())
        self.assertTrue(self.marker.exists())
        with self.assertRaises(FileExistsError):
            transfer.transfer(self.path)

    def test_rejects_semantic_or_path_changes_before_writing(self):
        self.plan["jobs"][0]["target_spec"]["image_policy"] = "single"
        with self.assertRaisesRegex(ValueError, "source semantics"):
            transfer.validate_plan(self.plan)
        self.plan["jobs"][0]["target_spec"] = dict(self.target, root=str(self.bucket / "other"))
        with self.assertRaisesRegex(ValueError, "canonical and inside"):
            transfer.validate_plan(self.plan)

    def test_changed_marker_never_publishes_destination(self):
        self.marker.write_text(self.marker.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "marker changed"):
            transfer.transfer(self.path)
        self.assertFalse((Path(self.target["root"]) / "train/COMPLETED.json").exists())
        self.assertFalse((self.bucket / "docmatix/TRANSFER_COMPLETED.json").exists())

    def test_corrupted_copy_never_publishes_marker(self):
        copy_file = transfer.copy_file

        def corrupt(source, destination, **kwargs):
            checksum = copy_file(source, destination, **kwargs)
            if destination.parent.name == "index":
                payload = destination.read_bytes()
                destination.write_bytes(bytes([payload[0] ^ 1]) + payload[1:])
            return checksum

        with mock.patch.object(transfer, "copy_file", side_effect=corrupt):
            with self.assertRaisesRegex(ValueError, "SHA256 differs"):
                transfer.transfer(self.path)
        self.assertFalse((Path(self.target["root"]) / "train/COMPLETED.json").exists())
        self.assertFalse((self.bucket / "docmatix/TRANSFER_COMPLETED.json").exists())

    def test_legacy_marker_hashes_data_only_during_copy_and_target_readback(self):
        marker = json.loads(self.marker.read_text())
        self.assertTrue(all("sha256" not in item for item in marker["files"].values()))
        with mock.patch.object(transfer, "digest", wraps=transfer.digest) as digest:
            receipt = transfer.copy_one(self.plan["jobs"][0], 65536)
        target = Path(self.target["root"]) / "train"
        self.assertCountEqual([call.args[0] for call in digest.call_args_list if call.args[0].suffix == ".mdb"],
                              [target / relative for relative in marker["files"]])
        self.assertEqual({item["file"]: item["sha256"] for item in receipt["files"]},
                         {relative: hashlib.sha256((target / relative).read_bytes()).hexdigest()
                          for relative in marker["files"]})

    def test_existing_source_digest_is_enforced(self):
        marker = json.loads(self.marker.read_text())
        marker["files"]["index/data.mdb"]["sha256"] = "0" * 64
        self.marker.write_text(json.dumps(marker))
        job = self.plan["jobs"][0]
        job["marker_sha256"] = hashlib.sha256(self.marker.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "source SHA256"):
            transfer.copy_one(job, 65536)
        self.assertFalse((Path(self.target["root"]) / "train/COMPLETED.json").exists())

    def test_rejects_duplicate_destination(self):
        self.plan["jobs"].append(dict(self.plan["jobs"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate source or destination"):
            transfer.validate_plan(self.plan)

    def test_plan_path_checks_can_run_in_parallel(self):
        other = self.source / "other"
        other.mkdir()
        job = self.plan["jobs"][0]
        second = dict(job, source_spec=dict(job["source_spec"], root=str(other)),
                      target_spec=dict(self.target, root=str(self.bucket / "docmatix/second")))
        plan = dict(self.plan, jobs=[job, second])
        barrier = threading.Barrier(2)
        original = transfer.within

        def within(path, root, *, exists):
            if exists:
                barrier.wait(timeout=2)
            return original(path, root, exists=exists)

        with mock.patch.object(transfer, "within", side_effect=within):
            transfer.validate_plan(plan)

    def test_reserved_empty_member_copies_once_without_overwriting(self):
        job = self.plan["jobs"][0]
        directory = Path(self.target["root"]) / "train"
        directory.mkdir(parents=True)
        reservation = self.evidence / "reservation.json"
        reservation.write_text(json.dumps({
            "destination": str(directory), "name": job["name"], "marker_sha256": job["marker_sha256"],
        }))
        result = transfer.copy_one(job, 65536, reservation=reservation)
        self.assertEqual(result["target_spec"], self.target)
        self.assertEqual((directory / "COMPLETED.json").read_bytes(), self.marker.read_bytes())
        before = (directory / "image/data.mdb").read_bytes()
        with self.assertRaises(FileExistsError):
            transfer.copy_one(job, 65536, reservation=reservation)
        self.assertEqual((directory / "image/data.mdb").read_bytes(), before)

    def test_reserved_directory_with_existing_contents_is_rejected(self):
        job = self.plan["jobs"][0]
        directory = Path(self.target["root"]) / "train"
        directory.mkdir(parents=True)
        (directory / "existing").write_bytes(b"preserve")
        reservation = self.evidence / "reservation.json"
        reservation.write_text(json.dumps({
            "destination": str(directory), "name": job["name"], "marker_sha256": job["marker_sha256"],
        }))
        with self.assertRaisesRegex(FileExistsError, "empty"):
            transfer.copy_one(job, 65536, reservation=reservation)
        self.assertEqual((directory / "existing").read_bytes(), b"preserve")
        self.assertFalse((directory / "COMPLETED.json").exists())

    def test_frozen_plan_without_optional_member_can_publish(self):
        self.plan["jobs"][0].pop("member")
        self.write_plan()
        self.assertEqual(transfer.transfer(self.path, workers=1)["status"], "complete")
        collection = json.loads((self.bucket / "docmatix/collection.json").read_text())
        member = collection["families"]["docmatix"]["members"][0]
        self.assertEqual(member["kind"], "vqa")
        self.assertEqual(member["spec"], self.target)

    def test_direct_copy_rejects_wrong_counts_before_creating_destination(self):
        job = {**self.plan["jobs"][0], "images": 999}
        with self.assertRaisesRegex(ValueError, "counts"):
            transfer.copy_one(job, 65536)
        self.assertFalse((Path(self.target["root"]) / "train").exists())

    def test_multi_image_counts_share_one_directory_and_video_is_separate(self):
        self.assertEqual(media_group(1), "images_01")
        for count in (2, 3, 10, 512):
            self.assertEqual(media_group(count), "images_02")
        self.assertEqual(media_group(1, video=True), "video")
        self.assertEqual(media_group(10, video=True), "video")
        self.assertEqual(classify({"image_policy": "chronological_grid"}, {"image_count": 1}),
                         ("video", None))
        with self.assertRaises(ValueError):
            media_group(0)

    def test_mixed_shard_separates_single_and_all_multi_without_changing_text(self):
        fixture = ImageTextFixture(self.source)
        members = [fixture.shard(f"mixed-{index}", "docmatix",
                                  [{"question": f"Question {index}?", "answers": [f"Answer {index}"]}],
                                  colors=colors)
                   for index, colors in enumerate([("red",), ("red", "blue"), ("red", "blue", "green")])]
        merged = self.source / "merged/train"
        writer = Writer(merged)
        try:
            with ImageReader() as reader:
                for index, member in enumerate(members):
                    source = Path(member["spec"]["root"]) / "train"
                    entry = reader.get(source / "index", "0")
                    writer.put("index", str(index), entry)
                    for component in ("meta", "labels", "image"):
                        with reader.environment(source / component).begin() as transaction:
                            for key, value in transaction.cursor():
                                writer.put(component, key.decode(), unpack(value))
            writer.commit()
        finally:
            writer.close()
        marker = json.loads(self.marker.read_text())
        marker.update(images=3, questions=3, files={
            f"{component}/data.mdb": {"bytes": (merged / component / "data.mdb").stat().st_size}
            for component in ("index", "meta", "labels", "image")})
        (merged / "COMPLETED.json").write_text(json.dumps(marker))
        source_spec = dict(members[0]["spec"], root=str(merged.parent))
        self.plan["jobs"][0].update(
            source_spec=source_spec, target_spec=dict(source_spec, root=str(self.bucket / "docmatix/vqa/shards/mixed")),
            images=3, pairs=3, marker_sha256=hashlib.sha256((merged / "COMPLETED.json").read_bytes()).hexdigest(),
            member=dict(members[0], spec=source_spec, images=3, pairs=3))
        self.write_plan()
        self.assertEqual(transfer.transfer(self.path, workers=1)["status"], "complete")
        published = json.loads((self.bucket / "docmatix/dataset_info.json").read_text())["datasets"]
        rows = []
        seen_images = []
        with ImageReader() as reader:
            for spec in published.values():
                directory, completed = checked_source(spec, training=False)
                for index in range(completed["images"]):
                    entry, pairs, image, frames = read_episode(reader, directory, index, spec)
                    rows.extend(pair for position, pair in pairs)
                    seen_images.append(len(image.keys))
                    folder = "images_01" if len(image.keys) == 1 else "images_02"
                    self.assertIn(folder, directory.parts)
        self.assertEqual(sorted(seen_images), [1, 2, 3])
        self.assertEqual(sorted(rows), [(f"Question {index}?", f"Answer {index}") for index in range(3)])
        self.assertFalse((self.bucket / "docmatix/images_03").exists())
