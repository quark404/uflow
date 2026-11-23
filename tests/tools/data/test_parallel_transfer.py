"""Exercise isolated transfers and receipts. Last modified: 2026-11-23."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.data.vqa import parallel_transfer, transfer
from tests.helpers.vqa_lmdb import ImageTextFixture


class ParallelTransferTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.source = self.root / "source"
        self.source.mkdir()
        self.bucket = self.root / "bucket"
        self.bucket.mkdir()
        for name, value in (("SOURCE_ROOT", self.source), ("BUCKET_ROOT", self.bucket)):
            guard = patch.object(transfer, name, value)
            guard.start()
            self.addCleanup(guard.stop)
        self.old_evidence = self.source / "old"
        self.old_evidence.mkdir()
        jobs = []
        for index, family in enumerate(("pixelprose", "blip3o_long_caption", "cambrian10m")):
            member = ImageTextFixture(self.source).shard(
                family, family, [{"question": "What color?", "answers": ["red"]}],
                colors=(("red", "blue", "green")[index],))
            spec = member["spec"]
            marker = Path(spec["root"]) / "train/COMPLETED.json"
            target = {**spec, "root": str(self.bucket / family / "images_01/vqa/shards/first")}
            jobs.append({"family": family, "name": family, "source_spec": spec, "target_spec": target,
                         "images": 1, "pairs": 1, "marker_sha256": hashlib.sha256(marker.read_bytes()).hexdigest()})
            (self.bucket / family).mkdir()
        (self.bucket / "pixelprose/keep").write_bytes(b"active copy")
        self.plan = {"format": "uflow_lmdb_bucket_transfer_plan_v1", "jobs": jobs,
                     "evidence": str(self.old_evidence), "source_snapshot": {}, "scope": "fixture"}
        self.path = self.old_evidence / "plan.json"
        self.path.write_text(json.dumps(self.plan))
        self.status = {"pid": os.getpid(), "plan_sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
                       "families": {"pixelprose": {"completed_members": 0}}}
        self.status_path = self.old_evidence / "status.json"
        self.status_path.write_text(json.dumps(self.status))
        self.evidence = self.source / "parallel"

    def reserve(self):
        return parallel_transfer.reserve(self.path, self.evidence, ["blip3o_long_caption", "cambrian10m"])

    def test_handoff_preserves_old_plan_status_and_active_family(self):
        original_plan = self.path.read_bytes()
        original_status = self.status_path.read_bytes()
        paths = self.reserve()
        self.assertEqual(set(paths), {"blip3o_long_caption", "cambrian10m"})
        self.assertEqual(self.path.read_bytes(), original_plan)
        self.assertEqual(self.status_path.read_bytes(), original_status)
        self.assertEqual((self.bucket / "pixelprose/keep").read_bytes(), b"active copy")
        for family, path in paths.items():
            plan = json.loads(Path(path).read_text())
            self.assertEqual(len(plan["jobs"]), 1)
            self.assertEqual(plan["jobs"][0]["family"], family)
            target = Path(plan["jobs"][0]["target_spec"]["root"]) / "train"
            self.assertTrue(target.is_dir())
            self.assertFalse(list(target.iterdir()))
            with self.assertRaises(FileExistsError):
                target.mkdir()

    def test_independent_family_uses_reservations_and_publishes_complete_data(self):
        paths = self.reserve()
        for family, path in paths.items():
            state = parallel_transfer.run_family(path)
            self.assertEqual(state["status"], "complete")
            self.assertEqual(state["completed_members"], 1)
            self.assertTrue((self.bucket / family / "TRANSFER_COMPLETED.json").exists())
            result = json.loads((Path(path).parent / "verified.jsonl").read_text())
            target = Path(result["target_spec"]["root"]) / result["target_spec"]["split"]
            for item in result["files"]:
                self.assertEqual(item["sha256"], hashlib.sha256((target / item["file"]).read_bytes()).hexdigest())
            with self.assertRaises(FileExistsError):
                parallel_transfer.run_family(path)

    def test_started_or_nonempty_queued_family_cannot_be_taken_over(self):
        self.status["families"]["cambrian10m"] = {"completed_members": 0}
        self.status_path.write_text(json.dumps(self.status))
        with self.assertRaisesRegex(ValueError, "queued"):
            self.reserve()
        self.status["families"].pop("cambrian10m")
        self.status_path.write_text(json.dumps(self.status))
        (self.bucket / "cambrian10m/existing").write_bytes(b"preserve")
        with self.assertRaisesRegex(FileExistsError, "empty"):
            self.reserve()
        self.assertFalse(self.evidence.exists())

    def test_invalid_bandwidth_is_rejected_before_copying(self):
        path = self.reserve()["cambrian10m"]
        with self.assertRaises(ValueError):
            parallel_transfer.run_family(path, bandwidth_kib=0)
        self.assertFalse((Path(path).parent / "status.json").exists())

    def test_child_plan_changes_are_rejected_before_creating_worker_status(self):
        path = Path(self.reserve()["cambrian10m"])
        plan = json.loads(path.read_text())
        plan["jobs"][0]["images"] = 123
        path.write_text(json.dumps(plan))
        with self.assertRaises(ValueError):
            parallel_transfer.run_family(path)
        self.assertFalse((path.parent / "status.json").exists())

    def test_completed_active_family_does_not_signal_unrelated_pid(self):
        self.reserve()
        (self.bucket / "pixelprose/TRANSFER_COMPLETED.json").write_text(
            json.dumps({"status": "complete", "source_members": 1}))
        with patch.object(parallel_transfer.os, "kill") as stop:
            parallel_transfer.finish_active(self.path, self.evidence)
        stop.assert_not_called()

    def test_active_monitor_cannot_write_outside_owned_evidence(self):
        (self.bucket / "pixelprose/TRANSFER_COMPLETED.json").write_text(
            json.dumps({"status": "complete", "source_members": 1}))
        with self.assertRaises(ValueError):
            parallel_transfer.finish_active(self.path, self.bucket)
        self.assertFalse((self.bucket / "active-owner-status.json").exists())

    def test_incomplete_active_copy_is_not_stopped(self):
        self.reserve()
        original = Path.read_bytes

        def command(path):
            if str(path) == f"/proc/{os.getpid()}/cmdline":
                return b"python\0--plan\0" + str(self.path).encode() + b"\0"
            return original(path)

        with patch.object(Path, "read_bytes", command), patch.object(parallel_transfer.os, "kill") as stop:
            with patch.object(parallel_transfer.time, "sleep", side_effect=RuntimeError("end poll")):
                with self.assertRaisesRegex(RuntimeError, "end poll"):
                    parallel_transfer.finish_active(self.path, self.evidence)
        stop.assert_not_called()


if __name__ == "__main__":
    unittest.main()
