"""Collection inventory totals, I/O limits and provenance. Last modified: 2026-11-18."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts.data.vqa.collection_inventory import audit, canonical_within, index_snapshot, read_index, summarize
from scripts.data.vqa.io_budget import ByteLimiter


class CollectionInventoryTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

        def member(root, kind, split, usage, images, pairs, reused=False):
            return {"kind": kind, "spec": {"adapter": f"lmdb_{kind}", "source": root, "root": root,
                                           "split": split, "usage": usage},
                    "images": images, "pairs": pairs, "reused": reused}

        self.collection = {"format": "canonical_image_text_lmdb_v1", "training_ready": False,
                           "updated_at": "2026-11-01T00:00:00+00:00", "state": "running", "families": {
            "new": {"members": [member("one", "vqa", "train", "not_selected", 4, 10),
                                 member("two", "vqa", "train", "not_selected", 5, 15),
                                 member("three", "caption", "review", "review_only", 2, 4)],
                    "counts": {"vqa_train_pairs": 25, "caption_review_pairs": 4}},
            "old": {"members": [member("four", "vqa", "train", "train", 7, 20, True)],
                    "counts": {"vqa_train_pairs": 20}},
        }}
        self.path = self.root / "collection.json"
        self.path.write_text(json.dumps(self.collection))
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()

    def test_inventory_separates_kind_split_usage_and_reuse(self):
        before = copy.deepcopy(self.collection)
        result = summarize(self.collection)
        self.assertEqual(self.collection, before)
        self.assertIs(result["training_ready"], False)
        self.assertEqual(result["member_count"], 4)
        totals = {(row["kind"], row["split"], row["usage"], row["reused"]): row for row in result["totals"]}
        self.assertEqual(totals[("vqa", "train", "not_selected", False)]["pairs"], 25)
        self.assertEqual(totals[("vqa", "train", "not_selected", False)]["image_groups"], 9)
        self.assertEqual(totals[("vqa", "train", "train", True)]["pairs"], 20)
        self.assertEqual(totals[("caption", "review", "review_only", False)]["pairs"], 4)
        self.assertEqual(result["collection_state"], "running")

    def test_rejects_bad_counts_duplicate_and_invalid_flags(self):
        changed = copy.deepcopy(self.collection)
        changed["families"]["new"]["counts"]["vqa_train_pairs"] = 26
        with self.assertRaisesRegex(ValueError, "family pair counts differ"):
            summarize(changed)
        changed = copy.deepcopy(self.collection)
        changed["families"]["new"]["members"][1]["spec"]["root"] = "one"
        with self.assertRaisesRegex(ValueError, "duplicate collection member"):
            summarize(changed)
        changed = copy.deepcopy(self.collection)
        changed["families"]["old"]["members"][0]["reused"] = "yes"
        with self.assertRaisesRegex(ValueError, "identity, usage or counts"):
            summarize(changed)
        changed = copy.deepcopy(self.collection)
        changed["training_ready"] = True
        with self.assertRaisesRegex(ValueError, "incompatible collection"):
            summarize(changed)
        with self.assertRaisesRegex(ValueError, "member limit"):
            summarize(self.collection, max_members=3)

    def test_audit_hash_and_source_are_read_only(self):
        before = self.path.read_bytes()
        result = audit(self.path, self.sha256, allowed_root=self.root, bytes_per_second=1_000_000_000)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(result["collection"]["sha256"], self.sha256)
        with self.assertRaisesRegex(ValueError, "snapshot SHA-256 differs"):
            audit(self.path, "0" * 64, allowed_root=self.root, bytes_per_second=1_000_000_000)
        command = [sys.executable, "-m", "scripts.data.vqa.collection_inventory", "--help"]
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("--expected-sha256", completed.stdout)

    def test_collection_path_must_be_absolute_canonical_and_within_root(self):
        self.assertEqual(canonical_within(self.path, self.root, exists=True), self.path)
        with self.assertRaisesRegex(ValueError, "absolute"):
            canonical_within(Path("collection.json"), self.root, exists=True)
        link = self.root / "link.json"
        link.symlink_to(self.path)
        with self.assertRaisesRegex(ValueError, "canonical"):
            canonical_within(link, self.root, exists=True)
        with self.assertRaisesRegex(ValueError, "allowed JFS root"):
            canonical_within(self.path, self.root / "other", exists=True)

    def test_index_read_limits_size_and_detects_changes(self):
        limiter = ByteLimiter(1_000_000_000)
        payload, snapshot = read_index(self.path, limiter)
        self.assertEqual(payload, self.path.read_bytes())
        self.assertEqual(snapshot, index_snapshot(self.path))
        self.assertEqual(limiter.bytes_read, len(payload))
        with self.assertRaisesRegex(ValueError, "size"):
            read_index(self.path, limiter, max_bytes=len(payload) - 1)
        with patch("scripts.data.vqa.collection_inventory.index_snapshot",
                   side_effect=[snapshot, (snapshot[0], snapshot[1] + 1)]):
            with self.assertRaisesRegex(ValueError, "changed"):
                read_index(self.path, limiter)

class ByteLimiterTest(unittest.TestCase):
    def test_idle_time_does_not_accumulate_io_credit(self):
        with patch("scripts.data.vqa.io_budget.time.monotonic", side_effect=[0.0, 5.0, 20.0, 20.2]), \
             patch("scripts.data.vqa.io_budget.time.sleep") as sleep:
            limiter = ByteLimiter(100)
            limiter.account(100)
            limiter.account(50)
            limiter.account(25)
        self.assertEqual(limiter.bytes_read, 175)
        delays = [call.args[0] for call in sleep.call_args_list]
        self.assertEqual(len(delays), 3)
        self.assertAlmostEqual(delays[0], 1.0)
        self.assertAlmostEqual(delays[1], 0.5)
        self.assertAlmostEqual(delays[2], 0.55)

    def test_invalid_rate_and_byte_counts_are_rejected(self):
        with self.assertRaises(ValueError):
            ByteLimiter(0)
        limiter = ByteLimiter(100)
        for size in (-1, 0.5, True):
            with self.subTest(size=size), self.assertRaises(ValueError):
                limiter.account(size)
        self.assertEqual(limiter.bytes_read, 0)


if __name__ == "__main__":
    unittest.main()
