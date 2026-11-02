"""Read-only image/text auditing and source-integrity checks."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

from data.image_text_lmdb.audit import audit
from tests.helpers.lmdb_vqa import LMDBVQAFixture


class ImageTextAuditTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "vqa").mkdir()
        self.fixture = LMDBVQAFixture(self.root / "vqa")
        self.collection_path = self.root / "collection.json"
        self.member = {"kind": "vqa", "spec": self.fixture.spec, "images": 12, "pairs": 24}
        self.collection = {"format": "canonical_image_text_lmdb_v1", "state": "running",
                           "updated_at": "fixture", "families": {"fixture": {"members": [self.member]}}}

    def run_audit(self, **options):
        self.collection_path.write_text(json.dumps(self.collection))
        return audit(self.collection_path, self.fixture.tokenizer, {"fixture": True}, **options)

    def test_sample_is_deterministic_and_does_not_change_source(self):
        before = self.fixture.snapshot()
        first = self.run_audit(sample_count=5, seed=7)
        second = self.run_audit(sample_count=5, seed=7)
        group = first["groups"][0]
        self.assertEqual(group["sampled_members"], second["groups"][0]["sampled_members"])
        self.assertEqual(group["requested_groups"], 5)
        self.assertEqual(group["counts"]["single_pairs"], 10)
        self.assertEqual(group["counts"]["single_text_rules_pass"], 10)
        self.assertEqual(before, self.fixture.snapshot())
        self.assertFalse(first["has_errors"])

    def test_multi_image_samples_are_not_counted_as_single(self):
        self.member["spec"]["image_policy"] = "reference_grid"
        for index in range(12):
            uuid = f"fixture:train:{index}"
            cameras = ["reference_000", "reference_001"] if index == 0 else ["image"]
            self.fixture.put("meta", f"{uuid}/camera_names", cameras)
            self.fixture.put("meta", f"{uuid}/source_metadata", {"reference_order": list(range(len(cameras)))})
            if index == 0:
                for camera in cameras:
                    self.fixture.put("image", f"{uuid}/{camera}/0", self.fixture.buffers["red"])
        self.fixture.write_marker()
        result = self.run_audit(sample_count=12)
        counts = result["groups"][0]["counts"]
        self.assertEqual((counts["single_groups"], counts["multi_or_video_groups"]), (11, 1))
        self.assertEqual((counts["single_pairs"], counts["multi_or_video_pairs"]), (22, 2))

    def test_bad_member_counts_fail_closed_without_changing_sources(self):
        self.member["images"] = 13
        before = self.fixture.snapshot()
        result = self.run_audit(sample_count=5)
        group = result["groups"][0]
        self.assertTrue(result["has_errors"])
        self.assertEqual(group["counts"]["groups_not_examined"], 5)
        self.assertIn("counts differ", group["errors"][0]["error"])
        self.assertEqual(before, self.fixture.snapshot())

    def test_bad_record_is_reported_without_discarding_other_groups(self):
        self.fixture.put("index", "0", {"uuid": "bad"})
        self.fixture.write_marker()
        result = self.run_audit(sample_count=12)
        group = result["groups"][0]
        self.assertTrue(result["has_errors"])
        self.assertEqual(group["counts"]["groups_examined"], 11)
        self.assertEqual(group["counts"]["groups_not_examined"], 1)
        self.assertEqual(group["errors"][0]["index"], 0)

    def test_changed_marker_provenance_is_reported(self):
        self.member["marker_sha256"] = "0" * 64
        result = self.run_audit(sample_count=2)
        self.assertTrue(result["has_errors"])
        self.assertIn("provenance", result["groups"][0]["errors"][0]["error"])

    def test_invalid_families_and_sampling_parameters_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown families"):
            self.run_audit(families=["missing"])
        with self.assertRaisesRegex(ValueError, "must be positive"):
            self.run_audit(sample_count=0)
        with self.assertRaisesRegex(ValueError, "mode must be"):
            self.run_audit(mode="unknown")
        with self.assertRaisesRegex(ValueError, "stratify must be"):
            self.run_audit(stratify="unknown")
        with self.assertRaisesRegex(ValueError, "subset is required"):
            self.run_audit(stratify="subset")

    def test_stratified_sampling_is_separate_and_deterministic(self):
        self.member["subset"] = "first"
        (self.root / "second").mkdir()
        other = LMDBVQAFixture(self.root / "second")
        self.collection["families"]["fixture"]["members"].append(
            {"kind": "vqa", "subset": "second", "spec": other.spec, "images": 12, "pairs": 24})
        first = self.run_audit(sample_count=3, seed=7, stratify="subset")
        second = self.run_audit(sample_count=3, seed=7, stratify="subset")
        self.assertEqual([group["subset"] for group in first["groups"]], ["first", "second"])
        self.assertEqual([group["requested_groups"] for group in first["groups"]], [3, 3])
        self.assertEqual([group["sampled_members"] for group in first["groups"]],
                         [group["sampled_members"] for group in second["groups"]])
        self.assertFalse(first["has_errors"])

    def test_base_mode_does_not_apply_mixed_language_filter(self):
        self.fixture.put("labels", "fixture:train:0/question_answer",
                         [(0, [("这是什么?", "red"), ("Number 0?", "two")])])
        self.fixture.write_marker()
        base = self.run_audit(sample_count=12, mode="base")
        mixed = self.run_audit(sample_count=12)
        self.assertEqual(base["parameters"]["vqa_text_mode"], "base")
        self.assertEqual(mixed["parameters"]["vqa_text_mode"], "mixed")
        self.assertEqual(base["groups"][0]["counts"]["single_text_rules_pass"], 24)
        self.assertEqual(mixed["groups"][0]["counts"]["single_text_rules_pass"], 23)
        self.assertEqual(mixed["groups"][0]["counts"]["mixed_question_language_filtered"], 1)

    def test_review_data_is_not_sampled(self):
        review = copy.deepcopy(self.member)
        review["spec"]["split"] = "review"
        review["images"] = 99999
        self.collection["families"]["fixture"]["members"].append(review)
        result = self.run_audit(sample_count=20)
        self.assertEqual(result["groups"][0]["available_groups"], 12)
        self.assertEqual(result["groups"][0]["requested_groups"], 12)

    def test_caption_and_vqa_are_reported_separately(self):
        (self.root / "caption").mkdir()
        caption = LMDBVQAFixture(self.root / "caption")
        caption.spec["adapter"] = "lmdb_caption"
        caption.write_marker(sample_kind="caption")
        self.collection["families"]["fixture"]["members"].append(
            {"kind": "caption", "spec": caption.spec, "images": 12, "pairs": 24})
        result = self.run_audit(sample_count=2)
        self.assertEqual([group["kind"] for group in result["groups"]], ["caption", "vqa"])
        self.assertEqual([group["counts"]["single_text_rules_pass"] for group in result["groups"]], [4, 4])
        self.assertFalse(result["has_errors"])


if __name__ == "__main__":
    unittest.main()
