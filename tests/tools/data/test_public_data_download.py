"""Pinned, bounded public downloads never imply new training data."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from scripts.data.vqa.pretrain import download_expansion as download


def git_entry(payload=b"example", **fields):
    return {"source": "fixture", "transport": "git", "revision": "a" * 40,
            "filename": "sample.json", "relative_path": "raw/fixture/sample.json",
            "url": "https://example.invalid/" + "a" * 40 + "/sample.json",
            "bytes": len(payload), "git_blob": hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest(),
            "usage": "annotation_only", "split": "train", **fields}


class PublicDataDownloadTest(unittest.TestCase):
    def test_git_integrity_and_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.json"
            path.write_bytes(b"example")
            entry = git_entry()
            receipt = download.verify_file(path, entry)
            self.assertTrue(download.receipt_matches(path, entry, receipt))
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                download.verify_file(path, entry)

    def test_only_explicit_hf_files_selected(self):
        spec = {"source": "fixture", "revision": "a" * 40,
                "patterns": [{"glob": "InfographicVQA/train-*.parquet", "count": 1,
                              "split": "train", "usage": "train_candidate"}]}
        metadata = {"sha": "a" * 40, "siblings": [
            {"rfilename": name, "size": 12, "blobId": "b" * 40}
            for name in ("InfographicVQA/train-0.parquet", "DocVQA/train-0.parquet",
                         "InfographicVQA/test-0.parquet", "README.md")]}
        files = download.select_hf_files(spec, metadata)
        self.assertEqual([entry["filename"] for entry in files], ["InfographicVQA/train-0.parquet", "README.md"])
        self.assertEqual(files[1]["usage"], "provenance")

    def test_exclusion_and_count_are_enforced(self):
        spec = {"source": "fixture", "revision": "a" * 40, "exclude": ["mscoco_human.txt"],
                "patterns": [{"glob": "*.txt", "count": 1, "usage": "annotation_only", "split": "sft"}]}
        metadata = {"sha": "a" * 40, "siblings": [
            {"rfilename": name, "size": 12, "blobId": "b" * 40}
            for name in ("dalle3.txt", "mscoco_human.txt", "dalle3.tar")]}
        self.assertEqual([item["filename"] for item in download.select_hf_files(spec, metadata)], ["dalle3.txt"])
        spec["patterns"][0]["count"] = 2
        with self.assertRaisesRegex(ValueError, "file count"):
            download.select_hf_files(spec, metadata)

    def test_revision_and_lfs_size_must_match(self):
        spec = {"source": "fixture", "revision": "a" * 40, "patterns": [
            {"glob": "*.tar", "count": 1, "usage": "review_only", "split": "train"}]}
        metadata = {"sha": "b" * 40, "siblings": []}
        with self.assertRaisesRegex(ValueError, "revision"):
            download.select_hf_files(spec, metadata)
        metadata = {"sha": "a" * 40, "siblings": [
            {"rfilename": "file.tar", "size": 2, "lfs": {"size": 3, "sha256": "b" * 64}}]}
        with self.assertRaisesRegex(ValueError, "LFS size"):
            download.select_hf_files(spec, metadata)

    def test_paths_usage_and_pinning_are_validated(self):
        download.validate_entry(git_entry())
        for fields in ({"filename": "../escape"}, {"filename": "/absolute"}, {"usage": "train"},
                       {"revision": "main"}, {"git_blob": "wrong"}, {"url": "http://example.invalid"},
                       {"url": "https://example.invalid/main/sample.json"}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                download.validate_entry(git_entry(**fields))

    def test_component_rejects_traversal(self):
        for value in ("..", "a/b", "/bucket", "", "a b"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                download.component(value)

    def test_identical_new_files_are_referenced_not_copied(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            entry = git_entry()
            other = {**entry, "source": "other", "relative_path": "raw/other/sample.json"}
            pending, reused = download.separate_reused([entry, other], root, {})
            self.assertEqual(pending, [entry])
            self.assertEqual(reused[0]["reused_from"], str(root / entry["relative_path"]))
            self.assertFalse((root / other["relative_path"]).exists())

    def test_existing_content_is_verified_before_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            original = root / "original.json"
            original.write_bytes(b"example")
            entry = git_entry()
            known = {(entry["git_blob"], entry["bytes"]): original}
            pending, reused = download.separate_reused([entry], root, known)
            self.assertFalse(pending)
            self.assertEqual(reused[0]["reused_from"], str(original))
            original.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                download.separate_reused([entry], root, known)

    def test_completed_download_is_not_transferred_again(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            entry = git_entry()
            path = root / entry["relative_path"]
            path.parent.mkdir(parents=True)
            path.write_bytes(b"example")
            receipt = download.verify_file(path, entry)
            progress = mock.Mock()
            with mock.patch.object(download, "transfer") as transfer:
                self.assertTrue(download.process_file(entry, root, {entry["relative_path"]: receipt}, progress))
            transfer.assert_not_called()
            progress.update.assert_called_once_with(entry, "complete")

    def test_bad_content_never_counts_as_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            entry = git_entry()
            path = root / entry["relative_path"]
            path.parent.mkdir(parents=True)
            path.write_bytes(b"corrupt")
            progress = mock.Mock()
            with mock.patch.object(download, "transfer"):
                self.assertFalse(download.process_file(entry, root, {}, progress))
            states = [call.args[1] for call in progress.update.call_args_list]
            self.assertNotIn("complete", states)
            self.assertEqual(states[-1], "failed")

    def test_checked_plan_preserves_reuse_and_eval_boundaries(self):
        plan = json.loads(download.DEFAULT_PLAN.read_text())
        sources = {spec["source"]: spec for spec in plan["downloads"]}
        self.assertNotIn("vqav2", sources)
        self.assertNotIn("cambrian_17_sources", sources)
        self.assertNotIn("datacomp", sources)
        for name in ("ocrbench", "mmbench_en", "realworldqa", "mmstar"):
            self.assertTrue(all(rule["usage"] == "evaluation_only" for rule in sources[name]["patterns"]))
        self.assertEqual(sources["blip3o_60k_descriptions"]["exclude"], ["mscoco_human.txt"])
        self.assertEqual(sources["blip3o_60k_descriptions"]["patterns"][0]["glob"], "*.txt")
        self.assertTrue(all(rule["glob"].startswith("InfographicVQA/") for rule in sources["infovqa"]["patterns"]))
        self.assertEqual(sources["mmstar"]["patterns"][0]["glob"], "mmstar.parquet")


if __name__ == "__main__":
    unittest.main()
