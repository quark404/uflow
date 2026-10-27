"""Offline tests for the VQA download allowlist and extraction safety."""

import hashlib
from concurrent.futures import Future
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock


SPEC = importlib.util.spec_from_file_location(
    "vqa_download", Path(__file__).resolve().parents[1] / "data/juice_pretrain_vqa/download.py"
)
download = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(download)


class VQADownloadTest(unittest.TestCase):
    def test_allowlist(self):
        self.assertEqual(len(download.SOURCES), 17)
        self.assertEqual(len(set(download.FILENAMES)), 18)
        self.assertIn("jsons/Cambrian7M.jsonl", download.FILENAMES)
        self.assertNotIn("allava.tar.gz", download.FILENAMES)
        self.assertNotIn("jsons/Cambrian10M.jsonl", download.FILENAMES)

    def test_root_guard(self):
        with tempfile.TemporaryDirectory() as temporary:
            allowed = Path(temporary)
            with mock.patch.object(download, "ALLOWED_ROOT", allowed):
                self.assertEqual(download.validate_root(allowed / "Cambrian-10M"), allowed / "Cambrian-10M")
                for path in [allowed, allowed / ".." / "outside", "/horizon-bucket/robot_lab2/test"]:
                    with self.subTest(path=path), self.assertRaises(ValueError):
                        download.validate_root(path)
                (allowed / "escape").symlink_to("/horizon-bucket")
                with self.assertRaises(ValueError):
                    download.validate_root(allowed / "escape" / "test")

    def test_reject_unsafe_archive_members(self):
        with tempfile.TemporaryDirectory() as temporary:
            for name in ["../escape.jpg", "/absolute.jpg", "scienceqa/../escape", "other/image.jpg",
                         "scienceqa/" + download.MARKER]:
                with self.subTest(name=name), self.assertRaises(ValueError):
                    download.archive_filter(tarfile.TarInfo(name), temporary, "scienceqa")
            for kind in [tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.FIFOTYPE, tarfile.CHRTYPE]:
                member = tarfile.TarInfo("scienceqa/link")
                member.type = kind
                member.linkname = "../../escape"
                with self.subTest(kind=kind), self.assertRaises(ValueError):
                    download.archive_filter(member, temporary, "scienceqa")

    def test_hash_verification(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "data.jsonl"
            payload = b'{"image": "scienceqa/image.png"}\n'
            path.write_bytes(payload)
            entry = {"filename": path.name, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
            download.verify_file(path, entry)
            with self.assertRaises(ValueError):
                download.verify_file(path, {**entry, "bytes": len(payload) + 1})
            with self.assertRaises(ValueError):
                download.verify_file(path, {**entry, "sha256": "0" * 64})

    def test_extract_and_restart(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "extracted").mkdir()
            archive_path = root / "scienceqa.tar.gz"
            with tarfile.open(archive_path, "w:gz") as archive:
                for filename in ["scienceqa/image.png", "scienceqa/nested/other.jpg"]:
                    member = tarfile.TarInfo(filename)
                    member.size = 5
                    archive.addfile(member, io.BytesIO(b"image"))
            entry = {"filename": archive_path.name, "sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest()}
            progress = mock.Mock()
            result = download.extract_archive(archive_path, root, entry, progress)
            self.assertEqual(result["extracted_files"], 2)
            self.assertEqual(result["extracted_bytes"], 10)
            self.assertEqual((root / "extracted/scienceqa/nested/other.jpg").read_bytes(), b"image")
            self.assertEqual(download.extract_archive(archive_path, root, entry, progress), result)
            self.assertEqual(list((root / ".extracting").iterdir()), [])
            with self.assertRaises(ValueError):
                download.extract_archive(archive_path, root, {**entry, "sha256": "0" * 64}, progress)

    def test_refuse_existing_unmarked_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "extracted/scienceqa").mkdir(parents=True)
            with self.assertRaises(ValueError):
                download.extract_archive(root / "unused.tar.gz", root,
                                         {"filename": "scienceqa.tar.gz", "sha256": "0" * 64}, mock.Mock())

    def test_malicious_archive_does_not_escape(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "extracted").mkdir()
            archive_path = root / "scienceqa.tar.gz"
            with tarfile.open(archive_path, "w:gz") as archive:
                member = tarfile.TarInfo("../../escape.txt")
                member.size = 5
                archive.addfile(member, io.BytesIO(b"image"))
            with self.assertRaises(ValueError):
                download.extract_archive(archive_path, root,
                                         {"filename": archive_path.name, "sha256": "0" * 64}, mock.Mock())
            self.assertFalse((root / "escape.txt").exists())
            self.assertFalse((root / "extracted/scienceqa").exists())

    def test_status_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            entry = {"filename": "scienceqa.tar.gz", "bytes": 100, "sha256": "test"}
            status = download.DownloadStatus(root, [entry], 4, 2)
            status.update(entry["filename"], state="extracting", extracted_files=3)
            status.finish(0)
            payload = json.loads((root / "download_status.json").read_text())
            self.assertEqual(payload["status"], "complete")
            self.assertEqual(payload["files"][entry["filename"]]["extracted_files"], 3)

    def test_download_does_not_wait_for_extraction(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "scienceqa.tar.gz"
            archive.write_bytes(b"test")
            entry = {"filename": archive.name, "bytes": 4, "sha256": hashlib.sha256(b"test").hexdigest()}
            status = download.DownloadStatus(root, [entry], 4, 2)
            pending_extraction = Future()
            executor = mock.Mock()
            executor.submit.return_value = pending_extraction
            hub = SimpleNamespace(hf_hub_download=mock.Mock(return_value=str(archive)))
            with mock.patch.dict("sys.modules", {"huggingface_hub": hub}):
                result = download.process_file(entry, root, status, executor)
            self.assertIs(result, pending_extraction)
            self.assertFalse(result.done())
            executor.submit.assert_called_once_with(download.process_archive, entry, archive, root, status)
            self.assertEqual(status.payload["files"][archive.name]["state"], "waiting_to_extract")


if __name__ == "__main__":
    unittest.main()
