"""Offline checks for pinned caption downloads and resumable JFS outputs."""

import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import zipfile

from scripts.data.vqa.pretrain import download_pretrain as download


class PretrainDownloadTest(unittest.TestCase):
    def test_pretrain_only_allowlist(self):
        self.assertEqual(len(download.HF_SOURCES), 3)
        self.assertEqual(sum(source[2] for source in download.HF_SOURCES), 5141)
        self.assertEqual(sum(source[3] for source in download.HF_SOURCES), 5101)
        self.assertEqual([entry[0] for entry in download.COCO_FILES],
                         ["annotations/annotations_trainval2014.zip", "zips/train2014.zip"])

    def test_destination_rejects_escape_and_symlink(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            for name in ("../escape", "/absolute"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    download.destination(root, name)
            (root / "alias").symlink_to(root / "other")
            with self.assertRaises(ValueError):
                download.destination(root, "alias/shard.tar")

    def test_manifest_keeps_held_out_shards_separate(self):
        entries = [SimpleNamespace(rfilename=f"{index}.tar", size=5,
                                   lfs=SimpleNamespace(size=5, sha256="abc")) for index in (2, 0, 1)]
        info = SimpleNamespace(sha="revision", siblings=entries)
        with mock.patch.object(download, "HF_SOURCES", (("tiny", "revision", 3, 2),)), \
             mock.patch.object(download, "COCO_FILES", ()), \
             mock.patch("huggingface_hub.HfApi") as api:
            api.return_value.dataset_info.return_value = info
            manifest = download.build_manifest()
        self.assertEqual([entry["filename"] for entry in manifest], ["0.tar", "1.tar", "2.tar"])
        self.assertEqual([entry["split"] for entry in manifest], ["train", "train", "held_out"])

    def test_verification_and_resume_receipt(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "sample.tar"
            path.write_bytes(b"shard")
            entry = {"relative_path": "sample.tar", "bytes": 5, "transport": "hf",
                     "sha256": hashlib.sha256(b"shard").hexdigest()}
            receipt = download.verify_download(path, entry)
            self.assertTrue(download.receipt_matches(path, entry, receipt))
            self.assertFalse(download.receipt_matches(path, {**entry, "revision": "different"}, receipt))
            path.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                download.verify_download(path, entry)

    def test_coco_zip_crc_and_md5(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "annotations.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("annotations/captions_train2014.json", "{}")
            entry = {"transport": "https", "bytes": path.stat().st_size,
                     "etag": hashlib.md5(path.read_bytes()).hexdigest()}
            self.assertEqual(download.verify_download(path, entry)["sha256"],
                             hashlib.sha256(path.read_bytes()).hexdigest())
            with self.assertRaisesRegex(ValueError, "MD5 mismatch"):
                download.verify_download(path, {**entry, "etag": "bad"})

    def test_http_resume_does_not_duplicate_prefix(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary).resolve() / "sample.zip"
            partial = path.with_name(path.name + ".incomplete")
            partial.write_bytes(b"first")
            response = mock.MagicMock(status_code=206, headers={"ETag": '"etag"', "Content-Range": "bytes 5-8/9"})
            response.__enter__.return_value = response
            response.iter_content.return_value = [b"last"]
            entry = {"bytes": 9, "etag": "etag", "url": "https://example.invalid/object"}
            with mock.patch("requests.get", return_value=response) as request:
                download.download_http(entry, path)
            self.assertEqual(path.read_bytes(), b"firstlast")
            self.assertEqual(request.call_args.kwargs["headers"]["Range"], "bytes=5-")
            self.assertFalse(partial.exists())

    def test_http_ignored_range_restarts_partial_safely(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary).resolve() / "sample.zip"
            path.with_name(path.name + ".incomplete").write_bytes(b"old")
            response = mock.MagicMock(status_code=200, headers={"ETag": '"etag"'})
            response.__enter__.return_value = response
            response.iter_content.return_value = [b"newdata"]
            with mock.patch("requests.get", return_value=response):
                download.download_http({"bytes": 7, "etag": "etag", "url": "https://example.invalid/object"}, path)
            self.assertEqual(path.read_bytes(), b"newdata")

    def test_progress_only_marks_verified_files_complete(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            entry = {"source": "tiny", "relative_path": "sample.tar", "bytes": 5}
            progress = download.Progress(root, [entry], 1)
            progress.update(entry, "downloading", attempt=1)
            self.assertEqual(progress.payload["sources"]["tiny"]["verified_files"], 0)
            receipt = {"file": entry, "sha256": "hash", "mtime_ns": 1}
            progress.update(entry, "complete", receipt=receipt)
            progress.write(force=True)
            self.assertEqual(json.loads((root / "download_status.json").read_text())["sources"]["tiny"]["verified_bytes"], 5)
            self.assertEqual(download.verified_receipts(root)["sample.tar"], receipt)

    def test_heartbeat_handles_hashed_hf_partial_names(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            cache = root / "source/.cache/huggingface/download"
            cache.mkdir(parents=True)
            (cache / "encoded-name.checksum.incomplete").write_bytes(b"partial")
            entry = {"source": "source", "relative_path": "source/sample.tar", "bytes": 20,
                     "sha256": "checksum"}
            progress = download.Progress(root, [entry], 1)
            progress.update(entry, "downloading")
            stopped = mock.Mock()
            stopped.wait.side_effect = [False, True]
            progress.heartbeat(stopped)
            self.assertEqual(progress.payload["active"][entry["relative_path"]]["local_bytes"], 7)


if __name__ == "__main__":
    unittest.main()
