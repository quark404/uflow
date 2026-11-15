"""Resume pinned JUICE caption downloads on JFS without extraction or training."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
from itertools import zip_longest
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import socket
import threading
import time
import zipfile

from scripts.data.vqa.pretrain.download import ALLOWED_ROOT, log, timestamp, validate_root, write_json


DEFAULT_ROOT = ALLOWED_ROOT / "uflow-data" / "juice_pretrain_raw"
HF_SOURCES = (
    ("BLIP3o-Pretrain-Long-Caption", "e4d07091a466d1a1e35a9b0c61caddc78d14a059", 2891, 2875),
    ("BLIP3o-Pretrain-Short-Caption", "e84d184540a6cc4fc3b1ba5528bb45dcc6b3fb0e", 1831, 1815),
    ("BLIP3o-Pretrain-JourneyDB", "734b390be883b2021ae6d6dc1b24e6b97e7253a2", 419, 411),
)
COCO_FILES = (
    ("annotations/annotations_trainval2014.zip", 252_872_794, "0a379cfc70b0e71301e0f377548639bd"),
    ("zips/train2014.zip", 13_510_573_713, "289af3433b84b5b8622626b10146c1bc-1611"),
)


def configure_environment(root):
    os.environ.update(HF_HOME=str(root / ".hf_home"), HF_ENDPOINT="https://huggingface.co",
                      HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_TELEMETRY="1",
                      HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_DOWNLOAD_TIMEOUT="120",
                      HF_HUB_ETAG_TIMEOUT="60", HF_HUB_ENABLE_HF_TRANSFER="0")
    os.environ["TMPDIR"] = str(root / ".tmp")
    (root / ".tmp").mkdir(exist_ok=True)


def destination(root, relative):
    name = PurePosixPath(relative)
    if name.is_absolute() or ".." in name.parts or not name.parts:
        raise ValueError(f"unsafe download path: {relative}")
    path = root / relative
    if path.resolve() != path or path.is_symlink():
        raise ValueError(f"symlink output is not allowed: {relative}")
    return path


def build_manifest():
    from huggingface_hub import HfApi
    import requests

    pools = []
    for source, revision, expected_files, train_files in HF_SOURCES:
        info = HfApi(endpoint="https://huggingface.co", token=False).dataset_info(
            "BLIP3o/" + source, revision=revision, files_metadata=True, timeout=60)
        entries = sorted((entry for entry in info.siblings if entry.rfilename.endswith(".tar")),
                         key=lambda entry: entry.rfilename)
        if info.sha != revision or len(entries) != expected_files:
            raise ValueError(f"unexpected pinned revision or shard count: {source}")
        pool = []
        for index, entry in enumerate(entries):
            if not entry.lfs or entry.size != entry.lfs.size:
                raise ValueError(f"missing LFS checksum: {source}/{entry.rfilename}")
            pool.append({"source": source, "filename": entry.rfilename,
                         "relative_path": f"{source}/{entry.rfilename}", "revision": revision,
                         "bytes": entry.size, "sha256": entry.lfs.sha256,
                         "split": "train" if index < train_files else "held_out", "transport": "hf"})
        pools.append(pool)
    coco = []
    for remote, size, etag in COCO_FILES:
        url = "https://s3.amazonaws.com/images.cocodataset.org/" + remote
        with requests.head(url, timeout=(30, 60)) as response:
            response.raise_for_status()
            if int(response.headers["Content-Length"]) != size or response.headers["ETag"].strip('"') != etag:
                raise ValueError(f"COCO object differs from pinned download: {remote}")
        filename = PurePosixPath(remote).name
        coco.append({"source": "coco2014", "filename": filename, "relative_path": f"coco2014/{filename}",
                     "bytes": size, "etag": etag, "url": url, "transport": "https",
                     "split": "annotations_train_and_val" if remote.startswith("annotations/") else "train"})
    return [entry for group in zip_longest(coco, *pools) for entry in group if entry is not None]


def verified_receipts(root):
    path = root / "verified_files.jsonl"
    if not path.exists():
        return {}
    receipts = {}
    for line in path.read_text().splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        receipts[entry["file"]["relative_path"]] = entry
    return receipts


def receipt_matches(path, entry, receipt):
    if not receipt or receipt.get("file") != entry or not path.is_file():
        return False
    stat = path.stat()
    return stat.st_size == entry["bytes"] and stat.st_mtime_ns == receipt.get("mtime_ns")


def download_http(entry, path):
    import requests

    if path.exists():
        return
    partial = path.with_name(path.name + ".incomplete")
    destination(path.parent, partial.name)
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > entry["bytes"]:
        raise ValueError("partial file exceeds expected object size")
    if offset == entry["bytes"]:
        partial.replace(path)
        return
    headers = {"If-Match": '"' + entry["etag"] + '"', "Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with requests.get(entry["url"], headers=headers, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        if response.headers.get("ETag", "").strip('"') != entry["etag"]:
            raise ValueError("COCO ETag changed during download")
        if offset and response.status_code == 206:
            if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                raise ValueError("server returned a different resume range")
        elif response.status_code == 200:
            offset = 0
        else:
            raise ValueError("unexpected HTTP resume response")
        with partial.open("ab" if offset else "wb") as output:
            for block in response.iter_content(chunk_size=8 * 1024 * 1024):
                output.write(block)
    if partial.stat().st_size != entry["bytes"]:
        raise ValueError("incomplete HTTP object; retained for resume")
    partial.replace(path)


def verify_download(path, entry):
    if path.stat().st_size != entry["bytes"]:
        raise ValueError("download size mismatch")
    digest, md5_digest = hashlib.sha256(), hashlib.md5()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
            if entry["transport"] == "https":
                md5_digest.update(block)
    sha256 = digest.hexdigest()
    if entry["transport"] == "hf":
        if sha256 != entry["sha256"]:
            raise ValueError("LFS SHA256 mismatch; file retained, not marked complete")
    else:
        if "-" not in entry["etag"] and md5_digest.hexdigest() != entry["etag"]:
            raise ValueError("COCO MD5 mismatch")
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError("COCO ZIP CRC mismatch")
    return {"file": entry, "sha256": sha256, "mtime_ns": path.stat().st_mtime_ns,
            "verified_at": timestamp()}


class Progress:
    def __init__(self, root, entries, workers):
        self.root, self.lock = root, threading.Lock()
        self.entries = {entry["relative_path"]: entry for entry in entries}
        self.last_write = 0.0
        self.payload = {"status": "running", "started_at": timestamp(), "pid": os.getpid(),
                        "hostname": socket.gethostname(), "workers": workers,
                        "expected_bytes": sum(entry["bytes"] for entry in entries),
                        "sources": {}, "active": {}, "failed": {}}
        for entry in entries:
            source = self.payload["sources"].setdefault(entry["source"],
                {"files": 0, "bytes": 0, "verified_files": 0, "verified_bytes": 0})
            source["files"] += 1
            source["bytes"] += entry["bytes"]
        self.write(force=True)

    def write(self, force=False):
        if force or time.monotonic() - self.last_write >= 10:
            self.payload["updated_at"] = timestamp()
            write_json(self.root / "download_status.json", self.payload)
            self.last_write = time.monotonic()

    def heartbeat(self, stopped):
        while not stopped.wait(15):
            with self.lock:
                for relative, state in self.payload["active"].items():
                    path = destination(self.root, relative)
                    if path.is_file():
                        state["local_bytes"] = path.stat().st_size
                    else:
                        partials = [path.with_name(path.name + ".incomplete")]
                        if checksum := self.entries[relative].get("sha256"):
                            partials.extend((path.parent / ".cache/huggingface/download").glob(f"*.{checksum}.incomplete"))
                        state["local_bytes"] = sum(partial.stat().st_size for partial in partials if partial.is_file())
                self.write(force=True)

    def update(self, entry, state, **fields):
        with self.lock:
            relative = entry["relative_path"]
            if state == "complete":
                self.payload["active"].pop(relative, None)
                source = self.payload["sources"][entry["source"]]
                source["verified_files"] += 1
                source["verified_bytes"] += entry["bytes"]
                if receipt := fields.get("receipt"):
                    with (self.root / "verified_files.jsonl").open("a") as output:
                        output.write(json.dumps(receipt) + "\n")
            elif state == "failed":
                self.payload["active"].pop(relative, None)
                self.payload["failed"][relative] = fields
            else:
                self.payload["active"][relative] = {"state": state, **fields}
            self.write(force=state == "failed")


def process_file(entry, root, receipts, progress):
    from huggingface_hub import hf_hub_download

    path = destination(root, entry["relative_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if receipt_matches(path, entry, receipts.get(entry["relative_path"])):
            progress.update(entry, "complete")
            return True
        for attempt in range(1, 9):
            progress.update(entry, "downloading", attempt=attempt)
            try:
                if entry["transport"] == "hf":
                    downloaded = hf_hub_download("BLIP3o/" + entry["source"], entry["filename"],
                        repo_type="dataset", revision=entry["revision"], local_dir=root / entry["source"],
                        token=False, endpoint="https://huggingface.co", etag_timeout=60)
                    if Path(downloaded).resolve() != path or path.is_symlink():
                        raise ValueError("unexpected HF output location")
                else:
                    download_http(entry, path)
                break
            except Exception as error:
                if attempt == 8:
                    raise
                progress.update(entry, "retry_wait", attempt=attempt, error=type(error).__name__)
                log(f"RETRY {entry['relative_path']}: {type(error).__name__}")
                time.sleep(min(15 * 2 ** (attempt - 1), 300))
        progress.update(entry, "verifying")
        receipt = verify_download(path, entry)
        progress.update(entry, "complete", receipt=receipt)
        log(f"VERIFIED {entry['relative_path']} ({entry['bytes']} bytes)")
        return True
    except Exception as error:
        progress.update(entry, "failed", error=type(error).__name__, detail=str(error)[:200])
        log(f"FAILED {entry['relative_path']}: {type(error).__name__}")
        return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 16:
        parser.error("--workers must be between 1 and 16")
    root = validate_root(args.root)
    root.mkdir(parents=True, exist_ok=True)
    configure_environment(root)
    with (root / "download.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("another pretraining download already holds this root lock")
        log("MANIFEST checking pinned BLIP3o revisions and official COCO objects")
        entries = build_manifest()
        log(f"MANIFEST_READY {len(entries)} pinned files; checking prior verification receipts")
        receipts = verified_receipts(root)
        remaining = sum(entry["bytes"] for entry in entries
                        if not (receipts.get(entry["relative_path"])
                                and receipt_matches(destination(root, entry["relative_path"]), entry,
                                                    receipts[entry["relative_path"]])))
        if shutil.disk_usage(root).free < remaining + 100 * 1024 ** 3:
            raise SystemExit("insufficient filesystem free space; user quota must also be checked separately")
        write_json(root / "download_manifest.json", {"created_at": timestamp(), "files": entries})
        (root / "download.pid").write_text(str(os.getpid()) + "\n")
        progress = Progress(root, entries, args.workers)
        log(f"START {len(entries)} files, {progress.payload['expected_bytes']} bytes, {args.workers} workers")
        stopped = threading.Event()
        heartbeat = threading.Thread(target=progress.heartbeat, args=(stopped,), daemon=True)
        heartbeat.start()
        try:
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                results = list(executor.map(lambda entry: process_file(entry, root, receipts, progress), entries))
            progress.payload["status"] = "complete" if all(results) else "failed"
        except BaseException:
            progress.payload["status"] = "interrupted"
            raise
        finally:
            stopped.set()
            heartbeat.join()
            progress.payload["finished_at"] = timestamp()
            progress.write(force=True)
        log(f"FINISHED {progress.payload['status']}; no extraction or training was started")
        return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
