"""Download and safely extract only JUICE's Cambrian pretraining VQA sources."""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import socket
import tarfile
import tempfile
import threading
import time


REPO_ID = "nyu-visionx/Cambrian-10M"
REVISION = "a087b9234c59bc6c64e7e4a091a6a618cb887132"
ALLOWED_ROOT = Path("/jfs-public/smartauto/users/yaoting.huang-labs")
DEFAULT_ROOT = ALLOWED_ROOT / "Cambrian-10M"
ANNOTATION = "jsons/Cambrian7M.jsonl"
SOURCES = (
    "gqa", "coco", "lnqa", "vizwiz", "oodvqa", "vg", "dvqa", "ocr_vqa",
    "clevr", "tallyqa", "hfdata", "Q-Instruct-DB", "docvqa", "pathvqa",
    "chartqa", "ai2d", "scienceqa",
)
FILENAMES = (ANNOTATION, *(f"{source}.tar.gz" for source in SOURCES))
EXPECTED_BYTES = 162_772_590_534
MARKER = ".juice_extraction_complete.json"


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(message):
    print(f"[{timestamp()}] {message}", flush=True)


def write_json(path, payload):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def validate_root(root):
    root = Path(root).resolve()
    allowed = ALLOWED_ROOT.resolve()
    bucket = Path("/horizon-bucket").resolve()
    if root == allowed or not root.is_relative_to(allowed) or root.is_relative_to(bucket):
        raise ValueError(f"output must be a dataset directory under {ALLOWED_ROOT}, outside bucket")
    return root


def configure_environment(root):
    os.environ["http_proxy"] = "http://10.203.1.115:18000"
    os.environ["https_proxy"] = "http://10.203.1.115:18000"
    os.environ["HF_HOME"] = str(root / ".hf_home")
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
    os.environ["HF_HUB_ETAG_TIMEOUT"] = "60"
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"


def read_manifest():
    from huggingface_hub import HfApi

    info = HfApi(token=False).dataset_info(REPO_ID, revision=REVISION, files_metadata=True, timeout=60)
    if info.sha != REVISION:
        raise ValueError("HF returned a different revision")
    entries = {entry.rfilename: entry for entry in info.siblings}
    result = []
    for filename in FILENAMES:
        entry = entries[filename]
        if not entry.lfs or entry.lfs.size != entry.size:
            raise ValueError(f"missing consistent LFS metadata: {filename}")
        result.append({"filename": filename, "bytes": entry.size, "sha256": entry.lfs.sha256})
    if sum(entry["bytes"] for entry in result) != EXPECTED_BYTES:
        raise ValueError("file sizes differ from the reviewed pinned download plan")
    return result


def verify_file(path, entry):
    if path.stat().st_size != entry["bytes"]:
        raise ValueError(f"size mismatch: {entry['filename']}")
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        while block := source_file.read(8 * 1024 * 1024):
            digest.update(block)
    if digest.hexdigest() != entry["sha256"]:
        raise ValueError(f"SHA256 mismatch: {entry['filename']}; refusing extraction")


def archive_filter(member, destination, source):
    relative = PurePosixPath(member.name)
    if member.name in {".", "./"} and member.isdir():
        return None
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError(f"unsafe archive path: {member.name!r}")
    if relative.parts[0] != source or relative.name == MARKER:
        raise ValueError(f"unexpected archive path for {source}: {member.name!r}")
    if (source == "chartqa" and member.issym() and member.name == "chartqa/train/images"
            and member.linkname == "/mnt/disks/storage/data/finetune_data/chartqa/train/png"):
        log(f"SKIP_UNUSED_SYMLINK {member.name}: {member.linkname}")
        return None
    if not (member.isfile() or member.isdir()):
        raise ValueError(f"links and special files are not accepted: {member.name!r}")
    return tarfile.data_filter(member, destination)


def extract_archive(path, root, entry, progress):
    source = entry["filename"].removesuffix(".tar.gz")
    destination = root / "extracted" / source
    if destination.is_symlink():
        raise ValueError(f"refusing symlink extraction directory: {destination}")
    if destination.exists():
        marker = destination / MARKER
        if not marker.is_file():
            raise ValueError(f"existing directory has no completion marker; refusing overwrite: {destination}")
        result = json.loads(marker.read_text())
        if result.get("revision") != REVISION or result.get("sha256") != entry["sha256"]:
            raise ValueError(f"existing extraction is for a different archive: {destination}")
        return result
    staging_root = root / ".extracting"
    staging_root.mkdir(exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=source + ".", dir=staging_root))
    count = 0
    unpacked_bytes = 0
    last_report = time.monotonic()
    progress(state="extracting", staging=str(staging), extracted_files=0)
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            archive.extract(member, staging, filter=lambda item, folder: archive_filter(item, folder, source))
            if member.isfile():
                count += 1
                unpacked_bytes += member.size
            archive.members.clear()
            if time.monotonic() - last_report >= 30:
                progress(state="extracting", extracted_files=count, extracted_bytes=unpacked_bytes)
                last_report = time.monotonic()
    if not count or not (staging / source).is_dir():
        raise ValueError(f"archive contains no expected image directory: {source}; staging kept at {staging}")
    result = {"revision": REVISION, "sha256": entry["sha256"], "extracted_files": count,
              "extracted_bytes": unpacked_bytes, "completed_at": timestamp(), "path": str(destination)}
    write_json(staging / source / MARKER, result)
    (staging / source).rename(destination)
    staging.rmdir()
    return result


class DownloadStatus:
    def __init__(self, root, manifest, workers, extract_workers):
        self.path = root / "download_status.json"
        self.lock = threading.Lock()
        self.payload = {"status": "running", "pid": os.getpid(), "hostname": socket.gethostname(),
                        "started_at": timestamp(), "repo_id": REPO_ID, "revision": REVISION,
                        "root": str(root), "workers": workers, "extract_workers": extract_workers,
                        "expected_bytes": EXPECTED_BYTES,
                        "files": {entry["filename"]: {**entry, "state": "queued"} for entry in manifest}}
        write_json(self.path, self.payload)

    def update(self, filename, **fields):
        with self.lock:
            self.payload["files"][filename].update(fields, updated_at=timestamp())
            self.payload["updated_at"] = timestamp()
            write_json(self.path, self.payload)

    def finish(self, failed):
        with self.lock:
            self.payload.update(status="failed" if failed else "complete", finished_at=timestamp())
            write_json(self.path, self.payload)


def process_archive(entry, downloaded, root, status):
    filename = entry["filename"]
    progress = lambda **fields: status.update(filename, **fields)
    try:
        result = extract_archive(downloaded, root, entry, progress)
        progress(state="complete", **result, error=None)
        log(f"EXTRACTED {filename}: {result['extracted_files']} files, {result['extracted_bytes'] / 1e9:.2f} GB")
        return True
    except Exception as error:
        progress(state="failed", error=f"{type(error).__name__}: {str(error)[:1000]}")
        log(f"FAILED {filename}: {type(error).__name__}: {str(error)[:300]}")
        return False


def process_file(entry, root, status, extraction_executor):
    from huggingface_hub import hf_hub_download

    filename = entry["filename"]
    progress = lambda **fields: status.update(filename, **fields)
    try:
        for attempt in range(1, 6):
            progress(state="downloading", attempt=attempt)
            log(f"DOWNLOAD {filename} ({entry['bytes'] / 1e9:.2f} GB), attempt {attempt}")
            try:
                downloaded = Path(hf_hub_download(REPO_ID, filename, repo_type="dataset", revision=REVISION,
                                                local_dir=root, token=False, etag_timeout=60))
                break
            except Exception as error:
                if attempt == 5:
                    raise
                progress(state="retry_wait", error=f"{type(error).__name__}: {str(error)[:500]}")
                log(f"RETRY {filename}: {type(error).__name__}")
                time.sleep(min(15 * 2 ** (attempt - 1), 120))
        if downloaded.resolve() != (root / filename).resolve() or downloaded.is_symlink():
            raise ValueError(f"unexpected downloaded file location: {filename}")
        progress(state="verifying", downloaded_bytes=entry["bytes"])
        verify_file(downloaded, entry)
        log(f"SHA256_OK {filename}")
        if filename.endswith(".tar.gz"):
            progress(state="waiting_to_extract")
            return extraction_executor.submit(process_archive, entry, downloaded, root, status)
        progress(state="complete", path=str(downloaded), completed_at=timestamp(), error=None)
        log(f"READY {filename} (original annotation, not split or rewritten)")
        return True
    except Exception as error:
        progress(state="failed", error=f"{type(error).__name__}: {str(error)[:1000]}")
        log(f"FAILED {filename}: {type(error).__name__}: {str(error)[:300]}")
        return False


def retry_extraction(root, source):
    if source not in SOURCES:
        raise ValueError(f"unexpected extraction source: {source!r}")
    filename = f"{source}.tar.gz"
    with (root / f"retry-{source}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another retry already holds the {source} lock")
        manifest = json.loads((root / "download_manifest.json").read_text())
        status = json.loads((root / "download_status.json").read_text())
        for payload in (manifest, status):
            if payload.get("repo_id") != REPO_ID or payload.get("revision") != REVISION:
                raise ValueError("retry requires the pinned dataset manifest and status")
        if status["files"][filename]["state"] != "failed":
            raise ValueError(f"retry only accepts failed archives, not queued or active work: {filename}")
        entry = next(entry for entry in manifest["files"] if entry["filename"] == filename)
        archive_path = root / filename
        if archive_path.is_symlink() or archive_path.resolve() != archive_path:
            raise ValueError(f"unexpected local archive path: {archive_path}")
        report = {"repo_id": REPO_ID, "revision": REVISION, **entry,
                  "pid": os.getpid(), "hostname": socket.gethostname(), "started_at": timestamp(),
                  "original_error": status["files"][filename].get("error")}

        def progress(**fields):
            report.update(fields, updated_at=timestamp())
            write_json(root / f"retry-{source}.json", report)

        try:
            progress(state="verifying")
            log(f"RETRY_EXTRACT {filename}: using local archive; aggregate status is left untouched")
            verify_file(archive_path, entry)
            progress(sha256_verified_at=timestamp())
            log(f"SHA256_OK {filename}")
            result = extract_archive(archive_path, root, entry, progress)
            progress(state="complete", **result, error=None)
            log(f"EXTRACTED {filename}: {result['extracted_files']} files, {result['extracted_bytes']} bytes")
            return 0
        except Exception as error:
            progress(state="failed", error=f"{type(error).__name__}: {str(error)[:1000]}")
            log(f"FAILED {filename}: {type(error).__name__}: {str(error)[:300]}")
            return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--extract-workers", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--retry-extract", choices=SOURCES,
                        help="retry one failed local archive offline, writing a separate retry status")
    args = parser.parse_args(argv)
    root = validate_root(args.root)
    root.mkdir(parents=True, exist_ok=True)
    for directory in [root / "extracted", root / ".extracting", root / ".cache", root / ".hf_home", root / "jsons"]:
        if directory.is_symlink() or not directory.resolve().is_relative_to(root):
            raise ValueError(f"unsafe output directory: {directory}")
        directory.mkdir(exist_ok=True)
    if args.retry_extract:
        return retry_extraction(root, args.retry_extract)
    with (root / "download.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("a downloader already holds the dataset lock")
        configure_environment(root)
        log(f"START pid={os.getpid()}, root={root}, workers={args.workers}, extract_workers={args.extract_workers}")
        free_bytes = shutil.disk_usage(root).free
        if free_bytes < EXPECTED_BYTES * 4:
            raise SystemExit("less than 4x download size free; verify extraction capacity before starting")
        manifest = read_manifest()
        write_json(root / "download_manifest.json", {"repo_id": REPO_ID, "revision": REVISION, "files": manifest})
        status = DownloadStatus(root, manifest, args.workers, args.extract_workers)
        (root / "download.pid").write_text(str(os.getpid()) + "\n")
        log(f"MANIFEST_OK: {len(manifest)} files, {EXPECTED_BYTES / 1e9:.2f} GB; no SFT-only image archives")
        ordered = sorted(manifest, key=lambda entry: (entry["filename"] != ANNOTATION, entry["bytes"]))
        failed = 0
        extraction_futures = []
        with ThreadPoolExecutor(max_workers=args.extract_workers) as extraction_executor:
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = [executor.submit(process_file, entry, root, status, extraction_executor) for entry in ordered]
                for future in as_completed(futures):
                    result = future.result()
                    if isinstance(result, Future):
                        extraction_futures.append(result)
                    else:
                        failed += not result
            failed += sum(not future.result() for future in as_completed(extraction_futures))
        status.finish(failed)
        log(f"FINISHED: {len(manifest) - failed}/{len(manifest)} files complete, {failed} failed")
        return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
