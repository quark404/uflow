"""Download an explicit public-data plan to JFS without changing training sources."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import fnmatch
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import threading
import time

import requests

from scripts.data.vqa.pretrain.download import log, timestamp, validate_root, write_json
from scripts.data.vqa.pretrain.download_pretrain import (
    Progress, configure_environment, destination, download_http, receipt_matches,
    verified_receipts, verify_download,
)
from juice.dataloader.vqa.catalog import load_inventory


DEFAULT_PLAN = Path("data/vqa/downloads/sources.json")
USAGES = {"train_candidate", "review_only", "annotation_only", "evaluation_only", "provenance"}


def component(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(f"unsafe source/version component: {value!r}")
    return value


def select_hf_files(spec, metadata):
    if metadata.get("sha") != spec["revision"]:
        raise ValueError(f"{spec['source']}: upstream revision differs")
    selected = {}
    files = metadata["siblings"]
    for rule in spec["patterns"]:
        matches = [item for item in files if fnmatch.fnmatchcase(item["rfilename"], rule["glob"])
                   and not any(fnmatch.fnmatchcase(item["rfilename"], pattern)
                               for pattern in spec.get("exclude", []))]
        if len(matches) != rule["count"] or not matches:
            raise ValueError(f"{spec['source']}: unexpected file count for {rule['glob']}")
        for item in matches:
            if item["rfilename"] in selected:
                raise ValueError("overlapping download patterns")
            selected[item["rfilename"]] = (item, rule)
    for item in files:
        if item["rfilename"] == "README.md":
            selected.setdefault(item["rfilename"], (item, {"usage": "provenance", "split": "metadata"}))
    result = []
    for name, (item, rule) in sorted(selected.items()):
        entry = {"filename": name, "bytes": item["size"], "usage": rule["usage"], "split": rule["split"]}
        if lfs := item.get("lfs"):
            if lfs["size"] != item["size"]:
                raise ValueError("inconsistent LFS size")
            entry["sha256"] = lfs["sha256"]
        else:
            entry["git_blob"] = item["blobId"]
        result.append(entry)
    return result


def validate_entry(entry):
    name = PurePosixPath(entry["filename"])
    if name.is_absolute() or ".." in name.parts or not name.parts or str(name) != entry["filename"]:
        raise ValueError("unsafe relative filename")
    if entry["usage"] not in USAGES or not isinstance(entry["bytes"], int) or entry["bytes"] <= 0:
        raise ValueError("invalid usage or file size")
    if entry["transport"] in {"hf", "git"}:
        if not re.fullmatch(r"[a-f0-9]{40}", entry["revision"]):
            raise ValueError("pin a full commit, not a floating branch")
        checksum, width = (entry.get("sha256"), 64) if entry.get("sha256") else (entry.get("git_blob"), 40)
        if not isinstance(checksum, str) or not re.fullmatch(rf"[a-f0-9]{{{width}}}", checksum):
            raise ValueError("missing or invalid upstream checksum")
    if entry["transport"] in {"git", "https"} and not entry.get("url", "").startswith("https://"):
        raise ValueError("downloads require HTTPS")
    if entry["transport"] == "git" and f"/{entry['revision']}/" not in entry["url"]:
        raise ValueError("Git URL must include its pinned commit")
    if entry["transport"] == "https" and not entry.get("etag"):
        raise ValueError("HTTPS archive requires a pinned ETag")


def build_entries(plan, root):
    sources, entries = set(), []
    for spec in plan["downloads"]:
        source = component(spec["source"])
        if source in sources:
            raise ValueError("duplicate source")
        sources.add(source)
        revision = component(spec["revision"])
        transport = spec["transport"]
        if transport == "hf":
            url = f"https://huggingface.co/api/datasets/{spec['repo_id']}/revision/{revision}"
            response = requests.get(url, params={"blobs": "true"}, timeout=(30, 120))
            response.raise_for_status()
            metadata = response.json()
            write_json(root / "upstream" / f"{source}_{revision}.json", metadata)
            files = select_hf_files(spec, metadata)
        elif transport in {"git", "https"}:
            files = spec["files"]
        else:
            raise ValueError("unknown transport")
        for item in files:
            entry = {**item, "source": source, "transport": transport, "revision": revision,
                     "local_dir": f"raw/{source}/{revision}"}
            entry["relative_path"] = f"{entry['local_dir']}/{entry['filename']}"
            if transport == "hf":
                entry["repo_id"] = spec["repo_id"]
            validate_entry(entry)
            destination(root, entry["relative_path"])
            entries.append(entry)
    paths = [entry["relative_path"] for entry in entries]
    if len(paths) != len(set(paths)):
        raise ValueError("duplicate destination")
    return entries


def known_archives(inventory_path):
    inventory = load_inventory(inventory_path)
    manifests = [(Path(item["root"]), Path(item["manifest"]))
                 for item in inventory.get("raw_collections", {}).values() if item.get("manifest")]
    manifests.extend((Path(item["raw_root"]), Path(item["raw_root"]) / "download_manifest.json")
                     for item in inventory.get("derived_collections", {}).values() if item.get("raw_root"))
    known = {}
    for root, manifest in manifests:
        if not manifest.is_file():
            continue
        for entry in json.loads(manifest.read_text()).get("files", []):
            if not entry.get("sha256"):
                continue
            path = root / entry.get("relative_path", entry.get("filename", ""))
            known.setdefault((entry["sha256"], entry["bytes"]), path)
    return known


def separate_reused(entries, root, known):
    pending, reused, selected = [], [], {}
    for entry in entries:
        key = (entry.get("sha256") or entry.get("git_blob"), entry["bytes"])
        original = known.get(key)
        target = destination(root, entry["relative_path"])
        if original is not None and original.resolve() != target and original.is_file():
            verify_file(original, entry)
            reused.append({**entry, "reused_from": str(original.resolve())})
        elif key[0] and key in selected:
            reused.append({**entry, "reused_from": str(selected[key])})
        else:
            pending.append(entry)
            if key[0]:
                selected[key] = target
    return pending, reused


def verify_file(path, entry):
    if path.stat().st_size != entry["bytes"]:
        raise ValueError("download size mismatch")
    if not entry.get("git_blob"):
        return verify_download(path, entry)
    digest = hashlib.sha256()
    blob = hashlib.sha1(f"blob {entry['bytes']}\0".encode())
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 ** 2):
            digest.update(block)
            blob.update(block)
    if blob.hexdigest() != entry["git_blob"]:
        raise ValueError("Git blob checksum mismatch")
    return {"file": entry, "sha256": digest.hexdigest(), "mtime_ns": path.stat().st_mtime_ns,
            "verified_at": timestamp()}


def transfer(entry, root, path):
    if entry["transport"] == "hf":
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(entry["repo_id"], entry["filename"], repo_type="dataset",
            revision=entry["revision"], local_dir=destination(root, entry["local_dir"]),
            token=False, endpoint="https://huggingface.co", etag_timeout=60)
        if Path(downloaded).resolve() != path or path.is_symlink():
            raise ValueError("unexpected HF output location")
    elif entry["transport"] == "https":
        download_http(entry, path)
    elif not path.exists():
        partial = destination(root, entry["relative_path"] + ".incomplete")
        with requests.get(entry["url"], stream=True, timeout=(30, 120)) as response:
            response.raise_for_status()
            with partial.open("wb") as handle:
                size = 0
                for block in response.iter_content(chunk_size=1024 ** 2):
                    size += len(block)
                    if size > entry["bytes"]:
                        raise ValueError("response exceeds pinned size")
                    handle.write(block)
        verify_file(partial, entry)
        partial.replace(path)


def process_file(entry, root, receipts, progress):
    path = destination(root, entry["relative_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if receipt_matches(path, entry, receipts.get(entry["relative_path"])):
            progress.update(entry, "complete")
            return True
        for attempt in range(1, 5):
            try:
                progress.update(entry, "downloading", attempt=attempt)
                transfer(entry, root, path)
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(5 * attempt)
        progress.update(entry, "verifying")
        progress.update(entry, "complete", receipt=verify_file(path, entry))
        log(f"VERIFIED {entry['relative_path']}")
        return True
    except Exception as error:
        progress.update(entry, "failed", error=type(error).__name__, detail=str(error)[:200])
        log(f"FAILED {entry['relative_path']}: {type(error).__name__}")
        return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-gib", type=int, default=64)
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 16 or args.max_gib <= 0:
        parser.error("workers must be in [1,16] and max-gib must be positive")
    plan = json.loads(args.plan.read_text())
    root = validate_root(plan["root"])
    root.mkdir(parents=True, exist_ok=True)
    (root / "upstream").mkdir(exist_ok=True)
    configure_environment(root)
    signature = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    with (root / "download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = root / "download_manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if manifest.get("plan_sha256") != signature:
                raise ValueError("plan changed; use a new collection version rather than overwrite its manifest")
            entries, reused = manifest["files"], manifest["reused_files"]
        else:
            entries, reused = separate_reused(build_entries(plan, root), root, known_archives(plan["inventory"]))
            manifest = {"created_at": timestamp(), "plan_sha256": signature, "plan": plan,
                        "files": entries, "reused_files": reused, "sample_dedup": "pending_not_train_ready"}
        total = sum(entry["bytes"] for entry in entries)
        if total > args.max_gib * 1024 ** 3:
            raise ValueError("download plan exceeds max-gib budget")
        write_json(manifest_path, manifest)
        log(f"PLAN {len(entries)} new files, {len(reused)} reused files, {total / 1e9:.3f} GB; no training changes")
        if args.plan_only:
            return 0
        receipts = verified_receipts(root)
        remaining = sum(entry["bytes"] for entry in entries if not receipt_matches(
            destination(root, entry["relative_path"]), entry, receipts.get(entry["relative_path"])))
        if shutil.disk_usage(root).free < remaining + 100 * 1024 ** 3:
            raise ValueError("insufficient filesystem free space; shared free space is not a personal quota")
        progress = Progress(root, entries, args.workers)
        progress.payload.update(plan_sha256=signature, sample_dedup="pending_not_train_ready", reused_files=len(reused))
        stopped = threading.Event()
        heartbeat = threading.Thread(target=progress.heartbeat, args=(stopped,), daemon=True)
        heartbeat.start()
        try:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                results = list(pool.map(lambda entry: process_file(entry, root, receipts, progress), entries))
            for entry in reused:
                verify_file(Path(entry["reused_from"]), entry)
            progress.payload["status"] = "complete" if all(results) else "failed"
        except BaseException:
            progress.payload["status"] = "interrupted"
            raise
        finally:
            stopped.set()
            heartbeat.join()
            progress.payload["finished_at"] = timestamp()
            progress.write(force=True)
        return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
