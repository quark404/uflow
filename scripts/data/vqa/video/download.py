"""Download pinned public video-caption assets into our own JFS directory."""

import argparse
from datetime import datetime, timezone
import fcntl
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from huggingface_hub import HfApi


OWN_ROOT = Path("/jfs-public/smartauto/users/yaoting.huang-labs/video_caption")
ENDPOINT = "https://hf-mirror.com"
SOURCES = {
    "webvid_metadata": {
        "repo": "TempoFunk/webvid-10M",
        "revision": "461f7da9a310b67c7fa05fcbd6e312ddbffc8ba5",
        "patterns": ["README.md", "data/*.csv"],
        "content": "public_csv_metadata_only; no_video_bytes",
        "license": "mirror_declares_AGPL_3.0; original_video_access_and_rights_not_established",
    },
    "msrvtt": {
        "repo": "friedrichor/MSR-VTT",
        "revision": "c1af215a96934854f42683c19c51391aaee6f962",
        "patterns": ["README.md", "*.json", "*.csv", "raw_data/category.txt", "MSRVTT_Videos.zip"],
        "content": "video_archive_and_annotations",
        "license": "mirror_does_not_declare_license; review_original_terms_before_training",
    },
    "panda70m_mirror": {
        "repo": "SUSTech/panda-70m",
        "revision": "5f7b28504ffe58e905c3f82ffe33cfe46eb032e2",
        "patterns": ["README.md", "data/*.parquet"],
        "content": "url_timestamp_caption_metadata_only; row_count_is_not_verified_clip_count",
        "license": "mirror_does_not_declare_license; review_original_terms_before_training",
    },
    "vatex_loader": {
        "repo": "HuggingFaceM4/vatex",
        "revision": "97f73ff148a124edacbbfa92a84534736c23a613",
        "patterns": ["vatex.py", "dataset_infos.json"],
        "content": "dataset_documentation_only; loader_is_not_executed",
        "license": "loader_declares_CC_BY_4.0; video_rights_separate",
    },
    "vatex_annotations": {
        "repo": "HuggingFaceM4/vatex",
        "revision": "b04dbec69c5f5661789d361cc86dd4758bd98957",
        "patterns": ["v1.1/*/*.parquet"],
        "content": "HF_converted_caption_annotations; no_video_bytes",
        "license": "loader_declares_CC_BY_4.0; video_rights_separate",
    },
    "activitynet": {
        "repo": "friedrichor/ActivityNet_Captions",
        "revision": "aaaa81b07a7417e3b1ad7ad0eb588ee7960d4c92",
        "patterns": ["README.md", "*.json", "raw_data/readme.txt", "ActivityNet_Videos.tar.part-*"],
        "content": "video_archive_parts_and_raw_temporal_annotations; derived_paragraph_captions_also_retained",
        "license": "mirror_does_not_declare_license; review_original_terms_before_training",
    },
    "youcook2_eval_mirror": {
        "repo": "lmms-eval/YouCook2",
        "revision": "d164962a70c383a57726388c9851e1486e9a9db7",
        "patterns": ["README.md", "data/*.parquet", "YouCookIIVideos.zip"],
        "content": "video_archive_and_val_test_annotations; train_coverage_not_established",
        "license": "mirror_does_not_declare_license; review_original_terms_before_training",
    },
    "youcook2_splits": {
        "repo": "merve/YouCook2",
        "revision": "46ee1f720eeb1ed4243561cf4a0e6777259afc00",
        "patterns": ["README.md", "splits/*", "download_youcookii_videos.py"],
        "content": "original_split_lists_and_download_script; script_is_not_executed",
        "license": "mirror_does_not_declare_license; review_original_terms_before_training",
    },
    "howto100m_loader": {
        "repo": "HuggingFaceM4/howto100m",
        "revision": "f17c6abefe91af59763b317b875ee127a725aa40",
        "patterns": ["README.md", "*.json", "howto100m.py"],
        "content": "loader_documentation_and_extension_metadata; no_video_or_ASR_corpus",
        "license": "original_video_server_requires_user_application_and_credentials",
    },
}


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def prepare_plan(names):
    api = HfApi(endpoint=ENDPOINT, token=False)
    plan = {}
    for name in names:
        source = SOURCES[name]
        info = api.dataset_info(source["repo"], revision=source["revision"], files_metadata=True)
        if info.gated:
            raise PermissionError(f"{source['repo']} requires user acceptance; no gated downloads")
        files = []
        for item in info.siblings:
            if not any(fnmatch.fnmatch(item.rfilename, pattern) for pattern in source["patterns"]):
                continue
            relative = Path(item.rfilename)
            if relative.is_absolute() or ".." in relative.parts or item.size is None:
                raise ValueError(f"invalid external file entry: {item.rfilename}")
            files.append({"path": item.rfilename, "bytes": item.size,
                          "sha256": item.lfs.sha256 if item.lfs is not None else None})
        if not files:
            raise ValueError(f"{name}: no files match the pinned source selection")
        plan[name] = {**source, "revision": info.sha, "files": sorted(files, key=lambda item: item["bytes"]),
                      "download_bytes": sum(item["bytes"] for item in files)}
    return plan


def download_file(root, source, item):
    target = root / item["path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        partial = target.with_name(target.name + ".part")
        url = f"{ENDPOINT}/datasets/{source['repo']}/resolve/{source['revision']}/{item['path']}"
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                        "--retry", "2", "--connect-timeout", "20",
                        "--speed-time", "600", "--speed-limit", "1024",
                        "--continue-at", "-", "--output", str(partial), url], check=True)
        actual = digest(partial)
        if partial.stat().st_size != item["bytes"] or (item["sha256"] and actual != item["sha256"]):
            raise RuntimeError(f"download size/checksum mismatch: {partial}")
        partial.replace(target)
    else:
        actual = digest(target)
        if target.stat().st_size != item["bytes"] or (item["sha256"] and actual != item["sha256"]):
            raise RuntimeError(f"existing file differs from pinned input: {target}")
    return {"state": "complete", "bytes": target.stat().st_size, "sha256": actual,
            "path": str(target), "completed_at": timestamp()}


def run(root, names, inspect_only):
    if not root.resolve().is_relative_to(OWN_ROOT.resolve()):
        raise ValueError(f"downloads must stay below {OWN_ROOT}")
    root.mkdir(parents=True, exist_ok=True)
    with (root / "download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = root / "download_manifest.json"
        if manifest_path.exists():
            saved = json.loads(manifest_path.read_text())["sources"]
            plan = {name: saved[name] for name in names}
            if any(source["revision"] != SOURCES[name]["revision"] for name, source in plan.items()):
                raise ValueError("use a new JFS directory for changed source revisions")
        else:
            plan = prepare_plan(names)
            write_json(manifest_path, {"created_at": timestamp(), "sources": plan})
        print(json.dumps({name: {"files": len(source["files"]), "bytes": source["download_bytes"]}
                          for name, source in plan.items()}), flush=True)
        if inspect_only:
            return
        (root / "download.pid").write_text(f"{os.getpid()}\n")
        status = {"started_at": timestamp(), "state": "running", "sources": {}}
        status_path = root / "download_status.json"
        failed = False
        for name, source in plan.items():
            state = {"state": "running", "files": {}}
            status["sources"][name] = state
            for item in sorted(source["files"], key=lambda entry: entry["bytes"]):
                state["files"][item["path"]] = {"state": "downloading", "expected_bytes": item["bytes"]}
                write_json(status_path, status)
                print(json.dumps({"event": "download_started", "source": name, **item}), flush=True)
                try:
                    receipt = download_file(root / name, source, item)
                except (subprocess.CalledProcessError, RuntimeError) as error:
                    failed = True
                    state["state"] = "download_failed"
                    state["files"][item["path"]] = {"state": "download_failed", "error": str(error)}
                    write_json(status_path, status)
                    break
                state["files"][item["path"]] = receipt
                write_json(status_path, status)
                print(json.dumps({"event": "download_complete", "source": name, **receipt}), flush=True)
            if state["state"] == "running":
                state["state"] = "complete"
            write_json(status_path, status)
        status.update(state="partial_failure" if failed else "complete", finished_at=timestamp())
        write_json(status_path, status)
        return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OWN_ROOT / "20261109")
    parser.add_argument("--sources", nargs="+", choices=tuple(SOURCES),
                        default=["vatex_loader", "vatex_annotations", "msrvtt", "panda70m_mirror"])
    parser.add_argument("--inspect-only", action="store_true")
    args = parser.parse_args()
    sys.exit(run(args.root, args.sources, args.inspect_only))
