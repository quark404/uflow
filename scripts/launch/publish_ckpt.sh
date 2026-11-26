#!/usr/bin/env bash
set -euo pipefail

# Edit here or override through the environment.
SRC_RUN_DIR="${SRC_RUN_DIR:-}"
CKPT_NAME="${CKPT_NAME:-}"
BUCKET_DEST_ROOT="${BUCKET_DEST_ROOT:-/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-checkpoints}"
RELEASE_NAME="${RELEASE_NAME:-}"
INCLUDE_META="${INCLUDE_META:-true}"
JOB_ID="${JOB_ID:-}"
PYTHON="${PYTHON:-python3}"

mode="${1:---dry-run}"
[[ $# -le 1 && ( "$mode" == --dry-run || "$mode" == --submit ) ]] ||
    { echo "Usage: $0 [--dry-run|--submit]" >&2; exit 2; }
repo="$(realpath -- "$(dirname -- "${BASH_SOURCE[0]}")/../..")"
export PYTHONDONTWRITEBYTECODE=1
exec "$PYTHON" - "$repo" "$mode" "$SRC_RUN_DIR" "$CKPT_NAME" "$BUCKET_DEST_ROOT" \
    "$RELEASE_NAME" "$INCLUDE_META" "$JOB_ID" <<'PY'
from contextlib import redirect_stderr, redirect_stdout
from importlib import import_module
import io
import logging
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

repo, mode, source, checkpoint, bucket_root, release, include_meta, job_id = sys.argv[1:]
personal = Path("/horizon-bucket/robot_lab/users/yaoting.huang-labs")
downloads = Path("/tmp/yaoting.huang-labs/uflow/launch/downloads")
metadata = ("config.json", "validation_split.json", "log.jsonl") if include_meta == "true" else ()
checkpoint_path = f"checkpoints/{checkpoint}"
targets = {"log.jsonl": "log.tail.jsonl", checkpoint_path: checkpoint}

if (not source or not re.fullmatch(r"checkpoint_[0-9]+\.pt", checkpoint)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", release)
        or include_meta not in ("true", "false")):
    sys.exit("Set SRC_RUN_DIR, CKPT_NAME=checkpoint_015000.pt (or another step), "
             "a simple RELEASE_NAME, and INCLUDE_META=true or false.")
root = Path(bucket_root)
if (not personal.is_dir() or not root.is_relative_to(personal) or ".." in root.parts
        or root.resolve() != root):
    sys.exit(f"BUCKET_DEST_ROOT must be a non-symlink path under {personal}.")
destination = root / release
if os.path.lexists(destination):
    sys.exit(f"Target already exists; choose a new RELEASE_NAME: {destination}")


def cluster_files():
    remote = Path(source)
    if not remote.is_relative_to("/job_data") or len(remote.parts) < 3 or ".." in remote.parts:
        sys.exit("With JOB_ID, set SRC_RUN_DIR to the cluster /job_data run path.")
    sys.path.insert(0, repo)
    logging.disable(logging.CRITICAL)
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        api = import_module("deployment.5090.submit.sdk").manager()
        job = api.get_job(job_id)
        if str(job.status).lower() not in ("succeeded", "success", "failed", "stopped",
                                           "cancelled", "canceled", "terminated"):
            sys.exit("Download only from finished jobs; this job is not terminal.")
        address = api.rest_fallback.get_job_log_payload(job_id)["output"].rstrip("/") + "/"
    children = runpy.run_path(str(Path(repo) / ".codex/skills/results-analysis/scripts/collect_cluster.py"))["children"]
    for part in remote.relative_to("/job_data").parts:
        address, directory = children(address)[part]
        if not directory:
            raise ValueError("Not a job output directory")
    entries = children(address)
    check_dir, directory = entries["checkpoints"]
    if not directory:
        raise ValueError("Not a checkpoints directory")
    check_url, directory = children(check_dir)[checkpoint]
    if directory:
        raise ValueError("Not a checkpoint file")
    return {name: entries[name][0] for name in metadata if name in entries and not entries[name][1]} | {
        checkpoint_path: check_url
    }


def download(address, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(address, timeout=300) as response, path.open("xb") as output:
        size = int(response.headers["Content-Length"])
        shutil.copyfileobj(response, output, length=8 * 1024 * 1024)
    if path.stat().st_size != size:
        raise IOError("Incomplete download")


def publish(run, files):
    destination.mkdir(parents=True, exist_ok=False)
    try:
        for name in files:
            src = run / name
            target = destination / targets.get(name, name)
            if name == "log.jsonl":
                summary = subprocess.check_output(["tail", "-n", "30", "--", str(src)])
                with target.open("xb") as output:
                    output.write(summary)
                size = len(summary)
            else:
                size = src.stat().st_size
                if name == checkpoint_path and size == 0:
                    raise IOError(f"Empty checkpoint: {src}")
                with src.open("rb") as stream, target.open("xb") as output:
                    shutil.copyfileobj(stream, output, length=8 * 1024 * 1024)
                if src.stat().st_size != size:
                    raise IOError(f"Source size changed during copy: {src}")
            if target.stat().st_size != size:
                raise IOError(f"Size mismatch: {target}")
            print(f"Verified {size} bytes: {target}", flush=True)
    except (OSError, subprocess.SubprocessError) as error:
        sys.exit(f"Publish failed: {error}. Release may be incomplete; not overwriting {destination}.")
    print(f"CHECKPOINT={destination / checkpoint}")


run = Path(source).expanduser().resolve()
if job_id:
    try:
        remote_files = cluster_files()
    except Exception as error:
        sys.exit(f"AIDI output lookup failed ({type(error).__name__}); check JOB_ID, SRC_RUN_DIR, "
                 "and the checkpoint name.")
    files = list(remote_files)
else:
    if not (run / checkpoint_path).is_file() or not os.access(run / checkpoint_path, os.R_OK):
        sys.exit(f"Source checkpoint is not readable: {run / checkpoint_path}")
    if (run / checkpoint_path).stat().st_size == 0:
        sys.exit(f"Empty source checkpoint: {run / checkpoint_path}")
    files = [name for name in metadata if (run / name).is_file() and os.access(run / name, os.R_OK)]
    files.append(checkpoint_path)

print(f"{mode}: new release {destination}", flush=True)
for name in files:
    detail = " (last 30 lines)" if name == "log.jsonl" else ""
    print(f"  {Path(source) / name if job_id else run / name} -> {targets.get(name, name)}{detail}",
          flush=True)
for name in metadata:
    if name not in files:
        print(f"  Optional metadata unavailable: {name}", flush=True)
if mode == "--dry-run":
    sys.exit(0)
if job_id:
    downloads.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="ckpt-", dir=downloads) as staging:
        run = Path(staging)
        try:
            for name in files:
                download(remote_files[name], run / name)
        except Exception as error:
            sys.exit(f"AIDI download failed ({type(error).__name__}); no Bucket files written.")
        if (run / checkpoint_path).stat().st_size == 0:
            sys.exit("AIDI returned an empty checkpoint; no Bucket files written.")
        publish(run, files)
else:
    publish(run, files)
PY
