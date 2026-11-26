#!/usr/bin/env bash
set -euo pipefail

# Edit here or override through the environment.
SRC_RUN_DIR="${SRC_RUN_DIR:-}"
CKPT_NAME="${CKPT_NAME:-}"
BUCKET_DEST_ROOT="${BUCKET_DEST_ROOT:-/horizon-bucket/robot_lab/users/yaoting.huang-labs/uflow-checkpoints}"
RELEASE_NAME="${RELEASE_NAME:-}"
INCLUDE_META="${INCLUDE_META:-true}"
PYTHON="${PYTHON:-python3}"

mode="${1:---dry-run}"
[[ $# -le 1 && ( "$mode" == --dry-run || "$mode" == --submit ) ]] ||
    { echo "Usage: $0 [--dry-run|--submit]" >&2; exit 2; }
export PYTHONDONTWRITEBYTECODE=1
exec "$PYTHON" - "$mode" "$SRC_RUN_DIR" "$CKPT_NAME" "$BUCKET_DEST_ROOT" \
    "$RELEASE_NAME" "$INCLUDE_META" <<'PY'
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

mode, source, checkpoint, bucket_root, release, include_meta = sys.argv[1:]
personal = Path("/horizon-bucket/robot_lab/users/yaoting.huang-labs")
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


def publish(run, files):
    try:
        destination.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        sys.exit(f"Cannot reserve the new Bucket release: {error}")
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
if not (run / checkpoint_path).is_file() or not os.access(run / checkpoint_path, os.R_OK):
    sys.exit(f"Source checkpoint is not readable: {run / checkpoint_path}")
if os.path.lexists(run / ".download-incomplete"):
    sys.exit(f"Refusing an incomplete download: {run}")
if (run / checkpoint_path).stat().st_size == 0:
    sys.exit(f"Empty source checkpoint: {run / checkpoint_path}")
files = [name for name in metadata if (run / name).is_file() and os.access(run / name, os.R_OK)]
files.append(checkpoint_path)

print(f"{mode}: new release {destination}", flush=True)
for name in files:
    detail = " (last 30 lines)" if name == "log.jsonl" else ""
    print(f"  {run / name} -> {targets.get(name, name)}{detail}", flush=True)
for name in metadata:
    if name not in files:
        print(f"  Optional metadata unavailable: {name}", flush=True)
if mode == "--submit":
    publish(run, files)
PY
