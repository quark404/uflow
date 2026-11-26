#!/usr/bin/env bash
set -euo pipefail

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    # Edit here or override through the environment.
    PLATFORM="${PLATFORM:-h20}"
    JOB_ID="${JOB_ID:-}"
    RUN_DIR="${RUN_DIR:-}"
    TAIL_LINES="${TAIL_LINES:-30}"
    PYTHON="${PYTHON:-$HOME/miniconda3/envs/uflow-h20/bin/python}"
fi

launch_aidi_python() {
    local repo
    repo="$(realpath -- "$(dirname -- "${BASH_SOURCE[0]}")/../..")"
    {
        cat <<'PY'
from contextlib import redirect_stderr, redirect_stdout
from importlib import import_module
import io
import json
import logging
import os
from pathlib import Path, PurePosixPath
import runpy
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen

repo = Path(sys.argv[1])


def receipt_dirs(job_id):
    for folder, dirs, names in os.walk(Path.home() / "uflow-operations"):
        dirs[:] = [name for name in dirs if not name.startswith(".") and
                   name not in ("source", "snapshot", "upload", "runtime_site", "apsw")]
        if "accepted_job.json" not in names:
            continue
        try:
            receipt = json.loads((Path(folder) / "accepted_job.json").read_text())
        except (OSError, ValueError):
            continue
        if isinstance(receipt, dict) and receipt.get("job_id") == job_id:
            for key in ("run_directory", "output", "output_path", "output_directory"):
                path = receipt.get(key)
                if isinstance(path, str):
                    try:
                        yield remote_path(path)
                    except ValueError:
                        continue


def remote_path(value):
    path = PurePosixPath(value)
    if path.is_relative_to("/job_data") and len(path.parts) >= 3 and ".." not in path.parts:
        return path
    raise ValueError("Expected a run path under /job_data.")


def aidi_job(job_id):
    sys.path.insert(0, str(repo))
    logging.disable(logging.CRITICAL)
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        api = import_module("deployment.5090.submit.sdk").manager()
        return api, api.get_job(job_id)


def aidi_run(api, job, override):
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        root = api.rest_fallback.get_job_log_payload(job.job_id)["output"].rstrip("/") + "/"
    children = runpy.run_path(str(repo / ".codex/skills/results-analysis/scripts/collect_cluster.py"))["children"]

    def entries_at(path):
        address = root
        for part in path.relative_to("/job_data").parts:
            address, directory = children(address)[part]
            if not directory:
                raise KeyError(part)
        return children(address)

    if override:
        path = remote_path(override)
        return path, entries_at(path), children
    receipts = set(receipt_dirs(job.job_id))
    if len(receipts) == 1:
        path = receipts.pop()
        try:
            return path, entries_at(path), children
        except KeyError:
            pass

    groups = children(root)
    runs = {}
    for group in ("uflow", "juice_train"):
        if group in groups and groups[group][1]:
            runs.update({PurePosixPath("/job_data", group, name): address
                         for name, (address, directory) in children(groups[group][0]).items() if directory})
    job_name = job.job_name or ""
    matching = [path for path in runs if path.name == job_name or job_name.startswith(path.name + "_")]
    candidates = matching or list(runs)
    if len(candidates) != 1:
        raise ValueError("AIDI output does not identify a unique run.")
    path = candidates[0]
    return path, children(runs[path]), children


def artifact_size(address):
    try:
        with urlopen(Request(address, method="HEAD"), timeout=30) as response:
            size = response.headers.get("Content-Length")
            if size is not None:
                return int(size)
    except HTTPError as error:
        if error.code not in (403, 405, 501):
            raise
        error.close()
    with urlopen(Request(address, headers={"Range": "bytes=0-0"}), timeout=30) as response:
        size = (response.headers.get("Content-Range", "").rpartition("/")[2] if response.status == 206
                else response.headers.get("Content-Length"))
        return int(size) if size and size.isdigit() else None
PY
        cat
    } | PYTHONDONTWRITEBYTECODE=1 "$PYTHON" - "$repo" "$@"
}

[[ "${BASH_SOURCE[0]}" == "$0" ]] || return 0

[[ $# -eq 0 || ( $# -eq 1 && "$1" == --dry-run ) ]] ||
    { echo "Usage: JOB_ID=... or RUN_DIR=... $0 [--dry-run]" >&2; exit 2; }
launch_aidi_python "$PLATFORM" "$JOB_ID" "$RUN_DIR" "$TAIL_LINES" <<'PY'
from collections import deque
import re
import subprocess

platform, job_id, run_dir, tail_lines = sys.argv[2:]
if platform not in ("h20", "5090") or not re.fullmatch(r"[1-9][0-9]*", tail_lines):
    sys.exit("Set PLATFORM=h20 or 5090 and TAIL_LINES to a positive integer.")
if not (job_id or run_dir):
    sys.exit("Set JOB_ID and/or RUN_DIR.")


def nodes(payload):
    if isinstance(payload, dict):
        for key, value in payload.items():
            if (key in ("node", "nodeName", "node_name", "nodeIP", "nodeIp", "node_ip",
                        "hostName", "host_name", "hostname", "hostIP", "hostIp", "host_ip")
                    and isinstance(value, str) and re.fullmatch(r"[\w.:-]+", value)):
                yield value
            yield from nodes(value)
    elif isinstance(payload, list):
        for item in payload:
            yield from nodes(item)


def metrics(name, lines):
    if lines is None:
        print(f"{name}: not available")
        return
    print(f"{name} (last {tail_lines} lines):")
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict) or "step" not in row:
            continue
        if name == "validation.jsonl":
            result = {"step": row["step"], "val_loss": row.get("val_loss", row.get("loss"))}
            values = (row.get("domains") or {}).get("trajectory") or row
        else:
            result = {key: row.get(key) for key in ("step", "loss")}
            values = row
        action = next((values[key] for key in ("action_loss", "loss_A", "loss_task_action_policy")
                       if key in values), None)
        if action is not None:
            result["action_loss"] = action
        print(json.dumps(result))


def inspect_remote(api, job, override):
    run, entries, children = aidi_run(api, job, override)
    print(f"RUN_DIR={run} (AIDI output)")
    for name in ("log.jsonl", "validation.jsonl"):
        if name in entries and not entries[name][1]:
            with urlopen(entries[name][0], timeout=30) as response:
                metrics(name, deque(io.TextIOWrapper(response, encoding="utf-8"), maxlen=int(tail_lines)))
        else:
            metrics(name, None)
    print("Checkpoints (bytes):")
    check_dir, directory = entries.get("checkpoints", (None, False))
    checkpoints = children(check_dir) if directory else {}
    files = [(name, address) for name, (address, directory) in sorted(checkpoints.items())
             if re.fullmatch(r"checkpoint_.*\.pt", name) and not directory]
    for name, address in files:
        size = artifact_size(address)
        print(f"{size if size is not None else 'unknown':>14}  {name}")
    if not files:
        print("  none")


if job_id:
    try:
        api, job = aidi_job(job_id)
    except Exception as error:
        sys.exit(f"AIDI status query failed ({type(error).__name__}); check JOB_ID and SDK login.")
    print(json.dumps({"platform": platform, "job_id": job.job_id, "status": job.status,
                      "queue": job.queue_name, "cluster": job.cluster,
                      "nodes": sorted(set(nodes(job.workload)) | set(nodes(job.raw)))}), flush=True)
    if not run_dir or PurePosixPath(run_dir).is_relative_to("/job_data"):
        try:
            inspect_remote(api, job, run_dir)
        except Exception as error:
            sys.exit(f"AIDI output inspection failed ({type(error).__name__}); set RUN_DIR "
                     "to the exact /job_data run path or a synced directory.")
        sys.exit(0)

run = Path(run_dir).expanduser().resolve()
if not run.is_dir():
    sys.exit(f"RUN_DIR is not accessible: {run}")
print(f"RUN_DIR={run}")
for name in ("log.jsonl", "validation.jsonl"):
    path = run / name
    lines = subprocess.check_output(["tail", "-n", tail_lines, "--", str(path)], text=True).splitlines() \
        if path.is_file() else None
    metrics(name, lines)
print("Checkpoints (bytes):")
files = sorted(path for path in (run / "checkpoints").glob("checkpoint_*.pt") if path.is_file())
for path in files:
    print(f"{path.stat().st_size:>14}  {path.name}")
if not files:
    print("  none")
PY
