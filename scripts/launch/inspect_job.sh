#!/usr/bin/env bash
set -euo pipefail

# Edit here or override through the environment.
PLATFORM="${PLATFORM:-h20}"
JOB_ID="${JOB_ID:-}"
RUN_DIR="${RUN_DIR:-}"
TAIL_LINES="${TAIL_LINES:-30}"
PYTHON="${PYTHON:-python3}"

[[ $# -eq 0 ]] || { echo "Usage: JOB_ID=... and/or RUN_DIR=... $0" >&2; exit 2; }
repo="$(realpath -- "$(dirname -- "${BASH_SOURCE[0]}")/../..")"
export PYTHONDONTWRITEBYTECODE=1
exec "$PYTHON" - "$repo" "$PLATFORM" "$JOB_ID" "$RUN_DIR" "$TAIL_LINES" <<'PY'
from collections import deque
from contextlib import redirect_stderr, redirect_stdout
from importlib import import_module
import io
import json
import logging
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen

repo, platform, job_id, run_dir, tail_lines = sys.argv[1:]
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


def receipt_dirs():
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
                if isinstance(path, str) and path.startswith("/"):
                    yield path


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


def checkpoint_size(address):
    try:
        with urlopen(Request(address, method="HEAD"), timeout=30) as response:
            return response.headers.get("Content-Length", "unknown")
    except HTTPError as error:
        if error.code not in (403, 405, 501):
            raise
        error.close()
    with urlopen(Request(address, headers={"Range": "bytes=0-0"}), timeout=30) as response:
        if response.status == 206:
            return response.headers.get("Content-Range", "").rpartition("/")[2] or "unknown"
        return response.headers.get("Content-Length", "unknown")


def inspect_remote(api, run):
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        address = api.rest_fallback.get_job_log_payload(job_id)["output"].rstrip("/") + "/"
    children = runpy.run_path(str(Path(repo) / ".codex/skills/results-analysis/scripts/collect_cluster.py"))["children"]
    for part in run.relative_to("/job_data").parts:
        address, directory = children(address)[part]
        if not directory:
            raise ValueError("Not a job output directory")
    entries = children(address)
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
    found = False
    for name, (address, directory) in sorted(checkpoints.items()):
        if re.fullmatch(r"checkpoint_.*\.pt", name) and not directory:
            print(f"{checkpoint_size(address):>14}  {name}")
            found = True
    if not found:
        print("  none")


api = None
query_failed = False
if job_id:
    sys.path.insert(0, repo)
    try:
        logging.disable(logging.CRITICAL)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            api = import_module("deployment.5090.submit.sdk").manager()
            job = api.get_job(job_id)
        print(json.dumps({"platform": platform, "job_id": job.job_id, "status": job.status,
                          "queue": job.queue_name, "cluster": job.cluster,
                          "nodes": sorted(set(nodes(job.workload)) | set(nodes(job.raw)))}))
    except Exception as error:
        print(f"AIDI status query failed ({type(error).__name__}); check JOB_ID and SDK login.",
              file=sys.stderr)
        query_failed = True
    if not run_dir:
        candidates = sorted(set(receipt_dirs()))
        readable = [path for path in candidates if Path(path).is_dir()]
        if len(readable) == 1:
            run_dir = readable[0]
        elif len(candidates) == 1:
            run_dir = candidates[0]
        else:
            print(f"Receipt output: {', '.join(candidates) or 'not found'}. "
                  "Set RUN_DIR if you have a mounted or synced copy.")

if run_dir:
    run = Path(run_dir).expanduser()
    if not run.is_dir():
        if api is not None and not query_failed and run.is_relative_to("/job_data") \
                and len(run.parts) >= 3 and ".." not in run.parts:
            try:
                inspect_remote(api, run)
            except Exception as error:
                sys.exit(f"AIDI output inspection failed ({type(error).__name__}); set RUN_DIR "
                         "to the mounted or synced output.")
            sys.exit(int(query_failed))
        sys.exit(f"RUN_DIR is not accessible: {run}")
    run = run.resolve()
    print(f"RUN_DIR={run}")
    for name in ("log.jsonl", "validation.jsonl"):
        path = run / name
        lines = subprocess.check_output(["tail", "-n", tail_lines, "--", str(path)], text=True).splitlines() \
            if path.is_file() else None
        metrics(name, lines)
    print("Checkpoints (bytes):")
    count = 0
    for path in sorted((run / "checkpoints").glob("checkpoint_*.pt")):
        if path.is_file():
            print(f"{path.stat().st_size:>14}  {path.name}")
            count += 1
    if count == 0:
        print("  none")
sys.exit(int(query_failed))
PY
