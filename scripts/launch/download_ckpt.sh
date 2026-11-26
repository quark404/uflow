#!/usr/bin/env bash
set -euo pipefail

# Edit here or override through the environment.
JOB_ID="${JOB_ID:-}"
CKPT_NAME="${CKPT_NAME:-}"
JFS_DEST_DIR="${JFS_DEST_DIR:-/jfs-public/smartauto/users/yaoting.huang-labs/uflow-downloads/${JOB_ID}}"
SRC_RUN_DIR="${SRC_RUN_DIR:-}"
PYTHON="${PYTHON:-$HOME/miniconda3/envs/uflow-h20/bin/python}"

mode="${1:---dry-run}"
[[ $# -le 1 && ( "$mode" == --dry-run || "$mode" == --submit ) ]] ||
    { echo "Usage: JOB_ID=... CKPT_NAME=... $0 [--dry-run|--submit]" >&2; exit 2; }
source "$(dirname -- "${BASH_SOURCE[0]}")/inspect_job.sh"
launch_aidi_python "$mode" "$JOB_ID" "$CKPT_NAME" "$JFS_DEST_DIR" "$SRC_RUN_DIR" <<'PY'
import re
import shutil

mode, job_id, checkpoint, jfs_dest, override = sys.argv[2:]
if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", job_id) or not re.fullmatch(r"checkpoint_[0-9]+\.pt", checkpoint):
    sys.exit("Set JOB_ID and CKPT_NAME (for example checkpoint_015000.pt).")
personal = Path("/jfs-public/smartauto/users/yaoting.huang-labs")
destination = Path(jfs_dest)
if (not personal.is_dir() or destination == personal or not destination.is_relative_to(personal)
        or ".." in destination.parts or destination.resolve() != destination):
    sys.exit(f"JFS_DEST_DIR must be a non-symlink path under {personal}.")
if os.path.lexists(destination):
    sys.exit(f"Target already exists; choose a new JFS_DEST_DIR: {destination}")
if override:
    try:
        remote_path(override)
    except ValueError as error:
        sys.exit(f"SRC_RUN_DIR: {error}")

try:
    api, job = aidi_job(job_id)
    if str(job.status).lower() not in ("succeeded", "success", "failed", "stopped",
                                       "cancelled", "canceled", "terminated"):
        sys.exit(f"Download only from finished jobs; {job_id} is {job.status}.")
    run, entries, children = aidi_run(api, job, override)
    check_dir, directory = entries.get("checkpoints", (None, False))
    checkpoints = children(check_dir) if directory else {}
    metadata = ("config.json", "validation_split.json", "log.jsonl")
    files = {name: entries.get(name) for name in metadata}
    checkpoint_path = f"checkpoints/{checkpoint}"
    files[checkpoint_path] = checkpoints.get(checkpoint)
    missing = [name for name, entry in files.items() if not entry or entry[1]]
    if missing:
        sys.exit(f"Missing files under {run}: {', '.join(missing)}")
    sizes = {name: artifact_size(address) for name, (address, _) in files.items()}
except Exception as error:
    sys.exit(f"AIDI download preflight failed ({type(error).__name__}); check JOB_ID, SRC_RUN_DIR and SDK login.")
for name, size in sizes.items():
    if size is None or size < 0 or (name == checkpoint_path and size == 0):
        sys.exit(f"Cannot verify a valid size for {run / name}.")
    print(f"{run / name} -> {destination / name} ({size} bytes)", flush=True)
print(f"{mode}: {sum(sizes.values())} bytes; JFS_DEST_DIR={destination}", flush=True)
if mode == "--dry-run":
    sys.exit(0)

try:
    destination.mkdir(parents=True, exist_ok=False)
except OSError as error:
    sys.exit(f"Cannot reserve JFS_DEST_DIR: {error}")
marker = destination / ".download-incomplete"
try:
    marker.touch(exist_ok=False)
    (destination / "checkpoints").mkdir()
    for name, (address, _) in files.items():
        target = destination / name
        expected = sizes[name]
        with urlopen(address, timeout=300) as response:
            length = response.headers.get("Content-Length")
            if length is not None and int(length) != expected:
                raise OSError("Remote size changed after preflight")
            with target.open("xb") as output:
                shutil.copyfileobj(response, output, length=8 * 1024 * 1024)
        if target.stat().st_size != expected:
            raise OSError("Downloaded size does not match the remote file")
        print(f"Verified {expected} bytes: {target}", flush=True)
    marker.unlink()
except Exception as error:
    sys.exit(f"Download incomplete ({type(error).__name__}) at {destination}; "
             "do not publish it. Choose a new JFS_DEST_DIR to retry.")
print(f"SRC_RUN_DIR={destination}")
PY
