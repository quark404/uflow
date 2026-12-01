"""Shared packaging primitives for platform submitters."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


LOCK_ENV = ("JUICE_RECIPE_LOCK", "JUICE_RECIPE_PROFILE", "JUICE_RECIPE_DIGEST", "JUICE_FROZEN_COMMIT")
LOCK_RUNTIME_ENV = "JUICE_RECIPE_RUNTIME"
SNAPSHOT_EXCLUDED = (Path("docs/references"), Path("docs/.report"), Path("examples/.vision"))


def validate_run_name(run_name, *, allow_dot=True):
    pattern = r"[A-Za-z0-9][A-Za-z0-9._-]*" if allow_dot else r"[A-Za-z0-9][A-Za-z0-9_-]*"
    if not re.fullmatch(pattern, run_name):
        raise ValueError(f"invalid run name: {run_name!r}; use a safe single path component")


def active_run_exists(manager, *, cluster, queue, prefix, run_name=None):
    jobs = manager.list_jobs(cluster=cluster, queue=queue, history=False, limit=200)
    return any((name := job.job_name or "") == run_name or name.startswith(prefix) for job in jobs)


def copy_snapshot_entry(origin, destination, *, ignore):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if origin.is_dir():
        shutil.copytree(origin, destination, ignore=ignore)
    else:
        shutil.copy2(origin, destination)


def archive_snapshot(root, commit, destination):
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if head != commit:
        raise ValueError("Git HEAD changed before the workspace snapshot")
    destination.mkdir(mode=0o700)
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=root)
    for relative in set(os.fsdecode(path) for path in files.split(b"\0") if path):
        if any(Path(relative).is_relative_to(excluded) for excluded in SNAPSHOT_EXCLUDED):
            continue
        source = root / relative
        if not os.path.lexists(source):
            continue
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target, follow_symlinks=False)


def prune_recipe_snapshots(operations, current, job_status, *, keep=5):
    """Keep recent source snapshots; never touch active or unverified jobs or run outputs."""
    candidates = sorted(
        (path for path in operations.glob("recipe-*")
         if path != current and not path.is_symlink() and path.is_dir()
         and ((path / "snapshot").is_dir() or (path / "submission/source").is_dir())),
        key=lambda path: (path.stat().st_mtime_ns, path.name), reverse=True,
    )
    for path in candidates[keep:]:
        receipt = path / "submission/accepted_job.json"
        if receipt.is_symlink() or (path / "submission").is_symlink():
            continue
        try:
            job_id = json.loads(receipt.read_text())["job_id"]
            if not isinstance(job_id, str) or not job_id:
                continue
            status = job_status(job_id)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        except Exception:
            print(f"warning: unable to verify job for {path.name}; keeping snapshot", file=sys.stderr)
            continue
        if status not in {"Succeeded", "Failed"}:
            continue
        for snapshot in (path / "snapshot", path / "submission/source"):
            if not snapshot.is_symlink() and snapshot.is_dir():
                shutil.rmtree(snapshot)


def training_env(storage, *, locked=False):
    env = {
        "JUICE_T5_DIR": storage["t5"], "JUICE_SIGLIP2_DIR": storage["siglip2"],
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    }
    if locked:
        env.update({key: os.environ[key] for key in LOCK_ENV})
        if LOCK_RUNTIME_ENV in os.environ:
            env[LOCK_RUNTIME_ENV] = os.environ[LOCK_RUNTIME_ENV]
    return env
