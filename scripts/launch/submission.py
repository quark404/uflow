"""Shared packaging primitives for platform submitters."""

import os
import re
import shutil
import subprocess


LOCK_ENV = ("JUICE_RECIPE_LOCK", "JUICE_RECIPE_PROFILE", "JUICE_RECIPE_DIGEST", "JUICE_FROZEN_COMMIT")
LOCK_RUNTIME_ENV = "JUICE_RECIPE_RUNTIME"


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
        source = root / relative
        if not os.path.lexists(source):
            continue
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target, follow_symlinks=False)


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
