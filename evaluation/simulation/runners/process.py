"""Reap a subprocess group and its detached descendants on Linux."""

import os
import signal
import subprocess
import time
from pathlib import Path


def _identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return None if fields[0] == "Z" else fields[19]


def _descendants(pid):
    found = {}
    pending = [pid]
    while pending:
        parent = pending.pop()
        for task in Path(f"/proc/{parent}/task").glob("*/children"):
            try:
                children = task.read_text().split()
            except (FileNotFoundError, ProcessLookupError):
                continue
            for value in children:
                child = int(value)
                identity = _identity(child)
                if identity is not None and child not in found:
                    found[child] = identity
                    pending.append(child)
    return found


def _signal(pid, identity, sig):
    if _identity(pid) == identity:
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass


def stop_process_tree(process, *, timeout=5):
    """Stop an owned process launched with ``start_new_session=True``."""
    if process.poll() is not None:
        return
    root = _identity(process.pid)
    if root is None:
        process.wait()
        return
    try:
        if os.getpgid(process.pid) != process.pid:
            raise ValueError("process cleanup requires a separately owned session")
    except ProcessLookupError:
        process.wait()
        return
    children = _descendants(process.pid)
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    for pid, identity in children.items():
        _signal(pid, identity, signal.SIGTERM)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None and all(_identity(pid) != identity for pid, identity in children.items()):
            break
        time.sleep(0.02)
    for pid, identity in children.items():
        _signal(pid, identity, signal.SIGKILL)
    _signal(process.pid, root, signal.SIGKILL)
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"Unable to reap process {process.pid}") from error
