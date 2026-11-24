"""Check AIDI output storage in the container before starting VQA workers."""

import os
from pathlib import Path
import sys

from evaluation.outputs import writable_output_path
from evaluation.vqa.core import cluster, runner, sweep

JOB_DATA = Path("/job_data")


def launch(manifest_path):
    manifest = runner.read_json(manifest_path)
    if not JOB_DATA.is_dir():
        raise FileNotFoundError(f"VQA requires the cluster {JOB_DATA} mount")
    if not os.access(JOB_DATA, os.W_OK | os.X_OK):
        raise PermissionError(f"VQA cannot write to the cluster {JOB_DATA} mount")
    destination = Path(manifest["output_path"])
    root = writable_output_path(destination)
    if (not destination.is_relative_to(JOB_DATA) or destination == JOB_DATA
            or root != JOB_DATA.resolve() / destination.relative_to(JOB_DATA)):
        raise ValueError(f"VQA output must be an isolated directory under {JOB_DATA}: {destination}")

    spec = manifest["topology"]
    rank = cluster.cluster_rank(spec, os.environ)
    if manifest["resume"]:
        entries = cluster.resolved_entries(manifest["entries"], manifest_path.parent)
        if runner.read_json(root / "sweep.json") != sweep.sweep_definition(entries):
            raise ValueError("requested sweep does not match the previous output")
        if not os.access(root, os.W_OK | os.X_OK):
            raise PermissionError(f"VQA cannot write to the existing sweep: {root}")
    elif rank == 0:
        root.parent.mkdir(parents=True, exist_ok=True)
        try:
            root.mkdir()
        except FileExistsError:
            raise FileExistsError(f"VQA sweep output already exists: {root}") from None
    else:
        attempt = sweep.sweep_path(root, "nodes", manifest["attempt_id"])
        runner.wait_for_plan(attempt / "ready.json",
                             check_failed=lambda: cluster.check_failed(attempt, spec["nodes"], manifest["attempt_id"]))
    cluster.launch(manifest_path)


if __name__ == "__main__":
    launch(Path(sys.argv[1]).resolve())
