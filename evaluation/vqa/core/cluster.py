"""VQA node orchestration without DDP or shared file locks."""

import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time

from evaluation.outputs import writable_output_path
from evaluation.vqa.core import runner, sweep
from evaluation.vqa.core.manifest import bundle_profile


def topology(nodes, gpus):
    if any(type(value) is not int or value < 1 for value in (nodes, gpus)):
        raise ValueError("nodes and gpus-per-node must be positive integers")
    return {"nodes": nodes, "gpus_per_node": gpus, "world_size": nodes * gpus,
            "stage": "all" if nodes == 1 else "infer"}


def cluster_rank(spec, environment):
    nodes, world = spec["nodes"], spec["world_size"]
    rank = next((environment[key] for key in ("NODE_RANK", "GROUP_RANK", "MACHINE_RANK") if environment.get(key)),
                "0" if nodes == 1 else "")
    if not rank.isdecimal() or not 0 <= int(rank) < nodes:
        raise ValueError("missing or invalid NODE_RANK/GROUP_RANK/MACHINE_RANK")
    if environment.get("WORLD_SIZE") and int(environment["WORLD_SIZE"]) not in (nodes, world):
        raise ValueError("WORLD_SIZE does not match the requested VQA node or GPU count")
    return int(rank)


def resolved_entries(entries, bundle):
    return {label: bundle_profile(profile, bundle) for label, profile in entries.items()}


def check_failed(directory, nodes, attempt_id):
    for rank in range(nodes):
        path = directory / f"node_{rank}.failed.json"
        if path.is_file() and runner.read_json(path) == {"attempt_id": attempt_id, "node_rank": rank}:
            raise RuntimeError(f"VQA node {rank} failed; see its worker logs")


def wait_for_nodes(directory, nodes, attempt_id, timeout, interval=.5):
    deadline = time.monotonic() + timeout
    expected = set(range(nodes))
    while True:
        check_failed(directory, nodes, attempt_id)
        for rank in tuple(expected):
            marker = directory / f"node_{rank}.done.json"
            if marker.is_file() and runner.read_json(marker) == {"attempt_id": attempt_id, "node_rank": rank}:
                expected.remove(rank)
        if not expected:
            check_failed(directory, nodes, attempt_id)
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"VQA nodes did not finish before deadline: {sorted(expected)}")
        time.sleep(interval)


def launch(manifest_path, *, environment=None):
    environment = os.environ if environment is None else environment
    path = Path(manifest_path).resolve()
    manifest = runner.read_json(path)
    spec = manifest["topology"]
    rank = cluster_rank(spec, environment)
    attempt_id = manifest["attempt_id"]
    if not re.fullmatch(r"[a-f0-9]{32}", attempt_id):
        raise ValueError("invalid cluster attempt identity")
    root = writable_output_path(manifest["output_path"])
    markers = sweep.sweep_path(root, "nodes", attempt_id)
    receipt = {"attempt_id": attempt_id, "node_rank": rank}
    if (markers / f"node_{rank}.done.json").exists() or (markers / f"node_{rank}.failed.json").exists():
        raise FileExistsError("cluster attempt already ran on this node; create a fresh attempt to resume")
    entries = resolved_entries(manifest["entries"], path.parent)
    nodes = spec["nodes"]

    def failed():
        check_failed(markers, nodes, attempt_id)

    try:
        if nodes > 1:
            failed()
        with TemporaryDirectory(prefix="vqa-runtime-", dir="/tmp") as cache:
            sweep.run_sweep(entries, root, stage=spec["stage"], gpus="auto", num_nodes=nodes, node_rank=rank,
                            resume=manifest["resume"], chunk_size=manifest["chunk_size"], attempt_id=attempt_id,
                            check_failed=failed if nodes > 1 else None, expected_gpus=spec["gpus_per_node"],
                            expected_protocols=manifest["protocols"], runtime_dir=cache, bundle_dir=str(path.parent))
        if nodes > 1:
            runner.atomic_write(markers / f"node_{rank}.done.json", receipt)
            if rank == 0:
                wait_for_nodes(markers, nodes, attempt_id, manifest["wall_minutes"] * 60)
                sweep.score_sweep(root)
    except Exception:
        runner.atomic_write(markers / f"node_{rank}.failed.json", receipt)
        raise
    return root
