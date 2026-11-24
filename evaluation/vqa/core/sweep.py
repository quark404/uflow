"""Sequential checkpoint sweeps with one resident process per local device."""

import argparse
from pathlib import Path
import re
import sys
import uuid

from evaluation.outputs import writable_output_path
from evaluation.vqa.core import runner
from evaluation.vqa.core.manifest import canonical_json, dataset, dataset_roots

RESERVED_LABELS = {"nodes", "sweep.json", "sweep_summary.json", "sweep_summary.md"}


def checkpoint_specs(checkpoints, checkpoints_file):
    if checkpoints_file:
        path = Path(checkpoints_file).expanduser().resolve()
        values = runner.read_json(path)
        if not isinstance(values, list) or not values:
            raise ValueError("--checkpoints-file must contain a nonempty JSON array")
        base = path.parent
    else:
        values, base = checkpoints or [None], Path.cwd()
    specs = []
    for value in values:
        if value is None and not checkpoints_file:
            specs.append((None, None))
            continue
        if not isinstance(value, str) or not value:
            raise ValueError("specify each checkpoint as a path or label=path")
        label, separator, target = value.partition("=")
        if not separator or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", label):
            label, target = None, value
        specs.append((label, str(runner.resolve_path(target, base))))
    return specs


def profile_entries(specs, load):
    entries = {}
    for label, path in specs:
        profile = load(path)
        checkpoint = Path(profile["config"]["checkpoint"])
        label = label or (checkpoint.name if profile["model"] == "juice_release" else checkpoint.stem)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", label) or label in RESERVED_LABELS or label in entries:
            raise ValueError(f"unsafe or duplicate checkpoint label {label!r}; use label=path")
        entries[label] = profile
    return entries


def sweep_definition(entries):
    return {"version": 1, "checkpoints": [
        {"label": label, "checkpoint": profile["config"]["checkpoint"],
         "weights": profile["config"]["weights"], "benchmarks": profile["benchmarks"],
         "suite": profile.get("suite")}
        for label, profile in entries.items()]}


def sweep_path(root, *parts):
    child = root.joinpath(*parts)
    if child.resolve() != child:
        raise ValueError(f"sweep output must not follow symlinks: {child}")
    return child


def prepared_runs(entries, root, chunk_size):
    from evaluation.vqa.core.probes import local_tokenizer

    data_cache, tokenizers = {}, {}
    for label, profile in entries.items():
        data = {}
        for name in profile["benchmarks"]:
            key = (name, *dataset_roots(profile, name))
            if key not in data_cache:
                data_cache[key] = dataset(profile, name)
            data[name] = data_cache[key]
        t5_dir = profile["config"]["t5_dir"]
        if t5_dir not in tokenizers:
            tokenizers[t5_dir] = local_tokenizer(t5_dir)
        candidate, data = runner.freeze_run(profile, root / label, chunk_size, data=data,
                                            tokenizer=tokenizers[t5_dir])
        yield label, candidate, data


def run_sweep(entries, root, *, stage="all", gpus="auto", num_nodes=1, node_rank=0, resume=False,
              chunk_size=128, attempt_id=None, check_failed=None, expected_gpus=None, expected_protocols=None,
              runtime_dir=None, bundle_dir=None):
    root = writable_output_path(root)
    runner.validate_run(stage, num_nodes, node_rank, chunk_size, root, resume, attempt_id)
    configs = [profile["config"] for profile in entries.values()]
    config = configs[0]
    for other in configs[1:]:
        if any(other[key] != config[key] for key in ("t5_dir", "vision_dir", "device", "rng_mode")):
            raise ValueError("a sweep must use the same device, encoder assets and RNG mode")
    devices = runner.local_devices(config["device"], gpus)
    if expected_gpus is not None and len(devices) != expected_gpus:
        raise ValueError(f"expected {expected_gpus} visible GPUs; got {len(devices)}")
    attempt_id = attempt_id or uuid.uuid4().hex
    definition = sweep_definition(entries)
    manifest = root / "sweep.json"
    attempt = sweep_path(root, "nodes", attempt_id)
    if node_rank == 0:
        if resume and manifest.exists():
            if runner.read_json(manifest) != definition:
                raise ValueError("checkpoint sweep differs from frozen sweep.json")
        else:
            if root.exists() and (not root.is_dir() or any(path.name != "nodes" for path in root.iterdir())):
                raise FileExistsError(f"VQA sweep output already exists: {root}")
            runner.atomic_write(manifest, definition)
        runner.atomic_write(attempt / "ready.json", definition)
    elif runner.wait_for_plan(attempt / "ready.json", check_failed=check_failed) != definition:
        raise ValueError("checkpoint sweep differs across nodes")
    assignments = []
    for label, candidate, data in prepared_runs(entries, root, chunk_size):
        if expected_protocols is not None and protocol_contract(candidate) != expected_protocols[label]:
            raise ValueError(f"{label}: mounted evaluation inputs differ from frozen preflight")
        run_dir = sweep_path(root, label)
        if resume and run_dir.exists():
            original = runner.read_json(run_dir / "run.json")
            runner.check_frozen_run(original, candidate)
            if (run_dir / "COMPLETED.json").is_file():
                validate_completed(run_dir, original, data)
                continue
        resume_child = (_resume_child(attempt, label, node_rank, resume, run_dir, check_failed)
                        if num_nodes > 1 else resume and run_dir.exists())
        plan_dir, plan = runner.prepare_attempt(run_dir, candidate, data, devices, num_nodes, node_rank,
                                                resume_child, attempt_id, check_failed)
        assignments.append({"root": str(run_dir), "plan": str(plan_dir / "plan.json"),
                            "chunks": len(plan["pending"]), "batch": candidate["profile"]["config"]["batch"]})
    ranks = range(node_rank * len(devices), (node_rank + 1) * len(devices))
    workers = [(rank, device) for rank, device in zip(ranks, devices)
               if any(rank < job["chunks"] for job in assignments)]
    if workers:
        worker_plan = attempt / f"workers_{node_rank}.json"
        runner.atomic_write(worker_plan, assignments)
        worker_config = {**config, "output_root": str(root), "runtime_dir": runtime_dir, "bundle_dir": bundle_dir}
        runner.launch_residents(attempt, workers, worker_config, lambda rank, device: [
            sys.executable, "-m", "evaluation.vqa.core.sweep", str(worker_plan), str(rank), device], check_failed)
    if stage == "all":
        score_sweep(root)
    return root


def protocol_contract(run):
    return {key: run[key] for key in ("model_identity", "eval_identity")}


def _resume_child(attempt, label, node_rank, resume, run_dir, check_failed):
    if not resume:
        return False
    decision = attempt / f"resume_{label}.json"
    if node_rank == 0:
        runner.atomic_write(decision, run_dir.exists())
    return runner.wait_for_plan(decision, check_failed=check_failed)


def validate_completed(root, run, data):
    chunks = runner.campaign_chunks(run, data)
    complete = runner.completed_chunks(root, run, chunks, data)
    marker = runner.read_json(root / "COMPLETED.json")
    summary = runner.read_json(root / "summary.json")
    if (len(complete) != len(chunks) or summary != marker["summary"] or not summary["complete"]
            or marker["benchmarks"] != run["profile"]["benchmarks"]):
        raise ValueError(f"incomplete sweep result marked completed: {root}")


def score_sweep(root):
    root = writable_output_path(root)
    results = {}
    for entry in runner.read_json(root / "sweep.json")["checkpoints"]:
        label = entry["label"]
        run_dir = sweep_path(root, label)
        if not (run_dir / "COMPLETED.json").exists():
            runner.score_run(run_dir)
        run = runner.read_json(run_dir / "run.json")
        results[label] = {**entry, "model_identity": run["model_identity"], "eval_identity": run["eval_identity"],
                          "benchmarks": runner.read_json(run_dir / "summary.json")["benchmarks"]}
    names = list(dict.fromkeys(name for result in results.values() for name in result["benchmarks"]))
    comparable = all(len({canonical_json(result["eval_identity"].get(name)) for result in results.values()}) == 1
                     for name in names)
    suites = list(dict.fromkeys(result["suite"] for result in results.values() if result.get("suite")))
    report = {"checkpoints": results, "protocols_match": comparable, "benchmark_order": names, "suites": suites}
    runner.atomic_write(root / "sweep_summary.json", report)
    heading = "Protocols match." if comparable else "Protocols differ; rows are not controlled model comparisons."
    lines = ["# VQA Checkpoint Sweep", "", heading, "", *(["Suite: " + ", ".join(suites), ""] if suites else []),
             "| Checkpoint | " + " | ".join(names) + " |",
             "| --- | " + " | ".join("---" for name in names) + " |"]
    for label, result in results.items():
        cells = []
        for name in names:
            metric = result["benchmarks"].get(name, {})
            value = metric.get("value")
            cells.append("—" if value is None else " / ".join(f"{key}: {score:.2f}" for key, score in value.items())
                         if isinstance(value, dict) else f"{100 * value:.2f}%")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    runner.atomic_text(root / "sweep_summary.md", "\n".join(lines) + "\n")
    return root


class FrozenComponents:
    def __init__(self, device):
        self.device = device
        self.cache = {}

    def _load(self, kind, key, build):
        identity = kind, key
        if identity not in self.cache:
            self.cache[identity] = build().to(self.device).eval().requires_grad_(False)
        return self.cache[identity]

    def text(self, canvas):
        from juice.model.representations import T5TextEncoder

        return self._load("text", canvas, lambda: T5TextEncoder(canvas=canvas))

    def vision(self, space):
        from juice.model.representations import build_image_encoder

        return self._load("vision", space, lambda: build_image_encoder(space))

    def head(self, path):
        from juice.model.heads import ParallelTextHead

        return self._load("head", path, lambda: ParallelTextHead.from_folder(path))


def sweep_worker(jobs, rank, device):
    import torch

    if device.startswith("cuda:"):
        torch.cuda.set_device(device)
    cache = FrozenComponents(device)
    for job in jobs:
        if rank >= job["chunks"]:
            continue
        root = Path(job["root"])
        if runner.read_json(root / "run.json")["profile"]["config"]["rng_mode"] == "per_question_v1":
            torch.use_deterministic_algorithms(True)
        runner.worker(root, Path(job["plan"]), rank, device, job["batch"], frozen_components=cache)
        if device.startswith("cuda:"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Internal resident VQA sweep worker")
    parser.add_argument("plan", type=Path)
    parser.add_argument("rank", type=int)
    parser.add_argument("device")
    args = parser.parse_args()
    sweep_worker(runner.read_json(args.plan), args.rank, args.device)
