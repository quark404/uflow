"""VQA profile orchestration, protocol routing and batched inference."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import uuid

import yaml
from PIL import Image

from evaluation.outputs import writable_output_path
from evaluation.vqa import inference_identity
from evaluation.vqa.core.manifest import (
    DEFAULT_CANVAS_BUCKETS, RNG_MODES, bundle_profile, dataset, dataset_roots, evaluation_identity, model_identity,
    question_seed, work_chunks,
)
from evaluation.vqa.core.registry import BENCHMARKS, FULL_PROBE_COUNTS, REFERENCE_COMMIT, get_benchmark, select_benchmarks

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/environment.yaml"
CONFIG_KEYS = {"version", "source_root", "output_root", "t5_dir", "vision_dir", "text_head",
               "checkpoint", "weights", "device", "batch", "steps", "seed", "cfg_scale"}


def load_config(path=DEFAULT_CONFIG):
    config = yaml.safe_load(Path(path).read_text())
    if not isinstance(config, dict) or set(config) != CONFIG_KEYS or config["version"] != 1:
        raise ValueError("use the complete version-1 VQA environment configuration")
    for field in ("source_root", "output_root", "t5_dir", "vision_dir", "text_head"):
        if not isinstance(config[field], str) or not config[field]:
            raise ValueError(f"{field} requires an explicit path")
        value = Path(os.path.expandvars(config[field])).expanduser()
        config[field] = str((Path(__file__).resolve().parents[3] / value).absolute() if not value.is_absolute() else value)
    writable_output_path(config["output_root"])
    return config


def runtime_environment(config):
    environment = dict(os.environ)
    runtime = Path(config.get("runtime_dir") or Path(config["output_root"]) / ".runtime")
    environment.update(JUICE_T5_DIR=config["t5_dir"], JUICE_SIGLIP2_DIR=config["vision_dir"],
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
                       HF_HOME=str(runtime / "huggingface"), TORCH_HOME=str(runtime / "torch"),
                       XDG_CACHE_HOME=str(runtime / "cache"), TMPDIR=str(runtime / "tmp"))
    if config.get("bundle_dir"):
        environment["UFLOW_VQA_BUNDLE_ROOT"] = config["bundle_dir"]
    return environment


def summarize(root, names):
    results, versions = {}, set()
    for name in names:
        path = Path(root) / "metrics" / f"{name}.json"
        if not path.is_file():
            results[name] = {"status": "not_scored", "value": None}
            continue
        metrics = json.loads(path.read_text())
        if metrics.get("category") != "vqa" or metrics.get("bench") != name:
            raise ValueError("summary contains another benchmark or non-VQA result")
        metadata = metrics.get("inference", {})
        versions.add(json.dumps(metrics["model_identity"], sort_keys=True) if "model_identity" in metrics
                     else inference_identity(metadata))
        value = get_benchmark(name).summary_value(metrics)
        results[name] = {"status": "scored", "metric": BENCHMARKS[name]["metric"], "value": value,
                         "full_set_accuracy": metrics.get("full_set_accuracy")}
        for field in ("protocol_scope", "by_canvas_bucket"):
            if field in metrics:
                results[name][field] = metrics[field]
        if get_benchmark(name).native_probe:
            results[name].update({field: metrics[field] for field in
                                  ("per_category", "per_group", "per_relation", "per_l2_category") if field in metrics})
        if "accuracy" in metrics:
            results[name]["value_percent"] = 100 * metrics["accuracy"]
            if metrics.get("full_set_accuracy") is not None:
                results[name]["full_set_accuracy_percent"] = 100 * metrics["full_set_accuracy"]
    if len(versions) > 1:
        raise ValueError("do not summarize different model or inference versions as one evaluation run")
    return {"reference_commit": REFERENCE_COMMIT, "benchmarks": results,
            "complete": all(result["status"] == "scored" for result in results.values())}


DEFAULT_PROFILE = Path(__file__).resolve().parents[1] / "configs/uflow.yaml"
PROFILE_KEYS = {"version", "model", "name", "environment", "checkpoint", "benchmarks",
                "probe_root", "image_root", "inference"}
INFERENCE_KEYS = {"weights", "device", "batch", "steps", "seed", "cfg_scale"}


def resolve_path(value, parent):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("configuration paths must be nonempty strings")
    path = Path(os.path.expandvars(value)).expanduser()
    return (parent / path).absolute() if not path.is_absolute() else path


def load_profile(path=DEFAULT_PROFILE, *, checkpoint=None, result_root=None, device=None, batch=None,
                 bench=None, probe_root=None, image_root=None, weights=None, append_short_answer=None,
                 rng_mode=None, new_probe_root=None, full_probe_root=None, canvas_policy=None, canvas_buckets=None,
                 canvas_auto_extend=None):
    path = Path(path).resolve()
    profile = yaml.safe_load(path.read_text())
    if (not isinstance(profile, dict) or set(profile) - {"new_probe_root", "full_probe_root"} != PROFILE_KEYS
            or profile["version"] != 1):
        raise ValueError("use the complete version-1 VQA run profile")
    if profile["model"] not in ("uflow", "juice_release"):
        raise ValueError("model must select uflow or juice_release")
    if not isinstance(profile["name"], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", profile["name"]):
        raise ValueError("profile name must be a simple run label, not a path")
    names = select_benchmarks(bench) if bench is not None else profile["benchmarks"]
    if (not isinstance(names, list) or not names or any(not isinstance(name, str) for name in names)
            or len(set(names)) != len(names)
            or any(name not in BENCHMARKS for name in names)):
        raise ValueError("select unique, locally scored benchmark names; VQAv2 supports only vqav2_n1000")
    inference = profile["inference"]
    if (not isinstance(inference, dict)
            or set(inference) - {"append_short_answer", "rng_mode", "canvas_policy", "canvas_buckets",
                                 "canvas_auto_extend"} != INFERENCE_KEYS):
        raise ValueError("specify weights, device, batch, steps, seed and cfg_scale")
    profile_short_answer = inference.get("append_short_answer", False)
    if type(profile_short_answer) is not bool:
        raise ValueError("append_short_answer must be a boolean")
    config = load_config(resolve_path(profile["environment"], path.parent))
    config.update(inference)
    config["append_short_answer"] = profile_short_answer if append_short_answer is None else append_short_answer
    selected_rng = rng_mode if rng_mode is not None else inference.get("rng_mode")
    policy = canvas_policy if canvas_policy is not None else inference.get(
        "canvas_policy", "legacy_128" if selected_rng == "legacy_batch_offset" else "bucket")
    if not isinstance(policy, str) or not re.fullmatch(r"bucket|legacy_128|fixed:[1-9][0-9]*", policy):
        raise ValueError("canvas_policy must be bucket, legacy_128 or fixed:<positive integer>")
    config["canvas_policy"] = policy
    bounds = canvas_buckets if canvas_buckets is not None else inference.get("canvas_buckets", DEFAULT_CANVAS_BUCKETS)
    if isinstance(bounds, str):
        bounds = [int(value) for value in bounds.split(",")] if re.fullmatch(r"\d+(,\d+)*", bounds) else []
    if (not isinstance(bounds, (list, tuple)) or not bounds
            or any(type(value) is not int or value <= 0 for value in bounds)
            or list(bounds) != sorted(set(bounds))):
        raise ValueError("canvas_buckets must contain strictly increasing positive integers")
    config["canvas_buckets"] = list(bounds)
    extend = inference.get("canvas_auto_extend", False) if canvas_auto_extend is None else canvas_auto_extend
    if type(extend) is not bool or (extend and policy != "bucket"):
        raise ValueError("canvas_auto_extend must be boolean and can only be enabled with bucket policy")
    config["canvas_auto_extend"] = extend
    config["rng_mode"] = selected_rng if selected_rng is not None else (
        "legacy_batch_offset" if policy == "legacy_128" else "per_question_v1")
    if config["rng_mode"] not in RNG_MODES:
        raise ValueError(f"rng_mode must be one of {RNG_MODES}")
    if config["rng_mode"] == "legacy_batch_offset" and policy != "legacy_128":
        raise ValueError("legacy_batch_offset requires canvas_policy=legacy_128 to preserve shard-order RNG")
    if device is not None:
        config["device"] = device
    if batch is not None:
        config["batch"] = batch
    if weights is not None:
        config["weights"] = weights
    if any(type(config[field]) is not int or config[field] <= 0 for field in ("batch", "steps")):
        raise ValueError("batch and steps must be positive integers")
    if type(config["seed"]) is not int or config["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not isinstance(config["device"], str) or not config["device"].strip():
        raise ValueError("device must be an explicit device string")
    if config["weights"] not in ("model", "ema", "ema_fast") or (
            config["cfg_scale"] is not None and
            (not isinstance(config["cfg_scale"], (int, float)) or not math.isfinite(config["cfg_scale"])
             or config["cfg_scale"] <= 0)):
        raise ValueError("select checkpoint weights and a positive cfg_scale or null")
    selected_checkpoint = checkpoint if checkpoint is not None else profile["checkpoint"]
    if selected_checkpoint is None:
        raise ValueError("set --checkpoint to a completed checkpoint visible on this machine/container")
    config["checkpoint"] = str(resolve_path(selected_checkpoint, Path.cwd() if checkpoint is not None else path.parent))
    default_root = Path(__file__).resolve().parents[2] / ".result/vqa"
    root = writable_output_path(result_root or os.environ.get("UFLOW_EVAL_RESULT_ROOT") or default_root)
    native_root = (resolve_path(os.fspath(new_probe_root), Path.cwd()) if new_probe_root is not None
                   else resolve_path(profile["new_probe_root"], path.parent) if "new_probe_root" in profile
                   else default_root / "prepared/phase2_v1")
    full_root = (resolve_path(os.fspath(full_probe_root), Path.cwd()) if full_probe_root is not None
                 else resolve_path(profile["full_probe_root"], path.parent) if "full_probe_root" in profile else None)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_root = root / profile["name"] / Path(config["checkpoint"]).stem / f"{stamp}_{uuid.uuid4().hex[:8]}"
    config["output_root"] = str(run_root)
    return {"profile": str(path), "model": profile["model"], "name": profile["name"],
            "config": config, "benchmarks": names,
            "new_probe_root": str(native_root),
            "full_probe_root": str(full_root) if full_root is not None else None,
            "probe_root": str(resolve_path(probe_root, Path.cwd()) if probe_root is not None
                              else resolve_path(profile["probe_root"], path.parent)),
            "image_root": str(resolve_path(image_root, Path.cwd()) if image_root is not None
                              else resolve_path(profile["image_root"], path.parent))}


def check_inputs(profile):
    config = profile["config"]
    checkpoint = Path(config["checkpoint"])
    required = ([checkpoint / "config.json", checkpoint / "model.safetensors"]
                if profile["model"] == "juice_release" else [checkpoint])
    legacy = any(not get_benchmark(name).native_probe
                 and not (profile.get("full_probe_root") and name in FULL_PROBE_COUNTS)
                 for name in profile["benchmarks"])
    if legacy and Path(profile["probe_root"]).is_relative_to("/horizon-bucket"):
        marker = Path(profile["probe_root"]).parent / "TRANSFER_COMPLETED.json"
        if not marker.is_file():
            raise FileNotFoundError(f"evaluation inputs are not visible: {marker}")
    for field in ("t5_dir", "vision_dir", "text_head"):
        required.extend(Path(config[field]) / filename for filename in ("config.json", "model.safetensors"))
    image_roots = set()
    for name in profile["benchmarks"]:
        directory, image_root = dataset_roots(profile, name)
        image_roots.add(image_root)
        if (directory / "BUILD_FAILED.json").exists():
            raise ValueError(f"{name} probe preparation failed; build a new validated version before evaluation")
        if not get_benchmark(name).probe_files(directory):
            raise FileNotFoundError(f"evaluation inputs are not visible: no probes in {directory}")
        required.append(directory / "drops.json")
        if get_benchmark(name).requires_annotations:
            required.append(directory / "annotations.json")
    missing = [str(path) for path in required if not path.is_file()]
    missing.extend(str(path) for path in sorted(image_roots) if not Path(path).is_dir())
    if missing:
        raise FileNotFoundError("evaluation inputs are not visible in this environment:\n" + "\n".join(missing))
    if profile["model"] == "juice_release":
        from evaluation.vqa.core.release import validate_release_weights

        validate_release_weights(json.loads((checkpoint / "config.json").read_text()), config["weights"])


def _atomic_output(path, emit):
    path.parent.mkdir(parents=True, exist_ok=True)
    output = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary = Path(output.name)
    try:
        with output:
            emit(output)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write(path, payload, *, jsonl=False):
    def emit(output):
        if jsonl:
            for row in payload:
                output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        else:
            json.dump(payload, output, ensure_ascii=False, allow_nan=False, indent=2)
            output.write("\n")

    _atomic_output(path, emit)


def atomic_text(path, text):
    _atomic_output(path, lambda output: output.write(text))


def read_json(path):
    return json.loads(path.read_text())


def slot_items(chunk, datasets, layout=None):
    name = chunk["benchmark"]
    items = datasets[name]["items"]
    indices = chunk["indices"] if "indices" in chunk else range(chunk["start"], chunk["stop"])
    if not layout:
        return [items[index] for index in indices]
    return [{**items[index], "prompt_tokens": layout[name][index][0], "canvas_bucket": layout[name][index][1]}
            for index in indices]


def campaign_chunks(run, datasets):
    config, names = run["profile"]["config"], run["profile"]["benchmarks"]
    return work_chunks(names, datasets, run["chunk_size"], config["rng_mode"], run.get("canvas_layout"),
                       run["eval_identity"][names[0]].get("canvas_policy"))


def chunk_path(root, chunk_id):
    return root / "chunks" / f"{chunk_id:06d}.json"


def receipt_identity(run, chunk):
    return {"chunk": chunk, "eval_identity": run["eval_identity"][chunk["benchmark"]],
            "model_identity": run["model_identity"]}


def completed_chunks(root, run, chunks, datasets):
    expected = {chunk_path(root, chunk["id"]): chunk for chunk in chunks}
    complete = {}
    for path in sorted((root / "chunks").glob("*.json")):
        if path not in expected:
            raise ValueError(f"unexpected VQA chunk: {path}")
        chunk = expected[path]
        receipt = read_json(path)
        if any(receipt.get(key) != value for key, value in receipt_identity(run, chunk).items()):
            raise ValueError(f"dirty VQA chunk {path}: chunk, eval_identity or model_identity mismatch")
        rows = receipt["rows"]
        items = slot_items(chunk, datasets, run.get("canvas_layout"))
        keys = ("question_id", "prompt_tokens", "canvas_bucket") if "canvas_layout" in run else ("question_id",)
        if (len(rows) != len(items) or any(row.get(key) != item[key] for row, item in zip(rows, items) for key in keys)
                or any(not isinstance(row.get("answer"), str) for row in rows)):
            raise ValueError(f"dirty VQA chunk {path}: incomplete or invalid answers")
        complete[chunk["id"]] = rows
    return complete


def score_run(run_dir):
    from evaluation.vqa.core.metrics import question_records, score_rows

    root = writable_output_path(run_dir)
    if (root / "COMPLETED.json").exists():
        raise FileExistsError(f"VQA run already completed: {root}")
    run = read_json(root / "run.json")
    profile = run["profile"]
    config, names = profile["config"], profile["benchmarks"]
    data = {name: dataset(profile, name) for name in names}
    for name in names:
        identity = run["eval_identity"][name]
        if evaluation_identity(name, data[name], config, identity["cfg_scale"], run["model_identity"]) != identity:
            raise ValueError(f"{name}: frozen scoring inputs or eval_identity changed")
    chunks = campaign_chunks(run, data)
    complete = completed_chunks(root, run, chunks, data)
    missing = [chunk["id"] for chunk in chunks if chunk["id"] not in complete]
    if missing:
        raise ValueError(f"missing {len(missing)} of {len(chunks)} VQA chunks; first IDs: {missing[:10]}")
    rows_by_bench = {name: [] for name in names}
    for chunk in chunks:
        rows_by_bench[chunk["benchmark"]].extend(complete[chunk["id"]])
    for name in names:
        benchmark, rows = get_benchmark(name), rows_by_bench[name]
        records = list(question_records(benchmark, data[name], rows))
        metrics = score_rows(benchmark, data[name], rows, records=records)
        atomic_write(root / "answers" / f"{name}.jsonl", rows, jsonl=True)
        atomic_write(root / "records" / f"{name}.jsonl", records, jsonl=True)
        atomic_write(root / "metrics" / f"{name}.json", {"category": "vqa", "bench": name, **metrics,
                     "eval_identity": run["eval_identity"][name], "model_identity": run["model_identity"]})
    report = summarize(root, names)
    atomic_write(root / "summary.json", report)
    atomic_write(root / "COMPLETED.json", {"benchmarks": names, "summary": report})
    return root


def local_devices(device, gpus):
    if device == "cpu":
        if gpus != "auto":
            raise ValueError("--device cpu uses exactly one worker per node; leave --gpus auto")
        return ["cpu"]
    import torch

    count = torch.cuda.device_count()
    if gpus == "auto":
        indexes = [int(device.split(":")[1])] if device.startswith("cuda:") else list(range(count))
    else:
        indexes = [int(index) for index in gpus.split(",")]
    if (not indexes or len(set(indexes)) != len(indexes) or any(not 0 <= index < count for index in indexes)
            or device not in ("cuda", *(f"cuda:{index}" for index in indexes))
            or (device != "cuda" and len(indexes) != 1)):
        raise ValueError("select nonempty, unique GPU ordinals within the visible CUDA device list")
    return [f"cuda:{index}" for index in indexes]


def launch_workers(root, attempt, ranks, devices, batch, config):
    launch_residents(attempt, zip(ranks, devices), config, lambda rank, device: [
        sys.executable, "-m", "evaluation.vqa.core.runner", "--worker",
        str(root), str(attempt / "plan.json"), str(rank), device, str(batch)])


def launch_residents(attempt, workers, config, command_for, check_failed=None):
    environment = runtime_environment(config)
    if config["rng_mode"] == "per_question_v1":
        environment["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    for key in ("HF_HOME", "TORCH_HOME", "XDG_CACHE_HOME", "TMPDIR"):
        Path(environment[key]).mkdir(parents=True, exist_ok=True)
    processes = {}
    try:
        for rank, device in workers:
            log_path = attempt / f"worker-{rank:04d}.log"
            with log_path.open("x") as log:
                processes[subprocess.Popen(command_for(rank, device), env=environment, stdout=log,
                                           stderr=subprocess.STDOUT)] = log_path
        while processes:
            if check_failed is not None:
                check_failed()
            for process, log_path in list(processes.items()):
                code = process.poll()
                if code is not None:
                    del processes[process]
                    if code:
                        raise RuntimeError(f"VQA worker exited with {code}; see {log_path}")
            if processes:
                time.sleep(.2)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def wait_for_plan(path, timeout=600, check_failed=None):
    deadline = time.monotonic() + timeout
    while not path.is_file():
        if check_failed is not None:
            check_failed()
        if time.monotonic() >= deadline:
            raise TimeoutError(f"rank 0 did not publish VQA attempt plan: {path}")
        time.sleep(.25)
    return read_json(path)


def validate_run(stage, num_nodes, node_rank, chunk_size, run_dir, resume, attempt_id):
    if (num_nodes < 1 or not 0 <= node_rank < num_nodes or chunk_size < 1
            or stage not in ("all", "infer") or (num_nodes > 1 and stage != "infer")):
        raise ValueError("use positive chunk size, a valid node rank, and --stage infer on every multi-node worker")
    if (resume or num_nodes > 1) and not run_dir:
        raise ValueError("--resume and multi-node inference require an explicit shared --run-dir")
    if (num_nodes > 1 and not attempt_id) or (attempt_id and not re.fullmatch(r"[A-Za-z0-9_-]+", attempt_id)):
        raise ValueError("multi-node inference needs a fresh shared --attempt-id (letters, digits, _ or -)")


def run_profile(profile, *, dry_run=False, run_dir=None, stage="all", gpus="auto", num_nodes=1,
                node_rank=0, resume=False, chunk_size=128, attempt_id=None):
    config = profile["config"]
    root = writable_output_path(run_dir or config["output_root"])
    validate_run(stage, num_nodes, node_rank, chunk_size, run_dir, resume, attempt_id)
    if dry_run:
        print(json.dumps({"result_dir": str(root), "profile": profile, "stage": stage, "gpus": gpus,
                          "num_nodes": num_nodes, "node_rank": node_rank, "chunk_size": chunk_size,
                          "resume": resume, "attempt_id": attempt_id}, indent=2, ensure_ascii=False))
        return root
    candidate, data = freeze_run(profile, root, chunk_size)
    devices = local_devices(config["device"], gpus)
    attempt, plan = prepare_attempt(root, candidate, data, devices, num_nodes, node_rank,
                                    resume, attempt_id or uuid.uuid4().hex)
    world_size = num_nodes * len(devices)
    ranks = range(node_rank * len(devices), (node_rank + 1) * len(devices))
    print(f"VQA result directory: {root}; {len(plan['pending'])} pending chunks; ranks {list(ranks)}/{world_size}",
          flush=True)
    try:
        active = [(rank, device) for rank, device in zip(ranks, devices) if rank < len(plan["pending"])]
        if active:
            active_ranks, active_devices = zip(*active)
            launch_workers(root, attempt, active_ranks, active_devices, config["batch"],
                           candidate["profile"]["config"])
        if stage == "all":
            score_run(root)
    except Exception as error:
        atomic_write(attempt / f"failed-node-{node_rank}.json", {"error": str(error)})
        raise
    return root


def freeze_run(profile, root, chunk_size, *, data=None, tokenizer=None):
    from evaluation.vqa.core.probes import local_tokenizer, plan_canvas_layout

    check_inputs(profile)
    identities, cfg_scale = model_identity(profile)
    config, names = profile["config"], profile["benchmarks"]
    if data is None:
        data = {name: dataset(profile, name) for name in names}
    if tokenizer is None:
        tokenizer = local_tokenizer(config["t5_dir"])
    layout = plan_canvas_layout(tokenizer, data, identities, config)
    eval_ids = {name: evaluation_identity(name, data[name], config, cfg_scale, identities) for name in names}
    frozen = {**profile, "config": {**config, "output_root": str(root)}}
    return {"version": 1, "profile": frozen, "chunk_size": chunk_size, "eval_identity": eval_ids,
            "model_identity": identities, "canvas_layout": layout}, data


def check_frozen_run(run, candidate):
    profile, original = candidate["profile"], run["profile"]
    names = profile["benchmarks"]
    portable = profile.get("portable_probe_roots", {})
    old_portable = original.get("portable_probe_roots", {})
    if (original["benchmarks"] != names
            or any(run.get(key) != candidate[key] for key in ("eval_identity", "model_identity", "canvas_layout"))
            or portable != old_portable
            or any(dataset_roots(original, name) != dataset_roots(profile, name) and name not in portable
                   for name in names)):
        raise ValueError("run configuration differs from frozen benchmark, eval_identity or model_identity")
    if original["config"]["batch"] != profile["config"]["batch"]:
        raise ValueError("--batch must match the frozen run to preserve forward batch shapes")


def prepare_attempt(root, candidate, data, devices, num_nodes, node_rank, resume, attempt_id, check_failed=None):
    attempt = root / "attempts" / attempt_id
    plan_path = attempt / "plan.json"
    if (root / "COMPLETED.json").exists():
        raise FileExistsError(f"VQA run already completed: {root}")
    expected = {"num_nodes": num_nodes, "local_workers": len(devices), "resume": resume,
                "device_type": devices[0].split(":")[0]}
    if node_rank == 0:
        if not resume:
            root.mkdir(parents=True, exist_ok=False)
            atomic_write(root / "run.json", candidate)
        run = read_json(root / "run.json")
        check_frozen_run(run, candidate)
        if resume and any(dataset_roots(run["profile"], name) != dataset_roots(candidate["profile"], name)
                          for name in candidate["profile"]["benchmarks"]):
            run["profile"] = candidate["profile"]
            atomic_write(root / "run.json", run)
        chunks = campaign_chunks(run, data)
        complete = completed_chunks(root, run, chunks, data)
        attempt.mkdir(parents=True, exist_ok=False)
        plan = {**expected, "pending": [chunk for chunk in chunks if chunk["id"] not in complete]}
        atomic_write(plan_path, plan)
    else:
        plan = wait_for_plan(plan_path, check_failed=check_failed)
        check_frozen_run(read_json(root / "run.json"), candidate)
    if any(plan[key] != value for key, value in expected.items()):
        raise ValueError("all nodes in an attempt must use the same local worker count, device type and resume mode")
    return attempt, plan


def load_policy(profile, device, *, frozen_components=None):
    config = profile["config"]
    if profile["model"] == "juice_release":
        from evaluation.vqa.core.release import ReleasePolicy

        loader = ReleasePolicy.from_folder
    else:
        from juice.model.inference import CheckpointPolicy

        loader = CheckpointPolicy.from_checkpoint
    options = {} if frozen_components is None else {"frozen_components": frozen_components}
    return loader(config["checkpoint"], device=device, weights=config["weights"], steps=config["steps"],
                  seed=config["seed"], text_head=config["text_head"], cfg_scale=config["cfg_scale"], **options)


def worker(root, plan_path, rank, device, batch, *, frozen_components=None):
    run, plan = read_json(root / "run.json"), read_json(plan_path)
    world_size = plan["num_nodes"] * plan["local_workers"]
    pending = plan["pending"][rank::world_size]
    if not pending:
        return
    profile = run["profile"]
    config = profile["config"]
    if bundle := os.environ.get("UFLOW_VQA_BUNDLE_ROOT"):
        profile = bundle_profile(profile, bundle)
    datasets = {name: dataset(profile, name) for name in dict.fromkeys(chunk["benchmark"] for chunk in pending)}
    for name, data in datasets.items():
        identity = run["eval_identity"][name]
        if evaluation_identity(name, data, config, identity["cfg_scale"], run["model_identity"]) != identity:
            raise ValueError(f"{name}: worker's probe does not match frozen eval_identity")
    options = {} if frozen_components is None else {"frozen_components": frozen_components}
    policy = load_policy(profile, device, **options)
    metadata = policy.vqa_metadata
    expected_model = run["model_identity"]
    mode = "joint_qa" if metadata["protocol"] == "juice_pre_joint_qa_v1" else "separate_v1"
    if (mode != expected_model["architecture_mode"]
            or any(metadata[key] != expected_model[key] for key in ("text_canvas", "answer_window"))
            or any(metadata["cfg_scale"] != run["eval_identity"][name]["cfg_scale"] for name in datasets)):
        raise ValueError("loaded sampler does not match the frozen model or eval_identity")
    for chunk in pending:
        name, chunk_id = chunk["benchmark"], chunk["id"]
        identity = run["eval_identity"][name]
        diagnostics = []
        rows = predict_probe(policy, slot_items(chunk, datasets, run.get("canvas_layout")),
                             datasets[name]["image_root"], batch, eval_text_canvas=chunk.get("canvas_bucket"),
                             seed=identity["seed"], rng_mode=identity["rng_mode"], benchmark=get_benchmark(name),
                             append_short_answer=identity["prompt_policy"]["append_short_answer"],
                             diagnostics=diagnostics)
        path = chunk_path(root, chunk_id)
        if path.exists():
            raise FileExistsError(f"work chunk already committed: {path}")
        atomic_write(path, {**receipt_identity(run, chunk), "rows": [
            {**detail, **row} for row, detail in zip(rows, diagnostics)]})
        print(json.dumps({"event": "vqa_chunk_completed", "rank": rank, "chunk": chunk_id,
                          "benchmark": name, "answered": len(rows)}), flush=True)


def predict_probe(policy, items, image_root, batch_size, *, seed=None, skip_batches=0, max_batches=0,
                  progress=None, diagnostics=None, benchmark=None, append_short_answer=False,
                  rng_mode="legacy_batch_offset", eval_text_canvas=None):
    rows = []
    starts = list(range(0, len(items), batch_size))[skip_batches:]
    if max_batches:
        starts = starts[:max_batches]
    for start in starts:
        batch = items[start:start + batch_size]
        images = []
        try:
            for item in batch:
                with Image.open(Path(image_root) / item["image_file"]) as source:
                    rgb = source.convert("RGB")
                    if item.get("image_geometry") == "full_frame":
                        with rgb:
                            side = max(rgb.size)
                            images.append(rgb.resize((side, side), Image.Resampling.BICUBIC))
                    else:
                        images.append(rgb)
            questions = ([benchmark.format_prompt(item, append_short_answer=append_short_answer) for item in batch]
                         if benchmark else [item["question"] for item in batch])
            details = []
            options = {} if diagnostics is None else {"diagnostics": details}
            if eval_text_canvas is not None:
                options["eval_text_canvas"] = eval_text_canvas
            if rng_mode == "per_question_v1":
                options["question_seeds"] = [question_seed(seed, benchmark.key, item["question_id"]) for item in batch]
            elif seed is not None and hasattr(policy, "generator"):
                policy.generator.manual_seed(seed + start)
            answers = policy.answer(images, questions, **options)
            if diagnostics is not None:
                if len(details) != len(batch):
                    raise ValueError("VQA diagnostics must cover every question")
                diagnostics.extend({"question_id": item["question_id"], **detail}
                                   for item, detail in zip(batch, details))
            if len(answers) != len(batch):
                raise ValueError("VQA policy did not answer every question")
            rows.extend({"question_id": item["question_id"], "answer": answer,
                         **{key: item[key] for key in ("prompt_tokens", "canvas_bucket") if key in item}}
                        for item, answer in zip(batch, answers))
            if progress is not None:
                progress(len(rows), len(items))
        finally:
            for image in images:
                image.close()
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Internal resident VQA worker; use evaluation.vqa.run")
    parser.add_argument("--worker", nargs=5, required=True, metavar=("ROOT", "PLAN", "RANK", "DEVICE", "BATCH"))
    root, plan, rank, device, batch = parser.parse_args().worker
    import torch

    if device.startswith("cuda:"):
        torch.cuda.set_device(device)
    if read_json(Path(root) / "run.json")["profile"]["config"]["rng_mode"] == "per_question_v1":
        torch.use_deterministic_algorithms(True)
    worker(Path(root), Path(plan), int(rank), device, int(batch))
