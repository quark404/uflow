"""VQA profile orchestration, protocol routing and batched inference."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
import uuid

import yaml
from PIL import Image

from evaluation.outputs import new_output, writable_output_path
from evaluation.vqa import inference_identity
from evaluation.vqa.core.registry import BENCHMARKS, REFERENCE_COMMIT, get_benchmark, select_benchmarks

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
    runtime = Path(config["output_root"]) / ".runtime"
    environment.update(JUICE_T5_DIR=config["t5_dir"], JUICE_SIGLIP2_DIR=config["vision_dir"],
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
                       HF_HOME=str(runtime / "huggingface"), TORCH_HOME=str(runtime / "torch"),
                       XDG_CACHE_HOME=str(runtime / "cache"), TMPDIR=str(runtime / "tmp"))
    return environment


def commands(config, phase, names, *, probe_root=None, image_root=None, include_diagnostics=False,
             model_adapter="uflow"):
    root = Path(config["output_root"])
    probes = Path(probe_root) if probe_root is not None else root / "probes"
    jobs = []
    for name in names:
        definition = BENCHMARKS[name]
        probe_dir = probes / name
        if phase == "run":
            for shard in range(len(definition["shards"])):
                command = [sys.executable, "-m", "evaluation.vqa.core.runner", "--checkpoint", config["checkpoint"],
                           "--model-adapter", model_adapter, "--text-head", config["text_head"], "--probe", str(probe_dir / f"probe_shard{shard}.json"),
                           "--out", str(root / "answers" / name / f"shard{shard}.json"),
                           "--weights", config["weights"], "--device", config["device"],
                           "--batch", str(config["batch"]), "--steps", str(config["steps"]),
                           "--seed", str(config["seed"])]
                if include_diagnostics:
                    command += ["--diagnostics-out", str(root / "diagnostics" / name / f"shard{shard}.json")]
                if config["cfg_scale"] is not None:
                    command += ["--cfg-scale", str(config["cfg_scale"])]
                if config.get("append_short_answer", False):
                    command += ["--append-short-answer"]
                if image_root is not None:
                    command += ["--image-root", str(image_root)]
                jobs.append(command)
        else:
            answer_paths = [root / "answers" / name / f"shard{shard}.json"
                            for shard in range(len(definition["shards"]))]
            command = [sys.executable, "-m", "evaluation.vqa.core.metrics", "--bench", name,
                       "--probe-dir", str(probe_dir), "--answers", *map(str, answer_paths),
                       "--out", str(root / "metrics" / f"{name}.json")]
            if include_diagnostics:
                command += ["--diagnostics", *(str(root / "diagnostics" / name / f"shard{shard}.json")
                                               for shard in range(len(definition["shards"]))),
                            "--jsonl-out", str(root / "answers" / f"{name}.jsonl")]
            jobs.append(command)
    return jobs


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
        versions.add(inference_identity(metadata))
        value = get_benchmark(name).summary_value(metrics)
        results[name] = {"status": "scored", "metric": BENCHMARKS[name]["metric"], "value": value,
                         "full_set_accuracy": metrics.get("full_set_accuracy")}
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
                 bench=None, probe_root=None, image_root=None, weights=None, append_short_answer=None):
    path = Path(path).resolve()
    profile = yaml.safe_load(path.read_text())
    if not isinstance(profile, dict) or set(profile) != PROFILE_KEYS or profile["version"] != 1:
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
    if not isinstance(inference, dict) or set(inference) - {"append_short_answer"} != INFERENCE_KEYS:
        raise ValueError("specify weights, device, batch, steps, seed and cfg_scale")
    profile_short_answer = inference.get("append_short_answer", False)
    if type(profile_short_answer) is not bool:
        raise ValueError("append_short_answer must be a boolean")
    config = load_config(resolve_path(profile["environment"], path.parent))
    config.update(inference)
    config["append_short_answer"] = profile_short_answer if append_short_answer is None else append_short_answer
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
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_root = root / profile["name"] / Path(config["checkpoint"]).stem / f"{stamp}_{uuid.uuid4().hex[:8]}"
    config["output_root"] = str(run_root)
    return {"profile": str(path), "model": profile["model"], "name": profile["name"],
            "config": config, "benchmarks": names,
            "probe_root": str(resolve_path(probe_root, Path.cwd()) if probe_root is not None
                              else resolve_path(profile["probe_root"], path.parent)),
            "image_root": str(resolve_path(image_root, Path.cwd()) if image_root is not None
                              else resolve_path(profile["image_root"], path.parent))}


def run_commands(profile):
    config, names = profile["config"], profile["benchmarks"]
    return (commands(config, "run", names, probe_root=profile["probe_root"],
                     image_root=profile["image_root"], include_diagnostics=True, model_adapter=profile["model"])
            + commands(config, "score", names, probe_root=profile["probe_root"], include_diagnostics=True))


def check_inputs(profile):
    config = profile["config"]
    checkpoint = Path(config["checkpoint"])
    required = ([checkpoint / "config.json", checkpoint / "model.safetensors"]
                if profile["model"] == "juice_release" else [checkpoint])
    probe_root = Path(profile["probe_root"])
    if probe_root.is_relative_to("/horizon-bucket"):
        required.append(probe_root.parent / "TRANSFER_COMPLETED.json")
    for field in ("t5_dir", "vision_dir", "text_head"):
        required.extend(Path(config[field]) / filename for filename in ("config.json", "model.safetensors"))
    for name in profile["benchmarks"]:
        directory = probe_root / name
        if (directory / "BUILD_FAILED.json").exists():
            raise ValueError(f"{name} probe preparation failed; build a new validated version before evaluation")
        required.extend(directory / f"probe_shard{shard}.json" for shard in range(len(BENCHMARKS[name]["shards"])))
        required.append(directory / "drops.json")
        if get_benchmark(name).requires_annotations:
            required.append(directory / "annotations.json")
    missing = [str(path) for path in required if not path.is_file()]
    if not Path(profile["image_root"]).is_dir():
        missing.append(profile["image_root"])
    if missing:
        raise FileNotFoundError("evaluation inputs are not visible in this environment:\n" + "\n".join(missing))
    if profile["model"] == "juice_release":
        from evaluation.vqa.core.release import validate_release_weights

        validate_release_weights(json.loads((checkpoint / "config.json").read_text()), config["weights"])


def write_json(path, payload):
    with new_output(path) as output:
        json.dump(payload, output, indent=2, ensure_ascii=False)
        output.write("\n")


def run_profile(profile, *, dry_run=False):
    jobs = run_commands(profile)
    root = writable_output_path(profile["config"]["output_root"])
    if dry_run:
        print(json.dumps({"result_dir": str(root), "profile": profile}, indent=2, ensure_ascii=False))
        for command in jobs:
            print(shlex.join(command))
        return root
    check_inputs(profile)
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "run.json", {**profile, "commands": jobs})
    environment = runtime_environment(profile["config"])
    for variable in ("HF_HOME", "TORCH_HOME", "XDG_CACHE_HOME", "TMPDIR"):
        Path(environment[variable]).mkdir(parents=True, exist_ok=True)
    print(f"VQA result directory: {root}", flush=True)
    started = time.monotonic()
    try:
        with new_output(root / "run.log") as log:
            for command in jobs:
                rendered = shlex.join(command)
                print(rendered, flush=True)
                log.write(rendered + "\n")
                log.flush()
                with subprocess.Popen(command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, bufsize=1) as process:
                    for line in process.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                        log.flush()
                    returncode = process.wait()
                    if returncode:
                        raise subprocess.CalledProcessError(returncode, command)
        report = summarize(root, profile["benchmarks"])
        if not report["complete"]:
            raise RuntimeError("evaluation finished without all benchmark metrics")
        write_json(root / "summary.json", report)
        write_json(root / "COMPLETED.json", {"elapsed_seconds": round(time.monotonic() - started, 3),
                                            "benchmarks": profile["benchmarks"], "summary": report})
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    except Exception as error:
        write_json(root / "FAILED.json", {"error": str(error), "elapsed_seconds": round(time.monotonic() - started, 3)})
        raise
    return root


def predict_probe(policy, items, image_root, batch_size, *, seed=None, skip_batches=0, max_batches=0,
                  progress=None, diagnostics=None, benchmark=None, append_short_answer=False):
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
                    images.append(source.convert("RGB"))
            if seed is not None and hasattr(policy, "generator"):
                policy.generator.manual_seed(seed + start)
            questions = ([benchmark.format_prompt(item, append_short_answer=append_short_answer) for item in batch]
                         if benchmark else [item["question"] for item in batch])
            if diagnostics is None:
                answers = policy.answer(images, questions)
            else:
                details = []
                answers = policy.answer(images, questions, diagnostics=details)
                if len(details) != len(batch):
                    raise ValueError("VQA diagnostics must cover every question")
                diagnostics.extend({"question_id": item["question_id"], **detail}
                                   for item, detail in zip(batch, details))
            if len(answers) != len(batch):
                raise ValueError("VQA policy did not answer every question")
            rows.extend({"question_id": item["question_id"], "answer": answer}
                        for item, answer in zip(batch, answers))
            if progress is not None:
                progress(len(rows), len(items))
        finally:
            for image in images:
                image.close()
    return rows


def shard_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-adapter", choices=("uflow", "juice_release"), default="uflow")
    parser.add_argument("--text-head", required=True)
    parser.add_argument("--probe", required=True)
    parser.add_argument("--image-root", default="")
    parser.add_argument("--out", required=True)
    parser.add_argument("--diagnostics-out", help="optional generated-state/token/empty-answer evidence")
    parser.add_argument("--weights", choices=("model", "ema", "ema_fast"), default="ema_fast")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cfg-scale", type=float, default=None)
    parser.add_argument("--append-short-answer", action="store_true", help="append the VQAv2 short-answer instruction")
    parser.add_argument("--skip-batches", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=0)
    args = parser.parse_args(argv)
    destination = writable_output_path(args.out)
    if destination.exists():
        raise FileExistsError("choose a new result path; completed prediction JSON is not overwritten")
    if args.diagnostics_out:
        diagnostic_destination = writable_output_path(args.diagnostics_out)
        if diagnostic_destination == destination or diagnostic_destination.exists():
            raise FileExistsError("choose a separate new diagnostics path")
    config = load_config()
    config["output_root"] = str(destination.parent)
    for field, variable in (("t5_dir", "JUICE_T5_DIR"), ("vision_dir", "JUICE_SIGLIP2_DIR")):
        config[field] = os.environ.get(variable) or config[field]
    environment = runtime_environment(config)
    for variable in ("HF_HOME", "TORCH_HOME", "XDG_CACHE_HOME", "TMPDIR"):
        Path(environment[variable]).mkdir(parents=True, exist_ok=True)
    os.environ.update(environment)
    probe_path = Path(args.probe)
    probe = json.loads(probe_path.read_text())
    started = time.monotonic()
    if args.model_adapter == "juice_release":
        from evaluation.vqa.core.release import ReleasePolicy

        policy = ReleasePolicy.from_folder(
            args.checkpoint, device=args.device, weights=args.weights, steps=args.steps,
            seed=args.seed, text_head=args.text_head, cfg_scale=args.cfg_scale)
    else:
        from juice.model.inference import CheckpointPolicy

        policy = CheckpointPolicy.from_checkpoint(
            args.checkpoint, device=args.device, weights=args.weights, steps=args.steps,
            seed=args.seed, text_head=args.text_head, cfg_scale=args.cfg_scale)
    inference_started = time.monotonic()

    def report_progress(answered, total):
        if answered % (args.batch * 25) == 0 or answered == total:
            print(json.dumps({"event": "vqa_progress", "answered": answered, "total": total,
                              "elapsed_seconds": round(time.monotonic() - inference_started, 3)}), flush=True)

    diagnostics = [] if args.diagnostics_out else None
    benchmark = get_benchmark(probe["meta"]["bench"])
    rows = predict_probe(policy, probe["items"], args.image_root, args.batch, seed=args.seed,
                         skip_batches=args.skip_batches, max_batches=args.max_batches, progress=report_progress,
                         diagnostics=diagnostics, benchmark=benchmark, append_short_answer=args.append_short_answer)
    metadata = {"category": "vqa", "checkpoint": args.checkpoint, "weight_variant": args.weights,
                "t5_dir": config["t5_dir"], "vision_dir": config["vision_dir"],
                "text_head": args.text_head, "probe": args.probe, **probe.get("meta", {}),
                "model_adapter": args.model_adapter, **policy.vqa_metadata,
                "text_policy": "reference_inputs_no_extra_oov_filter",
                "append_short_answer": args.append_short_answer,
                "steps": args.steps, "seed": args.seed, "batch": args.batch,
                "skip_batches": args.skip_batches, "max_batches": args.max_batches,
                "n_items": len(probe["items"]), "n_answered": len(rows),
                "model_load_seconds": round(inference_started - started, 3),
                "inference_seconds": round(time.monotonic() - inference_started, 3)}
    with new_output(args.out) as output:
        json.dump({"meta": metadata, "rows": rows}, output, indent=2)
    if args.diagnostics_out:
        with new_output(args.diagnostics_out) as output:
            json.dump({"meta": metadata, "rows": diagnostics}, output, indent=2)


if __name__ == "__main__":
    shard_main()
