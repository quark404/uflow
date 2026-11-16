"""Prepare, run and score the eleven reference benchmarks in the local environment."""

import argparse
import importlib.metadata
import json
import math
import os
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

from evaluation.outputs import new_output, writable_output_path
from evaluation.vqa import inference_identity
from evaluation.vqa.benchmark.registry import BENCHMARKS, REFERENCE_COMMIT, select_benchmarks

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "environment.yaml"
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
    for field in ("batch", "steps"):
        if type(config[field]) is not int or config[field] <= 0:
            raise ValueError(f"{field} must be a positive integer")
    if config["checkpoint"] is not None and not isinstance(config["checkpoint"], str):
        raise ValueError("checkpoint must be a path string or null")
    if not isinstance(config["device"], str) or not config["device"]:
        raise ValueError("device must be an explicit device string")
    if config["weights"] not in ("model", "ema", "ema_fast") or (
            config["cfg_scale"] is not None and
            (not isinstance(config["cfg_scale"], (int, float)) or not math.isfinite(config["cfg_scale"])
             or config["cfg_scale"] <= 0)):
        raise ValueError("select checkpoint weights and a positive cfg_scale or null for checkpoint defaults")
    if type(config["seed"]) is not int or config["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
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


def source_status(config, name):
    definition = BENCHMARKS[name]
    source = Path(config["source_root"]) / definition["source_dir"]
    files = {pattern: sorted(str(path) for path in source.glob(pattern) if path.is_file())
             for pattern in definition["patterns"]}
    images = Path(config["source_root"]) / definition["image_dir"] if definition["image_dir"] else None
    missing = [pattern for pattern, matches in files.items() if not matches]
    if images is not None and not images.is_dir():
        missing.append(str(images))
    if name == "vqav2_n1000" and not (Path(config["source_root"]) / "coco/val2017").is_dir():
        missing.append("coco/val2017")
    return {"source": str(source), "split": definition["split"], "files": files,
            "missing": missing, "source_files_ready": not missing,
            "source_sha256_verified": False}


def doctor(config, names):
    dependencies = {}
    for package in ("torch", "torchvision", "transformers", "pyarrow", "huggingface_hub", "safetensors", "numpy", "pillow"):
        try:
            dependencies[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            dependencies[package] = None
    models = {field: {"path": config[field], "ready": all((Path(config[field]) / name).is_file()
              for name in ("config.json", "model.safetensors"))} for field in ("t5_dir", "vision_dir", "text_head")}
    sources = {name: source_status(config, name) for name in names}
    checkpoint = config["checkpoint"]
    return {"reference_commit": REFERENCE_COMMIT, "dependencies": dependencies, "models": models,
            "checkpoint": checkpoint, "checkpoint_ready": bool(checkpoint and Path(checkpoint).is_file()),
            "sources": sources, "sources_ready": all(source["source_files_ready"] for source in sources.values()),
            "output_root": config["output_root"], "physical_output_root": str(Path(config["output_root"]).resolve()),
            "gpu_inference_started": False}


def commands(config, phase, names, *, probe_root=None, image_root=None):
    select_benchmarks(",".join(names))
    if probe_root is not None and phase not in ("run", "score"):
        raise ValueError("external probe_root is read-only and only used for run/score")
    if image_root is not None and phase != "run":
        raise ValueError("image_root is only used for inference")
    root, source_root = Path(config["output_root"]), Path(config["source_root"])
    probes = Path(probe_root) if probe_root is not None else root / "probes"
    jobs = []
    for name in names:
        definition = BENCHMARKS[name]
        probe_dir = probes / name
        source = source_root / definition["source_dir"]
        if phase == "prepare":
            command = [sys.executable, "-m", "evaluation.vqa.benchmark.probes", "--bench", name,
                       "--src", str(source), "--out", str(root / "probes"), "--t5-dir", config["t5_dir"],
                       "--strict-reference-counts"]
            if definition["image_dir"]:
                command += ["--images", str(source_root / definition["image_dir"])]
            if name == "vqav2_n1000":
                command += ["--coco-val2017", str(source_root / "coco/val2017")]
            jobs.append(command)
        elif phase == "run":
            if not config["checkpoint"]:
                raise ValueError("set checkpoint to the uflow model to evaluate; do not substitute training data or old weights")
            for shard in range(len(definition["shards"])):
                command = [sys.executable, "-m", "evaluation.vqa.run", "--checkpoint", config["checkpoint"],
                           "--text-head", config["text_head"], "--probe", str(probe_dir / f"probe_shard{shard}.json"),
                           "--out", str(root / "answers" / name / f"shard{shard}.json"),
                           "--weights", config["weights"], "--device", config["device"],
                           "--batch", str(config["batch"]), "--steps", str(config["steps"]),
                           "--seed", str(config["seed"])]
                if config["cfg_scale"] is not None:
                    command += ["--cfg-scale", str(config["cfg_scale"])]
                if image_root is not None:
                    command += ["--image-root", str(image_root)]
                jobs.append(command)
        elif phase == "score":
            answer_paths = sorted((root / "answers" / name).glob("shard*.json"))
            if not answer_paths:
                answer_paths = [root / "answers" / name / f"shard{shard}.json"
                                for shard in range(len(definition["shards"]))]
            jobs.append([sys.executable, "-m", "evaluation.vqa.benchmark.score", "--bench", name,
                         "--probe-dir", str(probe_dir), "--answers", *map(str, answer_paths),
                         "--out", str(root / "metrics" / f"{name}.json")])
        else:
            raise ValueError("unknown suite execution phase")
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
        value = {"MME-P": metrics["perception"], "MME-C": metrics["cognition"]} if name == "mme" else metrics["accuracy"]
        results[name] = {"status": "scored", "metric": BENCHMARKS[name]["metric"], "value": value,
                         "full_set_accuracy": metrics.get("full_set_accuracy")}
    if len(versions) > 1:
        raise ValueError("do not summarize different model or inference versions as one evaluation run")
    return {"reference_commit": REFERENCE_COMMIT, "benchmarks": results,
            "complete": all(result["status"] == "scored" for result in results.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("doctor", "prepare", "run", "score", "summary"))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--bench", default="all", help="all eleven benchmarks, or comma-separated names")
    parser.add_argument("--checkpoint")
    parser.add_argument("--output-root")
    parser.add_argument("--probe-root", help="read-only prepared probes, containing benchmark subdirectories (run/score)")
    parser.add_argument("--image-root", help="root for relative image_file paths in portable probes (run)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", help="optional doctor/summary JSON path")
    args = parser.parse_args()
    if args.probe_root is not None and args.phase not in ("run", "score"):
        parser.error("--probe-root is only used for run/score; prepare always writes to output-root")
    if args.image_root is not None and args.phase != "run":
        parser.error("--image-root is only used for run")
    config, names = load_config(args.config), select_benchmarks(args.bench)
    for field in ("checkpoint", "output_root"):
        if getattr(args, field):
            config[field] = str(Path(getattr(args, field)).absolute())
    writable_output_path(config["output_root"])
    if args.phase in ("doctor", "summary"):
        report = doctor(config, names) if args.phase == "doctor" else summarize(config["output_root"], names)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        destination = args.out or (str(Path(config["output_root"]) / "summary.json") if args.phase == "summary" else None)
        if destination and not args.dry_run:
            with new_output(destination) as output:
                json.dump(report, output, indent=2, ensure_ascii=False)
        return
    jobs = commands(config, args.phase, names, probe_root=args.probe_root, image_root=args.image_root)
    if args.dry_run:
        for command in jobs:
            print(shlex.join(command))
        return
    report = doctor(config, names)
    if args.phase == "prepare" and not report["sources_ready"]:
        raise ValueError("benchmark validation/test sources or COCO images are missing; training splits are not substitutes")
    if args.phase == "run" and not (report["checkpoint_ready"] and all(model["ready"] for model in report["models"].values())):
        raise ValueError("set an existing checkpoint and complete local encoder/text-head directories")
    environment = runtime_environment(config)
    for variable in ("HF_HOME", "TORCH_HOME", "XDG_CACHE_HOME", "TMPDIR"):
        Path(environment[variable]).mkdir(parents=True, exist_ok=True)
    for command in jobs:
        subprocess.run(command, env=environment, check=True)


if __name__ == "__main__":
    main()
