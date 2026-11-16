"""Run a model profile against prepared, read-only VQA benchmarks."""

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

from evaluation.outputs import new_output, writable_output_path
from evaluation.vqa.benchmark.registry import BENCHMARKS, select_benchmarks
from evaluation.vqa.run.suite import commands, load_config, runtime_environment, summarize

DEFAULT_PROFILE = Path(__file__).with_name("uflow.yaml")
PROFILE_KEYS = {"version", "model", "name", "environment", "checkpoint", "benchmarks",
                "probe_root", "image_root", "inference"}
INFERENCE_KEYS = {"weights", "device", "batch", "steps", "seed", "cfg_scale"}


def resolve_path(value, parent):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("configuration paths must be nonempty strings")
    path = Path(os.path.expandvars(value)).expanduser()
    return (parent / path).absolute() if not path.is_absolute() else path


def load_profile(path=DEFAULT_PROFILE, *, checkpoint=None, result_root=None, device=None, batch=None,
                 bench=None, probe_root=None, image_root=None):
    path = Path(path).resolve()
    profile = yaml.safe_load(path.read_text())
    if not isinstance(profile, dict) or set(profile) != PROFILE_KEYS or profile["version"] != 1:
        raise ValueError("use the complete version-1 VQA run profile")
    if profile["model"] != "uflow":
        raise ValueError("only the native uflow model adapter is implemented")
    if not isinstance(profile["name"], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", profile["name"]):
        raise ValueError("profile name must be a simple run label, not a path")
    names = select_benchmarks(bench) if bench is not None else profile["benchmarks"]
    if (not isinstance(names, list) or not names or any(not isinstance(name, str) for name in names)
            or len(set(names)) != len(names)
            or any(name not in BENCHMARKS for name in names)):
        raise ValueError("select unique, locally scored benchmark names; VQAv2 supports only vqav2_n1000")
    inference = profile["inference"]
    if not isinstance(inference, dict) or set(inference) != INFERENCE_KEYS:
        raise ValueError("specify weights, device, batch, steps, seed and cfg_scale")
    config = load_config(resolve_path(profile["environment"], path.parent))
    config.update(inference)
    if device is not None:
        config["device"] = device
    if batch is not None:
        config["batch"] = batch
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
    return (commands(config, "run", names, probe_root=profile["probe_root"], image_root=profile["image_root"])
            + commands(config, "score", names, probe_root=profile["probe_root"]))


def check_inputs(profile):
    from juice.eval.vqa_probes import SHORT_ANSWER_BENCHES

    config = profile["config"]
    required = [Path(config["checkpoint"])]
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
        if name in SHORT_ANSWER_BENCHES:
            required.append(directory / "annotations.json")
    missing = [str(path) for path in required if not path.is_file()]
    if not Path(profile["image_root"]).is_dir():
        missing.append(profile["image_root"])
    if missing:
        raise FileNotFoundError("evaluation inputs are not visible in this environment:\n" + "\n".join(missing))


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


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if "--probe" in arguments or any(argument.startswith("--probe=") for argument in arguments):
        from evaluation.vqa.run.uflow import main as run_shard

        run_shard(arguments)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_PROFILE))
    parser.add_argument("--checkpoint", help="completed native checkpoint visible inside this machine/container")
    parser.add_argument("--result-root", help="writable output storage; overrides UFLOW_EVAL_RESULT_ROOT")
    parser.add_argument("--device")
    parser.add_argument("--batch", type=int)
    parser.add_argument("--bench", help="comma-separated benchmark names, or all eleven; VQAv2 is n1000 only")
    parser.add_argument("--probe-root", help="prepared probes containing benchmark subdirectories")
    parser.add_argument("--image-root", help="root for relative image_file paths in prepared probes")
    parser.add_argument("--dry-run", action="store_true", help="print resolved config/commands without creating files")
    args = parser.parse_args(arguments)
    profile = load_profile(args.config, checkpoint=args.checkpoint, result_root=args.result_root,
                           device=args.device, batch=args.batch, bench=args.bench,
                           probe_root=args.probe_root, image_root=args.image_root)
    run_profile(profile, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
