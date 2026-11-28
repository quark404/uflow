"""Preflight or submit an immutable compiled training recipe."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import yaml

from juice.dataloader.vqa.catalog import REPO_DATASET_REGISTRY, repo_registry_input
from juice.training.config import TrainConfig
from scripts.launch.cluster_profiles import cluster_profile
from scripts.train.compile_recipe import BUCKET, LOCK
from scripts.train.index_artifacts import INDEX_RECEIPT, SPLITS, check_record, file_record, inside, write_json


ROOT = Path(__file__).resolve().parents[2]
OPERATIONS = Path.home() / "uflow-operations"


def git_head():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def stamp(path):
    stat = Path(path).stat()
    return [stat.st_size, stat.st_mtime_ns]


def read_recipe(path, profile, *, full):
    lock = yaml.safe_load(path.read_text())
    root = path.parent
    if path.name != LOCK or lock["schema"] != 1 or lock["root"] != str(root):
        raise ValueError("the recipe lock must be read from its finalized immutable version directory")
    if root.parent != BUCKET:
        raise ValueError(f"a ready training recipe must be under {BUCKET}")
    expected_config = "recipe/train.yaml"
    if lock["config"] != expected_config or expected_config not in lock["files"]:
        raise ValueError("missing frozen training configuration")
    stamps = {}

    def check(file, record, *, large=False):
        initial = stamp(file) if Path(file).is_file() else None
        check_record(file, record, full=full or not large)
        if initial != stamp(file):
            raise ValueError(f"artifact changed during recipe validation: {file}")
        stamps[str(file)] = initial

    for relative, record in lock["files"].items():
        check(inside(root, relative), record, large=relative == "overlap_ownership.jsonl")
    config_path = inside(root, lock["config"])
    cfg = TrainConfig.from_yaml(config_path)
    if (cfg.trajectory_task_cache_dir != str(root / "train")
            or cfg.trajectory_val_task_cache_dir != str(root / "val")
            or cfg.trajectory_config != str(root / "recipe/tasks.yaml")
            or cfg.dataset_info_path != str(root / "recipe/vqa.json")
            or not cfg.validation_every
            or not cfg.mixed_training
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", cfg.run_name)):
        raise ValueError("training config must use the exact locked indexes, inputs and published validation")
    if not lock["receipts"] or set(cfg.trajectory_source_weights) != lock["receipts"].keys():
        raise ValueError("index receipts must match all configured trajectory sources")
    image_text = Path(cfg.dataset_info_path)
    registry = repo_registry_input(image_text, json.loads(image_text.read_text()))
    repo_files = lock.get("repo_files", {})
    if repo_files.keys() != ({REPO_DATASET_REGISTRY.as_posix()} if registry else set()):
        raise ValueError("lock must bind exactly the repository image-text registry used by the catalog")
    if registry:
        check(registry, repo_files[REPO_DATASET_REGISTRY.as_posix()])
    if (cfg.output_dir != profile["storage"]["output_dir"]
            or cfg.tensorboard_dir != profile["storage"]["tensorboard_dir"]):
        raise ValueError("recipe output paths do not match cluster storage")
    world = profile["nodes"] * profile["gpus_per_node"]
    cfg.validate_batch_size(world)
    if (profile["nodes"] > 1 and cfg.data_preparation_ranks not in (None, world)
            or cfg.data_preparation_ranks and cfg.data_preparation_ranks < world):
        raise ValueError("recipe preparation ranks do not match cluster topology")
    for name, record in lock["receipts"].items():
        if not re.fullmatch(r"[A-Za-z0-9_]+", name):
            raise ValueError(f"unsafe source name: {name}")
        receipt_path = inside(root, f"receipts/{name}/{INDEX_RECEIPT}")
        check(receipt_path, record)
        receipt = json.loads(receipt_path.read_text())
        if receipt["schema"] != 1 or receipt["source"] != name or set(receipt["splits"]) != set(SPLITS):
            raise ValueError(f"wrong receipt for {name}")
        for split in SPLITS:
            check(inside(root, f"{split}/{name}/tasks.sqlite"), receipt["splits"][split]["index"], large=True)
        for file, record in receipt["publication"]["inputs"].items():
            path = Path(file)
            if not any(path.resolve().is_relative_to(f"/horizon-bucket/{bucket}")
                       for bucket in profile["storage"]["buckets"].split(",")):
                raise ValueError(f"publication input is not on a mounted bucket: {file}")
            check(path, record, large=path.suffix == ".sqlite" or path.name in ("qa_report.json", "bad_frames.json"))
        for file, record in receipt["window"]["tokenizer"].items():
            if Path(file).parent != Path(profile["storage"]["t5"]):
                raise ValueError(f"{name}: tokenizer differs from the profile")
            if file not in stamps:
                check(file, record)
    return config_path, cfg, world, stamps


def readiness(path, profile, *, full=False):
    lock_record = file_record(path)
    config_path, cfg, world, stamps = read_recipe(path, profile, full=full)
    check_record(path, lock_record)
    identity = {"schema": 1, "lock": lock_record, "profile": profile, "git_commit": git_head(), "files": stamps}
    return config_path, cfg, world, identity


def preflight(path, profile, ready):
    from scripts.train.recipe_preflight import real_batches

    if ready.is_symlink():
        raise ValueError(f"READY receipt cannot be a symlink: {ready}")
    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all", "--", "data/vqa/datasets.json", "juice", "scripts/train",
         "scripts/launch/aidi_common.py", "scripts/launch/cluster_profiles.py", "scripts/launch/cluster_profiles.yaml",
         "scripts/launch/train_recipe.py", "deployment/5090/submit", "deployment/H20/submit",
         "deployment/5090/configs/submit_48gpu_40k.json"], cwd=ROOT, text=True)
    if status:
        raise ValueError("preflight requires committed training and launch code")
    config_path, cfg, world, identity = readiness(path, profile, full=True)
    storage = profile["storage"]
    for item in ("t5", "siglip2"):
        if not Path(storage[item]).is_dir():
            raise FileNotFoundError(f"{item} assets missing: {storage[item]}")
    os.environ.update(CUDA_VISIBLE_DEVICES="", JUICE_T5_DIR=storage["t5"], JUICE_SIGLIP2_DIR=storage["siglip2"],
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    cfg.validate_training_monitoring()
    result = real_batches(cfg, world, storage["buckets"].split(","))
    _, _, _, current = readiness(path, profile)
    if current != identity:
        raise ValueError("recipe or inputs changed during real preflight")
    expected = {"trajectory_sources": len(cfg.trajectory_source_weights), "image_text_sources": len(cfg.train_datasets)}
    if any(result[key] != value for key, value in expected.items()):
        raise ValueError("real preflight did not exercise every source")
    receipt = {**identity, "status": "READY", "result": result}
    if ready.is_file():
        if json.loads(ready.read_text()) != receipt:
            raise ValueError(f"readiness receipt already exists and differs: {ready}")
    else:
        write_json(ready, receipt)
    return {"event": "recipe_preflight", "status": "READY", "receipt": str(ready),
            "config": str(config_path), **result}


def plan_submission(path, profile, ready, *, require_ready):
    config_path, cfg, world, identity = readiness(path, profile)
    if ready.is_symlink() or not ready.is_file():
        if require_ready:
            raise ValueError(f"no READY receipt; run preflight first: {ready}")
    else:
        receipt = json.loads(ready.read_text())
        if receipt["status"] != "READY" or any(receipt.get(key) != value for key, value in identity.items()):
            raise ValueError("READY receipt is stale; preflight the same immutable recipe and code")
    return {"config": str(config_path), "profile": profile, "git_commit": identity["git_commit"],
            "run_name": cfg.run_name, "world_size": world, "global_batch": cfg.batch_size, "steps": cfg.num_steps,
            "output": str(Path(cfg.output_dir) / cfg.run_name), "ready": ready.is_file()}


def submit(plan, *, fk_wheels=None, apsw_wheel=None):
    profile = plan["profile"]
    directory = OPERATIONS / f"recipe-{plan['run_name']}"
    if os.path.lexists(plan["output"]):
        raise FileExistsError(f"output directory exists: {plan['output']}")
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    write_json(directory / "submit_started.json", plan)
    snapshot = directory / "snapshot"
    snapshot.mkdir(mode=0o700)
    with subprocess.Popen(["git", "archive", plan["git_commit"]], cwd=ROOT, stdout=subprocess.PIPE) as archive:
        subprocess.run(["tar", "-xf", "-", "-C", str(snapshot)], stdin=archive.stdout, check=True)
        if archive.wait():
            raise RuntimeError("git archive failed")
    config = ["--config", plan["config"], "--locked-profile", profile["name"]]
    target = directory / "submission"
    if profile["backend"] == "5090":
        command = ["-m", "deployment.5090.submit.submit", "submit", *config,
                   "--run-name", plan["run_name"], "--directory", str(target)]
        if fk_wheels:
            command.extend(["--fk-wheels", str(fk_wheels.resolve(strict=True))])
        if apsw_wheel:
            command.extend(["--apsw-wheel", str(apsw_wheel.resolve(strict=True))])
    else:
        command = ["-m", "deployment.H20.submit.submit", *config,
                   "langfang" if profile["target"] == "lfh20" else "beijing", "--directory", str(target)]
    guarded = [sys.executable, "-B", "-m", "scripts.launch.aidi_common", "--", sys.executable, "-B"]
    environment = {**os.environ, "PYTHONPATH": str(snapshot), "JUICE_FROZEN_COMMIT": plan["git_commit"]}
    if profile["backend"] == "h20":
        subprocess.run([sys.executable, "-B", *command, "--dry-run"], cwd=snapshot, check=True, env=environment)
        command.append("--reuse-prepared")
    subprocess.run([*guarded, *command], cwd=snapshot, check=True,
                   env=environment)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "submit"))
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--fk-wheels", type=Path)
    parser.add_argument("--apsw-wheel", type=Path)
    args = parser.parse_args(argv)
    if args.action == "preflight" and (args.dry_run or args.fk_wheels or args.apsw_wheel):
        parser.error("dry-run and runtime wheels are submit options")
    started = time.monotonic()
    path, profile = args.recipe.resolve(strict=True), cluster_profile(args.profile)
    ready = path.with_name(f"READY.{args.profile}.json")
    if args.action == "preflight":
        print(json.dumps({**preflight(path, profile, ready), "seconds": time.monotonic() - started}), flush=True)
    else:
        plan = plan_submission(path, profile, ready, require_ready=not args.dry_run)
        if args.dry_run:
            print(json.dumps({**plan, "seconds": time.monotonic() - started}), flush=True)
        else:
            submit(plan, fk_wheels=args.fk_wheels, apsw_wheel=args.apsw_wheel)


if __name__ == "__main__":
    main()
