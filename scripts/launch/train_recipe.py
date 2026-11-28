"""Preflight or submit an immutable compiled training recipe."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

import yaml

from juice.dataloader.verified_recipe import VerifiedRecipe, VerifiedSource
from juice.dataloader.vqa.catalog import REPO_DATASET_REGISTRY, REPO_REGISTRY_REFERENCE
from juice.training.config import TrainConfig
from scripts.launch.cluster_profiles import cluster_profile
from scripts.train.compile_recipe import BUCKET, LOCK, LOCK_SCHEMA
from scripts.train.index_artifacts import INDEX_RECEIPT, SPLITS, check_record, file_record, inside, version_stamp, write_json


ROOT = Path(__file__).resolve().parents[2]
OPERATIONS = Path.home() / "uflow-operations"
MEDIA_MOUNT = Path("/horizon-bucket")


def git_head():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def load_bound(path, expected):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or non-regular artifact: {path}")
    before = version_stamp(path)
    payload = path.read_bytes()
    if (expected != {"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
            or before != version_stamp(path)):
        raise ValueError(f"SHA-256 mismatch or changed artifact: {path}")
    return payload


def read_recipe(path, profile, *, worker=False, lock=None):
    if lock is None:
        lock = yaml.safe_load(path.read_bytes())
    root = path.parent
    if path.name != LOCK or lock["schema"] != LOCK_SCHEMA or lock["root"] != str(root):
        raise ValueError("the recipe must be recompiled as a v2 lock in its finalized immutable version directory")
    if root.parent != BUCKET:
        raise ValueError(f"a ready training recipe must be under {BUCKET}")
    expected_config = "recipe/train.yaml"
    expected_runtime = "recipe/runtime.json"
    expected_image_text = "recipe/vqa.json"
    if lock["config"] != expected_config or expected_config not in lock["files"]:
        raise ValueError("missing frozen training configuration")
    requirements = {}

    def require(file, record, *, large=False):
        previous = requirements.setdefault(file, (record, large))
        if previous != (record, large):
            raise ValueError(f"conflicting artifact digests or verification modes: {file}")

    for relative, record in lock["files"].items():
        file = inside(root, relative)
        if relative in (expected_config, expected_runtime, expected_image_text):
            continue
        require(file, record, large=relative == "overlap_ownership.jsonl")
    config_path = inside(root, lock["config"])
    runtime_path = inside(root, expected_runtime)
    image_text_path = inside(root, expected_image_text)
    runtime = json.loads(load_bound(runtime_path, lock["files"][expected_runtime]))
    cfg = TrainConfig.from_document(yaml.safe_load(load_bound(config_path, lock["files"][expected_config])), config_path)
    if (cfg.trajectory_task_cache_dir != str(root / "train")
            or cfg.trajectory_val_task_cache_dir != str(root / "val")
            or cfg.trajectory_config != str(root / "recipe/tasks.yaml")
            or cfg.dataset_info_path != str(image_text_path)
            or not cfg.validation_every
            or not cfg.mixed_streaming_image_text
            or not cfg.validation_trajectory_episodes
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", cfg.run_name)):
        raise ValueError("training config must use the exact locked indexes, inputs and published validation")
    if not lock["receipts"] or set(cfg.trajectory_source_weights) != lock["receipts"].keys():
        raise ValueError("index receipts must match all configured trajectory sources")
    image_text = json.loads(load_bound(image_text_path, lock["files"][expected_image_text]))
    extension = image_text.get("extensions")
    if extension is not None and extension["registry"] != REPO_REGISTRY_REFERENCE:
        raise ValueError("locked image-text registry must use the explicit repo:// reference")
    repo_files = lock.get("repo_files", {})
    if repo_files.keys() != ({REPO_DATASET_REGISTRY.as_posix()} if extension else set()):
        raise ValueError("lock must bind exactly the repository image-text registry used by the catalog")
    if extension:
        require(ROOT / REPO_DATASET_REGISTRY, repo_files[REPO_DATASET_REGISTRY.as_posix()])
    if (cfg.output_dir != profile["storage"]["output_dir"]
            or cfg.tensorboard_dir != profile["storage"]["tensorboard_dir"]):
        raise ValueError("recipe output paths do not match cluster storage")
    world = profile["nodes"] * profile["gpus_per_node"]
    cfg.validate_batch_size(world)
    if (profile["nodes"] > 1 and cfg.data_preparation_ranks not in (None, world)
            or cfg.data_preparation_ranks and cfg.data_preparation_ranks < world):
        raise ValueError("recipe preparation ranks do not match cluster topology")
    buckets = set(profile["storage"]["buckets"].split(","))

    def mounted(path):
        return (path.is_absolute() and ".." not in path.parts
                and any(path.is_relative_to(MEDIA_MOUNT / bucket) for bucket in buckets))

    if (set(runtime["image_text"]["members"]) != set(cfg.train_datasets)
            or not set(runtime["image_text"]["buckets"]) <= buckets
            or len(runtime["image_text"]["validation"]) != cfg.validation_vqa_samples
            or sum(map(len, runtime["validation"].values())) != cfg.validation_trajectory_episodes):
        raise ValueError("frozen validation, image-text sources or Bucket mounts disagree with the recipe")
    if (set(runtime["source_order"]) != lock["receipts"].keys() or len(runtime["source_order"]) != len(lock["receipts"])
            or any(runtime[key].keys() != lock["receipts"].keys() for key in ("sources", "normalization"))):
        raise ValueError("frozen trajectory sources disagree with the lock")
    sources = {}
    stamps = {}
    publication_paths = set()
    index_paths = {f"{split}/{name}/tasks.sqlite" for name in lock["receipts"] for split in SPLITS}
    if lock["index_stamps"].keys() != index_paths:
        raise ValueError("index version stamps must cover every frozen train/val index")
    for name in runtime["source_order"]:
        if not re.fullmatch(r"[A-Za-z0-9_]+", name):
            raise ValueError(f"unsafe source name: {name}")
        receipt_path = inside(root, f"receipts/{name}/{INDEX_RECEIPT}")
        receipt = json.loads(load_bound(receipt_path, lock["receipts"][name]))
        stamps[str(receipt_path)] = version_stamp(receipt_path)
        if receipt["schema"] != 1 or receipt["source"] != name or set(receipt["splits"]) != set(SPLITS):
            raise ValueError(f"wrong receipt for {name}")
        for split in SPLITS:
            if not worker:
                require(inside(root, f"{split}/{name}/tasks.sqlite"), receipt["splits"][split]["index"], large=True)
        source = VerifiedSource(**runtime["sources"][name], indexes=receipt["splits"],
                                catalog_stamp=runtime["publication_stamps"].get(runtime["sources"][name]["config"]["catalog"]))
        if source.name != name or source.config["catalog"] not in receipt["publication"]["inputs"]:
            raise ValueError(f"{name}: frozen source must bind its Catalog")
        for base in source.media.get("media_roots", [source.media.get("media_root")]):
            if not mounted(Path(base)):
                raise ValueError(f"{name}: media root is not on the profile mounts")
        sources[name] = source
        for file, record in receipt["publication"]["inputs"].items():
            path = Path(file)
            if not mounted(path):
                raise ValueError(f"publication input is not on a mounted bucket: {file}")
            publication_paths.add(file)
            require(path, record, large=path.suffix == ".sqlite" or path.name in ("qa_report.json", "bad_frames.json"))
        for file, record in receipt["window"]["tokenizer"].items():
            if Path(file).parent != Path(profile["storage"]["t5"]):
                raise ValueError(f"{name}: tokenizer differs from the profile")
            require(Path(file), record)
    if publication_paths != runtime["publication_stamps"].keys():
        raise ValueError("publication paths do not match frozen version stamps")
    dedup = runtime["image_text"].get("dedup", {})
    if dedup.keys() != ({cfg.image_text_dedup_index} if cfg.image_text_dedup_index else set()):
        raise ValueError("configured image-text dedup index was not bound into the recipe")
    for file, expected in dedup.items():
        if not mounted(Path(file)) or (not worker and version_stamp(file) != expected):
            raise ValueError(f"stale or unmounted image-text dedup index: {file}")
        stamps[file] = expected
    if cfg.source_camera_layouts and cfg.source_camera_layouts != {
            name: source.config["camera_layout"] for name, source in sources.items()}:
        raise ValueError("configured camera layouts disagree with frozen sources")
    if not worker:
        def verify(item):
            file, (record, large) = item
            before = version_stamp(file) if file.is_file() else None
            check_record(file, record, full=not large)
            actual = version_stamp(file)
            expected_stamp = runtime["publication_stamps"].get(str(file), actual)
            if file.is_relative_to(root):
                expected_stamp = lock["index_stamps"].get(file.relative_to(root).as_posix(), expected_stamp)
            if before != actual or expected_stamp != actual:
                raise ValueError(f"stale publication or changed artifact: {file}")
            return str(file), actual

        with ThreadPoolExecutor(max_workers=16) as pool:
            stamps.update(pool.map(verify, requirements.items()))
        stamps.update({str(file): version_stamp(file) for file in (config_path, runtime_path, image_text_path)})
    else:
        stamps = {}
    verified = VerifiedRecipe(root, sources, runtime["tasks"], runtime["normalization"],
                              runtime["image_text"], runtime["smoke"], runtime["validation"])
    return config_path, cfg, world, stamps, verified


def readiness(path, profile):
    lock_record = file_record(path)
    config_path, cfg, world, stamps, verified = read_recipe(path, profile)
    check_record(path, lock_record)
    identity = {"schema": 2, "lock": lock_record, "profile": profile, "git_commit": git_head(), "files": stamps}
    return config_path, cfg, world, identity, verified


def load_worker_recipe(path, profile_name, digest):
    profile = cluster_profile(profile_name)
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("worker recipe lock differs from the accepted submission")
    config, cfg, world, _, verified = read_recipe(path, profile, worker=True, lock=yaml.safe_load(payload))
    return config, cfg, world, verified


def _preflight(path, profile, ready):
    from scripts.train.recipe_preflight import real_batches

    if ready.is_symlink():
        raise ValueError(f"READY receipt cannot be a symlink: {ready}")
    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all", "--", "data/vqa/datasets.json", "juice", "scripts/train",
         "scripts/launch/aidi_common.py", "scripts/launch/cluster_profiles.py", "scripts/launch/cluster_profiles.yaml",
         "scripts/launch/train_recipe.py", "deployment/5090/submit", "deployment/H20/submit"], cwd=ROOT, text=True)
    if status:
        raise ValueError("preflight requires committed training and launch code")
    config_path, cfg, world, identity, verified = readiness(path, profile)
    storage = profile["storage"]
    for item in ("t5", "siglip2"):
        if not Path(storage[item]).is_dir():
            raise FileNotFoundError(f"{item} assets missing: {storage[item]}")
    os.environ.update(CUDA_VISIBLE_DEVICES="", JUICE_T5_DIR=storage["t5"], JUICE_SIGLIP2_DIR=storage["siglip2"],
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    cfg.validate_training_monitoring()
    result = real_batches(cfg, world, verified)
    check_record(path, identity["lock"])
    if any(version_stamp(file) != expected for file, expected in identity["files"].items()) or git_head() != identity["git_commit"]:
        raise ValueError("recipe or inputs changed during real preflight")
    receipt = {**identity, "status": "READY", "result": result}
    if ready.is_file():
        if json.loads(ready.read_text()) != receipt:
            raise ValueError(f"readiness receipt already exists and differs: {ready}")
    else:
        write_json(ready, receipt)
    return {"event": "recipe_preflight", "status": "READY", "receipt": str(ready),
            "config": str(config_path), **result}


def preflight(path, profile, ready):
    def expired(signum, frame):
        raise TimeoutError("recipe preflight exceeded the 60-second budget; no READY issued")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, 60)
    try:
        return _preflight(path, profile, ready)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def plan_submission(path, profile, ready, *, require_ready):
    config_path, cfg, world, identity, _ = readiness(path, profile)
    if ready.is_symlink() or not ready.is_file():
        if require_ready:
            raise ValueError(f"no READY receipt; run preflight first: {ready}")
    else:
        receipt = json.loads(ready.read_text())
        if receipt["status"] != "READY" or any(receipt.get(key) != value for key, value in identity.items()):
            raise ValueError("READY receipt is stale; preflight the same immutable recipe and code")
    return {"config": str(config_path), "profile": profile, "git_commit": identity["git_commit"],
            "recipe_lock": str(path), "recipe_digest": identity["lock"]["sha256"],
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
    environment = {**os.environ, "PYTHONPATH": str(snapshot), "JUICE_FROZEN_COMMIT": plan["git_commit"],
                   "JUICE_RECIPE_LOCK": plan["recipe_lock"], "JUICE_RECIPE_PROFILE": profile["name"],
                   "JUICE_RECIPE_DIGEST": plan["recipe_digest"]}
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
