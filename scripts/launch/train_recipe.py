"""Preflight or submit an immutable compiled training recipe."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import importlib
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
from juice.dataloader.vqa.catalog import REPO_SCHEME, resolve_repo_reference
from juice.training.cli import parse_config_overrides
from juice.training.config import TrainConfig
from scripts.launch.cluster_profiles import HARDWARE_FIELDS, bucket_root, cluster_profile, hardware_overrides
from scripts.launch.fk_wheels import offline_wheels
from scripts.launch.submission import LOCK_RUNTIME_ENV, archive_snapshot, prune_recipe_snapshots, validate_run_name
from scripts.train.compile_recipe import LOCK, LOCK_SCHEMA
from scripts.train.index_artifacts import (
    INDEX_RECEIPT, SPLITS, check_record, content_record, index_reference, inside, load_bytes,
    version_stamp, write_json,
)


ROOT = Path(__file__).resolve().parents[2]
OPERATIONS = Path.home() / "uflow-operations"
RUNTIME_FIELDS = HARDWARE_FIELDS.keys() | {
    "run_name", "batch_size", "data_preparation_ranks", "num_workers", "prefetch",
    "ddp_bucket_cap_mb", "log_every", "console_every",
    "save_checkpoints", "validation_every", "profile_steps", "profile_tail", "profile_trace_steps",
    "profile_gc_objects", "profile_image_io", "data_profile_every",
}


def git_head():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def read_locked_config(path, profile, lock, observed=None, *, overrides=None, max_steps=None):
    root = path.parent
    if (path.name != LOCK or not isinstance(lock, dict) or lock.get("schema") != LOCK_SCHEMA
            or lock.get("root") != str(root)
            or any(not isinstance(lock.get(key), dict) for key in ("files", "receipts", "index_stamps"))):
        raise ValueError("the recipe must be recompiled as a v2 lock in its finalized immutable version directory")
    storage = profile["storage"]
    if root.parent != Path(storage["recipe_root"]):
        raise ValueError(f"a locked training recipe must be under {storage['recipe_root']}")
    bucket_root(root, storage)
    expected_config = "recipe/train.yaml"
    if lock.get("config") != expected_config or expected_config not in lock["files"]:
        raise ValueError("missing frozen training configuration")
    config_path = inside(root, expected_config)
    cfg = TrainConfig.from_document(
        yaml.safe_load(load_bytes(config_path, observed)), config_path)
    if (cfg.trajectory_task_cache_dir != str(root / "train")
            or cfg.trajectory_val_task_cache_dir != str(root / "val")
            or cfg.trajectory_config != str(root / "recipe/tasks.yaml")
            or cfg.dataset_info_path != str(root / "recipe/vqa.json")
            or not cfg.validation_every
            or not cfg.mixed_streaming_image_text
            or not cfg.validation_trajectory_episodes
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", cfg.run_name)):
        raise ValueError("training config must use the exact locked indexes, inputs and published validation")
    if not lock["receipts"] or set(cfg.trajectory_source_weights) != lock["receipts"].keys():
        raise ValueError("index receipts must match all configured trajectory sources")
    if cfg.output_dir != storage["output_dir"] or cfg.tensorboard_dir != storage["tensorboard_dir"]:
        raise ValueError("recipe output paths do not match cluster storage")
    world = profile["nodes"] * profile["gpus_per_node"]
    overrides = {} if overrides is None else overrides
    if forbidden := overrides.keys() - RUNTIME_FIELDS:
        raise ValueError(f"forbidden locked runtime overrides: {', '.join(sorted(forbidden))}")
    frozen_batch = cfg.batch_size
    if effective := hardware_overrides(profile) | overrides:
        cfg = replace(cfg, **effective)
    validate_run_name(cfg.run_name, allow_dot=False)
    cfg.validate_batch_size(world)
    if (cfg.batch_size != frozen_batch and overrides.get("data_preparation_ranks") != world
            or profile["nodes"] > 1 and cfg.data_preparation_ranks not in (None, world)
            or cfg.data_preparation_ranks and cfg.data_preparation_ranks < world):
        raise ValueError("recipe preparation ranks must match the new topology when batch_size changes")
    if max_steps is not None and (type(max_steps) is not int or not 1 <= max_steps <= cfg.num_steps):
        raise ValueError("--max-steps must be positive and no greater than the locked schedule length")
    cfg.validate_training_monitoring(locked=True)
    return config_path, cfg, world


def read_recipe(path, profile, *, worker=False, lock=None, observed=None, overrides=None, max_steps=None):
    if lock is None:
        lock = yaml.safe_load(load_bytes(path))
    observed = {} if observed is None else observed
    config_path, cfg, world = read_locked_config(path, profile, lock, observed,
                                               overrides=overrides, max_steps=max_steps)
    root = path.parent
    storage = profile["storage"]
    expected_runtime = "recipe/runtime.json"
    expected_image_text = "recipe/vqa.json"
    requirements = {}

    def require(file, record, *, large=False):
        previous = requirements.setdefault(file, (record, large))
        if (previous[0]["size"], previous[1]) != (record["size"], large):
            raise ValueError(f"conflicting artifact sizes or verification modes: {file}")

    for relative, record in lock["files"].items():
        file = inside(root, relative)
        if relative in (lock["config"], expected_runtime, expected_image_text):
            continue
        require(file, record, large=relative == "overlap_ownership.jsonl")
    runtime_path = inside(root, expected_runtime)
    image_text_path = inside(root, expected_image_text)
    runtime = json.loads(load_bytes(runtime_path, observed))
    image_text = json.loads(load_bytes(image_text_path, observed))
    extension = image_text.get("extensions")
    if "registry_files" in lock and "repo_files" in lock:
        raise ValueError("conflicting image-text registry bindings")
    registries = lock.get("registry_files", {REPO_SCHEME + key: value for key, value in lock.get("repo_files", {}).items()})
    if registries.keys() != ({extension["registry"]} if extension is not None else set()):
        raise ValueError("lock must bind exactly the image-text registry used by the catalog")
    stable_registry = {}
    for reference, record in registries.items():
        if reference.startswith(REPO_SCHEME):
            registry = resolve_repo_reference(reference, ROOT)
            load_bytes(registry, observed)
            stable_registry[reference] = record
        else:
            registry = Path(reference)
            bucket_root(registry, storage)
            if registry.resolve(strict=True) != registry:
                raise ValueError(f"noncanonical Bucket registry: {registry}")
            load_bytes(registry, observed)
            stable_registry[reference] = observed[reference]
    buckets = set(storage["buckets"].split(","))

    def mounted(path):
        return (path.is_absolute() and ".." not in path.parts and
                any(path.is_relative_to(Path(storage["bucket_mount"]) / bucket) for bucket in buckets))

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
    references = lock.get("index_paths", {})
    if references.keys() - index_paths:
        raise ValueError("unexpected external indexes")
    index_files, index_stamps = {}, {}
    for relative in index_paths:
        path = inside(root, relative)
        if relative in references:
            path = index_reference(Path(storage["recipe_root"]), references[relative])
        index_files[relative] = path
        stamp = lock["index_stamps"][relative]
        if index_stamps.setdefault(str(path), stamp) != stamp:
            raise ValueError(f"conflicting index version stamps: {path}")
    publications = runtime.get("publications")
    window = runtime.get("window")
    if publications is not None and (publications.keys() != lock["receipts"].keys() or window is None):
        raise ValueError("invalid consolidated publication/window bindings")

    def require_tokenizer(contract):
        for file, record in contract["tokenizer"].items():
            path = Path(file)
            if path.parent != Path(storage["t5"]):
                raise ValueError(f"tokenizer differs from the profile: {path}")
            require(path, record)

    if window is not None:
        require_tokenizer(window)
    for name in runtime["source_order"]:
        if not re.fullmatch(r"[A-Za-z0-9_]+", name):
            raise ValueError(f"unsafe source name: {name}")
        receipt_path = inside(root, f"receipts/{name}/{INDEX_RECEIPT}")
        receipt = json.loads(load_bytes(receipt_path, observed))
        stamps[str(receipt_path)] = observed[str(receipt_path)]
        if (receipt["schema"] != (1 if publications is None else 2) or receipt["source"] != name
                or set(receipt["splits"]) != set(SPLITS)):
            raise ValueError(f"wrong receipt for {name}")
        publication = receipt["publication"] if publications is None else publications[name]
        for split in SPLITS:
            if not worker:
                require(index_files[f"{split}/{name}/tasks.sqlite"], receipt["splits"][split]["index"], large=True)
        source = VerifiedSource(**runtime["sources"][name], indexes=receipt["splits"],
                                catalog_stamp=runtime["publication_stamps"].get(runtime["sources"][name]["config"]["catalog"]))
        if source.name != name or source.config["catalog"] not in publication["inputs"]:
            raise ValueError(f"{name}: frozen source must bind its Catalog")
        for base in source.media.get("media_roots", [source.media.get("media_root")]):
            if not mounted(Path(base)):
                raise ValueError(f"{name}: media root is not on the profile mounts")
        sources[name] = source
        for file, record in publication["inputs"].items():
            path = Path(file)
            if not mounted(path):
                raise ValueError(f"publication input is not on a mounted bucket: {file}")
            publication_paths.add(file)
            require(path, record, large=path.suffix == ".sqlite" or path.name in ("qa_report.json", "bad_frames.json"))
        if publications is None:
            require_tokenizer(receipt["window"])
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
            check_record(file, record, full=False)
            actual = version_stamp(file)
            expected_stamp = index_stamps.get(str(file), runtime["publication_stamps"].get(str(file), actual))
            if before != actual or expected_stamp != actual:
                raise ValueError(f"stale publication or changed artifact: {file}")
            return str(file), actual

        with ThreadPoolExecutor(max_workers=16) as pool:
            stamps.update(pool.map(verify, requirements.items()))
        observed.update(stamps)
        stamps.update({str(file): observed[str(file)] for file in (config_path, runtime_path, image_text_path)})
        stamps.update(stable_registry)
    else:
        stamps = {}
    verified = VerifiedRecipe(root, sources, runtime["tasks"], runtime["normalization"],
                              runtime["image_text"], runtime["smoke"], runtime["validation"], index_files)
    return config_path, cfg, world, stamps, verified


def readiness(path, profile, observed=None):
    observed = {} if observed is None else observed
    payload = load_bytes(path, observed)
    lock_record = content_record(payload)
    config_path, cfg, world, stamps, verified = read_recipe(path, profile, lock=yaml.safe_load(payload), observed=observed)
    if any(version_stamp(file) != expected for file, expected in observed.items()):
        raise ValueError("recipe or inputs changed during verification")
    identity = {"schema": 2, "lock": lock_record, "profile": profile, "git_commit": git_head(), "files": stamps}
    return config_path, cfg, world, identity, verified


def worker_runtime():
    return json.loads(os.environ.get(LOCK_RUNTIME_ENV, "{}"))


def load_worker_recipe(path, profile_name, digest, *, runtime=None):
    profile = cluster_profile(profile_name)
    payload = load_bytes(path)
    runtime = worker_runtime() if runtime is None else runtime
    config, cfg, world, _, verified = read_recipe(path, profile, worker=True, lock=yaml.safe_load(payload), **runtime)
    return config, cfg, world, verified


def _preflight(path, profile, ready):
    from scripts.train.recipe_preflight import real_batches

    if ready.is_symlink():
        raise ValueError(f"READY receipt cannot be a symlink: {ready}")
    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all", "--", "juice", "scripts/train",
         "scripts/launch/aidi_common.py", "scripts/launch/cluster_profiles.py", "scripts/launch/cluster_profiles.yaml",
         "scripts/launch/train_recipe.py", "deployment/5090/submit", "deployment/H20/submit"], cwd=ROOT, text=True)
    if status:
        raise ValueError("preflight requires committed training and launch code")
    observed = {}
    config_path, cfg, world, identity, verified = readiness(path, profile, observed)
    for reference, record in identity["files"].items():
        if reference.startswith(REPO_SCHEME):
            relative = resolve_repo_reference(reference, ROOT).relative_to(ROOT)
            if content_record(subprocess.check_output(["git", "show", f"HEAD:{relative.as_posix()}"], cwd=ROOT)) != record:
                raise ValueError(f"preflight requires committed registry bytes: {reference}")
    storage = profile["storage"]
    for item in ("t5", "siglip2"):
        if not Path(storage[item]).is_dir():
            raise FileNotFoundError(f"{item} assets missing: {storage[item]}")
    os.environ.update(CUDA_VISIBLE_DEVICES="", JUICE_T5_DIR=storage["t5"], JUICE_SIGLIP2_DIR=storage["siglip2"],
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    cfg.validate_training_monitoring()
    result = real_batches(cfg, world, verified)
    if any(version_stamp(file) != expected for file, expected in observed.items()) or git_head() != identity["git_commit"]:
        raise ValueError("recipe or inputs changed during real preflight")
    receipt = {**identity, "status": "READY", "result": result}
    if ready.is_file():
        previous = json.loads(ready.read_text())
        if (previous.get("status") != "READY" or previous.get("result") != result
                or not readiness_matches(previous, identity)):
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


def plan_submission(path, profile, *, fk_wheels=None, overrides=None, max_steps=None, dry_run=False):
    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT, text=True)
    if status:
        print("warning: dirty Git worktree; snapshot includes tracked and non-ignored untracked files",
              file=sys.stderr, flush=True)
    wheel_path = profile.get("fk_wheels") if fk_wheels is None else fk_wheels
    if wheel_path:
        wheel_path = Path(wheel_path).expanduser().resolve()
        offline_wheels(wheel_path)
    payload = load_bytes(path)
    runtime = {"overrides": overrides or {}, "max_steps": max_steps}
    config_path, cfg, world = read_locked_config(path, profile, yaml.safe_load(payload), **runtime)
    return {"config": str(config_path), "profile": profile, "git_commit": git_head(), "git_dirty": bool(status),
            "fk_wheels": str(wheel_path) if wheel_path else None,
            "recipe_lock": str(path), "recipe_digest": content_record(payload)["sha256"],
            "run_name": cfg.run_name, "world_size": world, "global_batch": cfg.batch_size,
            "steps": cfg.num_steps if max_steps is None else max_steps, "runtime": runtime,
            "micro_batch_size": cfg.micro_batch_size, "grad_accum_steps": cfg.grad_accum_steps,
            "output": str(Path(cfg.output_dir) / cfg.run_name)}


def readiness_matches(receipt, identity):
    """Compare stable identities and accept an old repo-path stamp only for the same bound bytes."""
    recorded = {key: receipt.get(key) for key in identity}
    old_files = dict(recorded["files"] or {})
    migrated = False
    for reference, digest in identity["files"].items():
        if not reference.startswith(REPO_SCHEME) or reference in old_files:
            continue
        relatives = [file for file, stamp in old_files.items() if file not in identity["files"]
                     and Path(file).is_absolute() and file.endswith("/" + reference.removeprefix(REPO_SCHEME))
                     and isinstance(stamp, list) and len(stamp) == 2 and stamp[0] == digest["size"]]
        if len(relatives) != 1:
            return False
        del old_files[relatives[0]]
        old_files[reference] = digest
        migrated = True
    if migrated:
        recorded["files"] = old_files
        profile = recorded["profile"]
        if isinstance(profile, dict):
            keys = ("bucket_mount", "recipe_root")
            storage = identity["profile"]["storage"]
            recorded["profile"] = {**profile, "storage": {**{key: storage[key] for key in keys}, **profile["storage"]}}
    return recorded == identity


def submit(plan, *, apsw_wheel=None):
    profile = plan["profile"]
    if profile["backend"] == "h20" and apsw_wheel is not None:
        raise ValueError("H20 uses its packaged APSW runtime; --apsw-wheel is only for 5090")
    directory = OPERATIONS / f"recipe-{plan['run_name']}"
    if os.path.lexists(plan["output"]):
        raise FileExistsError(f"output directory exists: {plan['output']}")
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    write_json(directory / "submit_started.json", plan)
    snapshot = directory / "snapshot"
    archive_snapshot(ROOT, plan["git_commit"], snapshot)

    def job_status(job_id):
        from scripts.launch.aidi_common import prepare_aidi_submit_env

        with prepare_aidi_submit_env():
            return importlib.import_module("deployment.5090.submit.sdk").manager().get_job(job_id).status

    prune_recipe_snapshots(OPERATIONS, directory, job_status)
    config = ["--config", plan["config"], "--locked-profile", profile["name"]]
    target = directory / "submission"
    if profile["backend"] == "5090":
        command = ["-m", "deployment.5090.submit.submit", "submit", *config,
                   "--run-name", plan["run_name"], "--directory", str(target)]
        if apsw_wheel:
            command.extend(["--apsw-wheel", str(apsw_wheel.resolve(strict=True))])
    else:
        command = ["-m", "deployment.H20.submit.submit", *config,
                   "langfang" if profile["target"] == "lfh20" else "beijing", "--directory", str(target)]
    if plan["fk_wheels"]:
        command.extend(["--fk-wheels", plan["fk_wheels"]])
    guarded = [sys.executable, "-B", "-m", "scripts.launch.aidi_common", "--", sys.executable, "-B"]
    environment = {**os.environ, "PYTHONPATH": str(snapshot), "JUICE_FROZEN_COMMIT": plan["git_commit"],
                   "JUICE_RECIPE_LOCK": plan["recipe_lock"], "JUICE_RECIPE_PROFILE": profile["name"],
                   "JUICE_RECIPE_DIGEST": plan["recipe_digest"], LOCK_RUNTIME_ENV: json.dumps(plan["runtime"])}
    if profile["backend"] == "h20":
        subprocess.run([sys.executable, "-B", *command, "--dry-run"], cwd=snapshot, check=True, env=environment)
        command.append("--reuse-prepared")
    subprocess.run([*guarded, *command], cwd=snapshot, check=True,
                   env=environment)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog="Preflight is optional and is never run by submit.")
    parser.add_argument("action", choices=("preflight", "submit"))
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--versioned-ready", action="store_true",
                        help="use a commit-specific READY receipt without replacing an earlier one")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override locked runtime settings")
    parser.add_argument("--max-steps", type=int, help="cap this run without changing the locked LR schedule")
    wheels = parser.add_mutually_exclusive_group()
    wheels.add_argument("--fk-wheels", type=Path, help="override the Profile's offline FK wheel or directory")
    wheels.add_argument("--no-fk-wheels", dest="fk_wheels", action="store_const", const=False,
                        help="skip the offline bundle when the image already provides FK")
    parser.add_argument("--apsw-wheel", type=Path)
    args = parser.parse_args(argv)
    if args.action == "preflight" and (args.dry_run or args.fk_wheels is not None or args.apsw_wheel
                                       or args.set or args.max_steps is not None):
        parser.error("dry-run, wheels and runtime overrides are submit options")
    if args.action == "submit" and args.versioned_ready:
        parser.error("--versioned-ready is a preflight option")
    started = time.monotonic()
    path, profile = args.recipe.resolve(strict=True), cluster_profile(args.profile)
    if args.action == "preflight":
        suffix = f".{git_head()}" if args.versioned_ready else ""
        ready = path.with_name(f"READY.{profile['name']}{suffix}.json")
        print(json.dumps({**preflight(path, profile, ready), "seconds": time.monotonic() - started}), flush=True)
    else:
        plan = plan_submission(path, profile, fk_wheels=args.fk_wheels, dry_run=args.dry_run,
                               overrides=parse_config_overrides(args.set), max_steps=args.max_steps)
        if args.dry_run:
            print(json.dumps({**plan, "seconds": time.monotonic() - started}), flush=True)
        else:
            submit(plan, apsw_wheel=args.apsw_wheel)


if __name__ == "__main__":
    main()
