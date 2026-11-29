"""Submit the H20 1B full-data recipe with platform TensorBoard."""

import argparse
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
from types import SimpleNamespace

import yaml

from scripts.launch.aidi_common import prepare_aidi_submit_env
from scripts.launch.cluster_profiles import IMAGES, STORAGE, cluster_profile


ROOT = Path(__file__).resolve().parents[3]
RUNTIME_SITE = Path(
    "/jfs-public/smartauto/users/yaoting.huang-labs/uflow-training/"
    "h20_1b_2gpu_67_20261110T115850/apsw"
)
TARGETS = {
    name: (profile["queue"], profile["cluster"], profile["nodes"], 8 // profile["nodes"])
    for name, key in (("langfang", "lfh20-4x8"), ("beijing", "bjh20-2x8"))
    if (profile := cluster_profile(key))
}
IMAGE = IMAGES["h20"]
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "*.local.json", ".result", ".git")


def git_state():
    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()

    return {"git_head": git("rev-parse", "HEAD"), "git_status_short": git("status", "--short")}


def published_file(value, field, label):
    path = Path(value)
    bucket = Path("/horizon-bucket")
    if not path.is_relative_to(bucket) or not path.resolve().is_relative_to(bucket):
        raise ValueError(f"{field} must reference a published /horizon-bucket {label}")
    if not path.is_file() or not os.access(path, os.R_OK):
        raise FileNotFoundError(f"{field} is not a readable {label}: {path}")


def inspect_checkpoint(config):
    checkpoint = config.get("posttrain_from")
    if checkpoint:
        published_file(checkpoint, "posttrain_from", "checkpoint")
    return checkpoint


def inspect_image_text_recipe(source, config):
    from juice.dataloader.common.shard_catalog import collection_members
    from juice.dataloader.vqa.catalog import load_catalog
    from juice.training.config import TrainConfig

    checkpoint = inspect_checkpoint(config)
    catalog = Path(config.get("dataset_info_path", TrainConfig.dataset_info_path))
    if catalog.is_absolute() or not any((source / catalog).resolve().is_relative_to(source / root)
                                        for root in ("data", "run_recipe")):
        raise ValueError("dataset_info_path must reference a catalog in snapshot data/ or run_recipe/")
    entries = load_catalog(source / catalog)
    names = config.get("train_datasets") or []
    if not names:
        raise ValueError("A recipe without trajectory_config must select image-text datasets")
    for name in names:
        if name not in entries:
            raise ValueError(f"unregistered image-text dataset: {name}")
        if config.get("mixed_streaming_image_text"):
            collection_members(entries[name])
    return {
        "trajectory_sources": [], "trajectory_source_count": 0, "validation_count": 0,
        "image_text_sources": len(names), "image_text_datasets": names, "dataset_info_path": str(catalog),
        "validation_vqa_samples": config.get("validation_vqa_samples", TrainConfig.validation_vqa_samples),
        "posttrain_from": checkpoint,
    }


def inspect_bundle_recipe(collection_path, tasks, config):
    from juice.dataloader.trajectory.collection import collection_sources
    from juice.dataloader.trajectory.common.publication import LOGICAL_EPISODE_SPLIT
    from juice.training.config import TrainConfig
    from juice.training.validation import trajectory_holdout_entries
    from juice.utils.mosaic import SINGLE_TOP

    collection, sources, _ = collection_sources(collection_path, tasks.get("episode_sources"))
    by_name = {item["name"]: item for item in sources}
    indexes = {name: item["task_index"] for name, item in by_name.items() if "task_index" in item}
    index_root = config.get("trajectory_task_cache_dir")
    if len(indexes) != len(sources) and not index_root:
        raise ValueError("Each trajectory source requires a task_index or a shared trajectory_task_cache_dir")
    for name, item in by_name.items():
        published_file(item["catalog"], f"{name}.catalog", "catalog")
        if name in indexes:
            published_file(indexes[name], f"{name}.task_index", "task index")
    if collection.get("merged_catalog"):
        published_file(collection["merged_catalog"], "merged_catalog", "catalog")
    count = config.get("validation_trajectory_episodes", TrainConfig.validation_trajectory_episodes)
    if val_root := config.get("trajectory_val_task_cache_dir"):
        for name, item in by_name.items():
            if item.get("split_policy") != LOGICAL_EPISODE_SPLIT or "val" not in item["splits"]:
                raise ValueError(f"{name}: require a logical published val split")
            published_file(Path(val_root) / name / "tasks.sqlite", f"{name}.val_index", "task index")
            published_file(Path(index_root) / name / "tasks.sqlite", f"{name}.train_index", "task index")
        return {
            "trajectory_sources": list(by_name), "trajectory_source_count": len(sources),
            "index_root": index_root, "validation_index_root": val_root, "validation_count": count,
            "image_text_sources": len(config.get("train_datasets") or []),
            "posttrain_from": inspect_checkpoint(config),
        }
    holdout_config = SimpleNamespace(seed=config.get("seed", TrainConfig.seed),
                                     validation_seed=config.get("validation_seed"),
                                     validation_trajectory_episodes=count)
    _, identities = trajectory_holdout_entries(by_name, holdout_config)
    if len(identities) != count:
        raise ValueError("Fixed validation count differs from the training configuration")
    return {
        "trajectory_sources": list(by_name), "trajectory_source_count": len(sources),
        "task_indexes": indexes, "index_root": index_root, "merged_catalog": collection.get("merged_catalog"),
        "source_camera_layouts": {name: item.get("camera_layout", SINGLE_TOP) for name, item in by_name.items()},
        "image_text_sources": len(config.get("train_datasets") or []),
        "validation_count": count,
        "validation_by_source": {name: sum(source == name for source, _ in identities) for name in by_name},
        "posttrain_from": inspect_checkpoint(config),
    }


def inspect_recipe(source, external_config):
    config_path = source / "run_recipe/train.yaml"
    config = yaml.safe_load(config_path.read_text())
    if not config.get("trajectory_config"):
        return config, {
            "external_config": str(external_config), "remote_config": "run_recipe/train.yaml",
            **inspect_image_text_recipe(source, config),
        }
    task_path = source / config["trajectory_config"]
    tasks = yaml.safe_load(task_path.read_text())
    collection_path = task_path.parent / tasks["episode_config"]
    collection = yaml.safe_load(collection_path.read_text())
    if "source_bundles" in collection:
        return config, {
            "external_config": str(external_config), "remote_config": "run_recipe/train.yaml",
            "validation_manifest": str(collection_path.relative_to(source)
                                       if collection_path.is_relative_to(source) else collection_path) + "#source_bundles",
            **inspect_bundle_recipe(collection_path, tasks, config),
        }
    names = collection["sources"]
    stats = [collection["overrides"][name]["representations"]["xyz_stats"] for name in names]
    identities = [(item["source"], item["episode_id"]) for item in stats[0]["validation_episodes"]]
    if len(set(identities)) != len(identities):
        raise ValueError("Fixed validation identities must be unique")
    if any(name not in names for name, _ in identities):
        raise ValueError("Fixed validation contains a source outside the training collection")
    for name, item in zip(names, stats):
        current = [(entry["source"], entry["episode_id"]) for entry in item["validation_episodes"]]
        if (len(current) != len(identities) or set(current) != set(identities)
                or item["validation_seed"] != stats[0]["validation_seed"]):
            raise ValueError(f"{name}: inconsistent fixed validation identities")
    if len(identities) != config["validation_trajectory_episodes"]:
        raise ValueError("Fixed validation count differs from the training configuration")
    counts = {name: sum(item[0] == name for item in identities) for name in names}
    return config, {
        "external_config": str(external_config),
        "remote_config": "run_recipe/train.yaml",
        "merged_catalog": collection["merged_catalog"],
        "index_root": config["trajectory_task_cache_dir"],
        "trajectory_sources": names,
        "trajectory_source_count": len(names),
        "image_text_sources": len(config["train_datasets"]),
        "validation_manifest": str(collection_path.relative_to(source)) + "#overrides.*.representations.xyz_stats.validation_episodes",
        "validation_count": len(identities),
        "validation_by_source": counts,
    }


def external_submission(args):
    if not args.dry_run and not args.reuse_prepared:
        raise ValueError("Run --dry-run first, then submit with --reuse-prepared")
    directory = args.directory.resolve()
    source = directory / "source"
    config_path = args.config.expanduser().resolve(strict=True)
    source_root = args.source_root.expanduser().resolve(strict=True)
    queue, cluster, nodes, _ = TARGETS[args.target]
    if args.nodes is not None:
        nodes = args.nodes
    gpus = args.gpus_per_node
    locked_profile = getattr(args, "locked_profile", None)
    if locked_profile:
        from scripts.launch.train_recipe import load_worker_recipe

        profile = cluster_profile(locked_profile)
        if profile["backend"] != "h20" or profile["queue"] != queue:
            raise ValueError("locked profile must match the H20 target")
        nodes, gpus = profile["nodes"], profile["gpus_per_node"]
        bound_path, bound_config, _, bound_recipe = load_worker_recipe(
            Path(os.environ["JUICE_RECIPE_LOCK"]), locked_profile, os.environ["JUICE_RECIPE_DIGEST"])
        if bound_path != config_path:
            raise ValueError("config must be the frozen recipe entry point")
    world = nodes * gpus
    report_path = directory / "submission_spec.json"
    if args.reuse_prepared:
        if (directory / "submit_started.json").exists() or not report_path.is_file():
            raise RuntimeError("Only a prepared directory without a submission attempt can be reused")
        previous = json.loads(report_path.read_text())
        if previous["recipe"]["external_config"] != str(config_path) or previous["spec"]["queue_name"] != queue:
            raise ValueError("Prepared recipe or target differs from the requested submission")
    else:
        directory.mkdir(parents=True, mode=0o700)
        source.mkdir(mode=0o700)
        shutil.copytree(config_path.parent, source / "run_recipe", ignore=IGNORE)
        frozen_config = source / "run_recipe/train.yaml"
        if config_path.name != "train.yaml":
            shutil.copy2(config_path, frozen_config)
        settings = yaml.safe_load(frozen_config.read_text())
        has_trajectory = bool(settings.get("trajectory_config"))
        if settings.get("trajectory_config") == "":
            del settings["trajectory_config"]
            frozen_config.write_text(yaml.safe_dump(settings, sort_keys=False))
        elif has_trajectory and not locked_profile and (task_path := Path(settings["trajectory_config"])).is_absolute():
            if not task_path.resolve().is_relative_to(config_path.parent):
                raise ValueError("Absolute trajectory_config must be inside the external recipe directory")
            settings["trajectory_config"] = str(Path("run_recipe") / task_path.resolve().relative_to(config_path.parent))
            frozen_config.write_text(yaml.safe_dump(settings, sort_keys=False))
        for relative in ("juice", "scripts", "deployment/H20", "data", "runtime_site", "eef_site"):
            if relative == "eef_site" and not has_trajectory:
                continue
            origin = source_root / relative
            if relative == "runtime_site" and not origin.exists() and source_root == ROOT:
                origin = RUNTIME_SITE
            if not origin.exists():
                if relative == "eef_site":
                    continue
                raise FileNotFoundError(f"Snapshot input missing: {origin}")
            destination = source / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            ignore = IGNORE
            if relative == "data" and not has_trajectory:
                ignore = lambda path, names: IGNORE(path, names) | (
                    {"trajectory"} if Path(path) == origin else set()
                )
            shutil.copytree(origin, destination, ignore=ignore)
        shutil.copy2(source_root / "pyproject.toml", source / "pyproject.toml")
        if args.fk_wheels:
            wheels = sorted(args.fk_wheels.glob("*.whl"))
            if not any(wheel.is_file() and wheel.name.startswith("pytorch_kinematics-") for wheel in wheels):
                raise ValueError("--fk-wheels must contain the offline pytorch_kinematics wheel and its dependencies")
            wheel_dir = source / "fk_wheels"
            wheel_dir.mkdir()
            for wheel in wheels:
                shutil.copy2(wheel, wheel_dir / wheel.name)

    if locked_profile:
        config, recipe = bound_config.to_dict(), {
            "external_config": str(config_path), "remote_config": str(config_path),
            "trajectory_sources": list(bound_recipe.sources), "trajectory_source_count": len(bound_recipe.sources),
            "image_text_sources": len(bound_recipe.image_text["members"]),
        }
    else:
        config, recipe = inspect_recipe(source, config_path)
    if args.steps is not None and args.steps != config["num_steps"]:
        raise ValueError("External recipe is authoritative: --steps must match its num_steps")
    if config["batch_size"] != world * config["micro_batch_size"] * config["grad_accum_steps"]:
        raise ValueError("External recipe batch size does not match the requested GPU topology")
    launcher = "torchrun"
    executable = f"scripts/train/train.py --config {recipe['remote_config']}"
    preparation_ranks = config.get("data_preparation_ranks") or world
    if preparation_ranks > world:
        if nodes != 1 or not config.get("mixed_training"):
            raise ValueError("Additional CPU preparation ranks require single-node mixed training")
        launcher = "python3"
        executable = (f"-m torch.distributed.run --standalone --nnodes=1 --nproc-per-node={preparation_ranks} "
                      f"-m scripts.train.train --config {recipe['remote_config']} --training-world-size {world}")
    dry_env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    dry_env["PYTHONPATH"] = os.pathsep.join(str(source / item) for item in ("", "eef_site", "runtime_site"))
    dry = subprocess.run(
        [sys.executable, "-m", "scripts.train.train", "--config", recipe["remote_config"],
         "--dry-run", "--world-size", str(world)],
        cwd=source, env=dry_env, text=True, capture_output=True, check=True,
    )
    train_check = json.loads(dry.stdout)
    installer = ("deployment/H20/environment/install_runtime.py"
                 if (source / "deployment/H20/environment/install_runtime.py").is_file()
                 else "deployment/H20/install_runtime.py")
    if not (source / installer).is_file():
        raise FileNotFoundError(f"Runtime installer missing from snapshot: {installer}")
    upload_names = ["juice", "scripts", "deployment/H20", "data", "runtime_site"]
    if (source / "eef_site").is_dir():
        upload_names.append("eef_site")
    if (source / "fk_wheels").is_dir():
        upload_names.append("fk_wheels")
    upload_names.extend(("run_recipe", "pyproject.toml"))
    upload = [str(source / item) for item in upload_names]
    if len({Path(item).name for item in upload}) != len(upload) or not all(Path(item).exists() for item in upload):
        raise ValueError("Upload roots must exist and have distinct remote names")
    run_name = config["run_name"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_name):
        raise ValueError("run_name must be a safe single path component")
    if not Path(config["output_dir"]).resolve().is_relative_to("/job_data"):
        raise ValueError("Cluster output_dir must be under /job_data")
    if not Path(config["tensorboard_dir"]).resolve().is_relative_to("/job_tboard"):
        raise ValueError("Cluster tensorboard_dir must be under /job_tboard")
    spec = {
        "job_name": run_name, "workspace_folder": str(directory / "upload"),
        "docker_image": IMAGE, "input_bucket": STORAGE["buckets"], "output_bucket": None,
        "num_workers": nodes, "gpu_per_worker": gpus, "cpu_per_worker": 24, "cpu_mem_ratio": 8 if gpus == 2 else 16,
        "wall_time": 10080, "max_retries": 0, "execute": False, "project_id": "horizon-labs",
        "queue_name": queue,
        "env": {
            "JUICE_CLUSTER_IO_CONFIRMED": "1", "TENSORBOARD_DIR": "/job_tboard",
            "JUICE_T5_DIR": STORAGE["t5"],
            "JUICE_SIGLIP2_DIR": STORAGE["siglip2"],
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TORCHINDUCTOR_COMPILE_THREADS": "2",
        },
        "cmd": [
            "set -e",
            'file_limit=$(ulimit -Hn); if [ "$file_limit" = unlimited ] || [ "$file_limit" -gt 65536 ]; then file_limit=65536; fi; ulimit -Sn "$file_limit"',
            'cd "${WORKING_PATH}"',
            "mkdir -p deployment && cp -r H20 deployment/H20",
            'export PYTHONPATH="${WORKING_PATH}:${WORKING_PATH}/eef_site:${WORKING_PATH}/runtime_site:/opt/uflow-runtime/lib/python3.10/site-packages:${PYTHONPATH:-}"',
            f'JUICE_RUN_SCRATCH="/tmp/{run_name}"',
            'export HOME="$JUICE_RUN_SCRATCH" HF_HOME="$JUICE_RUN_SCRATCH/hf" XDG_CACHE_HOME="$JUICE_RUN_SCRATCH/cache" TORCH_HOME="$JUICE_RUN_SCRATCH/torch" TRITON_CACHE_DIR="$JUICE_RUN_SCRATCH/triton" CUDA_CACHE_PATH="$JUICE_RUN_SCRATCH/cuda" TORCHINDUCTOR_CACHE_DIR="$JUICE_RUN_SCRATCH/inductor"',
            'mkdir -p "$HOME" "$HF_HOME" "$XDG_CACHE_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$TORCHINDUCTOR_CACHE_DIR"',
            "test -d /job_data && test -w /job_data && test -d /job_tboard && test -w /job_tboard",
            f"python3 {installer} --check-only --require-tensorboard",
            "python3 -c 'import apsw; print(\"APSW and TensorBoard available\")'",
            "unset NCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME NCCL_IB_DISABLE",
        ],
        "python_launcher": launcher,
        "python_executable": executable,
        "to_upload": upload,
    }
    if locked_profile:
        spec["docker_image"] = profile["image"]
        spec["env"].update({key: os.environ[key] for key in
                            ("JUICE_RECIPE_LOCK", "JUICE_RECIPE_PROFILE", "JUICE_RECIPE_DIGEST", "JUICE_FROZEN_COMMIT")})
        if "fk_wheels" in upload_names:
            spec["cmd"].extend([
                'python3 -m pip install --no-index --no-deps --target "$HOME/fk-runtime" fk_wheels/*.whl',
                'export PYTHONPATH="$HOME/fk-runtime:$PYTHONPATH"',
            ])
        spec["cmd"].extend([
            "python3 -c 'import pytorch_kinematics'",
            'mountpoint -q /horizon-bucket/robot_lab && mountpoint -q /horizon-bucket/robot_lab2',
            f'run_dir={STORAGE["output_dir"]}/{run_name}',
            'test "$(readlink -m "$run_dir")" = "$(readlink -f /job_data)/juice_train/' + run_name + '"',
            'if [ "${MACHINE_RANK:-0}" = 0 ]; then mkdir -p /job_data/juice_train; mkdir "$run_dir"; '
            'touch "$run_dir/.launch-ready"; '
            'else timeout 120 bash -c \'until [ -f "$1/.launch-ready" ]; do sleep 1; done\' _ "$run_dir"; fi',
        ])
    report = {
        "recipe": recipe, "spec": spec, "training_config": config, "training_dry_run": train_check,
        "output": str(Path(config["output_dir"]) / run_name),
        "tensorboard": str(Path(config["tensorboard_dir"]) / run_name),
        "snapshot_source": str(source_root), "snapshot": str(source),
    }
    report_json = json.dumps(report, indent=2)
    if args.reuse_prepared and previous != json.loads(report_json):
        raise ValueError("Prepared snapshot or submission specification changed since dry-run")
    if not args.reuse_prepared:
        report_path.write_text(report_json + "\n")
    if args.dry_run:
        print(report_json, flush=True)
        return

    from robo_orchard_jobs.job_submit.aidi.job_config import JobSubmitParamForAIDI
    from robo_orchard_jobs.job_submit.aidi.submitter import AIDIJobSubmitter

    sys.path.insert(0, str(ROOT / "deployment/5090/submit"))
    from sdk import manager, protect_launcher

    active = manager().list_jobs(cluster=cluster, queue=queue, history=False, limit=200)
    if any((job.job_name or "") == run_name or (job.job_name or "").startswith(run_name + "_") for job in active):
        raise RuntimeError(f"An active run named {run_name} already exists")
    plan = AIDIJobSubmitter(JobSubmitParamForAIDI(**spec, job_password=secrets.token_urlsafe(24))).prepare_submission(
        str(directory / "submit.local.json")
    )
    protect_launcher(directory / "upload/ssh_launcher.py")
    state = {"git_commit": os.environ["JUICE_FROZEN_COMMIT"]} if locked_profile else git_state()
    (directory / "submit_started.json").write_text(json.dumps({"run_name": run_name, "queue": queue, **state}) + "\n")
    job = plan.sdk_submit_config.command_impl()
    receipt = {"job_id": job.job_id, "job_name": job.job_name, "queue": queue, "cluster": cluster,
               "output": report["output"], "tensorboard": report["tensorboard"], "snapshot": str(source), **state}
    (directory / "accepted_job.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


@prepare_aidi_submit_env()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=TARGETS)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--reuse-prepared", action="store_true")
    parser.add_argument("--config", type=Path, help="external training YAML")
    parser.add_argument("--locked-profile")
    parser.add_argument("--fk-wheels", type=Path, help="directory of offline FK wheels for a locked recipe")
    parser.add_argument("--nodes", type=int, help="node count for an external training YAML")
    parser.add_argument("--gpus-per-node", choices=(2, 8), type=int, default=8,
                        help="GPU count per external training node (default: 8)")
    parser.add_argument("--source-root", type=Path, default=ROOT, help="training source snapshot to package")
    parser.add_argument("--dry-run", action="store_true", help="prepare and inspect without contacting AIDI")
    args = parser.parse_args()
    if args.locked_profile and (not args.config or args.nodes or args.steps or args.gpus_per_node != 8):
        parser.error("--locked-profile requires an exact external config and no resource overrides")
    if args.fk_wheels and not args.locked_profile:
        parser.error("--fk-wheels requires --locked-profile")
    if args.steps is not None and args.steps <= 0:
        parser.error("steps must be positive")
    if args.nodes is not None and (args.nodes <= 0 or args.config is None):
        parser.error("--nodes requires --config and a positive node count")
    if args.gpus_per_node != 8 and (args.config is None or args.nodes != 1):
        parser.error("--gpus-per-node 2 requires --config and --nodes 1")
    if args.config:
        return external_submission(args)
    if args.dry_run or args.source_root != ROOT:
        parser.error("--dry-run and --source-root require --config")
    if args.steps is None:
        args.steps = 40000

    from robo_orchard_jobs.job_submit.aidi.job_config import JobSubmitParamForAIDI
    from robo_orchard_jobs.job_submit.aidi.submitter import AIDIJobSubmitter

    sys.path.insert(0, str(ROOT / "deployment/5090/submit"))
    from sdk import manager, protect_launcher

    queue, cluster, nodes, accum = TARGETS[args.target]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"uflow_1b_{args.target}_{nodes}x8_b4096_{timestamp}"
    active = manager().list_jobs(cluster=cluster, queue=queue, history=False, limit=200)
    if any((job.job_name or "").startswith(f"uflow_1b_{args.target}_{nodes}x8_b4096_")
           for job in active):
        raise RuntimeError(f"An active {args.target} run already exists")

    directory = args.directory.resolve()
    source = directory / "source"
    if args.reuse_prepared:
        if not (directory / "training_config.json").is_file() or (directory / "submit_started.json").exists():
            raise RuntimeError("Only a prepared directory without a submission attempt can be reused")
        if not (source / "deployment/H20/environment/install_runtime.py").is_file():
            raise RuntimeError("Prepared snapshot has an old H20 runtime layout; prepare a new submission")
        shutil.copy2(Path(__file__), source / "deployment/H20/submit/submit.py")
    else:
        directory.mkdir(parents=True, mode=0o700)
        source.mkdir(mode=0o700)
        for relative in ("juice", "scripts", "deployment/H20", "data"):
            destination = source / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(ROOT / relative, destination, ignore=IGNORE)
        shutil.copy2(ROOT / "pyproject.toml", source / "pyproject.toml")
        shutil.copytree(RUNTIME_SITE, source / "runtime_site", ignore=IGNORE)

    world = nodes * 8
    overrides = {
        "run_name": run_name, "output_dir": "/job_data/uflow",
        "tensorboard_dir": "/job_tboard", "batch_size": 4096,
        "micro_batch_size": 64, "grad_accum_steps": accum,
        "data_preparation_ranks": world, "num_steps": args.steps,
        "log_every": 20, "validation_every": 1000, "save_checkpoints": True,
        "ckpt_every": 5000, "save_keep": 8,
        "ckpt_milestones": list(range(5000, args.steps + 1, 5000)),
    }
    from juice.training.config import TrainConfig

    cfg = TrainConfig.from_yaml(ROOT / "deployment/H20/configs/local_1b_bucket.yaml", **overrides)
    cfg.validate_batch_size(world)
    with (directory / "training_config.json").open("w") as stream:
        json.dump(cfg.to_dict(), stream, indent=2)
    settings = " ".join(f"{key}={json.dumps(value, separators=(',', ':'))}" for key, value in overrides.items())
    spec = {
        "job_name": run_name, "workspace_folder": str(directory / "upload"),
        "docker_image": IMAGE, "input_bucket": "robot_lab,robot_lab2", "output_bucket": None,
        "num_workers": nodes, "gpu_per_worker": 8, "cpu_per_worker": 24, "cpu_mem_ratio": 16,
        "wall_time": 10080, "max_retries": 0, "execute": False,
        "job_password": secrets.token_urlsafe(24), "project_id": "horizon-labs", "queue_name": queue,
        "env": {
            "JUICE_CLUSTER_IO_CONFIRMED": "1", "TENSORBOARD_DIR": "/job_tboard",
            "JUICE_T5_DIR": "/horizon-bucket/robot_lab/users/yaoting.huang-labs/flan-t5-small",
            "JUICE_SIGLIP2_DIR": "/horizon-bucket/robot_lab/users/yaoting.huang-labs/siglip2-so400m-patch14-224",
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TORCHINDUCTOR_COMPILE_THREADS": "2",
        },
        "cmd": [
            "set -e",
            'file_limit=$(ulimit -Hn); if [ "$file_limit" = unlimited ] || [ "$file_limit" -gt 65536 ]; then file_limit=65536; fi; ulimit -Sn "$file_limit"',
            'cd "${WORKING_PATH}"',
            "mkdir -p deployment && mv H20 deployment/",
            'export PYTHONPATH="${WORKING_PATH}:${WORKING_PATH}/runtime_site:/opt/uflow-runtime/lib/python3.10/site-packages:${PYTHONPATH:-}"',
            f'JUICE_RUN_SCRATCH="/tmp/{run_name}"',
            'export HOME="$JUICE_RUN_SCRATCH" HF_HOME="$JUICE_RUN_SCRATCH/hf" XDG_CACHE_HOME="$JUICE_RUN_SCRATCH/cache" TORCH_HOME="$JUICE_RUN_SCRATCH/torch" TRITON_CACHE_DIR="$JUICE_RUN_SCRATCH/triton" CUDA_CACHE_PATH="$JUICE_RUN_SCRATCH/cuda" TORCHINDUCTOR_CACHE_DIR="$JUICE_RUN_SCRATCH/inductor"',
            'mkdir -p "$HOME" "$HF_HOME" "$XDG_CACHE_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$TORCHINDUCTOR_CACHE_DIR"',
            "test -d /job_data && test -w /job_data && test -d /job_tboard && test -w /job_tboard",
            "python3 deployment/H20/environment/install_runtime.py --check-only --require-tensorboard",
            "python3 -c 'import apsw; print(\"APSW and TensorBoard available\")'",
            "unset NCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME NCCL_IB_DISABLE",
        ],
        "python_launcher": "torchrun",
        "python_executable": "scripts/train/train.py --config deployment/H20/configs/local_1b_bucket.yaml --set " + settings,
        "to_upload": [str(source / path) for path in
                      ("juice", "scripts", "deployment/H20", "data", "runtime_site", "pyproject.toml")],
    }
    plan = AIDIJobSubmitter(JobSubmitParamForAIDI(**spec)).prepare_submission(str(directory / "submit.local.json"))
    protect_launcher(directory / "upload/ssh_launcher.py")
    state = git_state()
    (directory / "submit_started.json").write_text(json.dumps({"run_name": run_name, "queue": queue, **state}))
    job = plan.sdk_submit_config.command_impl()
    receipt = {"job_id": job.job_id, "job_name": job.job_name, "queue": queue, "cluster": cluster,
               "nodes": nodes, "gpus": world, "micro": 64, "accum": accum, "batch": 4096,
               "steps": args.steps, "output": f"/job_data/uflow/{run_name}",
               "tensorboard": f"/job_tboard/{run_name}", "snapshot": str(source), **state}
    (directory / "accepted_job.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    main()
