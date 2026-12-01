"""Freeze and submit one single-node AIDI simulation campaign."""

import importlib
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess

from evaluation.outputs import writable_output_path
from evaluation.simulation.benchmarks.robotwin2.run import ROBOTWIN_TASKS
from evaluation.simulation.runners.manifest import (
    DEFAULT_MODES, DEFAULT_SEEDS, SMOKE_PRESETS, build_manifest, load_seed_cache,
)


ROOT = Path(__file__).resolve().parents[3]
DEBUG_QUEUE = "project-5090-robot-lab-debug-bcloud-bj"
DEFAULT_QUEUE = "project-5090-horizon-labs-aidc"
STAGED_PREPARED_CACHE = "evaluation/simulation/benchmarks/robotwin2/prepared-cache.json"
CLUSTER_ASSETS = {
    "JUICE_T5_DIR": "/horizon-bucket/robot_lab/users/yaoting.huang-labs/flan-t5-small",
    "JUICE_SIGLIP2_DIR": "/horizon-bucket/robot_lab/users/yaoting.huang-labs/siglip2-so400m-patch14-224",
    "UFLOW_ROBOTWIN_EEF_URDF": "/horizon-bucket/robot_lab2/datasets/all_data/urdf/urdf_v20260814/robotwin/aloha/arx5_description_isaac.pruned.urdf",
}


def submission_spec(args):
    if "/" in args.run_name or args.run_name in (".", "..") or not args.run_name:
        raise ValueError("run name must be a single path component")
    if not args.checkpoint.startswith("/horizon-bucket/"):
        raise ValueError("cluster checkpoint must be a published bucket path")
    queue = args.queue or (DEBUG_QUEUE if args.debug else DEFAULT_QUEUE)
    if "debug" in queue.lower() and not args.debug:
        raise ValueError("use --debug for the 240-minute debug queue")
    preset = getattr(args, "preset", None)
    if args.debug and (not args.tasks or not args.seeds) and preset not in SMOKE_PRESETS:
        raise ValueError("--debug requires explicit --tasks and --seeds for a bounded smoke run")
    if preset and (args.tasks or args.modes or args.seeds):
        raise ValueError("presets cannot be combined with explicit tasks, modes or seeds")
    if preset == "cluster-full" and args.debug:
        raise ValueError("cluster-full cannot run in the debug queue")
    prepared = getattr(args, "prepared_seed_cache", None)
    if prepared is None and preset not in SMOKE_PRESETS and not args.seeds:
        raise ValueError("full RoboTwin submission requires --prepared-seed-cache with frozen instructions; "
                         "use scripts/launch/eval_robotwin.sh or pass the cache path explicitly")
    gpus = args.gpus_per_node or 8
    command = ["run", "--checkpoint", args.checkpoint, "--gpus-per-node", str(gpus),
               "--clients-per-gpu", str(args.clients_per_gpu), "--seed-policy", args.seed_policy,
               "--max-batch-size", str(getattr(args, "max_batch_size", 4)),
               "--batch-wait-ms", str(getattr(args, "batch_wait_ms", 15)),
               "--weights", args.weights, "--steps", str(args.steps), "--execute-horizon",
               str(args.execute_horizon), "--runtime", args.runtime, "--cached-seed-max-retries",
               str(args.cached_seed_max_retries), "--episode-shard-size", str(args.episode_shard_size),
               "--result-root", f"/job_data/uflow/{args.run_name}"]
    if args.unnorm_key:
        command += ["--unnorm-key", args.unnorm_key]
    if args.save_video:
        command.append("--save-video")
    if preset:
        command += ["--preset", preset]
    cache_details = {}
    if prepared is not None:
        prepared = prepared.expanduser().resolve()
        cache = load_seed_cache(prepared)
        if not isinstance(cache, dict) or not isinstance(cache.get("tasks"), dict):
            raise ValueError(f"--prepared-seed-cache must contain a task mapping: {prepared}")
        count, seed_limit = SMOKE_PRESETS.get(preset, (len(ROBOTWIN_TASKS), None))
        manifest = build_manifest(cache, tasks=args.tasks or ROBOTWIN_TASKS[:count],
                                  modes=args.modes or DEFAULT_MODES,
                                  seeds=[int(seed) for seed in args.seeds.split(",")] if args.seeds else None,
                                  shard_size=args.episode_shard_size, seed_policy=args.seed_policy,
                                  seed_limit=seed_limit)
        if any(not episode.get("instruction") for episode in manifest["episodes"]):
            raise ValueError(f"--prepared-seed-cache must provide frozen instructions for every selected episode: "
                             f"{prepared}")
        command += ["--prepared-seed-cache", STAGED_PREPARED_CACHE]
        cache_details["prepared_seed_cache"] = {"source": str(prepared), "episodes": len(manifest["episodes"])}
    if getattr(args, "online_expert_check", False):
        command.append("--online-expert-check")
    if getattr(args, "no_defer_observations", False):
        command.append("--no-defer-observations")
    for name in ("tasks", "modes"):
        if getattr(args, name):
            command += [f"--{name}", *getattr(args, name)]
    if args.seeds:
        command += ["--seeds", args.seeds]
    return {"job_name": args.run_name, "queue_name": queue, "num_workers": 1, "gpu_per_worker": gpus,
            "cpu_per_worker": min(24, 12 * gpus), "cpu_mem_ratio": 8,
            "wall_time": 240 if args.debug else 20160, "docker_image": args.image,
            "output_path": f"/job_data/uflow/{args.run_name}", "command": command, **cache_details}


def cache_submission_spec(args):
    if "/" in args.run_name or args.run_name in (".", "..") or not args.run_name:
        raise ValueError("run name must be a single path component")
    if "debug" in args.queue.lower() and not args.debug:
        raise ValueError("use --debug for the debug queue")
    if args.debug and not args.resume_fallback_failed:
        raise ValueError("debug cache builds require a bounded fallback resume")
    if not args.result_root.is_absolute() or not args.output_file.is_absolute():
        raise ValueError("cluster cache workspace and output must use absolute persistent paths")
    writable_output_path(args.result_root)
    writable_output_path(args.output_file)
    command = ["build-cache", "--result-root", str(args.result_root), "--output-file", str(args.output_file),
               "--clients-per-gpu", str(args.clients_per_gpu), "--seed-policy", args.seed_policy,
               "--runtime", args.runtime, "--cached-seed-max-retries", str(args.cached_seed_max_retries),
               "--episode-shard-size", str(args.episode_shard_size), "--tasks", *args.tasks,
               "--modes", *args.modes]
    if args.seed_cache.resolve() != DEFAULT_SEEDS.resolve():
        command += ["--seed-cache", "evaluation/simulation/benchmarks/robotwin2/submitted-cache.json"]
    if args.seeds:
        command += ["--seeds", args.seeds]
    if args.resume:
        command.append("--resume")
    if args.resume_fallback_failed:
        command.append("--resume-fallback-failed")
    return {"job_name": args.run_name, "queue_name": args.queue, "num_workers": 1,
            "gpu_per_worker": args.gpus_per_node, "cpu_per_worker": min(24, 12 * args.gpus_per_node),
            "cpu_mem_ratio": 8, "wall_time": 240 if args.debug else 20160, "docker_image": args.image,
            "output_path": str(args.output_file), "workspace_path": str(args.result_root), "command": command}


def submit_cache(args):
    plan = cache_submission_spec(args)
    if args.resume_fallback_failed and (args.dry_run or args.resume_inspection_root):
        from evaluation.simulation.runners.cache import inspect_resume
        from evaluation.simulation.__main__ import _cache_settings

        seeds = [int(value) for value in args.seeds.split(",")] if args.seeds else None
        seed_cache = load_seed_cache(args.seed_cache)
        manifest = build_manifest(seed_cache, tasks=args.tasks, modes=args.modes,
                                  seeds=seeds, shard_size=args.episode_shard_size, seed_policy=args.seed_policy)
        plan["resume_inspection"] = inspect_resume(args.resume_inspection_root or args.result_root, manifest,
                                                    _cache_settings(args, seed_cache, manifest))
        if args.resume_inspection_root:
            plan["resume_source"] = str(args.resume_inspection_root.resolve())
            plan["resume_destination"] = str(args.result_root)
    return submit_campaign(args, plan=plan)


def submit_campaign(args, *, plan=None):
    plan = submission_spec(args) if plan is None else plan
    if args.dry_run:
        return {**plan, "submitted": False}
    from robo_orchard_jobs.job_submit.aidi.job_config import JobSubmitParamForAIDI
    from robo_orchard_jobs.job_submit.aidi.submitter import AIDIJobSubmitter

    directory = args.directory.expanduser().resolve()
    directory.mkdir(parents=True, mode=0o700, exist_ok=False)
    source = directory / "source"
    source.mkdir(mode=0o700)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".result", ".git", "*.local.json")
    for name in ("juice", "evaluation", "deployment/model_server"):
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(ROOT / name, target, ignore=ignore)
    if "prepared_seed_cache" in plan:
        shutil.copy2(plan["prepared_seed_cache"]["source"], source / STAGED_PREPARED_CACHE)
    if getattr(args, "seed_cache", DEFAULT_SEEDS).resolve() != DEFAULT_SEEDS.resolve():
        shutil.copy2(args.seed_cache, source / "evaluation/simulation/benchmarks/robotwin2/submitted-cache.json")
    if plan.get("resume_source"):
        staged = source / "evaluation/simulation/cache-resume-source"
        staged.mkdir()
        for name in ("manifest.json", "settings.json", "receipts"):
            source_path = Path(plan["resume_source"]) / name
            if source_path.is_dir():
                shutil.copytree(source_path, staged / name)
            else:
                shutil.copy2(source_path, staged / name)
        patch = Path(plan["resume_source"]) / "fallback_patch.json"
        if patch.exists():
            shutil.copy2(patch, staged / patch.name)
    shutil.copy2(ROOT / "deployment/__init__.py", source / "deployment/__init__.py")
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    git_status = subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True)
    (directory / "git-head.txt").write_text(git_head + "\n")
    (directory / "git-status.txt").write_text(git_status)
    environment = {"UFLOW_SIMULATION_ARGS": json.dumps(plan["command"]),
                   "NVIDIA_DRIVER_CAPABILITIES": "compute,utility,graphics",
                   "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1",
                   "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                   "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "2",
                   "OPENBLAS_NUM_THREADS": "2"}
    environment.update({name: os.environ.get(name, default) for name, default in CLUSTER_ASSETS.items()})
    environment.update(plan.get("environment", {}))
    if plan.get("resume_source"):
        environment["UFLOW_CACHE_RESUME_SOURCE"] = "evaluation/simulation/cache-resume-source"
        environment["UFLOW_CACHE_RESUME_DESTINATION"] = plan["resume_destination"]
    spec = {key: plan[key] for key in ("job_name", "queue_name", "num_workers", "gpu_per_worker",
                                        "cpu_per_worker", "cpu_mem_ratio", "wall_time", "docker_image")}
    spec.update(workspace_folder=str(directory / "upload"), clear_workspace=False,
                input_bucket="robot_lab,robot_lab2", output_bucket=None,
                max_retries=0,
                execute=False, project_id="horizon-labs", job_password=secrets.token_urlsafe(24),
                env=environment, cmd=["set -e",
                     "unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY",
                     'cd "${WORKING_PATH}"', 'export PYTHONPATH="${WORKING_PATH}:${PYTHONPATH:-}"'],
                python_launcher="python3",
                python_executable="evaluation/simulation/runners/cluster_entry.py",
                to_upload=[str(source / name) for name in ("juice", "evaluation", "deployment")])
    proxy_names = ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")
    proxies = {name: os.environ.pop(name) for name in proxy_names if name in os.environ}
    try:
        submission = AIDIJobSubmitter(JobSubmitParamForAIDI(**spec)).prepare_submission(
            str(directory / "submit.local.json"))
        importlib.import_module("deployment.5090.submit.sdk").protect_launcher(directory / "upload/ssh_launcher.py")
        (directory / "submit_started.json").write_text(json.dumps(plan))
        job = submission.sdk_submit_config.command_impl()
    finally:
        os.environ.update(proxies)
    result = {**plan, "job_id": job.job_id, "job_name": job.job_name, "git_head": git_head,
              "submitted": True}
    (directory / "accepted_job.json").write_text(json.dumps(result, indent=2))
    return result
