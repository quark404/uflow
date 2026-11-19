"""Prepare and submit the four 5090 RoboTwin pretraining jobs."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import secrets
import shutil

import yaml


ROOT = Path(__file__).resolve().parents[2]
IMAGE = "docker.hobot.cc/imagesys/starvla-fastwam-h20:ubuntu2204-gcc11.4-cu128-nccl2277-torch280-erdma-scipy1153-v1"
FULL_QUEUE = "project-5090-robot-lab-bcloud-bj"
DEBUG_QUEUE = "project-5090-robot-lab-debug-bcloud-bj"
UPLOAD = ("juice", "configs", "data", "deployment/5090", "scripts", "pyproject.toml", "runtime")


def recipe_settings(train, run_name, nodes, task_cache):
    steps = 60000 if nodes == 4 else 500
    interval = 5000 if nodes == 4 else 250
    return {
        **train,
        "run_name": run_name, "output_dir": "/job_data/juice_train", "tensorboard_dir": "/job_tboard",
        "trajectory_config": "deployment/5090/recipe/tasks.yaml", "trajectory_task_cache_dir": task_cache,
        "micro_batch_size": 8, "grad_accum_steps": 16, "batch_size": 4096 if nodes == 4 else 512,
        "num_workers": 16, "prefetch": 32, "num_steps": steps,
        "validation_every": 1000 if nodes == 4 else 250, "ckpt_every": interval,
        "ckpt_milestones": list(range(interval, steps + 1, interval)),
        "save_keep": 12 if nodes == 4 else 2, "save_checkpoints": True, "tensorboard": True,
    }


def prepare(directory, draft_root, runtime, state_cache):
    from juice.training.config import TrainConfig

    directory.mkdir(parents=True, mode=0o700, exist_ok=False)
    timestamp = datetime.now(timezone.utc).strftime("%m%d%H%M%S")
    for mode in ("none", "eef8"):
        draft = draft_root / f"robotwin2_{mode}_4x8_60k/recipe"
        original = yaml.safe_load((draft / "train.yaml").read_text())
        cache = original["trajectory_task_cache_dir"] if mode == "none" else state_cache
        for nodes, label in ((4, "32"), (1, "4")):
            name = f"rw{'n' if mode == 'none' else 's'}{label}_{timestamp}"
            job_dir = directory / name
            source = job_dir / "source"
            for path in UPLOAD[:-1]:
                src, dst = ROOT / path, source / path
                dst.parent.mkdir(parents=True, exist_ok=True)
                if src.is_dir():
                    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".output", ".result"))
                else:
                    shutil.copy2(src, dst)
            shutil.copytree(runtime, source / "runtime", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            recipe = source / "deployment/5090/recipe"
            recipe.mkdir()
            shutil.copy2(draft / "episodes.yaml", recipe / "episodes.yaml")
            tasks = yaml.safe_load((draft / "tasks.yaml").read_text())
            tasks["episode_config"] = "episodes.yaml"
            (recipe / "tasks.yaml").write_text(yaml.safe_dump(tasks, sort_keys=False))
            train = recipe_settings(original, name, nodes, cache)
            (recipe / "train.yaml").write_text(yaml.safe_dump(train, sort_keys=False))
            cfg = TrainConfig.from_yaml(recipe / "train.yaml")
            cfg.validate_batch_size(32 if nodes == 4 else 4)
            cfg.validate_training_monitoring()
            (job_dir / "manifest.json").write_text(json.dumps({
                "run_name": name, "mode": mode, "nodes": nodes,
                "queue": FULL_QUEUE if nodes == 4 else DEBUG_QUEUE,
                "cache": cache, "source": str(source),
            }, indent=2) + "\n")
            print(json.dumps({"prepared": name, "nodes": nodes, "mode": mode, "batch": cfg.batch_size}), flush=True)


def submit(directory, mode):
    from robo_orchard_jobs.job_submit.aidi.job_config import JobSubmitParamForAIDI
    from robo_orchard_jobs.job_submit.aidi.submitter import AIDIJobSubmitter
    from robo_orchard_jobs.job_submit.aidi.aidi_submit_job import AIDISDKSubmitConfig
    from submit_job import manager, protect_launcher, write_json

    api = manager()
    for job_dir in sorted(directory.iterdir()):
        manifest = json.loads((job_dir / "manifest.json").read_text())
        if manifest["mode"] != mode:
            continue
        if (job_dir / "submit_started.json").exists():
            raise RuntimeError(f"Submission already started; inspect its receipt: {job_dir}")
        source = Path(manifest["source"])
        nodes, name, queue = manifest["nodes"], manifest["run_name"], manifest["queue"]
        if any((job.job_name or "").startswith(name) for job in
               api.list_jobs(cluster="bcloud-bj-zone1", queue=queue, history=False, limit=200)):
            raise RuntimeError(f"An active job already has this run name: {name}")
        spec = json.loads((ROOT / "deployment/5090/configs/submit_48gpu_40k.json").read_text())
        spec["cmd"] = [
            "set -e", "unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY",
            "ulimit -Sn 65536", 'cd "${WORKING_PATH}"',
            'export PYTHONPATH="${WORKING_PATH}/runtime:${WORKING_PATH}:${PYTHONPATH:-}"',
            "mkdir -p deployment && mv 5090 deployment/",
            "source deployment/5090/cluster_storage.sh",
        ]
        executable = f"deployment/5090/robotwin_cluster.py --nodes {nodes}"
        if nodes == 4:
            spec["cmd"].extend(["unset NCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME NCCL_IB_DISABLE",
                                "export MACHINE_RANK MAIN_PROCESS_IP"])
            executable += ' --node-rank "$MACHINE_RANK" --master-addr "$MAIN_PROCESS_IP"'
        spec.update(job_name=name, workspace_folder=str(job_dir / "upload"), docker_image=IMAGE,
                    queue_name=queue, num_workers=nodes, gpu_per_worker=8 if nodes == 4 else 4,
                    wall_time=10080 if nodes == 4 else 240, max_retries=0, execute=False,
                    job_password=secrets.token_urlsafe(24), python_launcher="python3",
                    python_executable=executable, to_upload=[str(source / path) for path in UPLOAD])
        spec["env"].update(JUICE_CLUSTER_IO_CONFIRMED="1", JUICE_RUN_NAME=name,
                           OPENBLAS_NUM_THREADS="1", USER="juice", LOGNAME="juice",
                           PYTHON_EXEC="/usr/bin/python", TENSORBOARD_DIR="/job_tboard")
        if nodes == 1:
            spec["env"].update(NCCL_IB_DISABLE="1", NCCL_SOCKET_IFNAME="lo", GLOO_SOCKET_IFNAME="lo")
        plan = AIDIJobSubmitter(JobSubmitParamForAIDI(**spec)).prepare_submission(str(job_dir / "submit.local.json"))
        protect_launcher(job_dir / "upload/ssh_launcher.py")
        write_json(job_dir / "sdk_submit.local.json", json.loads(plan.sdk_submit_config.to_str(format="json")))
        with (job_dir / "submit_started.json").open("x") as stream:
            json.dump({"run_name": name}, stream)
        sdk = AIDISDKSubmitConfig.from_str((job_dir / "sdk_submit.local.json").read_text(), format="json")
        job = sdk.command_impl()
        receipt = {"job_id": job.job_id, "job_name": job.job_name, "queue": queue,
                   "cluster": "bcloud-bj-zone1", "run_directory": f"/job_data/juice_train/{name}"}
        write_json(job_dir / "accepted_job.json", receipt)
        print(json.dumps(receipt), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "submit"))
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--draft-root", type=Path)
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--state-cache")
    parser.add_argument("--mode", choices=("none", "eef8"))
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == "prepare":
        prepare(args.directory.resolve(), args.draft_root.resolve(), args.runtime.resolve(), args.state_cache)
    else:
        submit(args.directory.resolve(), args.mode)


if __name__ == "__main__":
    main()
