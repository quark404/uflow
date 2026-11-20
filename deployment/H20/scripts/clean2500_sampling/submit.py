"""Submit Clean2500 task-sampling ablations to the Beijing H20 queue."""

import argparse
from datetime import datetime
import importlib
import json
import logging
import os
from pathlib import Path
import secrets
import shlex
import shutil
import sys


ROOT = Path(__file__).resolve().parents[4]
BUCKET = Path("/horizon-bucket/robot_lab/users/yaoting.huang-labs")
INDEX = (BUCKET / "juice_artifacts/trajectory_task_cache/joint_checked_20261119T1748"
         / "posttrain/robotwin2_clean_2500/indexes")
STATS = BUCKET / "juice_artifacts/xyz_minmax/robotwin2_clean_2500/v1_20261117T201054/stats.json"
RUNTIME_SITE = Path("/jfs-public/smartauto/users/yaoting.huang-labs/uflow-training/h20_1b_2gpu_67_20261110T115850/apsw")
EEF_SITE = Path.home() / ".cache/uflow-runtime/eef-site-cp310"
QUEUE = "project-h20-robot-lab-tcloud-bj"
CLUSTER = "tcloud"
IMAGE = "docker.hobot.cc/imagesys/yaoting.huang-test:uflow-h20-20261030-1"
TASKS = ("action_policy", "goal_prediction", "world_model", "joint_va", "world_model_no_language")
WEIGHTS = {
    "ratio42211": (0.4, 0.1, 0.2, 0.2, 0.1),
    "ratio805": (0.8, 0.05, 0.05, 0.05, 0.05),
    "no_goal": (0.625, 0., 0.125, 0.125, 0.125),
    "no_world": (0.625, 0.125, 0., 0.125, 0.125),
    "no_joint": (0.625, 0.125, 0.125, 0., 0.125),
    "no_nolang": (0.625, 0.125, 0.125, 0.125, 0.),
}
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "*.local.json", ".git", ".result")


def command(name, weights):
    settings = [
        "num_steps=15000", "warmup_steps=1000", "micro_batch_size=64", "grad_accum_steps=2",
        "learning_rate=0.0001", "lr_schedule=cosine", "min_learning_rate=0.000001",
        "data_preparation_ranks=32", "data_preparation_threads=16",
        "num_workers=16", "prefetch=32", "compile_model=true", "mmrit_sdpa_backend=cudnn",
        "mixed_compact_features=true", "mixed_worker_prepare=true", "lambda_img=1.0",
        "tensorboard=true", "tensorboard_dir=/job_tboard", "save_checkpoints=true",
        "ckpt_every=5000", "ckpt_milestones=[]", "log_every=20", "validation_every=1000",
        "validation_trajectory_episodes=100",
    ]
    return [
        "deployment/H20/submit/launcher.py", "--stage", "posttrain_clean",
        "--collection", "data/trajectory/sources/robotwin2_clean_2500.yaml",
        "--action", "eef8", "--state", "same", "--sources", "robotwin2_clean_2500",
        "--task-weights", *(f"{task}={weight}" for task, weight in zip(TASKS, weights)),
        "--eef8-xyz-stats", str(STATS), "--task-cache-dir", str(INDEX),
        "--image-read-mode", "parallel", "--gpus", "2",
        "--output-root", "/job_data/uflow", "--run-name", name, "--set", *settings,
    ]


def job_spec(name, weights, directory, source):
    scratch = f"/tmp/{name}"
    return {
        "job_name": name, "workspace_folder": str(directory / "upload"),
        "docker_image": IMAGE, "input_bucket": "robot_lab,robot_lab2", "output_bucket": None,
        "num_workers": 1, "gpu_per_worker": 2, "cpu_per_worker": 24, "cpu_mem_ratio": 8,
        "wall_time": 10080, "max_retries": 0, "execute": False,
        "job_password": secrets.token_urlsafe(24), "project_id": "horizon-labs", "queue_name": QUEUE,
        "env": {
            "JUICE_CLUSTER_IO_CONFIRMED": "1", "TENSORBOARD_DIR": "/job_tboard",
            "JUICE_T5_DIR": str(BUCKET / "flan-t5-small"),
            "JUICE_SIGLIP2_DIR": str(BUCKET / "siglip2-so400m-patch14-224"),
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
            f'export HOME="{scratch}" TMPDIR="/tmp" HF_HOME="{scratch}/hf" XDG_CACHE_HOME="{scratch}/cache" TORCH_HOME="{scratch}/torch" TRITON_CACHE_DIR="{scratch}/triton" CUDA_CACHE_PATH="{scratch}/cuda" TORCHINDUCTOR_CACHE_DIR="{scratch}/inductor" MPLCONFIGDIR="{scratch}/mpl"',
            'mkdir -p "$HOME" "$HF_HOME" "$XDG_CACHE_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$TORCHINDUCTOR_CACHE_DIR" "$MPLCONFIGDIR"',
            "test -d /job_data && test -w /job_data && test -d /job_tboard && test -w /job_tboard",
            f"test -r {shlex.quote(str(INDEX / 'robotwin2_clean_2500/tasks.sqlite'))}",
            f"test -r {shlex.quote(str(STATS))}",
            "python3 deployment/H20/environment/install_runtime.py --check-only --require-tensorboard",
            "python3 -c 'import apsw, scipy, pytorch_kinematics; print(\"trajectory runtime imports OK\")'",
            "unset NCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME NCCL_IB_DISABLE",
        ],
        "python_launcher": "python3", "python_executable": shlex.join(command(name, weights)),
        "to_upload": [str(source / path) for path in
                      ("juice", "scripts", "deployment/H20", "data", "runtime_site", "eef_site", "pyproject.toml")],
    }


def snapshot(directory):
    source = directory / "source"
    source.mkdir(mode=0o700)
    for relative in ("juice", "scripts", "deployment/H20", "data"):
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(ROOT / relative, destination, ignore=IGNORE)
    shutil.copy2(ROOT / "pyproject.toml", source / "pyproject.toml")
    shutil.copytree(RUNTIME_SITE, source / "runtime_site", ignore=IGNORE)
    shutil.copytree(EEF_SITE, source / "eef_site", ignore=IGNORE)
    return source


def submit(directory, group):
    from robo_orchard_jobs.job_submit.aidi.job_config import JobSubmitParamForAIDI
    from robo_orchard_jobs.job_submit.aidi.submitter import AIDIJobSubmitter

    sys.path.insert(0, str(ROOT))
    sdk = importlib.import_module("deployment.5090.submit.sdk")
    active = sdk.manager().list_jobs(cluster=CLUSTER, queue=QUEUE, history=False, limit=200)
    if any((job.job_name or "").startswith(group + "_") for job in active):
        raise RuntimeError("Matching active jobs exist; inspect receipts before retrying")
    directory.mkdir(parents=True, mode=0o700, exist_ok=False)
    source = snapshot(directory)
    for label, weights in WEIGHTS.items():
        slot = directory / label
        slot.mkdir(mode=0o700)
        name = f"{group}_{label}"
        spec = job_spec(name, weights, slot, source)
        plan = AIDIJobSubmitter(JobSubmitParamForAIDI(**spec)).prepare_submission(str(slot / "submit.local.json"))
        sdk.protect_launcher(slot / "upload/ssh_launcher.py")
        (slot / "submit_started.json").write_text(json.dumps({"run_name": name, "queue": QUEUE}) + "\n")
        job = plan.sdk_submit_config.command_impl()
        receipt = {
            "job_id": job.job_id, "job_name": job.job_name, "queue": QUEUE, "cluster": CLUSTER,
            "weights": dict(zip(TASKS, weights)), "lambda_img": 1., "gpus": 2, "micro": 64, "accum": 2,
            "batch": 256, "steps": 15000, "workers": 16, "prefetch": 32, "snapshot": str(source),
            "output": f"/job_data/uflow/{name}", "tensorboard": f"/job_tboard/{name}",
        }
        (slot / "accepted_job.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--group", default=f"c2s_{datetime.now():%y%m%d_%H%M%S}")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.group.replace("_", "").isalnum() or len(args.group) > 24:
        parser.error("group must contain only letters, digits or underscores and be at most 24 characters")
    if not (INDEX / "robotwin2_clean_2500/tasks.sqlite").is_file() or not STATS.is_file():
        parser.error("Clean2500 bucket index or XYZ statistics are missing")
    if args.dry_run:
        for label, weights in WEIGHTS.items():
            print(json.dumps({"job": f"{args.group}_{label}", "queue": QUEUE,
                              "weights": dict(zip(TASKS, weights)), "command": command(f"{args.group}_{label}", weights)}))
        return
    submit(args.directory.resolve(), args.group)


if __name__ == "__main__":
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    for key in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        os.environ.pop(key, None)
    main()
