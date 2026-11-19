"""Submit the H20 1B full-data recipe with platform TensorBoard."""

import argparse
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import secrets
import shutil
import sys


ROOT = Path(__file__).resolve().parents[3]
RUNTIME_SITE = Path(
    "/jfs-public/smartauto/users/yaoting.huang-labs/uflow-training/"
    "h20_1b_2gpu_67_20261110T115850/apsw"
)
TARGETS = {
    "langfang": ("project-h20-robot-lab-acloud-langfang", "acloud-langfang", 4, 2),
    "beijing": ("project-h20-robot-lab-tcloud-bj", "tcloud", 2, 4),
}
IMAGE = "docker.hobot.cc/imagesys/yaoting.huang-test:uflow-h20-20261030-1"
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "*.local.json", ".result", ".git")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=TARGETS)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=40000)
    parser.add_argument("--reuse-prepared", action="store_true")
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("steps must be positive")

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
            f'export HOME="/tmp/{run_name}" TMPDIR="/tmp/{run_name}/tmp" HF_HOME="/tmp/{run_name}/hf" XDG_CACHE_HOME="/tmp/{run_name}/cache" TORCH_HOME="/tmp/{run_name}/torch" TRITON_CACHE_DIR="/tmp/{run_name}/triton" CUDA_CACHE_PATH="/tmp/{run_name}/cuda" TORCHINDUCTOR_CACHE_DIR="/tmp/{run_name}/inductor"',
            'mkdir -p "$HOME" "$TMPDIR" "$HF_HOME" "$XDG_CACHE_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$TORCHINDUCTOR_CACHE_DIR"',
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
    (directory / "submit_started.json").write_text(json.dumps({"run_name": run_name, "queue": queue}))
    job = plan.sdk_submit_config.command_impl()
    receipt = {"job_id": job.job_id, "job_name": job.job_name, "queue": queue, "cluster": cluster,
               "nodes": nodes, "gpus": world, "micro": 64, "accum": accum, "batch": 4096,
               "steps": args.steps, "output": f"/job_data/uflow/{run_name}",
               "tensorboard": f"/job_tboard/{run_name}", "snapshot": str(source)}
    (directory / "accepted_job.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    main()
