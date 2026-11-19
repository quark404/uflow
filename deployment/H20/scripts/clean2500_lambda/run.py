"""Run four Clean2500 image-loss ablations in two serial GPU lanes."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[4]
BUCKET = Path("/horizon-bucket/robot_lab/users/yaoting.huang-labs")
STATS = BUCKET / "juice_artifacts/xyz_minmax/robotwin2_clean_2500/v1_20261117T201054/stats.json"
INDEX = (BUCKET / "juice_artifacts/trajectory_task_cache/joint_checked_20261119T1748"
         / "posttrain/robotwin2_clean_2500/indexes/robotwin2_clean_2500/tasks.sqlite")
LANES = {"45": ("4,5", ("08", "05")), "67": ("6,7", ("03", "01"))}
LAMBDAS = {"08": 0.8, "05": 0.5, "03": 0.3, "01": 0.1}
WEIGHTS = {"action_policy": 0.6, "goal_prediction": 0.1, "world_model": 0.1,
           "joint_va": 0.1, "world_model_no_language": 0.1}
OUTPUT_BASE = Path("/jfs-public/smartauto/users/yaoting.huang-labs/uflow-training")
SCRATCH_BASE = Path("/tmp/yaoting.huang-labs/uflow")


def gpu_check(devices):
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    info = {int(row[0]): (int(row[1]), int(row[2]))
            for row in (line.split(",") for line in rows.splitlines())}
    for device in map(int, devices.split(",")):
        if device not in info or info[device][0] > 1024 or info[device][1] < 81920:
            raise RuntimeError(f"GPU {device} is occupied or has less than 80 GiB free: {info.get(device)}")


def prepare(output, index_dir):
    sys.path.insert(0, str(ROOT))
    from juice.training.config import TrainConfig
    from juice.training.recipes.robotwin2 import (
        load_xyz_statistics, robotwin2_trajectory_recipe, select_trajectory_tasks, write_robotwin2_recipe,
    )

    base = TrainConfig.from_yaml(
        ROOT / "deployment/H20/configs/local_1b_bucket.yaml",
        num_steps=15000, warmup_steps=1000, micro_batch_size=64, grad_accum_steps=2,
        learning_rate=1e-4, lr_schedule="cosine", min_learning_rate=1e-6,
        data_preparation_ranks=32, data_preparation_threads=16, num_workers=16, prefetch=32,
        compile_model=True, mmrit_sdpa_backend="cudnn", tensorboard=True, save_checkpoints=True,
        ckpt_every=5000, ckpt_milestones=[], log_every=20, validation_every=1000,
        validation_trajectory_episodes=100, mixed_compact_features=True, mixed_worker_prepare=True,
    )
    for label, weight in LAMBDAS.items():
        cfg, collection, tasks = robotwin2_trajectory_recipe(
            base, ROOT / "data/trajectory/sources/robotwin2_clean_2500.yaml",
            ROOT / "data/trajectory/tasks/robotwin.yaml", action="eef8", state="eef8",
            stage="posttrain_clean", sources=["robotwin2_clean_2500"], xyz_stats=load_xyz_statistics(STATS),
        )
        cfg, tasks = select_trajectory_tasks(cfg, tasks, weights=WEIGHTS)
        name = f"lambda_{label}"
        cfg = replace(cfg, run_name=name, output_dir=str(output), tensorboard_dir=str(output / "tensorboard"),
                      trajectory_task_cache_dir=str(index_dir), trajectory_image_read_mode="parallel",
                      lambda_img=weight, batch_size=256)
        cfg.validate_batch_size(2)
        cfg.validate_training_monitoring()
        write_robotwin2_recipe(output / name / "recipe", cfg, collection, tasks, allow_jfs=True)


def lane(name, output, operation):
    devices, labels = LANES[name]
    status_path = output / f"lane_{name}.json"
    env = dict(os.environ)
    env.update({
        "CUDA_VISIBLE_DEVICES": devices, "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "GLOO_SOCKET_IFNAME": "lo", "NCCL_SOCKET_IFNAME": "lo", "NCCL_IB_DISABLE": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TORCHINDUCTOR_COMPILE_THREADS": "2",
        "JUICE_T5_DIR": str(BUCKET / "flan-t5-small"),
        "JUICE_SIGLIP2_DIR": str(BUCKET / "siglip2-so400m-patch14-224"),
        "TMPDIR": "/tmp", "PYTHONPATH": str(ROOT),
    })
    prefix = Path(sys.executable).resolve().parents[1]
    libraries = prefix / "lib/python3.11/site-packages/nvidia"
    env["LD_LIBRARY_PATH"] = ":".join(
        [str(libraries / "cudnn/lib"), str(libraries / "nccl/lib"), env.get("LD_LIBRARY_PATH", "")])
    for label in labels:
        run_name = f"lambda_{label}"
        status = {"lane": name, "gpus": devices, "run": run_name, "lambda_img": LAMBDAS[label],
                  "state": "starting", "pid": os.getpid()}
        status_path.write_text(json.dumps(status, indent=2) + "\n")
        try:
            gpu_check(devices)
            scratch = SCRATCH_BASE / f"c2500-{operation.name}-{name}-{label}"
            scratch.mkdir(parents=True, exist_ok=False)
            env.update({"HOME": str(scratch), "HF_HOME": str(scratch / "hf"),
                        "XDG_CACHE_HOME": str(scratch / "cache"), "TORCH_HOME": str(scratch / "torch"),
                        "TRITON_CACHE_DIR": str(scratch / "triton"), "CUDA_CACHE_PATH": str(scratch / "cuda"),
                        "TORCHINDUCTOR_CACHE_DIR": str(scratch / "inductor")})
            command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
                       "--nproc-per-node=32", "-m", "scripts.train.train", "--config",
                       str(output / run_name / "recipe/train.yaml"), "--training-world-size", "2"]
            status["state"] = "running"
            status_path.write_text(json.dumps(status, indent=2) + "\n")
            with (output / f"{run_name}.log").open("x") as log:
                subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        except Exception as error:
            status.update(state="failed", error=str(error))
            status_path.write_text(json.dumps(status, indent=2) + "\n")
            raise
        status.update(state="completed")
        status_path.write_text(json.dumps(status, indent=2) + "\n")


def start():
    for devices, _ in LANES.values():
        gpu_check(devices)
    run_id = datetime.now().strftime("c2500-lambda-%Y%m%d-%H%M%S") + f"-{os.getpid()}"
    operation = Path.home() / "uflow-operations" / run_id
    output = OUTPUT_BASE / datetime.now().strftime("%Y-%m-%d") / run_id
    operation.mkdir(parents=True, exist_ok=False)
    output.mkdir(parents=True, exist_ok=False)
    snapshot = operation / "source"
    snapshot.mkdir()
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".result", ".git")
    for name in ("juice", "scripts", "deployment", "data"):
        shutil.copytree(ROOT / name, snapshot / name, symlinks=True, ignore=ignore)
    shutil.copy2(ROOT / "pyproject.toml", snapshot / "pyproject.toml")
    index_dir = operation / "index"
    source_dir = index_dir / "robotwin2_clean_2500"
    source_dir.mkdir(parents=True)
    (source_dir / "tasks.sqlite").symlink_to(INDEX)
    script = snapshot / "deployment/H20/scripts/clean2500_lambda/run.py"
    subprocess.run([sys.executable, str(script), "prepare", str(output), str(index_dir)],
                   cwd=snapshot, check=True)
    processes = {}
    for name in LANES:
        with (output / f"lane_{name}.log").open("x") as log:
            process = subprocess.Popen([sys.executable, str(script), "lane", name, str(output), str(operation)],
                                       cwd=snapshot, stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        processes[name] = process.pid
    receipt = {"output": str(output), "snapshot": str(snapshot), "task_index": str(INDEX),
               "stats": str(STATS), "lane_pids": processes, "lanes": LANES, "lambda_img": LAMBDAS}
    (output / "launch.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("start")
    preparation = commands.add_parser("prepare")
    preparation.add_argument("output", type=Path)
    preparation.add_argument("index_dir", type=Path)
    worker = commands.add_parser("lane")
    worker.add_argument("name", choices=LANES)
    worker.add_argument("output", type=Path)
    worker.add_argument("operation", type=Path)
    args = parser.parse_args()
    if args.command == "start":
        start()
    elif args.command == "prepare":
        prepare(args.output, args.index_dir)
    else:
        lane(args.name, args.output, args.operation)


if __name__ == "__main__":
    main()
