"""Launch one frozen RoboTwin mixed-training recipe on the 5090 platform."""

import argparse
import json
from pathlib import Path
import resource
import shutil
import subprocess
import sys


CONFIG = "deployment/5090/recipe/train.yaml"


def training_command(nodes, node_rank, master_addr):
    world = 32 if nodes == 4 else 4
    address = master_addr if nodes == 4 else "127.0.0.1"
    return [
        sys.executable, "-m", "torch.distributed.run", f"--nnodes={nodes}",
        f"--nproc-per-node={32 // nodes}", f"--node-rank={node_rank}",
        f"--master-addr={address}", "--master-port=1227", "--max-restarts=0",
        "-m", "scripts.train.train", "--config", CONFIG,
        "--training-world-size", str(world),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, choices=(1, 4), required=True)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--master-addr")
    args = parser.parse_args()

    from cluster_train import storage_preflight, tensorboard_preflight
    from juice.training.config import TrainConfig

    cfg = TrainConfig.from_yaml(CONFIG)
    cfg.validate_batch_size(32 if args.nodes == 4 else 4)
    storage_preflight(cfg)
    if resource.getrlimit(resource.RLIMIT_NOFILE)[0] < 65536:
        raise RuntimeError("The training worker requires a 65536 file-descriptor limit")
    required = {"/dev/shm": 64, "/tmp": 32, cfg.output_dir: 512 if args.nodes == 4 else 100}
    available = {path: shutil.disk_usage(path).free / 2**30 for path in required}
    if any(available[path] < minimum for path, minimum in required.items()):
        raise RuntimeError(f"Insufficient free GiB: required={required}, available={available}")
    print(json.dumps({"event": "training_resources", "free_gib": available}), flush=True)
    if args.node_rank == 0:
        tensorboard_preflight(cfg)
    output = Path(cfg.output_dir) / cfg.run_name / f"gpu_node{args.node_rank}.csv"
    with output.open("x") as stream:
        monitor = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,power.draw",
             "--format=csv", "-lms", "1000"], stdout=stream)
        try:
            subprocess.run(training_command(args.nodes, args.node_rank, args.master_addr), check=True)
        finally:
            monitor.terminate()
            monitor.wait()


if __name__ == "__main__":
    main()
