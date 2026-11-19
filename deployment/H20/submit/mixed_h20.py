"""Train continuously from scratch on 3x8 or 4x8 H20 without a pilot or resume."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import time

import yaml

from deployment.H20.submit.job_storage import job_output_root
from deployment.H20.submit.environment import prepare_environment


VQA_SOURCES = ("bucket_vqav2_train", "bucket_gqa_train", "bucket_textvqa_train", "bucket_aokvqa_train")
EMBODIED_VQA_SOURCES = (*VQA_SOURCES, "bucket_robo2vlm_train")
ABC_TASKS = ("action_policy", "goal_prediction", "world_model", "joint_va", "joint_la", "joint_lv", "joint_lva")


def cluster_rank(environment):
    if environment.get("JUICE_CLUSTER_IO_CONFIRMED") != "1" or not environment.get("WORKING_PATH"):
        raise ValueError("This entrypoint requires an explicitly confirmed cluster submission")
    rank = int(environment.get("RANK", -1))
    world = int(environment.get("WORLD_SIZE", 0))
    if (world not in (24, 32) or int(environment.get("LOCAL_WORLD_SIZE", 0)) != 8
            or not 0 <= rank < world or int(environment.get("LOCAL_RANK", -1)) != rank % 8):
        raise ValueError("Expected three or four nodes, eight local ranks each, and 24 or 32 total ranks")
    return rank


def validate_recipe(cfg, world_size=32):
    if world_size not in (4, 24, 32):
        raise ValueError("Only the four-GPU local smoke or 24/32-GPU cluster recipe is supported")
    if (not cfg.mixed_training or cfg.init_from or cfg.image_space != "siglip2"
            or (cfg.hidden_size, cfg.depth, cfg.num_heads, cfg.head_dim) != (1792, 26, 28, 64)
            or (cfg.micro_batch_size, cfg.grad_accum_steps, cfg.batch_size) != (4, 4, 16 * world_size)
            or (cfg.image_size, cfg.text_canvas, cfg.action_horizon, cfg.action_dim) != (224, 128, 16, 32)
            or cfg.action_mode != "padded" or cfg.action_normalization != "hwm_affine"
            or tuple(cfg.train_datasets) not in (VQA_SOURCES, EMBODIED_VQA_SOURCES)
            or cfg.train_dataset_samples != [0] * len(cfg.train_datasets)
            or cfg.vqa_source_weights != [1.] * len(cfg.train_datasets)
            or list(cfg.mixed_domain_cycle) != ["vqa", "trajectory"]
            or set(cfg.vla_tasks) != {"vqa_answer", *ABC_TASKS}
            or cfg.compile_model or cfg.ddp_bf16_compress or not cfg.ddp_gradient_as_bucket_view
            or not cfg.save_checkpoints or cfg.save_keep != 1 or cfg.ckpt_milestones):
        raise ValueError("Expected full V/L/A micro4/accum4, equal-weight image VQA sources and full ABC data")
    task_path = Path(cfg.trajectory_config).resolve()
    tasks = yaml.safe_load(task_path.read_text())
    if (tasks.get("cameras") != ["top"] or tasks.get("image_size") != 224
            or any(key in tasks for key in ("max_episodes", "max_episodes_per_source", "episode_sources"))
            or {rule["name"] for rule in tasks["tasks"]} != set(ABC_TASKS)
            or any(rule.get("anchor_stride", 1) != 1 or rule.get("horizon", 16) != 16 for rule in tasks["tasks"])):
        raise ValueError("Expected full ABC train tasks, all seven objectives and the top camera only")
    source = yaml.safe_load((task_path.parent / tasks["episode_config"]).read_text())
    if (source.get("name") != "abc130k" or source.get("adapter") != "abc130k_lmdb"
            or source.get("annotations", {}).get("language") != "en"):
        raise ValueError("Expected the English ABC WAM source")
    return source


def continuous_plan(num_steps, elapsed_seconds, budget_seconds=86400):
    if (isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps <= 100
            or any(not math.isfinite(value) or value < 0 for value in (elapsed_seconds, budget_seconds))):
        raise ValueError("Invalid continuous training budget")
    remaining = budget_seconds - elapsed_seconds
    if remaining <= 600:
        raise RuntimeError("Insufficient time remains for training and the final checkpoint")
    return {"num_steps": num_steps, "ckpt_every": 900,
            "max_runtime_seconds": remaining, "checkpoint_reserve_seconds": 600.,
            "budget_seconds": budget_seconds, "execution_mode": "continuous_from_scratch",
            "data_policy": "prepare_once_no_persisted_index"}


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        json.dump(payload, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def preflight(cfg, source, rank):
    import torch
    import torch.distributed as dist
    from juice.dataloader.vqa.adapters.lmdb_vqa import checked_source
    from juice.dataloader.vqa.catalog import load_catalog
    from juice.dataloader.common.preparation import DataPreparation

    world = dist.get_world_size()
    preparation = DataPreparation(rank, world)
    root = preparation.checked(lambda: job_output_root(cfg.output_dir))
    run_dir = root / cfg.run_name
    host = socket.gethostname()

    def check_node():
        if rank % 8:
            return None
        devices = subprocess.check_output([
            "nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip().splitlines()
        if len(devices) != 8 or any("H20" not in name for name in devices):
            raise RuntimeError("Allocated devices must be eight H20 GPUs per node")
        catalog = load_catalog(cfg.dataset_info_path)
        inputs = [source["catalog"], *source["splits"].values(), source["annotations"]["root"]]
        for name in cfg.train_datasets:
            inputs.append(catalog[name]["root"])
            checked_source(catalog[name])
        for variable in ("JUICE_T5_DIR", "JUICE_SIGLIP2_DIR"):
            model_dir = Path(os.environ[variable])
            inputs.append(str(model_dir))
            if not (model_dir / "config.json").is_file():
                raise FileNotFoundError(f"Missing offline model at {model_dir}")
        for path in inputs:
            original = Path(path)
            if (not original.is_relative_to(Path("/horizon-bucket"))
                    or not original.resolve().is_relative_to(Path("/horizon-bucket").resolve())):
                raise ValueError(f"This recipe only accepts existing bucket inputs: {path}")
            if not original.exists():
                raise FileNotFoundError(path)
        root.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(root).free
        if free < 200 * 2**30:
            raise RuntimeError("Each node needs at least 200 GiB free under /job_data for checkpoints")
        run_dir.mkdir(parents=True, exist_ok=True)
        if (run_dir / "log.jsonl").exists() or (run_dir / "checkpoints").exists():
            raise FileExistsError("Refusing to overwrite an existing training run")
        with (run_dir / f"node_{rank // 8}.lock").open("x") as stream:
            stream.write(host)
        return {"node": rank // 8, "hostname": host, "free_bytes": free, "output_dir": str(run_dir)}

    node = preparation.checked(check_node)
    nodes = [item for item in preparation.exchange(node) if item is not None]
    hosts = [None] * world
    dist.all_gather_object(hosts, host)
    if len(set(hosts)) != world // 8 or any(len(set(hosts[start:start + 8])) != 1 for start in range(0, world, 8)):
        raise RuntimeError("Ranks are not placed on distinct eight-GPU nodes")
    preparation.checked(lambda: prepare_environment(root))
    preparation.checked(lambda: write_json(run_dir / "cluster_preflight.json", {
        "status": "PASS", "hosts": hosts[::8], "nodes": nodes, "world_size": world,
        "torch": torch.__version__, "cuda": torch.version.cuda, "source": source,
        "storage": "bucket_inputs_readonly_job_data_outputs_continuous_training",
        "full_data_filtering": "pending; performed by trainer before model/NCCL initialization",
    }) if rank == 0 else None)
    dist.barrier()


def cpu_collective(function):
    import torch.distributed as dist
    from juice.utils.distributed import init_process_group

    init_process_group("gloo", timeout=timedelta(minutes=30))
    try:
        return function()
    finally:
        dist.destroy_process_group()


def timeout_handler(signum, frame):
    raise TimeoutError("Cluster phase exceeded its bounded runtime")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="deployment/H20/configs/mixed_vqa_abc130k_h20_32gpu.yaml")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--hours", type=float, default=24.)
    parser.add_argument("--num-steps", type=int, default=21900)
    parser.add_argument("--local-rank", "--local_rank", type=int)
    args = parser.parse_args()
    rank = cluster_rank(os.environ)
    if (not args.run_name or Path(args.run_name).name != args.run_name or args.run_name in (".", "..")
            or not math.isfinite(args.hours) or not 1 <= args.hours <= 24 or args.num_steps <= 100):
        raise ValueError("Expected a unique run name, a <=24h budget and more than 100 training steps")
    code_root = Path(__file__).resolve().parents[3]
    if Path(os.environ["WORKING_PATH"]).resolve() != code_root:
        raise ValueError("WORKING_PATH must identify the uploaded repository")
    os.chdir(code_root)
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(min(10800, math.ceil(args.hours * 3600)))
    started = time.monotonic()

    from juice.training.config import TrainConfig
    from juice.training.engine import train

    world = int(os.environ["WORLD_SIZE"])
    cfg = TrainConfig.from_yaml(args.config, run_name=args.run_name, batch_size=16 * world)
    cfg.validate_training_monitoring()
    source = validate_recipe(cfg, world_size=world)
    cpu_collective(lambda: preflight(cfg, source, rank))
    run_dir = Path(cfg.output_dir) / cfg.run_name
    plan = continuous_plan(args.num_steps, 0., args.hours * 3600)
    signal.alarm(math.ceil(plan["max_runtime_seconds"]) + 60)
    cfg = replace(cfg, log_every=10, profile_steps=0, num_steps=plan["num_steps"],
                  ckpt_every=plan["ckpt_every"], max_runtime_seconds=plan["max_runtime_seconds"],
                  checkpoint_reserve_seconds=plan["checkpoint_reserve_seconds"])
    if rank == 0:
        write_json(run_dir / "training_plan.json", plan)
        print(json.dumps({"event": "continuous_training_start", "plan": plan}), flush=True)
    train(cfg)
    signal.alarm(0)
    if rank == 0:
        result = json.loads((run_dir / "result.json").read_text())
        write_json(run_dir / "cluster_result.json", {"status": "FINISHED", "result": result,
                   "elapsed_seconds": time.monotonic() - started, "plan": plan})


if __name__ == "__main__":
    main()
