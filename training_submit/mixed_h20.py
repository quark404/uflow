"""Gate a full-data 4x8 H20 run on measured throughput, then resume to a time budget."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import timedelta
import gc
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


VQA_SOURCES = ("bucket_vqav2_train", "bucket_gqa_train", "bucket_textvqa_train", "bucket_aokvqa_train")
EMBODIED_VQA_SOURCES = (*VQA_SOURCES, "bucket_robo2vlm_train")
ABC_TASKS = ("action_policy", "goal_prediction", "world_model", "joint_va", "joint_la", "joint_lv", "joint_lva")


def cluster_rank(environment):
    if environment.get("JUICE_CLUSTER_IO_CONFIRMED") != "1" or not environment.get("WORKING_PATH"):
        raise ValueError("This entrypoint requires an explicitly confirmed cluster submission")
    rank = int(environment.get("RANK", -1))
    if (int(environment.get("WORLD_SIZE", 0)) != 32 or int(environment.get("LOCAL_WORLD_SIZE", 0)) != 8
            or not 0 <= rank < 32 or int(environment.get("LOCAL_RANK", -1)) != rank % 8):
        raise ValueError("Expected exactly four nodes, eight local ranks each, and 32 total ranks")
    return rank


def validate_recipe(cfg, world_size=32):
    if world_size not in (4, 32):
        raise ValueError("Only the four-GPU local smoke or 32-GPU cluster recipe is supported")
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


def check_pilot(records, result, steps, vqa_sources=VQA_SOURCES):
    if tuple(vqa_sources) not in (VQA_SOURCES, EMBODIED_VQA_SOURCES):
        raise ValueError("Pilot sources must match an approved image-VQA recipe")
    if [record["step"] for record in records] != list(range(1, steps + 1)):
        raise RuntimeError("Pilot did not complete every requested optimizer step")
    if result.get("reason") != "num_steps" or result.get("step") != steps:
        raise RuntimeError("Pilot stopped early")
    for record in records:
        if any(not math.isfinite(value) for value in record.values() if isinstance(value, (int, float))):
            raise RuntimeError("Nonfinite pilot metric")
        if (abs(record["domain_vqa"] - .5) > 1e-6 or abs(record["domain_trajectory"] - .5) > 1e-6
                or not math.isclose(record["loss"], .5 * (record["loss_vqa"] + record["loss_trajectory"]), rel_tol=1e-5, abs_tol=1e-4)
                or not math.isclose(record["loss"], sum(record[f"weighted_loss_{modality}"] for modality in ("V", "L", "A")),
                                    rel_tol=1e-5, abs_tol=1e-4)):
            raise RuntimeError("Pilot domain/window loss identity failed")
    for name in (*ABC_TASKS, "vqa_answer", *(f"source_{source}" for source in vqa_sources)):
        if sum(record.get(f"rows_{name}", 0) for record in records) <= 0:
            raise RuntimeError(f"Pilot did not exercise {name}")
    seconds = records[-1]["sec_per_step"]
    if not 0 < seconds < 4:
        raise RuntimeError(f"Full optimizer-step mean {seconds:.3f}s failed the strict <4s gate; no long training")
    return {"status": "PASS", "steps": steps, "seconds_per_step": seconds,
            "initialization_seconds": records[-1]["elapsed_seconds"] - steps * seconds,
            "checkpoint_seconds": max(1., result["elapsed_seconds"] - records[-1]["elapsed_seconds"]),
            "peak_allocated_gib": max(record["peak_allocated_gib"] for record in records)}


def estimate_plan(pilot, elapsed_seconds, budget_seconds=86400):
    values = (elapsed_seconds, budget_seconds, pilot["seconds_per_step"], pilot["checkpoint_seconds"],
              pilot["initialization_seconds"])
    if any(not math.isfinite(value) or value < 0 for value in values) or not 0 < pilot["seconds_per_step"] < 4:
        raise ValueError("Invalid timing measurements")
    remaining = budget_seconds - elapsed_seconds
    reserve = max(600., 2 * pilot["checkpoint_seconds"])
    interval = max(100, int(3600 / pilot["seconds_per_step"] / 100) * 100)
    step_estimate = 1.05 * pilot["seconds_per_step"] + pilot["checkpoint_seconds"] / interval
    usable = remaining - 1.2 * pilot["initialization_seconds"] - reserve
    additional = int(usable / step_estimate / 100) * 100
    if additional < 100 or remaining <= reserve:
        raise RuntimeError("Insufficient time remains after full-data preparation and final-save reserve")
    return {"num_steps": pilot["steps"] + additional, "ckpt_every": interval,
            "max_runtime_seconds": remaining, "checkpoint_reserve_seconds": reserve,
            "estimated_seconds_per_step_including_periodic_saves": step_estimate,
            "budget_seconds": budget_seconds, "elapsed_before_resume_seconds": elapsed_seconds,
            "data_policy": "reload_and_filter_each_training_start_no_persisted_index"}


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
    from juice.data.adapters.lmdb_vqa import checked_source
    from juice.data.catalog import load_catalog

    root = Path(cfg.output_dir).resolve()
    run_dir = root / cfg.run_name
    if not root.is_relative_to(Path("/jfs-public")) or not os.path.ismount("/jfs-public"):
        raise RuntimeError("Real /jfs-public mount is required; refusing local or bucket output fallback")
    origin = json.loads((run_dir / "jfs_origin.json").read_text())
    if origin.get("run_name") != cfg.run_name or origin.get("writer") != "development_host":
        raise RuntimeError("JFS does not expose the development-host origin marker")
    if shutil.disk_usage(root).free < 200 * 2**30:
        raise RuntimeError("JFS needs at least 200 GiB free for atomic rolling full-state checkpoints")
    host = socket.gethostname()
    if rank % 8 == 0:
        devices = subprocess.check_output([
            "nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip().splitlines()
        if len(devices) != 8 or any("H20" not in name for name in devices):
            raise RuntimeError("Allocated devices must be eight H20 GPUs per node")
        catalog = load_catalog(cfg.dataset_info_path)
        for name in cfg.train_datasets:
            checked_source(catalog[name])
        for path in (source["catalog"], source["splits"]["train"], source["annotations"]["root"]):
            if not Path(path).exists():
                raise FileNotFoundError(path)
        for variable in ("JUICE_T5_DIR", "JUICE_SIGLIP2_DIR"):
            model_dir = Path(os.environ[variable])
            if not (model_dir / "config.json").is_file():
                raise FileNotFoundError(f"Missing offline model at {model_dir}")
        write_json(run_dir / f"node_{rank // 8}_io.json", {"hostname": host, "origin": origin})
    hosts = [None] * 32
    dist.all_gather_object(hosts, host)
    if len(set(hosts)) != 4 or any(len(set(hosts[start:start + 8])) != 1 for start in range(0, 32, 8)):
        raise RuntimeError("Ranks are not placed on four distinct eight-GPU nodes")
    for node in range(4):
        marker = json.loads((run_dir / f"node_{node}_io.json").read_text())
        if marker["origin"] != origin or marker["hostname"] != hosts[node * 8]:
            raise RuntimeError("Cross-node JFS read/write verification failed")
    if rank == 0:
        if (run_dir / "log.jsonl").exists() or (run_dir / "checkpoints").exists():
            raise FileExistsError("Refusing to overwrite an existing training run")
        with (run_dir / "launch.lock").open("x") as stream:
            stream.write(host)
        write_json(run_dir / "cluster_preflight.json", {"status": "PASS", "hosts": hosts[::8], "world_size": 32,
                   "torch": torch.__version__, "cuda": torch.version.cuda, "source": source,
                   "full_data_filtering": "pending; performed by trainer before model/NCCL initialization"})
    dist.barrier()


def cpu_collective(function):
    import torch.distributed as dist

    dist.init_process_group("gloo", timeout=timedelta(minutes=10))
    try:
        return function()
    finally:
        dist.destroy_process_group()


def timeout_handler(signum, frame):
    raise TimeoutError("Cluster phase exceeded its bounded runtime")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/vla/mixed_vqa_abc130k_h20_32gpu.yaml")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--hours", type=float, default=24.)
    parser.add_argument("--pilot-steps", type=int, default=100)
    parser.add_argument("--local-rank", "--local_rank", type=int)
    args = parser.parse_args()
    rank = cluster_rank(os.environ)
    if (not args.run_name or Path(args.run_name).name != args.run_name or args.run_name in (".", "..")
            or not math.isfinite(args.hours) or not 1 <= args.hours <= 24 or args.pilot_steps != 100):
        raise ValueError("Expected a unique run name, a <=24h budget and a 100-step pilot")
    code_root = Path(__file__).resolve().parents[1]
    if Path(os.environ["WORKING_PATH"]).resolve() != code_root:
        raise ValueError("WORKING_PATH must identify the uploaded repository")
    os.chdir(code_root)
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(min(10800, math.ceil(args.hours * 3600)))
    started = time.monotonic()

    import torch
    import torch.distributed as dist
    from juice.train.config import TrainConfig
    from juice.train.trainer import train

    cfg = TrainConfig.from_yaml(args.config, run_name=args.run_name)
    source = validate_recipe(cfg)
    cpu_collective(lambda: preflight(cfg, source, rank))
    run_dir = Path(cfg.output_dir) / cfg.run_name
    pilot_cfg = replace(cfg, log_every=1, ckpt_every=args.pilot_steps, profile_steps=0,
                        max_runtime_seconds=min(10200., args.hours * 3600), checkpoint_reserve_seconds=600.)
    train(pilot_cfg, max_steps=args.pilot_steps)
    gc.collect()
    torch.cuda.empty_cache()

    def calibrate():
        decision = [None]
        if rank == 0:
            records = [json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines() if line]
            result = json.loads((run_dir / "result.json").read_text())
            pilot = check_pilot(records, result, args.pilot_steps, cfg.train_datasets)
            plan = estimate_plan(pilot, time.monotonic() - started, args.hours * 3600)
            decision[0] = plan
            write_json(run_dir / "calibration.json", {"pilot": pilot, "plan": plan, "pilot_result": result})
            print(json.dumps({"event": "cluster_pilot_passed", "pilot": pilot, "plan": plan}), flush=True)
        dist.broadcast_object_list(decision)
        return decision[0]

    plan = cpu_collective(calibrate)
    signal.alarm(math.ceil(plan["max_runtime_seconds"]) + 60)
    resume_cfg = replace(cfg, num_steps=plan["num_steps"], ckpt_every=plan["ckpt_every"],
                         max_runtime_seconds=plan["max_runtime_seconds"],
                         checkpoint_reserve_seconds=plan["checkpoint_reserve_seconds"])
    checkpoint = run_dir / "checkpoints" / f"checkpoint_{args.pilot_steps:06d}.pt"
    train(resume_cfg, resume=str(checkpoint))
    signal.alarm(0)
    if rank == 0:
        result = json.loads((run_dir / "result.json").read_text())
        if result["step"] <= args.pilot_steps:
            raise RuntimeError("Resume did not advance beyond the pilot")
        write_json(run_dir / "cluster_result.json", {"status": "FINISHED", "result": result,
                   "elapsed_seconds": time.monotonic() - started, "plan": plan})


if __name__ == "__main__":
    main()
