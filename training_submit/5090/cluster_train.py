"""Run four-GPU acceptance, local 24-hour training or 48-GPU full training."""

import argparse
from dataclasses import replace
from datetime import timedelta
from glob import has_magic
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

import torch
import torch.distributed as dist
import yaml

from juice.data.adapters.lmdb_vqa import checked_source
from juice.data.catalog import load_catalog
from juice.data.preparation import DataPreparation
from juice.train.config import TrainConfig
from juice.train.tensorboard import tensorboard_directory
from juice.train.trajectory_data import load_training_sources
from juice.train.trainer import train


OUTPUT_ROOT = Path("/job_data/juice_train")
TENSORBOARD_ROOT = Path("/job_tboard")
FORBIDDEN_OUTPUT_ROOTS = (Path("/horizon-bucket"), Path("/jfs-public"))
SMALL_TRAJECTORY_CONFIGS = {
    "training_submit/5090/trajectory_tasks/abc130k_va_full.yaml": "training_submit/5090/trajectory_tasks/abc130k_va_cluster_small.yaml",
    "data/trajectory_tasks/hwm_selected_full.yaml": "training_submit/5090/trajectory_tasks/hwm_selected_small.yaml",
}
CACHE_VARIABLES = ("HOME", "TMPDIR", "HF_HOME", "XDG_CACHE_HOME", "TORCH_HOME", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH",
                   "HF_HUB_CACHE", "HF_ASSETS_CACHE", "HF_DATASETS_CACHE", "TRANSFORMERS_CACHE", "TORCHINDUCTOR_CACHE_DIR")


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def validate_recipe(cfg, *, tensorboard_4gpu=False):
    cfg.validate_batch_size(4 if tensorboard_4gpu else 48)
    expected = (20000, 100, 32, 16) if tensorboard_4gpu else (40000, 100, 32, 16)
    if (cfg.num_steps, cfg.log_every, cfg.data_preparation_ranks, cfg.data_preparation_threads) != expected:
        if tensorboard_4gpu:
            raise ValueError("Expected 20k steps, log100 and 32 preparation ranks x16 I/O")
        raise ValueError("Expected 40k steps, log100 and 32 preparation ranks x16 I/O")
    if (cfg.hidden_size, cfg.depth, cfg.num_heads, cfg.head_dim) != (1280, 16, 20, 64):
        raise ValueError("Expected the 999M model")
    if cfg.max_runtime_seconds is not None or not cfg.save_checkpoints or cfg.init_from:
        raise ValueError("Expected fixed-step training from scratch with checkpoints")
    if not cfg.mixed_training or cfg.train_dataset_samples != [0] * 5:
        raise ValueError("Expected full-data mixed training")
    if not (cfg.compile_model and cfg.mixed_worker_tokenize and cfg.mixed_merge_text):
        raise ValueError("Expected O05CL compile, worker tokenization and text merging")
    if (cfg.num_workers, cfg.prefetch) != (4, 4) or any((
            cfg.mixed_non_blocking, cfg.mixed_pin_memory, cfg.mixed_copy_stream, cfg.mixed_merge_vision,
            cfg.mixed_defer_metrics, cfg.mixed_prepare_tasks, cfg.vqa_compact_index,
            cfg.ema_cache_parameters, cfg.profile_tail, cfg.profile_gc_objects, cfg.profile_image_io,
            cfg.profile_trace_steps, cfg.gc_after_first_step != "off", cfg.trajectory_image_read_mode != "parallel")):
        raise ValueError("Expected O05CL workers4/prefetch4 without experimental options")
    if cfg.train_datasets != ["bucket_vqav2_train", "bucket_gqa_train", "bucket_textvqa_train",
                              "bucket_aokvqa_train", "bucket_robo2vlm_train"]:
        raise ValueError("Expected all five bucket VQA sources")
    if cfg.trajectory_config not in SMALL_TRAJECTORY_CONFIGS:
        raise ValueError("Expected a supported full train trajectory configuration")
    tasks = yaml.safe_load((Path(__file__).resolve().parents[2] / cfg.trajectory_config).read_text())
    if tasks.get("max_episodes") is not None or tasks.get("max_episodes_per_source") is not None:
        raise ValueError("Full trajectory training must not limit episodes")
    if tensorboard_4gpu:
        if (cfg.micro_batch_size, cfg.grad_accum_steps, cfg.ckpt_every, cfg.save_keep,
                cfg.warmup_steps, cfg.learning_rate) != (2, 8, 5000, 4, 5000, 4e-4):
            raise ValueError("Expected micro2/accum8, checkpoint5000/keep4 and warmup5000 to 4e-4")
        if (cfg.ckpt_milestones != [5000, 10000, 15000, 20000] or not cfg.tensorboard
                or cfg.tensorboard_dir != str(TENSORBOARD_ROOT)
                or (cfg.validation_every, cfg.validation_vqa_samples, cfg.validation_trajectory_episodes,
                    cfg.validation_seed, cfg.seed) != (5000, 1000, 100, 4242, 4242)):
            raise ValueError("Expected platform TensorBoard, fixed held-out validation and all four checkpoints")
    elif (cfg.micro_batch_size, cfg.grad_accum_steps, cfg.ckpt_every, cfg.save_keep,
            cfg.warmup_steps, cfg.learning_rate) != (2, 8, 500, 1, 5000, 4e-4) or cfg.ckpt_milestones:
        raise ValueError("Expected micro2/accum8, checkpoint500/keep1 and warmup5000 to 4e-4")


def debug_config(cfg, *, small_data=False):
    validate_recipe(cfg)
    cfg = replace(cfg, batch_size=64, data_preparation_ranks=4, num_steps=100, log_every=10, ckpt_every=50)
    if cfg.validation_every:
        cfg = replace(cfg, validation_every=min(cfg.validation_every, cfg.num_steps))
    if small_data:
        cfg = replace(cfg, train_dataset_samples=[64] * 5,
                      trajectory_config=SMALL_TRAJECTORY_CONFIGS[cfg.trajectory_config])
        if cfg.validation_every:
            cfg = replace(cfg, validation_vqa_samples=min(cfg.validation_vqa_samples, 32),
                          validation_trajectory_episodes=min(cfg.validation_trajectory_episodes, 2))
    cfg.validate_batch_size(4)
    return cfg


def local_24h_config(cfg):
    validate_recipe(cfg)
    cfg = replace(cfg, batch_size=64, data_preparation_ranks=4,
                  num_steps=1000000, max_runtime_seconds=86400)
    cfg.validate_batch_size(4)
    return cfg


def verify_small_data(run_dir, cfg):
    summaries = {}
    with (run_dir / "node_0.console.log").open() as stream:
        for line in stream:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                for key in ("mixed_vqa_sources", "trajectory_tasks"):
                    if key in record:
                        summaries[key] = record[key]
    sources = summaries.get("mixed_vqa_sources", [])
    if (len(sources) != 5 or {source["dataset"]: source["selected"] for source in sources}
            != dict(zip(cfg.train_datasets, [64] * 5))):
        raise RuntimeError("Small-data acceptance requires 64 VQA samples from each of five sources")
    training_episodes = summaries.get("trajectory_tasks", {}).get("episodes")
    held_out_episodes = cfg.validation_trajectory_episodes if cfg.validation_every else 0
    if training_episodes is None or training_episodes + held_out_episodes != 10:
        raise RuntimeError("Small-data acceptance requires exactly 10 trajectories")
    return {"data_scope": "bounded", "trajectory_episodes": 10, "vqa_samples": 320}


def verify_debug_result(run_dir):
    result = json.loads((run_dir / "result.json").read_text())
    if result.get("step") != 100 or result.get("reason") != "num_steps":
        raise RuntimeError("Four-GPU acceptance requires all 100 training steps")
    records = [json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines() if line.strip()]
    if [record["step"] for record in records] != [1, *range(10, 101, 10)]:
        raise RuntimeError("Four-GPU acceptance requires complete training logs")
    if any(not math.isfinite(record["loss"]) or not math.isfinite(record["grad_norm"]) for record in records):
        raise RuntimeError("Four-GPU acceptance requires finite losses and gradients")
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint = checkpoint_dir / "checkpoint_000100.pt"
    if sorted(checkpoint_dir.iterdir()) != [checkpoint]:
        raise RuntimeError("Four-GPU acceptance requires only the latest complete checkpoint")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if payload.get("step") != 100 or any(not payload.get(key) for key in ("model", "ema", "ema_fast", "optimizer")):
        raise RuntimeError("Four-GPU checkpoint readback is incomplete")
    if any(not torch.isfinite(tensor).all().item() for tensor in payload["model"].values()):
        raise RuntimeError("Four-GPU checkpoint contains nonfinite weights")
    return {"event": "cluster_debug_result", "status": "PASS", "training_ranks": 4,
            "preparation_ranks": 4, "preparation_io_threads": 16, "steps": 100,
            "checkpoint_readback": True, "output_directory": str(run_dir),
            "resolved_output_directory": str(run_dir.resolve())}


def storage_preflight(cfg):
    root = Path(cfg.output_dir)
    if root != OUTPUT_ROOT or not root.parent.is_dir():
        raise RuntimeError("Training output must stay under platform /job_data/juice_train")
    platform_root = root.parent.resolve()
    if any(platform_root.is_relative_to(forbidden.resolve()) for forbidden in FORBIDDEN_OUTPUT_ROOTS):
        raise RuntimeError(f"Platform /job_data must not resolve to JFS or bucket storage: {platform_root}")
    resolved_root = platform_root / root.name
    if root.resolve() != resolved_root:
        raise RuntimeError(f"The job_data output must not be redirected below the platform root: {root.resolve()}")
    for variable in CACHE_VARIABLES:
        value = os.environ.get(variable, "")
        if not value or not Path(value).is_absolute() or not Path(value).resolve().is_relative_to("/tmp"):
            raise RuntimeError(f"{variable} must point to node-local /tmp storage")
    run_dir = root / cfg.run_name
    if run_dir.resolve() != resolved_root / cfg.run_name:
        raise RuntimeError(f"The job_data output directory must not be redirected below the platform root: {run_dir.resolve()}")
    if getattr(cfg, "tensorboard", False):
        event_dir = tensorboard_directory(cfg, run_dir)
        if cfg.tensorboard_dir == str(TENSORBOARD_ROOT):
            platform_events = TENSORBOARD_ROOT.resolve()
            if (not TENSORBOARD_ROOT.is_dir()
                    or any(platform_events.is_relative_to(forbidden.resolve()) for forbidden in FORBIDDEN_OUTPUT_ROOTS)
                    or event_dir.resolve() != platform_events / cfg.run_name):
                raise RuntimeError("TensorBoard requires an unredirected platform /job_tboard directory")
            event_dir.mkdir(parents=True, exist_ok=True)
            probe = event_dir / f".write_probe_{os.getpid()}"
            try:
                probe.write_text("tensorboard")
                if probe.read_text() != "tensorboard":
                    raise RuntimeError("Platform TensorBoard write/readback mismatch")
            finally:
                probe.unlink(missing_ok=True)
        elif not event_dir.resolve().is_relative_to(run_dir.resolve()):
            raise RuntimeError("TensorBoard output must remain inside the job_data run directory")
    run_dir.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < 100 * 2**30:
        raise RuntimeError("The job_data volume needs at least 100 GiB free for atomic checkpoints")
    report = {"output_storage": "job_data", "output_directory": str(run_dir), "cache_storage": "/tmp"}
    if getattr(cfg, "tensorboard", False):
        report.update(tensorboard_directory=str(event_dir), resolved_tensorboard_directory=str(event_dir.resolve()))
    return report


def require_bucket_input(path):
    if not Path(path).resolve().is_relative_to("/horizon-bucket"):
        raise ValueError(f"Training input must remain in bucket: {path}")
    if not Path(path).exists():
        raise FileNotFoundError(path)


def check_trajectory_inputs(config_path):
    for source in load_training_sources(config_path):
        require_bucket_input(source["catalog"])
        selection = source["splits"]["train"]
        patterns = (selection["patterns"] + selection.get("exclude_patterns", [])
                    if isinstance(selection, dict) else [selection])
        for pattern in patterns:
            parts = Path(pattern).parts
            stop = next((index for index, part in enumerate(parts) if has_magic(part)), len(parts))
            require_bucket_input(Path(*parts[:stop]))
        for path in source.get("options", {}).get("instruction_paths", []):
            require_bucket_input(path)
        if source.get("annotations"):
            require_bucket_input(source["annotations"]["root"])


def node_preflight(cfg, rank, gpus_per_worker=8):
    if sys.prefix != "/opt/juice-5090":
        raise RuntimeError("The prepared image Python must launch every rank")
    baseline = json.loads(Path("/opt/juice-base-runtime.json").read_text())
    for name, version in baseline["packages"].items():
        if importlib.metadata.version(name) != version:
            raise RuntimeError(f"Base runtime package changed: {name}")
    if torch.__version__ != "2.8.0+cu128" or torch.version.cuda != "12.8" or torch.cuda.nccl.version() != (2, 27, 3):
        raise RuntimeError("Unexpected Torch/CUDA/NCCL runtime")
    if (torch.cuda.device_count() != gpus_per_worker
            or any("5090" not in torch.cuda.get_device_name(device) for device in range(gpus_per_worker))):
        raise RuntimeError(f"Expected {gpus_per_worker} 5090 GPUs per worker")
    storage = storage_preflight(cfg)
    run_dir = Path(cfg.output_dir) / cfg.run_name
    host = socket.gethostname()
    if rank % gpus_per_worker == 0:
        catalog = load_catalog(cfg.dataset_info_path)
        for name in cfg.train_datasets:
            require_bucket_input(catalog[name]["root"])
            checked_source(catalog[name])
        check_trajectory_inputs(cfg.trajectory_config)
        for variable in ("JUICE_T5_DIR", "JUICE_SIGLIP2_DIR"):
            require_bucket_input(os.environ[variable])
            if not (Path(os.environ[variable]) / "config.json").is_file():
                raise FileNotFoundError(os.environ[variable])
        if cfg.tensorboard:
            from torch.utils.tensorboard import SummaryWriter
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

            event_dir = tensorboard_directory(cfg, run_dir)
            with SummaryWriter(str(event_dir)) as writer:
                writer.add_scalar("startup/preflight_ready", 1.0, 0)
                writer.flush()
            events = EventAccumulator(str(event_dir)).Reload()
            if events.Scalars("startup/preflight_ready")[-1].value != 1.0:
                raise RuntimeError("TensorBoard startup event readback failed")
            print(json.dumps({"event": "tensorboard_preflight", "log_directory": str(event_dir),
                              "resolved_directory": str(event_dir.resolve()), "event_readback": True,
                              "scalar": "startup/preflight_ready", "training_started": False}), flush=True)
        marker = {"hostname": host, "storage": storage}
        marker_path = run_dir / f"node_{rank // gpus_per_worker}_io.json"
        write_json(marker_path, marker)
        if json.loads(marker_path.read_text()) != marker:
            raise RuntimeError("Node-local job_data write/readback mismatch")
    return {"hostname": host, "storage": storage}


def preflight(cfg, rank, local_rank, world_size=48, gpus_per_worker=8):
    run_dir = Path(cfg.output_dir) / cfg.run_name
    group = dist.new_group(backend="gloo", timeout=timedelta(minutes=10))
    try:
        preparation = DataPreparation(rank, world_size, group=group)
        report = preparation.checked(lambda: node_preflight(cfg, rank, gpus_per_worker))
        reports = list(preparation.exchange(report))
        hosts = [item["hostname"] for item in reports]
        if (len(set(hosts)) != world_size // gpus_per_worker
                or any(len(set(hosts[start:start + gpus_per_worker])) != 1
                       for start in range(0, world_size, gpus_per_worker))):
            raise RuntimeError("Ranks must occupy the requested distinct GPU workers")
        def record_launch():
            if rank == 0:
                if (run_dir / "log.jsonl").exists() or (run_dir / "checkpoints").exists():
                    raise FileExistsError("Refusing to overwrite an existing training run")
                with (run_dir / "launch.lock").open("x") as stream:
                    stream.write(hosts[0])
                write_json(run_dir / "node_reports.json", reports[::gpus_per_worker])
        preparation.checked(record_launch)
        dist.barrier(group=group)
    finally:
        dist.destroy_process_group(group)
    torch.cuda.set_device(local_rank)
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes / 2**30 < float(os.environ.get("JUICE_MIN_FREE_GPU_GIB", "30")):
        raise RuntimeError("Insufficient GPU memory before distributed training")
    probe = torch.tensor([rank + 1.0], device=f"cuda:{local_rank}")
    try:
        dist.all_reduce(probe)
        if probe.item() != sum(range(1, world_size + 1)):
            raise RuntimeError(f"{world_size}-rank NCCL all-reduce mismatch")
        if rank == 0:
            write_json(run_dir / "cluster_preflight.json", {
                "status": "PASS", "hosts": hosts[::gpus_per_worker], "world_size": world_size,
                "preparation_ranks": cfg.data_preparation_ranks, "preparation_io_threads": cfg.data_preparation_threads,
                "output_storage": "job_data", "output_directory": str(run_dir), "cache_storage": "/tmp",
                "checkpoint_writer_rank": 0, "shared_output_required": False,
                "torch": torch.__version__, "cuda": torch.version.cuda,
                "nccl_loaded": torch.cuda.nccl.version(), "nccl_all_reduce": probe.item(),
            })
        dist.barrier()
    finally:
        del probe
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--run-name", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--debug-4gpu", action="store_true")
    mode.add_argument("--full-48gpu", action="store_true")
    mode.add_argument("--local-4gpu-24h", action="store_true")
    mode.add_argument("--tensorboard-4gpu", action="store_true")
    parser.add_argument("--small-data", action="store_true")
    parser.add_argument("--gpu-preflight", action="store_true")
    args = parser.parse_args()
    if not any((args.debug_4gpu, args.full_48gpu, args.local_4gpu_24h, args.tensorboard_4gpu)):
        raise RuntimeError("Training is blocked without an explicit training mode")
    if args.small_data and not args.debug_4gpu:
        raise ValueError("Small data is only allowed in four-GPU debug mode")
    if args.gpu_preflight and not args.tensorboard_4gpu:
        raise ValueError("Separate GPU preflight is only supported for four-GPU training")
    if not args.run_name or Path(args.run_name).name != args.run_name or args.run_name in (".", ".."):
        raise ValueError("Expected a unique, safe run name")
    world_size, gpus_per_worker = (48, 8) if args.full_48gpu else (4, 4)
    code_root = Path(__file__).resolve().parents[2]
    if os.environ.get("JUICE_CLUSTER_IO_CONFIRMED") != "1" or Path(os.environ.get("WORKING_PATH", "")).resolve() != code_root:
        raise ValueError("WORKING_PATH must identify the uploaded source")
    os.chdir(code_root)
    config = args.config or ("training_submit/5090/configs/mixed_1b_4gpu_20k.yaml" if args.tensorboard_4gpu
                             else "training_submit/5090/configs/mixed_1b_48gpu_40k.yaml")
    cfg = TrainConfig.from_yaml(config, run_name=args.run_name)
    if args.debug_4gpu:
        cfg = debug_config(cfg, small_data=args.small_data)
    elif args.local_4gpu_24h:
        cfg = local_24h_config(cfg)
    else:
        validate_recipe(cfg, tensorboard_4gpu=args.tensorboard_4gpu)
    if args.tensorboard_4gpu and not args.gpu_preflight:
        if "RANK" in os.environ or sys.prefix != "/opt/juice-5090":
            raise RuntimeError("Four-GPU training requires one image Python controller, not an outer torchrun")
        launcher = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1"]
        subprocess.run(launcher + ["--nproc_per_node=4", str(Path(__file__).resolve()),
                                  "--tensorboard-4gpu", "--gpu-preflight", "--config", config,
                                  "--run-name", args.run_name], check=True)
        subprocess.run(launcher + ["--nproc_per_node=32", "-m", "scripts.train.train",
                                  "--config", config, "--training-world-size", "4", "--set",
                                  f"run_name={args.run_name}"], check=True)
        return
    rank, local_rank = int(os.environ.get("RANK", -1)), int(os.environ.get("LOCAL_RANK", -1))
    if (int(os.environ.get("WORLD_SIZE", 0)) != world_size or
            int(os.environ.get("LOCAL_WORLD_SIZE", 0)) != gpus_per_worker or
            not 0 <= rank < world_size or local_rank != rank % gpus_per_worker):
        raise ValueError(f"Expected explicitly confirmed {world_size // gpus_per_worker}x{gpus_per_worker} submission")
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=30))
    try:
        preflight(cfg, rank, local_rank, world_size=world_size, gpus_per_worker=gpus_per_worker)
        if not args.gpu_preflight:
            train(cfg)
    finally:
        dist.destroy_process_group()
    if rank == 0 and args.debug_4gpu:
        run_dir = Path(cfg.output_dir) / cfg.run_name
        result = verify_debug_result(run_dir)
        result.update(optimization_recipe="O05CL", micro_batch_size=cfg.micro_batch_size,
                      grad_accum_steps=cfg.grad_accum_steps, learning_rate=cfg.learning_rate,
                      warmup_steps=cfg.warmup_steps)
        result.update(verify_small_data(run_dir, cfg) if args.small_data else {"data_scope": "full"})
        write_json(run_dir / "cluster_debug_result.json", result)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
