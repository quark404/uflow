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

from juice.dataloader.vqa.adapters.lmdb_vqa import checked_source
from juice.dataloader.vqa.catalog import load_catalog
from juice.dataloader.common.preparation import DataPreparation
from juice.training.config import TrainConfig
from juice.training.monitoring.tensorboard import create_tensorboard_writer, tensorboard_directory
from juice.dataloader.trajectory.loader import load_training_sources
from juice.training.engine import train
from scripts.launch.cluster_profiles import STORAGE


OUTPUT_ROOT = Path(STORAGE["output_dir"])
TENSORBOARD_ROOT = Path(STORAGE["tensorboard_dir"])
NODE_CACHE_ROOT = Path(STORAGE["node_cache_root"])
FORBIDDEN_OUTPUT_ROOTS = (Path("/horizon-bucket"), Path("/jfs-public"))
SMALL_TRAJECTORY_CONFIGS = {
    "deployment/5090/configs/trajectory_tasks/abc130k_va_full.yaml": "deployment/5090/configs/trajectory_tasks/abc130k_va_cluster_small.yaml",
    "data/trajectory/tasks/hwm_selected.yaml": "deployment/5090/configs/trajectory_tasks/hwm_selected_small.yaml",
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
    if (cfg.num_workers, cfg.prefetch) != (16, 32) or any((
            cfg.mixed_non_blocking, cfg.mixed_pin_memory, cfg.mixed_copy_stream, cfg.mixed_merge_vision,
            cfg.mixed_defer_metrics, cfg.mixed_prepare_tasks, cfg.vqa_compact_index,
            cfg.ema_cache_parameters, cfg.profile_tail, cfg.profile_gc_objects, cfg.profile_image_io,
            cfg.profile_trace_steps, cfg.gc_after_first_step != "off", cfg.trajectory_image_read_mode != "parallel")):
        raise ValueError("Expected workers16/prefetch32 without experimental options")
    if cfg.train_datasets != ["bucket_vqav2_train", "bucket_gqa_train", "bucket_textvqa_train",
                              "bucket_aokvqa_train", "bucket_robo2vlm_train"]:
        raise ValueError("Expected all five bucket VQA sources")
    if cfg.trajectory_config not in SMALL_TRAJECTORY_CONFIGS:
        raise ValueError("Expected a supported full train trajectory configuration")
    tasks = yaml.safe_load((Path(__file__).resolve().parents[3] / cfg.trajectory_config).read_text())
    if tasks.get("max_episodes") is not None or tasks.get("max_episodes_per_source") is not None:
        raise ValueError("Full trajectory training must not limit episodes")
    if tensorboard_4gpu:
        if (cfg.micro_batch_size, cfg.grad_accum_steps, cfg.ckpt_every, cfg.save_keep,
                cfg.warmup_steps, cfg.learning_rate) != (8, 8, 5000, 4, 5000, 4e-4):
            raise ValueError("Expected micro8/accum8, checkpoint5000/keep4 and warmup5000 to 4e-4")
        if (cfg.ckpt_milestones != [5000, 10000, 15000, 20000] or not cfg.tensorboard
                or cfg.tensorboard_dir != str(TENSORBOARD_ROOT)
                or (cfg.validation_every, cfg.validation_vqa_samples, cfg.validation_trajectory_episodes,
                    cfg.validation_seed, cfg.seed) != (5000, 1000, 100, 4242, 4242)):
            raise ValueError("Expected platform TensorBoard, fixed held-out validation and all four checkpoints")
    elif (cfg.micro_batch_size, cfg.grad_accum_steps, cfg.ckpt_every, cfg.save_keep,
            cfg.warmup_steps, cfg.learning_rate) != (8, 8, 500, 1, 5000, 4e-4) or cfg.ckpt_milestones:
        raise ValueError("Expected micro8/accum8, checkpoint500/keep1 and warmup5000 to 4e-4")


def debug_config(cfg, *, small_data=False):
    validate_recipe(cfg)
    cfg = replace(cfg, batch_size=256, data_preparation_ranks=4, num_steps=100, log_every=10, ckpt_every=50)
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
        if not value or not Path(value).is_absolute() or not Path(value).resolve().is_relative_to(NODE_CACHE_ROOT):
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


def tensorboard_preflight(cfg):
    if not cfg.tensorboard:
        return
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    run_dir = Path(cfg.output_dir) / cfg.run_name
    event_dir = tensorboard_directory(cfg, run_dir)
    with create_tensorboard_writer(cfg, run_dir, 0) as writer:
        writer.add_scalar("startup/preflight_ready", 1.0, 0)
        writer.flush()
    events = EventAccumulator(str(event_dir)).Reload()
    if events.Scalars("startup/preflight_ready")[-1].value != 1.0:
        raise RuntimeError("TensorBoard startup event readback failed")
    print(json.dumps({"event": "tensorboard_preflight", "log_directory": str(event_dir),
                      "resolved_directory": str(event_dir.resolve()), "event_readback": True,
                      "directory_mode": oct(event_dir.stat().st_mode & 0o777),
                      "event_modes": sorted({oct(path.stat().st_mode & 0o777)
                                             for path in event_dir.glob("events.out.tfevents.*")}),
                      "scalar": "startup/preflight_ready", "training_started": False}), flush=True)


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
    if rank == 0:
        tensorboard_preflight(cfg)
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
    mode.add_argument("--tensorboard-4gpu", action="store_true")
    parser.add_argument("--small-data", action="store_true")
    parser.add_argument("--gpu-preflight", action="store_true")
    args = parser.parse_args()
    if not any((args.debug_4gpu, args.full_48gpu, args.tensorboard_4gpu)):
        raise RuntimeError("Training is blocked without an explicit training mode")
    if args.small_data and not args.debug_4gpu:
        raise ValueError("Small data is only allowed in four-GPU debug mode")
    if args.gpu_preflight and not args.tensorboard_4gpu:
        raise ValueError("Separate GPU preflight is only supported for four-GPU training")
    if not args.run_name or Path(args.run_name).name != args.run_name or args.run_name in (".", ".."):
        raise ValueError("Expected a unique, safe run name")
    world_size, gpus_per_worker = (48, 8) if args.full_48gpu else (4, 4)
    code_root = Path(__file__).resolve().parents[3]
    if os.environ.get("JUICE_CLUSTER_IO_CONFIRMED") != "1" or Path(os.environ.get("WORKING_PATH", "")).resolve() != code_root:
        raise ValueError("WORKING_PATH must identify the uploaded source")
    os.chdir(code_root)
    config = args.config or ("deployment/5090/configs/mixed_1b_4gpu_20k.yaml" if args.tensorboard_4gpu
                             else "deployment/5090/configs/mixed_1b_48gpu_40k.yaml")
    cfg = TrainConfig.from_yaml(config, run_name=args.run_name)
    cfg.validate_training_monitoring()
    if args.debug_4gpu:
        cfg = debug_config(cfg, small_data=args.small_data)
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


def robotwin_main():
    from juice.training.cli import parse_config_overrides
    from juice.training.recipes.robotwin2 import (
        abc130k_recipe, load_xyz_statistics, robotwin2_recipe, robotwin2_trajectory_recipe,
        select_trajectory_tasks, write_robotwin2_recipe,
    )

    parser = argparse.ArgumentParser(description="Prepare and launch a RoboTwin or ABC mixed-training recipe.")
    parser.add_argument("--dataset", choices=("robotwin2", "abc130k"), default="robotwin2")
    parser.add_argument("--action", choices=("joint", "eef7", "eef8"), default="joint")
    parser.add_argument("--state", choices=("none", "joint", "eef7", "eef8"), default="none")
    parser.add_argument("--eef8-xyz-stats", type=Path)
    parser.add_argument("--stage", choices=("pretrain", "posttrain", "posttrain_clean"), default="pretrain")
    parser.add_argument("--collection", default="data/trajectory/sources/robotwin.yaml")
    parser.add_argument("--sources", nargs="+")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--task-weights", nargs="+", default=[], metavar="TASK=WEIGHT")
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--output-root", default="/job_data/juice_train")
    parser.add_argument("--episodes-per-source", type=int)
    parser.add_argument("--task-cache-dir", type=Path)
    parser.add_argument("--merged-catalog", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--trajectory-only", action="store_true")
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()
    state = None if args.state == "none" else args.state
    if args.dataset == "robotwin2" and args.stage == "pretrain" and args.action == "eef8" and not args.eef8_xyz_stats:
        parser.error("pretrain EEF8 requires fitted per-source XYZ min/max; pass --eef8-xyz-stats")
    if args.gpus < 1 or not args.run_name or Path(args.run_name).name != args.run_name or args.run_name in (".", ".."):
        parser.error("positive GPU count and a single-component unique run name required")
    if (args.dataset == "robotwin2" and not args.prepare_only
            and args.episodes_per_source is None and args.task_cache_dir is None):
        parser.error("full trajectory training requires --task-cache-dir; prepare source indexes offline first")
    overrides = parse_config_overrides(args.set)
    reserved = {"trajectory_config", "trajectory_task_cache_dir", "trajectory_image_read_mode", "action_mode", "action_dim",
                "state_dim", "action_normalization", "mixed_training", "mixed_streaming_image_text", "trajectory_only_training",
                "train_datasets", "train_dataset_samples", "dataset_info_path", "output_dir", "run_name"}
    if reserved & overrides.keys():
        parser.error("use the recipe arguments to select data, coordinates and output")
    base = TrainConfig.from_yaml("deployment/5090/configs/v0_local_4gpu_smoke.yaml", **overrides)
    try:
        base.validate_training_monitoring()
    except ValueError as error:
        parser.error(str(error))
    task_path = "deployment/5090/configs/trajectory_tasks/abc130k_va_full.yaml"
    if args.dataset == "abc130k":
        if (args.action != "joint" or state is not None or args.sources is not None
                or args.eef8_xyz_stats or args.merged_catalog or args.trajectory_only):
            parser.error("ABC compatibility mode keeps its original actions without state or source overrides")
        cfg, collection, tasks = abc130k_recipe(base, task_path, episodes=args.episodes_per_source)
    else:
        recipe = robotwin2_trajectory_recipe if args.trajectory_only else robotwin2_recipe
        cfg, collection, tasks = recipe(
            base, args.collection, "data/trajectory/tasks/robotwin.yaml",
            action=args.action, state=state, stage=args.stage,
            sources=args.sources, episodes_per_source=args.episodes_per_source,
            xyz_stats=load_xyz_statistics(args.eef8_xyz_stats) if args.eef8_xyz_stats else None)
        if args.merged_catalog:
            collection["merged_catalog"] = str(args.merged_catalog)
    cfg, tasks = select_trajectory_tasks(cfg, tasks, args.tasks, parse_config_overrides(args.task_weights))
    cfg = replace(cfg, trajectory_task_cache_dir=str(args.task_cache_dir) if args.task_cache_dir else None,
                  run_name=args.run_name, output_dir=args.output_root,
                  tensorboard_dir=(cfg.tensorboard_dir if "tensorboard_dir" in overrides
                                   else str(Path(args.output_root).parent / "tensorboard")),
                  batch_size=cfg.micro_batch_size * cfg.grad_accum_steps * args.gpus)
    cfg.validate_batch_size(args.gpus)
    cfg, path = write_robotwin2_recipe(Path(args.output_root) / args.run_name / "recipe", cfg, collection, tasks)
    print(json.dumps({"config": str(path), "dataset": args.dataset,
                      "stage": args.stage if collection is not None else "pretrain",
                      "sources": collection["sources"] if collection is not None else ["abc130k"],
                      "action": args.action, "state": state, "gpus": args.gpus,
                      "episodes_per_source": args.episodes_per_source,
                      "global_batch": cfg.batch_size}), flush=True)
    if not args.prepare_only:
        env = dict(os.environ)
        for key in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
            env.pop(key, None)
        subprocess.run([
            sys.executable, "-m", "torch.distributed.run", "--standalone",
            "--nnodes=1", f"--nproc-per-node={max(args.gpus, cfg.data_preparation_ranks)}",
            "-m", "scripts.train.train", "--config", str(path),
            "--training-world-size", str(args.gpus)], env=env, check=True)


def frozen_robotwin_command(nodes, node_rank, master_addr):
    world = 32 if nodes == 4 else 4
    address = master_addr if nodes == 4 else "127.0.0.1"
    return [
        sys.executable, "-m", "torch.distributed.run", f"--nnodes={nodes}",
        f"--nproc-per-node={32 // nodes}", f"--node-rank={node_rank}",
        f"--master-addr={address}", "--master-port=1227", "--max-restarts=0",
        "-m", "scripts.train.train", "--config", "deployment/5090/recipe/train.yaml",
        "--training-world-size", str(world),
    ]


def frozen_robotwin_main():
    import resource

    parser = argparse.ArgumentParser(description="Launch a frozen RoboTwin mixed-training recipe.")
    parser.add_argument("--nodes", type=int, choices=(1, 4), required=True)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--master-addr")
    args = parser.parse_args()
    cfg = TrainConfig.from_yaml("deployment/5090/recipe/train.yaml")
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
            subprocess.run(frozen_robotwin_command(args.nodes, args.node_rank, args.master_addr), check=True)
        finally:
            monitor.terminate()
            monitor.wait()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("robotwin", "robotwin-cluster"):
        mode = sys.argv.pop(1)
        (robotwin_main if mode == "robotwin" else frozen_robotwin_main)()
    else:
        main()
