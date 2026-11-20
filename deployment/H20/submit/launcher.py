"""Launch RoboTwin trajectory-only or image-text mixed training on H20."""

import argparse
from dataclasses import replace
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

from juice.training.cli import parse_config_overrides
from juice.training.config import TrainConfig
from juice.training.recipes.robotwin2 import (
    load_xyz_statistics, robotwin2_recipe, robotwin2_trajectory_recipe,
    select_trajectory_tasks, write_robotwin2_recipe,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("pretrain", "posttrain", "posttrain_clean"), required=True)
    parser.add_argument("--collection", default="data/trajectory/sources/robotwin.yaml")
    parser.add_argument("--action", choices=("joint", "eef7", "eef8"), required=True)
    parser.add_argument("--state", choices=("same", "joint", "eef7", "eef8", "none"), default="same")
    parser.add_argument("--eef7-unwrap", action="store_true", help="use continuous rotvec branches within each action window")
    parser.add_argument("--eef8-xyz-stats", type=Path, help="fitted per-arm training-set XYZ min/max JSON")
    parser.add_argument("--sources", nargs="+")
    parser.add_argument("--tasks", nargs="+", choices=(
        "action_policy", "goal_prediction", "world_model", "joint_va", "world_model_no_language"))
    parser.add_argument("--task-weights", nargs="+", default=[], metavar="TASK=WEIGHT")
    parser.add_argument("--episodes-per-source", type=int)
    parser.add_argument("--task-cache-dir", type=Path, help="directory containing per-source task indexes")
    parser.add_argument("--image-read-mode", choices=("parallel", "serial", "batched"))
    parser.add_argument("--merged-catalog", type=Path, help="optional merged trajectory catalog for runtime reads")
    parser.add_argument("--mixed-vqa", action="store_true", help="use the registered full image-text training mixture")
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()
    if args.gpus < 1 or Path(args.run_name).name != args.run_name or args.run_name in ("", ".", ".."):
        parser.error("positive GPU count and a single-component run name required")
    if not args.prepare_only and args.episodes_per_source is None and args.task_cache_dir is None:
        parser.error("full trajectory training requires --task-cache-dir; prepare source indexes offline first")
    state = args.action if args.state == "same" else None if args.state == "none" else args.state
    if state is not None and state != args.action:
        parser.error("state representation must match action; use --state none to disable it")
    if args.mixed_vqa and args.stage == "pretrain" and args.action == "eef8" and not args.eef8_xyz_stats:
        parser.error("mixed pretrain EEF8 requires the fitted per-source XYZ statistics")
    overrides = parse_config_overrides(args.set)
    reserved = {"trajectory_config", "trajectory_task_cache_dir", "trajectory_image_read_mode", "trajectory_only_training",
                "action_mode", "action_dim", "state_dim", "action_normalization",
                "mixed_training", "mixed_domain_cycle", "mixed_streaming_image_text", "vqa_compact_index",
                "train_datasets", "train_dataset_samples", "vqa_source_weights", "vla_tasks",
                "output_dir", "run_name", "batch_size"}
    if reserved & overrides.keys():
        parser.error("use recipe arguments to select data, representation and output")
    if not args.prepare_only:
        try:
            importlib.import_module("scipy")
            importlib.import_module("pytorch_kinematics")
        except ImportError as error:
            raise RuntimeError("RoboTwin representation loading needs scipy and pytorch-kinematics; "
                               "see data/trajectory/robotwin.md") from error
    base_overrides = dict(overrides)
    if args.mixed_vqa:
        image_text = TrainConfig.from_yaml("deployment/5090/configs/v0_local_4gpu_smoke.yaml")
        for key in ("dataset_info_path", "train_datasets", "train_dataset_samples", "vqa_source_weights",
                    "image_text_dedup_index"):
            base_overrides.setdefault(key, getattr(image_text, key))
    for key, value in (("micro_batch_size", 64), ("num_steps", 15000), ("warmup_steps", 1000),
                       ("num_workers", 16), ("prefetch", 16), ("compile_model", True),
                       ("learning_rate", 1e-4), ("lr_schedule", "cosine"), ("min_learning_rate", 1e-6)):
        base_overrides.setdefault(key, value)
    accum = base_overrides.pop("grad_accum_steps", 2)
    base = TrainConfig.from_yaml("deployment/H20/configs/local_1b_bucket.yaml", **base_overrides)
    try:
        base.validate_training_monitoring()
    except ValueError as error:
        parser.error(str(error))
    recipe = robotwin2_recipe if args.mixed_vqa else robotwin2_trajectory_recipe
    cfg, collection, tasks = recipe(
        base, args.collection,
        "data/trajectory/tasks/robotwin.yaml",
        action=args.action, state=state,
        stage=args.stage, sources=args.sources, episodes_per_source=args.episodes_per_source,
        rotation_branch="window_continuous_v1" if args.eef7_unwrap else None,
        xyz_stats=load_xyz_statistics(args.eef8_xyz_stats) if args.eef8_xyz_stats else None)
    if args.merged_catalog:
        collection["merged_catalog"] = str(args.merged_catalog)
    cfg, tasks = select_trajectory_tasks(cfg, tasks, args.tasks, parse_config_overrides(args.task_weights))
    cfg = replace(cfg, trajectory_task_cache_dir=str(args.task_cache_dir) if args.task_cache_dir else None,
                  trajectory_image_read_mode=args.image_read_mode or cfg.trajectory_image_read_mode,
                  run_name=args.run_name, output_dir=args.output_root,
                  grad_accum_steps=cfg.grad_accum_steps if accum is None else accum,
                  tensorboard_dir=(cfg.tensorboard_dir if "tensorboard_dir" in overrides
                                   else str(Path(args.output_root) / "tensorboard")),
                  batch_size=cfg.micro_batch_size * (cfg.grad_accum_steps if accum is None else accum) * args.gpus)
    cfg.validate_batch_size(args.gpus)
    cfg, path = write_robotwin2_recipe(
        Path(args.output_root) / args.run_name / "recipe", cfg, collection, tasks, allow_jfs=True)
    print(json.dumps({"config": str(path), "stage": args.stage, "sources": collection["sources"],
                      "action": args.action, "state": collection["representations"]["state"],
                      "tasks": list(cfg.vla_tasks),
                      "episodes_per_source": args.episodes_per_source, "gpus": args.gpus,
                      "global_batch": cfg.batch_size, "mixed_vqa": args.mixed_vqa,
                      "image_text_sources": len(cfg.train_datasets)}), flush=True)
    if not args.prepare_only:
        env = dict(os.environ)
        for key in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
            env.pop(key, None)
        subprocess.run([
            sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
            f"--nproc-per-node={max(args.gpus, cfg.data_preparation_ranks or args.gpus)}",
            "-m", "scripts.train.train", "--config", str(path),
            "--training-world-size", str(args.gpus)], env=env, check=True)


if __name__ == "__main__":
    main()
