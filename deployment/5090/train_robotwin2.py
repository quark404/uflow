"""Launch a separate RoboTwin2 + full V0 image-text run; never edit the ABC recipe."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

from juice.training.cli import parse_config_overrides
from juice.training.config import TrainConfig
from juice.training.recipes.robotwin2 import (
    abc130k_recipe, load_xyz_statistics, robotwin2_recipe, select_trajectory_tasks, write_robotwin2_recipe,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("robotwin2", "abc130k"), default="robotwin2")
    parser.add_argument("--action", choices=("joint", "eef7", "eef8"), default="joint")
    parser.add_argument("--state", choices=("none", "joint", "eef7", "eef8"), default="none")
    parser.add_argument("--eef8-xyz-stats", type=Path, help="frozen per-source training-set XYZ min/max JSON or YAML")
    parser.add_argument("--stage", choices=("pretrain", "posttrain", "posttrain_clean"), default="pretrain")
    parser.add_argument("--collection", default="data/trajectory/sources/robotwin.yaml")
    parser.add_argument("--sources", nargs="+")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--task-weights", nargs="+", default=[], metavar="TASK=WEIGHT")
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--output-root", default="/job_data/juice_train")
    parser.add_argument("--episodes-per-source", type=int)
    parser.add_argument("--task-cache-dir", type=Path, help="directory containing per-source task indexes")
    parser.add_argument("--merged-catalog", type=Path, help="optional merged trajectory catalog for runtime reads")
    parser.add_argument("--prepare-only", action="store_true")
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
                "state_dim", "action_normalization", "mixed_training", "mixed_streaming_image_text",
                "train_datasets", "train_dataset_samples", "dataset_info_path", "output_dir", "run_name"}
    if reserved & overrides.keys():
        parser.error("use the recipe arguments to select data, coordinates and output")
    base = TrainConfig.from_yaml(
        "deployment/5090/configs/v0_local_4gpu_smoke.yaml", **overrides)
    try:
        base.validate_training_monitoring()
    except ValueError as error:
        parser.error(str(error))
    task_path = "deployment/5090/trajectory_tasks/abc130k_va_full.yaml"
    if args.dataset == "abc130k":
        if args.action != "joint" or state is not None or args.sources is not None or args.eef8_xyz_stats or args.merged_catalog:
            parser.error("ABC compatibility mode keeps its original actions without state or source overrides")
        cfg, collection, tasks = abc130k_recipe(base, task_path, episodes=args.episodes_per_source)
    else:
        cfg, collection, tasks = robotwin2_recipe(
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
    cfg, path = write_robotwin2_recipe(
        Path(args.output_root) / args.run_name / "recipe", cfg, collection, tasks)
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


if __name__ == "__main__":
    main()
