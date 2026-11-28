"""Prepare an opt-in trajectory task cache without initializing CUDA."""

import argparse
from dataclasses import replace
import json
import os
import time

from juice.dataloader.common.preparation import collective_preparation
from juice.model.representations import load_tokenizer
from juice.training.cli import parse_config_overrides
from juice.training.config import TrainConfig
from juice.dataloader.trajectory.collection_task_cache import prepare_collection_task_index
from juice.dataloader.trajectory.loader import TrajectoryStream, trajectory_text_filter, validate_dataset, validate_episode
from juice.dataloader.trajectory.tasks import build_task_dataset


def prepare_split(cfg, tokenizer, preparation, split, *, build):
    layouts = {}
    text_filter = trajectory_text_filter(tokenizer, cfg.text_canvas)

    def factory(episodes, sources, rules, cameras, image_size, **options):
        if not hasattr(episodes, "datasets"):
            raise ValueError("split cache preparation requires a trajectory collection")
        return prepare_collection_task_index(
            episodes, sources, rules, cameras, image_size, cfg, tokenizer, preparation,
            lambda episode: validate_episode(episode, cfg, sources, layouts), text_filter,
            build=build, layouts=layouts, **options)

    dataset = build_task_dataset(cfg.trajectory_config, allowed_split=split, dataset_factory=factory,
                                 preparation=preparation)
    try:
        validate_dataset(dataset, cfg, check_episodes=False)
        return len(dataset.episodes), len(dataset)
    finally:
        dataset.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--val-cache-dir", help="persist the formal published validation indexes separately")
    parser.add_argument("--split", choices=("train", "val"), help="prepare just this collection split")
    parser.add_argument("--verify-only", action="store_true", help="require every source index without rebuilding")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    overrides = parse_config_overrides(args.set)
    overrides["trajectory_task_cache_dir"] = args.cache_dir
    if args.val_cache_dir:
        overrides["trajectory_val_task_cache_dir"] = args.val_cache_dir
    cfg = replace(TrainConfig.from_yaml(args.config, **overrides), num_workers=0)
    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    started = time.monotonic()
    with collective_preparation(rank, world, io_threads=cfg.data_preparation_threads,
                                io_readahead=cfg.data_preparation_readahead) as preparation:
        preparation.agree(cfg.to_dict())
        tokenizer = preparation.checked(lambda: load_tokenizer(canvas=cfg.text_canvas))
        if args.split:
            episodes, tasks = prepare_split(cfg, tokenizer, preparation, args.split, build=not args.verify_only)
            if rank == 0:
                print(json.dumps({"event": "trajectory_cache_preparation_finished", "split": args.split,
                                  "seconds": time.monotonic() - started, "episodes": episodes,
                                  "tasks": tasks}), flush=True)
            return
        stream = TrajectoryStream(cfg, rank, world, 0, tokenizer, preparation, build_task_cache=not args.verify_only)
        try:
            if rank == 0:
                print(json.dumps({"event": "trajectory_cache_preparation_finished",
                                  "seconds": time.monotonic() - started,
                                  "episodes": len(stream.dataset.episodes),
                                  "tasks": len(stream.dataset)}), flush=True)
        finally:
            stream.dataset.close()


if __name__ == "__main__":
    main()
