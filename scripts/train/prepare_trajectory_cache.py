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
from juice.dataloader.trajectory.loader import TrajectoryStream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--verify-only", action="store_true", help="require every source index without rebuilding")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    overrides = parse_config_overrides(args.set)
    overrides["trajectory_task_cache_dir"] = args.cache_dir
    cfg = replace(TrainConfig.from_yaml(args.config, **overrides), num_workers=0)
    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    started = time.monotonic()
    with collective_preparation(rank, world, io_threads=cfg.data_preparation_threads,
                                io_readahead=cfg.data_preparation_readahead) as preparation:
        preparation.agree(cfg.to_dict())
        tokenizer = preparation.checked(lambda: load_tokenizer(canvas=cfg.text_canvas))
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
