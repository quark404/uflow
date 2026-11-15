"""Measure complete, cooperative bucket index loading without starting GPUs."""

import argparse
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
import torch
import yaml

from juice.dataloader.common.preparation import collective_preparation
from juice.dataloader.common.trajectory_cache_io import read_index_connection, read_once


def full_index(args, preparation):
    from juice.dataloader.trajectory.tasks import TaskRule
    from juice.dataloader.trajectory.task_cache import read_index

    def load():
        config_path = Path("deployment/5090/trajectory_tasks/abc130k_va_full.yaml")
        tasks = yaml.safe_load(config_path.read_text())
        source = yaml.safe_load((config_path.parent / tasks["episode_config"]).read_text())
        catalog = Path(source["catalog"])
        if not catalog.resolve().is_relative_to("/horizon-bucket"):
            raise ValueError("the catalog must remain on the bucket mount")
        with read_index_connection(catalog) as connection:
            lengths = np.asarray([row[0] for row in connection.execute(
                "SELECT length FROM episodes WHERE split='train' AND status='ready' ORDER BY pack,key")])

        class Selection:
            def __len__(self):
                return len(self.lengths)

        episodes = Selection()
        episodes.lengths = lengths
        rules = [TaskRule(**rule) for rule in tasks["tasks"]]
        return read_index(args.index, args.index.stem.removeprefix("abc-tasks-"), episodes, rules)

    started = time.monotonic()
    result = read_once(preparation, load)
    summary = {"episodes": len(result["episode_lengths"]), "blocks": len(result["blocks"]),
               "candidate_tasks": result["ends"][-1], "counts": dict(result["counts"])}
    preparation.agree(summary)
    seconds = list(preparation.exchange(time.monotonic() - started))
    peak_memory = list(preparation.exchange(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
    if preparation.rank == 0:
        print(json.dumps({"event": "bucket_full_index_benchmark", "status": "PASS", **summary,
                          "preparation_ranks": preparation.world, "reader_ranks": 1,
                          "max_seconds": max(seconds), "max_rank_peak_rss_mib": max(peak_memory)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    args = parser.parse_args()
    if not args.index.is_absolute() or not args.index.resolve().is_relative_to("/horizon-bucket"):
        parser.error("--index must remain on the bucket mount")
    torch.set_num_threads(1)
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    with collective_preparation(rank, world) as preparation:
        full_index(args, preparation)


if __name__ == "__main__":
    main()
