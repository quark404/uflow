"""Fit pooled action-frequency scales from a fixed train-only episode sample."""

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from juice.dataloader.trajectory.collection import CollectionEpisodes
from juice.dataloader.trajectory.common.normalization import normalize_action
from juice.dataloader.trajectory.common.schema import episode_public_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=128)
    parser.add_argument("--windows", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--min-scale", type=float, default=0.05)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to("/horizon-bucket"):
        parser.error("output must be a new local file")
    episodes = CollectionEpisodes(args.collection, cache_episodes=1)
    try:
        source = episodes.sources["robotwin2_clean_2500"]
        stats = source["representations"]["xyz_stats"]
        excluded = set()
        for item in stats["validation_episodes"]:
            index = item["episode_number"]
            ref, _ = episodes.descriptor(index)
            if (ref.source, episode_public_id(ref, source)) != (item["source"], item["episode_id"]):
                raise ValueError("fixed validation episode indices do not match the catalog")
            excluded.add(index)
        candidates = [index for index in range(len(episodes)) if index not in excluded]
        selected = random.Random(args.seed).sample(candidates, args.episodes)
        positions = np.arange(args.horizon)
        frequencies = np.arange(args.horizon)[:, None]
        transform = np.cos(np.pi / args.horizon * (positions + 0.5) * frequencies)
        transform *= np.sqrt(2 / args.horizon)
        transform[0] /= np.sqrt(2)
        energy, count = np.zeros(args.horizon), 0
        for position, index in enumerate(selected):
            episode = episodes[index]
            action = normalize_action(torch.from_numpy(episode.action_targets.copy()),
                                      torch.from_numpy(episode.action_valid.copy()),
                                      source["normalization"]).numpy()
            valid = episode.action_valid.all(axis=1)
            starts = [start for start in range(len(action) - args.horizon + 1)
                      if valid[start:start + args.horizon].all()]
            if starts:
                indices = np.linspace(0, len(starts) - 1, min(args.windows, len(starts)), dtype=int)
                for chosen in indices:
                    chunk = action[starts[chosen]:starts[chosen] + args.horizon]
                    energy += np.square(transform @ chunk).sum(axis=1)
                    count += chunk.shape[1]
            if (position + 1) % 32 == 0:
                print(json.dumps({"episodes": position + 1, "total": len(selected), "channel_windows": count}), flush=True)
        if not count:
            raise ValueError("no complete valid action chunks in the sampled training episodes")
        power = energy / count
        result = {"source": "robotwin2_clean_2500", "representation": "eef8", "horizon": args.horizon,
                  "validation_seed": stats["validation_seed"], "excluded_validation_episodes": len(excluded),
                  "sample_seed": args.seed, "sampled_episode_numbers": selected, "windows_per_episode": args.windows,
                  "valid_channel_windows": count, "power": power.tolist(), "min_scale": args.min_scale,
                  "scales": np.maximum(np.sqrt(power), args.min_scale).tolist()}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
        print(json.dumps({"output": str(args.output), "valid_channel_windows": count, "scales": result["scales"]}),
              flush=True)
    finally:
        episodes.close()


if __name__ == "__main__":
    main()
