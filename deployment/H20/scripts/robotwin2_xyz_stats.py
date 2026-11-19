"""Fit RoboTwin TCP XYZ min/max from a catalog, excluding a fixed validation split."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from juice.dataloader.trajectory.collection import CollectionEpisodes
from juice.dataloader.trajectory.common.schema import episode_public_id


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--validation-split", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    split = json.loads(Path(args.validation_split).read_text())
    held = split["trajectory"]
    if split["seed"] != 4242 or split["trajectory_episodes"] != 100 or len(held) != 100:
        raise ValueError("expected the fixed 100-episode RoboTwin policy validation split")
    excluded = {item["episode_number"]: (item["source"], item["episode_id"]) for item in held}
    if len(excluded) != len(held):
        raise ValueError("duplicate validation episode numbers")

    started = time.monotonic()
    episodes = CollectionEpisodes(args.collection)
    try:
        if list(episodes.sources) != ["robotwin2_0"]:
            raise ValueError("statistics require the same single RoboTwin2 ALOHA source as the policy baseline")
        for index, identity in excluded.items():
            ref, _ = episodes.descriptor(index)
            if (ref.source, episode_public_id(ref, episodes.sources[ref.source])) != identity:
                raise ValueError("validation split does not match the catalog")
        dataset = episodes.datasets[0]
        minimum = np.full((2, 3), np.inf)
        maximum = np.full((2, 3), -np.inf)
        valid_frames = 0
        used_episodes = 0
        for index in range(len(episodes)):
            if index in excluded:
                continue
            episode = episodes[index]
            converted = dataset.adapter.representation_fk.convert(episode.action_targets, episode.action_valid)
            values, mask = converted.representation("eef8")
            valid = mask.reshape(-1, 2, 8).all(axis=(1, 2))
            positions = values.reshape(-1, 2, 8)[valid, :, :3]
            if len(positions):
                minimum = np.minimum(minimum, positions.min(axis=0))
                maximum = np.maximum(maximum, positions.max(axis=0))
                valid_frames += len(positions)
                used_episodes += 1
            if (index + 1) % 500 == 0:
                print(json.dumps({"episodes_seen": index + 1, "episodes_total": len(episodes),
                                  "valid_frames": valid_frames, "seconds": time.monotonic() - started}), flush=True)
        if not valid_frames or not np.isfinite(minimum).all() or not (maximum > minimum).all():
            raise ValueError("invalid or zero-width XYZ statistics")
        result = {
            "version": 1, "method": "train_catalog_full_frame_xyz_minmax_v1", "source": "robotwin2_0",
            "frame": "base", "representation": "eef8", "minimum": minimum.tolist(), "maximum": maximum.tolist(),
            "validation_seed": split["seed"], "validation_episodes": held,
            "catalog_sha256": file_sha256(dataset.config["catalog"]),
            "urdf_sha256": dataset.adapter.representation_fk.contract["kinematics"]["urdf_sha256"],
            "catalog_episodes": len(episodes), "excluded_validation_episodes": len(excluded),
            "episodes_with_valid_frames": used_episodes, "valid_frames": valid_frames,
            "coverage": "all valid frames in ready train catalog excluding held-out episodes; not task-window filtered",
            "seconds": time.monotonic() - started,
        }
        with Path(args.output).open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(json.dumps({"event": "xyz_stats_complete", **result}), flush=True)
    finally:
        episodes.close()


if __name__ == "__main__":
    main()
