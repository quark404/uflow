"""Deterministic bounded checks of catalog episodes, independent of training tasks."""

import argparse
from datetime import datetime
import json
import time

import numpy as np

from juice.dataloader.trajectory.catalog import build_episode_dataset, load_source_config, writable_output


def inspect(config_path, output, samples_per_split=4):
    if type(samples_per_split) is not int or samples_per_split < 1:
        raise ValueError("samples_per_split must be positive")
    config = load_source_config(config_path)
    target = writable_output(output)
    report = {"checked_at": datetime.now().astimezone().isoformat(), "source": config["name"],
              "scope": "sampled_episodes_all_action_shards_and_three_primary_frames_each",
              "all_images_decoded": False, "all_episodes_action_validated": False,
              "model_training_run": False, "task_windows_generated": False, "episodes": [], "errors": []}
    started = time.monotonic()
    for split in config["splits"]:
        try:
            dataset = build_episode_dataset(config_path, split=split, cache_episodes=1)
        except Exception as error:
            report["errors"].append({"split": split, "error": str(error)})
            continue
        try:
            report.setdefault("catalog_signature", dataset.report["signature"])
            indices = np.linspace(0, len(dataset) - 1, min(samples_per_split, len(dataset)), dtype=np.int64)
            for index in indices:
                reference, _ = dataset.descriptor(int(index))
                try:
                    episode = dataset[int(index)]
                    positions = sorted({0, episode.ref.length // 2, episode.ref.length - 1})
                    shapes = []
                    for step in positions:
                        with dataset.read_image(int(index), step) as image:
                            shapes.append(list(image.size))
                    details = {"split": split, "uuid": reference.uuid, "pack": reference.path,
                               "length": reference.length, "action_shape": list(episode.action_targets.shape),
                               "finite_action_elements": int(episode.action_valid.sum()),
                               "action_elements": int(episode.action_valid.size),
                               "cameras": dataset.cameras, "decoded_steps": positions, "image_sizes": shapes}
                    report["episodes"].append(details)
                    print(json.dumps(details, ensure_ascii=False), flush=True)
                except Exception as error:
                    report["errors"].append({"split": split, "uuid": reference.uuid, "error": str(error)})
        finally:
            dataset.close()
    report["elapsed_seconds"] = time.monotonic() - started
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if report["errors"]:
        raise ValueError(f"sampled episodes failed checks; see {target}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="data/trajectory/sources/abc130k.yaml")
    parser.add_argument("--output", default="outputs/data-check/abc130k-catalog/load-check.json")
    parser.add_argument("--samples-per-split", type=int, default=4)
    args = parser.parse_args()
    inspect(args.config, args.output, args.samples_per_split)


if __name__ == "__main__":
    main()
