"""Fit fixed per-source EEF8 XYZ bounds over every valid training frame, excluding holdout."""

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import time

import numpy as np
import yaml

from juice.dataloader.trajectory.collection import CollectionEpisodes
from juice.dataloader.trajectory.common.conversion import source_contract
from juice.dataloader.trajectory.common.schema import episode_public_id


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def xyz_yaml_table(statistics, audit_path):
    sources = statistics["sources"] if statistics["version"] == 2 else {statistics["source"]: statistics}
    return {"version": 3, "sources": {
        name: {"minimum": values["minimum"], "maximum": values["maximum"],
               "statistics": str(Path(audit_path).resolve())}
        for name, values in sources.items()}}


def validate_beijing_robot_catalogs(sources):
    for name in ("horizon_beijing", "horizon_beijing_piper_x"):
        if name not in sources:
            continue
        path = Path(sources[name]["catalog"])
        with sqlite3.connect(f"{path.as_uri()}?mode=ro&immutable=1", uri=True) as connection:
            packs = [row[0] for row in connection.execute(
                "SELECT DISTINCT pack FROM episodes WHERE split='train' AND status='ready'")]
        if not packs or any(("piper_x" in Path(pack).name) != (name == "horizon_beijing_piper_x")
                            for pack in packs):
            raise ValueError(f"{name}: mixed robot catalog; repartition Beijing before fitting XYZ")


def fit_sources(episodes, split):
    held = split["trajectory"]
    excluded = {item["episode_number"]: (item["source"], item["episode_id"]) for item in held}
    if len(excluded) != split["trajectory_episodes"] or not excluded:
        raise ValueError("XYZ fitting requires the unique fixed trajectory validation split")
    for index, identity in excluded.items():
        reference, _ = episodes.descriptor(index)
        if (reference.source, episode_public_id(reference, episodes.sources[reference.source])) != identity:
            raise ValueError("Validation split does not match the fitting catalogs")
    datasets = {dataset.config["name"]: dataset for dataset in episodes.datasets if len(dataset)}
    if any(dataset.config.get("episode_manifest")
           or dataset.config.get("representations", {}).get("action") != "joint"
           for dataset in datasets.values()):
        raise ValueError("Full-source XYZ fitting requires native joint views without bounded episode manifests")
    counts = {name: {"episodes": 0, "frames": 0} for name in datasets}
    minimum = {name: np.full((len(source_contract(name)["kinematics"]["arm_link_keys"]), 3), np.inf)
               for name, dataset in datasets.items()}
    maximum = {name: np.full_like(values, -np.inf) for name, values in minimum.items()}
    started = time.monotonic()
    for index in range(len(episodes)):
        if index in excluded:
            continue
        episode = episodes[index]
        name = episode.ref.source
        dataset = datasets[name]
        converted = dataset.adapter.representation_fk.convert(episode.action_targets, episode.action_valid)
        values, mask = converted.representation("eef8")
        arms = len(minimum[name])
        valid = mask.reshape(-1, arms, 8).all(axis=(1, 2))
        positions = values.reshape(-1, arms, 8)[valid, :, :3]
        if len(positions):
            minimum[name] = np.minimum(minimum[name], positions.min(axis=0))
            maximum[name] = np.maximum(maximum[name], positions.max(axis=0))
            counts[name]["episodes"] += 1
            counts[name]["frames"] += len(positions)
        if (index + 1) % 500 == 0:
            print(json.dumps({"event": "xyz_progress", "episodes_seen": index + 1,
                              "episodes_total": len(episodes), "sources": counts,
                              "seconds": time.monotonic() - started}), flush=True)
    result = {}
    for name, dataset in datasets.items():
        if not counts[name]["frames"] or not np.isfinite(minimum[name]).all() or not (
                maximum[name] > minimum[name]).all():
            raise ValueError(f"{name}: no valid nondegenerate per-arm XYZ statistics")
        result[name] = {
            "version": 1, "method": "train_catalog_full_frame_xyz_minmax_v1", "source": name,
            "frame": "base", "representation": "eef8",
            "minimum": minimum[name].tolist(), "maximum": maximum[name].tolist(),
            "validation_seed": split["seed"], "validation_episodes": held,
            "catalog_sha256": file_sha256(dataset.config["catalog"]),
            "urdf_sha256": source_contract(name)["kinematics"]["urdf_sha256"],
            "episodes_with_valid_frames": counts[name]["episodes"], "valid_frames": counts[name]["frames"],
            "coverage": "all valid frames of this source after collection alias dedup and fixed validation exclusion"}
    return {"version": 2, "sources": result, "seconds": time.monotonic() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection")
    parser.add_argument("--validation-split")
    parser.add_argument("--train-config", help="create the fixed holdout through the existing trajectory loader")
    parser.add_argument("--export-statistics", help="export already fitted statistics to a reusable per-source YAML table")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if output.is_relative_to("/horizon-bucket") or output.exists():
        raise FileExistsError("Fit to a fresh non-bucket artifact; publish a new version after verification")
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.export_statistics:
        if args.train_config or args.collection or args.validation_split:
            parser.error("export-statistics does not read episodes or refit bounds")
        statistics = json.loads(Path(args.export_statistics).read_text())
        with output.open("x") as stream:
            yaml.safe_dump(xyz_yaml_table(statistics, args.export_statistics), stream, sort_keys=False)
        print(json.dumps({"event": "xyz_yaml_exported", "output": str(output)}), flush=True)
        return
    if args.train_config:
        if args.collection or args.validation_split:
            parser.error("select train-config or collection plus validation-split, not both")
        from juice.model.representations import load_tokenizer
        from juice.dataloader.trajectory.loader import TrajectoryStream
        from juice.dataloader.common.preparation import DataPreparation
        from juice.training.config import TrainConfig
        from juice.training.validation import validation_seed

        cfg = TrainConfig.from_yaml(args.train_config)
        tasks = yaml.safe_load(Path(cfg.trajectory_config).read_text())
        if not cfg.validation_every or any(tasks.get(key) is not None for key in (
                "max_episodes", "max_episodes_per_source")):
            parser.error("fitting needs a full-catalog recipe with fixed trajectory validation enabled")
        stream = TrajectoryStream(cfg, 0, 1, 0, load_tokenizer(), preparation=DataPreparation(
            io_threads=cfg.data_preparation_threads, io_readahead=cfg.data_preparation_readahead))
        episodes = stream.dataset.episodes
        split = {"seed": validation_seed(cfg), "trajectory_episodes": cfg.validation_trajectory_episodes,
                 "trajectory": stream.validation.identities}
    else:
        if not args.collection or not args.validation_split:
            parser.error("collection and validation-split are both required without train-config")
        episodes = CollectionEpisodes(args.collection)
        split = json.loads(Path(args.validation_split).read_text())
    try:
        validate_beijing_robot_catalogs(episodes.sources)
        result = fit_sources(episodes, split)
        with output.open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(json.dumps({"event": "xyz_complete", "sources": list(result["sources"])}), flush=True)
    finally:
        episodes.close()


if __name__ == "__main__":
    main()
