"""Build a Clean2500 catalog, task index and train-only XYZ stats without decoding video."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
import time

import numpy as np
import yaml

from juice.dataloader.trajectory.catalog import CatalogEpisodes, catalog_report, initialize, writable_output
from juice.dataloader.common.preparation import DataPreparation
from juice.dataloader.trajectory.common.conversion import source_contract
from juice.dataloader.trajectory.common.robotwin_clean_raw import CAMERA_STREAMS, source_paths
from juice.dataloader.trajectory.source_bundle import EEF8_REPRESENTATIONS, RAW_CLEAN_ADAPTER
from juice.dataloader.trajectory.sources import get_source
from juice.dataloader.trajectory.task_cache import write_index
from juice.dataloader.trajectory.tasks import TaskRule, TrajectoryTaskDataset
from juice.utils.mosaic import MOSAIC_CAMERAS, T_MOSAIC
from scripts.data.trajectory.fit_robotwin_xyz import file_sha256


SOURCE = "robotwin2_clean_2500"


def compact_anchors(anchors):
    if isinstance(anchors, range):
        return anchors
    if len(anchors) == 1:
        start = int(anchors[0])
        return range(start, start + 1)
    distances = np.diff(anchors)
    if distances[0] > 0 and (distances == distances[0]).all():
        return range(int(anchors[0]), int(anchors[-1]) + 1, int(distances[0]))
    return anchors


def create_catalog(root, path, source, limit):
    with (root / "meta/episodes.jsonl").open() as stream:
        episodes = [json.loads(line) for line in stream]
    if (len(episodes) != 2500 or {episode["episode_index"] for episode in episodes} != set(range(2500))
            or sum(episode["length"] for episode in episodes) != 549787):
        raise ValueError("source episode metadata does not match the Clean2500 inventory")
    if limit is not None and not 1 <= limit <= len(episodes):
        raise ValueError("limit-episodes must be in [1, 2500]")
    episodes = sorted(episodes, key=lambda episode: episode["episode_index"])[:limit]
    mapping = {camera: CAMERA_STREAMS[camera][1] for camera in MOSAIC_CAMERAS}

    def read_row(episode):
        index, length, original = (episode[key] for key in ("episode_index", "length", "source_episode_index"))
        task, descriptions = episode["source_task"], episode["tasks"]
        if (type(length) is not int or length < 2 or not re.fullmatch(r"[a-z0-9_]+", task)
                or not descriptions or not descriptions[0].strip()):
            raise ValueError(f"invalid Clean2500 episode metadata: {index}")
        parquet, _ = source_paths(root, episode)
        assets = [parquet, *(source_paths(root, episode, stream)[1] for stream in mapping.values())]
        for asset in assets:
            resolved = asset.resolve(strict=True)
            if resolved.name != f"episode_{original:06d}{asset.suffix}" or not resolved.is_file():
                raise ValueError(f"unaligned Clean2500 episode asset: {asset}")
        key = f"{index:06d}"
        header = {"instruction": descriptions[0].strip(), "cameras": list(MOSAIC_CAMERAS),
                  "metadata": {"camera_mapping": mapping, "num_steps": length,
                               "temporal_unit": "retained_observation_step"},
                  "raw_episode": {"episode_index": index, "source_episode_index": original, "length": length}}
        return index + 1, str(parquet), key, f"clean_{key}", task, length, json.dumps(header)

    with closing(sqlite3.connect(path)) as connection, ThreadPoolExecutor(max_workers=16) as executor:
        initialize(connection, source)
        with connection:
            for row in executor.map(read_row, episodes):
                connection.execute("INSERT INTO packs VALUES (?, 'train', '', 'ready', 1, 1, NULL)", (row[1],))
                connection.execute("INSERT INTO episodes VALUES (?, ?, 'train', ?, ?, ?, ?, ?, 'ready')", row)
            report = {**catalog_report(connection), "status": "complete", "source": source["name"],
                      "primary_camera": "top", "storage": RAW_CLEAN_ADAPTER, "raw_root": str(root)}
            connection.execute("INSERT INTO metadata VALUES ('report', ?)", (json.dumps(report),))
    return len(episodes)


def index_raw(root, output, tasks, limit, validation_seed):
    started = time.monotonic()
    root = root.absolute()
    output = writable_output(output)
    output.mkdir(exist_ok=False)
    catalog = output / "catalog.sqlite"
    profile = get_source(SOURCE)
    source = {"version": 1, "name": SOURCE, "adapter": RAW_CLEAN_ADAPTER, "catalog": str(catalog),
              "primary_camera": "top", "camera_layout": T_MOSAIC, "splits": {"train": str(root)},
              "options": {"family": profile.family, "setting_type": "aloha_v2"},
              "normalization": profile.native_normalization()}
    count = create_catalog(root, catalog, source, limit)
    catalog_seconds = time.monotonic() - started
    source = profile.represent(source, **EEF8_REPRESENTATIONS)
    rules = [TaskRule(**rule) for rule in yaml.safe_load(Path(tasks).read_text())["tasks"]]
    minimum, maximum = np.full((2, 3), np.inf), np.full((2, 3), -np.inf)
    valid_frames = 0
    episodes_with_valid_frames = 0

    def observe(episode):
        nonlocal valid_frames, episodes_with_valid_frames
        valid = episode.action_valid.all(axis=1)
        xyz = episode.action_targets[valid].reshape(-1, 2, 8)[..., :3]
        if len(xyz):
            np.minimum(minimum, xyz.min(axis=0), out=minimum)
            np.maximum(maximum, xyz.max(axis=0), out=maximum)
            valid_frames += len(xyz)
            episodes_with_valid_frames += 1

    with closing(CatalogEpisodes(source)) as episodes:
        dataset = TrajectoryTaskDataset(episodes, episodes.sources, rules, ("top",), episode_validator=observe,
                                        preparation=DataPreparation(io_threads=16))
        if not valid_frames or not (maximum > minimum).all():
            raise ValueError("Clean2500 raw index has no valid nondegenerate XYZ bounds")
        dataset.blocks = [(episode, rule, compact_anchors(anchors)) for episode, rule, anchors in dataset.blocks]
        write_index(output / "tasks.sqlite", dataset)
    stats = {"version": 1, "method": "train_catalog_full_frame_xyz_minmax_v1", "source": SOURCE,
             "frame": "base", "representation": "eef8", "validation_scope": "source",
             "validation_episodes": [], "validation_seed": validation_seed, "excluded_validation_episodes": 0,
             "minimum": minimum.tolist(), "maximum": maximum.tolist(), "catalog_episodes": count,
             "catalog_sha256": file_sha256(catalog), "valid_frames": valid_frames,
             "episodes_with_valid_frames": episodes_with_valid_frames,
             "urdf_sha256": source_contract(SOURCE)["kinematics"]["urdf_sha256"]}
    (output / "xyz.json").write_text(json.dumps(stats, indent=2) + "\n")
    return {"episodes": count, "windows": len(dataset), "tasks": dict(dataset.counts),
            "catalog_seconds": catalog_seconds, "total_seconds": time.monotonic() - started,
            "bytes": {path.name: path.stat().st_size for path in output.iterdir()}}
