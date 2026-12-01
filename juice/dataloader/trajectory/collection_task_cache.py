"""Persist and compose task indexes for individual catalog sources."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
import time

from juice.dataloader.common.trajectory_cache_io import read_once
from juice.dataloader.trajectory.catalog import writable_output
from juice.dataloader.trajectory.task_cache import index_path, read_index, write_index
from juice.dataloader.trajectory.tasks import TrajectoryTaskDataset
from juice.utils.mosaic import SINGLE_TOP


def source_task_index_path(source, cache_dir):
    if "task_index" in source:
        return Path(source["task_index"])
    if cache_dir is None:
        raise ValueError(f"{source['name']}: specify task_index or trajectory_task_cache_dir")
    return index_path(Path(cache_dir) / source["name"])


def prepare_collection_task_index(episodes, sources, rules, cameras, image_size, cfg, tokenizer,
                                  preparation, episode_validator, text_filter, *, build=False, layouts=None,
                                  camera_layout=SINGLE_TOP, target_frame="base", conditioning_mode="raw",
                                  R_cam_to_canonical_base=None):
    if cfg.action_mode != "padded":
        raise ValueError("per-source collection task indexes require padded action mode")

    def load_part(source_episodes):
        name = source_episodes.config["name"]
        source = {name: sources[name]}
        started = time.monotonic()
        path = read_once(preparation, lambda: source_task_index_path(source_episodes.config, cfg.trajectory_task_cache_dir))

        def load():
            if not path.is_file():
                return None, "missing"
            try:
                return read_index(path, source_episodes, rules, allow_empty=True), None
            except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, IndexError,
                    OverflowError, AttributeError) as error:
                return None, f"{type(error).__name__}: {error}"

        cached, reason = read_once(preparation, load)
        if reason is not None:
            if not build:
                raise RuntimeError(f"trajectory task cache missing or invalid: {path}; {reason}; prepare it offline")
            preparation.checked(lambda: writable_output(path) if preparation.rank == 0 else None)
            part = TrajectoryTaskDataset(
                source_episodes, source, rules, cameras, image_size, episode_validator=episode_validator,
                text_filter=text_filter, preparation=preparation, _allow_empty=True, camera_layout=camera_layout)
            if layouts is not None:
                for peer in preparation.exchange(layouts):
                    for layout_name, layout in peer.items():
                        if layouts.setdefault(layout_name, layout) != layout:
                            raise ValueError("native action layouts/semantics differ across preparation ranks")
            preparation.checked(lambda: write_index(path, part) if preparation.rank == 0 else None)
            cached = vars(part)
            status = "written"
        else:
            status = "hit"
        if preparation.rank == 0:
            print(json.dumps({"event": "trajectory_source_task_cache", "source": name, "status": status,
                              "episodes": len(source_episodes), "path": str(path),
                              "seconds": time.monotonic() - started}), flush=True)
        return cached

    return combine_task_indexes(episodes, sources, rules, cameras, image_size,
                                (load_part(part) for part in episodes.datasets if len(part)),
                                camera_layout=camera_layout, target_frame=target_frame,
                                conditioning_mode=conditioning_mode, R_cam_to_canonical_base=R_cam_to_canonical_base)


def combine_task_indexes(episodes, sources, rules, cameras, image_size, indexes, *, camera_layout=SINGLE_TOP,
                         camera_lookup=None, camera_prompt=None, target_frame="base", conditioning_mode="raw",
                         R_cam_to_canonical_base=None):
    combined = {"blocks": [], "ends": [], "episode_lengths": [], "language_identities": [],
                "episode_contexts": [], "prepared_packs": defaultdict(set), "counts": Counter(),
                "filtered_counts": Counter(), "source_counts": Counter()}
    offset = 0
    for cached in indexes:
        combined["episode_lengths"].extend(cached["episode_lengths"])
        combined["language_identities"].extend(cached["language_identities"])
        combined["episode_contexts"].extend(cached["episode_contexts"])
        for episode, rule, anchors in cached["blocks"]:
            combined["blocks"].append((offset + episode, rule, anchors))
            combined["ends"].append((combined["ends"][-1] if combined["ends"] else 0) + len(anchors))
        for field in ("counts", "filtered_counts", "source_counts"):
            combined[field].update(cached[field])
        for source_name, paths in cached["prepared_packs"].items():
            combined["prepared_packs"][source_name].update(paths)
        offset += len(cached["episode_lengths"])
    if not combined["ends"]:
        raise ValueError("no eligible trajectory tasks after boundary/validity filtering")
    result = TrajectoryTaskDataset(episodes, sources, rules, cameras, image_size, _prepared_index=combined,
                                   camera_layout=camera_layout, camera_lookup=camera_lookup, camera_prompt=camera_prompt,
                                   target_frame=target_frame, conditioning_mode=conditioning_mode,
                                   R_cam_to_canonical_base=R_cam_to_canonical_base)
    result._index_generation = "loaded_per_source_task_indexes"
    return result
