"""One source registry for all HWM families, independent of task construction."""

from bisect import bisect_right
from collections import Counter, OrderedDict
from collections.abc import Sequence
from contextlib import closing
import hashlib
from itertools import groupby
import json
import os
from pathlib import Path
import re

import numpy as np
import yaml

from juice.data.trajectories.catalog import CatalogEpisodes, connect_readonly, load_source_config, scan_catalog, writable_output
from juice.data.trajectories.hwm import PRIMARY_CAMERAS


CHALLENGE_TASK_NAMES = {
    "倒水-AH202502130001": "water_pouring", "叠毛巾-AH202502130002": "towel_folding",
    "叠盘子-AH202501130003": "plates_stacking", "叠短裤-AH202503060005": "shorts_folding",
    "盖笔帽-AH202501250001": "pen_capping",
}


def instruction_stamp(directory):
    stat = (Path(directory) / "data.mdb").stat()
    return [stat.st_size, stat.st_mtime_ns]


def collection_sources(config_path, selected_sources=None):
    path = Path(config_path).resolve()
    config = yaml.safe_load(path.read_text())
    fields = {"version", "kind", "inventory", "catalog_root", "sources", "normalization", "overrides", "representations"}
    if not isinstance(config, dict) or config.get("version") != 1 or config.get("kind") != "collection" or set(config) - fields:
        raise ValueError("invalid trajectory collection configuration")
    inventory_path = Path(config["inventory"])
    if not inventory_path.is_absolute():
        inventory_path = path.parent / inventory_path
    payload = inventory_path.read_bytes()
    inventory = json.loads(payload)
    names = config.get("sources", list(inventory["sources"]))
    if not isinstance(names, list) or not names or not all(isinstance(name, str) for name in names) or len(set(names)) != len(names):
        raise ValueError("collection sources must be a distinct nonempty list")
    if set(names) - set(inventory["sources"]):
        raise ValueError("unknown collection source")
    if selected_sources is not None:
        if (not isinstance(selected_sources, list) or not selected_sources
                or not all(isinstance(name, str) for name in selected_sources)
                or len(set(selected_sources)) != len(selected_sources)):
            raise ValueError("selected_sources must be a distinct nonempty list")
        if set(selected_sources) - set(names):
            raise ValueError("selected_sources must be a subset of the configured collection sources")
        names = [name for name in names if name in selected_sources]
        config = {**config, "sources": names}
    if set(config.get("overrides", {})) - set(inventory["sources"]):
        raise ValueError("unknown source override")
    root = Path(config["catalog_root"])
    if not root.is_absolute():
        raise ValueError("catalog_root must be absolute")
    sources = []
    for name in names:
        if name not in inventory["sources"] or not re.fullmatch(r"[a-zA-Z0-9_]+", name):
            raise ValueError(f"unknown or unsafe source name: {name}")
        entry = inventory["sources"][name]
        family = entry["dataset_type"]
        if family not in PRIMARY_CAMERAS:
            raise ValueError(f"unimplemented source family: {family}")
        splits = {}
        for pattern in entry["path_patterns"]:
            parts = Path(pattern).parts
            split = "test" if "test" in parts else "val" if "val" in parts else "train"
            selection = splits.setdefault(split, {"patterns": [], "exclude_patterns": entry.get("exclude_patterns", [])})
            selection["patterns"].append(pattern)
        filters = {}
        if family == "robocasa":
            filters["if_mobile"] = False
            if name != "robocasa_target":
                filters["if_mimicgen"] = name == "robocasa_pretrain_mg"
        options = {"family": family, "setting_type": entry.get("setting_type"), "record_filters": filters,
                   "adapter_version": 1}
        if name == "challenge":
            options["task_name_prefix_map"] = CHALLENGE_TASK_NAMES
        elif name == "challenge_finetune":
            options["task_name_prefix_map"] = {task: task for task in CHALLENGE_TASK_NAMES.values()}
        instruction_paths = entry.get("instruction_paths", [])
        if not instruction_paths and inventory.get("data_base") and family in ("agilex", "rh20t"):
            instruction_paths = [str(Path(inventory["data_base"]) / "instructions_v2" / family)]
            if name == "horizon_grasp_anything":
                instruction_paths.append(str(Path(inventory["data_base"]) / "instructions_v2" / "horizon_piper_grasp_anything_2025"))
        if instruction_paths:
            options["instruction_paths"] = instruction_paths
            options["instruction_fingerprints"] = [instruction_stamp(directory) for directory in instruction_paths]
        override = config.get("overrides", {}).get(name, {})
        if set(override) - {"camera", "catalog", "normalization", "annotations", "index_length_policy", "identity_policy", "action_conversion", "episode_manifest", "representations"}:
            raise ValueError("unsupported source override; paths/splits live in the inventory")
        if "camera" in override:
            options["camera"] = override["camera"]
        if "index_length_policy" in override:
            if override["index_length_policy"] not in ("strict", "actual_records"):
                raise ValueError("index_length_policy must be strict or actual_records")
            options["index_length_policy"] = override["index_length_policy"]
        if "identity_policy" in override:
            if override["identity_policy"] not in ("uuid", "pack_uuid"):
                raise ValueError("identity_policy must be uuid or pack_uuid")
            options["identity_policy"] = override["identity_policy"]
        source = {"version": 1, "name": name, "adapter": "hwm_lmdb", "options": options,
                  "primary_camera": "top", "splits": splits, "catalog": str(root / name / "catalog.sqlite"),
                  "normalization": override.get("normalization", config.get("normalization", {"mode": "deferred"}))}
        if "catalog" in override:
            catalog = override["catalog"]
            if not isinstance(catalog, str) or not Path(catalog).is_absolute():
                raise ValueError("source catalog override must be an absolute path")
            source["catalog"] = catalog
        if "annotations" in override:
            source["annotations"] = override["annotations"]
        if "action_conversion" in override:
            source["action_conversion"] = override["action_conversion"]
        if "episode_manifest" in override:
            source["episode_manifest"] = override["episode_manifest"]
        representations = override.get("representations", config.get("representations"))
        if representations is not None:
            from juice.data.trajectories.hwm_conversion import training_representation_source

            required = {"action", "state", "calibration_provenance"}
            if (not isinstance(representations, dict) or not required <= set(representations)
                    or set(representations) - required - {"rotation_branch", "xyz_stats"}):
                raise ValueError("Collection representations require action, state (or null), calibration_provenance")
            source = training_representation_source(source, **representations)
        sources.append(load_source_config(source))
    return config, sources, hashlib.sha256(payload).hexdigest()


def write_report(path, report):
    output = writable_output(path)
    temporary = output.with_name(output.name + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, output)


def scan_collection(config_path, work_dir, workers=2, selected_sources=None):
    config, sources, inventory_hash = collection_sources(config_path, selected_sources)
    report = {"status": "scanning", "inventory_sha256": inventory_hash, "sources": {},
              "requested_sources": [source["name"] for source in sources], "model_training_run": False}
    output = Path(work_dir) / "collection-progress.json"
    for source in sources:
        report["active_source"] = source["name"]
        write_report(output, report)
        try:
            result = scan_catalog(source, Path(work_dir) / source["name"], workers)
            report["sources"][source["name"]] = result
        except Exception as error:
            report["sources"][source["name"]] = {"status": "failed", "error": str(error)}
        write_report(output, report)
    report["active_source"] = None
    report["status"] = "complete" if all(result.get("status") == "complete" for result in report["sources"].values()) else "incomplete"
    write_report(output, report)
    return report


class CollectionEpisodes(Sequence):
    def __init__(self, config_path, split="train", max_episodes=None, cache_episodes=2, max_episodes_per_source=None,
                 selected_sources=None):
        config, sources, inventory_hash = collection_sources(config_path, selected_sources)
        if max_episodes is not None and (type(max_episodes) is not int or max_episodes < 1):
            raise ValueError("max_episodes must be positive")
        if max_episodes_per_source is not None and (type(max_episodes_per_source) is not int or max_episodes_per_source < 1):
            raise ValueError("max_episodes_per_source must be positive")
        self.datasets, self.ends, self.sources = [], [], {}
        self.cameras = ("top",)
        self.active_sources = OrderedDict()
        self.skipped_splits = [source["name"] for source in sources if split not in source["splits"]]
        self.duplicate_alias_rows = 0
        selected = [source for source in sources if split in source["splits"]]
        if (max_episodes is not None or max_episodes_per_source is not None) and any(
                source.get("episode_manifest") is not None for source in selected):
            raise ValueError("manifest-pinned episode selection cannot be truncated")
        try:
            for source in selected:
                self.datasets.append(CatalogEpisodes(source, split, cache_episodes=cache_episodes))
                self.sources.update(self.datasets[-1].sources)
            pack_counts = Counter()
            for dataset in self.datasets:
                with closing(connect_readonly(dataset.config["catalog"])) as connection:
                    pack_counts.update(row[0] for row in connection.execute("SELECT path FROM packs WHERE split=?", (split,)))
            shared = {pack for pack, count in pack_counts.items() if count > 1}
            seen = set()
            total = 0
            for dataset in self.datasets:
                drop = set()
                eligible_ids = set(dataset.ids.tolist()) if dataset.config.get("episode_manifest") else None
                with closing(connect_readonly(dataset.config["catalog"])) as connection:
                    for row in connection.execute("SELECT id,pack,uuid FROM episodes WHERE split=? AND status='ready' ORDER BY pack,key", (split,)):
                        if (eligible_ids is not None and row["id"] not in eligible_ids) or row["pack"] not in shared:
                            continue
                        identity = (row["pack"], row["uuid"])
                        if identity in seen:
                            drop.add(row["id"])
                        else:
                            seen.add(identity)
                self.duplicate_alias_rows += len(drop)
                if drop:
                    keep = np.fromiter((int(identity) not in drop for identity in dataset.ids), dtype=bool)
                    dataset.ids, dataset.lengths = dataset.ids[keep], dataset.lengths[keep]
                if max_episodes_per_source is not None:
                    dataset.ids = dataset.ids[:max_episodes_per_source]
                    dataset.lengths = dataset.lengths[:max_episodes_per_source]
                if max_episodes is not None:
                    dataset.ids = dataset.ids[:max(0, max_episodes - total)]
                    dataset.lengths = dataset.lengths[:max(0, max_episodes - total)]
                total += len(dataset)
                self.ends.append(total)
            if not total:
                raise ValueError("no eligible collection episodes for the requested split")
            self.config_signature = json.dumps({"collection": config, "inventory_sha256": inventory_hash,
                                               "sources": [dataset.config_signature for dataset in self.datasets],
                                               "max_episodes": max_episodes,
                                               "max_episodes_per_source": max_episodes_per_source}, sort_keys=True)
        except BaseException:
            self.close()
            raise

    def __len__(self):
        return self.ends[-1]

    def set_contexts(self, contexts):
        if contexts is not None and len(contexts) != len(self):
            raise ValueError("prepared contexts must match selected collection episodes")
        start = 0
        for dataset, stop in zip(self.datasets, self.ends):
            dataset.set_contexts(None if contexts is None else contexts[start:stop])
            start = stop

    def set_prepared_packs(self, paths):
        for dataset in self.datasets:
            dataset.set_prepared_packs(paths.get(dataset.config["name"], ()))

    @property
    def lengths(self):
        return np.concatenate([dataset.lengths for dataset in self.datasets])

    def locate(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        position = bisect_right(self.ends, index)
        if position not in self.active_sources:
            if len(self.active_sources) >= 4:
                previous, _ = self.active_sources.popitem(last=False)
                self.datasets[previous].close()
            self.active_sources[position] = None
        self.active_sources.move_to_end(position)
        return self.datasets[position], index - (self.ends[position - 1] if position else 0)

    def descriptor(self, index):
        dataset, local = self.locate(index)
        return dataset.descriptor(local)

    def __getitem__(self, index):
        dataset, local = self.locate(index)
        return dataset[local]

    def read_window(self, index, action_steps, *, anchor=None):
        dataset, local = self.locate(index)
        return dataset.read_window(local, action_steps, anchor=anchor)

    def read_state(self, index, anchor):
        dataset, local = self.locate(index)
        return dataset.read_state(local, anchor)

    def read_many(self, indices, *, workers=1, readahead=True):
        result = []
        for _, group in groupby(indices, key=lambda index: bisect_right(self.ends, index)):
            selected = list(group)
            dataset, local = self.locate(selected[0])
            offset = selected[0] - local
            result.extend(dataset.read_many([index - offset for index in selected], workers=workers, readahead=readahead))
        return result

    def read_image(self, index, step, camera=None):
        dataset, local = self.locate(index)
        return dataset.read_image(local, step, camera)

    def read_images(self, index, steps, camera=None):
        dataset, local = self.locate(index)
        return dataset.read_images(local, steps, camera)

    def set_image_read_mode(self, mode):
        for dataset in self.datasets:
            dataset.set_image_read_mode(mode)

    def close(self):
        for dataset in self.datasets:
            dataset.close()
        self.active_sources.clear()
