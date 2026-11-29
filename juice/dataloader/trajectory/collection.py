"""One source registry for all HWM families, independent of task construction."""

from bisect import bisect_right
from collections import Counter
from copy import copy
from collections.abc import Sequence
from contextlib import closing, nullcontext
import hashlib
from itertools import groupby
import json
import os
from pathlib import Path
import re

import numpy as np
import yaml

from juice.dataloader.trajectory.catalog import CatalogEpisodes, connect_readonly, load_source_config, scan_catalog, writable_output
from juice.dataloader.trajectory.common.hwm import PRIMARY_CAMERAS
from juice.dataloader.trajectory.common.publication import LOGICAL_EPISODE_SPLIT, read_publication, reject_published_xyz_stats
from juice.dataloader.trajectory.source_bundle import RAW_CLEAN_ADAPTER, load_source_bundles
from juice.dataloader.trajectory.sources import SOURCES, get_source
from juice.dataloader.trajectory.sources.base import native_options


def collection_sources(config_path, selected_sources=None, *, publications=None):
    path = Path(config_path).resolve()
    config = yaml.safe_load(path.read_text())
    fields = {"version", "kind", "inventory", "catalog_root", "sources", "normalization",
              "overrides", "representations", "merged_catalog", "source_bundles"}
    if not isinstance(config, dict) or config.get("version") != 1 or config.get("kind") != "collection" or set(config) - fields:
        raise ValueError("invalid trajectory collection configuration")
    inventory_path = Path(config["inventory"])
    if not inventory_path.is_absolute():
        inventory_path = path.parent / inventory_path
    payload = inventory_path.read_bytes()
    inventory = json.loads(payload)
    bundles = (load_source_bundles(config["source_bundles"], path.parent, publications=publications)
               if "source_bundles" in config else {})
    names = config.get("sources", list(bundles or inventory["sources"]))
    if not isinstance(names, list) or not names or not all(isinstance(name, str) for name in names) or len(set(names)) != len(names):
        raise ValueError("collection sources must be a distinct nonempty list")
    if (set(names) | bundles.keys()) - set(inventory["sources"]):
        raise ValueError("unknown collection source")
    if bundles.keys() - set(names):
        raise ValueError("source_bundles must refer to configured collection sources")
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
    root = Path(config["catalog_root"]) if "catalog_root" in config else None
    if root is not None and not root.is_absolute():
        raise ValueError("catalog_root must be absolute")
    sources = []
    for name in names:
        if name not in inventory["sources"] or not re.fullmatch(r"[a-zA-Z0-9_]+", name):
            raise ValueError(f"unknown or unsafe source name: {name}")
        entry = inventory["sources"][name]
        family = entry["dataset_type"]
        override = config.get("overrides", {}).get(name, {})
        bundle = bundles.get(name, {})
        profile = SOURCES.get(name)
        if family not in PRIMARY_CAMERAS and not (
                bundle.get("split_policy") == LOGICAL_EPISODE_SPLIT
                and profile is not None and profile.family == family):
            raise ValueError(f"unimplemented source family: {family}")
        if bundle.get("split_policy") == LOGICAL_EPISODE_SPLIT:
            representations = config.get("representations")
            if bundle.get("norm_stats"):
                reject_published_xyz_stats(name, bundle.get("representations"))
                reject_published_xyz_stats(name, representations)
                reject_published_xyz_stats(name, override.get("representations"))
            if override:
                raise ValueError(f"{name}: overrides are not allowed for a logical publication")
            if bundle.get("options", {}).get("family") != family:
                raise ValueError(f"{name}: published family disagrees with the collection inventory")
            if representations is not None and (
                    not isinstance(representations, dict)
                    or any(representations.get(kind) != bundle["representations"][kind]
                           for kind in ("action", "state"))
                    or representations.get("rotation_branch") is not None):
                raise ValueError(f"{name}: collection representation disagrees with published action/state")
            sources.append(bundle)
            continue
        splits = {}
        for pattern in entry["path_patterns"]:
            parts = Path(pattern).parts
            split = "test" if "test" in parts else "val" if "val" in parts else "train"
            selection = splits.setdefault(split, {"patterns": [], "exclude_patterns": entry.get("exclude_patterns", [])})
            selection["patterns"].append(pattern)
        options = (profile.options(entry, inventory.get("data_base")) if profile is not None else
                   native_options(entry, inventory.get("data_base")))
        if set(override) - {"camera", "catalog", "normalization", "annotations", "index_length_policy",
                            "identity_policy", "action_conversion", "episode_manifest", "representations",
                            "task_index", "validation_episodes", "cameras", "camera_layout", "publication_root"}:
            raise ValueError("unsupported source override; paths/splits live in the inventory")
        if overlap := set(override) & set(bundle):
            raise ValueError(f"{name}: overrides cannot replace bundled fields: {sorted(overlap)}")
        override = {**bundle, **override}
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
                  "primary_camera": "top", "splits": splits,
                  "normalization": override.get("normalization", config.get("normalization", {"mode": "deferred"}))}
        if "raw_root" in bundle:
            source.update(adapter=RAW_CLEAN_ADAPTER, splits={"train": bundle["raw_root"]})
        if "publication_root" in override:
            published = Path(override["publication_root"])
            if not published.is_absolute() or "camera_layout" not in override or "raw_root" in bundle:
                raise ValueError(f"{name}: publication_root requires an absolute LMDB root and declared camera_layout")
            receipt, _ = read_publication(published, name, override["camera_layout"])
            source.update(publication_root=str(published), splits={
                split: {"patterns": [str(published / "packs" / split / "*")]}
                for split in sorted({row["split"] for row in receipt["packs"]})
            })
        if "catalog" in override:
            catalog = override["catalog"]
            if not isinstance(catalog, str) or not Path(catalog).is_absolute():
                raise ValueError("source catalog override must be an absolute path")
            source["catalog"] = catalog
        elif root is not None:
            source["catalog"] = str(root / name / "catalog.sqlite")
        else:
            raise ValueError(f"{name}: specify a catalog in its source bundle, override, or catalog_root")
        if "annotations" in override:
            source["annotations"] = override["annotations"]
        if "action_conversion" in override:
            source["action_conversion"] = override["action_conversion"]
        if "episode_manifest" in override:
            source["episode_manifest"] = override["episode_manifest"]
        for key in ("task_index", "validation_episodes", "cameras", "camera_layout", "excluded_packs"):
            if key in override:
                source[key] = override[key]
        representations = override.get("representations", config.get("representations"))
        if representations is not None:
            required = {"action", "state", "calibration_provenance"}
            if (not isinstance(representations, dict) or not required <= set(representations)
                    or set(representations) - required - {"rotation_branch", "xyz_stats"}):
                raise ValueError("Collection representations require action, state (or null), calibration_provenance")
            if bundle and "normalization" not in override and "normalization" not in config:
                source["normalization"] = get_source(name).native_normalization()
            source = get_source(name).represent(source, **representations)
        sources.append(load_source_config(source))
    published = {source["representations"]["action"] for source in sources
                 if source.get("split_policy") == LOGICAL_EPISODE_SPLIT}
    if published and (len(published) != 1 or any(
            source.get("action_conversion") or (source.get("representations") or {}).get("action", "joint") not in published
            or (source.get("representations") or {}).get("state", "joint") not in published
            for source in sources)):
        raise ValueError("logical publications require matching action/state representations; cannot mix joint and EEF8")
    if any(source["adapter"].startswith(RAW_CLEAN_ADAPTER) for source in sources) and any(
            not source["adapter"].startswith(RAW_CLEAN_ADAPTER) for source in sources):
        raise ValueError("mixing Clean2500 Parquet/MP4 with LMDB is unsupported; convert to LMDB first")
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


class MergedCatalog:
    def __init__(self, path, sources):
        self.path = Path(path)
        if not self.path.is_absolute() or not self.path.is_file():
            raise ValueError("merged catalog requires an existing absolute path")
        self.pid = os.getpid()
        self.connection = None
        self.threaded_reader = False
        connection = self.get()
        if connection.execute("SELECT value FROM manifest WHERE key='status'").fetchone()[0] != "complete":
            raise ValueError("merged catalog is incomplete")
        catalogs = dict(connection.execute("SELECT name,catalog FROM sources"))
        if any(catalogs.get(source["name"]) != source["catalog"] for source in sources):
            raise ValueError("merged catalog does not match the selected source catalogs")

    def get(self):
        if self.pid != os.getpid():
            self.close()
            self.pid = os.getpid()
        if self.connection is None:
            self.connection = connect_readonly(self.path, check_same_thread=not self.threaded_reader)
        return self.connection

    def verify_report(self, source, report):
        row = self.get().execute(
            "SELECT value FROM metadata WHERE source=? AND key='report'", (source,)).fetchone()
        if row is None or json.loads(row[0]) != report:
            raise ValueError(f"merged catalog snapshot differs for source: {source}")

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def __getstate__(self):
        return {**self.__dict__, "connection": None}

    def thread_reader(self):
        reader = copy(self)
        reader.threaded_reader = True
        return reader


class CollectionEpisodes(Sequence):
    @classmethod
    def from_verified(cls, datasets):
        collection = cls.__new__(cls)
        collection.datasets = datasets
        collection.merged_catalog = None
        collection.ends = np.cumsum([len(dataset) for dataset in datasets]).tolist()
        collection.sources = {name: source for dataset in datasets for name, source in dataset.sources.items()}
        collection.cameras = tuple(dict.fromkeys(camera for dataset in datasets for camera in dataset.cameras))
        collection.config_signature = json.dumps([(dataset.config["name"], dataset.config_signature)
                                                  for dataset in datasets])
        collection.bad_frames_sha256 = tuple((dataset.config["name"], dataset.bad_frames_sha256)
                                             for dataset in datasets if dataset.bad_frames_sha256 is not None)
        collection.skipped_splits, collection.duplicate_alias_rows = [], 0
        return collection

    def __init__(self, config_path, split="train", max_episodes=None, cache_episodes=2, max_episodes_per_source=None,
                 selected_sources=None, *, use_merged_catalog=True):
        config, sources, inventory_hash = collection_sources(config_path, selected_sources)
        if max_episodes is not None and (type(max_episodes) is not int or max_episodes < 1):
            raise ValueError("max_episodes must be positive")
        if max_episodes_per_source is not None and (type(max_episodes_per_source) is not int or max_episodes_per_source < 1):
            raise ValueError("max_episodes_per_source must be positive")
        self.datasets, self.ends, self.sources = [], [], {}
        self.skipped_splits = [source["name"] for source in sources if split not in source["splits"]]
        self.duplicate_alias_rows = 0
        selected = [source for source in sources if split in source["splits"]]
        self.cameras = tuple(dict.fromkeys(("top", *(camera for source in selected
                                                     for camera in source.get("cameras", ())))))
        self.merged_catalog = (MergedCatalog(config["merged_catalog"], selected)
                               if use_merged_catalog and config.get("merged_catalog") else None)
        if (max_episodes is not None or max_episodes_per_source is not None) and any(
                source.get("episode_manifest") is not None or source.get("excluded_packs") for source in selected):
            raise ValueError("manifest-pinned episode selection cannot be truncated")
        try:
            for source in selected:
                self.datasets.append(CatalogEpisodes(source, split, cache_episodes=cache_episodes,
                                                     merged_catalog=self.merged_catalog))
                self.sources.update(self.datasets[-1].sources)
            self.bad_frames_sha256 = tuple((dataset.config["name"], dataset.bad_frames_sha256) for dataset in self.datasets
                                           if dataset.bad_frames_sha256 is not None)
            pack_counts = Counter()
            for dataset in self.datasets:
                reader = (closing(connect_readonly(dataset.config["catalog"])) if self.merged_catalog is None
                          else nullcontext(self.merged_catalog.get()))
                with reader as connection:
                    query = ("SELECT DISTINCT pack FROM episodes WHERE split=? AND status='ready'"
                             if dataset.config.get("split_policy") == LOGICAL_EPISODE_SPLIT
                             else "SELECT path FROM packs WHERE split=?")
                    parameters = [split]
                    if self.merged_catalog is not None:
                        query += " AND source=?"
                        parameters.append(dataset.config["name"])
                    pack_counts.update(row[0] for row in connection.execute(query, parameters))
            shared = {pack for pack, count in pack_counts.items() if count > 1}
            seen = set()
            total = 0
            for dataset in self.datasets:
                drop = set()
                pinned = dataset.config.get("episode_manifest") or dataset.config.get("excluded_packs")
                eligible_ids = set(dataset.ids.tolist()) if pinned else None
                if shared:
                    reader = (closing(connect_readonly(dataset.config["catalog"])) if self.merged_catalog is None
                              else nullcontext(self.merged_catalog.get()))
                    with reader as connection:
                        query = "SELECT id,pack,uuid FROM episodes WHERE split=? AND status='ready'"
                        parameters = [split]
                        if self.merged_catalog is not None:
                            query += " AND source=?"
                            parameters.append(dataset.config["name"])
                        query += " ORDER BY pack,key"
                        for row in connection.execute(query, parameters):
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

    def read_views(self, index, step, cameras):
        dataset, local = self.locate(index)
        return dataset.read_views(local, step, cameras)

    def read_images(self, index, steps, camera=None):
        dataset, local = self.locate(index)
        return dataset.read_images(local, steps, camera)

    def read_window_and_images(self, index, action_steps, steps, camera=None, *, anchor=None):
        dataset, local = self.locate(index)
        return dataset.read_window_and_images(local, action_steps, steps, camera, anchor=anchor)

    def set_image_read_mode(self, mode):
        for dataset in self.datasets:
            dataset.set_image_read_mode(mode)

    def thread_reader(self):
        reader = copy(self)
        reader.merged_catalog = self.merged_catalog.thread_reader() if self.merged_catalog is not None else None
        reader.datasets = [dataset.thread_reader(reader.merged_catalog) for dataset in self.datasets]
        return reader

    def close(self):
        for dataset in self.datasets:
            dataset.close()
        if self.merged_catalog is not None:
            self.merged_catalog.close()
