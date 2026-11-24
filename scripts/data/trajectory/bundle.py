"""Build, verify, or compose trajectory source manifests without modifying their assets."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import yaml

from juice.dataloader.common.trajectory_cache_io import read_index_connection
from juice.dataloader.trajectory.catalog import completed_catalog_report, exclude_catalog_packs, verify_publication, writable_output
from juice.dataloader.trajectory.collection import CollectionEpisodes
from juice.dataloader.trajectory.collection_task_cache import source_task_index_path
from juice.dataloader.trajectory.source_bundle import (
    EEF8_REPRESENTATIONS, RAW_CLEAN_ADAPTER, load_source_bundles, parse_source_bundle,
)
from juice.dataloader.trajectory.sources import get_source
from juice.dataloader.trajectory.task_cache import inspect_index
from juice.dataloader.trajectory.tasks import TaskRule
from juice.training.validation import pinned_trajectory_indices, trajectory_holdout_entries
from juice.utils.mosaic import SINGLE_TOP, T_MOSAIC
from scripts.data.trajectory.fit_robotwin_xyz import file_sha256


class CatalogRows:
    """Metadata-only projection for validating one bundle without an inventory."""

    split = "train"

    def __init__(self, source):
        self.config = source
        with read_index_connection(source["catalog"]) as connection:
            report = completed_catalog_report(connection, source["name"])
            if source.get("publication_root") or report.get("lmdb_version"):
                verify_publication(source, list(connection.execute("SELECT split,path FROM packs")), report)
            if (report.get("raw_root") != source.get("raw_root")
                    or (report.get("storage") == RAW_CLEAN_ADAPTER) != ("raw_root" in source)):
                raise ValueError("catalog storage/root does not match the source bundle")
            rows = connection.execute("SELECT id,pack,key,uuid,length FROM episodes "
                                      "WHERE split='train' AND status='ready' ORDER BY pack,key")
            self.rows = list(exclude_catalog_packs(rows, set(source.get("excluded_packs", ())), 1))
        self.ids = [row[0] for row in self.rows]
        self.lengths = [row[4] for row in self.rows]

    def __len__(self):
        return len(self.rows)

    def index_rows(self, uuids=None):
        return (row for row in self.rows if uuids is None or row[3] in uuids)


def reference(path, directory):
    path = path.absolute()
    return str(path) if path.is_relative_to("/horizon-bucket") else os.path.relpath(path, directory)


def write_yaml(output, document):
    with writable_output(output).open("x") as stream:
        yaml.safe_dump(document, stream, sort_keys=False)


def verify_index(part, source, rules, expected, cache_dir=None):
    path = source_task_index_path(source, cache_dir)
    cached, checks = inspect_index(path, part, rules)
    dataset = SimpleNamespace(episodes=part, sources={source["name"]: source})
    eligible = {episode for episode, _, _ in cached["blocks"]}
    selected = pinned_trajectory_indices(dataset, eligible, expected)
    if len(selected) != len(expected):
        raise ValueError(f"{source['name']}: holdout identity missing or ambiguous in eligible indexed episodes")
    statistics = source.get("representations", {}).get("xyz_stats")
    if statistics is not None and "catalog_sha256" in statistics:
        if file_sha256(source["catalog"]) != statistics["catalog_sha256"]:
            raise ValueError(f"{source['name']}: XYZ statistics catalog SHA-256 does not match")
    training = Counter()
    for episode, rule, anchors in cached["blocks"]:
        if episode not in selected:
            training[rule] += len(anchors)
    indexed_windows = sum(cached["counts"].values())
    training_windows = sum(training.values())
    return {"source": source["name"], "episodes": len(part), "validation_episodes": len(selected),
            "training_episodes": len(part) - len(selected), "indexed_windows": indexed_windows,
            "excluded_windows": indexed_windows - training_windows, "training_windows": training_windows,
            **checks}, training


def verify_source(name, assets, rules=None):
    source = {"name": name, **assets, "options": {"identity_policy": assets.get("identity_policy", "uuid")}}
    if source["options"]["identity_policy"] not in ("uuid", "pack_uuid"):
        raise ValueError(f"{name}: identity_policy must be uuid or pack_uuid")
    if source.get("index_length_policy", "strict") not in ("strict", "actual_records"):
        raise ValueError(f"{name}: index_length_policy must be strict or actual_records")
    representations = source.get("representations")
    if representations is not None:
        profile = get_source(name)
        source["adapter"] = RAW_CLEAN_ADAPTER if "raw_root" in source else "hwm_lmdb"
        source["options"]["family"] = profile.family
        if "raw_root" in source:
            source["options"]["setting_type"] = "aloha_v2"
        source["normalization"] = profile.native_normalization()
        source = profile.represent(source, **representations)
    expected = holdout_identities({name: source})
    report, training = verify_index(CatalogRows(source), source, rules, expected)
    if not training:
        raise ValueError(f"{name}: the index and holdout leave no training windows")
    return report


def holdout_identities(sources):
    statistics = [stats for source in sources.values()
                  if (stats := source.get("representations", {}).get("xyz_stats")) is not None]
    identities = {(row["source"], row["episode_id"]) for stats in statistics for row in stats["validation_episodes"]}
    pinned = trajectory_holdout_entries(sources, SimpleNamespace(
        validation_seed=statistics[0]["validation_seed"] if statistics else 0, seed=0,
        validation_trajectory_episodes=len(identities)))
    return pinned[1] if pinned is not None else set()


def verify_collection(path, rules, cache_dir):
    episodes = CollectionEpisodes(path, use_merged_catalog=False)
    try:
        expected = holdout_identities(episodes.sources)
        reports, training = [], Counter()
        for part in episodes.datasets:
            name = part.config["name"]
            report, counts = verify_index(part, episodes.sources[name], rules,
                                          {identity for identity in expected if identity[0] == name}, cache_dir)
            reports.append(report)
            training.update(counts)
        if not training or (rules is not None and set(training) != set(range(len(rules)))):
            raise ValueError("the collection holdout leaves an enabled training task empty")
        return reports
    finally:
        episodes.close()


def freeze_alias_exclusions(collection, name, catalog):
    episodes = CollectionEpisodes(collection, use_merged_catalog=False)
    try:
        part = next((part for part in episodes.datasets if part.config["name"] == name), None)
        if part is None or Path(part.config["catalog"]).resolve() != Path(catalog).resolve():
            raise ValueError(f"{name}: reference collection does not use the bundle catalog")
        selected = set(part.ids)
        retained, removed = set(), set()
        for identity, pack, _, _, _ in part.index_rows():
            (retained if identity in selected else removed).add(pack)
        if retained & removed:
            raise ValueError(f"{name}: reference collection excludes partial packs; provide a standalone index")
        return sorted(removed)
    finally:
        episodes.close()


def build_bundle(document, output):
    name, assets = parse_source_bundle(document, output.absolute().parent)
    report = verify_source(name, assets)
    write_yaml(output, document)
    return report


def compose(output, inventory, bundle_paths):
    directory = output.absolute().parent
    references = [reference(path, directory) for path in bundle_paths]
    sources = load_source_bundles(references, directory)
    registered = json.loads(inventory.read_text())["sources"]
    if unknown := sources.keys() - registered.keys():
        raise ValueError(f"source bundles missing from inventory: {sorted(unknown)}")
    write_yaml(output, {"version": 1, "kind": "collection", "inventory": reference(inventory, directory),
                        "source_bundles": references})
    return {"sources": list(sources), "output": str(output.absolute())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build")
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--source", required=True)
    build.add_argument("--catalog", type=Path, required=True)
    build.add_argument("--task-index", type=Path, required=True)
    build.add_argument("--xyz-stats", type=Path)
    build.add_argument("--state", choices=("eef8", "none"), default="eef8")
    build.add_argument("--cameras", nargs="+")
    build.add_argument("--camera-layout", choices=(SINGLE_TOP, T_MOSAIC))
    storage = build.add_mutually_exclusive_group()
    storage.add_argument("--raw-root", type=Path)
    storage.add_argument("--publication-root", type=Path)
    build.add_argument("--identity-policy", choices=("uuid", "pack_uuid"))
    build.add_argument("--index-length-policy", choices=("strict", "actual_records"))
    build.add_argument("--from-collection", type=Path, help="freeze whole-pack alias exclusions from this recipe")
    holdout = build.add_mutually_exclusive_group(required=True)
    holdout.add_argument("--holdout", type=Path)
    holdout.add_argument("--train-only", action="store_true")
    composition = subparsers.add_parser("compose")
    composition.add_argument("--output", type=Path, required=True)
    composition.add_argument("--inventory", type=Path, required=True)
    composition.add_argument("bundles", type=Path, nargs="+")
    verify = subparsers.add_parser("verify")
    verify.add_argument("manifest", type=Path)
    verify.add_argument("--tasks", type=Path, help="compare with the rules in this task config")
    verify.add_argument("--task-cache-dir", type=Path, help="fallback root for legacy collection sources")
    index = subparsers.add_parser("index-raw", help="index original Clean2500 Parquet and video assets without conversion")
    index.add_argument("--raw-root", type=Path, required=True)
    index.add_argument("--output", type=Path, required=True)
    index.add_argument("--tasks", type=Path, required=True)
    index.add_argument("--limit-episodes", type=int)
    index.add_argument("--validation-seed", type=int, default=4242)
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            directory = args.output.absolute().parent
            document = {"schema_version": 1, "source": args.source, "catalog": reference(args.catalog, directory),
                        "task_index": reference(args.task_index, directory),
                        "validation_episodes": [] if args.train_only else reference(args.holdout, directory)}
            if args.xyz_stats is not None:
                document["representations"] = {**EEF8_REPRESENTATIONS,
                                               "state": None if args.state == "none" else args.state,
                                               "xyz_stats": reference(args.xyz_stats, directory)}
            for key in ("cameras", "identity_policy", "index_length_policy", "camera_layout"):
                if (value := getattr(args, key)) is not None:
                    document[key] = value
            if args.raw_root is not None:
                document["raw_root"] = reference(args.raw_root, directory)
            if args.publication_root is not None:
                document["publication_root"] = reference(args.publication_root, directory)
            if args.from_collection is not None:
                excluded = freeze_alias_exclusions(args.from_collection, args.source, args.catalog)
                if excluded:
                    document["excluded_packs"] = [reference(Path(pack), directory) for pack in excluded]
            result = build_bundle(document, args.output)
        elif args.command == "compose":
            result = compose(args.output, args.inventory, args.bundles)
        elif args.command == "index-raw":
            from scripts.data.trajectory.index_robotwin_clean_raw import index_raw

            result = index_raw(args.raw_root, args.output, args.tasks, args.limit_episodes, args.validation_seed)
        else:
            manifest = args.manifest.absolute()
            document = yaml.safe_load(manifest.read_text())
            rules = None if args.tasks is None else [TaskRule(**rule) for rule in yaml.safe_load(
                args.tasks.read_text())["tasks"]]
            if isinstance(document, dict) and document.get("kind") == "collection":
                if merged := document.get("merged_catalog"):
                    if not Path(merged).is_absolute() or not Path(merged).is_file():
                        raise ValueError("merged_catalog must be an existing absolute path")
                reports = verify_collection(manifest, rules, args.task_cache_dir)
            else:
                name, assets = parse_source_bundle(document, manifest.parent)
                reports = [verify_source(name, assets, rules)]
            result = {"sources": reports, **{key: sum(row[key] for row in reports) for key in
                      ("episodes", "validation_episodes", "training_episodes", "excluded_windows", "training_windows")}}
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error, yaml.YAMLError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
