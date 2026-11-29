"""Compile published EEF8 indexes and a training recipe without opening episode media."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import shutil

import yaml

from juice.dataloader.trajectory.catalog import load_source_config
from juice.dataloader.trajectory.collection import collection_sources
from juice.dataloader.trajectory.tasks import TaskRule
from juice.dataloader.vqa import catalog as vqa_catalog
from juice.training.config import TrainConfig
from juice.utils.mosaic import SINGLE_CAMERA, SINGLE_TOP, camera_contract
from scripts.launch.cluster_profiles import STORAGE, bucket_root
from scripts.train.freeze_recipe import freeze_image_text, freeze_source, freeze_trajectory_windows, pick_windows
from scripts.train.index_artifacts import (
    INDEX_RECEIPT, SPLITS, alias_counts, atomic_create, check_record, deduplicate, file_record, freeze_index,
    index_reference, inside, load_bound, load_bytes, publication_inputs, version_stamp, write_json,
)


BUCKET = Path(STORAGE["recipe_root"])
LOCK = "recipe.lock.yaml"
LOCK_SCHEMA = 2
PRETRAIN_POLICY = Path(__file__).resolve().parents[2] / "data/trajectory/sources/pretrain_policy.yaml"


def yaml_file(path, document):
    atomic_create(path, yaml.safe_dump(document, sort_keys=False).encode())


def source_file(value, base):
    path = Path(value)
    if path.parts[:1] == ("run_recipe",):
        path = Path(*path.parts[1:])
    return (base / path).resolve(strict=True)


def freeze_image_text_catalog(source, target):
    payload = source.read_bytes()
    document = json.loads(payload)
    extension = document.get("extensions")
    if extension is None:
        atomic_create(target, payload)
        return {}
    reference = extension["registry"]
    root = vqa_catalog.REPO_ROOT.resolve()
    path = vqa_catalog.extension_registry(source, reference)
    registry = path.resolve(strict=True)
    if registry.is_relative_to(root):
        reference = vqa_catalog.REPO_SCHEME + registry.relative_to(root).as_posix()
    else:
        bucket_root(path, STORAGE)
        if path != registry:
            raise ValueError(f"{source}: Bucket registry must be a canonical immutable file: {path}")
        reference = str(registry)
    extension["registry"] = reference
    write_json(target, document)
    return {reference: file_record(registry)}


def freeze_image_text_inputs(cfg, target):
    registries = freeze_image_text_catalog(Path(cfg.dataset_info_path), target)
    image_text = freeze_image_text(replace(cfg, dataset_info_path=str(target)))
    if cfg.image_text_dedup_index:
        image_text["dedup"] = {cfg.image_text_dedup_index: version_stamp(cfg.image_text_dedup_index)}
    return registries, image_text


def recipe_inputs(path, *, publications=None):
    cfg = TrainConfig.from_yaml(path)
    tasks_path = source_file(cfg.trajectory_config, path.parent)
    tasks = yaml.safe_load(tasks_path.read_text())
    if not cfg.validation_every or {"max_episodes", "max_episodes_per_source"} & tasks.keys():
        raise ValueError("compiled publications require full train and published val splits")
    collection_path = source_file(tasks["episode_config"], tasks_path.parent)
    collection, sources, _ = collection_sources(collection_path, tasks.get("episode_sources"), publications=publications)
    if collection.get("merged_catalog") or not isinstance(collection.get("source_bundles"), dict):
        raise ValueError("expected an unmerged collection of explicit source bundles")
    cfg = replace(cfg, trajectory_config=str(tasks_path),
                  dataset_info_path=str(source_file(cfg.dataset_info_path, path.parent)))
    return cfg, tasks, collection, collection_path, sources


def pretrain_sources(tasks, collection, collection_path, sources, policy_path=PRETRAIN_POLICY, *, publications=None):
    policy = yaml.safe_load(policy_path.read_text())
    prefix, clean = policy["replace_prefix"], policy.get("source")
    removed = {source["name"] for source in sources
               if source["name"] == prefix or source["name"].startswith(f"{prefix}_")}
    inventory = json.loads(source_file(collection["inventory"], collection_path.parent).read_text())
    if not removed:
        return tasks, collection, sources, inventory, removed
    sources = [source for source in sources if source["name"] not in removed]
    bundles = {name: path for name, path in collection["source_bundles"].items() if name not in removed}
    if clean is not None and clean not in {source["name"] for source in sources}:
        bundle = Path(policy["source_yaml"])
        clean_source = load_source_config(bundle, publications=publications)
        if clean_source["name"] != clean:
            raise ValueError("the pretrained RoboTwin2 replacement does not match its published source")
        sources.append(clean_source)
        bundles[clean] = str(bundle)
        addition = json.loads(source_file(policy["inventory"], policy_path.parent).read_text())
        inventory["sources"][clean] = addition["sources"][clean]
    names = [source["name"] for source in sources]
    return ({**tasks, "episode_sources": names}, {**collection, "sources": names, "source_bundles": bundles},
            sources, inventory, removed)


def validate_camera_layout(cfg, tasks, sources):
    layout, _ = camera_contract(tasks.get("camera_layout", SINGLE_TOP), tasks["cameras"])
    if cfg.camera_layout != layout:
        raise ValueError(f"training and trajectory camera layouts must agree: {cfg.camera_layout} != {layout}")
    if layout == SINGLE_TOP:
        for source in sources:
            if (source.get("camera_layout") != SINGLE_TOP or source.get("primary_camera") != SINGLE_CAMERA[0]
                    or tuple(source.get("cameras", ())) != SINGLE_CAMERA):
                raise ValueError(f"{source['name']}: single_top recipe requires a single top-camera publication")


def window_contract(cfg, tasks):
    tokenizer = Path(os.environ["JUICE_T5_DIR"]).resolve(strict=True)
    assets = {str(path): file_record(path) for name in
              ("tokenizer.json", "tokenizer_config.json", "spiece.model", "special_tokens_map.json", "config.json")
              if (path := tokenizer / name).is_file()}
    if not assets:
        raise ValueError("JUICE_T5_DIR must contain the pinned tokenizer assets")
    return {
        "version": 1, "task_rules": tasks["tasks"], "camera_layout": tasks.get("camera_layout", "single_top"),
        "cameras": tasks["cameras"], "image_size": tasks.get("image_size", 224), "text_canvas": cfg.text_canvas,
        "tokenizer": assets,
        "validation": {field: getattr(cfg, field) for field in
                       ("action_mode", "action_dim", "state_dim", "action_horizon",
                        "action_padding_mask_mode", "action_normalization")},
    }


def require_source_receipt(root, publication, window, source):
    receipt = json.loads((root / INDEX_RECEIPT).read_text())
    if (receipt["schema"] != 1 or receipt["source"] != source
            or receipt["publication"]["version"] != publication["version"]
            or any(publication["inputs"].get(path) != record for path, record in receipt["publication"]["inputs"].items())
            or not {path for path in publication["inputs"] if Path(path).name != "rejected_episodes.json"}
            <= receipt["publication"]["inputs"].keys() or receipt["window"] != window
            or receipt["splits"].keys() != set(SPLITS)):
        raise ValueError(f"{root}: source task-index receipt is stale")
    return receipt["splits"]


def compile_recipe(recipe, output, train_root=None, val_root=None, *, source_indexes=None, publish_to=None,
                   expected_train=None, adopt_legacy=False, workers=4):
    publications = {}
    cfg, tasks, collection, collection_path, sources = recipe_inputs(recipe, publications=publications)
    if not cfg.mixed_streaming_image_text or not cfg.validation_trajectory_episodes:
        raise ValueError("compiled mixed recipes require streaming image-text and published trajectory validation")
    tasks, collection, sources, inventory, removed = pretrain_sources(
        tasks, collection, collection_path, sources, publications=publications)
    validate_camera_layout(cfg, tasks, sources)
    if source_indexes is not None:
        source_indexes = {name: path for name, path in source_indexes.items() if name not in removed}
    if source_indexes is not None and set(source_indexes) != {source["name"] for source in sources}:
        raise ValueError("the per-source index map must match every enabled trajectory source")
    window = window_contract(cfg, tasks)
    rules = [TaskRule(**rule) for rule in tasks["tasks"]]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        artifacts = list(pool.map(
            lambda source: publication_inputs(source, publications.get(source.get("publication_root"))), sources))
    verified_sources = {source["name"]: freeze_source(source, *snapshot)
                        for source, (_, _, snapshot) in zip(sources, artifacts, strict=True)}
    originals = {source["name"]: splits for source, (_, splits, _) in zip(sources, artifacts, strict=True)}
    physical_packs = {}

    def physical_pack(name, pack):
        key = name, pack
        if key not in physical_packs:
            record = verified_sources[name]["packs"].get(pack, {})
            targets = record.get("component_targets", {})
            physical_packs[key] = targets.get("index", {}).get("data_mdb") or str(
                Path(record.get("resolved_path", pack)).resolve() / "index/data.mdb")
        return physical_packs[key]

    selections, aliases = deduplicate(originals, physical_pack)
    train_total = sum(len(splits["train"]) for splits in selections.values())
    if expected_train is not None and train_total != expected_train:
        raise ValueError(f"expected {expected_train} unique train episodes, found {train_total}")
    output.mkdir(parents=True, exist_ok=False)
    final = publish_to or output
    inputs = output / "recipe"
    inputs.mkdir()
    collection["source_bundles"] = {
        source["name"]: str(source_file(collection["source_bundles"][source["name"]], collection_path.parent))
        for source in sources
    }
    write_json(inputs / "inventory.json", inventory)
    registry_files, image_text = freeze_image_text_inputs(cfg, inputs / "vqa.json")
    yaml_file(inputs / "episodes.yaml", {**collection, "inventory": "inventory.json"})
    yaml_file(inputs / "tasks.yaml", {**tasks, "episode_config": "episodes.yaml"})
    weights = {name: math.sqrt(len(splits["train"])) for name, splits in selections.items()}
    total_weight = math.fsum(weights.values())
    cfg = replace(cfg, trajectory_config=str(final / "recipe/tasks.yaml"),
                  dataset_info_path=str(final / "recipe/vqa.json"),
                  trajectory_task_cache_dir=str(final / "train"),
                  trajectory_val_task_cache_dir=str(final / "val"),
                  trajectory_source_weights={name: weight / total_weight for name, weight in weights.items()})
    yaml_file(inputs / "train.yaml", cfg.to_dict())

    def freeze(item):
        source, (publication, original, _) = item
        name = source["name"]
        bound = {}
        if not adopt_legacy:
            source_root = Path(source_indexes[name]).resolve(strict=True)
            bound = require_source_receipt(source_root, publication, window, name)
        records, candidates, paths = {}, {}, {}
        for split, root in (("train", train_root), ("val", val_root)):
            path = root / name / "tasks.sqlite" if adopt_legacy else source_root / split / "tasks.sqlite"
            target = output / split / name / "tasks.sqlite"
            selection = selections[name][split]
            expected = bound[split]["index"] if bound else None
            records[split], blocks, resolved = freeze_index(
                path, target, original[split], selection, rules, expected=expected,
                reuse=bool(publish_to and expected and source_root.parent == BUCKET))
            paths[f"{split}/{name}/tasks.sqlite"] = resolved
            candidates[split] = pick_windows(split, selection, blocks, rules, cfg)
        receipt_path = output / "receipts" / name / INDEX_RECEIPT
        receipt_path.parent.mkdir(parents=True, exist_ok=False)
        write_json(receipt_path, {"schema": 2, "source": name, "splits": records})
        print(json.dumps({"event": "recipe_index_frozen", "source": name,
                          "train": records["train"]["episodes"], "val": records["val"]["episodes"]}), flush=True)
        return name, file_record(receipt_path), candidates, paths

    with ThreadPoolExecutor(max_workers=workers) as pool:
        frozen = list(pool.map(freeze, zip(sources, artifacts, strict=True)))
    receipts = {name: record for name, record, _, _ in frozen}
    contracts, validation, smoke = freeze_trajectory_windows(
        verified_sources, {name: selected for name, _, selected, _ in frozen}, cfg)
    source_publications = {source["name"]: artifact[0] for source, artifact in zip(sources, artifacts, strict=True)}
    publication_stamps = {path: version_stamp(path) for publication in source_publications.values()
                          for path in publication["inputs"]}
    write_json(inputs / "runtime.json", {"tasks": tasks, "sources": verified_sources, "source_order": list(verified_sources),
                                         "normalization": contracts, "image_text": image_text,
                                         "validation": validation, "smoke": smoke,
                                         "publication_stamps": publication_stamps,
                                         "publications": source_publications, "window": window})
    ownership = output / "overlap_ownership.jsonl"
    with ownership.open("x", encoding="utf-8") as stream:
        for row in aliases:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"trajectory_sources": len(sources), "image_text_sources": len(cfg.train_datasets),
               "train_episodes": train_total, "val_episodes": sum(len(splits["val"]) for splits in selections.values()),
               "duplicates": alias_counts(aliases)}
    indexes = {relative: path for _, _, _, paths in frozen for relative, path in paths.items()}
    lock = {
        "schema": LOCK_SCHEMA, "root": str(final), "config": "recipe/train.yaml", "summary": summary,
        "files": {str(path.relative_to(output)): file_record(path) for path in [*inputs.iterdir(), ownership]},
        "receipts": receipts,
        "index_stamps": {relative: version_stamp(path) for relative, path in indexes.items()},
    }
    if references := {relative: str(path) for relative, path in indexes.items() if path != output / relative}:
        lock["index_paths"] = references
    if registry_files:
        lock["registry_files"] = registry_files
    yaml_file(output / LOCK, lock)
    print(json.dumps({"event": "recipe_compiled", **summary}), flush=True)
    return output / LOCK


def refresh_image_text(recipe, locked, output, destination):
    """Freeze a new image-text selection without reading or copying trajectory SQLite shards."""
    root = locked.parent
    lock = yaml.safe_load(load_bytes(locked))
    if (locked.name != LOCK or root.parent != BUCKET or lock["root"] != str(root)
            or lock["schema"] != LOCK_SCHEMA or destination.parent != BUCKET):
        raise ValueError("image-text refresh requires an existing published recipe and a new Bucket version")
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    source_cfg = TrainConfig.from_yaml(recipe)
    config = lock["config"]
    cfg = TrainConfig.from_document(yaml.safe_load(load_bound(inside(root, config), lock["files"][config])),
                                    root / config)
    if source_cfg.text_canvas != cfg.text_canvas:
        raise ValueError("image-text refresh cannot change the shared text_canvas")
    if ({name for name, weight in source_cfg.vla_tasks.items() if weight > 0}
            != {name for name, weight in cfg.vla_tasks.items() if weight > 0}):
        raise ValueError("image-text refresh cannot change active tasks in the frozen training and validation indexes")
    fields = ("run_name", "train_datasets", "train_dataset_samples", "vqa_source_weights", "validation_vqa_samples",
              "image_text_dedup_index", "vla_tasks", "eef8_diagnostics", "trajectory_checkpoint_every")
    cfg = replace(cfg, **{key: getattr(source_cfg, key) for key in fields},
                  dataset_info_path=str(source_file(source_cfg.dataset_info_path, recipe.parent)),
                  trajectory_config=str(destination / "recipe/tasks.yaml"),
                  trajectory_task_cache_dir=str(destination / "train"),
                  trajectory_val_task_cache_dir=str(destination / "val"))
    runtime_path, catalog = "recipe/runtime.json", "recipe/vqa.json"
    runtime = json.loads(load_bound(inside(root, runtime_path), lock["files"][runtime_path]))
    output.mkdir(parents=True, exist_ok=False)
    (output / "recipe").mkdir()
    registries, runtime["image_text"] = freeze_image_text_inputs(cfg, output / catalog)
    yaml_file(output / config, replace(cfg, dataset_info_path=str(destination / catalog)).to_dict())
    write_json(output / runtime_path, runtime)
    files = lock["files"]
    for relative in files:
        target = inside(output, relative)
        if relative in (config, runtime_path, catalog):
            files[relative] = file_record(target)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(inside(root, relative), target)
    for name in lock["receipts"]:
        relative = f"receipts/{name}/{INDEX_RECEIPT}"
        target = inside(output, relative)
        target.parent.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(inside(root, relative), target)
    previous_paths = lock.get("index_paths", {})
    lock["index_paths"] = {relative: previous_paths.get(relative, str(root / relative))
                           for relative in lock["index_stamps"]}
    lock.pop("repo_files", None)
    lock["registry_files"] = registries
    lock["root"] = str(destination)
    lock["summary"]["image_text_sources"] = len(cfg.train_datasets)
    yaml_file(output / LOCK, lock)
    return output / LOCK


def publish_artifacts(output, destination, files, marker):
    if destination.parent != BUCKET or BUCKET.resolve() != BUCKET:
        raise ValueError(f"publish only to a new version under {BUCKET}")
    marker_data = load_bytes(output / marker)
    if marker in files:
        raise ValueError(f"completion marker cannot be copied as an ordinary artifact: {marker}")
    for relative in files:
        inside(output, relative)
        inside(destination, relative)
    BUCKET.mkdir(parents=True, exist_ok=True)
    destination.mkdir(exist_ok=False)
    index_stamps = {}
    for relative, expected in files.items():
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream, (output / relative).open("rb") as source:
            shutil.copyfileobj(source, stream, length=4 * 1024 * 1024)
        check_record(target, expected)
        if relative.endswith(".sqlite"):
            index_stamps[relative] = version_stamp(target)
            print(json.dumps({"event": "bucket_index_readback", "path": str(target),
                              "bytes": expected["size"]}), flush=True)
    if marker == LOCK:
        lock = yaml.safe_load(marker_data)
        references = lock.get("index_paths", {})
        if lock["index_stamps"].keys() != index_stamps.keys() | references.keys():
            raise ValueError("published indexes differ from the frozen recipe")
        yaml_file(destination / marker, {**lock, "index_stamps": {**lock["index_stamps"], **index_stamps}})
    else:
        atomic_create(destination / marker, marker_data)


def publish_recipe(output, destination):
    lock = yaml.safe_load((output / LOCK).read_text())
    if lock["root"] != str(destination):
        raise ValueError("compiled recipe does not target this immutable version")
    files = dict(lock["files"])
    references = lock.get("index_paths", {})
    for name, record in lock["receipts"].items():
        receipt = Path("receipts") / name / INDEX_RECEIPT
        files[str(receipt)] = record
        data = json.loads(load_bound(inside(output, receipt), record))
        for split in SPLITS:
            relative = f"{split}/{name}/tasks.sqlite"
            expected = data["splits"][split]["index"]
            if relative in references:
                path = index_reference(BUCKET, references[relative])
                check_record(path, expected, full=False)
                if version_stamp(path) != lock["index_stamps"][relative]:
                    raise ValueError(f"stale referenced index: {path}")
            else:
                files[relative] = expected
    publish_artifacts(output, destination, files, LOCK)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-indexes", type=Path, help="YAML mapping of sources to immutable shard directories")
    parser.add_argument("--train-indexes", type=Path, help="legacy train cache root")
    parser.add_argument("--val-indexes", type=Path, help="legacy val cache root")
    parser.add_argument("--publish-to", type=Path)
    parser.add_argument("--refresh-image-text-from", type=Path, help="reuse a published lock's trajectory data")
    parser.add_argument("--expected-train", type=int)
    parser.add_argument("--adopt-legacy-cache", action="store_true",
                        help="migrate known existing caches with matching ordered episodes and task rules")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 17))
    args = parser.parse_args(argv)
    output = args.output.absolute()
    if output.resolve().is_relative_to(Path(STORAGE["bucket_mount"])):
        parser.error("--output must be local staging")
    if args.publish_to and os.path.lexists(args.publish_to):
        parser.error("Bucket version already exists; refusing to overwrite")
    if args.refresh_image_text_from:
        if not args.publish_to or any((args.source_indexes, args.train_indexes, args.val_indexes,
                                      args.adopt_legacy_cache, args.expected_train is not None)):
            parser.error("image-text refresh requires --publish-to and does not take trajectory index options")
        refresh_image_text(args.recipe.resolve(), args.refresh_image_text_from.resolve(strict=True),
                           output, args.publish_to)
        publish_recipe(output, args.publish_to)
        return
    if args.adopt_legacy_cache:
        if not (args.train_indexes and args.val_indexes) or args.source_indexes:
            parser.error("legacy migration requires train and val cache roots, without a source-index map")
    elif not args.source_indexes or args.train_indexes or args.val_indexes:
        parser.error("compilation requires --source-indexes unless explicitly migrating a legacy cache")
    sources = yaml.safe_load(args.source_indexes.read_text()) if args.source_indexes else None
    if args.source_indexes and (not isinstance(sources, dict) or not sources
            or any(not isinstance(value, str) or not Path(value).is_absolute() for value in sources.values())):
        parser.error("the source-index map must contain absolute paths")
    compile_recipe(args.recipe.resolve(), output, args.train_indexes, args.val_indexes,
                   source_indexes=sources, publish_to=args.publish_to, expected_train=args.expected_train,
                   adopt_legacy=args.adopt_legacy_cache, workers=args.workers)
    if args.publish_to:
        publish_recipe(output, args.publish_to)


if __name__ == "__main__":
    main()
