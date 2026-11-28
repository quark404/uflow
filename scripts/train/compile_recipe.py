"""Compile published EEF8 indexes and a training recipe without opening episode media."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import shutil

import yaml

from juice.dataloader.trajectory.collection import collection_sources
from juice.dataloader.trajectory.tasks import TaskRule
from juice.dataloader.vqa.catalog import REPO_DATASET_REGISTRY, REPO_REGISTRY_REFERENCE, repo_registry_input
from juice.training.config import TrainConfig
from scripts.train.index_artifacts import (
    INDEX_RECEIPT, SPLITS, alias_counts, check_record, deduplicate, file_record, freeze_index, inside,
    publication_inputs, split_record, write_json,
)


BUCKET = Path("/horizon-bucket/robot_lab/users/yaoting.huang-labs/trajectory-task-indexes")
LOCK = "recipe.lock.yaml"


def yaml_file(path, document):
    with Path(path).open("x", encoding="utf-8") as stream:
        yaml.safe_dump(document, stream, sort_keys=False)


def source_file(value, base):
    path = Path(value)
    if path.parts[:1] == ("run_recipe",):
        path = Path(*path.parts[1:])
    return (base / path).resolve(strict=True)


def freeze_image_text_catalog(source, target):
    document = json.loads(source.read_text())
    registry = repo_registry_input(source, document)
    if registry is None:
        shutil.copyfile(source, target)
        return {}
    document["extensions"]["registry"] = REPO_REGISTRY_REFERENCE
    write_json(target, document)
    return {REPO_DATASET_REGISTRY.as_posix(): file_record(registry)}


def recipe_inputs(path):
    cfg = TrainConfig.from_yaml(path)
    tasks_path = source_file(cfg.trajectory_config, path.parent)
    tasks = yaml.safe_load(tasks_path.read_text())
    if not cfg.validation_every or {"max_episodes", "max_episodes_per_source"} & tasks.keys():
        raise ValueError("compiled publications require full train and published val splits")
    collection_path = source_file(tasks["episode_config"], tasks_path.parent)
    collection, sources, _ = collection_sources(collection_path, tasks.get("episode_sources"))
    if collection.get("merged_catalog") or not isinstance(collection.get("source_bundles"), dict):
        raise ValueError("expected an unmerged collection of explicit source bundles")
    cfg = replace(cfg, trajectory_config=str(tasks_path),
                  dataset_info_path=str(source_file(cfg.dataset_info_path, path.parent)))
    return cfg, tasks, collection, collection_path, sources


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
            or receipt["publication"] != publication or receipt["window"] != window):
        raise ValueError(f"{root}: source task-index receipt is stale")
    for split in SPLITS:
        check_record(root / split / "tasks.sqlite", receipt["splits"][split]["index"])


def compile_recipe(recipe, output, train_root=None, val_root=None, *, source_indexes=None, publish_to=None,
                   expected_train=None, adopt_legacy=False, workers=4):
    cfg, tasks, collection, collection_path, sources = recipe_inputs(recipe)
    if source_indexes is not None and set(source_indexes) != {source["name"] for source in sources}:
        raise ValueError("the per-source index map must match every enabled trajectory source")
    window = window_contract(cfg, tasks)
    rules = [TaskRule(**rule) for rule in tasks["tasks"]]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        artifacts = list(pool.map(publication_inputs, sources))
    originals = {source["name"]: splits for source, (_, splits) in zip(sources, artifacts, strict=True)}
    selections, aliases = deduplicate(originals)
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
    shutil.copyfile(source_file(collection["inventory"], collection_path.parent), inputs / "inventory.json")
    repo_files = freeze_image_text_catalog(Path(cfg.dataset_info_path), inputs / "vqa.json")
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
        source, (publication, original) = item
        name = source["name"]
        if not adopt_legacy:
            source_root = Path(source_indexes[name]).resolve(strict=True)
            require_source_receipt(source_root, publication, window, name)
        records = {}
        for split, root in (("train", train_root), ("val", val_root)):
            path = root / name / "tasks.sqlite" if adopt_legacy else source_root / split / "tasks.sqlite"
            target = output / split / name / "tasks.sqlite"
            selection = selections[name][split]
            identity = freeze_index(path, target, original[split], selection, rules)
            records[split] = split_record(target, selection, identity)
        receipt_path = output / "receipts" / name / INDEX_RECEIPT
        receipt_path.parent.mkdir(parents=True, exist_ok=False)
        write_json(receipt_path, {"schema": 1, "source": name, "publication": publication, "window": window,
                                  "adopted_legacy_cache": adopt_legacy, "splits": records})
        print(json.dumps({"event": "recipe_index_frozen", "source": name,
                          "train": records["train"]["episodes"], "val": records["val"]["episodes"]}), flush=True)
        return name, file_record(receipt_path)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        receipts = dict(pool.map(freeze, zip(sources, artifacts, strict=True)))
    ownership = output / "overlap_ownership.jsonl"
    with ownership.open("x", encoding="utf-8") as stream:
        for row in aliases:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"trajectory_sources": len(sources), "image_text_sources": len(cfg.train_datasets),
               "train_episodes": train_total, "val_episodes": sum(len(splits["val"]) for splits in selections.values()),
               "duplicates": alias_counts(aliases)}
    lock = {
        "schema": 1, "root": str(final), "config": "recipe/train.yaml", "summary": summary,
        "files": {str(path.relative_to(output)): file_record(path) for path in [*inputs.iterdir(), ownership]},
        "receipts": receipts,
    }
    if repo_files:
        lock["repo_files"] = repo_files
    yaml_file(output / LOCK, lock)
    print(json.dumps({"event": "recipe_compiled", **summary}), flush=True)
    return output / LOCK


def publish_artifacts(output, destination, files, marker):
    if destination.parent != BUCKET or BUCKET.resolve() != BUCKET:
        raise ValueError(f"publish only to a new version under {BUCKET}")
    files = {**files, marker: file_record(output / marker)}
    for relative in files:
        inside(output, relative)
        inside(destination, relative)
    BUCKET.mkdir(parents=True, exist_ok=True)
    destination.mkdir(exist_ok=False)
    for relative, expected in files.items():
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream, (output / relative).open("rb") as source:
            shutil.copyfileobj(source, stream, length=4 * 1024 * 1024)
        check_record(target, expected)
        if relative.endswith(".sqlite"):
            print(json.dumps({"event": "bucket_index_readback", "path": str(target),
                              "bytes": expected["size"]}), flush=True)


def publish_recipe(output, destination):
    lock = yaml.safe_load((output / LOCK).read_text())
    if lock["root"] != str(destination):
        raise ValueError("compiled recipe does not target this immutable version")
    files = dict(lock["files"])
    for name, record in lock["receipts"].items():
        receipt = Path("receipts") / name / INDEX_RECEIPT
        files[str(receipt)] = record
        data = json.loads(inside(output, receipt).read_text())
        for split in SPLITS:
            files[f"{split}/{name}/tasks.sqlite"] = data["splits"][split]["index"]
    publish_artifacts(output, destination, files, LOCK)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-indexes", type=Path, help="YAML mapping of sources to immutable shard directories")
    parser.add_argument("--train-indexes", type=Path, help="legacy train cache root")
    parser.add_argument("--val-indexes", type=Path, help="legacy val cache root")
    parser.add_argument("--publish-to", type=Path)
    parser.add_argument("--expected-train", type=int)
    parser.add_argument("--adopt-legacy-cache", action="store_true",
                        help="migrate known existing caches with matching ordered episodes and task rules")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 17))
    args = parser.parse_args(argv)
    output = args.output.absolute()
    if output.resolve().is_relative_to("/horizon-bucket"):
        parser.error("--output must be local staging")
    if args.publish_to and os.path.lexists(args.publish_to):
        parser.error("Bucket version already exists; refusing to overwrite")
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
