"""Build train/val task-index shards after a successful logical EEF8 publication."""

import argparse
from contextlib import closing
from dataclasses import replace
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from juice.dataloader.common.preparation import DataPreparation
from juice.dataloader.trajectory.task_cache import bind_index_rows, episode_identity_sha256
from juice.dataloader.trajectory.tasks import TaskRule
from juice.model.representations import load_tokenizer
from scripts.launch.cluster_profiles import STORAGE
from scripts.train.compile_recipe import pretrain_sources, publish_artifacts, recipe_inputs, source_file, window_contract, yaml_file
from scripts.train.index_artifacts import (
    INDEX_RECEIPT, SPLITS, check_record, deduplicate, publication_inputs, split_record,
    verify_index, write_json,
)
from scripts.train.prepare_trajectory_cache import prepare_split


def build_source_index(recipe, name, root, *, workers=4):
    publications = {}
    cfg, tasks, collection, collection_path, sources = recipe_inputs(recipe, publications=publications)
    if name not in {source["name"] for source in sources}:
        tasks, collection, sources, inventory, _ = pretrain_sources(
            tasks, collection, collection_path, sources, publications=publications)
    else:
        inventory = json.loads(source_file(collection["inventory"], collection_path.parent).read_text())
    if name not in (by_name := {source["name"]: source for source in sources}):
        raise ValueError(f"{name}: source not enabled in recipe")
    source = by_name[name]
    publication, selections, _ = publication_inputs(source, publications.get(source["publication_root"]))
    deduplicate({name: selections})
    window = window_contract(cfg, tasks)
    rules = [TaskRule(**rule) for rule in tasks["tasks"]]
    target = root / name
    target.mkdir(parents=True, exist_ok=False)
    tokenizer = load_tokenizer(canvas=cfg.text_canvas)
    records = {}
    with TemporaryDirectory(prefix="index-recipe-") as directory:
        scratch = Path(directory)
        bundle = source_file(collection["source_bundles"][name], collection_path.parent)
        write_json(scratch / "inventory.json", inventory)
        yaml_file(scratch / "episodes.yaml", {**collection, "sources": [name], "inventory": "inventory.json",
                                             "source_bundles": {name: str(bundle)}})
        task_path = scratch / "tasks.yaml"
        yaml_file(task_path, {**tasks, "episode_config": "episodes.yaml",
                              "episode_sources": [name]})
        for split in SPLITS:
            dest = target / split
            prepare_split(replace(cfg, trajectory_config=str(task_path), trajectory_task_cache_dir=str(dest)),
                          tokenizer, DataPreparation(io_threads=workers), split, build=True)
            index = dest / name / "tasks.sqlite"
            final = dest / "tasks.sqlite"
            index.rename(final)
            index.parent.rmdir()
            identity = episode_identity_sha256(selections[split])
            with closing(sqlite3.connect(final)) as database, database:
                verify_index(final, database, selections[split], rules, identity)
                bind_index_rows(database, selections[split].rows)
            records[split] = split_record(final, selections[split], identity)
    for path, record in publication["inputs"].items():
        check_record(path, record)
    receipt = target / INDEX_RECEIPT
    write_json(receipt, {"schema": 1, "source": name, "publication": publication, "window": window,
                         "splits": records})
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--publish-to", type=Path, help="publish to an explicitly authorized new Bucket version")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 17))
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.is_relative_to(Path(STORAGE["bucket_mount"])):
        parser.error("--output must be local staging")
    if args.publish_to and os.path.lexists(args.publish_to):
        parser.error("Bucket version already exists; refusing to overwrite")
    receipt = build_source_index(args.recipe.resolve(), args.source, output, workers=args.workers)
    if args.publish_to:
        record = json.loads(receipt.read_text())
        publish_artifacts(receipt.parent, args.publish_to,
                          {f"{split}/tasks.sqlite": record["splits"][split]["index"] for split in SPLITS},
                          INDEX_RECEIPT)
        receipt = args.publish_to / INDEX_RECEIPT
    print(receipt)


if __name__ == "__main__":
    main()
