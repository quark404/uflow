"""Rebuild per-source indexes from existing joint scans for one selected collection."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import yaml

from juice.dataloader.trajectory.collection import CollectionEpisodes
from juice.dataloader.trajectory.task_cache import index_path, read_index
from juice.dataloader.trajectory.tasks import TaskRule
from scripts.data.trajectory.check_joints import clean_index, reuse_scan, verify_filtered_blocks


def reindex_source(episodes, original, rules, scan_work, output):
    name = episodes.config["name"]
    work = Path(output) / "work" / name
    index = Path(output) / "indexes" / name / "tasks.sqlite"
    reuse_scan(episodes, Path(scan_work) / name, work)
    result = clean_index(original, index, episodes, rules, work)
    before = read_index(original, episodes, rules, allow_empty=True)
    after = read_index(index, episodes, rules, allow_empty=True)
    with closing(sqlite3.connect(f"file:{work / 'joints.sqlite'}?mode=ro", uri=True)) as connection:
        bad = {}
        for episode, records in connection.execute(
                "SELECT position,bad_steps FROM episodes WHERE bad_steps != '[]'"):
            items = json.loads(records)
            bad[episode] = {kind: {item["step"] for item in items if item["kind"] == kind}
                            for kind in ("action", "state")}
    verify_filtered_blocks(before["blocks"], after["blocks"], rules, bad)
    result["verification"] = "all_original_and_filtered_blocks"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--task-config", required=True)
    parser.add_argument("--scan-work", required=True)
    parser.add_argument("--output-dir", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--index-root")
    group.add_argument("--index")
    parser.add_argument("--source", action="append")
    args = parser.parse_args()
    rules = [TaskRule(**rule) for rule in yaml.safe_load(Path(args.task_config).read_text())["tasks"]]
    output = Path(args.output_dir)
    if output.resolve().is_relative_to("/horizon-bucket"):
        parser.error("output must be a new local or JFS directory, not bucket")
    output.mkdir(parents=True, exist_ok=False)
    episodes = CollectionEpisodes(args.collection)
    try:
        selected = [item for item in episodes.datasets if args.source is None or item.config["name"] in args.source]
        if not selected or (args.source is not None and set(args.source) != {item.config["name"] for item in selected}):
            parser.error("selected sources must belong to the full collection")
        if args.index and len(selected) != 1:
            parser.error("--index requires exactly one selected source")
        results = []
        for source in selected:
            name = source.config["name"]
            original = Path(args.index) if args.index else index_path(Path(args.index_root) / name)
            result = reindex_source(source, original, rules, args.scan_work, output)
            results.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
        (output / "summary.json").write_text(json.dumps({
            "collection": str(Path(args.collection).resolve()),
            "task_config": str(Path(args.task_config).resolve()),
            "source_count": len(results), "sources": results,
        }, ensure_ascii=False, indent=2) + "\n")
    finally:
        episodes.close()


if __name__ == "__main__":
    main()
