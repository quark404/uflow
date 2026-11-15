"""Inventory ABC WAM sidecars and validate a bounded, seeded temporal sample."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
import os
from pathlib import Path
import random
import sqlite3

from juice.dataloader.trajectory.abc130k.dataset import ABC130KAdapter
from juice.dataloader.trajectory.abc130k.annotations import align_annotation
from juice.dataloader.trajectory.catalog import load_source_config, writable_output
from juice.dataloader.trajectory.common.schema import EpisodeRef
from juice.dataloader.trajectory.common.language import require_english_text


DEFAULT_ROOT = "/horizon-bucket/robot_lab/users/tingyang.xiao/wam_annotation/abc_130k"


def audit(root, source_config, output, samples=24, seed=20261028, check_files=False):
    if samples < 1:
        raise ValueError("samples must be positive")
    root = Path(root)
    config = load_source_config(source_config)
    with sqlite3.connect(f'file:{config["catalog"]}?mode=ro', uri=True) as connection:
        connection.row_factory = sqlite3.Row
        rows = list(connection.execute("SELECT * FROM episodes WHERE status='ready'"))
    catalog = defaultdict(list)
    for row in rows:
        catalog[(row["task"], Path(row["pack"]).name, row["uuid"])].append(dict(row))
    counts, tasks, matched, unmatched = Counter(), {}, [], []
    for task in sorted(root.iterdir()):
        if not task.is_dir() or task.name in ("logs", "batch_manifests", "batch_manifests_old"):
            continue
        task_counts = Counter()
        for chunk in sorted(task.glob("chunk_*")):
            if not chunk.is_dir():
                continue
            with os.scandir(chunk) as entries:
                for entry in entries:
                    if not entry.name.startswith("episode_"):
                        continue
                    task_counts["episode_entries"] += 1
                    path = Path(entry.path) / "episode_annotation.json"
                    if check_files:
                        if not path.is_file():
                            task_counts["missing_json"] += 1
                            continue
                        task_counts["annotation_files"] += 1
                    identity = (task.name, chunk.name, task.name + "_" + entry.name)
                    candidates = catalog.get(identity, [])
                    if len(candidates) != 1:
                        task_counts["unmatched_or_ambiguous"] += 1
                        unmatched.append(str(path))
                        continue
                    row = candidates[0]
                    task_counts["catalog_matched_" + row["split"]] += 1
                    matched.append((str(path), row))
        if task_counts:
            tasks[task.name] = dict(task_counts)
            counts.update(task_counts)
        print(task.name, dict(task_counts), flush=True)
    rng = random.Random(seed)
    grouped = defaultdict(list)
    for entry in sorted(matched, key=lambda item: item[0]):
        grouped[entry[1]["task"]].append(entry)
    task_names = sorted(grouped)
    rng.shuffle(task_names)
    selected = [rng.choice(grouped[name]) for name in task_names[:samples]]
    remaining = [entry for entry in matched if entry not in selected]
    selected.extend(rng.sample(remaining, min(max(0, samples - len(selected)), len(remaining))))
    results = []
    adapter = ABC130KAdapter()
    try:
        for path, row in selected:
            reference = EpisodeRef(config["name"], row["split"], row["pack"], row["key"], row["uuid"], row["task"], row["length"])
            result = {"path": path, "uuid": reference.uuid, "split": reference.split, "length": reference.length}
            try:
                if Path(path).stat().st_size > 8 * 1024 * 1024:
                    raise ValueError("oversized annotation")
                document = json.loads(Path(path).read_bytes())
                header = adapter.read_metadata(reference)
                require_english_text(header["instruction"], "ABC audit instruction")
                timestamps = adapter.read_timestamps(reference, header["metadata"]["num_steps_per_shard"])
                segments, report = align_annotation(document, reference, timestamps, path)
                record = document["episode_records"][0]
                raw_segments = record["subtask_segments"]
                result.update(report, num_steps_raw=header["metadata"].get("num_steps_raw"),
                              instruction=header["instruction"],
                              examples=[{"start": segment.start_step, "end_exclusive": segment.end_step_exclusive,
                                         "text": segment.text, "variants": len(segment.variants)} for segment in segments[:3]],
                              qa_counts={key: sum(len(segment.get(key) or []) for segment in raw_segments)
                                         for key in ("general_qa", "grounding_qa", "spatial_qa", "temporal_qa")},
                              objects=len(record.get("object_catalog", {}).get("objects", [])),
                              scene_description_en=record.get("global_context", {}).get("scene_description_en"),
                              grounded_boxes=sum(obj.get("bbox_xyxy") is not None for segment in raw_segments
                                                 for obj in segment.get("keyframe_grounding", {}).get("objects", [])))
            except (ValueError, OSError, TypeError, KeyError, AttributeError) as error:
                result.update(status="rejected", reason=str(error))
            results.append(result)
            print("sample", reference.uuid, result["status"], result.get("reason", ""), flush=True)
    finally:
        adapter.close()
    report = {"checked_at": datetime.now().astimezone().isoformat(), "language": "en", "root": str(root), "counts": dict(counts),
              "task_count": len(tasks), "tasks": tasks, "unmatched_or_ambiguous": unmatched,
              "seed": seed, "sample_counts": dict(Counter(result["status"] for result in results)), "samples": results,
              "check_files": check_files,
              "scope": "episode-name inventory and catalog identity census; bounded JSON/timestamp audit, not human QA",
              "catalog_episode_counts": dict(Counter(row["split"] for row in rows))}
    path = writable_output(output)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--source-config", default="data/trajectory/sources/abc130k.yaml")
    parser.add_argument("--output", default="outputs/data-check/abc-wam/audit-en.json")
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument("--check-files", action="store_true", help="also stat every JSON; potentially slow on the bucket mount")
    args = parser.parse_args()
    report = audit(args.root, args.source_config, args.output, args.samples, args.seed, args.check_files)
    print(json.dumps({"counts": report["counts"], "samples": report["sample_counts"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
