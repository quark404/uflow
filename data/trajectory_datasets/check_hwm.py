"""Bounded real-source checks: native episodes, primary images and regenerated tasks."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import random

from juice.data.trajectories.catalog import discover_packs
from juice.data.trajectories.collection import collection_sources, write_report
from juice.data.trajectories.dataset import TaskRule, TrajectoryTaskDataset
from juice.data.trajectories.schema import make_adapter


def check(config_path, output, audit_report=None, samples_per_source=1, selected_sources=None):
    if type(samples_per_source) is not int or samples_per_source < 1:
        raise ValueError("samples_per_source must be positive")
    _, sources, inventory_hash = collection_sources(config_path)
    evidence = json.loads(Path(audit_report).read_text())["sources"] if audit_report else None
    if selected_sources:
        if set(selected_sources) - {source["name"] for source in sources}:
            raise ValueError("unknown check sources")
        sources = [source for source in sources if source["name"] in selected_sources]
    report = {"checked_at": datetime.now().astimezone().isoformat(), "inventory_sha256": inventory_hash,
              "scope": "bounded_native_episode_primary_image_and_task_loading_not_full_training_validation",
              "normalization": "deferred", "training_run": False, "sources": {}}
    for source in sources:
        name = source["name"]
        result = {"family": source["options"]["family"], "episodes": [], "errors": []}
        adapter = make_adapter(source["adapter"], source)
        try:
            references = []
            if evidence is not None:
                candidates = evidence[name]["episodes"][:samples_per_source]
                for candidate in candidates:
                    selection = {**source, "split": "train", "paths": [candidate["pack"]],
                                 "max_episodes": 1, "episode_ids": [candidate["uuid"]]}
                    references.extend(adapter.discover(selection))
            else:
                candidates = [path for split, path in discover_packs(source) if split == "train"]
                random.Random(20261028).shuffle(candidates)
                for path in candidates[:max(9, samples_per_source)]:
                    selection = {**source, "split": "train", "paths": [str(path)], "max_episodes": samples_per_source}
                    try:
                        references.extend(adapter.discover(selection))
                    except ValueError as error:
                        if "absent, filtered or invalid" not in str(error):
                            raise
                    if len(references) >= samples_per_source:
                        break
                references = references[:samples_per_source]
            if len(references) != samples_per_source:
                raise ValueError("could not obtain the requested bounded sample count")
            for reference in references:
                try:
                    episode = adapter.read_episode(reference)
                    decoded = []
                    for step in sorted({0, reference.length // 2, reference.length - 1}):
                        with adapter.read_image(reference, step, "top") as image:
                            decoded.append({"step": step, "size": list(image.size)})
                    adapter.close()
                    rules = [TaskRule(name=task, horizon=min(4, reference.length - 1))
                             for task in ("action_policy", "goal_prediction", "world_model", "joint_va")]
                    tasks = TrajectoryTaskDataset([episode], {name: source}, rules, ["top"], image_size=32)
                    try:
                        decoded_tasks = []
                        for block, (_, rule_number, _) in enumerate(tasks.blocks):
                            item = tasks[tasks.ends[block - 1] if block else 0]
                            decoded_tasks.append(item["task"])
                        task_counts = dict(tasks.counts)
                    finally:
                        tasks.close()
                    result["episodes"].append({"uuid": reference.uuid, "pack": reference.path, "length": reference.length,
                                               "action_shape": list(episode.action_targets.shape),
                                               "valid_action_elements": int(episode.action_valid.sum()),
                                               "fields": list(episode.action_fields), "semantics": episode.action_semantics,
                                               "metadata": episode.metadata, "decoded_primary_images": decoded,
                                               "tasks": task_counts, "decoded_tasks": decoded_tasks})
                except Exception as error:
                    result["errors"].append({"uuid": reference.uuid, "error": str(error)})
                    adapter.close()
        except Exception as error:
            result["errors"].append({"error": str(error)})
        finally:
            adapter.close()
        result["status"] = "passed" if not result["errors"] and len(result["episodes"]) == samples_per_source else "failed"
        report["sources"][name] = result
        write_report(output, report)
        print(json.dumps({"source": name, "status": result["status"], "episodes": len(result["episodes"]),
                          "errors": result["errors"]}, ensure_ascii=False), flush=True)
    report["summary"] = {"source_configs": len(sources), "passed": sum(result["status"] == "passed" for result in report["sources"].values()),
                         "sampled_episodes": sum(len(result["episodes"]) for result in report["sources"].values())}
    write_report(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="data/trajectory_datasets/hwm.yaml")
    parser.add_argument("--output", default="outputs/data-check/hwm-native-load.json")
    parser.add_argument("--audit-report", help="Reuse recorded random train UUIDs from the read-only action audit")
    parser.add_argument("--samples-per-source", type=int, default=1)
    parser.add_argument("--sources", nargs="+")
    args = parser.parse_args()
    report = check(args.config, args.output, args.audit_report, args.samples_per_source, args.sources)
    if report["summary"]["passed"] != report["summary"]["source_configs"]:
        raise SystemExit("Some source checks failed; inspect the report before using these sources.")


if __name__ == "__main__":
    main()
