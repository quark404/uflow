"""Bounded real-source checks: native episodes, primary images and regenerated tasks."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import random

import numpy as np

from juice.dataloader.trajectory.catalog import discover_packs
from juice.dataloader.trajectory.collection import collection_sources, write_report
from juice.dataloader.trajectory.tasks import TaskRule, TrajectoryTaskDataset
from juice.dataloader.trajectory.common.schema import make_adapter


def check(config_path, output, audit_report=None, samples_per_source=1, selected_sources=None,
          training_contract=False, horizon=4):
    if type(samples_per_source) is not int or samples_per_source < 1:
        raise ValueError("samples_per_source must be positive")
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be positive")
    _, sources, inventory_hash = collection_sources(config_path, selected_sources)
    evidence = json.loads(Path(audit_report).read_text())["sources"] if audit_report else None
    report = {"checked_at": datetime.now().astimezone().isoformat(), "inventory_sha256": inventory_hash,
              "scope": "bounded_native_episode_primary_image_and_task_loading_not_full_training_validation",
              "normalization": "source_contract_checked" if training_contract else "raw_native_not_checked",
              "training_run": False, "sources": {}}
    for source in sources:
        name = source["name"]
        result = {"family": source["options"]["family"], "episodes": [], "errors": []}
        layouts = {}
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
                    contract = None
                    if training_contract:
                        from juice.dataloader.trajectory.common.normalization import normalize_episode_actions
                        from juice.dataloader.trajectory.common.schema import EpisodeWindow
                        from juice.training.config import TrainConfig
                        from juice.dataloader.trajectory.loader import validate_episode

                        cfg = TrainConfig(run_name="hwm-data-check", action_dim=32, action_mode="padded",
                                          action_normalization="hwm_affine", action_horizon=horizon)
                        validate_episode(episode, cfg, {name: source}, layouts)
                        normalized = normalize_episode_actions(episode, source["normalization"])
                        steps = tuple(range(1, min(horizon + 1, reference.length)))
                        expected = EpisodeWindow.from_episode(episode, steps)
                        actual = adapter.read_window(reference, steps)
                        np.testing.assert_array_equal(actual.action_targets, expected.action_targets)
                        np.testing.assert_array_equal(actual.action_valid, expected.action_valid)
                        if (actual.action_fields, actual.action_semantics) != (episode.action_fields, episode.action_semantics):
                            raise ValueError("runtime window changed native action contract")
                        contract = {
                            "native_action_dim": len(episode.action_fields), "model_action_dim": cfg.action_dim,
                            "action_horizon": len(steps), "normalization": source["normalization"],
                            "normalized_valid_min": float(normalized[episode.action_valid].min()) if episode.action_valid.any() else None,
                            "normalized_valid_max": float(normalized[episode.action_valid].max()) if episode.action_valid.any() else None,
                            "runtime_window_matches_full_episode": True, "gpu_training_run": False,
                        }
                    decoded = []
                    for step in sorted({0, reference.length // 2, reference.length - 1}):
                        with adapter.read_image(reference, step, "top") as image:
                            decoded.append({"step": step, "size": list(image.size)})
                    adapter.close()
                    rules = [TaskRule(name=task, horizon=min(horizon, reference.length - 1))
                             for task in ("action_policy", "goal_prediction", "world_model", "joint_va")]
                    tasks = TrajectoryTaskDataset([episode], {name: source}, rules, ["top"],
                                                  image_size=224 if training_contract else 32)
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
                                               "tasks": task_counts, "decoded_tasks": decoded_tasks,
                                               "training_contract": contract})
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
    parser.add_argument("--config", default="data/trajectory/sources/hwm.yaml")
    parser.add_argument("--output", default="outputs/data-check/hwm-native-load.json")
    parser.add_argument("--audit-report", help="Reuse recorded random train UUIDs from the read-only action audit")
    parser.add_argument("--samples-per-source", type=int, default=1)
    parser.add_argument("--sources", nargs="+")
    parser.add_argument("--training-contract", action="store_true",
                        help="Check HWM affine, padded-32D compatibility and runtime action windows; no model/GPU training")
    parser.add_argument("--horizon", type=int, default=4)
    args = parser.parse_args()
    report = check(args.config, args.output, args.audit_report, args.samples_per_source, args.sources,
                   args.training_contract, args.horizon)
    if report["summary"]["passed"] != report["summary"]["source_configs"]:
        raise SystemExit("Some source checks failed; inspect the report before using these sources.")


if __name__ == "__main__":
    main()
