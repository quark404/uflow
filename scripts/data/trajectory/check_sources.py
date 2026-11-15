"""Read-only CPU acceptance of source-native episodes, representations and tasks."""

import argparse
from datetime import datetime, timezone
import time
from pathlib import Path

import numpy as np
import torch

from juice.dataloader.trajectory.catalog import CatalogEpisodes
from juice.dataloader.trajectory.collection import collection_sources
from juice.dataloader.trajectory.common.normalization import denormalize_action, normalize_action
from juice.dataloader.trajectory.common.schema import EpisodeWindow, make_adapter
from juice.dataloader.trajectory.sources import SOURCE_MODULES, action_sources, get_source
from juice.dataloader.trajectory.tasks import TaskRule, TrajectoryTaskDataset
from scripts.data.reports import report_path, write_report


def check_representation(profile, source, reference, representation):
    configured = profile.represent(
        {**source, "normalization": profile.native_normalization()},
        action=representation, state=representation, calibration_provenance="source_base_cpu_audit_not_physical_calibration")
    adapter = make_adapter(configured["adapter"], configured)
    dataset = None
    try:
        episode = adapter.read_episode(reference)
        anchor = min(2, reference.length - 2)
        state, state_valid = adapter.read_state(reference, anchor)
        np.testing.assert_array_equal(state, episode.observations["robot/state"][anchor])
        np.testing.assert_array_equal(state_valid, episode.observations["robot/state_valid"][anchor])
        steps = (anchor + 1, reference.length - 1, -1)
        expected = EpisodeWindow.from_episode(episode, steps)
        window = adapter.read_window(reference, steps, anchor=anchor)
        np.testing.assert_array_equal(window.action_targets, expected.action_targets)
        np.testing.assert_array_equal(window.action_valid, expected.action_valid)
        errors = {}
        for label, raw, mask, policy in (
            ("action", episode.action_targets, episode.action_valid, configured["normalization"]),
            ("state", episode.observations["robot/state"], episode.observations["robot/state_valid"],
             configured["state_normalization"]),
        ):
            raw, mask = torch.from_numpy(raw.copy()), torch.from_numpy(mask.copy())
            if not mask.any():
                raise ValueError(f"{label}: no valid channels")
            normalized = normalize_action(raw, mask, policy)
            restored = denormalize_action(normalized, policy)
            torch.testing.assert_close(restored[mask], raw[mask], atol=2e-5, rtol=2e-6)
            errors[label] = float((restored[mask] - raw[mask]).abs().max())
        tasks = ("action_policy", "goal_prediction", "world_model", "joint_va", "world_model_no_language")
        rules = [TaskRule(name=name, horizon=min(2, reference.length - 1)) for name in tasks]
        dataset = TrajectoryTaskDataset([episode], {profile.name: configured}, rules, ["top"], image_size=32)
        loaded = []
        for block in range(len(dataset.blocks)):
            item = dataset[dataset.ends[block - 1] if block else 0]
            loaded.append(item["task"])
            for value in (*item["condition"].values(), *item["target"].values()):
                if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
                    raise ValueError("nonfinite task tensor")
        if set(loaded) != set(tasks):
            raise ValueError("not all requested tasks have a valid window")
        return {"status": "passed", "action_width": len(episode.action_fields), "state_width": len(state),
                "normalization": configured["normalization"], "inverse_max_error": errors,
                "anchor_state_and_window_equal": True, "tasks": loaded}
    finally:
        if dataset is not None:
            dataset.close()
        adapter.close()


def check_source(source, samples):
    profile = get_source(source["name"])
    result = {"module": SOURCE_MODULES[profile.name], "representations": list(profile.representations),
              "episodes": [], "normalization": "pending", "errors": []}
    episodes = CatalogEpisodes(source, max_episodes=samples)
    try:
        try:
            profile.native_normalization()
            result["normalization"] = "fixed_hwm_affine_available_eef_statistics_still_source_specific"
        except ValueError as error:
            result["normalization_todo"] = str(error)
        for index in range(len(episodes)):
            reference, _ = episodes.descriptor(index)
            if not Path(reference.path).is_relative_to("/horizon-bucket"):
                raise ValueError("acceptance must read original bucket media")
            native = episodes[index]
            with episodes.read_image(index, 0) as image:
                image.load()
                size = list(image.size)
            entry = {"uuid": reference.uuid, "pack": reference.path, "length": reference.length,
                     "native_width": len(native.action_fields), "native_semantics": native.action_semantics,
                     "image_size": size, "views": {}}
            result["episodes"].append(entry)
            if result["normalization"] != "pending":
                for representation in profile.representations:
                    entry["views"][representation] = check_representation(profile, source, reference, representation)
        result["status"] = "native_loaded_norm_pending" if result["normalization"] == "pending" else "passed"
        return result
    finally:
        episodes.close()


def audit(config, selected_sources=None, samples=1):
    started = time.monotonic()
    _, sources, _ = collection_sources(config, selected_sources)
    eligible = set(action_sources())
    report = {"checked_at": datetime.now(timezone.utc).isoformat(), "sources": {}, "samples_per_source": samples,
              "scope": "bounded_bucket_cpu_load_tasks_state_and_normalization_not_full_media_or_gpu_training"}
    for source in sources:
        name = source["name"]
        if name not in eligible:
            continue
        print(f"checking {name}", flush=True)
        try:
            report["sources"][name] = check_source(source, samples)
        except Exception as error:
            report["sources"][name] = {"status": "failed", "errors": [f"{type(error).__name__}: {error}"]}
    failed = not report["sources"] or any(value["status"] == "failed" for value in report["sources"].values())
    report.update(status="failed" if failed else "passed", elapsed_seconds=round(time.monotonic() - started, 3))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="data/trajectory/sources/hwm.yaml")
    parser.add_argument("--sources", nargs="+")
    parser.add_argument("--samples-per-source", type=int, default=1)
    parser.add_argument("--report", type=report_path)
    args = parser.parse_args(argv)
    if args.samples_per_source < 1:
        parser.error("samples-per-source must be positive")
    if args.sources and set(args.sources) - set(action_sources()):
        parser.error("select registered robot-action sources; ego/human sources are excluded")
    report = audit(args.config, args.sources, args.samples_per_source)
    write_report(report, args.report)
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
