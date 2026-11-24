"""Read-only CPU acceptance of source-native episodes, representations and tasks."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import time
from pathlib import Path

import numpy as np
import torch

from juice.dataloader.trajectory.catalog import CatalogEpisodes, load_source_config
from juice.dataloader.trajectory.collection import collection_sources
from juice.dataloader.trajectory.common.normalization import denormalize_action, normalize_action
from juice.dataloader.trajectory.common.publication import BAD_FRAME_FIELDS, bad_frame_union
from juice.dataloader.trajectory.common.schema import EpisodeWindow, make_adapter
from juice.dataloader.trajectory.sources import SOURCE_MODULES, action_sources, get_source
from juice.dataloader.trajectory.tasks import TaskRule, TrajectoryTaskDataset
from juice.utils.mosaic import SINGLE_TOP, camera_contract
from scripts.data.reports import report_path, write_report


def check_representation(profile, source, reference, representation, image_size=224, *, use_configured=False,
                         frame_masks=None):
    configured = source if use_configured or "publication_root" in source else profile.represent(
        {**source, "normalization": profile.native_normalization()},
        action=representation, state=representation, calibration_provenance="source_base_cpu_audit_not_physical_calibration")
    adapter = make_adapter(configured["adapter"], configured)
    dataset = None
    try:
        episode = adapter.read_episode(reference)
        anchor = min(2, reference.length - 2)
        action_clean = np.ones(reference.length, dtype=bool)
        state_clean = action_clean.copy()
        all_bad = ()
        if frame_masks:
            all_bad = frame_masks.get("all_bad_frames", ())
            action_clean[list(all_bad) + list(frame_masks.get("action_bad_frames", ()))] = False
            state_clean[list(all_bad) + list(frame_masks.get("state_bad_frames", ()))] = False
            anchors = np.flatnonzero(state_clean[:-1] & action_clean[1:] & episode.action_valid[1:].any(axis=1))
            if not len(anchors):
                raise ValueError(f"{reference.uuid}: no clean state-to-action transition")
            anchor = int(anchors[0])
        channels = [("action", episode.action_targets, episode.action_valid, configured["normalization"])]
        state_width = 0
        if "state_normalization" in configured:
            states = episode.observations["robot/state"]
            state_mask = episode.observations["robot/state_valid"]
            state, state_valid = adapter.read_state(reference, anchor)
            np.testing.assert_array_equal(state, states[anchor])
            np.testing.assert_array_equal(state_valid, state_mask[anchor])
            channels.append(("state", states, state_mask, configured["state_normalization"]))
            state_width = len(state)
        steps = (anchor + 1, int(np.flatnonzero(action_clean)[-1]), -1)
        expected = EpisodeWindow.from_episode(episode, steps)
        window = adapter.read_window(reference, steps, anchor=anchor)
        np.testing.assert_array_equal(window.action_targets, expected.action_targets)
        np.testing.assert_array_equal(window.action_valid, expected.action_valid)
        errors = {}
        for label, raw, mask, policy in channels:
            clean = action_clean if label == "action" else state_clean
            raw, mask = torch.from_numpy(raw.copy()), torch.from_numpy(mask & clean[:, None])
            if not mask.any():
                raise ValueError(f"{label}: no valid channels")
            normalized = normalize_action(raw, mask, policy)
            restored = denormalize_action(normalized, policy)
            torch.testing.assert_close(restored[mask], raw[mask], atol=2e-5, rtol=2e-6)
            errors[label] = float((restored[mask] - raw[mask]).abs().max())
        tasks = ("action_policy", "goal_prediction", "world_model", "joint_va", "world_model_no_language")
        if frame_masks:
            episode.metadata.update(frame_masks)
        horizon = min(2, reference.length - 1)
        if frame_masks and not (state_clean[:-2] & action_clean[1:-1] & action_clean[2:]).any():
            horizon = 1
        rules = [TaskRule(name=name, horizon=horizon) for name in tasks]
        layout, cameras = camera_contract(configured.get("camera_layout", SINGLE_TOP))
        if not set(cameras) <= set(episode.cameras):
            raise ValueError(f"{reference.uuid}: missing required views for {layout}")
        dataset = TrajectoryTaskDataset([episode], {profile.name: configured}, rules, cameras, image_size=image_size,
                                         camera_layout=layout)
        loaded = []
        for block in range(len(dataset.blocks)):
            item = dataset[dataset.ends[block - 1] if block else 0]
            loaded.append(item["task"])
            for value in (item["condition"]["vision"], item["target"].get("future_vision")):
                if value is not None and value.shape != (1, 3, image_size, image_size):
                    raise ValueError(f"{reference.uuid}: incorrect canvas size for {layout}: {value.shape}")
            for value in (*item["condition"].values(), *item["target"].values()):
                if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
                    raise ValueError("nonfinite task tensor")
        unavailable = set(tasks) - set(loaded)
        expected_unavailable = {"goal_prediction"} if reference.length - 1 in all_bad else set()
        if unavailable != expected_unavailable:
            raise ValueError("not all requested tasks have a valid window")
        result = {"status": "passed", "action_width": len(episode.action_fields), "state_width": state_width,
                  "normalization": configured["normalization"], "inverse_max_error": errors,
                  "anchor_state_and_window_equal": True, "tasks": loaded}
        if frame_masks:
            result.update(bad_frames=len(bad_frame_union(frame_masks)), skipped_tasks=sorted(unavailable))
        if use_configured:
            result["state_normalization"] = configured["state_normalization"]
        return result
    finally:
        if dataset is not None:
            dataset.close()
        adapter.close()


def check_source(source, samples, image_size=224, *, use_configured=False):
    profile = get_source(source["name"])
    result = {"module": SOURCE_MODULES[profile.name], "representations": list(profile.representations),
              "episodes": [], "normalization": "pending", "errors": []}
    episodes = CatalogEpisodes(source, max_episodes=samples)
    source = episodes.config
    _, cameras = camera_contract(source.get("camera_layout", SINGLE_TOP))
    try:
        if use_configured and ("representations" not in source or "state_normalization" not in source):
            raise ValueError("explicit source acceptance requires declared action/state representations and normalization")
        published = "publication_root" in source
        try:
            if published:
                result["normalization"] = "published_train_only"
            elif use_configured:
                result["normalization"] = "explicit_source_config"
            else:
                profile.native_normalization()
                result["normalization"] = "fixed_hwm_affine_available_eef_statistics_still_source_specific"
        except ValueError as error:
            result["normalization_todo"] = str(error)
        for index in range(len(episodes)):
            reference, _ = episodes.descriptor(index)
            native = episodes[index]
            frame_masks = {field: native.metadata[field] for field in BAD_FRAME_FIELDS if field in native.metadata}
            image_step = next(step for step in range(reference.length) if native.frame_valid[step].any())
            with ExitStack() as stack:
                sizes = {}
                for camera in cameras:
                    image = stack.enter_context(episodes.read_image(index, image_step, camera))
                    image.load()
                    sizes[camera] = list(image.size)
            entry = {"uuid": reference.uuid, "pack": reference.path, "length": reference.length,
                     "native_width": len(native.action_fields), "native_semantics": native.action_semantics,
                     "image_size": sizes[cameras[0]], "source_image_sizes": sizes, "views": {}}
            result["episodes"].append(entry)
            if result["normalization"] != "pending":
                representations = ((source["representations"]["action"],) if published or use_configured
                                   else profile.representations)
                for representation in representations:
                    entry["views"][representation] = check_representation(
                        profile, source, reference, representation, image_size, use_configured=use_configured,
                        frame_masks=frame_masks)
        result["status"] = "native_loaded_norm_pending" if result["normalization"] == "pending" else "passed"
        return result
    finally:
        episodes.close()


def audit(config, selected_sources=None, samples=1, image_size=224, *, source_config=False):
    started = time.monotonic()
    if source_config:
        sources = [load_source_config(config)]
    else:
        _, sources, _ = collection_sources(config, selected_sources)
    eligible = set(action_sources())
    report = {"checked_at": datetime.now(timezone.utc).isoformat(), "sources": {}, "samples_per_source": samples,
              "scope": "bounded_cpu_load_tasks_state_and_normalization_not_full_media_or_gpu_training"}
    for source in sources:
        name = source["name"]
        if name not in eligible:
            continue
        print(f"checking {name}", flush=True)
        try:
            report["sources"][name] = check_source(source, samples, image_size, use_configured=source_config)
        except Exception as error:
            report["sources"][name] = {"status": "failed", "errors": [f"{type(error).__name__}: {error}"]}
    failed = not report["sources"] or any(value["status"] == "failed" for value in report["sources"].values())
    report.update(status="failed" if failed else "passed", elapsed_seconds=round(time.monotonic() - started, 3))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    configs = parser.add_mutually_exclusive_group()
    configs.add_argument("--config", default="data/trajectory/sources/hwm.yaml")
    configs.add_argument("--source-config", help="check the declared representations and normalization of one source YAML")
    parser.add_argument("--sources", nargs="+")
    parser.add_argument("--samples-per-source", type=int, default=1)
    parser.add_argument("--image-size", type=int, default=224, help="target training resolution (224 for T mosaic)")
    parser.add_argument("--report", type=report_path)
    args = parser.parse_args(argv)
    if args.samples_per_source < 1 or args.image_size < 1:
        parser.error("samples-per-source and image-size must be positive")
    if args.source_config and args.sources:
        parser.error("--source-config already selects a single source; omit --sources")
    if args.sources and set(args.sources) - set(action_sources()):
        parser.error("select registered robot-action sources; ego/human sources are excluded")
    report = audit(args.source_config or args.config, args.sources, args.samples_per_source, args.image_size,
                   source_config=args.source_config is not None)
    write_report(report, args.report)
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
