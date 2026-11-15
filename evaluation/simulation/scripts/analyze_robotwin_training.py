"""Compare observed RoboTwin joints and the exact EEF7 training representation."""

import argparse
import json
import random
import sqlite3
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from juice.dataloader.trajectory.collection import collection_sources
from juice.dataloader.trajectory.common.normalization import denormalize_action, normalize_action
from juice.dataloader.trajectory.common.schema import EpisodeRef, make_adapter


def describe(values):
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        return {"count": 0}
    return {"count": int(values.size), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)), "max": float(np.max(values))}


def measures(joints, eef, arm):
    offset = 7 * arm
    change = np.diff(joints[:, offset:offset + 6], axis=0)
    position = np.diff(eef[:, offset:offset + 3], axis=0)
    rotvec = eef[:, offset + 3:offset + 6]
    rotations = Rotation.from_rotvec(rotvec)
    angle = (rotations[:-1].inv() * rotations[1:]).magnitude()
    return {
        "joint_max_rad": np.max(np.abs(change), axis=1),
        "position_cm": np.linalg.norm(position, axis=1) * 100,
        "orientation_rad": angle,
        "rotvec_delta_rad": np.linalg.norm(np.diff(rotvec, axis=0), axis=1),
        "gripper_delta": np.abs(np.diff(joints[:, offset + 6])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--validation-split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-mode", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.per_mode < 1:
        parser.error("--per-mode must be positive")
    _, sources, inventory_hash = collection_sources(args.recipe)
    source = next(item for item in sources if item["name"] == "robotwin2_0")
    if source["representations"]["action"] != "eef7":
        raise ValueError("recipe must use the EEF7 training representation")
    heldout = {item["episode_id"] for item in json.loads(args.validation_split.read_text())["trajectory"]
               if item["source"] == "robotwin2_0"}
    connection = sqlite3.connect(Path(source["catalog"]).as_uri() + "?mode=ro&immutable=1", uri=True)
    rows = connection.execute(
        "SELECT pack,split,key,uuid,task,length FROM episodes "
        "WHERE split='train' AND status='ready' AND task='adjust_bottle' ORDER BY pack,key").fetchall()
    connection.close()
    rng = random.Random(args.seed)
    selected, populations = [], {}
    for mode in ("demo_clean", "demo_randomized"):
        candidates = [row for row in rows if f"_{mode}_seed" in row[3] and row[3] not in heldout]
        populations[mode] = len(candidates)
        if len(candidates) < args.per_mode:
            raise ValueError(f"not enough non-held-out {mode} trajectories")
        selected.extend((mode, row) for row in rng.sample(candidates, args.per_mode))
    adapter = make_adapter(source["adapter"], source)
    groups = {name: {metric: [] for metric in
                     ("joint_max_rad", "position_cm", "orientation_rad", "rotvec_delta_rad", "gripper_delta")}
              for name in ("left_all", "right_all", "active_all", "active_closed_after_open",
                           "right_closed_after_open")}
    examples, branch_events, motion_outliers = [], [], []
    right_example = None
    roundtrip_max, window_max = 0.0, 0.0
    phase_episodes = {"left": 0, "right": 0}
    active_episodes = {"left": 0, "right": 0}
    windows, branch_windows = 0, 0
    try:
        for index, (mode, row) in enumerate(selected):
            pack, split, key, uuid, task, length = row
            reference = EpisodeRef(source["name"], split, pack, key, uuid, task, length)
            episode = adapter.read_episode(reference)
            joints = np.asarray(episode.observations["observation/robot_state/joint_positions"])
            eef = episode.action_targets
            if joints.shape != eef.shape or joints.shape[1] != 14 or not episode.action_valid.all():
                raise ValueError(f"invalid joint or EEF data: {reference.uuid}")
            norm = source["normalization"]
            raw = torch.as_tensor(eef)
            normalized = normalize_action(raw, torch.as_tensor(episode.action_valid), norm)
            restored = denormalize_action(normalized, norm)
            roundtrip_max = max(roundtrip_max, float((restored - raw).abs().max()))
            anchor = max(0, min(len(eef) // 2, len(eef) - 17))
            window = adapter.read_window(reference, tuple(range(anchor + 1, anchor + 17)), anchor=anchor)
            window_max = max(window_max, float(np.max(np.abs(window.action_targets - eef[anchor + 1:anchor + 17]))))
            arm_stats = [measures(joints, eef, arm) for arm in (0, 1)]
            for name, stats in zip(("left_all", "right_all"), arm_stats):
                for metric, values in stats.items():
                    groups[name][metric].extend(values.tolist())
            active = [arm for arm in (0, 1)
                      if np.max(np.ptp(joints[:, arm * 7:arm * 7 + 6], axis=0)) > 0.02]
            phase_counts = {}
            for arm in active:
                side = ("left", "right")[arm]
                active_episodes[side] += 1
                grip = joints[:, arm * 7 + 6]
                opened = np.maximum.accumulate(grip >= 0.8)
                closed = (grip <= 0.2) & opened
                pair_mask = closed[:-1] & closed[1:]
                phase_counts[side] = int(pair_mask.sum())
                for metric, values in arm_stats[arm].items():
                    groups["active_all"][metric].extend(values.tolist())
                    groups["active_closed_after_open"][metric].extend(values[pair_mask].tolist())
                    if arm == 1:
                        groups["right_closed_after_open"][metric].extend(values[pair_mask].tolist())
                if pair_mask.any():
                    phase_episodes[side] += 1
                    if arm == 1 and (right_example is None or not right_example["has_branch_in_phase"]):
                        closed_indices = np.flatnonzero(closed)
                        rotation = Rotation.from_rotvec(eef[:, 10:13])
                        angle = (rotation[:-1].inv() * rotation[1:]).magnitude()
                        jumps = np.linalg.norm(np.diff(eef[:, 10:13], axis=0), axis=1)
                        branch_in_phase = np.flatnonzero(pair_mask & (jumps > np.pi) & (angle < 0.3))
                        indices = {int(closed_indices[0]), int(closed_indices[-1])}
                        if branch_in_phase.size:
                            indices.update((int(branch_in_phase[0]), int(branch_in_phase[0] + 1)))
                        right_example = {"episode": reference.uuid, "mode": mode,
                                         "closed_first": int(closed_indices[0]),
                                         "closed_last": int(closed_indices[-1]),
                                         "has_branch_in_phase": bool(branch_in_phase.size),
                                         "frames": [{"step": frame, "joint7": joints[frame, 7:14].tolist(),
                                                     "eef7": eef[frame, 7:14].tolist()}
                                                    for frame in sorted(indices)]}
            branch_steps = set()
            for arm, stats in enumerate(arm_stats):
                for step in np.flatnonzero((stats["rotvec_delta_rad"] > np.pi) & (stats["orientation_rad"] < 0.3)):
                    branch_steps.add(int(step + 1))
                    branch_events.append({"episode": reference.uuid, "arm": arm, "step": int(step + 1),
                                          "rotvec_delta_rad": float(stats["rotvec_delta_rad"][step]),
                                          "physical_angle_rad": float(stats["orientation_rad"][step]),
                                          "before": eef[step, arm * 7 + 3:arm * 7 + 6].tolist(),
                                          "after": eef[step + 1, arm * 7 + 3:arm * 7 + 6].tolist(),
                                          "joint_max_rad": float(stats["joint_max_rad"][step]),
                                          "closed_after_open": bool(
                                              joints[step, arm * 7 + 6] <= 0.2
                                              and joints[step + 1, arm * 7 + 6] <= 0.2
                                              and np.any(joints[:step + 1, arm * 7 + 6] >= 0.8))})
                for step in np.flatnonzero((stats["joint_max_rad"] > 0.2) | (stats["position_cm"] > 5)):
                    motion_outliers.append({"episode": reference.uuid, "arm": arm, "step": int(step + 1),
                                            "joint_max_rad": float(stats["joint_max_rad"][step]),
                                            "position_cm": float(stats["position_cm"][step]),
                                            "physical_angle_rad": float(stats["orientation_rad"][step])})
            for anchor in range(len(eef) - 16):
                windows += 1
                branch_windows += any(anchor + 2 <= step <= anchor + 16 for step in branch_steps)
            if len(examples) < 12:
                examples.append({"mode": mode, "episode": reference.uuid, "frames": len(eef),
                                 "active_arms": active, "closed_pairs_after_open": phase_counts,
                                 "right_gripper_min": float(np.min(joints[:, 13])),
                                 "right_gripper_max": float(np.max(joints[:, 13])),
                                 "right_joint": describe(arm_stats[1]["joint_max_rad"]),
                                 "right_eef_position_cm": describe(arm_stats[1]["position_cm"]),
                                 "right_eef_angle_rad": describe(arm_stats[1]["orientation_rad"])})
            print(f"{index + 1}/{len(selected)} {mode} {reference.uuid}", flush=True)
    finally:
        adapter.close()
    output = {"recipe": str(args.recipe), "validation_split": str(args.validation_split),
              "inventory_sha256": inventory_hash, "seed": args.seed, "per_mode": args.per_mode,
              "eligible_non_holdout": populations, "episodes": len(selected),
              "active_episodes": active_episodes, "closed_after_open_episodes": phase_episodes,
              "candidate_windows": windows, "windows_with_rotvec_branch": branch_windows,
              "groups": {name: {metric: describe(values) for metric, values in items.items()}
                         for name, items in groups.items()},
              "rotvec_branch_events": branch_events, "motion_outliers": motion_outliers,
              "right_example": right_example,
              "roundtrip_max_abs": roundtrip_max,
              "window_full_eef_max_abs": window_max, "examples": examples,
              "selected_episodes": [{"mode": mode, "episode": row[3], "frames": row[5]}
                                    for mode, row in selected]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(output, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: value for key, value in output.items() if key not in
                      ("examples", "selected_episodes", "rotvec_branch_events", "motion_outliers", "right_example")},
                     indent=2, ensure_ascii=False), flush=True)
    print(f"rotvec branch events: {len(branch_events)}; motion outliers: {len(motion_outliers)}", flush=True)


if __name__ == "__main__":
    main()
