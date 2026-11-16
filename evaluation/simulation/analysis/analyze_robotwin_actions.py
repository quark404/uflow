"""Summarize a recorded RoboTwin EEF7 action trace without a simulator."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


JOINTS = [*range(6), *range(7, 13)]


def describe(values):
    if not values:
        return None
    return {"count": len(values), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)), "max": float(np.max(values))}


def summarize(rows):
    if not rows:
        raise ValueError("action trace is empty")
    command, ik, tracking, planner_gap, within, boundary = [], [], [], [], [], []
    positions, rotations = {"within": [], "boundary": []}, {"within": [], "boundary": []}
    for index, row in enumerate(rows):
        current = np.asarray(row["current_qpos"])[JOINTS]
        command.append(float(np.max(np.abs(np.asarray(row["commanded_qpos"])[JOINTS] - current))))
        ik.append(float(np.max(np.abs(np.asarray(row["ik_qpos"])[JOINTS] - current))))
        tracking.append(float(np.max(np.abs(np.asarray(row["observed_after_qpos"])[JOINTS]
                                            - np.asarray(row["commanded_qpos"])[JOINTS]))))
        if "planner_start_qpos" in row:
            planner_gap.append(float(np.max(np.abs(np.asarray(row["planner_start_qpos"])[JOINTS] - current))))
        if index == 0:
            continue
        previous = rows[index - 1]
        group = "boundary" if row["new_chunk"] else "within"
        if row["new_chunk"] or row["chunk_offset"] != previous["chunk_offset"]:
            predicted, old = np.asarray(row["predicted_eef7"]), np.asarray(previous["predicted_eef7"])
            positions[group].append(max(float(np.linalg.norm(predicted[start:start + 3] - old[start:start + 3]))
                                        for start in (0, 7)))
            rotations[group].append(max(float((Rotation.from_rotvec(old[start + 3:start + 6]).inv()
                                              * Rotation.from_rotvec(predicted[start + 3:start + 6])).magnitude())
                                        for start in (0, 7)))
        change = float(np.max(np.abs(np.asarray(row["commanded_qpos"])[JOINTS]
                                     - np.asarray(previous["commanded_qpos"])[JOINTS])))
        (boundary if row["new_chunk"] else within).append(change)
    return {"steps": len(rows),
            "ik_intermediate_steps": sum(row["target_fraction"] < 1 for row in rows),
            "joint_limited_steps": sum(row["joint_fraction"] < 1 for row in rows),
            "joint_command_from_observed_rad": describe(command),
            "joint_ik_from_observed_rad": describe(ik),
            "joint_tracking_error_rad": describe(tracking),
            "planner_start_vs_observed_rad": describe(planner_gap),
            "joint_command_change_rad": {"within": describe(within), "boundary": describe(boundary)},
            "predicted_eef_position_change_m": {key: describe(value) for key, value in positions.items()},
            "predicted_eef_rotation_change_rad": {key: describe(value) for key, value in rotations.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.trace.read_text().splitlines() if line.strip()]
    print(json.dumps(summarize(rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
