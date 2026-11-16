"""Compare closed-gripper training windows with a recorded RoboTwin simulation."""

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from juice.dataloader.trajectory.collection import collection_sources
from juice.dataloader.trajectory.common.schema import EpisodeRef, make_adapter


def describe(values):
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        return {"count": 0}
    return {"count": len(values), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)), "max": float(np.max(values))}


def movement(position, rotation, joints=None, boundary_indices=()):
    position_delta = np.diff(position, axis=0) * 100
    rotation_delta = (rotation[1:] * rotation[:-1].inv()).as_rotvec()
    position_norm = np.linalg.norm(position_delta, axis=1)
    angle = np.linalg.norm(rotation_delta, axis=1)
    result = {"position_cm": position_norm, "angle_rad": angle}
    if joints is not None:
        result["joint_max_rad"] = np.max(np.abs(np.diff(joints, axis=0)), axis=1)
    for name, delta, magnitude, threshold in (
            ("position_reversal", position_delta, position_norm, 0.2),
            ("rotation_reversal", rotation_delta, angle, 0.01)):
        valid = (magnitude[:-1] > threshold) & (magnitude[1:] > threshold)
        reverse = np.sum(delta[:-1] * delta[1:], axis=1) < 0
        result[name] = {"eligible": int(valid.sum()), "reversed": int((valid & reverse).sum())}
        if boundary_indices:
            within_chunk = np.ones(len(valid), dtype=bool)
            for index in boundary_indices:
                for pair_index in (index - 2, index - 1):
                    if 0 <= pair_index < len(valid):
                        within_chunk[pair_index] = False
            valid &= within_chunk
            result[name + "_within_chunk"] = {
                "eligible": int(valid.sum()), "reversed": int((valid & reverse).sum())}
    result["net_position_cm"] = float(np.linalg.norm(position[-1] - position[0]) * 100)
    result["net_angle_rad"] = float((rotation[-1] * rotation[0].inv()).magnitude())
    return result


def aggregate(windows):
    result = {}
    for key in ("position_cm", "angle_rad", "joint_max_rad"):
        if key in windows[0]:
            result[key] = describe(np.concatenate([window[key] for window in windows]))
            result[key + "_episode_median"] = describe([np.median(window[key]) for window in windows])
    for key in ("position_reversal", "rotation_reversal",
                "position_reversal_within_chunk", "rotation_reversal_within_chunk"):
        if key not in windows[0]:
            continue
        eligible = sum(window[key]["eligible"] for window in windows)
        reverse = sum(window[key]["reversed"] for window in windows)
        result[key] = {"eligible": eligible, "reversed": reverse,
                       "fraction": reverse / eligible if eligible else None}
    result["net_position_cm"] = describe([window["net_position_cm"] for window in windows])
    result["net_angle_rad"] = describe([window["net_angle_rad"] for window in windows])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--actions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _, sources, inventory_hash = collection_sources(args.recipe)
    source = next(item for item in sources if item["name"] == "robotwin2_0")
    if source["representations"]["action"] != "eef7":
        raise ValueError("recipe must use EEF7")
    selected = json.loads(args.selection.read_text())["selected_episodes"]
    connection = sqlite3.connect(Path(source["catalog"]).as_uri() + "?mode=ro&immutable=1", uri=True)
    rows = connection.execute(
        "SELECT pack,split,key,uuid,task,length FROM episodes "
        "WHERE split='train' AND status='ready' AND task='adjust_bottle'").fetchall()
    connection.close()
    rows_by_uuid = {row[3]: row for row in rows}
    adapter = make_adapter(source["adapter"], source)
    windows, included = [], []
    counts = {"selected": len(selected), "right_active": 0, "short_closed_segment": 0,
              "pre_release_windows": 0, "last_closed_windows_without_release": 0}
    try:
        for item in selected:
            row = rows_by_uuid[item["episode"]]
            pack, split, key, uuid, task, length = row
            reference = EpisodeRef(source["name"], split, pack, key, uuid, task, length)
            episode = adapter.read_episode(reference)
            joints = np.asarray(episode.observations["observation/robot_state/joint_positions"])
            if np.max(np.ptp(joints[:, 7:13], axis=0)) <= 0.02:
                continue
            counts["right_active"] += 1
            grip = joints[:, 13]
            closed = (grip <= 0.2) & np.maximum.accumulate(grip >= 0.8)
            ends = np.flatnonzero(closed & ~np.r_[closed[1:], False])
            if not len(ends):
                counts["short_closed_segment"] += 1
                continue
            end = int(ends[-1])
            start = end
            while start and closed[start - 1]:
                start -= 1
            if end - start + 1 < 32:
                counts["short_closed_segment"] += 1
                continue
            release = bool(np.any(grip[end + 1:] >= 0.8))
            counts["pre_release_windows" if release else "last_closed_windows_without_release"] += 1
            first = end - 31
            eef = np.asarray(episode.action_targets[first:end + 1, 7:14])
            motion = movement(eef[:, :3], Rotation.from_rotvec(eef[:, 3:6]),
                              joints[first:end + 1, 7:13])
            windows.append(motion)
            included.append({"episode": reference.uuid, "mode": item["mode"],
                             "start": first, "end": end, "closed_run_start": start,
                             "opens_after_window": release})
    finally:
        adapter.close()
    if not windows:
        raise ValueError("no sufficiently long right-arm closed-gripper windows")
    actions = [json.loads(line) for line in args.actions.read_text().splitlines()]
    simulation = {}
    for first, last in ((112, 143), (84, 143)):
        section = [item for item in actions if first <= item["step"] <= last]
        if [item["step"] for item in section] != list(range(first, last + 1)):
            raise ValueError("simulation actions missing or out of order")
        prediction = np.asarray([item["predicted_eef7"][7:14] for item in section])
        tcp = np.asarray([item["right_tcp_pose"] for item in section])
        observed = np.asarray([item["observed_after_qpos"][7:13] for item in section])
        commanded = np.asarray([item["commanded_qpos"][7:13] for item in section])
        boundaries = [index for index, item in enumerate(section) if index and item["new_chunk"]]
        simulation[f"{first}_{last}"] = {
            "prediction": aggregate([movement(prediction[:, :3], Rotation.from_rotvec(prediction[:, 3:6]),
                                               boundary_indices=boundaries)]),
            "observed_tcp": aggregate([movement(tcp[:, :3], Rotation.from_quat(tcp[:, [4, 5, 6, 3]]),
                                                 observed, boundary_indices=boundaries)]),
            "joint_tracking_error_rad": describe(np.max(np.abs(commanded - observed), axis=1)),
            "new_chunk_steps": [item["step"] for item in section if item["new_chunk"]],
            "predicted_gripper": describe(prediction[:, 6]),
        }
    output = {"recipe": str(args.recipe), "selection": str(args.selection), "actions": str(args.actions),
              "inventory_sha256": inventory_hash, "counts": counts, "training": aggregate(windows),
              "simulation": simulation, "included": included,
              "method": {"window_frames": 32, "position_reversal_threshold_cm": 0.2,
                         "rotation_reversal_threshold_rad": 0.01}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: value for key, value in output.items() if key != "included"}, indent=2))


if __name__ == "__main__":
    main()
