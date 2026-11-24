"""Convert the RoboTwin Clean LeRobot subset into independent HWM-style LMDB packs."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from io import BytesIO
import json
import os
from pathlib import Path
import pickle
import re
import shutil
import struct
import subprocess
import tempfile
from uuid import uuid4

import lmdb
import numpy as np
import pyarrow.parquet as parquet

from juice.dataloader.trajectory.common.hwm import joint_fields
from juice.dataloader.trajectory.common.publication import IMAGE_ENCODING, NORM_STATS, QA_REPORT, VERSION_MARKER, atomic_json
from juice.dataloader.trajectory.common.robotwin_clean_raw import CAMERA_STREAMS, FPS, open_video, source_paths, validate_alignment
from juice.utils.mosaic import SINGLE_TOP, T_MOSAIC, camera_contract
from scripts.data.trajectory.action_quality import ActionQuality, EpisodeValues


SOURCE = "robotwin2_clean_2500"
SOURCE_ROOT = Path("/horizon-bucket/robot_lab/users/wenhao01.hu-labs/exp/hwm/"
                   "robotwin_fastwam_overlay/baseline/robotwin2.0-fastwam-clean-only")
JFS_ROOT = Path("/jfs-public/smartauto/users/yaoting.huang-labs")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def put(transaction, key, value):
    if not transaction.put(key.encode(), pickle.dumps(value, protocol=4), overwrite=False):
        raise ValueError(f"duplicate LMDB key: {key}")


def write_episode(transaction, identity, state, action):
    if state.shape != action.shape or state.ndim != 2 or state.shape[1] != 14:
        raise ValueError("state and action must both have shape [T,14]")
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError("state and action must be finite")
    destination = np.empty_like(action)
    destination[0] = np.nan
    destination[1:] = action[:-1]
    put(transaction, f"{identity}/observation/robot_state/joint_positions", destination)
    put(transaction, f"{identity}/observation/robot_state/observed_joint_positions", state)
    put(transaction, f"{identity}/action/source", action)


def read_exact(stream, size):
    parts = bytearray()
    while len(parts) < size:
        block = stream.read(size - len(parts))
        if not block:
            raise ValueError("truncated PNG frame from ffmpeg")
        parts.extend(block)
    return bytes(parts)


def png_frames(video):
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-threads", "1", "-i", str(video), "-an",
             "-vsync", "0", "-threads", "1", "-c:v", "png", "-compression_level", "3",
             "-f", "image2pipe", "pipe:1"], stdout=subprocess.PIPE, stderr=errors)
        try:
            while True:
                signature = process.stdout.read(len(PNG_SIGNATURE))
                if not signature:
                    break
                if signature != PNG_SIGNATURE:
                    raise ValueError("invalid PNG stream from ffmpeg")
                frame = bytearray(signature)
                while True:
                    header = read_exact(process.stdout, 8)
                    size = struct.unpack(">I", header[:4])[0]
                    frame.extend(header)
                    frame.extend(read_exact(process.stdout, size + 4))
                    if header[4:] == b"IEND":
                        break
                yield bytes(frame)
            code = process.wait()
            if code:
                errors.seek(0)
                raise RuntimeError(f"ffmpeg failed for {video}: {errors.read().decode(errors='replace')}")
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.kill()
                process.wait()


def clean_identity(item):
    return f"clean_{item['episode_index']:06d}"


def read_values(root, item, split):
    path, _ = source_paths(root, item)
    table = parquet.read_table(path, columns=["action", "observation.state", "frame_index",
                                              "episode_index", "timestamp"], use_threads=False)
    validate_alignment(table, item, path)

    def array(name):
        try:
            return np.asarray(table[name].to_pylist(), dtype=np.float32)
        except (ValueError, TypeError):
            return np.empty((0, 0), dtype=np.float32)

    return EpisodeValues(clean_identity(item), split, item["length"], array("action"), array("observation.state"))


def encode_view(video, length, images, identity, physical):
    container, stream, interval = open_video(video, length)
    timestamps = []
    with container:
        for index, frame in enumerate(container.decode(stream)):
            if frame.pts is None or frame.pts != stream.start_time + index * interval:
                raise ValueError(f"non-contiguous or missing video PTS: {video}, frame {index}")
            timestamps.append(float(frame.pts * stream.time_base))
            with frame.to_image() as image, BytesIO() as data:
                image.save(data, format="PNG", compress_level=3)
                put(images, f"{identity}/{physical}/{index}", data.getvalue())
    if len(timestamps) != length:
        raise ValueError(f"video has {len(timestamps)} frames, expected {length}: {video}")
    return timestamps


def sync_statistics(skews):
    values = np.asarray(skews)
    return {"frames": int(values.size), "max_ms": float(values.max() * 1000),
            "p95_ms": float(np.percentile(values, 95) * 1000)}


def convert_pack(root, output, task, episodes, retry_incomplete=False, camera_layout=SINGLE_TOP, *,
                 version=None, values=None, max_pts_skew_ms=1.0):
    output = Path(output)
    _, cameras = camera_contract(camera_layout)
    camera_mapping = {name: CAMERA_STREAMS[name][0] for name in cameras}
    completed = output / "COMPLETED.json"
    if completed.exists():
        result = json.loads(completed.read_text())
        if result["episode_indices"] != [item["episode_index"] for item in episodes]:
            raise ValueError(f"existing pack has a different episode selection: {output}")
        if result.get("camera_layout", SINGLE_TOP) != camera_layout:
            raise ValueError(f"existing pack has a different camera layout: {output}")
        if (result.get("version") != version
                or result.get("image_encoding") != (IMAGE_ENCODING if version is not None else None)):
            raise ValueError(f"existing pack has a different version or encoding: {output}")
        return result
    if output.exists() and retry_incomplete:
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=False)
    environments = {}
    try:
        for component in ("index", "meta", "image"):
            environments[component] = lmdb.open(str(output / component), map_size=32 << 30)
        frame_count = 0
        different_next_state = 0
        pts_skew = []
        for number, item in enumerate(episodes):
            parquet_path, video_path = source_paths(root, item)
            if values is None:
                observed = read_values(root, item, "train")
            else:
                observed = values[number]
            state, action = observed.state, observed.action
            length = item["length"]
            if state.shape != (length, 14) or action.shape != (length, 14):
                raise ValueError(f"Parquet alignment mismatch: {parquet_path}")
            descriptions = item["tasks"]
            if not descriptions or not isinstance(descriptions[0], str) or not descriptions[0].strip():
                raise ValueError(f"missing episode-level task description: {parquet_path}")
            identity = clean_identity(item)
            timestamps = []
            with environments["image"].begin(write=True) as images:
                for physical, stream in (CAMERA_STREAMS[name] for name in cameras):
                    _, video_path = source_paths(root, item, stream)
                    if video_path.resolve().name != f"episode_{item['source_episode_index']:06d}.mp4":
                        raise ValueError(f"Parquet/video alignment mismatch: {video_path}")
                    if version is not None:
                        timestamps.append(encode_view(video_path, length, images, identity, physical))
                        continue
                    count = 0
                    for count, image in enumerate(png_frames(video_path), start=1):
                        if count > length:
                            raise ValueError(f"video has more frames than Parquet: {video_path}")
                        put(images, f"{identity}/{physical}/{count - 1}", image)
                    if count != length:
                        raise ValueError(f"video has {count} frames, expected {length}: {video_path}")
                if timestamps:
                    skews = np.ptp(timestamps, axis=0)
                    label_error_ms = np.abs(np.asarray(timestamps) - np.arange(length) / FPS).max() * 1000
                    if max(skews.max() * 1000, label_error_ms) > max_pts_skew_ms:
                        raise ValueError(f"{identity}: video PTS exceeds {max_pts_skew_ms} ms alignment budget")
                    pts_skew.extend(skews.tolist())
            with environments["meta"].begin(write=True) as meta:
                put(meta, f"{identity}/meta_data", {"num_steps": length, "source_task": task,
                                                     "source_episode_index": item["source_episode_index"]})
                put(meta, f"{identity}/camera_names", list(camera_mapping.values()))
                if camera_layout == T_MOSAIC:
                    put(meta, f"{identity}/cameras", list(cameras))
                    put(meta, f"{identity}/camera_mapping", camera_mapping)
                put(meta, f"{identity}/instructions", descriptions[0].strip())
                put(meta, f"{identity}/source_instruction_variants", descriptions)
                if timestamps:
                    put(meta, f"{identity}/pts_skew_seconds", skews)
                write_episode(meta, identity, state, action)
            with environments["index"].begin(write=True) as index:
                put(index, str(number), {"uuid": identity, "task_name": task, "num_steps": length})
            different_next_state += int(np.count_nonzero(np.any(action[:-1] != state[1:], axis=1)))
            frame_count += length
        with environments["index"].begin(write=True) as index:
            put(index, "__len__", len(episodes))
        for environment in environments.values():
            environment.sync()
        result = {"source": SOURCE, "task": task, "episodes": len(episodes), "frames": frame_count,
                  "episode_indices": [item["episode_index"] for item in episodes],
                  "action_next_state_different_frames": different_next_state,
                  "language": "first source episode-level task description, fixed over the episode",
                  "images": "cam_high decoded to lossless PNG without resizing"}
        if camera_layout == T_MOSAIC:
            streams = ", ".join(CAMERA_STREAMS[name][1] for name in cameras)
            result.update(camera_layout=camera_layout, cameras=list(cameras), camera_mapping=camera_mapping,
                          images=f"{streams} decoded to lossless PNG without resizing")
        if version is not None:
            split = "val" if values[0].split == "holdout" else values[0].split
            result.update(version=version, split=split, image_encoding=IMAGE_ENCODING,
                          camera_mapping=camera_mapping,
                          pts_sync=sync_statistics(pts_skew))
        atomic_json(completed, result)
        return result
    finally:
        for environment in environments.values():
            environment.close()


def convert_version(root, output, episodes, split_manifest, policy, *, camera_layout, workers,
                    percentile=1.0, max_pts_skew_ms=1.0, full_source=False):
    _, cameras = camera_contract(camera_layout)
    if (not episodes or not np.isfinite(max_pts_skew_ms) or not 0 <= max_pts_skew_ms < 1000 / FPS
            or workers < 1 or set(split_manifest) != {clean_identity(item) for item in episodes}
            or not set(split_manifest.values()) <= {"train", "val", "holdout", "test"}):
        raise ValueError("explicit splits must cover the selected episodes; invalid worker count or PTS tolerance")
    quality = ActionQuality(policy)
    fields, grippers = joint_fields(14, "robotwin")
    for kind in ("action", "state"):
        spec = policy[kind]
        if (tuple(spec["fields"]) != fields or spec.get("joint") != [list(range(6)), list(range(7, 13))]
                or spec.get("unit_gripper") != [[index] for index in grippers]
                or "joint" not in spec.get("step_thresholds", {})):
            raise ValueError(f"Clean2500 {kind} schema must match its native dual-arm joint ordering and [0,1] grippers")
    if (policy["action"]["semantics"] != "lerobot_action_from_previous_observation"
            or policy["state"]["semantics"] != "observed_joint_position"):
        raise ValueError("Clean2500 normalization must declare command and observed-state semantics")
    version = uuid4().hex
    output.mkdir(parents=True, exist_ok=False)
    version_record = {"schema": 1, "version": version, "source": SOURCE, "camera_layout": camera_layout,
                      "image_encoding": IMAGE_ENCODING}
    atomic_json(output / VERSION_MARKER, version_record)
    values = [read_values(root, item, split_manifest[clean_identity(item)]) for item in episodes]
    qa = {**quality.audit(values), "version": version, "split_manifest": split_manifest}
    atomic_json(output / QA_REPORT, qa)
    stats = quality.fit(values, qa, version=version, percentile=percentile, action_trailing_skip=1)
    atomic_json(output / NORM_STATS, stats)
    excluded = set(qa["rejected_episodes"])
    groups = {}
    for item, observed in zip(episodes, values):
        if observed.identity in excluded:
            continue
        split = "val" if observed.split == "holdout" else observed.split
        task = item["source_task"]
        if not re.fullmatch(r"[a-z0-9_]+", task):
            raise ValueError(f"invalid source task: {task}")
        groups.setdefault((split, task), []).append((item, observed))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        jobs = {}
        for (split, task), group in groups.items():
            path = Path("packs") / split / task
            items, arrays = zip(*group)
            future = executor.submit(convert_pack, root, output / path, task, items, camera_layout=camera_layout,
                                     version=version, values=arrays,
                                     max_pts_skew_ms=max_pts_skew_ms)
            jobs[future] = str(path)
        results = []
        for future in as_completed(jobs):
            result = {**future.result(), "path": jobs[future]}
            results.append(result)
            print(json.dumps({"event": "pack_completed", **result}), flush=True)
    summary = {**version_record, "packs": sorted(results, key=lambda row: row["path"]),
               "episodes": qa["accepted_episodes"], "frames": qa["accepted_frames"],
               "complete_full_source": full_source,
               "max_pts_skew_ms": max_pts_skew_ms, "cameras": list(cameras),
               "camera_mapping": {name: CAMERA_STREAMS[name][0] for name in cameras}}
    atomic_json(output / "COMPLETED.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit-episodes", type=int)
    parser.add_argument("--camera-layout", choices=(SINGLE_TOP, T_MOSAIC), default=SINGLE_TOP)
    parser.add_argument("--retry-incomplete", action="store_true",
                        help="replace only incomplete packs in the selected JFS output")
    parser.add_argument("--split-manifest", type=Path, help="JSON object: clean_NNNNNN -> train/holdout/val/test")
    parser.add_argument("--action-policy", type=Path, help="JSON offline action and state QA schemas")
    parser.add_argument("--normalization-percentile", type=float, choices=(0.5, 1.0), default=1.0)
    parser.add_argument("--max-pts-skew-ms", type=float, default=1.0)
    args = parser.parse_args()
    output = args.output.resolve()
    base = Path("/tmp") if args.limit_episodes is not None and output.is_relative_to("/tmp") else JFS_ROOT
    if not output.is_relative_to(base) or output == base or args.workers < 1:
        parser.error("output must be a dedicated JFS directory (or /tmp for a limited run), with positive workers")
    episodes = [json.loads(line) for line in (args.source / "meta/episodes.jsonl").open()]
    if (len(episodes) != 2500 or {item["episode_index"] for item in episodes} != set(range(2500))
            or sum(item["length"] for item in episodes) != 549787):
        raise ValueError("source episode metadata does not match the Clean 2500 inventory")
    if args.limit_episodes is not None:
        if args.limit_episodes < 1:
            parser.error("limit-episodes must be positive")
        episodes = episodes[:args.limit_episodes]
    if args.split_manifest is not None or args.action_policy is not None:
        if args.split_manifest is None or args.action_policy is None or args.retry_incomplete:
            parser.error("versioned conversion needs both manifests and a fresh output directory")
        convert_version(args.source, output, episodes, json.loads(args.split_manifest.read_text()),
                        json.loads(args.action_policy.read_text()), camera_layout=args.camera_layout, workers=args.workers,
                        percentile=args.normalization_percentile, max_pts_skew_ms=args.max_pts_skew_ms,
                        full_source=len(episodes) == 2500)
        return
    if args.normalization_percentile != 1.0 or args.max_pts_skew_ms != 1.0:
        parser.error("QA overrides require a versioned conversion")
    groups = {}
    for episode in episodes:
        task = episode["source_task"]
        if not re.fullmatch(r"[a-z0-9_]+", task):
            raise ValueError(f"invalid source task: {task}")
        groups.setdefault(task, []).append(episode)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(convert_pack, args.source, output / "packs" / task, task, group,
                                   args.retry_incomplete, args.camera_layout): task
                   for task, group in groups.items()}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(json.dumps({"event": "pack_completed", **result}), flush=True)
    summary = {"source": SOURCE, "packs": len(results), "episodes": sum(x["episodes"] for x in results),
               "frames": sum(x["frames"] for x in results),
               "action_next_state_different_frames": sum(x["action_next_state_different_frames"] for x in results),
               "complete_full_source": len(episodes) == 2500 and len(groups) == 50}
    if args.camera_layout == T_MOSAIC:
        summary.update(camera_layout=args.camera_layout, cameras=results[0]["cameras"],
                       camera_mapping=results[0]["camera_mapping"])
    marker = output / "COMPLETED.json"
    if marker.exists():
        if json.loads(marker.read_text()) != summary:
            raise ValueError("existing completion marker disagrees with conversion")
    else:
        with marker.open("x") as stream:
            json.dump(summary, stream, indent=2)
            stream.write("\n")
    print(json.dumps({"event": "conversion_complete", **summary}), flush=True)


if __name__ == "__main__":
    main()
