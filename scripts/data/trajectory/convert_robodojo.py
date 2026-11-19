"""Convert RoboDojo LeRobot v2.1 to independent HWM-style LMDB packs."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import tempfile

import lmdb
import numpy as np
import pyarrow.parquet as parquet

from scripts.data.trajectory.convert_robotwin_clean import png_frames, put, write_episode


SOURCE_ROOT = Path("/horizon-bucket/robot_lab/users/sen.wang-labs/RoboDojo/RoboDojo_lerobot_v21_video")
JFS_ROOT = Path("/jfs-public/smartauto/users/yaoting.huang-labs")
CAMERAS = {
    "head_camera": "observation.images.cam_high",
    "left_wrist_camera": "observation.images.cam_left_wrist",
    "right_wrist_camera": "observation.images.cam_right_wrist",
    "wrist_camera": "observation.images.cam_wrist",
}


def convert_pack(source, output, episodes, info):
    output.mkdir(parents=True, exist_ok=False)
    environments = {}
    frames = 0
    unequal_next_state = 0
    try:
        for component in ("index", "meta", "image"):
            environments[component] = lmdb.open(str(output / component), map_size=1 << 40)
        for number, episode in enumerate(episodes):
            index = episode["episode_index"]
            chunk = index // info["chunks_size"]
            paths = {"episode_index": index, "episode_chunk": chunk}
            data_path = source / info["data_path"].format(**paths)
            table = parquet.read_table(data_path, columns=[
                "action", "observation.state", "frame_index", "episode_index", "timestamp",
            ])
            action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
            state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
            length = episode["length"]
            if (action.shape != (length, 14) or state.shape != (length, 14)
                    or table["frame_index"].to_pylist() != list(range(length))
                    or set(table["episode_index"].to_pylist()) != {index}
                    or not np.allclose(table["timestamp"].to_numpy(), np.arange(length) / info["fps"], atol=1e-5)):
                raise ValueError(f"RoboDojo frame alignment mismatch: {data_path}")
            instruction = episode["tasks"][0].strip()
            if not instruction:
                raise ValueError(f"missing global task description: {index}")
            identity = f"robodojo_{index:06d}"
            with environments["image"].begin(write=True) as images:
                for camera, video_key in CAMERAS.items():
                    video_path = source / info["video_path"].format(**paths, video_key=video_key)
                    count = 0
                    for count, image in enumerate(png_frames(video_path), start=1):
                        if count > length:
                            raise ValueError(f"video has more frames than Parquet: {video_path}")
                        put(images, f"{identity}/{camera}/{count - 1}", image)
                    if count != length:
                        raise ValueError(f"video has {count} frames, expected {length}: {video_path}")
            with environments["meta"].begin(write=True) as meta:
                put(meta, f"{identity}/meta_data", {"num_steps": length, "source_episode_index": index})
                put(meta, f"{identity}/camera_names", list(CAMERAS))
                put(meta, f"{identity}/instructions", instruction)
                put(meta, f"{identity}/source_instruction_variants", episode["tasks"])
                write_episode(meta, identity, state, action)
            with environments["index"].begin(write=True) as index_txn:
                put(index_txn, str(number), {"uuid": identity, "num_steps": length})
            unequal_next_state += int(np.count_nonzero(np.any(action[:-1] != state[1:], axis=1)))
            frames += length
            print(json.dumps({"event": "episode_completed", "pack": output.parent.name,
                              "episode": index, "frames": length}), flush=True)
        with environments["index"].begin(write=True) as index_txn:
            put(index_txn, "__len__", len(episodes))
        for environment in environments.values():
            environment.sync()
        result = {
            "source": "robodojo_v21", "episodes": len(episodes), "frames": frames,
            "episode_indices": [item["episode_index"] for item in episodes],
            "action_next_state_different_frames": unequal_next_state,
            "language": "first global episode task description",
            "cameras": CAMERAS,
        }
        with (output / "COMPLETED.json").open("x") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
        return result
    finally:
        for environment in environments.values():
            environment.close()


def convert_resumable_pack(source, output, number, episodes, info):
    pack = output / "packs" / f"part_{number:04d}"
    if pack.exists():
        result = json.loads((pack / "COMPLETED.json").read_text())
        if result["episode_indices"] != [episode["episode_index"] for episode in episodes]:
            raise ValueError(f"existing pack has a different episode selection: {pack}")
        return result
    partial = output / ".partial"
    partial.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix=f"part_{number:04d}-", dir=partial))
    result = convert_pack(source, attempt / "pack", episodes, info)
    pack.parent.mkdir(parents=True, exist_ok=True)
    (attempt / "pack").rename(pack)
    attempt.rmdir()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pack-size", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit-episodes", type=int)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(JFS_ROOT) or output == JFS_ROOT or args.pack_size < 1 or args.workers < 1:
        parser.error("output must be a dedicated JFS directory and pack-size and workers must be positive")
    if args.limit_episodes is not None and args.limit_episodes < 1:
        parser.error("limit-episodes must be positive")
    info = json.loads((args.source / "meta/info.json").read_text())
    episodes = [json.loads(line) for line in (args.source / "meta/episodes.jsonl").open()]
    if len(episodes) != info["total_episodes"]:
        raise ValueError("episode metadata does not match source inventory")
    selected = episodes[:args.limit_episodes]
    output.mkdir(parents=True, exist_ok=True)
    config = {"source": str(args.source.resolve()), "pack_size": args.pack_size,
              "episode_indices": [episode["episode_index"] for episode in selected],
              "cameras": CAMERAS}
    manifest = output / "conversion.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != config:
            raise ValueError(f"existing conversion has different source or selection: {output}")
    else:
        with manifest.open("x") as stream:
            json.dump(config, stream, indent=2)
            stream.write("\n")
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(convert_resumable_pack, args.source, output, start // args.pack_size,
                        selected[start:start + args.pack_size], info): start
            for start in range(0, len(selected), args.pack_size)
        }
        try:
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                print(json.dumps({"event": "pack_completed", **result}), flush=True)
        except Exception:
            for future in futures:
                future.cancel()
            raise
    summary = {
        "source": "robodojo_v21", "episodes": sum(item["episodes"] for item in results),
        "frames": sum(item["frames"] for item in results),
        "action_next_state_different_frames": sum(item["action_next_state_different_frames"] for item in results),
        "complete_full_source": len(selected) == len(episodes),
    }
    completed = output / "COMPLETED.json"
    if not completed.exists():
        with completed.open("x") as stream:
            json.dump(summary, stream, indent=2)
            stream.write("\n")
    print(json.dumps({"event": "conversion_complete", **summary}), flush=True)


if __name__ == "__main__":
    main()
