"""Verify and publish a completed Clean 2500 LMDB conversion to a new owned bucket version."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import lmdb
import numpy as np

from juice.dataloader.common.lmdb_reader import unpack
from juice.dataloader.trajectory.common.language import require_english_text
from juice.dataloader.trajectory.common.publication import (
    IMAGE_ENCODING, NORM_STATS, PHYSICAL_PACK_SPLIT, QA_REPORT, RECEIPT, VERSION_MARKER, atomic_json,
    validate_camera_frames,
)
from juice.dataloader.trajectory.common.storage import HWMStore
from juice.utils.mosaic import SINGLE_TOP, T_MOSAIC, camera_contract
from scripts.data.trajectory.action_quality import ActionQuality, EpisodeValues
from scripts.data.trajectory.convert_robotwin_clean import CAMERA_STREAMS, SOURCE, sync_statistics


JFS_ROOT = Path("/jfs-public/smartauto/users/yaoting.huang-labs")
BUCKET_ROOT = Path("/horizon-bucket/robot_lab/users/yaoting.huang-labs/robotwin2_clean_2500")


def audit_pack(pack, *, quality=None, split=None, max_pts_skew_ms=None):
    marker = json.loads((pack / "COMPLETED.json").read_text())
    layout, cameras = camera_contract(marker.get("camera_layout", SINGLE_TOP), marker.get("cameras"))
    mapping = {name: CAMERA_STREAMS[name][0] for name in cameras}
    if layout == T_MOSAIC and marker.get("camera_mapping") != mapping:
        raise ValueError(f"invalid completion marker camera mapping: {pack}")
    store = HWMStore()
    expected_images = set()
    frames = 0
    records_values, skews = [], []
    try:
        with store.environment(pack / "index").begin() as index:
            declared = unpack(index.get(b"__len__"))
            records = [unpack(value) for key, value in index.cursor() if key != b"__len__"]
        if declared != len(records) or declared != marker["episodes"]:
            raise ValueError(f"index count differs from completion marker: {pack}")
        for record in records:
            identity, length = record["uuid"], record["num_steps"]
            require_english_text(store.get(pack / "meta", f"{identity}/instructions"), identity)
            state = store.get(pack / "meta", f"{identity}/observation/robot_state/observed_joint_positions", array=True)
            target = store.get(pack / "meta", f"{identity}/observation/robot_state/joint_positions", array=True)
            action = store.get(pack / "meta", f"{identity}/action/source", array=True)
            if (state.shape != (length, 14) or action.shape != state.shape or target.shape != state.shape
                    or not np.isfinite(state).all() or not np.isfinite(action).all()
                    or not np.isnan(target[0]).all() or not np.array_equal(target[1:], action[:-1])):
                raise ValueError(f"invalid state/action alignment: {pack}::{identity}")
            if layout == T_MOSAIC and (
                    store.get(pack / "meta", f"{identity}/cameras") != list(cameras)
                    or store.get(pack / "meta", f"{identity}/camera_mapping") != mapping
                    or store.get(pack / "meta", f"{identity}/camera_names") != list(mapping.values())):
                raise ValueError(f"invalid episode camera mapping: {pack}::{identity}")
            if quality is None:
                expected_images.update(f"{identity}/{camera}/{step}".encode()
                                       for camera in mapping.values() for step in range(length))
            else:
                validate_camera_frames(store, pack, identity, length, mapping, cameras)
                pts = store.get(pack / "meta", f"{identity}/pts_skew_seconds", array=True)
                if (pts.shape != (length,) or not np.isfinite(pts).all() or np.any(pts < 0)
                        or pts.max() * 1000 > max_pts_skew_ms):
                    raise ValueError(f"{identity}: invalid video PTS evidence")
                skews.extend(pts.tolist())
                episode = EpisodeValues(identity, split, length, action, state)
                if any(issue["level"] == "fail" for issue in quality.inspect(episode)):
                    raise ValueError(f"{identity}: persisted action/state fails QA")
                records_values.append(episode)
            frames += length
        with store.environment(pack / "image").begin() as images:
            valid_images = (images.stat()["entries"] == frames * len(cameras) if quality is not None
                            else set(images.cursor().iternext(keys=True, values=False)) == expected_images)
        if not valid_images or frames != marker["frames"]:
            raise ValueError(f"image keys or frame count mismatch: {pack}")
    finally:
        store.close()
    result = {"task": marker["task"], "episodes": len(records), "frames": frames}
    if quality is not None:
        if marker.get("pts_sync") != sync_statistics(skews):
            raise ValueError(f"{pack}: PTS summary does not match per-frame evidence")
        return result, records_values, skews
    return {**result, "camera_layout": layout} if layout == T_MOSAIC else result


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_checked(pair):
    source, target = pair
    target.parent.mkdir(parents=True, exist_ok=True)
    before = source.stat()
    digest = hashlib.sha256()
    with source.open("rb") as original, target.open("xb") as copied:
        for chunk in iter(lambda: original.read(8 << 20), b""):
            copied.write(chunk)
            digest.update(chunk)
    after = source.stat()
    expected = digest.hexdigest()
    if ((before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)
            or target.stat().st_size != before.st_size or sha256(target) != expected):
        raise ValueError(f"source changed or copied checksum differs: {source}")
    return {"file": str(target), "bytes": before.st_size, "sha256": expected}


def versioned_inventory(source, summary, workers, *, require_full=True):
    version = json.loads((source / VERSION_MARKER).read_text())
    identifier = version["version"]
    qa = json.loads((source / QA_REPORT).read_text())
    stats = json.loads((source / NORM_STATS).read_text())
    if version.get("image_encoding") != IMAGE_ENCODING:
        raise ValueError("publication requires original-resolution PNG stored per camera and frame")
    if (version["schema"] != 1 or version["source"] != SOURCE
            or any(summary.get(key) != value for key, value in version.items())
            or any(sidecar.get("version") != identifier for sidecar in (qa, stats))):
        raise ValueError("conversion, QA and normalization version identities disagree")
    split_manifest = qa["split_manifest"]
    rejected = set(qa["rejected_episodes"])
    hard_failures = {identity for identity, issues in qa["findings"].items()
                     if any(issue["level"] == "fail" for issue in issues)}
    if (rejected != hard_failures or not rejected <= split_manifest.keys() or rejected != qa["rejected_frames"].keys()
            or qa["episode_count"] != len(split_manifest)
            or qa["input_frames"] != qa["accepted_frames"] + sum(qa["rejected_frames"].values())
            or require_full and (not summary["complete_full_source"]
                                 or qa["input_frames"] != 549787
                                 or set(split_manifest) != {f"clean_{index:06d}" for index in range(2500)})):
        raise ValueError("QA exclusion list or complete Clean2500 inventory does not match the input split manifest")
    layout, cameras = camera_contract(summary["camera_layout"], summary["cameras"])
    mapping = {name: CAMERA_STREAMS[name][0] for name in cameras}
    if summary["camera_mapping"] != mapping:
        raise ValueError("invalid version camera mapping")
    packs = summary["packs"]
    expected_paths = {row["path"] for row in packs}
    if (not packs or len(expected_paths) != len(packs)
            or expected_paths != {str(path.parent.relative_to(source)) for path in (source / "packs").glob("*/*/COMPLETED.json")}):
        raise ValueError("pack paths do not match conversion inventory")
    quality = ActionQuality(qa["policy"])

    def audit(row):
        relative = Path(row["path"])
        pack = source / relative
        marker = json.loads((pack / "COMPLETED.json").read_text())
        if (row["split"] not in ("train", "val", "test")
                or relative.parts != ("packs", row["split"], row["task"])
                or not pack.resolve().is_relative_to(source)
                or {key: value for key, value in row.items() if key != "path"} != marker
                or marker.get("version") != identifier or marker.get("camera_layout", SINGLE_TOP) != layout
                or marker.get("camera_mapping") != mapping or marker.get("image_encoding") != summary["image_encoding"]):
            raise ValueError(f"{relative}: pack does not match the version, split, or camera contract")
        return audit_pack(pack, quality=quality, split=row["split"], max_pts_skew_ms=summary["max_pts_skew_ms"])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        audited, episodes, skews = [], [], []
        for row, (counts, values, pts) in zip(packs, pool.map(audit, packs)):
            audited.append({**counts, "path": row["path"], "split": row["split"], "pts_sync": row["pts_sync"]})
            episodes.extend(values)
            skews.extend(pts)
    identities = {episode.identity: episode.split for episode in episodes}
    expected = {key: "val" if split == "holdout" else split for key, split in split_manifest.items()
                if key not in rejected}
    frames = sum(episode.length for episode in episodes)
    if (len(identities) != len(episodes) or identities != expected
            or len(episodes) != summary["episodes"] or len(episodes) != qa["accepted_episodes"]
            or frames != summary["frames"] or frames != qa["accepted_frames"]):
        raise ValueError("accepted LMDB episodes or frames do not match QA and split inventory")
    fitted = quality.fit(episodes, qa, version=identifier, percentile=stats["percentiles"][0], action_trailing_skip=1)
    fitted["excluded_non_train"] = {key: split for key, split in split_manifest.items() if split != "train"}
    for kind in ("action_stats", "state_stats"):
        expected_means = fitted[kind]["mean"]
        expected_stds = fitted[kind]["std"]
        if (not np.allclose(expected_means, stats[kind]["mean"], rtol=0, atol=1e-12)
                or not np.allclose(expected_stds, stats[kind]["std"], rtol=0, atol=1e-12)):
            raise ValueError(f"published {kind} moments differ from persisted train data")
        fitted[kind].update(mean=stats[kind]["mean"], std=stats[kind]["std"])
    if stats != fitted:
        raise ValueError("normalization does not match audited train data")
    receipt = {"version": identifier, "source_name": SOURCE, "camera_layout": layout, "camera_mapping": mapping,
               "image_encoding": summary["image_encoding"], "pts_sync": sync_statistics(skews), "packs": audited}
    return receipt, {VERSION_MARKER: version, QA_REPORT: qa, NORM_STATS: stats}


def publish_version(source, destination, workers, *, require_full=True):
    source, destination = source.resolve(), destination.absolute()
    if (source == destination.resolve() or destination != destination.resolve() or destination.exists()
            or workers < 1 or (not require_full and not all(path.is_relative_to("/tmp")
                                                          for path in (source, destination)))
            or (require_full and (not source.is_relative_to(JFS_ROOT) or destination.parent != BUCKET_ROOT))):
        raise ValueError("publication requires a fresh owned version (or /tmp to verify a limited conversion)")
    summary = json.loads((source / "COMPLETED.json").read_text())
    receipt, sidecars = versioned_inventory(source, summary, workers, require_full=require_full)
    destination.mkdir(parents=True, exist_ok=False)
    atomic_json(destination / VERSION_MARKER, sidecars[VERSION_MARKER])
    paths = [Path("COMPLETED.json")]
    for row in receipt["packs"]:
        pack = Path(row["path"])
        paths.extend([pack / "COMPLETED.json", *(pack / part / "data.mdb" for part in ("index", "meta", "image"))])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        files = list(pool.map(copy_checked, [(source / path, destination / path) for path in paths]))
    for name in (QA_REPORT, NORM_STATS):
        atomic_json(destination / name, sidecars[name])
    receipt.update(status="complete", split_policy=PHYSICAL_PACK_SPLIT, destination=str(destination), files=files)
    atomic_json(destination / RECEIPT, receipt)
    return receipt


def publish(source, destination, workers):
    if not (source / VERSION_MARKER).is_file():
        raise ValueError("new publications require a versioned conversion with a split manifest and Action QA")
    return publish_version(source, destination, workers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    publish(args.source, args.destination, args.workers)


if __name__ == "__main__":
    main()
