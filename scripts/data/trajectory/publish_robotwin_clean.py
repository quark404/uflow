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
from juice.dataloader.trajectory.common.storage import HWMStore
from juice.utils.mosaic import SINGLE_TOP, T_MOSAIC, camera_contract
from scripts.data.trajectory.convert_robotwin_clean import CAMERA_STREAMS


JFS_ROOT = Path("/jfs-public/smartauto/users/yaoting.huang-labs")
BUCKET_ROOT = Path("/horizon-bucket/robot_lab/users/yaoting.huang-labs/robotwin2_clean_2500")


def audit_pack(pack):
    marker = json.loads((pack / "COMPLETED.json").read_text())
    layout, cameras = camera_contract(marker.get("camera_layout", SINGLE_TOP), marker.get("cameras"))
    mapping = {name: CAMERA_STREAMS[name][0] for name in cameras}
    if layout == T_MOSAIC and marker.get("camera_mapping") != mapping:
        raise ValueError(f"invalid completion marker camera mapping: {pack}")
    store = HWMStore()
    expected_images = set()
    frames = 0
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
            expected_images.update(f"{identity}/{camera}/{step}".encode()
                                   for camera in mapping.values() for step in range(length))
            frames += length
        with store.environment(pack / "image").begin() as images:
            keys = set(images.cursor().iternext(keys=True, values=False))
        if keys != expected_images or frames != marker["frames"]:
            raise ValueError(f"image keys or frame count mismatch: {pack}")
    finally:
        store.close()
    result = {"task": marker["task"], "episodes": len(records), "frames": frames}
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


def publish(source, destination, workers):
    source, destination = source.resolve(), destination.absolute()
    if (not source.is_relative_to(JFS_ROOT) or not destination.is_relative_to(BUCKET_ROOT)
            or destination.parent != BUCKET_ROOT or destination != destination.resolve()
            or destination.exists() or workers < 1):
        raise ValueError("use a completed JFS source and a fresh version under the owned Clean bucket root")
    summary = json.loads((source / "COMPLETED.json").read_text())
    if (summary["source"] != "robotwin2_clean_2500" or not summary["complete_full_source"]
            or (summary["packs"], summary["episodes"], summary["frames"]) != (50, 2500, 549787)):
        raise ValueError("source is not the complete Clean 2500 conversion")
    packs = sorted((source / "packs").iterdir())
    if len(packs) != 50 or not all(pack.is_dir() for pack in packs):
        raise ValueError("source must contain exactly 50 complete task packs")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        audits = list(pool.map(audit_pack, packs))
    layout, cameras = camera_contract(summary.get("camera_layout", SINGLE_TOP), summary.get("cameras"))
    if (any(item.get("camera_layout", SINGLE_TOP) != layout for item in audits)
            or (layout == T_MOSAIC and summary.get("camera_mapping") != {
                name: CAMERA_STREAMS[name][0] for name in cameras})):
        raise ValueError("audited pack camera layouts differ from source inventory")
    if (sum(item["episodes"] for item in audits), sum(item["frames"] for item in audits)) != (2500, 549787):
        raise ValueError("audited pack counts differ from source inventory")
    print(json.dumps({"event": "audit_complete", "packs": len(audits), "episodes": 2500,
                      "frames": 549787}), flush=True)
    destination.mkdir(parents=True, exist_ok=False)
    files = [source / "COMPLETED.json"]
    for pack in packs:
        files.extend([pack / "COMPLETED.json", *(pack / part / "data.mdb" for part in ("index", "meta", "image"))])
    pairs = [(path, destination / path.relative_to(source)) for path in files]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        receipts = []
        for result in pool.map(copy_checked, pairs):
            receipts.append(result)
            print(json.dumps({"event": "file_verified", **result}), flush=True)
    manifest = {"status": "complete", "source": str(source), "destination": str(destination),
                "packs": audits, "files": receipts,
                "scope": "all index/meta records and image keys checked; source video frames decoded during conversion"}
    with (destination / "PUBLISHED.json").open("x") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    with (source / "publication_receipt.json").open("x") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"event": "published", "destination": str(destination), "files": len(receipts)}), flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    publish(args.source, args.destination, args.workers)


if __name__ == "__main__":
    main()
