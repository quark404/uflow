"""Versioned LMDB publication contract; historical sources need no receipt."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from juice.dataloader.trajectory.common.normalization import normalization_parameters
from juice.utils.mosaic import camera_contract


VERSION_MARKER = "LMDB_VERSION.json"
QA_REPORT = "qa_report.json"
NORM_STATS = "norm_stats.json"
RECEIPT = "PUBLISHED.json"
IMAGE_ENCODING = {"format": "png", "resolution": "original", "storage": "per_camera_frame"}


def atomic_json(path, value):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fchmod(stream.fileno(), 0o644)
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def read_publication(root, source, layout):
    root = Path(root)
    if not (root / RECEIPT).is_file():
        raise ValueError(f"{root}: missing {RECEIPT}; do not index or load an unpublished LMDB version")
    receipt = json.loads((root / RECEIPT).read_text())
    version = json.loads((root / VERSION_MARKER).read_text())
    version_id = version["version"]
    _, cameras = camera_contract(layout)
    if (version["schema"] != 1 or version["source"] != source or version["camera_layout"] != layout
            or version.get("image_encoding") != IMAGE_ENCODING or receipt.get("image_encoding") != IMAGE_ENCODING
            or receipt.get("version") != version_id or receipt.get("status") != "complete"
            or receipt.get("source_name") != source or receipt.get("camera_layout") != layout
            or set(receipt.get("camera_mapping", {})) != set(cameras) or not receipt.get("packs")):
        raise ValueError(f"{root}: publication receipt and source contract disagree")
    stats = json.loads((root / NORM_STATS).read_text())
    if (not (root / QA_REPORT).is_file() or stats.get("version") != version_id
            or stats.get("fit_split") != "train"
            or stats.get("episode_count") != sum(row["episodes"] for row in receipt["packs"] if row["split"] == "train")
            or stats.get("frame_count") != sum(row["frames"] for row in receipt["packs"] if row["split"] == "train")):
        raise ValueError(f"{root}: missing or mismatched publication QA/normalization metadata")
    for kind in ("action", "state"):
        policy = stats[f"{kind}_stats"]["normalization"]
        resolved, _, _ = normalization_parameters(policy)
        if (resolved["mode"] != "hwm_affine" or resolved["provenance"].get("lmdb_version") != version_id
                or resolved["provenance"].get("method") != "train_robust_minmax_v1"
                or resolved["provenance"].get("clipping") is not False):
            raise ValueError(f"{root}: invalid published {kind} normalization")
    return receipt, stats


def check_publication_packs(root, receipt, split_packs):
    allowed = {(row["split"], str(Path(root) / row["path"])) for row in receipt["packs"]}
    selected = {(split, str(path)) for split, path in split_packs}
    for split in {split for split, _ in selected}:
        if {pair for pair in selected if pair[0] == split} != {pair for pair in allowed if pair[0] == split}:
            raise ValueError(f"{root}: catalog pack selection differs from the published {split} split")


def validate_camera_frames(store, pack, identity, length, mapping, cameras):
    with store.environment(pack / "image").begin() as images:
        cursor = images.cursor()
        for camera in cameras:
            prefix = f"{identity}/{mapping[camera]}/".encode()
            count = 0
            if cursor.set_range(prefix):
                for key in cursor.iternext(keys=True, values=False):
                    if not key.startswith(prefix):
                        break
                    suffix = key[len(prefix):]
                    if (not suffix.isdigit() or (len(suffix) > 1 and suffix.startswith(b"0"))
                            or int(suffix) >= length):
                        raise ValueError(f"{identity}: invalid {camera} frame key {key!r}")
                    count += 1
            if count != length:
                raise ValueError(f"{identity}: {camera} has {count} image frames; expected {length}")
