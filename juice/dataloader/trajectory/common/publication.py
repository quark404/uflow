"""Versioned LMDB publication contract; historical sources need no receipt."""

from contextlib import closing
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import lmdb

from juice.dataloader.trajectory.common.normalization import normalization_parameters
from juice.dataloader.trajectory.common.storage import HWMStore
from juice.utils.mosaic import camera_contract


VERSION_MARKER = "LMDB_VERSION.json"
QA_REPORT = "qa_report.json"
NORM_STATS = "norm_stats.json"
RECEIPT = "PUBLISHED.json"
REJECTED_EPISODES = "rejected_episodes.json"
IMAGE_ENCODING = {"format": "png", "resolution": "original", "storage": "per_camera_frame"}
PHYSICAL_PACK_SPLIT = "physical_pack_split"
LOGICAL_EPISODE_SPLIT = "logical_episode_split"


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
    split_policy = receipt.get("split_policy", PHYSICAL_PACK_SPLIT)
    logical = split_policy == LOGICAL_EPISODE_SPLIT
    encoding = version.get("image_encoding")
    _, cameras = camera_contract(layout)
    if (version["schema"] != 1 or version["source"] != source or version["camera_layout"] != layout
            or split_policy not in (PHYSICAL_PACK_SPLIT, LOGICAL_EPISODE_SPLIT)
            or version.get("split_policy", PHYSICAL_PACK_SPLIT) != split_policy
            or encoding != receipt.get("image_encoding")
            or encoding not in (IMAGE_ENCODING, {**IMAGE_ENCODING, "format": "jpeg"} if logical else IMAGE_ENCODING)
            or receipt.get("version") != version_id or receipt.get("status") != "complete"
            or receipt.get("source_name") != source or receipt.get("camera_layout") != layout
            or set(receipt.get("camera_mapping", {})) != set(cameras) or not receipt.get("packs")):
        raise ValueError(f"{root}: publication receipt and source contract disagree")
    if logical:
        media = Path(receipt.get("media_root", ""))
        if (not media.is_absolute() or media.resolve().is_relative_to(root.resolve())
                or version.get("media_root") != str(media)
                or set(receipt.get("splits", {})) != {"train", "val"}):
            raise ValueError(f"{root}: logical publication requires an independent media root and train/val splits")
        training = receipt["splits"]["train"]
    else:
        training = {key: sum(row[key] for row in receipt["packs"] if row["split"] == "train")
                    for key in ("episodes", "frames")}
    stats = json.loads((root / NORM_STATS).read_text())
    if (not (root / QA_REPORT).is_file() or stats.get("version") != version_id
            or stats.get("fit_split") != "train"
            or stats.get("episode_count") != training["episodes"]
            or stats.get("frame_count") != training["frames"]
            or (logical and (stats.get("percentiles") != [1, 99] or not (root / REJECTED_EPISODES).is_file()))):
        raise ValueError(f"{root}: missing or mismatched publication QA/normalization metadata")
    for kind in ("action", "state"):
        fitted = stats[f"{kind}_stats"]
        resolved, _, _ = normalization_parameters(fitted["normalization"])
        if (resolved["mode"] != "hwm_affine" or resolved["provenance"].get("lmdb_version") != version_id
                or resolved["provenance"].get("method") != "train_robust_minmax_v1"
                or resolved["provenance"].get("clipping") is not False
                or (logical and fitted.get("frame_count") != training["frames"])):
            raise ValueError(f"{root}: invalid published {kind} normalization")
    return receipt, stats


def check_publication_packs(root, receipt, split_packs):
    allowed = {(row["split"], str(Path(root) / row["path"])) for row in receipt["packs"]}
    selected = {(split, str(path)) for split, path in split_packs}
    for split in {split for split, _ in selected}:
        if {pair for pair in selected if pair[0] == split} != {pair for pair in allowed if pair[0] == split}:
            raise ValueError(f"{root}: catalog pack selection differs from the published {split} split")


def check_logical_catalog(root, receipt, stats, catalog_packs, episodes):
    media = Path(receipt["media_root"]).resolve()
    declared = [Path(row["path"]) for row in receipt["packs"]]
    allowed = {pack.resolve() for pack in declared}
    if (len(allowed) != len(declared) or any(not pack.is_absolute() for pack in declared)
            or any(pack == media or not pack.is_relative_to(media) for pack in allowed)
            or set(map(str, declared)) != {path for _, path in catalog_packs}):
        raise ValueError(f"{root}: logical catalog packs do not match the read-only media inventory")
    with closing(HWMStore()) as store:
        for pack in sorted(allowed):
            for component in ("index", "meta", "image"):
                directory = pack / component
                path = directory / "data.mdb"
                try:
                    if not path.resolve().is_relative_to(media) or not path.is_file():
                        raise OSError("not a file within the media root")
                    with store.transaction(directory) as transaction:
                        if not transaction.stat()["entries"]:
                            raise OSError("empty LMDB database")
                except (OSError, lmdb.Error) as error:
                    raise ValueError(f"{root}: unreadable media {path}") from error

    qa = json.loads((root / QA_REPORT).read_text())
    rejected = set(json.loads((root / REJECTED_EPISODES).read_text()))
    if (qa["version"] != receipt["version"] or rejected != set(qa["rejected_episodes"])
            or rejected != set(stats["rejected_episodes"])):
        raise ValueError(f"{root}: QA, normalization and rejected episodes disagree")
    identities = {"train": set(), "val": set()}
    frames = dict.fromkeys(identities, 0)
    seen = set()
    declared_paths = set(map(str, declared))
    for split, pack, uuid, length, status in episodes:
        if uuid in seen:
            raise ValueError(f"{root}: duplicate episode UUID {uuid!r} in logical catalog")
        if uuid in rejected:
            raise ValueError(f"{root}: rejected episode {uuid!r} in logical catalog")
        if not uuid or split not in identities or pack not in declared_paths or length < 2 or status != "ready":
            raise ValueError(f"{root}: invalid episode row {uuid!r} in logical catalog")
        seen.add(uuid)
        identities[split].add(uuid)
        frames[split] += length
    holdout = set(qa["holdout_uuids"])
    not_ready = set(qa["holdout_not_in_ready_catalog"])
    excluded = stats["excluded_non_train"]
    if (not not_ready <= holdout or seen & not_ready or set(excluded) != holdout - not_ready
            or set(excluded.values()) - {"holdout", "val"}
            or identities["train"] & holdout or identities["val"] != holdout - rejected - not_ready):
        raise ValueError(f"{root}: holdout identities disagree with the QA and normalization manifests")
    fitted_ids = stats["fit_episode_ids"]
    if set(fitted_ids) != identities["train"] or len(fitted_ids) != len(identities["train"]):
        raise ValueError(f"{root}: normalization fit identities differ from the train catalog")
    if (len(seen) != qa["accepted_episodes"] or sum(frames.values()) != qa["accepted_frames"]
            or any(not ids or receipt["splits"][split] != {"episodes": len(ids), "frames": frames[split]}
                   for split, ids in identities.items())):
        raise ValueError(f"{root}: logical catalog episode or frame counts differ from the publication")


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
