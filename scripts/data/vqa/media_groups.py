"""Separate single-image, multi-image and video LMDB groups without changing text."""

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import tempfile

from scripts.data.vqa.repack import publish_metadata
from scripts.data.vqa.pretrain.download import write_json
from juice.dataloader.vqa.adapters.lmdb_vqa import COMPONENTS, checked_source, read_episode
from juice.dataloader.common.lmdb_reader import ImageReader, unpack
from juice.dataloader.common.lmdb_writer import Writer


GROUPS = {"images_01", "images_02", "video"}


def media_group(image_count, video=False):
    if type(image_count) is not int or image_count < 1:
        raise ValueError("image group must contain at least one original image")
    return "video" if video else "images_01" if image_count == 1 else "images_02"


def classify(spec, marker):
    if spec.get("image_policy") == "chronological_grid":
        return "video", None
    if type(marker.get("image_count")) is int:
        return media_group(marker["image_count"]), None
    if marker.get("counts", {}).get("image_payloads") == marker["images"]:
        return "images_01", None
    indices = defaultdict(list)
    directory = Path(spec["root"]) / spec["split"]
    with ImageReader() as reader:
        if reader.environment(directory / "index").stat()["entries"] != marker["images"]:
            raise ValueError("source index count differs from completion marker")
        for index in range(marker["images"]):
            entry = reader.get(directory / "index", str(index))
            cameras = reader.get(directory / "meta", f'{entry["uuid"]}/camera_names')
            if not isinstance(cameras, list) or not cameras or len(set(cameras)) != len(cameras):
                raise ValueError("invalid original image list")
            indices[media_group(len(cameras))].append(index)
    if len(indices) == 1:
        return next(iter(indices)), None
    return None, dict(indices)


def partition(spec, marker, indices, root):
    source = Path(spec["root"]) / spec["split"]
    original_marker = hashlib.sha256((source / "COMPLETED.json").read_bytes()).hexdigest()
    members = []
    with ImageReader() as reader:
        for group, positions in sorted(indices.items()):
            target = Path(root) / group / spec["split"]
            target.mkdir(parents=True, exist_ok=False)
            questions, payload_count = 0, 0
            with tempfile.TemporaryDirectory(prefix="uflow-media-", dir="/dev/shm") as scratch:
                writer = Writer(target, metadata_directory=Path(scratch), image_sync=False)
                try:
                    for target_index, source_index in enumerate(positions):
                        entry, pairs, image, frames = read_episode(reader, source, source_index, spec)
                        if media_group(len(image.keys), frames is not None) != group:
                            raise ValueError("source image grouping changed during partition")
                        writer.put("index", str(target_index), entry)
                        prefix = (entry["uuid"] + "/").encode()
                        for component in ("meta", "labels"):
                            with reader.environment(source / component).begin() as transaction:
                                cursor = transaction.cursor()
                                if not cursor.set_range(prefix):
                                    raise ValueError("missing source episode metadata")
                                while cursor.key().startswith(prefix):
                                    writer.put(component, cursor.key().decode(), unpack(cursor.value()))
                                    if not cursor.next():
                                        break
                        for key in image.keys:
                            writer.put("image", key, reader.get(image.directory, key))
                        questions += len(pairs)
                        payload_count += len(image.keys)
                        if (target_index + 1) % 128 == 0:
                            writer.commit()
                    writer.commit()
                finally:
                    writer.close()
                publish_metadata(target, Path(scratch))
            completed = {
                "status": "complete", "format": marker["format"], "dataset": marker["dataset"],
                "sample_kind": marker.get("sample_kind", "vqa"), "split": spec["split"],
                "usage": marker["usage"], "images": len(positions), "questions": questions,
                "completed_at": datetime.now(timezone.utc).isoformat(), "media_group": group,
                "counts": {"images": len(positions), "image_payloads": payload_count, "questions": questions},
                "files": {f"{component}/data.mdb": {"bytes": (target / component / "data.mdb").stat().st_size}
                          for component in COMPONENTS},
                "source": {"root": spec["root"], "marker_sha256": original_marker},
                "policy": "No text normalization/deduplication, mosaics or dropped images; all >=2-image groups share images_02."}
            for key in ("image_key_layout", "image_count"):
                if key in marker:
                    completed[key] = marker[key]
            write_json(target / "COMPLETED.json", completed)
            child = dict(spec, root=str(target.parent))
            checked_source(child, training=False)
            members.append((group, child, completed))
    if hashlib.sha256((source / "COMPLETED.json").read_bytes()).hexdigest() != original_marker:
        raise ValueError("source marker changed during partition")
    if sum(member[2]["images"] for member in members) != marker["images"]:
        raise ValueError("partitioned image groups do not cover the source")
    if sum(member[2]["questions"] for member in members) != marker["questions"]:
        raise ValueError("partitioned questions do not cover the source")
    return members
