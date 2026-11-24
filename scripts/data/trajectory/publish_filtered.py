"""Publish a QA-filtered native-joint catalog without copying its historical LMDB packs."""

import argparse
from contextlib import closing
from io import BytesIO
import json
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory

from PIL import Image
import yaml

from juice.dataloader.trajectory.catalog import CatalogEpisodes, completed_catalog_report, connect_readonly, signature
from juice.dataloader.trajectory.common.publication import (
    IMAGE_ENCODING, LOGICAL_EPISODE_SPLIT, NORM_STATS, QA_REPORT, RECEIPT, REJECTED_EPISODES, VERSION_MARKER, atomic_json,
)
from juice.dataloader.trajectory.common.storage import HWMStore
from juice.utils.mosaic import camera_contract
from scripts.data.trajectory.publish import copy_file, digest


BUCKET_ROOT = Path("/horizon-bucket/robot_lab/users/yaoting.huang-labs/trajectory_cleaned")
MEDIA_MOUNTS = (Path("/horizon-bucket/robot_lab"), Path("/horizon-bucket/robot_lab2"))
SIDECARS = (QA_REPORT, REJECTED_EPISODES, NORM_STATS)


def published_source(source, root):
    return {**source, "publication_root": str(root), "norm_stats": str(root / NORM_STATS),
            "catalog": str(root / "catalog.sqlite"), "split_policy": LOGICAL_EPISODE_SPLIT,
            "splits": {"train": None, "val": None}}


def prepare(staging, prepared, destination, source, media_root, image_format, version):
    for name in SIDECARS:
        shutil.copyfile(staging / name, prepared / name)
    _, cameras = camera_contract(source["camera_layout"])
    with closing(connect_readonly(staging / "catalog.sqlite")) as original:
        report = completed_catalog_report(original, source["name"], camera=source["primary_camera"])
        if original.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("staged catalog failed SQLite quick_check")
        packs = [row[0] for row in original.execute("SELECT path FROM packs ORDER BY path")]
        mappings = {tuple(sorted(json.loads(row[0]).items())) for row in original.execute(
            "SELECT DISTINCT json_extract(header, '$.metadata.camera_mapping') FROM episodes")}
        if len(mappings) != 1 or set(dict(next(iter(mappings)))) != set(cameras):
            raise ValueError("catalog does not declare a consistent layout/camera mapping")
        mapping = dict(next(iter(mappings)))
        splits = {split: {"episodes": count, "frames": frames} for split, count, frames in original.execute(
            "SELECT split, COUNT(*), SUM(length) FROM episodes GROUP BY split")}
        catalog_signature = signature(published_source(source, destination))
        report.update(lmdb_version=version, split_policy=LOGICAL_EPISODE_SPLIT, publication_root=str(destination),
                      signature=catalog_signature)
        with closing(sqlite3.connect(prepared / "catalog.sqlite")) as filtered:
            original.backup(filtered)
            filtered.executemany("UPDATE metadata SET value=? WHERE key=?",
                                 [(json.dumps(report), "report"), (catalog_signature, "signature")])
            filtered.commit()
        atomic_json(prepared / "catalog.json", report)
    contract = {"version": version, "camera_layout": source["camera_layout"], "media_root": str(media_root),
                "split_policy": LOGICAL_EPISODE_SPLIT, "image_encoding": {**IMAGE_ENCODING, "format": image_format}}
    receipt = {**contract, "status": "complete", "source_name": source["name"], "camera_mapping": mapping,
               "packs": [{"path": pack} for pack in packs], "splits": splits, "destination": str(destination)}
    atomic_json(prepared / VERSION_MARKER, {**contract, "schema": 1, "source": source["name"]})
    atomic_json(prepared / RECEIPT, receipt)
    with closing(CatalogEpisodes(published_source(source, prepared))), closing(HWMStore()) as store:
        for pack in packs:
            directory = Path(pack) / "image"
            with store.transaction(directory) as transaction, transaction.cursor() as cursor:
                cursor.first()
                payload = store.get(directory, cursor.key().decode(), transaction=transaction)
                with Image.open(BytesIO(payload)) as image:
                    if image.format.lower() != image_format:
                        raise ValueError(f"{directory}: first frame does not match declared {image_format}")
                    image.verify()
    (prepared / "source.yaml").write_text(yaml.safe_dump(published_source(source, destination), sort_keys=False))
    return receipt


def publish(staging, destination, media_root, image_format, *, dry_run=False):
    source = yaml.safe_load((staging / "source.yaml").read_text())
    source = {key: value for key, value in source.items() if key not in ("normalization", "state_normalization")}
    version = json.loads((staging / NORM_STATS).read_text())["version"]
    if (destination != destination.resolve() or destination.exists()
            or destination.parent.parent != BUCKET_ROOT or destination.parent.name != source["name"]
            or destination.name != version):
        raise ValueError("destination must be the new owned trajectory_cleaned/<source>/<version> directory")
    if (not media_root.is_absolute() or not all(any(path.is_relative_to(mount) for mount in MEDIA_MOUNTS)
                                                 for path in (media_root, media_root.resolve()))
            or any(path.is_relative_to(BUCKET_ROOT) for path in (media_root, media_root.resolve()))):
        raise ValueError("media must reference an independent historical Bucket directory")
    with TemporaryDirectory(prefix="publish-filtered-", dir=staging.resolve().parent) as directory:
        prepared = Path(directory)
        receipt = prepare(staging, prepared, destination, source, media_root, image_format, version)
        if dry_run:
            return {**receipt, "status": "validated_not_published"}
        destination.mkdir(parents=True, exist_ok=False)
        files = []
        for name in (VERSION_MARKER, *SIDECARS, "catalog.sqlite", "catalog.json", "source.yaml"):
            target = destination / name
            checksum = copy_file(prepared / name, target)
            if digest(target) != checksum:
                raise ValueError(f"published file failed read-back verification: {target}")
            files.append({"file": name, "bytes": target.stat().st_size, "sha256": checksum})
        receipt["files"] = files
        atomic_json(prepared / RECEIPT, receipt)
        marker = destination / RECEIPT
        expected = (prepared / RECEIPT).read_bytes()
        with marker.open("xb") as stream:
            stream.write(expected)
        if marker.read_bytes() != expected:
            raise ValueError(f"published receipt failed read-back verification: {marker}")
        return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--media-root", type=Path, required=True)
    parser.add_argument("--image-format", choices=("jpeg", "png"), required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    receipt = publish(args.staging, args.destination, args.media_root, args.image_format, dry_run=args.dry_run)
    print(json.dumps({key: receipt[key] for key in ("status", "version", "destination", "splits")}))


if __name__ == "__main__":
    main()
