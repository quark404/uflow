"""Import the frozen RoboMind2 r8 manifest into a row-routed Set2 Catalog."""

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from juice.dataloader.trajectory.catalog import catalog_report, initialize
from juice.dataloader.trajectory.common.conversion import source_contract
from juice.dataloader.trajectory.common.publication import (
    TRAJECTORY_PUBLICATION_ROOT, logical_media_roots, resolve_logical_media_pack,
)
from juice.dataloader.trajectory.common.storage import HWMStore, unpack_numeric
from juice.dataloader.trajectory.robomind2 import source as r8
from scripts.data.trajectory.prepare_filtered import source_config


MANIFEST_SHA256 = source_contract(r8.NAME)["r8"]["manifest_sha256"]


def import_catalog(root, destination, *, media_roots):
    root = root.absolute()
    destination = destination.absolute()
    if os.path.lexists(destination) or destination.resolve().is_relative_to("/horizon-bucket"):
        raise ValueError("RoboMind2 Catalog must be a new local file")
    media = logical_media_roots({"media_roots": list(map(str, media_roots)), "media_roots_version": 1},
                                publication_root=TRAJECTORY_PUBLICATION_ROOT)
    roots, resolved, _ = media
    for path in (root / "_RELEASE.json", root / "_DATASET.json"):
        if (not path.is_relative_to(roots[0]) or not path.resolve().is_relative_to(resolved[0])):
            raise ValueError("RoboMind2 manifest files must belong to the first declared media root")
    receipt = json.loads((root / "_RELEASE.json").read_bytes())
    payload = (root / "_DATASET.json").read_bytes()
    if (receipt.get("schema") != "robomind2/release-receipt/1" or receipt.get("release") != r8.RELEASE
            or receipt.get("state") != "READY" or receipt.get("passed") is not True
            or receipt.get("manifest_sha256") != MANIFEST_SHA256
            or hashlib.sha256(payload).hexdigest() != MANIFEST_SHA256):
        raise ValueError("RoboMind2 release does not match the pinned READY r8 manifest")
    manifest = json.loads(payload)
    if (manifest.get("schema"), manifest.get("release"), manifest.get("state")) != (
            "robomind2/native-meta/1", r8.RELEASE, "READY"):
        raise ValueError("invalid RoboMind2 native manifest")
    setting = manifest["settings"][r8.PROFILE]
    paths = [Path(path) for path in setting["shards"]]
    if (not paths or len(set(paths)) != len(paths)
            or any(path.is_absolute() or ".." in path.parts or path.parts[:2] != ("shards", "franka") for path in paths)
            or r8.TOP_CAMERA not in setting["cameras"]
            or setting["urdf"] != "assets/franka_set2/franka_set2_dualarm.urdf"):
        raise ValueError("invalid Franka Set2 shards, camera or URDF in the r8 manifest")
    config = source_config(r8.NAME)
    totals, frames, pack_frames, seen, physical = Counter(), Counter(), {}, set(), set()
    other_profiles = 0
    with TemporaryDirectory(dir=destination.parent) as scratch, closing(HWMStore(max_open=1)) as store:
        database_path = Path(scratch) / "catalog.sqlite"
        with closing(sqlite3.connect(database_path)) as database, database:
            initialize(database, config)
            for path in paths:
                pack = root / path
                real_pack, _, components = resolve_logical_media_pack(destination, pack, *media)
                if real_pack in physical or any(not item.is_file() or item.stat().st_size == 0 for _, item in components):
                    raise ValueError(f"{pack}: duplicate physical pack or empty/missing LMDB")
                physical.add(real_pack)
                episodes, excluded = [], []
                with store.transaction(pack / "index") as transaction, transaction.cursor() as cursor:
                    declared = unpack_numeric(transaction.get(b"__len__"))
                    for key, payload in cursor:
                        if key == b"__len__":
                            continue
                        key = key.decode()
                        record = unpack_numeric(payload)
                        profile, split = r8.route_record(record)
                        if profile != r8.PROFILE:
                            excluded.append((str(pack), key, f"other_profile:{profile}"))
                            continue
                        uuid, task, length = (record[field] for field in ("uuid", "task_name", "num_steps"))
                        if (record.get("error") or not isinstance(uuid, str) or not uuid or uuid in seen
                                or not isinstance(task, str) or not task or type(length) is not int or length < 2):
                            raise ValueError(f"{pack}: invalid or duplicate Set2 record {key}/{uuid}")
                        seen.add(uuid)
                        totals[split] += 1
                        frames[split] += length - 1
                        episodes.append((str(pack), split, key, uuid, task, length, '{"metadata":{}}', "ready"))
                records = len(episodes) + len(excluded)
                if type(declared) is not int or records != declared:
                    raise ValueError(f"{pack}: index declares {declared!r} rows but contains {records}")
                other_profiles += len(excluded)
                pack_frames[str(pack)] = sum(row[5] for row in episodes)
                database.execute("INSERT INTO packs VALUES (?, 'logical', ?, 'ready', ?, ?, NULL)",
                                 (str(pack), MANIFEST_SHA256, records, declared))
                database.executemany("INSERT INTO issues VALUES (?,?,?)", excluded)
                database.executemany(
                    "INSERT INTO episodes(pack,split,key,uuid,task,length,header,status) VALUES (?,?,?,?,?,?,?,?)", episodes)
            actual = {name: {"records": totals[split], "sequences": totals[split], "anchors": frames[split]}
                      for name, split in r8.SPLITS.items()}
            if not all(totals.values()) or set(totals) != {"train", "val"} or actual != setting["counts"]:
                raise ValueError(f"official Set2 split counts disagree: {actual} != {setting['counts']}")
            report = catalog_report(database)
            report.update(source=r8.NAME, primary_camera="top", status="complete", storage="hwm_lmdb",
                          validation="all_official_index_rows_headers_deferred_to_prepare",
                          native_manifest_sha256=MANIFEST_SHA256, official_splits=actual,
                          other_profile_rows=other_profiles, pack_frames=pack_frames)
            database.execute("INSERT INTO metadata VALUES ('report', ?)", (json.dumps(report),))
        os.link(database_path, destination)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--media-roots", type=Path, nargs="+", required=True)
    args = parser.parse_args(argv)
    report = import_catalog(args.release_root, args.catalog, media_roots=args.media_roots)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
