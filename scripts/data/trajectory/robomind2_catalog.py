"""Import one frozen RoboMind2 r8 profile into a row-routed Catalog."""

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


def import_catalog(root, destination, *, media_roots, source=r8.NAME):
    profile = r8.SOURCES[source]
    contract = source_contract(source)["r8"]
    manifest_sha256 = contract["manifest_sha256"]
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
            or receipt.get("manifest_sha256") != manifest_sha256
            or hashlib.sha256(payload).hexdigest() != manifest_sha256):
        raise ValueError("RoboMind2 release does not match the pinned READY r8 manifest")
    manifest = json.loads(payload)
    if (manifest.get("schema"), manifest.get("release"), manifest.get("state")) != (
            "robomind2/native-meta/1", r8.RELEASE, "READY"):
        raise ValueError("invalid RoboMind2 native manifest")
    setting = manifest["settings"][profile.setting]
    paths = [Path(path) for path in setting["shards"]]
    family = "ur" if profile.group_by_source_uuid else "franka"
    if (not paths or len(set(paths)) != len(paths)
            or any(path.is_absolute() or ".." in path.parts or path.parts[:2] != ("shards", family) for path in paths)
            or profile.camera not in setting["cameras"]
            or setting["urdf"] != f"assets/{profile.setting}/{profile.setting}_dualarm.urdf"):
        raise ValueError(f"{source}: invalid shards, camera or URDF in the r8 manifest")
    config = source_config(source)
    totals, frames, pack_frames, seen, physical = Counter(), Counter(), {}, set(), set()
    groups = {}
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
                        setting_name, split = r8.route_record(record)
                        if setting_name != profile.setting:
                            excluded.append((str(pack), key, f"other_profile:{setting_name}"))
                            continue
                        uuid, task, length = (record[field] for field in ("uuid", "task_name", "num_steps"))
                        if (record.get("error") or not isinstance(uuid, str) or not uuid or uuid in seen
                                or not isinstance(task, str) or not task or type(length) is not int or length < 2):
                            raise ValueError(f"{pack}: invalid or duplicate {source} record {key}/{uuid}")
                        group = r8.record_group(record, profile)
                        if groups.setdefault(group, (split, task)) != (split, task):
                            raise ValueError(f"{source}: source UUID {group!r} crosses split or task")
                        seen.add(uuid)
                        totals[split] += 1
                        frames[split] += length - 1
                        metadata = {"source_uuid": group} if profile.group_by_source_uuid else {}
                        episodes.append((str(pack), split, key, uuid, task, length,
                                         json.dumps({"metadata": metadata}), "ready"))
                records = len(episodes) + len(excluded)
                if type(declared) is not int or records != declared:
                    raise ValueError(f"{pack}: index declares {declared!r} rows but contains {records}")
                other_profiles += len(excluded)
                pack_frames[str(pack)] = sum(row[5] for row in episodes)
                database.execute("INSERT INTO packs VALUES (?, 'logical', ?, 'ready', ?, ?, NULL)",
                                 (str(pack), manifest_sha256, records, declared))
                database.executemany("INSERT INTO issues VALUES (?,?,?)", excluded)
                database.executemany(
                    "INSERT INTO episodes(pack,split,key,uuid,task,length,header,status) VALUES (?,?,?,?,?,?,?,?)", episodes)
            group_counts = Counter(split for split, _ in groups.values())
            actual = {name: {"records": group_counts[split], "sequences": totals[split], "anchors": frames[split]}
                      for name, split in r8.SPLITS.items()}
            if not all(totals.values()) or set(totals) != {"train", "val"} or actual != setting["counts"]:
                raise ValueError(f"{source}: official split counts disagree: {actual} != {setting['counts']}")
            report = catalog_report(database)
            report.update(source=source, primary_camera="top", status="complete", storage="hwm_lmdb",
                          validation="all_official_index_rows_headers_deferred_to_prepare",
                          native_manifest_sha256=manifest_sha256, official_splits=actual,
                          other_profile_rows=other_profiles, pack_frames=pack_frames)
            database.execute("INSERT INTO metadata VALUES ('report', ?)", (json.dumps(report),))
        os.link(database_path, destination)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=r8.SOURCES, default=r8.NAME)
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--media-roots", type=Path, nargs="+", required=True)
    args = parser.parse_args(argv)
    report = import_catalog(args.release_root, args.catalog, media_roots=args.media_roots, source=args.source)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
