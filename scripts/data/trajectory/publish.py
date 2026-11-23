"""Publish verified trajectory metadata into a new immutable owned bucket version."""

import argparse
from contextlib import closing
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time

import yaml

from juice.dataloader.trajectory.catalog import CatalogEpisodes, connect_readonly, load_source_config
from juice.dataloader.trajectory.collection import collection_sources


BUCKET_CATALOG_ROOT = Path("/horizon-bucket/robot_lab/users/yaoting.huang-labs/catalog")


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def copy_file(source, destination, *, bandwidth_kib=None, deadline=None):
    checksum = hashlib.sha256()
    started = time.monotonic()
    copied_bytes = 0
    with source.open("rb") as original, destination.open("xb") as copied:
        for block in iter(lambda: original.read(8 << 20), b""):
            copied.write(block)
            checksum.update(block)
            if bandwidth_kib is not None:
                copied_bytes += len(block)
                now = time.monotonic()
                next_block = started + copied_bytes / (bandwidth_kib * 1024)
                if deadline is not None and max(now, next_block) > deadline:
                    raise TimeoutError(f"copy timed out: {destination}")
                if next_block > now:
                    time.sleep(next_block - now)
    return checksum.hexdigest()


def file_stat(path):
    info = path.stat()
    return info.st_size, info.st_mtime_ns


def checked_report(source, path):
    with closing(connect_readonly(path)) as connection:
        if connection.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError(f"catalog SQLite check failed: {path}")
        report = json.loads(connection.execute("SELECT value FROM metadata WHERE key='report'").fetchone()[0])
        for split, expected in report["splits"].items():
            count, steps = connection.execute(
                "SELECT COUNT(*), COALESCE(SUM(length),0) FROM episodes WHERE split=? AND status='ready'",
                (split,),
            ).fetchone()
            if count != expected["eligible_episodes"] or steps != expected["timesteps"]:
                raise ValueError(f"catalog counts differ from report: {path}, {split}")
        camera = source.get("options", {}).get("camera")
        if camera is not None and connection.execute(
            "SELECT 1 FROM episodes WHERE status='ready' "
            "AND json_extract(header, '$.metadata.camera_mapping.top') IS NOT ? LIMIT 1",
            (camera,),
        ).fetchone():
            raise ValueError(f"catalog camera is stale for the selected source: {path}")
    dataset = CatalogEpisodes({**source, "catalog": str(path)}, split="train")
    dataset.close()
    return report


def publish(config_path, destination):
    target = Path(destination)
    if (not target.is_absolute() or target != target.resolve()
            or not target.is_relative_to(BUCKET_CATALOG_ROOT)
            or len(target.relative_to(BUCKET_CATALOG_ROOT).parts) != 2):
        raise ValueError("destination must be canonical <owned-labs>/catalog/<collection>/<version>")
    if target.exists():
        raise FileExistsError(f"published or partial version already exists; choose a new version: {target}")
    config_path = Path(config_path).resolve()
    config = yaml.safe_load(config_path.read_text())
    collection = config.get("kind") == "collection"
    inventory = None
    if collection:
        inventory = Path(config["inventory"])
        if not inventory.is_absolute():
            inventory = config_path.parent / inventory
        inventory_stat = file_stat(inventory)
        _, sources, inventory_hash = collection_sources(config_path)
    else:
        sources = [load_source_config(config_path)]
    prepared = []
    for source in sources:
        original = Path(source["catalog"]).resolve()
        report_path = original.with_suffix(".json")
        files = {path.name: file_stat(path) for path in (original, report_path)}
        report = checked_report(source, original)
        if json.loads(report_path.read_text()) != report:
            raise ValueError(f"catalog JSON report differs from SQLite report: {original}")
        relative = Path(source["name"]) if collection else Path(".")
        prepared.append((source, report, original, relative, files))
    target.mkdir(parents=True, exist_ok=False)
    manifest = {
        "format": "uflow_trajectory_catalog_publication_v1",
        "published_at": datetime.now().astimezone().isoformat(),
        "root": str(target), "source_config": str(config_path),
        "scope": "catalog_sqlite_and_report_only_no_media_or_expanded_tasks",
        "copy_policy": "exclusive_create_no_overwrite_no_rename",
        "sources": {},
    }
    if inventory is not None:
        copied_inventory = target / "inventory.json"
        copied_hash = copy_file(inventory, copied_inventory)
        if (file_stat(inventory) != inventory_stat or copied_hash != inventory_hash
                or digest(copied_inventory) != inventory_hash):
            raise ValueError("source or copied inventory SHA256 changed during publication")
        manifest["inventory"] = {"path": str(copied_inventory), "sha256": inventory_hash}
    for source, report, original, relative, files in prepared:
        member_root = target / relative
        if collection:
            member_root.mkdir(exist_ok=False)
        published = {}
        for filename, expected in files.items():
            origin, copied = original.parent / filename, member_root / filename
            checksum = copy_file(origin, copied)
            if file_stat(origin) != expected:
                raise ValueError(f"catalog source changed during publication: {origin}")
            if copied.stat().st_size != expected[0] or digest(copied) != checksum:
                raise ValueError(f"published catalog size/SHA256 mismatch: {copied}")
            published[filename] = {"bytes": expected[0], "sha256": checksum}
        copied_catalog = member_root / original.name
        if checked_report(source, copied_catalog) != report:
            raise ValueError(f"copied SQLite report changed: {copied_catalog}")
        manifest["sources"][source["name"]] = {
            "catalog": str(copied_catalog), "origin": str(original),
            "signature": report["signature"], "splits": report["splits"],
            "normalization": source.get("normalization"),
            "files": published,
        }
    for _, _, original, _, files in prepared:
        for filename, expected in files.items():
            if file_stat(original.parent / filename) != expected:
                raise ValueError(f"catalog source changed before completion: {original.parent / filename}")
    if inventory is not None and file_stat(inventory) != inventory_stat:
        raise ValueError("source inventory changed before completion")
    with (target / "PUBLISHED.json").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--destination", required=True)
    args = parser.parse_args()
    result = publish(args.config, args.destination)
    print(json.dumps({"root": result["root"], "sources": list(result["sources"])}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
