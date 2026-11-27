"""Publish a QA-filtered joint or EEF8 catalog without copying historical LMDB packs."""

import argparse
from contextlib import closing
from io import BytesIO
import json
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import yaml

from juice.dataloader.trajectory.catalog import CatalogEpisodes, completed_catalog_report, connect_readonly, signature
from juice.dataloader.trajectory.common.publication import (
    BAD_FRAMES, IMAGE_ENCODING, LOGICAL_EPISODE_SPLIT, MEDIA_MOUNTS, NORM_STATS, QA_REPORT, RECEIPT,
    REJECTED_EPISODES, SPLIT_MANIFEST, TRAJECTORY_PUBLICATION_ROOT, VERSION_MARKER, atomic_json, bad_frame_union,
    check_logical_catalog, eef8_publication_contract, episode_camera_mapping, logical_media_roots,
    validate_camera_frames,
)
from juice.dataloader.trajectory.common.representation import project_joint_tcp, representation_normalization
from juice.dataloader.trajectory.common.schema import EpisodeRef, make_adapter
from juice.dataloader.trajectory.robomind2 import source as r8
from juice.dataloader.trajectory.sources import get_source
from juice.utils.mosaic import camera_contract
from scripts.data.trajectory.action_quality import clean_frame_mask, fit_channels
from scripts.data.trajectory.publish import copy_file, digest


BUCKET_ROOT = TRAJECTORY_PUBLICATION_ROOT
SIDECARS = (QA_REPORT, REJECTED_EPISODES, NORM_STATS)


def published_source(source, root):
    return {**source, "publication_root": str(root), "norm_stats": str(root / NORM_STATS),
            "catalog": str(root / "catalog.sqlite"), "split_policy": LOGICAL_EPISODE_SPLIT,
            "splits": {"train": None, "val": None}}


def fit_eef8(connection, source, stats, masked, scratch):
    rows = list(connection.execute(
        "SELECT split,pack,key,uuid,task,length FROM episodes WHERE split='train' AND status='ready' ORDER BY pack,key"))
    row_routes = source["name"] == r8.NAME

    def excluded_destinations(uuid):
        steps = bad_frame_union(masked.get(uuid, {}))
        return r8.excluded_destinations(steps) if row_routes else steps

    if ({row["uuid"] for row in rows} != set(stats["fit_episode_ids"])
            or sum(row["length"] - len(excluded_destinations(row["uuid"]))
                   for row in rows) != stats["frame_count"]
            or stats.get("percentiles") != [1, 99] or stats.get("action_trailing_skip", 0) != 0):
        raise ValueError("EEF8 fitting requires the exact clean train membership and frame counts with p1/p99 statistics")
    with closing(make_adapter(source["adapter"])) as adapter, TemporaryDirectory(dir=scratch) as fitted:
        joint = {**source, "representations": {**source["representations"], "action": "joint", "state": "joint"}}
        adapter.configure(joint, verify_urdf=True)
        converter = adapter.representation_fk
        arms = len(converter.tcp_slots)
        bytes_needed = stats["frame_count"] * arms * 8 * np.dtype(np.float32).itemsize * 2
        if shutil.disk_usage(fitted).free < bytes_needed:
            raise OSError(f"exact EEF8 fit requires {bytes_needed / 1024**3:.2f} GiB of free staging space")
        values = {kind: np.memmap(Path(fitted) / kind, mode="w+", dtype=np.float32,
                                 shape=(stats["frame_count"], arms * 8)) for kind in ("action", "state")}
        position = 0
        for row in rows:
            reference = EpisodeRef(source["name"], *tuple(row))
            episode = adapter.read_episode(reference)
            clean = clean_frame_mask(reference.length, excluded_destinations(reference.uuid))
            stop = position + int(clean.sum())
            for kind, sequence, valid in (
                    ("action", episode.action_targets, episode.action_valid),
                    ("state", episode.observations["robot/state"], episode.observations["robot/state_valid"])):
                converted, mask = project_joint_tcp(converter, sequence[clean], valid[clean], "eef8")
                if not mask.all() or not np.isfinite(converted).all():
                    raise ValueError(f"{reference.uuid}: invalid EEF8 {kind} in the declared clean train frames")
                values[kind][position:stop] = converted
            position = stop
        semantics = get_source(source["name"]).native_semantics
        for kind, batch in values.items():
            spec = representation_normalization(source["name"], "eef8", semantics, observed=kind == "state")
            spec["quaternion"] = [list(range(arm * 8 + 3, arm * 8 + 7)) for arm in range(arms)]
            if source["name"] in ("agibot", r8.NAME):
                spec["unit_gripper"] = [[7], [15]]
            stats[f"{kind}_stats"] = fit_channels(batch, spec, 1, stats["version"])
    return stats


def media_fields(media_root, media_roots):
    if (media_root is None) == (media_roots is None):
        raise ValueError("provide either media_root or media_roots")
    return ({"media_root": str(media_root)} if media_roots is None
            else {"media_roots": [str(root) for root in media_roots], "media_roots_version": 1})


def prepare(staging, prepared, destination, source, media_root, image_format, version, *, refit_eef8=False,
            media_roots=None, component_targets=None):
    for name in (QA_REPORT, REJECTED_EPISODES):
        shutil.copyfile(staging / name, prepared / name)
    stats = json.loads((staging / NORM_STATS).read_text())
    qa = json.loads((prepared / QA_REPORT).read_text())
    manifest = qa.get("bad_frames")
    if (staging / BAD_FRAMES).is_file() and json.loads((staging / BAD_FRAMES).read_text()) != manifest:
        raise ValueError("staged bad_frames.json disagrees with the QA report")
    if manifest is not None:
        atomic_json(prepared / BAD_FRAMES, manifest)
    representation = source["representations"]["action"]
    if source["name"] == r8.NAME and (representation != "eef8" or not refit_eef8 or manifest is None):
        raise ValueError("Set2 requires an explicit EEF8 publication with a clean-train destination refit")
    projection = ({"representation": "eef8", "eef8_contract": eef8_publication_contract(source),
                   "holdout_uuids": sorted(qa["holdout_uuids"])}
                  if representation == "eef8" else {})
    osc = "osc" in projection.get("eef8_contract", {})
    if osc:
        projection["split_manifest_sha256"] = stats["split_manifest_sha256"]
        if any(stats.get(key) != value for key, value in projection.items()) or manifest is None:
            raise ValueError("RoboCasa OSC publication requires the projected clean-train fit from PREPARE")
        projection["bad_frames_sha256"] = stats["bad_frames_sha256"]
        shutil.copyfile(staging / SPLIT_MANIFEST, prepared / SPLIT_MANIFEST)
    elif refit_eef8:
        stats.update(projection)
    contract = {"version": version, "camera_layout": source["camera_layout"], **media_fields(media_root, media_roots),
                "split_policy": LOGICAL_EPISODE_SPLIT, "image_encoding": {**IMAGE_ENCODING, "format": image_format},
                **projection}
    _, cameras = camera_contract(source["camera_layout"])
    with closing(connect_readonly(staging / "catalog.sqlite")) as original:
        report = completed_catalog_report(original, source["name"], camera=source["primary_camera"])
        if original.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("staged catalog failed SQLite quick_check")
        packs = [row[0] for row in original.execute("SELECT path FROM packs ORDER BY path")]
        targets = {} if component_targets is None else component_targets
        if not isinstance(targets, dict) or targets.keys() - set(packs) or (targets and media_roots is None):
            raise ValueError("component targets must be keyed by versioned Catalog pack paths")
        pack_records = [{"path": pack} for pack in packs]
        if media_roots is not None:
            for record in pack_records:
                path = record["path"]
                record["resolved_path"] = str(Path(path).resolve())
                if path in targets:
                    record["component_targets"] = targets[path]
        episodes = list(original.execute(
            "SELECT split,pack,key,uuid,task,length,status,json_extract(header, '$.metadata.camera_mapping') "
            "FROM episodes ORDER BY pack,key"))
        mapped_episodes = []
        camera_ids = {camera: set() for camera in cameras}
        for split, pack, key, uuid, task, length, _, encoded in episodes:
            mapping = episode_camera_mapping(encoded, cameras, uuid)
            mapped_episodes.append((EpisodeRef(source["name"], split, pack, key, uuid, task, length), mapping))
            for camera, physical in mapping.items():
                camera_ids[camera].add(physical)
        contract["camera_ids_by_view"] = {camera: sorted(ids) for camera, ids in camera_ids.items()}
        splits = {split: {"episodes": count, "frames": frames} for split, count, frames in original.execute(
            "SELECT split, COUNT(*), SUM(length) FROM episodes GROUP BY split")}
        receipt = {**contract, "status": "complete", "source_name": source["name"],
                   "packs": pack_records, "splits": splits, "destination": str(destination)}
        if manifest is not None:
            receipt["clean_train_frames"] = stats["frame_count"]
        if osc or refit_eef8:
            masks = check_logical_catalog(prepared, receipt, stats, (("train", pack) for pack in packs),
                                          ((split, pack, uuid, length, status, encoded, *((task,) if osc else ()))
                                           for split, pack, _, uuid, task, length, status, encoded in episodes))
            if not osc:
                stats = fit_eef8(original, source, stats, {uuid: steps for (_, uuid), steps in masks.items()}, prepared)
        catalog_signature = signature(published_source(source, destination))
        report.update(lmdb_version=version, split_policy=LOGICAL_EPISODE_SPLIT, publication_root=str(destination),
                      signature=catalog_signature)
        with closing(sqlite3.connect(prepared / "catalog.sqlite")) as filtered:
            original.backup(filtered)
            filtered.executemany("UPDATE metadata SET value=? WHERE key=?",
                                 [(json.dumps(report), "report"), (catalog_signature, "signature")])
            filtered.commit()
        atomic_json(prepared / "catalog.json", report)
    atomic_json(prepared / NORM_STATS, stats)
    atomic_json(prepared / VERSION_MARKER, {**contract, "schema": 1, "source": source["name"]})
    atomic_json(prepared / RECEIPT, receipt)
    with closing(CatalogEpisodes(published_source(source, prepared))) as dataset, \
            closing(make_adapter(source["adapter"], dataset.config)) as adapter:
        store = adapter.store
        for reference, mapping in mapped_episodes:
            if source["name"] == r8.NAME:
                record = store.get(Path(reference.path) / "index", reference.key)
                r8.verify_reference(record, reference)
            if adapter.read_metadata(reference)["metadata"]["camera_mapping"] != mapping:
                raise ValueError(f"{reference.uuid}: catalog camera mapping disagrees with the source metadata")
            storage_mapping = ({camera: f"rgb_{physical}" for camera, physical in mapping.items()}
                               if source["options"]["family"] == "behavior" else mapping)
            validate_camera_frames(store, Path(reference.path), reference.uuid, reference.length, storage_mapping, cameras)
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


def publish(staging, destination, media_root, image_format, *, dry_run=False, representation=None,
            media_roots=None, component_targets=None):
    source = yaml.safe_load((staging / "source.yaml").read_text())
    source = {key: value for key, value in source.items() if key not in ("normalization", "state_normalization")}
    version = json.loads((staging / NORM_STATS).read_text())["version"]
    if representation == "eef8":
        source["representations"] = {**source["representations"], "action": "eef8", "state": "eef8"}
    elif representation is not None:
        raise ValueError("explicit publication refitting supports only eef8")
    if (destination != destination.resolve() or destination.exists()
            or destination.parent.parent != BUCKET_ROOT or destination.parent.name != source["name"]
            or destination.name != version):
        raise ValueError("destination must be the new owned trajectory_cleaned/<source>/<version> directory")
    logical_media_roots(media_fields(media_root, media_roots), publication_root=BUCKET_ROOT, mounts=MEDIA_MOUNTS)
    extra = {} if media_roots is None and component_targets is None else {
        "media_roots": media_roots, "component_targets": component_targets,
    }
    with TemporaryDirectory(prefix="publish-filtered-", dir=staging.resolve().parent) as directory:
        prepared = Path(directory)
        receipt = prepare(staging, prepared, destination, source, media_root, image_format, version,
                          refit_eef8=representation == "eef8", **extra)
        if dry_run:
            return {**receipt, "status": "validated_not_published"}
        destination.mkdir(parents=True, exist_ok=False)
        files = []
        extra_sidecars = (name for name in (BAD_FRAMES, SPLIT_MANIFEST) if (prepared / name).is_file())
        for name in (VERSION_MARKER, *SIDECARS, *extra_sidecars, "catalog.sqlite", "catalog.json", "source.yaml"):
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
    media = parser.add_mutually_exclusive_group(required=True)
    media.add_argument("--media-root", type=Path)
    media.add_argument("--media-roots", type=Path, nargs="+")
    parser.add_argument("--component-targets", type=Path, help="JSON mapping Catalog pack paths to cross-root directory/data.mdb targets")
    parser.add_argument("--image-format", choices=("jpeg", "png"), required=True)
    parser.add_argument("--representation", choices=("eef8",), help="Publish EEF8 (refit train-only p1/p99 for joint FK)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    targets = json.loads(args.component_targets.read_text()) if args.component_targets else None
    receipt = publish(args.staging, args.destination, args.media_root, args.image_format, dry_run=args.dry_run,
                      representation=args.representation, media_roots=args.media_roots, component_targets=targets)
    print(json.dumps({key: receipt[key] for key in ("status", "version", "destination", "splits")}))


if __name__ == "__main__":
    main()
