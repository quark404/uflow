"""Stage a QA-filtered historical Catalog and native train statistics without copying media."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import shutil
import sqlite3

import numpy as np
import yaml

from juice.dataloader.trajectory.catalog import catalog_report, completed_catalog_report, connect_readonly
from juice.dataloader.trajectory.collection import collection_sources
from juice.dataloader.trajectory.common.conversion import (
    ROBOCASA_GRIPPER_TOLERANCE, ROBOCASA_OSC_SOURCES, robocasa_osc_coordinates, source_contract,
)
from juice.dataloader.trajectory.common.hwm import joint_fields
from juice.dataloader.trajectory.common.publication import (
    BAD_FRAMES, NORM_STATS, QA_REPORT, REJECTED_EPISODES, ROBOCASA_TARGET, ROBOCASA_TARGET_TASKS, SPLIT_MANIFEST,
    TRAJECTORY_PUBLICATION_ROOT, atomic_json, bad_frame_indices, bad_frames_digest, eef8_publication_contract,
    episode_camera_mapping, logical_media_roots, resolve_logical_media_pack, robocasa_task_key, usable_frame_mask,
)
from juice.dataloader.trajectory.common.representation import osc_eef8_normalization, target_joint_semantics
from juice.dataloader.trajectory.common.schema import EpisodeRef, make_adapter
from juice.dataloader.trajectory.common.storage import unpack_numeric
from juice.dataloader.trajectory.robomind2 import source as r8
from juice.dataloader.trajectory.sources import get_source
from juice.utils.mosaic import SINGLE_TOP
from scripts.data.trajectory.action_quality import ActionQuality, EpisodeValues, robocasa_osc_findings


SOURCES = ("abc130k", "horizon_shanghai_highcam", "horizon_shanghai_piper_x", "horizon_pnp",
           "robotwin2_clean_2500", *ROBOCASA_OSC_SOURCES, *r8.SOURCES)
ABC_SPLITS = {"train": 106165, "val": 1359}
SOURCE_CONFIGS = Path(__file__).resolve().parents[3] / "data" / "trajectory" / "sources"
OBSERVED = "observation/robot_state/joint_positions"
MAX_BAD_FRACTION = 0.05
MINIMUM_CLEAN_STEPS = 17


def source_config(name):
    profile = get_source(name)
    contract = source_contract(name)
    if name in ROBOCASA_OSC_SOURCES:
        return {"version": 1, "name": name, "adapter": "hwm_representation_lmdb", "primary_camera": "top",
                "camera_layout": SINGLE_TOP, "cameras": ["top"], "representations": robocasa_osc_coordinates(),
                "options": profile.options({"dataset_type": "robocasa"}, None)}
    if name == "abc130k":
        base = yaml.safe_load((SOURCE_CONFIGS / "abc130k.yaml").read_text())
        base.update(adapter="hwm_lmdb", options=profile.options(
            {"dataset_type": contract["family"], "setting_type": contract["setting"]}, None))
    elif name in r8.SOURCES:
        base = yaml.safe_load((SOURCE_CONFIGS / f"{name}.yaml").read_text())
    else:
        collection = "robotwin2_clean_2500.yaml" if name == "robotwin2_clean_2500" else "robotwin.yaml"
        _, (base,), _ = collection_sources(SOURCE_CONFIGS / collection, [name])
    return profile.represent({**base, "camera_layout": SINGLE_TOP, "cameras": ["top"],
                              "normalization": profile.native_normalization()},
                             action="joint", state="joint", calibration_provenance="pinned_hwm_urdf_source_base_native")


def native_quality(base):
    name = base["name"]
    if name in ROBOCASA_OSC_SOURCES:
        spec = {"xyz": [[0, 1, 2]], "quaternion": [[3, 4, 5, 6]], "unit_gripper": [[7]],
                "step_thresholds": {"xyz": [0.12, 0.30], "rotation": [1.0, 2.5]}}
        return ActionQuality({
            "action": {**osc_eef8_normalization(name), **spec},
            "state": {**osc_eef8_normalization(name, observed=True), **spec,
                      "unit_gripper_qa_tolerance": list(ROBOCASA_GRIPPER_TOLERANCE)},
        })
    contract = source_contract(name)
    fields, grippers = joint_fields(len(contract["joint_min_max"]), contract["family"])
    grip_bounds = (-0.10, 1.10) if name in ("abc130k", "robotwin2_clean_2500") else (-0.20, 0.20)
    policy = {
        "fields": list(fields),
        "joint": [list(range(start, stop)) for start, stop in zip((0, *(index + 1 for index in grippers)), grippers)],
        "encoder_gripper": [[index] for index in grippers],
        "bounds": {field: grip_bounds if index in grippers else (-2 * np.pi, 2 * np.pi)
                   for index, field in enumerate(fields)},
        "step_thresholds": {"joint": [0.55, 1.5]},
    }
    if name in r8.SOURCES:
        policy.pop("encoder_gripper")
        policy["unit_gripper"] = [[index] for index in grippers]
        policy["bounds"] = {field: (round(shift - scale, 4), round(shift + scale, 4))
                            for index, (field, (scale, shift)) in enumerate(zip(fields, contract["joint_min_max"]))
                            if index not in grippers}
    return ActionQuality({
        "action": {**policy, "semantics": base["normalization"]["semantics"]},
        "state": {**policy, "semantics": base["state_normalization"]["semantics"]},
    })


def group_packs(pack_frames, target_frames):
    group, frames = [], 0
    for pack, size in pack_frames:
        if group and frames + size > target_frames:
            yield tuple(group)
            group, frames = [], 0
        group.append(pack)
        frames += size
    if group:
        yield tuple(group)


def read_holdouts(paths):
    held = set()
    for path in paths:
        document = json.loads(path.read_text())
        if isinstance(document, list):
            identities = document
        elif "holdout_uuids" in document:
            identities = document["holdout_uuids"]
        elif "episodes" in document:
            identities = [row["uuid"] for row in document["episodes"]]
        elif "sources" in document:
            identities = [row["episode_id"] for entry in document["sources"].values()
                          for row in entry.get("validation_episodes", ())]
        elif "validation_episodes" in document:
            identities = [row["episode_id"] for row in document["validation_episodes"]]
        else:
            raise ValueError(f"{path}: expected a UUID list or a historical validation JSON")
        if not isinstance(identities, list) or any(not isinstance(identity, str) or not identity for identity in identities):
            raise ValueError(f"{path}: holdout UUIDs must be nonempty strings")
        held.update(identities)
    return held


def historical_packs(database, name):
    profile = r8.SOURCES.get(name)
    row_routes = profile is not None
    inventory = {path: (split, records) for path, split, records in database.execute(
        "SELECT path,split,records FROM packs ORDER BY path")}
    if not inventory or any(not Path(path).is_absolute() or split not in (("logical",) if row_routes else ("train", "val"))
                            for path, (split, _) in inventory.items()):
        raise ValueError(f"{name}: historical catalog requires absolute train/val pack paths")
    packs = {path: [] for path in inventory}
    excluded = defaultdict(dict)
    for pack, key, reason in database.execute("SELECT pack,key,reason FROM issues WHERE key IS NOT NULL"):
        if row_routes and (pack not in inventory or key in excluded[pack]):
            raise ValueError(f"{name}: duplicate or unknown index exclusion {pack}/{key}")
        excluded[pack][key] = reason
    seen, splits, groups = set(), Counter(), {}
    for row in database.execute(
            "SELECT id,split,pack,key,uuid,task,length,status,header FROM episodes ORDER BY pack,key"):
        pack, key = row["pack"], row["key"]
        if row["status"] != "ready":
            if row_routes:
                raise ValueError(f"{name}: unexpected nonready r8 row {pack}/{key}")
            excluded[pack][key] = None
            continue
        reference = EpisodeRef(name, *(row[column] for column in ("split", "pack", "key", "uuid", "task", "length")))
        if (pack not in packs or reference.split not in (("train", "val") if row_routes else (inventory[pack][0],))
                or (row_routes and key in excluded[pack]) or reference.uuid in seen
                or not reference.uuid or reference.length < 2):
            raise ValueError(f"{name}: invalid or duplicate ready episode {reference.uuid!r}")
        seen.add(reference.uuid)
        splits[reference.split] += 1
        excluded[pack].pop(key, None)
        metadata = json.loads(row["header"])["metadata"]
        if profile is not None and profile.group_by_source_uuid:
            group = metadata.get("source_uuid")
            if (not isinstance(group, str) or not group
                    or groups.setdefault(group, (reference.split, reference.task)) != (reference.split, reference.task)):
                raise ValueError(f"{name}: invalid source UUID group for {reference.uuid!r}")
        packs[pack].append((row["id"], reference, metadata))
    if not splits["train"] or (name == "abc130k" and splits != ABC_SPLITS) or (row_routes and not splits["val"]):
        raise ValueError(f"{name}: unexpected historical ready splits {dict(splits)}; expected {ABC_SPLITS if name == 'abc130k' else 'train'}")
    return inventory, packs, excluded, seen, dict(splits)


def native_values(adapter, reference, split, policy):
    fields = tuple(policy["fields"])
    try:
        episode = adapter.read_episode(reference)
        if reference.source in ROBOCASA_OSC_SOURCES:
            if (episode.action_fields, episode.action_semantics) != (fields, policy["semantics"]):
                raise ValueError("RoboCasa reader disagrees with the OSC EEF8 schema")
            observations = episode.observations
            action = np.where(episode.action_valid, episode.action_targets, np.nan)
            state = np.where(observations["robot/state_valid"], observations["robot/state"], np.nan)
            return EpisodeValues(reference.uuid, split, reference.length, action, state, True,
                                 robocasa_osc_findings(observations, reference.length)), None
        if reference.source == "robotwin2_clean_2500":
            if (episode.action_fields, episode.action_semantics) != (fields, policy["semantics"]):
                raise ValueError("Clean2500 reader disagrees with the destination-aligned joint schema")
            action = np.where(episode.action_valid, episode.action_targets, np.nan)
            state = np.where(episode.observations["robot/state_valid"], episode.observations["robot/state"], np.nan)
            return EpisodeValues(reference.uuid, split, reference.length, action, state, True), None
        semantics = "hwm_joint_target:joint:" + target_joint_semantics(reference.source, episode.action_semantics)
        if (episode.action_fields, semantics) != (fields, policy["semantics"]):
            raise ValueError("native reader joint fields or semantics disagree with the source contract")
        action = episode.action_targets
        state = episode.observations[OBSERVED].astype(np.float32, copy=False)
        if reference.source in r8.SOURCES:
            return EpisodeValues(reference.uuid, split, reference.length, action,
                                 r8.aperture(state, source=reference.source),
                                 unlabelled_initial_observation=True), None
    except (KeyError, ValueError) as error:
        empty = np.empty((0, len(fields)), dtype=np.float32)
        return EpisodeValues(reference.uuid, split, reference.length, empty, empty), str(error)
    return EpisodeValues(reference.uuid, split, reference.length, action, state), None


def make_scan_adapter(base):
    adapter = base["adapter"] if base["name"] in (*ROBOCASA_OSC_SOURCES, "robotwin2_clean_2500") else "hwm_lmdb"
    return make_adapter(adapter, base)


def scan_pack(path, rows, excluded, expected_records, base, policy, holdout, split_excluded=()):
    episodes, mappings, errors = [], [], {}
    osc = base["name"] in ROBOCASA_OSC_SOURCES
    native_profile = r8.SOURCES.get(base["name"])
    row_routes = native_profile is not None
    with closing(make_scan_adapter(base)) as adapter:
        with adapter.store.transaction(Path(path) / "index") as transaction, transaction.cursor() as cursor:
            found = {key.decode(errors="replace") for key, _ in cursor if key != b"__len__"}
            ready = {reference.key for _, reference, _ in rows}
            known = ready | set(excluded)
            if len(found) != expected_records or not known <= found or (not osc and found != known):
                raise ValueError(f"{path}: index keys differ from the historical ready and excluded catalog rows")
            if osc:
                for key in found - known:
                    record = unpack_numeric(transaction.get(key.encode()))
                    if record.get("error") or adapter.accepts(record):
                        raise ValueError(f"{path}: unaccounted RoboCasa index record {key!r}")
            if row_routes:
                for key, reason in excluded.items():
                    profile, _ = r8.route_record(unpack_numeric(transaction.get(key.encode())))
                    if profile == native_profile.setting or reason != f"other_profile:{profile}":
                        raise ValueError(f"{path}: r8 index exclusion disagrees with the raw profile for {key}")
            for _, reference, historical in rows:
                record = unpack_numeric(transaction.get(reference.key.encode()))
                if (record.get("error") or (record["uuid"], record["num_steps"]) !=
                        (reference.uuid, reference.length)):
                    raise ValueError(f"{path}: changed historical index record for {reference.key}")
                if osc and (not adapter.accepts(record) or record.get("task_name") != reference.task):
                    raise ValueError(f"{reference.uuid}: raw RoboCasa task or source membership differs from the catalog")
                if row_routes:
                    group = r8.verify_reference(record, reference)
                    if native_profile.group_by_source_uuid and historical.get("source_uuid") != group:
                        raise ValueError(f"{reference.uuid}: raw source UUID differs from the Catalog")
        for row_id, reference, historical in rows:
            if reference.uuid in split_excluded:
                continue
            header = adapter.read_metadata(reference)
            metadata = header["metadata"]
            mapping = episode_camera_mapping(json.dumps(metadata["camera_mapping"]), base["cameras"], reference.uuid)
            recorded = historical.get("camera_mapping")
            if row_routes:
                expected = {"source_uuid": metadata["source_uuid"]} if native_profile.group_by_source_uuid else {}
                if mapping != {"top": native_profile.camera} or historical not in (expected, metadata):
                    raise ValueError(f"{reference.uuid}: r8 camera mapping or header disagrees with the source")
                mappings.append((json.dumps(header), row_id))
            elif ((recorded is not None and recorded != mapping)
                    or historical["num_steps_per_shard"] != metadata["num_steps_per_shard"]):
                raise ValueError(f"{reference.uuid}: camera mapping or temporal sharding differs from the historical header")
            elif recorded is None:
                mappings.append((json.dumps(mapping), row_id))
            if policy is None:
                continue
            split = "holdout" if reference.split == "train" and reference.uuid in holdout else reference.split
            values, error = native_values(adapter, reference, split, policy)
            if error is not None:
                errors[reference.uuid] = error
            episodes.append(values)
    return episodes, mappings, errors


def accepted(quality, values):
    masks = bad_frame_indices(quality.inspect(values))
    return masks == {} or (masks is not None and usable_frame_mask(
        values.length, masks, MAX_BAD_FRACTION, MINIMUM_CLEAN_STEPS))


def select_holdout(name, version, quality, base, packs, held, scan):
    references = {ref.uuid: ref for rows in packs.values() for _, ref, _ in rows}
    official = {uuid for uuid, ref in references.items() if ref.split == "val"}
    if official:
        if conflicts := (held & references.keys()) - official:
            raise ValueError(f"{name}: {len(conflicts)} holdout UUIDs conflict with the official train split")
        return held | official, []
    with closing(make_scan_adapter(base)) as adapter:
        for uuid in sorted(held & references.keys()):
            values, _ = native_values(adapter, references[uuid], "holdout", quality.policy["action"])
            if accepted(quality, values):
                return held, []

    candidates = [values.identity for path in packs for values in scan(path, held)[0]
                  if values.split == "train" and accepted(quality, values)]
    if len(candidates) < 2:
        raise ValueError(f"{name}: need two QA-accepted episodes to split train and holdout")
    candidates.sort(key=lambda uuid: (hashlib.sha256(f"{name}/{version}/{uuid}".encode()).digest(), uuid))
    added = candidates[:max(1, min(130, len(candidates) // 100))]
    return held | set(added), added


def freeze_robocasa_split(name, version, target_catalog, packs, held):
    with closing(connect_readonly(target_catalog.resolve(strict=True))) as target:
        completed_catalog_report(target, ROBOCASA_TARGET, camera="top")
        target_tasks = {robocasa_task_key(task) for task, in target.execute(
            "SELECT DISTINCT task FROM episodes WHERE status='ready'")}
    if len(target_tasks) != ROBOCASA_TARGET_TASKS:
        raise ValueError("expected the complete RoboCasa target task inventory")
    references = {ref.uuid: ref for rows in packs.values() for _, ref, _ in rows}
    official = {uuid for uuid, ref in references.items() if ref.split == "val"}
    if official and (held & references.keys()) - official:
        raise ValueError("requested holdout conflicts with the official RoboCasa train split")
    held = held | official
    blocked = {uuid: task for uuid, ref in references.items() if ref.split == "train" and uuid not in held
               and (task := robocasa_task_key(ref.task)) in target_tasks}
    added = []
    if not held & references.keys():
        candidates = references.keys() - blocked.keys()
        if len(candidates) < 2:
            raise ValueError("RoboCasa task isolation leaves fewer than two episodes to split")
        ordered = sorted(candidates, key=lambda uuid: (hashlib.sha256(f"{name}/{version}/{uuid}".encode()).digest(), uuid))
        added = ordered[:max(1, min(130, len(ordered) // 100))]
        held.update(added)
    return {"schema": 1, "source": name, "version": version, "target_source": ROBOCASA_TARGET,
            "target_task_keys": sorted(target_tasks), "excluded_target_episodes": blocked,
            "holdout_uuids": sorted(held)}, held, added


def write_camera_mappings(database, mappings):
    database.executemany("UPDATE episodes SET header=json_set(header,'$.metadata.camera_mapping',json(?)) WHERE id=?",
                         mappings)


def write_staged_catalog(original, path, base, held, rejected, mappings):
    with closing(sqlite3.connect(path)) as database, database:
        original.backup(database)
        database.execute("DELETE FROM episodes WHERE status != 'ready'")
        database.executemany("DELETE FROM episodes WHERE uuid=?", ((uuid,) for uuid in rejected))
        database.executemany("UPDATE episodes SET split='val' WHERE uuid=? AND split='train'", ((uuid,) for uuid in held))
        if base["name"] in r8.SOURCES:
            database.executemany("UPDATE episodes SET header=? WHERE id=?", mappings)
        else:
            write_camera_mappings(database, mappings)
        database.execute("DELETE FROM packs WHERE path NOT IN (SELECT DISTINCT pack FROM episodes)")
        database.execute("DELETE FROM issues")
        report = catalog_report(database)
        for split, total, frames, tasks in database.execute(
                "SELECT split,COUNT(*),SUM(length),COUNT(DISTINCT task) FROM episodes GROUP BY split"):
            report["splits"].setdefault(split, {}).update(eligible_episodes=total, timesteps=frames, task_names=tasks)
        if base["name"] in r8.SOURCES:
            report["physical_packs"] = report["splits"].pop("logical")
            report["native_manifest_sha256"] = source_contract(base["name"])["r8"]["manifest_sha256"]
        report.update(source=base["name"], primary_camera=base["primary_camera"], status="complete", storage="hwm_lmdb",
                      validation="all_ready_episodes_native_action_and_state", all_action_shards_validated=True)
        database.execute("UPDATE metadata SET value=? WHERE key='report'", (json.dumps(report),))
    return report


def prepare(source, catalog, staging, version, *, media_roots, target_frames=25_000_000, holdout_files=(), workers=4,
            catalog_only=False, target_catalog=None):
    if source not in SOURCES or not version or Path(version).name != version or version in (".", ".."):
        raise ValueError("select a supported source and a single version directory name")
    if target_frames < 1 or workers < 1:
        raise ValueError("target frames and workers must be positive")
    if catalog_only and holdout_files:
        raise ValueError("catalog-only backfill does not change splits or take holdout files")
    osc = source in ROBOCASA_OSC_SOURCES
    row_routes = source in r8.SOURCES
    if row_routes and (holdout_files or catalog_only):
        raise ValueError("RoboMind2 r8 requires full QA with the official row-level split")
    if osc != (target_catalog is not None) or (osc and catalog_only):
        raise ValueError("RoboCasa OSC staging requires --target-catalog and a full QA pass")
    catalog, staging = catalog.resolve(), staging.resolve()
    if staging.is_relative_to("/horizon-bucket") or staging.exists():
        raise ValueError("staging must be a new non-Bucket directory")
    scratch = Path(os.environ.get("TMPDIR") or Path.home() / "uflow-scratch" / "dev-tmp")
    scratch.mkdir(parents=True, exist_ok=True)
    base = source_config(source)
    quality = native_quality(base)
    media = logical_media_roots({"media_roots": list(map(str, media_roots)), "media_roots_version": 1},
                                publication_root=TRAJECTORY_PUBLICATION_ROOT)
    with closing(connect_readonly(catalog)) as original:
        historical = completed_catalog_report(original, source, camera=base["primary_camera"])
        if row_routes and historical.get("native_manifest_sha256") != source_contract(source)["r8"]["manifest_sha256"]:
            raise ValueError("RoboMind2 requires the Catalog from the pinned r8 manifest")
        inventory, packs, excluded, identities, splits = historical_packs(original, source)
        if row_routes and splits != {split: historical["official_splits"][native]["sequences"]
                                     for native, split in r8.SPLITS.items()}:
            raise ValueError("RoboMind2 Catalog sequence counts differ from the frozen official splits")
        component_targets = {}
        for path in packs:
            _, targets, _ = resolve_logical_media_pack(staging, Path(path), *media)
            if targets:
                component_targets[path] = targets
        sizes = [(path, sum(ref.length for _, ref, _ in rows)) for path, rows in packs.items()]
        groups = list(group_packs(sizes, target_frames))
        if catalog_only:
            mappings = []
            for path, rows in packs.items():
                _, patches, _ = scan_pack(path, rows, excluded.get(path, {}), inventory[path][1], base, None, ())
                mappings.extend(patches)
            staging.mkdir(parents=True, exist_ok=False)
            with closing(sqlite3.connect(staging / "catalog.sqlite")) as output, output:
                original.backup(output)
                write_camera_mappings(output, mappings)
            return {"source": source, "catalog": str(staging / "catalog.sqlite"), "splits": splits,
                    "backfilled_episodes": len(mappings)}
        width = len(quality.policy["action"]["fields"])
        spool_bytes = sum(size for _, size in sizes) * width * np.dtype(np.float32).itemsize * 3
        if shutil.disk_usage(scratch).free < spool_bytes + 512 * 1024**2:
            raise OSError(f"{source}: exact p1/p99 needs {spool_bytes / 1024**3:.2f} GiB plus staging overhead")

        split_excluded = {}

        def scan(path, held):
            return scan_pack(path, packs[path], excluded.get(path, {}), inventory[path][1], base,
                             quality.policy["action"], held, split_excluded)

        held = read_holdouts(holdout_files)
        if osc:
            split_manifest, held, added = freeze_robocasa_split(source, version, target_catalog, packs, held)
            split_excluded = split_manifest["excluded_target_episodes"]
            staging.mkdir(parents=True, exist_ok=False)
            atomic_json(staging / SPLIT_MANIFEST, split_manifest)
        else:
            held, added = select_holdout(source, version, quality, base, packs, held, scan)
        mappings, read_errors = [], {}

        def shards(pool):
            for group in groups:
                yield read_group(pool, iter(group))

        def read_group(pool, paths):
            while batch := tuple(islice(paths, workers)):
                for values, patches, errors in pool.map(lambda path: scan(path, held), batch):
                    mappings.extend(patches)
                    read_errors.update(errors)
                    yield from values

        with ThreadPoolExecutor(max_workers=workers) as pool:
            qa, stats = quality.audit_and_fit_shards(shards(pool), source=source, version=version, scratch=scratch,
                                                    max_bad_fraction=MAX_BAD_FRACTION,
                                                    minimum_clean_steps=MINIMUM_CLEAN_STEPS,
                                                    exclude_initial_destination=row_routes)
        rejected = set(qa["rejected_episodes"])
        if not (held & identities) - rejected:
            raise ValueError(f"{source}: no QA-accepted validation episodes; official splits were not changed")
        for uuid, error in read_errors.items():
            qa["findings"][uuid].append({"code": "native_read_error", "level": "fail", "detail": error})
        qa.update(historical_catalog=str(catalog), historical_ready_splits=splits, physical_packs=len(packs),
                  shard_count=len(groups), target_frames=target_frames, holdout_uuids=sorted(held),
                  holdout_not_in_ready_catalog=sorted(held - identities), holdout_rejected_by_qa=sorted(held & rejected),
                  added_release_holdout_uuids=sorted(added), accepted_holdout_episodes=len((held & identities) - rejected))
        if osc:
            projection = {"representation": "eef8", "eef8_contract": eef8_publication_contract(base),
                          "holdout_uuids": sorted(held), "split_manifest_sha256": bad_frames_digest(split_manifest)}
            stats.update(projection)
            qa.update(split_manifest_sha256=projection["split_manifest_sha256"],
                      excluded_target_episodes=len(split_excluded),
                      robocasa_failures_by_reason=dict(Counter(
                          issue["code"] for findings in qa["findings"].values() for issue in findings
                          if issue["level"] == "fail" and issue["code"].startswith("robocasa_"))),
                      robocasa_drift_breakdown=dict(Counter(
                          "+".join(issue["exceeded"]) for findings in qa["findings"].values() for issue in findings
                          if issue["code"] == "robocasa_base_drift")))
        else:
            staging.mkdir(parents=True, exist_ok=False)
        staged_catalog = staging / "catalog.sqlite"
        report = write_staged_catalog(original, staged_catalog, base, held & identities,
                                      rejected | split_excluded.keys(), mappings)
        with closing(connect_readonly(staged_catalog)) as filtered:
            pack_paths = {path for path, in filtered.execute("SELECT path FROM packs")}
    atomic_json(staging / "component_targets.json",
                {path: targets for path, targets in component_targets.items() if path in pack_paths})
    for file, value in (("catalog.json", report), (QA_REPORT, qa), (BAD_FRAMES, qa["bad_frames"]),
                        (REJECTED_EPISODES, qa["rejected_episodes"]), (NORM_STATS, stats)):
        atomic_json(staging / file, value)
    base["catalog"] = str(staged_catalog)
    for field in ("normalization", "state_normalization"):
        base.pop(field, None)
    with (staging / "source.yaml").open("x") as stream:
        yaml.safe_dump(base, stream, sort_keys=False)
    return {"source": source, "version": version, "staging": str(staging), "shards": len(groups),
            "accepted_episodes": qa["accepted_episodes"], "validation_episodes": qa["accepted_holdout_episodes"],
            "rejected_episodes": len(rejected), "clean_train_frames": stats["frame_count"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=SOURCES, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--staging", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--media-roots", type=Path, nargs="+", required=True,
                        help="approved Bucket roots; persist observed cross-root targets for publication")
    parser.add_argument("--target-frames", type=int, default=25_000_000,
                        help="whole-pack frame target per QA shard; an oversized pack runs alone")
    parser.add_argument("--workers", type=int, default=4, help="maximum concurrent pack readers")
    parser.add_argument("--catalog-only", action="store_true",
                        help="clone the historical Catalog and backfill metadata only; do not run QA or change splits")
    parser.add_argument("--holdout-file", type=Path, action="append", default=[],
                        help="historical validation JSON (repeatable); official Catalog splits take precedence")
    parser.add_argument("--target-catalog", type=Path, help="complete robocasa_target Catalog for task isolation")
    args = parser.parse_args(argv)
    print(json.dumps(prepare(args.source, args.catalog, args.staging, args.version, media_roots=args.media_roots,
                             target_frames=args.target_frames, holdout_files=args.holdout_file, workers=args.workers,
                             catalog_only=args.catalog_only, target_catalog=args.target_catalog)))


if __name__ == "__main__":
    main()
