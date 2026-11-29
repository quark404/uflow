"""Task-independent inventories; resumable scans, immutable published snapshots."""

from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, closing, nullcontext
from contextvars import copy_context
from copy import copy
from datetime import datetime
import fcntl
import glob
import hashlib
import json
import os
from pathlib import Path
import sqlite3

import numpy as np
import yaml

from juice.dataloader.common.lmdb_reader import unpack
from juice.dataloader.common.profiling import captured_data_call, data_phase, merge_data_timings
from juice.dataloader.common.trajectory_cache_io import read_index_connection, row_values
from juice.dataloader.trajectory.common.publication import (
    LOGICAL_EPISODE_SPLIT, NORM_STATS, PHYSICAL_PACK_SPLIT, VERSION_MARKER, check_logical_catalog,
    check_publication_packs, eef8_publication_contract, read_publication, validate_camera_frames,
)
from juice.utils.mosaic import SINGLE_TOP, T_MOSAIC, camera_contract
from juice.dataloader.trajectory.abc130k import dataset as abc130k
from juice.dataloader.trajectory.common import hwm
from juice.dataloader.trajectory.common.schema import EpisodeRef, EpisodeWindow, make_adapter, validate_holdout_entries
from juice.dataloader.trajectory.source_bundle import RAW_CLEAN_ADAPTER, RAW_CLEAN_REPRESENTATION


def load_source_config(path, *, publications=None):
    from juice.dataloader.trajectory.source_bundle import validate_source_cameras, validate_source_layout

    config = dict(path) if isinstance(path, dict) else yaml.safe_load(Path(path).read_text())
    fields = {"version", "name", "adapter", "splits", "primary_camera", "catalog", "normalization", "options",
              "annotations", "action_conversion", "episode_manifest", "representations", "state_normalization",
              "task_index", "validation_episodes", "cameras", "excluded_packs", "camera_layout", "publication_root",
              "split_policy", "norm_stats"}
    if not isinstance(config, dict) or config.get("version") != 1 or set(config) - fields:
        raise ValueError("source-only config requires version=1; task/horizon settings belong in task config")
    if config.get("adapter") not in ("abc130k_lmdb", "hwm_lmdb", "hwm_representation_lmdb",
                                     RAW_CLEAN_ADAPTER, RAW_CLEAN_REPRESENTATION):
        raise ValueError("unsupported trajectory catalog adapter")
    if config.get("options", {}).get("identity_policy", "uuid") not in ("uuid", "pack_uuid"):
        raise ValueError("identity_policy must be uuid or pack_uuid")
    if config.get("adapter") == "abc130k_lmdb" and config.get("options", {}).get("identity_policy", "uuid") != "uuid":
        raise ValueError("pack_uuid identity is only supported for HWM")
    for key in ("name", "primary_camera", "catalog"):
        if not isinstance(config.get(key), str) or not config[key]:
            raise ValueError(f"source config requires {key}")
    if "task_index" in config:
        value = config["task_index"]
        if not isinstance(value, str) or not Path(value).is_absolute() or not Path(value).match("tasks*.sqlite"):
            raise ValueError("task_index must be an absolute tasks*.sqlite file path")
    if "validation_episodes" in config:
        validate_holdout_entries(config["validation_episodes"], config["name"])
    if "cameras" in config:
        validate_source_cameras(config["cameras"], config["name"])
    validate_source_layout(config)
    if config["adapter"] in (RAW_CLEAN_ADAPTER, RAW_CLEAN_REPRESENTATION) and (
            config["name"] != "robotwin2_clean_2500" or config.get("camera_layout") != "t_mosaic_3view"):
        raise ValueError("the Clean2500 raw adapter requires t_mosaic_3view")
    if config.get("excluded_packs") and config.get("episode_manifest") is not None:
        raise ValueError("excluded_packs and episode_manifest cannot both select catalog rows")
    if not isinstance(config.get("splits"), dict) or not config["splits"]:
        raise ValueError("explicit split roots required")
    split_policy = config.get("split_policy", PHYSICAL_PACK_SPLIT)
    if split_policy not in (PHYSICAL_PACK_SPLIT, LOGICAL_EPISODE_SPLIT):
        raise ValueError("unsupported trajectory split policy")
    if split_policy == LOGICAL_EPISODE_SPLIT:
        coordinates = config.get("representations", {})
        if ("publication_root" not in config or config["splits"] != {"train": None, "val": None}
                or set(config) & {"validation_episodes", "excluded_packs", "episode_manifest"}
                or config.get("options", {}).get("identity_policy", "uuid") != "uuid"
                or config["adapter"] != "hwm_representation_lmdb"
                or coordinates.get("action") not in ("joint", "eef8") or coordinates.get("action") != coordinates.get("state")):
            raise ValueError("logical publication requires catalog-only train/val splits and matching joint or EEF8 action/state")
    elif "norm_stats" in config:
        raise ValueError("explicit norm_stats requires a logical episode publication")
    roots = []
    for split, root in config["splits"].items():
        if split_policy == LOGICAL_EPISODE_SPLIT:
            continue
        if isinstance(root, dict) and config["adapter"] != "abc130k_lmdb":
            if split not in ("train", "val", "test") or set(root) - {"patterns", "exclude_patterns"}:
                raise ValueError("invalid split pack selection")
            if not isinstance(root.get("patterns"), list) or not root["patterns"]:
                raise ValueError("explicit pack patterns required")
            for pattern in root["patterns"] + root.get("exclude_patterns", []):
                if not isinstance(pattern, str) or not Path(pattern).is_absolute() or "**" in pattern:
                    raise ValueError("pack patterns must be absolute and non-recursive")
            for pattern in root["patterns"]:
                if any(part in {"train", "val", "test"} - {split} for part in Path(pattern).parts):
                    raise ValueError("split root disagrees with physical train/val/test path")
            continue
        path = Path(root)
        if split not in ("train", "val", "test") or not path.is_absolute() or not path.is_dir():
            raise ValueError("each split needs an existing absolute root")
        if any(part in {"train", "val", "test"} - {split} for part in path.parts + path.resolve().parts):
            raise ValueError("split root disagrees with physical train/val/test path")
        roots.append(path.resolve())
    if len(set(roots)) != len(roots):
        raise ValueError("split roots must be distinct")
    if "publication_root" in config:
        root = Path(config["publication_root"])
        if (not root.is_absolute() or "camera_layout" not in config or config.get("validation_episodes")
                or config.get("action_conversion") is not None
                or config["adapter"] not in ("hwm_lmdb", "hwm_representation_lmdb")):
            raise ValueError("versioned LMDB requires an absolute publication_root and declared layout")
        receipt, stats = read_publication(root, config["name"], config["camera_layout"])
        if publications is not None:
            publications[str(root)] = receipt, stats
        if receipt.get("split_policy", PHYSICAL_PACK_SPLIT) != split_policy:
            raise ValueError("source split policy does not match the publication")
        if split_policy == LOGICAL_EPISODE_SPLIT:
            if config.get("norm_stats") != str(root / NORM_STATS):
                raise ValueError("logical publication must explicitly reference its own norm_stats.json")
            if Path(config["catalog"]) != root / "catalog.sqlite":
                raise ValueError("logical publication must reference its own filtered catalog.sqlite")
            if (coordinates["action"] != receipt.get("representation", "joint")
                    or (coordinates["action"] == "eef8" and eef8_publication_contract(config) != receipt["eef8_contract"])):
                raise ValueError("source representation, FK or TCP disagrees with the publication")
            if coordinates["action"] == "eef8":
                from juice.dataloader.trajectory.common.representation import (
                    osc_eef8_normalization, representation_normalization,
                )
                from juice.dataloader.trajectory.sources import get_source

                native_semantics = get_source(config["name"]).native_semantics
                for kind in ("action", "state"):
                    expected = (osc_eef8_normalization(config["name"], observed=kind == "state")
                                if "osc" in coordinates else representation_normalization(
                                    config["name"], "eef8", native_semantics, observed=kind == "state"))
                    fitted = stats[f"{kind}_stats"]["normalization"]
                    if any(fitted[key] != expected[key] for key in ("mode", "fields", "semantics")):
                        raise ValueError(f"{kind}: published EEF8 normalization fields or semantics disagree")
            config["normalization"] = stats["action_stats"]["normalization"]
            config["state_normalization"] = stats["state_stats"]["normalization"]
            return config
        if config["name"] == "robotwin2_clean_2500" and config["adapter"] == "hwm_lmdb":
            from juice.dataloader.trajectory.sources import get_source

            config["normalization"] = stats["action_stats"]["normalization"]
            config = get_source(config["name"]).represent(
                config, action="joint", state="joint", calibration_provenance="native_clean2500_joints")
        for kind, field in (("action", "normalization"), ("state", "state_normalization")):
            if field not in config:
                continue
            representation = config.get("representations", {}).get(kind, "joint")
            if representation == "joint":
                policy = stats[f"{kind}_stats"]["normalization"]
                if config["adapter"] == "hwm_representation_lmdb":
                    if policy["fields"] != config[field]["fields"]:
                        raise ValueError(f"{kind}: published normalization fields disagree with the representation")
                    policy = {**policy, "semantics": config[field]["semantics"]}
                config[field] = policy
    return config


def signature(config):
    # Catalogs index native metadata; task signatures/checkpoints separately pin conversion.
    identity = {key: config[key] for key in ("version", "name", "adapter", "splits", "primary_camera")}
    if identity["adapter"] == "hwm_representation_lmdb":
        identity["adapter"] = "hwm_lmdb"
    if identity["adapter"] == RAW_CLEAN_REPRESENTATION:
        identity["adapter"] = RAW_CLEAN_ADAPTER
    if "options" in config:
        identity["options"] = config["options"]
    if "publication_root" in config or config.get("camera_layout") == T_MOSAIC:
        identity.update(camera_layout=config["camera_layout"], publication_root=config.get("publication_root"))
    if config.get("split_policy") == LOGICAL_EPISODE_SPLIT:
        identity["split_policy"] = LOGICAL_EPISODE_SPLIT
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def discover_packs(config):
    if config.get("split_policy") == LOGICAL_EPISODE_SPLIT:
        raise ValueError("logical publication requires a prefiltered episode catalog; do not rescan media as physical splits")
    paths = []
    for split, root in sorted(config["splits"].items()):
        if isinstance(root, dict):
            excluded = {Path(path).resolve() for pattern in root.get("exclude_patterns", []) for path in glob.glob(pattern)}
            found = sorted({Path(path).resolve() for pattern in root["patterns"] for path in glob.glob(pattern)
                            if Path(path).is_dir()} - excluded)
        else:
            found = sorted(path for path in Path(root).glob("*/*") if path.is_dir())
        if not found:
            raise ValueError(f"no packs discovered for {split}")
        for path in found:
            resolved = path.resolve()
            if not isinstance(root, dict) and not resolved.is_relative_to(Path(root).resolve()):
                raise ValueError("pack symlink escapes its split root")
            if any(part in {"train", "val", "test"} - {split} for part in resolved.parts):
                raise ValueError("pack path crosses the declared split")
            paths.append((split, resolved))
    if len({str(path) for _, path in paths}) != len(paths):
        raise ValueError("same physical pack selected more than once")
    if "publication_root" not in config:
        verify_publication(config, paths)
    return paths


def verify_publication(config, paths, report=None, *, episodes=None, bad_frames=None, publication=None):
    root = config.get("publication_root")
    if root is None:
        if ((report is not None and report.get("lmdb_version"))
                or any((path / VERSION_MARKER).is_file()
                       for path in {Path(pack).parents[2] for _, pack in (row_values(row, "split", "path") for row in paths)
                                    if Path(pack).parent.parent.name == "packs"
                                    and Path(pack).parent.name in ("train", "val", "test")})):
            raise ValueError("versioned LMDB requires publication_root and a complete PUBLISHED.json")
        return None
    receipt, stats = publication if publication is not None else read_publication(
        root, config["name"], config["camera_layout"])
    split_policy = receipt.get("split_policy", PHYSICAL_PACK_SPLIT)
    if report is not None and receipt["version"] != report.get("lmdb_version"):
        raise ValueError("catalog does not match the published LMDB version; rebuild the index")
    if split_policy == LOGICAL_EPISODE_SPLIT:
        if episodes is None or report is None or report.get("split_policy") != split_policy:
            raise ValueError("logical publication requires its filtered episode catalog")
        masked = check_logical_catalog(Path(root), receipt, stats, paths, episodes)
        if bad_frames is not None:
            bad_frames.update(masked)
        if "bad_frames_sha256" in stats:
            receipt["bad_frames_sha256"] = stats["bad_frames_sha256"]
    else:
        check_publication_packs(Path(root).resolve(), receipt, paths)
    return receipt


def is_immutable_pack(path):
    normalized = Path(os.path.normpath(path))
    return normalized.is_absolute() and normalized.is_relative_to("/horizon-bucket")


def writable_output(path):
    path = Path(path).absolute()
    if path.resolve().is_relative_to(Path("/horizon-bucket")):
        raise ValueError("catalog outputs must not be written into the read-only bucket")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def connect_readonly(path, *, check_same_thread=True):
    connection = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro&immutable=1", uri=True,
                                 check_same_thread=check_same_thread)
    connection.row_factory = sqlite3.Row
    return connection


def completed_catalog_report(connection, source, *, merged=False, camera=None):
    query = "SELECT value FROM metadata WHERE key='report'"
    row = (connection.execute(query + " AND source=?", (source,)) if merged
           else connection.execute(query)).fetchone()
    if row is None:
        raise ValueError(f"{source}: catalog has not completed scanning")
    report = json.loads(row["value"] if isinstance(row, dict) else row[0])
    if report.get("source") != source:
        raise ValueError(f"{source}: catalog source differs from the selected dataset")
    if camera is not None and report.get("primary_camera", camera) != camera:
        raise ValueError(f"{source}: catalog camera differs from the selected dataset")
    if report["pack_failures"] or report.get("status") != "complete":
        raise ValueError(f"{source}: catalog has failed packs or is incomplete; rescan before loading")
    return report


def exclude_catalog_packs(rows, excluded, pack_column):
    found = set()
    for row in rows:
        if row[pack_column] in excluded:
            found.add(row[pack_column])
        else:
            yield row
    if missing := excluded - found:
        raise ValueError(f"excluded pack is not in the ready train catalog: {min(missing)}")


def initialize(connection, config):
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS packs (
            path TEXT PRIMARY KEY, split TEXT NOT NULL, fingerprint TEXT NOT NULL,
            status TEXT NOT NULL, records INTEGER NOT NULL, declared INTEGER, error TEXT);
        CREATE TABLE IF NOT EXISTS episodes (
            id INTEGER PRIMARY KEY, pack TEXT NOT NULL, split TEXT NOT NULL,
            key TEXT NOT NULL, uuid TEXT NOT NULL, task TEXT NOT NULL, length INTEGER NOT NULL,
            header TEXT NOT NULL, status TEXT NOT NULL, UNIQUE(pack, key));
        CREATE INDEX IF NOT EXISTS episode_identity ON episodes(uuid);
        CREATE INDEX IF NOT EXISTS episode_selection ON episodes(split, status);
        CREATE TABLE IF NOT EXISTS issues (pack TEXT NOT NULL, key TEXT, reason TEXT NOT NULL);
    """)
    connection.execute("INSERT OR REPLACE INTO metadata VALUES ('signature', ?)", (signature(config),))
    connection.commit()


def scan_pack(connection, config, split, path):
    adapter = make_adapter(config["adapter"], config)
    total, declared = 0, None
    has_image_store = (path / "image" / "data.mdb").is_file()
    actual_records = config["adapter"] != "abc130k_lmdb" and config.get("options", {}).get("index_length_policy") == "actual_records"
    layout, cameras = camera_contract(config.get("camera_layout", SINGLE_TOP))
    check_views = layout == T_MOSAIC or "publication_root" in config
    try:
        with adapter.store.environment(path / "index").begin() as transaction:
            payload = transaction.get(b"__len__")
            if payload is not None:
                if actual_records and len(payload) <= 20 and payload.isdigit():
                    declared = int(payload)
                else:
                    declared = unpack(payload)
                if type(declared) is not int or declared < 0:
                    raise ValueError("index declared length must be a nonnegative integer")
            for key, payload in transaction.cursor():
                if key == b"__len__":
                    continue
                total += 1
                key_text = key.decode("utf-8", errors="replace")
                try:
                    record = unpack(payload)
                    if not isinstance(record, dict):
                        raise ValueError("index record is not a mapping")
                    if record.get("error", False):
                        raise ValueError("source_error_flag")
                    if hasattr(adapter, "accepts") and not adapter.accepts(record):
                        continue
                    identity, length = record.get("uuid"), record.get("num_steps")
                    if not isinstance(identity, str) or not identity or type(length) is not int or length < 2:
                        raise ValueError("invalid_identity_or_short_episode")
                    task = record.get("task_name", record.get("task", ""))
                    if not isinstance(task, str):
                        raise ValueError("invalid_task_name")
                    reference = EpisodeRef(config["name"], split, str(path), key_text, identity, task, length)
                    header = adapter.read_metadata(reference)
                    task = task or header["metadata"].get("task_name", "")
                    if config["primary_camera"] not in header["cameras"]:
                        raise ValueError("missing_primary_camera")
                    if not has_image_store:
                        raise ValueError("missing_image_store")
                    if check_views:
                        if not set(cameras) <= set(header["cameras"]):
                            raise ValueError(f"{identity}: missing required cameras {sorted(set(cameras) - set(header['cameras']))}")
                        validate_camera_frames(adapter.store, path, identity, length,
                                               header["metadata"]["camera_mapping"], cameras)
                    connection.execute("""INSERT INTO episodes
                        (pack, split, key, uuid, task, length, header, status) VALUES (?,?,?,?,?,?,?, 'ready')""",
                        (str(path), split, key_text, identity, task, length, json.dumps(header, ensure_ascii=False)))
                except Exception as error:
                    connection.execute("INSERT INTO issues VALUES (?,?,?)", (str(path), key_text, str(error)[:2000]))
        if not actual_records and (type(declared) is not int or declared != total):
            raise ValueError(f"index length mismatch: declared={declared!r}, actual={total}")
        return "empty" if not total else "scanned", total, declared, None
    finally:
        adapter.close()


def catalog_report(connection):
    splits = {}
    for split, in connection.execute("SELECT DISTINCT split FROM packs ORDER BY split"):
        row = connection.execute("""SELECT COUNT(*), COALESCE(SUM(length),0), COUNT(DISTINCT task)
            FROM episodes WHERE split=? AND status='ready'""", (split,)).fetchone()
        statuses = dict(connection.execute("SELECT status,COUNT(*) FROM packs WHERE split=? GROUP BY status", (split,)))
        splits[split] = {"packs": sum(statuses.values()), "pack_statuses": statuses,
                         "eligible_episodes": row[0], "timesteps": row[1], "task_names": row[2],
                         "index_records": connection.execute("SELECT COALESCE(SUM(records),0) FROM packs WHERE split=?", (split,)).fetchone()[0]}
    return {"checked_at": datetime.now().astimezone().isoformat(), "splits": splits,
            "duplicate_uuid_rows_excluded": connection.execute("SELECT COUNT(*) FROM episodes WHERE status='duplicate_uuid'").fetchone()[0],
            "episode_issues": connection.execute("SELECT COUNT(*) FROM issues WHERE key IS NOT NULL").fetchone()[0],
            "episode_issue_examples": [dict(zip(("pack", "key", "reason"), row)) for row in connection.execute(
                "SELECT pack,key,reason FROM issues WHERE key IS NOT NULL ORDER BY pack,key LIMIT 20")],
            "pack_failures": connection.execute("SELECT COUNT(*) FROM packs WHERE status='failed'").fetchone()[0],
            "index_length_warnings": connection.execute(
                "SELECT COUNT(*) FROM packs WHERE status != 'failed' AND (declared IS NULL OR declared != records)").fetchone()[0],
            "index_length_warning_examples": [dict(zip(("path", "declared", "actual_records"), row))
                for row in connection.execute(
                    "SELECT path,declared,records FROM packs WHERE status != 'failed' AND (declared IS NULL OR declared != records) ORDER BY path LIMIT 20")],
            "validation": "all_index_records_and_episode_headers_only",
            "all_action_shards_validated": False, "all_images_decoded": False,
            "task_windows_generated": False, "model_training_run": False,
            "duplicate_policy": "exclude_all_repeated_uuid_rows_across_and_within_splits_not_content_dedup"}


def scan_job(config, split, path):
    with closing(sqlite3.connect(":memory:")) as connection:
        initialize(connection, config)
        try:
            status, total, declared, error = scan_pack(connection, config, split, path)
        except Exception as failure:
            return "failed", 0, None, str(failure)[:2000], [], [(str(path), None, str(failure)[:2000])]
        rows = connection.execute("SELECT pack,split,key,uuid,task,length,header,status FROM episodes").fetchall()
        issues = connection.execute("SELECT pack,key,reason FROM issues").fetchall()
        return status, total, declared, error, rows, issues


def scan_catalog(config_path, work_dir, workers=4):
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("workers must be between 1 and 8")
    config = load_source_config(config_path)
    if config["adapter"] in (RAW_CLEAN_ADAPTER, RAW_CLEAN_REPRESENTATION):
        raise ValueError("use bundle index-raw for Clean2500 Parquet and video catalogs")
    requested_workers = workers
    if config.get("options", {}).get("instruction_paths"):
        workers = 1
    output = writable_output(config["catalog"])
    work = writable_output(Path(work_dir) / "scan.sqlite")
    if output.resolve() == work.resolve():
        raise ValueError("published catalog and resumable work database must be separate")
    with work.with_suffix(".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with closing(sqlite3.connect(work)) as connection:
            initialize(connection, config)
            work.with_name("progress.json").write_text(json.dumps({"stage": "discovering_packs", "workers": workers}) + "\n")
            paths = discover_packs(config)
            publication = verify_publication(config, paths) if "publication_root" in config else None
            fingerprint = publication["version"] if publication else (
                T_MOSAIC if config.get("camera_layout") == T_MOSAIC else "")
            selected = {str(path) for _, path in paths}
            for path, in connection.execute("SELECT path FROM packs").fetchall():
                if path not in selected:
                    for table in ("episodes", "issues"):
                        connection.execute(f"DELETE FROM {table} WHERE pack=?", (path,))
                    connection.execute("DELETE FROM packs WHERE path=?", (path,))
            connection.commit()
            completed, reused = 0, 0
            iterator, pending = iter(paths), {}
            with ThreadPoolExecutor(max_workers=workers) as pool:
                exhausted = False
                while pending or not exhausted:
                    while not exhausted and len(pending) < workers * 2:
                        selection = next(iterator, None)
                        if selection is None:
                            exhausted = True
                            break
                        split, path = selection
                        previous = connection.execute("SELECT split,status,fingerprint FROM packs WHERE path=?", (str(path),)).fetchone()
                        if previous is not None and previous[0] == split and previous[1] in ("scanned", "empty") and previous[2] == fingerprint:
                            completed += 1
                            reused += 1
                        else:
                            pending[pool.submit(scan_job, config, split, path)] = (split, path)
                    if pending:
                        done, _ = wait(pending, return_when=FIRST_COMPLETED)
                        for future in done:
                            split, path = pending.pop(future)
                            status, total, declared, error, rows, issues = future.result()
                            for table in ("episodes", "issues"):
                                connection.execute(f"DELETE FROM {table} WHERE pack=?", (str(path),))
                            connection.executemany("""INSERT INTO episodes
                                (pack,split,key,uuid,task,length,header,status) VALUES (?,?,?,?,?,?,?,?)""", rows)
                            connection.executemany("INSERT INTO issues VALUES (?,?,?)", issues)
                            connection.execute("INSERT OR REPLACE INTO packs VALUES (?,?,?,?,?,?,?)",
                                               (str(path), split, fingerprint, status, total, declared, error))
                            connection.commit()
                            completed += 1
                    progress = {"stage": "scanning_metadata", "packs_done": completed, "packs_total": len(paths), "reused_packs": reused, "workers": workers}
                    work.with_name("progress.json").write_text(json.dumps(progress, indent=2) + "\n")
                    print(json.dumps(progress), flush=True)
            connection.execute("UPDATE episodes SET status='ready'")
            if config.get("options", {}).get("identity_policy", "uuid") == "pack_uuid":
                connection.execute("""UPDATE episodes SET status='duplicate_uuid' WHERE (pack,uuid) IN
                    (SELECT pack,uuid FROM episodes GROUP BY pack,uuid HAVING COUNT(*)>1)""")
            else:
                connection.execute("""UPDATE episodes SET status='duplicate_uuid' WHERE uuid IN
                    (SELECT uuid FROM episodes GROUP BY uuid HAVING COUNT(*)>1)""")
            report = catalog_report(connection)
            if publication:
                report.update(lmdb_version=publication["version"], publication_root=config["publication_root"],
                              pts_sync=publication["pts_sync"], validation="all_index_records_and_required_frame_keys")
                if report["episode_issues"] or report["duplicate_uuid_rows_excluded"] or report["pack_failures"]:
                    raise ValueError(f"published LMDB catalog failed full-view or identity validation: {report['episode_issue_examples']}")
            if config.get("options", {}).get("identity_policy", "uuid") == "pack_uuid":
                report["duplicate_policy"] = "exclude_repeated_pack_uuid_not_cross_pack_content_dedup"
            report.update(source=config["name"], primary_camera=config["primary_camera"], catalog=str(output),
                          workers=workers, requested_workers=requested_workers,
                          index_length_policy=config.get("options", {}).get("index_length_policy", "strict"),
                          signature=signature(config), status="complete_with_pack_failures" if report["pack_failures"] else "complete")
            connection.execute("INSERT OR REPLACE INTO metadata VALUES ('report', ?)", (json.dumps(report),))
            connection.commit()
            temporary = output.with_name(output.name + f".tmp-{os.getpid()}")
            with closing(sqlite3.connect(temporary)) as snapshot:
                connection.backup(snapshot)
            os.replace(temporary, output)
            report_path = output.with_suffix(".json")
            temporary_report = report_path.with_name(report_path.name + ".tmp")
            temporary_report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
            os.replace(temporary_report, report_path)
            work.with_name("progress.json").write_text(json.dumps({"stage": report["status"], "packs_done": len(paths),
                "packs_total": len(paths), "catalog": str(output), "report": str(report_path)}, indent=2) + "\n")
            print(json.dumps(report, ensure_ascii=False), flush=True)
            return report


class CatalogEpisodes(Sequence):
    """Lazy, bounded episode access with source-only catalog selection."""

    def __init__(self, config_path, split="train", max_episodes=None, cache_episodes=2, merged_catalog=None):
        self.config = load_source_config(config_path)
        self.bad_frames = {}
        self.bad_frames_sha256 = None
        self.merged_catalog = merged_catalog
        if split not in self.config["splits"]:
            raise ValueError("requested split is not in the source config")
        if type(cache_episodes) is not int or cache_episodes < 1:
            raise ValueError("cache_episodes must be positive")
        if max_episodes is not None and (type(max_episodes) is not int or max_episodes < 1):
            raise ValueError("max_episodes must be positive or omitted for the full split")
        if self.merged_catalog is None and not Path(self.config["catalog"]).is_file():
            raise ValueError("published catalog is not ready; run source preparation and wait for completion")
        reader = (read_index_connection(self.config["catalog"], named_rows=True) if self.merged_catalog is None
                  else nullcontext(self.merged_catalog.get()))
        with reader as connection:
            self.report = completed_catalog_report(connection, self.config["name"], merged=self.merged_catalog is not None,
                                                   camera=self.config["primary_camera"])
            if ("publication_root" in self.config or self.report.get("lmdb_version")
                    or self.config["name"] == "robotwin2_clean_2500" and not self.report.get("raw_root")):
                pack_query = "SELECT split,path FROM packs"
                paths = (connection.execute(pack_query + " WHERE source=?", (self.config["name"],))
                         if self.merged_catalog is not None else connection.execute(pack_query))
                episodes = None
                if self.config.get("split_policy") == LOGICAL_EPISODE_SPLIT:
                    query = ("SELECT split,pack,uuid,length,status,"
                             "json_extract(header, '$.metadata.camera_mapping') AS camera_mapping"
                             + (",task" if "osc" in self.config["representations"] else "") + " FROM episodes")
                    episodes = (connection.execute(query + " WHERE source=?", (self.config["name"],))
                                if self.merged_catalog is not None else connection.execute(query))
                publication = verify_publication(self.config, list(paths), self.report, episodes=episodes,
                                                 bad_frames=self.bad_frames)
                if publication is not None:
                    self.bad_frames_sha256 = publication.get("bad_frames_sha256")
            self.raw = self.config["adapter"] in (RAW_CLEAN_ADAPTER, RAW_CLEAN_REPRESENTATION)
            if self.raw != (self.report.get("storage") == RAW_CLEAN_ADAPTER):
                raise ValueError("catalog storage does not match the selected trajectory adapter")
            if self.raw and self.report["raw_root"] != self.config["splits"][split]:
                raise ValueError("catalog raw root does not match the selected trajectory source")
            query = "SELECT id,length,pack,uuid FROM episodes WHERE "
            parameters = []
            if self.merged_catalog is not None:
                query += "source=? AND "
                parameters.append(self.config["name"])
            query += "split=? AND status='ready' ORDER BY pack,key"
            parameters.append(split)
            manifest_path = self.config.get("episode_manifest")
            manifest_hash = None
            if manifest_path is not None:
                from juice.dataloader.trajectory.common.eef_statistics import parse_eef_train_manifest

                if (split != "train" or max_episodes is not None or not isinstance(manifest_path, str)
                        or not Path(manifest_path).is_absolute()):
                    raise ValueError("episode_manifest requires train, an absolute path, and no max_episodes")
                expected, manifest_hash = parse_eef_train_manifest(json.loads(Path(manifest_path).read_text()))
                provenance = (self.config.get("normalization") or {}).get("provenance", {})
                if (isinstance(provenance, dict)
                        and provenance.get("method") == "eef_train_xyz_q01_q99_rotvec_pi_gripper_v1"
                        and provenance.get("manifest_sha256") != manifest_hash):
                    raise ValueError("EEF normalization manifest hash disagrees with catalog selection")
                wanted = {key for key in expected if key[0] == self.config["name"]}
                if not wanted:
                    raise ValueError("episode_manifest contains no episodes for source")
                rows = []
                found = set()
                for row in connection.execute(query, parameters):
                    key = (self.config["name"], str(Path(row["pack"]).resolve()), row["uuid"])
                    if key in wanted:
                        if key in found:
                            raise ValueError("episode_manifest identity is ambiguous in catalog")
                        rows.append((row["id"], row["length"]))
                        found.add(key)
                if found != wanted:
                    raise ValueError("episode_manifest has episodes missing from ready train catalog")
            elif split == "train" and (excluded := set(self.config.get("excluded_packs", ()))):
                if max_episodes is not None:
                    raise ValueError("pack-pinned episode selection cannot be truncated")
                rows = [(row["id"], row["length"]) for row in exclude_catalog_packs(
                    connection.execute(query, parameters), excluded, "pack")]
            else:
                if max_episodes is not None:
                    query += " LIMIT ?"
                    parameters.append(max_episodes)
                rows = [(row["id"], row["length"]) for row in connection.execute(query, parameters)]
            rows = np.asarray(rows, dtype=np.int64).reshape(-1, 2)
            self.ids, self.lengths = rows[:, 0].copy(), rows[:, 1].copy()
        if not len(self.ids):
            raise ValueError("catalog split contains no eligible episodes")
        self.split, self.cache_episodes = split, cache_episodes
        self.cameras = tuple(dict.fromkeys((self.config["primary_camera"], *self.config.get("cameras", ()))))
        self.sources = {self.config["name"]: {**self.config, "split": split}}
        config_identity = {"source": self.config, "catalog_signature": self.report, "episode_manifest_sha256": manifest_hash,
                           "split": split, "max_episodes": max_episodes}
        if self.bad_frames_sha256 is not None:
            config_identity["bad_frames_sha256"] = self.bad_frames_sha256
        self.config_signature = json.dumps(config_identity, sort_keys=True)
        self.verified_source = None
        self._init_readers()

    @classmethod
    def from_verified(cls, source, split, rows):
        dataset = cls.__new__(cls)
        dataset.config = source.config
        dataset.report = source.report
        dataset.split, dataset.cache_episodes = split, 2
        dataset.raw, dataset.merged_catalog = False, None
        dataset.ids = np.asarray([row[0] for row in rows], dtype=np.int64)
        dataset.lengths = np.asarray([row[4] for row in rows], dtype=np.int64)
        dataset.cameras = tuple(dict.fromkeys((source.config["primary_camera"], *source.config["cameras"])))
        dataset.sources = {source.name: {**source.config, "split": split}}
        dataset.config_signature = source.indexes[split]["ordered_episode_sha256"]
        dataset.bad_frames, dataset.bad_frames_sha256 = {}, source.bad_frames_sha256
        dataset.verified_source, dataset.verified_rows = source, rows
        dataset._init_readers()
        return dataset

    def _init_readers(self):
        self.connection, self.adapter = None, None
        self.cache = OrderedDict()
        self.references = OrderedDict()
        self.checked_packs = set()
        self.contexts = None
        self.prepared_packs = set()
        self.image_executor = None
        self.image_read_mode = "parallel"
        self.threaded_reader = False
        self.pid = os.getpid()

    def __len__(self):
        return len(self.ids)

    def index_rows(self, uuids=None):
        if self.merged_catalog is not None:
            reader = nullcontext(self.merged_catalog.get())
        elif uuids is None:
            reader = read_index_connection(self.config["catalog"])
        else:
            reader = closing(connect_readonly(self.config["catalog"]))
        query = "SELECT id,pack,key,uuid,length FROM episodes WHERE split=? AND status='ready'"
        parameters = [self.split]
        if self.merged_catalog is not None:
            query += " AND source=?"
            parameters.append(self.config["name"])
        with reader as connection:
            if uuids is None:
                yield from connection.execute(query, parameters)
            else:
                for uuid in sorted(uuids):
                    yield from connection.execute(query + " AND uuid=?", (*parameters, uuid))

    def set_contexts(self, contexts):
        if contexts is not None and len(contexts) != len(self):
            raise ValueError("prepared contexts must match selected catalog episodes")
        self.contexts = contexts

    def set_prepared_packs(self, paths):
        self.prepared_packs = {path for path in paths if is_immutable_pack(path)}

    def resources(self):
        if self.pid != os.getpid():
            self.close()
            self.pid = os.getpid()
        if self.connection is None:
            if self.merged_catalog is None:
                if self.verified_source is not None:
                    self.verified_source.check_catalog()
                self.connection = connect_readonly(self.config["catalog"], check_same_thread=not self.threaded_reader)
                row = self.connection.execute("SELECT value FROM metadata WHERE key='report'").fetchone()
            else:
                self.connection = self.merged_catalog.get()
                row = self.connection.execute(
                    "SELECT value FROM metadata WHERE source=? AND key='report'", (self.config["name"],)).fetchone()
            current = json.loads(row[0])
            if current != self.report:
                self.close()
                raise ValueError("catalog snapshot changed since dataset construction; rebuild the loader")
            self.adapter = make_adapter(self.config["adapter"], self.config)

    def reference_data(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        self.resources()
        identity = int(self.ids[index])
        if identity not in self.references:
            if self.merged_catalog is None:
                row = self.connection.execute("SELECT * FROM episodes WHERE id=?", (identity,)).fetchone()
            else:
                row = self.connection.execute("SELECT * FROM episodes WHERE source=? AND id=?",
                                              (self.config["name"], identity)).fetchone()
            if self.verified_source is not None:
                if (row is None or row["split"] != self.split or row["status"] != "ready"
                        or tuple(row[column] for column in ("id", "pack", "key", "uuid", "length"))
                        != tuple(self.verified_rows[index])):
                    raise ValueError(f"{self.config['name']}: catalog row {identity} changed after compilation")
                if row["pack"] not in self.checked_packs:
                    self.verified_source.check_pack(row["pack"])
                    self.checked_packs.add(row["pack"])
            fields = (self.config["name"], row["split"], row["pack"], row["key"], row["uuid"], row["task"], row["length"])
            if self.raw:
                from juice.dataloader.trajectory.common.robotwin_clean_raw import RawEpisodeRef

                reference = RawEpisodeRef(*fields, row["header"])
            else:
                reference = EpisodeRef(*fields)
            self.references[identity] = reference, row["header"]
            while len(self.references) > self.cache_episodes:
                self.references.popitem(last=False)
        self.references.move_to_end(identity)
        return self.references[identity]

    def descriptor(self, index):
        reference, header = self.reference_data(index)
        return reference, json.loads(header)

    def _read_episode(self, reference):
        episode = self.adapter.read_episode(reference)
        if masks := self.bad_frames.get((reference.source, reference.uuid)):
            episode.metadata.update(masks)
            full = list(masks.get("all_bad_frames", ()))
            episode.frame_valid[full] = False
            episode.action_valid[full + list(masks.get("action_bad_frames", ()))] = False
            if "robot/state_valid" in episode.observations:
                episode.observations["robot/state_valid"][full + list(masks.get("state_bad_frames", ()))] = False
        return episode

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        self.resources()
        if index not in self.cache:
            reference, _ = self.reference_data(index)
            episode = self._read_episode(reference)
            self.cache[index] = episode
            while len(self.cache) > self.cache_episodes:
                self.cache.popitem(last=False)
        self.cache.move_to_end(index)
        return self.cache[index]

    def read_window(self, index, action_steps, *, anchor=None):
        reference, _ = self.reference_data(index)
        if hasattr(self.adapter, "read_window"):
            if (self.config.get("action_conversion") or {}).get("type") == "hwm_piper_ego_v1":
                return self.adapter.read_window(reference, action_steps, anchor=anchor)
            if self.contexts is not None and self.contexts[index] is not None:
                return self.adapter.read_window(reference, action_steps, context=self.contexts[index])
            return self.adapter.read_window(reference, action_steps)
        return EpisodeWindow.from_episode(self[index], action_steps)

    def read_state(self, index, anchor):
        reference, _ = self.reference_data(index)
        if not hasattr(self.adapter, "read_state"):
            raise ValueError("state conditioning requires a representation-aware adapter")
        return self.adapter.read_state(reference, anchor)

    def read_many(self, indices, *, workers=1, readahead=True):
        if type(workers) is not int or not 1 <= workers <= 16:
            raise ValueError("episode read workers must be between 1 and 16")
        indices = list(indices)
        if not indices:
            return []
        self.resources()
        if self.config["adapter"] == "abc130k_lmdb":
            self.adapter.store.set_readahead(readahead)
        if workers == 1:
            return [self[index] for index in indices]
        loaded, pending = {}, {}
        for index in indices:
            if not 0 <= index < len(self):
                raise IndexError(index)
            if index in self.cache:
                loaded[index] = self.cache[index]
            elif index not in pending:
                reference, _ = self.reference_data(index)
                pending[index] = reference
        if pending:
            ordered = sorted(pending, key=lambda index: (pending[index].path, -pending[index].length))
            with ThreadPoolExecutor(max_workers=min(workers, len(pending)), thread_name_prefix="trajectory-read") as executor:
                loaded.update(zip(ordered, executor.map(self._read_episode, [pending[index] for index in ordered])))
        result = [loaded[index] for index in indices]
        for index in indices:
            self.cache[index] = loaded[index]
            self.cache.move_to_end(index)
            while len(self.cache) > self.cache_episodes:
                self.cache.popitem(last=False)
        return result

    def read_image(self, index, step, camera=None):
        camera = self.cameras[0] if camera is None else camera
        if self.config["adapter"] == "abc130k_lmdb" and camera != self.cameras[0]:
            raise ValueError("only the configured primary camera may be read")
        reference, _ = self.reference_data(index)
        return self.adapter.read_image(reference, step, camera)

    def read_views(self, index, step, cameras):
        reference, _ = self.reference_data(index)
        if self.raw and self.image_read_mode != "serial" and not self.threaded_reader:
            return self.adapter.read_views(reference, step, cameras)
        with ExitStack() as stack:
            views = {camera: stack.enter_context(self.adapter.read_image(reference, step, camera))
                     for camera in cameras}
            stack.pop_all()
            return views

    def set_image_read_mode(self, mode):
        if mode not in ("parallel", "serial", "batched"):
            raise ValueError("invalid trajectory image read mode")
        self.image_read_mode = mode

    def read_images(self, index, steps, camera=None):
        steps = tuple(steps)
        if len(steps) != 2:
            raise ValueError("parallel trajectory image reads require exactly two frames")
        if camera is not None and camera != self.cameras[0]:
            raise ValueError("only the configured primary camera may be read")
        reference, _ = self.reference_data(index)
        return self._read_images(reference, steps)

    def _read_images(self, reference, steps):
        if self.image_read_mode == "batched":
            return self.adapter.read_images(reference, steps, self.cameras[0])
        if self.threaded_reader or self.image_read_mode == "serial" or self.config["adapter"] != "abc130k_lmdb":
            images = []
            try:
                for step in steps:
                    images.append(self.adapter.read_image(reference, step, self.cameras[0]))
            except BaseException:
                for image in images:
                    image.close()
                raise
            return images
        if self.image_executor is None:
            self.image_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="trajectory-image")
        futures = []
        images = []
        failure = None
        try:
            for step in steps:
                futures.append(self.image_executor.submit(
                    copy_context().run, captured_data_call, self.adapter.read_image, reference, step, self.cameras[0]))
        except BaseException as error:
            failure = error
        for future in futures:
            try:
                image, timings = future.result()
                images.append(image)
                merge_data_timings(timings)
            except BaseException as error:
                if failure is None:
                    failure = error
        if failure is not None:
            for image in images:
                image.close()
            raise failure
        return images

    def read_window_and_images(self, index, action_steps, steps, camera=None, *, anchor=None):
        steps = tuple(steps)
        reference, _ = self.reference_data(index)
        if camera is not None and camera != self.cameras[0]:
            raise ValueError("only the configured primary camera may be read")

        def read_images():
            with data_phase("trajectory_image_read_decode"):
                return (self._read_images(reference, steps) if len(steps) == 2
                        else [self.adapter.read_image(reference, steps[0], self.cameras[0])])

        if self.threaded_reader or self.config["adapter"] == "abc130k_lmdb":
            with data_phase("trajectory_window"):
                window = self.read_window(index, action_steps, anchor=anchor)
            return window, read_images()

        self.adapter.read_metadata(reference)
        if self.image_executor is None:
            self.image_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="trajectory-image")
        future = self.image_executor.submit(copy_context().run, captured_data_call, read_images)
        try:
            with data_phase("trajectory_window"):
                window = self.read_window(index, action_steps, anchor=anchor)
        except BaseException:
            wait((future,))
            if future.exception() is None:
                for image in future.result()[0]:
                    image.close()
            raise
        images, timings = future.result()
        merge_data_timings(timings)
        return window, images

    def close(self):
        if self.image_executor is not None:
            if self.pid == os.getpid():
                self.image_executor.shutdown(wait=True, cancel_futures=True)
            self.image_executor = None
        if self.adapter is not None:
            self.adapter.close()
        if self.connection is not None and self.merged_catalog is None:
            self.connection.close()
        self.connection, self.adapter = None, None
        self.cache.clear()
        self.references.clear()
        self.checked_packs = set()

    def __getstate__(self):
        return {**self.__dict__, "connection": None, "adapter": None, "cache": OrderedDict(),
                "references": OrderedDict(), "image_executor": None, "checked_packs": set()}

    def thread_reader(self, merged_catalog=None):
        reader = copy(self)
        reader.threaded_reader = True
        reader.merged_catalog = merged_catalog
        return reader


def build_episode_dataset(config_path, split="train", max_episodes=None, cache_episodes=2, max_episodes_per_source=None,
                          selected_sources=None):
    config = dict(config_path) if isinstance(config_path, dict) else yaml.safe_load(Path(config_path).read_text())
    if config.get("kind") == "collection":
        from juice.dataloader.trajectory.collection import CollectionEpisodes

        return CollectionEpisodes(config_path, split, max_episodes, cache_episodes, max_episodes_per_source, selected_sources)
    if selected_sources is not None:
        raise ValueError("selected_sources requires a collection config")
    if max_episodes_per_source is not None:
        raise ValueError("max_episodes_per_source requires a collection config")
    return CatalogEpisodes(config_path, split, max_episodes, cache_episodes)
