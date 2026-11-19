"""Audit native joint values and filter an existing per-source task index."""

import argparse
from bisect import bisect_right
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import closing
from datetime import datetime
import fcntl
import json
from itertools import groupby
import multiprocessing
import os
from pathlib import Path
import sqlite3
import time
from types import SimpleNamespace

import numpy as np
import yaml

from juice.dataloader.common.trajectory_cache_io import read_index_connection
from juice.dataloader.trajectory.catalog import CatalogEpisodes, load_source_config, writable_output
from juice.dataloader.trajectory.collection import collection_sources
from juice.dataloader.trajectory.common.conversion import source_contract
from juice.dataloader.trajectory.common.hwm import joint_fields
from juice.dataloader.trajectory.common.schema import EpisodeRef, make_adapter
from juice.dataloader.trajectory.sources import action_sources
from juice.dataloader.trajectory.task_cache import index_path, read_index, write_index
from juice.dataloader.trajectory.tasks import TaskRule, exclude_anchors


_adapter = None
_threads = None
_settings = None


def _settings_for(source, limit):
    normalization = source.get("normalization", {})
    if "lower" in normalization and "upper" in normalization:
        lower = np.asarray(normalization["lower"], dtype=np.float64)
        upper = np.asarray(normalization["upper"], dtype=np.float64)
        scale, shift = (upper - lower) / 2, (upper + lower) / 2
        family = source.get("options", {}).get("family", "abc130k")
    else:
        contract = source_contract(source["name"])
        if contract["kind"] != "joint_fk" or contract["family"] == "behavior":
            raise NotImplementedError("native control or unchecked mobile channels")
        scale, shift = np.asarray(contract["joint_min_max"], dtype=np.float64).T
        family = contract["family"]
    if limit <= 0 or not np.isfinite(limit) or not np.isfinite(scale).all() or not np.isfinite(shift).all() or (scale == 0).any():
        raise ValueError("joint limit and normalization parameters must be finite and nonzero")
    if (source.get("action_conversion") or {}).get("type") == "hwm_piper_ego_v1":
        raise NotImplementedError("anchor-relative ego actions require separate window validation")
    _, grippers = joint_fields(len(scale), family)
    conversion = source.get("action_conversion") or {}
    master = family in ("abc130k", "agilex", "interna1") and not (
        family == "agilex" and conversion.get("type") in ("hwm_piper_tcp_v1", "hwm_piper_ego_v1")
        and conversion.get("gripper_source") == "observed")
    return {"source": source["name"], "catalog": source["catalog"], "family": family,
            "scale": scale.tolist(), "shift": shift.tolist(), "limit": limit,
            "grippers": list(grippers), "master": master,
            "master_required": family == "abc130k",
            "clean_state": source["name"] == "robotwin2_clean_2500"}


def _initialize_worker(source, settings, io_threads):
    global _adapter, _threads, _settings
    source = dict(source)
    if source["adapter"] == "hwm_representation_lmdb":
        source["adapter"] = "hwm_lmdb"
    for key in ("action_conversion", "representations", "annotations", "state_normalization"):
        source.pop(key, None)
    _adapter = make_adapter(source["adapter"], source)
    _settings = settings
    _threads = ThreadPoolExecutor(max_workers=io_threads)


def _read_shard(reference, shard_size, start):
    stride = shard_size or reference.length
    prefix = f"{reference.uuid}/" + (f"{start // stride}/" if shard_size else "")
    meta = Path(reference.path) / "meta"

    def get(suffix, optional=False):
        return _adapter.store.get(meta, prefix + "observation/robot_state/" + suffix,
                                  array=True, optional=optional)

    suffix = "joint_position" if _settings["family"] == "behavior" else "joint_positions"
    action = np.array(get(suffix), dtype=np.float64, copy=True)
    state = np.asarray(get("observed_joint_positions"), dtype=np.float64) if _settings["clean_state"] else action.copy()
    if _settings["family"] == "droid":
        gripper = np.asarray(get("gripper_position"), dtype=np.float64).reshape(-1, 1)
        action, state = np.concatenate((action, gripper), axis=1), np.concatenate((state, gripper), axis=1)
    master = None
    if _settings["master"]:
        master = get("master_joint_positions", optional=not _settings["master_required"])
        if master is not None:
            master = np.asarray(master, dtype=np.float64)
            if master.shape != action.shape:
                raise ValueError(f"master joint shape differs at step {start}")
            action[:, _settings["grippers"]] = master[:, _settings["grippers"]]
    expected = (min(stride, reference.length - start), len(_settings["scale"]))
    if action.shape != expected or state.shape != expected:
        raise ValueError(f"joint shape differs from source contract at step {start}: {action.shape}, {state.shape}, {expected}")
    return start, action, state, master is not None


def _anomalies(values, start, kind, scale, shift, limit):
    with np.errstate(over="ignore", invalid="ignore"):
        normalized = (values - shift) / scale
    finite = np.isfinite(values)
    invalid = ~finite | ~np.isfinite(normalized) | (np.abs(normalized) > limit)
    records = []
    for row, column in np.argwhere(invalid):
        value = float(values[row, column])
        records.append({"step": start + int(row), "kind": kind, "column": int(column),
                        "value": value if np.isfinite(value) else str(value),
                        "reason": "nonfinite" if not finite[row, column] else "outside_normalized_limit"})
    return records


def _scan_episode(item):
    position, reference, header = item
    shard_size = header["metadata"]["num_steps_per_shard"]
    stride = shard_size or reference.length
    scale, shift = np.asarray(_settings["scale"]), np.asarray(_settings["shift"])
    records, master_presence = [], set()
    jobs = ((reference, shard_size, start) for start in range(0, reference.length, stride))
    for start, action, state, has_master in _threads.map(lambda args: _read_shard(*args), jobs):
        master_presence.add(has_master)
        records.extend(_anomalies(action, start, "action", scale, shift, _settings["limit"]))
        records.extend(_anomalies(state, start, "state", scale, shift, _settings["limit"]))
    if len(master_presence) > 1:
        raise ValueError("optional master sequence is incomplete")
    return position, reference.path, reference.key, reference.uuid, reference.length, records


def _catalog_rows(episodes):
    selected = {int(identity): position for position, identity in enumerate(episodes.ids)}
    with read_index_connection(episodes.config["catalog"], named_rows=True) as connection:
        rows = connection.execute(
            "SELECT id,pack,split,key,uuid,task,length,header FROM episodes "
            "WHERE split=? AND status='ready' ORDER BY pack,key", (episodes.split,))
        for row in rows:
            if row["id"] in selected:
                reference = EpisodeRef(episodes.config["name"], row["split"], row["pack"], row["key"],
                                       row["uuid"], row["task"], row["length"])
                yield selected[row["id"]], reference, json.loads(row["header"])


def _save_progress(work, progress):
    path = Path(work) / "progress.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(progress, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def _open_progress(work, settings):
    work = writable_output(Path(work) / "joints.sqlite").parent
    connection = sqlite3.connect(work / "joints.sqlite")
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS episodes (
            position INTEGER PRIMARY KEY, pack TEXT NOT NULL, key TEXT NOT NULL,
            uuid TEXT NOT NULL, length INTEGER NOT NULL, bad_steps TEXT NOT NULL);
    """)
    stored = connection.execute("SELECT value FROM settings WHERE key='scan'").fetchone()
    if stored is not None and json.loads(stored[0]) != settings:
        connection.close()
        raise ValueError("scan settings or limit changed; use a new work directory")
    if stored is None:
        connection.execute("INSERT INTO settings VALUES ('scan', ?)", (json.dumps(settings),))
        connection.commit()
    return connection


def _progress(connection, source, total, status, error=None):
    checked, steps = connection.execute(
        "SELECT COUNT(*), COALESCE(SUM(length), 0) FROM episodes").fetchone()
    bad_steps = sum(len({item["step"] for item in json.loads(row[0])})
                    for row in connection.execute("SELECT bad_steps FROM episodes"))
    return {"source": source, "status": status, "episodes_total": total, "episodes_checked": checked,
            "steps_checked": steps, "bad_steps": bad_steps, "error": error,
            "updated_at": datetime.now().astimezone().isoformat()}


def scan_source(source, work, *, ranks=32, io_threads=16, normalized_limit=10):
    source = load_source_config(source)
    settings = _settings_for(source, normalized_limit)
    episodes = CatalogEpisodes(source, split="train")
    try:
        rows = list(_catalog_rows(episodes))
        if len(rows) != len(episodes):
            raise ValueError("catalog does not contain all selected training episodes")
        with closing(_open_progress(work, settings)) as connection:
            completed = {row[0]: row[1:] for row in connection.execute(
                "SELECT position,pack,key,uuid,length FROM episodes")}
            pending = []
            for position, reference, header in rows:
                identity = (reference.path, reference.key, reference.uuid, reference.length)
                if position in completed and tuple(completed[position]) != identity:
                    raise ValueError("catalog episodes changed; use a new scan directory")
                if position not in completed:
                    pending.append((position, reference, header))
            if set(completed) - set(range(len(rows))):
                raise ValueError("catalog episodes changed; use a new scan directory")
            status = _progress(connection, source["name"], len(rows), "scanning")
            status["normalized_limit"] = normalized_limit
            _save_progress(work, status)
            iterator, active, last_report = iter(pending), {}, time.monotonic()
            try:
                with ProcessPoolExecutor(
                    max_workers=ranks, mp_context=multiprocessing.get_context("spawn"),
                    initializer=_initialize_worker, initargs=(source, settings, io_threads),
                ) as pool:
                    exhausted = False
                    while active or not exhausted:
                        while not exhausted and len(active) < ranks * 2:
                            item = next(iterator, None)
                            if item is None:
                                exhausted = True
                            else:
                                active[pool.submit(_scan_episode, item)] = item[0]
                        if not active:
                            break
                        done, _ = wait(active, return_when=FIRST_COMPLETED)
                        for future in done:
                            active.pop(future)
                            position, pack, key, uuid, length, records = future.result()
                            connection.execute("INSERT INTO episodes VALUES (?,?,?,?,?,?)",
                                               (position, pack, key, uuid, length, json.dumps(records)))
                            status["episodes_checked"] += 1
                            status["steps_checked"] += length
                            status["bad_steps"] += len({item["step"] for item in records})
                        connection.commit()
                        if time.monotonic() - last_report >= 2:
                            status["updated_at"] = datetime.now().astimezone().isoformat()
                            _save_progress(work, status)
                            last_report = time.monotonic()
                status = _progress(connection, source["name"], len(rows), "scanned")
            except Exception as error:
                status = _progress(connection, source["name"], len(rows), "failed",
                                   f"{type(error).__name__}: {error}")
                status["normalized_limit"] = normalized_limit
                _save_progress(work, status)
                raise
            status["normalized_limit"] = normalized_limit
            _save_progress(work, status)
            return status
    finally:
        episodes.close()


def reuse_scan(episodes, source_work, work):
    source_work, work = Path(source_work), Path(work)
    progress = json.loads((source_work / "progress.json").read_text())
    if not progress.get("episodes_total") or progress.get("episodes_checked") != progress["episodes_total"]:
        raise ValueError("joint scan is incomplete")
    if (work / "joints.sqlite").exists() or (work / "progress.json").exists():
        raise FileExistsError(f"refusing to overwrite an existing scan: {work}")
    with closing(sqlite3.connect(f"file:{source_work / 'joints.sqlite'}?mode=ro", uri=True)) as connection:
        settings = json.loads(connection.execute("SELECT value FROM settings WHERE key='scan'").fetchone()[0])
        if settings != _settings_for(episodes.config, progress["normalized_limit"]):
            raise ValueError("joint scan settings do not match the selected source")
        rows = list(connection.execute("SELECT pack,key,uuid,length,bad_steps FROM episodes"))
    scanned = {(pack, key, uuid, length): bad for pack, key, uuid, length, bad in rows}
    if len(scanned) != len(rows) or len(rows) != progress["episodes_total"]:
        raise ValueError("joint scan identities are incomplete or ambiguous")
    selected = []
    for position, reference, _ in _catalog_rows(episodes):
        identity = (reference.path, reference.key, reference.uuid, reference.length)
        if identity not in scanned:
            raise ValueError(f"selected trajectory was not scanned: {reference.uuid}")
        selected.append((position, *identity, scanned[identity]))
    if len(selected) != len(episodes):
        raise ValueError("catalog does not contain all selected training episodes")
    with closing(_open_progress(work, settings)) as connection:
        connection.executemany("INSERT INTO episodes VALUES (?,?,?,?,?,?)", selected)
        connection.commit()
        status = _progress(connection, episodes.config["name"], len(episodes), "scanned")
    status["normalized_limit"] = progress["normalized_limit"]
    _save_progress(work, status)
    return status


def clean_index(original, output, episodes, rules, work):
    progress_path = Path(work) / "progress.json"
    if not progress_path.is_file():
        raise ValueError("joint scan is incomplete")
    progress = json.loads(progress_path.read_text())
    if progress["status"] not in ("scanned", "indexed") or progress["episodes_checked"] != len(episodes):
        raise ValueError("joint scan is incomplete")
    cached = read_index(original, episodes, rules, allow_empty=True)
    with closing(sqlite3.connect(Path(work) / "joints.sqlite")) as connection:
        scanned = {position: (pack, key, uuid, length, json.loads(bad))
                   for position, pack, key, uuid, length, bad in connection.execute(
                       "SELECT position,pack,key,uuid,length,bad_steps FROM episodes")}
    bad_by_episode, packs = {}, set()
    for position, reference, _ in _catalog_rows(episodes):
        row = scanned.get(position)
        if row is None or row[:4] != (reference.path, reference.key, reference.uuid, reference.length):
            raise ValueError("joint scan does not match the selected catalog")
        context = cached["episode_contexts"][position]
        if context is not None and context["reference"] != reference:
            raise ValueError("original index does not match the selected catalog")
        bad_by_episode[position] = {
            kind: {item["step"] for item in row[4] if item["kind"] == kind}
            for kind in ("action", "state")
        }
        packs.add(reference.path)
    if len(scanned) != len(episodes) or cached["prepared_packs"].get(episodes.config["name"], set()) != packs:
        raise ValueError("joint scan or original index does not match the selected catalog")
    blocks, counts, removed = [], Counter(), 0
    for episode, rule_number, anchors in cached["blocks"]:
        rule, bad = rules[rule_number], bad_by_episode[episode]
        rejected = rejected_anchors(rule, bad)
        remaining = list(exclude_anchors(anchors, rejected))
        removed += len(anchors) - sum(len(group) for group in remaining)
        for group in remaining:
            blocks.append((episode, rule_number, group))
            counts[rule.name] += len(group)
    filtered = Counter(cached["filtered_counts"])
    filtered["bad_joint"] += removed
    dataset = SimpleNamespace(
        rules=rules, blocks=blocks, episode_lengths=cached["episode_lengths"],
        language_identities=cached["language_identities"], episode_contexts=cached["episode_contexts"],
        counts=counts, filtered_counts=filtered, source_counts=cached["source_counts"],
        prepared_packs=cached["prepared_packs"],
    )
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite an existing task index: {output}")
    with read_index_connection(original) as connection:
        has_rules = connection.execute("SELECT 1 FROM metadata WHERE key='rules'").fetchone() is not None
    write_index(output, dataset)
    if not has_rules:
        with sqlite3.connect(output) as connection:
            connection.execute("DELETE FROM metadata WHERE key='rules'")
    read_index(output, episodes, rules, allow_empty=True)
    progress.update(status="indexed", old_index=str(original), new_index=str(output),
                    removed_windows=removed, remaining_windows=sum(counts.values()))
    _save_progress(work, progress)
    return progress


def rejected_anchors(rule, bad):
    rejected = set(bad["state"])
    if rule.name not in ("goal_prediction", "joint_lv"):
        for step in bad["action"]:
            rejected.update(range(max(0, step - rule.horizon), step))
    return rejected


def verify_filtered_blocks(original, filtered, rules, bad_by_episode):
    def groups(blocks):
        for key, group in groupby(blocks, key=lambda block: block[:2]):
            yield key, [block[2] for block in group]

    def same_anchors(before, after):
        if isinstance(before, range) and isinstance(after, range):
            return before == after
        return np.array_equal(before, after)

    actual_groups = iter(groups(filtered))
    actual = next(actual_groups, None)
    for (episode, rule_number), original_groups in groups(original):
        rule = rules[rule_number]
        bad = bad_by_episode.get(episode, {"action": set(), "state": set()})
        bad_actions = sorted(step for step in bad["action"] if step > 0)
        if rule.name in ("goal_prediction", "joint_lv"):
            bad_actions = []
        if bad["state"] or bad_actions:
            expected = []
            for anchors in original_groups:
                for anchor in anchors:
                    after = bisect_right(bad_actions, anchor)
                    if anchor not in bad["state"] and (
                            after == len(bad_actions) or bad_actions[after] > anchor + rule.horizon):
                        expected.append(int(anchor))
            if not expected:
                if actual is not None and actual[0] == (episode, rule_number):
                    raise ValueError("filtered windows contain rejected anchors")
                continue
            if actual is None or actual[0] != (episode, rule_number):
                raise ValueError("filtered windows are missing expected anchors")
            observed = [int(anchor) for anchors in actual[1] for anchor in anchors]
            if observed != expected:
                raise ValueError("filtered windows differ from the actual task read steps")
        else:
            if actual is None or actual[0] != (episode, rule_number):
                raise ValueError("filtered windows are missing an unchanged block")
            if len(actual[1]) != len(original_groups) or any(
                    not same_anchors(before, after)
                    for before, after in zip(original_groups, actual[1])):
                raise ValueError("filtered windows changed an unaffected block")
        actual = next(actual_groups, None)
    if actual is not None:
        raise ValueError("filtered windows contain unexpected blocks")


def _update_ledger(work_dir, path):
    work_dir = Path(work_dir)
    path = writable_output(path)
    with (work_dir / ".ledger.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        lines = ["# 轨迹关节值检测进度", "",
                 "仅记录本工作目录的关节检测结果，不复用旧帧检测结果；未发布或启用。", "",
                 "| 数据集 | 状态 | 已检轨迹 | 已检步数 | 异常步数 | 剔除窗口 | 问题 |",
                 "|---|---|---:|---:|---:|---:|---|"]
        pending = []
        for name in sorted(action_sources()):
            progress_path = work_dir / name / "progress.json"
            if name != "agilex" and not progress_path.is_file():
                pending.append(name)
                continue
            progress = json.loads(progress_path.read_text()) if progress_path.is_file() else {}
            status = "excluded" if name == "agilex" else progress["status"]
            error = "关节及夹爪异常，暂停使用" if name == "agilex" else str(progress.get("error") or "-")
            error = error.replace("|", "/").replace("\n", " ")
            lines.append(f"| {name} | {status} | {progress.get('episodes_checked', '?')}/"
                         f"{progress.get('episodes_total', '?')} | {progress.get('steps_checked', '?')} | "
                         f"{progress.get('bad_steps', '?')} | {progress.get('removed_windows', '-')} | {error} |")
        if pending:
            names = "、".join(f"`{name}`" for name in pending)
            lines.extend(["", f"另有 {len(pending)} 个来源未处理：{names}。"])
        else:
            lines.extend(["", "无待处理的已登记来源。"])
        lines.extend([
                      f"逐来源详细结果：`{work_dir}/<数据集>/progress.json` 和 `joints.sqlite`。", ""])
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text("\n".join(lines), encoding="utf-8")
        os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-config", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--index-root")
    parser.add_argument("--index")
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--scan-only", action="store_true")
    parser.add_argument("--progress-file", default="data/trajectory/adaptation/joint-check-progress.md")
    parser.add_argument("--ranks", type=int, default=32)
    parser.add_argument("--io-threads", type=int, default=16)
    parser.add_argument("--normalized-limit", type=float, default=10)
    args = parser.parse_args()
    if args.ranks < 1 or args.io_threads < 1:
        parser.error("worker counts must be positive")
    if args.scan_only and (args.index or args.index_root or args.output_dir):
        parser.error("--scan-only cannot be combined with index or output arguments")
    if not args.scan_only and (bool(args.index) == bool(args.index_root) or not args.output_dir):
        parser.error("use positive worker counts and exactly one of --index or --index-root")
    if args.source == "agilex":
        parser.error("agilex is excluded due to known data anomalies")
    task_path = Path(args.task_config).resolve()
    task = yaml.safe_load(task_path.read_text())
    source_path = Path(task["episode_config"])
    if not source_path.is_absolute():
        source_path = task_path.parent / source_path
    config = yaml.safe_load(source_path.read_text())
    collection = config.get("kind") == "collection"
    sources = collection_sources(source_path, [args.source])[1] if collection else [load_source_config(source_path)]
    source = next((item for item in sources if item["name"] == args.source), None)
    if source is None:
        parser.error("source is not in the task configuration")
    rules = [TaskRule(**rule) for rule in task["tasks"]]
    work = writable_output(Path(args.work_dir) / args.source / "joints.sqlite").parent
    with (work / ".scan.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if not args.scan_only:
                output = (Path(args.output_dir) / args.source / "tasks.sqlite" if collection
                          else Path(args.output_dir) / "abc-tasks.sqlite")
                writable_output(output)
                original = Path(args.index) if args.index else (
                    index_path(Path(args.index_root) / args.source) if collection else index_path(args.index_root, "abc-tasks"))
                if not original.is_file():
                    raise FileNotFoundError(f"missing original index: {original}")
            result = scan_source(source, work, ranks=args.ranks, io_threads=args.io_threads,
                                 normalized_limit=args.normalized_limit)
            if not args.scan_only:
                episodes = CatalogEpisodes(source)
                try:
                    result = clean_index(original, output, episodes, rules, work)
                finally:
                    episodes.close()
        except Exception as error:
            path = work / "progress.json"
            progress = json.loads(path.read_text()) if path.is_file() else {"source": args.source}
            progress.update(status="unsupported" if isinstance(error, NotImplementedError) else "failed",
                            error=f"{type(error).__name__}: {error}",
                            updated_at=datetime.now().astimezone().isoformat())
            _save_progress(work, progress)
            raise
        finally:
            _update_ledger(args.work_dir, args.progress_file)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
