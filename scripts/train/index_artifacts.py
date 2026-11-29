"""Verify, project and bind immutable published trajectory task indexes."""

from collections import Counter, defaultdict
from contextlib import ExitStack, closing
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory, mkdtemp
from types import SimpleNamespace

from juice.dataloader.trajectory.catalog import connect_readonly
from juice.dataloader.trajectory.common.publication import (
    BAD_FRAMES, LOGICAL_EPISODE_SPLIT, NORM_STATS, QA_REPORT, RECEIPT, REJECTED_EPISODES,
    SPLIT_MANIFEST, VERSION_MARKER, read_publication,
)
from juice.dataloader.trajectory.task_cache import episode_identity_sha256, read_index, write_index


INDEX_RECEIPT = "index_receipt.json"
SPLITS = ("train", "val")
BUCKET_MOUNT = Path("/horizon-bucket")


def write_json(path, value):
    atomic_create(path, (json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode())


def atomic_create(path, payload):
    """Commit a complete file without replacing an existing target."""
    path = Path(path)
    if os.path.lexists(path):
        raise FileExistsError(path)
    with ExitStack() as stack:
        if path.parent.resolve().is_relative_to(BUCKET_MOUNT):
            scratch = mkdtemp(dir=path.parent, prefix=f".{path.name}-")
        else:
            scratch = stack.enter_context(TemporaryDirectory(dir=path.parent, prefix=f".{path.name}-"))
        staged = Path(scratch) / path.name
        with staged.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(staged, path)


def file_record(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or non-regular artifact: {path}")
    before = path.stat()
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise ValueError(f"artifact changed while hashing: {path}")
    return {"size": after.st_size, "sha256": hasher.hexdigest()}


def version_stamp(path):
    stat = Path(path).stat()
    return [stat.st_size, stat.st_mtime_ns]


def inside(root, relative):
    path = root / relative
    resolved = path.resolve()
    if not resolved.is_relative_to(root) or resolved != path or resolved == root:
        raise ValueError(f"unsafe artifact path: {path}")
    return path


def check_record(path, expected, *, full=True):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size != expected["size"]:
        raise ValueError(f"missing or stale artifact: {path}")
    if full and file_record(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


@dataclass
class IndexSelection:
    config: dict
    rows: list
    bad_frames_sha256: str | None

    def __post_init__(self):
        self.ids = [row[0] for row in self.rows]
        self.lengths = [row[4] for row in self.rows]

    def __len__(self):
        return len(self.rows)

    def index_rows(self):
        return iter(self.rows)


def publication_inputs(source):
    name = source["name"]
    if (source.get("split_policy") != LOGICAL_EPISODE_SPLIT
            or source["representations"]["action"] != "eef8" or "task_index" in source):
        raise ValueError(f"{name}: require a logical EEF8 publication without a legacy task index override")
    root = Path(source["publication_root"])
    receipt, stats = read_publication(root, name, source["camera_layout"])
    paths = [root / field for field in
             (RECEIPT, VERSION_MARKER, "source.yaml", NORM_STATS, QA_REPORT, REJECTED_EPISODES)]
    if stats.get("bad_frames_sha256"):
        paths.append(root / BAD_FRAMES)
    if "osc" in receipt["eef8_contract"]:
        paths.append(root / SPLIT_MANIFEST)
    paths.append(Path(source["catalog"]))
    bound = {str(path): file_record(path) for path in paths}
    selections = {}
    with closing(connect_readonly(source["catalog"])) as database:
        for split in SPLITS:
            rows = list(database.execute("SELECT id,pack,key,uuid,length FROM episodes "
                                         "WHERE split=? AND status='ready' ORDER BY pack,key", (split,)))
            if len(rows) != receipt["splits"][split]["episodes"]:
                raise ValueError(f"{name}: published {split} count disagrees with catalog")
            selections[split] = IndexSelection(source, [tuple(row) for row in rows], stats.get("bad_frames_sha256"))
    return {"version": receipt["version"], "inputs": bound}, selections


def deduplicate(selections, physical_pack=None):
    owners = {split: {} for split in SPLITS}
    selected, aliases = {}, []
    for name, splits in selections.items():
        selected[name] = {}
        for split, episodes in splits.items():
            rows, seen = [], set()
            for row in episodes.rows:
                _, pack, _, uuid, _ = row
                identity = (physical_pack(name, pack) if physical_pack else pack, uuid)
                if identity in seen:
                    raise ValueError(f"{name}: duplicate physical {split} episode: {identity}")
                seen.add(identity)
                previous = owners[split].setdefault(identity, name)
                if previous != name:
                    aliases.append({"split": split, "pack": pack, "uuid": uuid, "kept": previous, "dropped": name})
                else:
                    rows.append(row)
            if not rows:
                raise ValueError(f"{name}: {split} has no episodes after deduplication")
            selected[name][split] = IndexSelection(episodes.config, rows, episodes.bad_frames_sha256)
    leaks = owners["train"].keys() & owners["val"].keys()
    if leaks:
        pack, uuid = min(leaks)
        raise ValueError(f"train/val overlap ({len(leaks)}): {(pack, uuid)}; "
                         f"{owners['train'][pack, uuid]} vs {owners['val'][pack, uuid]}")
    return selected, aliases


def verify_index(path, selection, rules):
    with closing(connect_readonly(path)) as database:
        if database.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError(f"SQLite integrity check failed: {path}")
        values = {row[0]: row[1] for row in database.execute("SELECT key,value FROM metadata")}
    if not {"episode_identity_sha256", "rules"} <= values.keys():
        raise ValueError(f"{path}: index has no verifiable identities/rules")
    return read_index(path, selection, rules), values["episode_identity_sha256"]


def freeze_index(source_path, target, original, selected, rules):
    """Reuse an already selected index or project the source-local shard."""
    if not source_path.is_file():
        raise FileNotFoundError(f"missing offline task index: {source_path}")
    target.parent.mkdir(parents=True, exist_ok=False)
    with closing(connect_readonly(source_path)) as database:
        row = database.execute("SELECT value FROM metadata WHERE key='episode_identity_sha256'").fetchone()
    selected_digest = episode_identity_sha256(selected)
    if row is not None and row[0] == selected_digest:
        cached, _ = verify_index(source_path, selected, rules)
        shutil.copyfile(source_path, target)
        return selected_digest, cached["blocks"]
    cached, _ = verify_index(source_path, original, rules)
    positions = {identity: position for position, identity in enumerate(selected.ids)}
    rebase = {old: positions[identity] for old, identity in enumerate(original.ids) if identity in positions}
    fields = ("episode_lengths", "episode_contexts", "language_identities")
    blocks = sorted(((rebase[episode], rule, anchors) for episode, rule, anchors in cached["blocks"]
                     if episode in rebase), key=lambda block: block[0])
    counts = Counter()
    for _, rule, anchors in blocks:
        counts[rules[rule].name] += len(anchors)
    if not blocks:
        raise ValueError(f"{target}: no eligible task windows after deduplication")
    name = selected.config["name"]
    old_positions = sorted(rebase, key=rebase.__getitem__)
    projected = SimpleNamespace(
        episodes=selected, rules=rules, blocks=blocks, counts=counts, filtered_counts={},
        prepared_packs={name: {row[1] for row in selected.rows}},
        source_counts={name: len(selected)},
        **{field: [cached[field][position] for position in old_positions] for field in fields},
    )
    write_index(target, projected)
    return selected_digest, blocks


def bind_selection(path, selection):
    with closing(sqlite3.connect(path)) as database, database:
        database.execute("CREATE TABLE IF NOT EXISTS published_rows (position INTEGER PRIMARY KEY,"
                         "episode_id INTEGER NOT NULL, pack TEXT NOT NULL, key TEXT NOT NULL,"
                         "uuid TEXT NOT NULL, length INTEGER NOT NULL)")
        database.execute("DELETE FROM published_rows")
        database.executemany("INSERT INTO published_rows VALUES (?,?,?,?,?,?)",
                             ((position, *row) for position, row in enumerate(selection.rows)))


def split_record(index, selection, identity):
    return {"index": file_record(index), "episodes": len(selection),
            "ordered_episode_sha256": identity}


def alias_counts(aliases):
    counts = defaultdict(Counter)
    for alias in aliases:
        counts[alias["split"]][(alias["kept"], alias["dropped"])] += 1
    return {split: [{"kept": kept, "dropped": dropped, "count": count}
                    for (kept, dropped), count in sorted(counts[split].items())] for split in SPLITS}
