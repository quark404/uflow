"""Verify, project and bind immutable published trajectory task indexes."""

from collections import Counter, defaultdict
from contextlib import closing, nullcontext
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory, mkdtemp
from types import SimpleNamespace

from juice.dataloader.common.trajectory_cache_io import read_index_connection
from juice.dataloader.trajectory.catalog import RAW_CLEAN_ADAPTER, completed_catalog_report, connect_readonly, verify_publication
from juice.dataloader.trajectory.common.publication import (
    BAD_FRAMES, LOGICAL_EPISODE_SPLIT, NORM_STATS, QA_REPORT, RECEIPT, REJECTED_EPISODES,
    SPLIT_MANIFEST, VERSION_MARKER, read_publication,
)
from juice.dataloader.trajectory.task_cache import bind_index_rows, episode_identity_sha256, inspect_index, write_index
from scripts.launch.cluster_profiles import STORAGE


INDEX_RECEIPT = "index_receipt.json"
SPLITS = ("train", "val")
BUCKET_MOUNT = Path(STORAGE["bucket_mount"])


def write_json(path, value):
    atomic_create(path, (json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode())


def atomic_create(path, payload):
    """Commit a complete file without replacing an existing target."""
    path = Path(path)
    if os.path.lexists(path):
        raise FileExistsError(path)
    prefix = f".{path.name}-"
    staging = (nullcontext(mkdtemp(dir=path.parent, prefix=prefix)) if path.parent.resolve().is_relative_to(BUCKET_MOUNT)
               else TemporaryDirectory(dir=path.parent, prefix=prefix))
    with staging as scratch:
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


def load_bytes(path, observed=None):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or non-regular artifact: {path}")
    before = version_stamp(path)
    payload = path.read_bytes()
    if before[0] != len(payload) or before != version_stamp(path):
        raise ValueError(f"artifact changed while reading: {path}")
    if observed is not None:
        observed[str(path)] = before
    return payload


def content_record(payload):
    return {"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def load_bound(path, expected, observed=None):
    payload = load_bytes(path, observed)
    if content_record(payload) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return payload


def inside(root, relative):
    path = root / relative
    resolved = path.resolve()
    if not resolved.is_relative_to(root) or resolved != path or resolved == root:
        raise ValueError(f"unsafe artifact path: {path}")
    return path


def index_reference(base, value):
    path = Path(value)
    if not path.is_relative_to(base) or path.parent == base or path.name != "tasks.sqlite":
        raise ValueError(f"invalid external index: {path}")
    return inside(base, path.relative_to(base))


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


def publication_inputs(source, publication=None):
    name = source["name"]
    if (source.get("split_policy") != LOGICAL_EPISODE_SPLIT
            or source["representations"]["action"] != "eef8" or "task_index" in source):
        raise ValueError(f"{name}: require a logical EEF8 publication without a legacy task index override")
    root = Path(source["publication_root"])
    receipt, stats = publication if publication is not None else read_publication(root, name, source["camera_layout"])
    paths = [root / field for field in
             (RECEIPT, VERSION_MARKER, "source.yaml", NORM_STATS, QA_REPORT, REJECTED_EPISODES)]
    if stats.get("bad_frames_sha256"):
        paths.append(root / BAD_FRAMES)
    if "osc" in receipt["eef8_contract"]:
        paths.append(root / SPLIT_MANIFEST)
    paths.append(Path(source["catalog"]))
    bound = {str(path): file_record(path) for path in paths}
    rows = {split: [] for split in SPLITS}
    with closing(connect_readonly(source["catalog"])) as database:
        report = completed_catalog_report(database, name, camera=source["primary_camera"])
        if report.get("storage") == RAW_CLEAN_ADAPTER:
            raise ValueError(f"{name}: published EEF8 requires an LMDB Catalog")

        def episodes():
            query = ("SELECT id,pack,key,uuid,length,split,status,task,"
                     "json_extract(header, '$.metadata.camera_mapping') AS camera_mapping FROM episodes ORDER BY pack,key")
            for row in database.execute(query):
                yield row
                rows[row["split"]].append(tuple(row)[:5])

        verify_publication(
            source, list(database.execute("SELECT split,path FROM packs")), report, episodes=episodes(),
            publication=(receipt, stats))
    selections = {split: IndexSelection(source, selected, stats.get("bad_frames_sha256")) for split, selected in rows.items()}
    return {"version": receipt["version"], "inputs": bound}, selections, (report, receipt)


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
            selected[name][split] = (episodes if len(rows) == len(episodes) else
                                     IndexSelection(episodes.config, rows, episodes.bad_frames_sha256))
    leaks = owners["train"].keys() & owners["val"].keys()
    if leaks:
        pack, uuid = min(leaks)
        raise ValueError(f"train/val overlap ({len(leaks)}): {(pack, uuid)}; "
                         f"{owners['train'][pack, uuid]} vs {owners['val'][pack, uuid]}")
    return selected, aliases


def verify_index(path, database, selection, rules, identity):
    if database.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
        raise ValueError(f"SQLite integrity check failed: {path}")
    cached, status = inspect_index(path, selection, rules, reader=database, ordered_digest=identity, allow_empty=False)
    if status != {"identity": "verified", "rules": "verified"}:
        raise ValueError(f"{path}: index has no verifiable identities/rules")
    return cached


def freeze_index(source_path, target, original, selected, rules, *, expected=None, reuse=False):
    """Reuse an already selected index or project the source-local shard."""
    if not source_path.is_file():
        raise FileNotFoundError(f"missing offline task index: {source_path}")
    selected_digest = episode_identity_sha256(selected)
    with read_index_connection(source_path, expected=expected) as database:
        row = database.execute("SELECT value FROM metadata WHERE key='episode_identity_sha256'").fetchone()
        unchanged = row is not None and row[0] == selected_digest
        selection = selected if unchanged else original
        identity = selected_digest if selection is selected else episode_identity_sha256(original)
        cached = verify_index(source_path, database, selection, rules, identity)
        bound = database.execute("SELECT 1 FROM sqlite_master WHERE name='published_rows'").fetchone() is not None
        if bound and unchanged:
            rows = database.execute("SELECT episode_id,pack,key,uuid,length FROM published_rows ORDER BY position")
            if any(tuple(row) != episode for row, episode in zip(rows, selected.rows, strict=True)):
                raise ValueError(f"{source_path}: frozen episode rows disagree with Catalog")
    if unchanged and bound and reuse:
        return index_split_record(expected, selected, selected_digest), cached["blocks"], source_path
    target.parent.mkdir(parents=True, exist_ok=False)
    if unchanged:
        shutil.copyfile(source_path, target)
        copied = file_record(target)
        if expected is not None and copied != expected:
            raise ValueError(f"SHA-256 mismatch: {target}")
        if not bound:
            with closing(sqlite3.connect(target)) as database, database:
                bind_index_rows(database, selected.rows)
            copied = file_record(target)
        return index_split_record(copied, selected, selected_digest), cached["blocks"], target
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
    write_index(target, projected, published_rows=selected.rows, ordered_digest=selected_digest)
    return split_record(target, selected, selected_digest), blocks, target


def split_record(index, selection, identity):
    return index_split_record(file_record(index), selection, identity)


def index_split_record(record, selection, identity):
    return {"index": record, "episodes": len(selection), "ordered_episode_sha256": identity}


def alias_counts(aliases):
    counts = defaultdict(Counter)
    for alias in aliases:
        counts[alias["split"]][(alias["kept"], alias["dropped"])] += 1
    return {split: [{"kept": kept, "dropped": dropped, "count": count}
                    for (kept, dropped), count in sorted(counts[split].items())] for split in SPLITS}
