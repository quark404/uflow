"""Opt-in persisted trajectory task indexes for catalog-backed sources."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sqlite3
import stat
import sys
import tempfile

import numpy as np

from juice.dataloader.trajectory.abc130k.annotations import annotation_path
from juice.dataloader.trajectory.catalog import CatalogEpisodes, fingerprint, writable_output
from juice.dataloader.trajectory.common.schema import EpisodeRef, LanguageSegment
from juice.dataloader.common.trajectory_cache_io import compatible_code_hash, read_index_connection


VERSION = 1


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _without_holdout(value):
    if isinstance(value, dict):
        return {key: _without_holdout(item) for key, item in value.items()
                if key not in ("validation_episodes", "validation_seed", "xyz_statistics_sha256")}
    if isinstance(value, list):
        return [_without_holdout(item) for item in value]
    return value


def _file_hash(path):
    before = Path(path).stat()
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    after = Path(path).stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise ValueError(f"file changed while hashing: {path}")
    return digest.hexdigest()


def _annotation_hash(path):
    if path is None:
        return "invalid-identity"
    try:
        before = path.stat()
        signature = [before.st_mode, before.st_size, before.st_mtime_ns, before.st_ino]
        if not stat.S_ISREG(before.st_mode):
            return ["not-a-file", signature]
        if before.st_size > 8 * 1024 * 1024:
            return ["oversized", signature]
        result = _file_hash(path)
        after = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return "missing"
    if signature != [after.st_mode, after.st_size, after.st_mtime_ns, after.st_ino]:
        raise ValueError(f"annotation changed while hashing: {path}")
    return [signature, result]


def task_code_identity():
    root = Path(__file__).resolve().parents[2]
    manifest = json.loads(Path(__file__).with_name("cache_identity.json").read_text())
    identity = {}
    for entry in manifest["files"]:
        digest = _file_hash(root / entry["path"])
        identity[entry["logical_path"]] = (
            entry["compatible_sha256"] if digest == entry["relocated_sha256"]
            else compatible_code_hash(digest))
    return identity


def snapshot_key(episodes, sources, rules, cameras, image_size, cfg, tokenizer, preparation):
    def local_identity():
        if not isinstance(episodes, CatalogEpisodes):
            raise ValueError("trajectory task cache requires a catalog-backed source")
        token_identity = None
        if tokenizer is not None:
            backend = getattr(tokenizer, "backend_tokenizer", None)
            if backend is None or not callable(getattr(backend, "to_str", None)):
                raise ValueError("trajectory task cache requires a serializable fast tokenizer")
            token_identity = {
                "type": [type(tokenizer).__module__, type(tokenizer).__qualname__],
                "backend": backend.to_str(),
                "special_tokens": tokenizer.special_tokens_map,
                "unk_token_id": getattr(tokenizer, "unk_token_id", None),
                "add_bos_token": getattr(tokenizer, "add_bos_token", None),
                "add_eos_token": getattr(tokenizer, "add_eos_token", None),
                "legacy": getattr(tokenizer, "legacy", None),
            }
        identity = {
            "version": VERSION,
            "episode_config": episodes.config_signature,
            "ids": hashlib.sha256(episodes.ids.tobytes()).hexdigest(),
            "lengths": hashlib.sha256(episodes.lengths.tobytes()).hexdigest(),
            "sources": sources,
            "rules": [asdict(rule) for rule in rules],
            "cameras": cameras,
            "image_size": image_size,
            "validation": {name: getattr(cfg, name) for name in
                           ("action_mode", "action_dim", "action_normalization", "text_canvas")},
            "tokenizer": token_identity,
            "versions": {name: importlib.metadata.version(name) for name in
                         ("numpy", "torch", "transformers", "tokenizers", "lmdb")},
            "python": list(sys.version_info[:3]),
            "code": task_code_identity(),
        }
        if episodes.config["adapter"] != "abc130k_lmdb":
            identity["episode_config"] = _json(_without_holdout(json.loads(episodes.config_signature)))
            identity["sources"] = _without_holdout(sources)
            root = Path(__file__).resolve().parent
            files = ("common/conversion.py", "common/representation.py",
                     "collection_task_cache.py", "loader.py", "task_cache.py", "tasks.py")
            identity["hwm_code"] = {name: _file_hash(root / name) for name in files}
            identity["state_dim"] = cfg.state_dim
            if episodes.config["adapter"] == "hwm_representation_lmdb":
                from juice.dataloader.trajectory.common.conversion import source_contract

                contract = source_contract(episodes.config["name"])
                urdf = contract["kinematics"]
                if _file_hash(urdf["urdf_path"]) != urdf["urdf_sha256"]:
                    raise ValueError("HWM source URDF SHA256 mismatch")
                identity["kinematics"] = contract
                identity["kinematics_versions"] = {
                    name: importlib.metadata.version(name) for name in ("scipy", "pytorch-kinematics")}
        return identity

    identity = preparation.checked(local_identity)
    preparation.agree(identity)

    catalog_hash = preparation.checked(lambda: _file_hash(episodes.config["catalog"]))
    preparation.agree(catalog_hash)

    with ExitStack() as resources:
        connection = preparation.checked(lambda: resources.enter_context(
            read_index_connection(episodes.config["catalog"], named_rows=True)))
        def check_packs():
            if preparation.rank != 0:
                return
            paths = set()
            for start in range(0, len(episodes), 256):
                ids = [int(value) for value in episodes.ids[start:start + 256]]
                placeholders = ",".join("?" for _ in ids)
                paths.update(row["pack"] for row in connection.execute(
                    f"SELECT DISTINCT pack FROM episodes WHERE split=? AND status='ready' AND id IN ({placeholders})",
                    [episodes.split, *ids]))
            for path in sorted(paths):
                row = connection.execute("SELECT fingerprint FROM packs WHERE path=? AND split=?",
                                         (path, episodes.split)).fetchone()
                if row is None:
                    raise ValueError(f"source pack missing from catalog: {path}")
                expected = row["fingerprint"]
                if fingerprint(path) != expected:
                    raise ValueError(f"source pack changed since catalog preparation: {path}")

        preparation.checked(check_packs)
        annotation = episodes.config.get("annotations")
        digest = hashlib.sha256()
        if annotation:
            with ThreadPoolExecutor(max_workers=preparation.io_threads) as pool:
                def chunk(bounds):
                    ids = [int(value) for value in episodes.ids[bounds[0]:bounds[1]]]
                    placeholders = ",".join("?" for _ in ids)
                    rows = {row["id"]: row for row in connection.execute(
                        f"SELECT id,pack,key,uuid,task,length FROM episodes WHERE split=? AND status='ready' AND id IN ({placeholders})",
                        [episodes.split, *ids])}
                    if len(rows) != len(ids):
                        raise ValueError("selected episodes changed in the catalog")
                    paths = []
                    for identity in ids:
                        row = rows[identity]
                        reference = EpisodeRef(episodes.config["name"], episodes.split, row["pack"], row["key"],
                                               row["uuid"], row["task"], row["length"])
                        try:
                            paths.append(annotation_path(annotation["root"], reference))
                        except ValueError:
                            paths.append(None)
                    return list(pool.map(_annotation_hash, paths))

                jobs = ((start, min(start + 256, len(episodes))) for start in range(0, len(episodes), 256))
                for _, hashes in preparation.map(chunk, jobs):
                    digest.update(_json(hashes).encode())
    identity.update(catalog_sha256=catalog_hash, annotations_sha256=digest.hexdigest())
    return hashlib.sha256(_json(identity).encode()).hexdigest()


def _pack(value):
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("trajectory context keys must be strings")
        return ["dict", [[key, _pack(item)] for key, item in value.items()]]
    if isinstance(value, (tuple, list)):
        return ["tuple" if isinstance(value, tuple) else "list", [_pack(item) for item in value]]
    if value is None or type(value) in (str, int, float, bool):
        return ["value", value]
    raise ValueError(f"unsupported trajectory context value: {type(value).__name__}")


def _unpack(value):
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("invalid trajectory context")
    kind, content = value
    if kind == "dict":
        return {key: _unpack(item) for key, item in content}
    if kind in ("tuple", "list"):
        items = [_unpack(item) for item in content]
        return tuple(items) if kind == "tuple" else items
    if kind == "value" and (content is None or type(content) in (str, int, float, bool)):
        return content
    raise ValueError("invalid trajectory context value")


def _encode_context(context):
    if context is None:
        return None
    return _json(_pack({**context, "reference": asdict(context["reference"]),
                        "language_segments": [asdict(segment) for segment in context["language_segments"]]}))


def _decode_context(value):
    if value is None:
        return None
    context = _unpack(json.loads(value))
    context["reference"] = EpisodeRef(**context["reference"])
    context["cameras"] = tuple(context["cameras"])
    context["language_segments"] = tuple(
        LanguageSegment(**{**segment, "variants": tuple(segment["variants"])})
        for segment in context["language_segments"])
    return context


def _digest_row(digest, kind, values):
    digest.update((_json([kind, *values]) + "\n").encode())


def write_index(path, key, dataset):
    path = writable_output(path)
    descriptor, temporary = tempfile.mkstemp(prefix=".trajectory-index-", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    try:
        with sqlite3.connect(temporary) as connection:
            connection.executescript("""
                CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE episodes (position INTEGER PRIMARY KEY, length INTEGER NOT NULL,
                                       language TEXT NOT NULL, context TEXT);
                CREATE TABLE blocks (position INTEGER PRIMARY KEY, episode INTEGER NOT NULL,
                                     rule INTEGER NOT NULL, start INTEGER, stop INTEGER, stride INTEGER, anchors BLOB);
            """)
            counters = {"counts": dict(dataset.counts), "filtered": dict(dataset.filtered_counts),
                        "sources": dict(dataset.source_counts),
                        "packs": {source: sorted(paths) for source, paths in dataset.prepared_packs.items()}}
            counters_json = _json(counters)
            digest = hashlib.sha256()
            _digest_row(digest, "counters", [counters_json])
            def episode_rows():
                for position, (length, language, context) in enumerate(
                        zip(dataset.episode_lengths, dataset.language_identities, dataset.episode_contexts)):
                    row = (position, length, _json(language), _encode_context(context))
                    _digest_row(digest, "episode", row)
                    yield row
            connection.executemany("INSERT INTO episodes VALUES (?,?,?,?)", episode_rows())
            def blocks():
                for position, (episode, rule, anchors) in enumerate(dataset.blocks):
                    if isinstance(anchors, range):
                        row = (position, episode, rule, anchors.start, anchors.stop, anchors.step, None)
                    else:
                        row = (position, episode, rule, None, None, None, np.asarray(anchors, dtype="<i8").tobytes())
                    _digest_row(digest, "block", [*row[:-1], row[-1].hex() if row[-1] is not None else None])
                    yield row
            connection.executemany("INSERT INTO blocks VALUES (?,?,?,?,?,?,?)", blocks())
            connection.executemany("INSERT INTO metadata VALUES (?,?)",
                                   [("key", key), ("version", str(VERSION)), ("counters", counters_json),
                                    ("sha256", digest.hexdigest())])
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_index(path, key, episodes, rules, *, allow_empty=False):
    with read_index_connection(path) as connection:
        if connection.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("trajectory task cache failed integrity check")
        metadata = dict(connection.execute("SELECT key,value FROM metadata"))
        if metadata.get("key") != key or metadata.get("version") != str(VERSION):
            raise ValueError("trajectory task cache identity mismatch")
        counters = json.loads(metadata["counters"])
        digest = hashlib.sha256()
        _digest_row(digest, "counters", [metadata["counters"]])
        lengths, language, contexts = [], [], []
        for position, length, identity, context in connection.execute(
                "SELECT position,length,language,context FROM episodes ORDER BY position"):
            _digest_row(digest, "episode", [position, length, identity, context])
            if position != len(lengths) or position >= len(episodes) or length != int(episodes.lengths[position]):
                raise ValueError("trajectory task cache episode mismatch")
            lengths.append(length)
            parsed = json.loads(identity)
            language.append(tuple(parsed) if isinstance(parsed, list) else parsed)
            contexts.append(_decode_context(context))
        if len(lengths) != len(episodes):
            raise ValueError("trajectory task cache episode count mismatch")
        blocks, ends, counts = [], [], Counter()
        for position, episode, rule, start, stop, stride, raw in connection.execute(
                "SELECT position,episode,rule,start,stop,stride,anchors FROM blocks ORDER BY position"):
            _digest_row(digest, "block", [position, episode, rule, start, stop, stride,
                                          raw.hex() if raw is not None else None])
            if position != len(blocks) or not 0 <= episode < len(episodes) or not 0 <= rule < len(rules):
                raise ValueError("invalid trajectory task cache block")
            if raw is None:
                if any(type(value) is not int for value in (start, stop, stride)) or stride <= 0:
                    raise ValueError("invalid trajectory task cache range")
                anchors = range(start, stop, stride)
            else:
                if any(value is not None for value in (start, stop, stride)) or len(raw) % 8:
                    raise ValueError("invalid trajectory task cache anchors")
                anchors = np.frombuffer(raw, dtype="<i8").copy()
                if len(anchors) > 1 and (np.diff(anchors) <= 0).any():
                    raise ValueError("trajectory task cache anchors not ordered")
            if not len(anchors) or min(anchors[0], anchors[-1]) < 0 or max(anchors[0], anchors[-1]) >= lengths[episode]:
                raise ValueError("trajectory task cache anchors out of range")
            blocks.append((episode, rule, anchors))
            ends.append((ends[-1] if ends else 0) + len(anchors))
            counts[rules[rule].name] += len(anchors)
        if (not ends and not allow_empty) or counts != Counter(counters["counts"]) or digest.hexdigest() != metadata.get("sha256"):
            raise ValueError("trajectory task cache counts mismatch")
    return {"blocks": blocks, "ends": ends, "episode_lengths": lengths,
            "language_identities": language, "episode_contexts": contexts,
            "prepared_packs": defaultdict(set, {name: set(paths) for name, paths in counters["packs"].items()}),
            "counts": counts, "filtered_counts": Counter(counters["filtered"]),
            "source_counts": Counter(counters["sources"])}
