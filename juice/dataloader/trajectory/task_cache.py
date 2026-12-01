"""Persist trajectory task indexes with rules and ordered episode identities."""

from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import asdict
import base64
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile

import numpy as np

from juice.dataloader.common.trajectory_cache_io import read_index_connection
from juice.dataloader.trajectory.catalog import writable_output
from juice.dataloader.trajectory.common.schema import CameraCalibration, EpisodeRef, LanguageSegment


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def index_path(directory, prefix="tasks"):
    directory = Path(directory)
    paths = sorted(directory.glob(f"{prefix}.sqlite")) + sorted(directory.glob(f"{prefix}-*.sqlite"))
    if len(paths) > 1:
        raise ValueError(f"multiple trajectory task indexes in {directory}; select a single index directory")
    return paths[0] if paths else directory / f"{prefix}.sqlite"


def _pack(value):
    if isinstance(value, CameraCalibration):
        return ["camera_calibration", _pack(asdict(value))]
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise ValueError("trajectory context arrays must not have object dtype")
        return ["ndarray", [value.dtype.str, list(value.shape), base64.b64encode(value.tobytes()).decode("ascii")]]
    if isinstance(value, np.generic):
        return ["numpy_scalar", _pack(np.asarray(value))]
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
    if kind == "camera_calibration":
        return CameraCalibration(**_unpack(content))
    if kind == "ndarray":
        dtype, shape, data = content
        return np.frombuffer(base64.b64decode(data), dtype=np.dtype(dtype)).reshape(shape).copy()
    if kind == "numpy_scalar":
        return _unpack(content)[()]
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


def episode_identity_sha256(episodes):
    digest = hashlib.sha256()
    if frames_digest := getattr(episodes, "bad_frames_sha256", None):
        digest.update((_json({"bad_frames_sha256": frames_digest}) + "\n").encode())
    if hasattr(episodes, "index_rows"):
        name = episodes.config["name"]
        selected = set(episodes.ids)
        rows = {identity: (name, pack, key, uuid, length)
                for identity, pack, key, uuid, length in episodes.index_rows() if identity in selected}
        identities = (rows[identity] for identity in episodes.ids)
    else:
        identities = ((ref.source, ref.path, ref.key, ref.uuid, ref.length)
                      for ref in (episode.ref for episode in episodes))
    for identity in identities:
        digest.update((_json(identity) + "\n").encode("utf-8"))
    return digest.hexdigest()


def bind_index_rows(connection, rows):
    connection.execute("CREATE TABLE published_rows (position INTEGER PRIMARY KEY,"
                       "episode_id INTEGER NOT NULL, pack TEXT NOT NULL, key TEXT NOT NULL,"
                       "uuid TEXT NOT NULL, length INTEGER NOT NULL)")
    connection.executemany("INSERT INTO published_rows VALUES (?,?,?,?,?,?)",
                           ((position, *row) for position, row in enumerate(rows)))


def write_index(path, dataset, *, published_rows=None, ordered_digest=None):
    path = writable_output(path)
    identity_sha256 = ordered_digest or episode_identity_sha256(dataset.episodes)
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
            connection.executemany("INSERT INTO episodes VALUES (?,?,?,?)", (
                (position, length, _json(language), _encode_context(context))
                for position, (length, language, context) in enumerate(
                    zip(dataset.episode_lengths, dataset.language_identities, dataset.episode_contexts))))
            def blocks():
                for position, (episode, rule, anchors) in enumerate(dataset.blocks):
                    if isinstance(anchors, range):
                        yield position, episode, rule, anchors.start, anchors.stop, anchors.step, None
                    else:
                        yield position, episode, rule, None, None, None, np.asarray(anchors, dtype="<i8").tobytes()
            connection.executemany("INSERT INTO blocks VALUES (?,?,?,?,?,?,?)", blocks())
            connection.executemany("INSERT INTO metadata VALUES (?,?)", [
                ("counters", _json(counters)), ("rules", _json([asdict(rule) for rule in dataset.rules])),
                ("episode_identity_sha256", identity_sha256),
            ])
            if published_rows is not None:
                bind_index_rows(connection, published_rows)
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_index(path, episodes, rules, *, allow_empty=False):
    cached, _ = _read_index(path, episodes, rules, allow_empty)
    return cached


def inspect_index(path, episodes, rules=None, *, reader=None, ordered_digest=None, allow_empty=True):
    return _read_index(path, episodes, rules, allow_empty, reader=reader, ordered_digest=ordered_digest)


def _read_index(path, episodes, rules, allow_empty, *, reader=None, ordered_digest=None):
    with (read_index_connection(path) if reader is None else nullcontext(reader)) as connection:
        metadata = dict(connection.execute("SELECT key,value FROM metadata"))
        rule_status = "not_recorded"
        if "rules" in metadata:
            stored_rules = json.loads(metadata["rules"])
            if rules is None:
                from juice.dataloader.trajectory.tasks import TaskRule

                rules = [TaskRule(**rule) for rule in stored_rules]
                rule_status = "stored"
            elif stored_rules != [asdict(rule) for rule in rules]:
                raise ValueError("trajectory task rules differ; prepare a separate index")
            else:
                rule_status = "verified"
        if ("episode_identity_sha256" in metadata
                and metadata["episode_identity_sha256"] != (ordered_digest or episode_identity_sha256(episodes))):
            raise ValueError("trajectory task cache episode identity or order differs; prepare a separate index")
        missing = sorted({"rules", "episode_identity_sha256"} - metadata.keys())
        if missing:
            if getattr(episodes, "bad_frames_sha256", None):
                raise ValueError("trajectory task cache must verify bad_frames identity and rules; prepare a separate index")
            print(json.dumps({"event": "trajectory_task_index_legacy", "path": str(path),
                              "missing_metadata": missing}), flush=True)
        counters = json.loads(metadata["counters"])
        rule_count = len(rules) if rules is not None else None
        lengths, language, contexts = [], [], []
        for position, length, identity, context in connection.execute(
                "SELECT position,length,language,context FROM episodes ORDER BY position"):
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
            if (position != len(blocks) or not 0 <= episode < len(episodes)
                    or rule < 0 or (rule_count is not None and rule >= rule_count)):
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
            counts[rules[rule].name if rules is not None else rule] += len(anchors)
        expected = Counter(counters["counts"])
        counts_match = counts == expected if rules is not None else sorted(counts.values()) == sorted(expected.values())
        if (not ends and not allow_empty) or not counts_match:
            raise ValueError("trajectory task cache counts mismatch")
    return ({"blocks": blocks, "ends": ends, "episode_lengths": lengths,
             "language_identities": language, "episode_contexts": contexts,
             "prepared_packs": defaultdict(set, {name: set(paths) for name, paths in counters["packs"].items()}),
             "counts": counts, "filtered_counts": Counter(counters["filtered"]),
             "source_counts": Counter(counters["sources"])},
            {"identity": "verified" if "episode_identity_sha256" in metadata else "legacy_lengths_only",
             "rules": rule_status})


def read_bound_index(path, record, rules):
    from types import SimpleNamespace

    with read_index_connection(path, expected=record["index"]) as connection:
        rows = list(connection.execute(
            "SELECT episode_id,pack,key,uuid,length FROM published_rows ORDER BY position"))
        if len(rows) != record["episodes"]:
            raise ValueError(f"{path}: frozen episode count mismatch")
        class Selection(SimpleNamespace):
            def __len__(self):
                return len(self.lengths)

        selection = Selection(lengths=[row[4] for row in rows])
        index, status = _read_index(path, selection, rules, False, reader=connection,
                                    ordered_digest=record["ordered_episode_sha256"])
        if status != {"identity": "verified", "rules": "verified"}:
            raise ValueError(f"{path}: frozen index must bind rules and ordered episodes")
        return rows, index
