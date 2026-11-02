"""Build full native Cambrian10M as physical content-hash shards of one logical dataset."""

import argparse
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import queue
import shutil
import sqlite3
import tarfile
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from data.image_text_lmdb.plan import checked_path
from data.image_text_lmdb.repack import Package, now, publish_metadata, validate_package
from data.image_text_lmdb.normalization import digest
from data.juice_pretrain_vqa.download import write_json
from data.juice_pretrain_vqa.prepare_lmdb import classify, digest_file, safe_path
from juice.data.adapters.cambrian_vqa import IMAGE_TAG, PROBE_HASHES, SHORT_CUE, normalized_row
from juice.data.adapters.lmdb_vqa import COMPONENTS
from juice.data.catalog import load_inventory
from juice.data.lmdb_reader import ImageReader
from juice.data.lmdb_writer import Writer


REVISION = "a087b9234c59bc6c64e7e4a091a6a618cb887132"
ANNOTATION_SHA256 = "72392e70d3e08027a94f20ff7638b18e9cbf87284c4c355ffb4f07ab12fe2923"
NEW_MEDIA_ROOT = Path("/jfs-public/smartauto/users/yaoting.huang-labs/uflow-data/cambrian10m_raw_v1/media")
TRAIN_PREFIXES = frozenset({
    "Q-Instruct-DB", "ai2d", "chartqa", "clevr", "docvqa", "dvqa", "gqa", "hfdata",
    "lnqa", "ocr_vqa", "oodvqa", "pathvqa", "scienceqa", "tallyqa", "vg", "vizwiz",
})


def connection(path, readonly=False):
    database = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) if readonly else sqlite3.connect(path)
    database.execute("PRAGMA cache_size=-262144")
    database.execute("PRAGMA temp_store=MEMORY")
    database.execute("PRAGMA busy_timeout=120000")
    return database


def index_annotations(annotation, work, scratch=None):
    annotation = checked_path(annotation)
    work = checked_path(work)
    work.mkdir(parents=True, exist_ok=False)
    temporary = None
    database_path = work / "annotations.sqlite"
    if scratch is not None:
        if shutil.disk_usage(scratch).free < 40 << 30:
            raise ValueError("annotation conversion scratch requires 40 GiB free")
        temporary = tempfile.TemporaryDirectory(prefix="uflow-cambrian10m-", dir=scratch)
        database_path = Path(temporary.name) / "annotations.sqlite"
    database = connection(database_path)
    database.executescript("""
        PRAGMA journal_mode=OFF;
        PRAGMA synchronous=OFF;
        CREATE TABLE groups (asset TEXT PRIMARY KEY, paths TEXT NOT NULL, image_count INTEGER NOT NULL,
                             prefix TEXT NOT NULL, heldout INTEGER NOT NULL DEFAULT 0, materialized INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE pairs (identity TEXT PRIMARY KEY, asset TEXT NOT NULL, kind TEXT NOT NULL,
                            question TEXT NOT NULL, answer TEXT NOT NULL, line INTEGER NOT NULL, turn INTEGER NOT NULL,
                            origin TEXT NOT NULL, original_id TEXT NOT NULL, occurrences INTEGER NOT NULL DEFAULT 1);
        CREATE TABLE dialogues (line INTEGER PRIMARY KEY, asset TEXT, payload TEXT NOT NULL);
        CREATE TABLE text_only (line INTEGER PRIMARY KEY, payload TEXT NOT NULL);
    """)
    probes = set(PROBE_HASHES.read_text().splitlines())
    counts, prefixes = Counter(), Counter()
    checksum = hashlib.sha256()
    started = time.monotonic()
    try:
        with annotation.open("rb") as stream, (work / "rejected.jsonl").open("x") as rejected:
            for line_number, payload in enumerate(stream, 1):
                checksum.update(payload)
                row = json.loads(payload)
                counts["rows"] += 1
                images = row.get("image")
                if images is None or images == []:
                    database.execute("INSERT INTO text_only VALUES (?,?)", (line_number, payload.decode().strip()))
                    counts["images_00_rows"] += 1
                    continue
                paths = [safe_path(value) for value in (images if isinstance(images, list) else [images])]
                paths_json = json.dumps(paths, ensure_ascii=False)
                asset = hashlib.sha256(paths_json.encode()).hexdigest()
                prefix = paths[0].split("/", 1)[0]
                normalized = normalized_row(row)
                if normalized is None:
                    counts["invalid_dialogues"] += 1
                    rejected.write(json.dumps({"line": line_number, "reason": "invalid_conversations"}) + "\n")
                    continue
                row_hash = hashlib.sha1((json.dumps(normalized, ensure_ascii=False) + "\n").encode()).hexdigest()
                heldout = int(row_hash in probes)
                database.execute("""INSERT INTO groups(asset,paths,image_count,prefix,heldout) VALUES (?,?,?,?,?)
                    ON CONFLICT(asset) DO UPDATE SET heldout=MAX(heldout,excluded.heldout)""",
                    (asset, paths_json, len(paths), prefix, heldout))
                database.execute("INSERT INTO dialogues VALUES (?,?,?)", (line_number, asset, payload.decode().strip()))
                prefixes[prefix] += 1
                counts[f"images_{len(paths):02d}_rows"] += 1
                counts["probe_rows"] += heldout
                turns = normalized["conversations"]
                for turn in range(0, len(turns), 2):
                    pair = turns[turn:turn + 2]
                    if len(pair) != 2 or [item.get("from") for item in pair] != ["human", "gpt"]:
                        counts["invalid_pairs"] += 1
                        rejected.write(json.dumps({"line": line_number, "turn": turn, "reason": "invalid_roles"}) + "\n")
                        continue
                    question = SHORT_CUE.sub("", IMAGE_TAG.sub("", pair[0]["value"])).strip()
                    answer = IMAGE_TAG.sub("", pair[1]["value"]).strip()
                    if not question or not answer:
                        counts["invalid_pairs"] += 1
                        continue
                    kind = classify(question)
                    identity = hashlib.sha256(json.dumps([paths, question, answer], ensure_ascii=False).encode()).hexdigest()
                    database.execute("""INSERT INTO pairs VALUES (?,?,?,?,?,?,?,?,?,1)
                        ON CONFLICT(identity) DO UPDATE SET occurrences=occurrences+1""",
                        (identity, asset, kind, question, answer, line_number, turn,
                         str(row.get("source", "")), str(row.get("id", ""))))
                    counts[f"{kind}_pairs_before_dedup"] += 1
                if line_number % 50000 == 0:
                    database.commit()
                    progress = {"state": "indexing_annotations", "updated_at": now(),
                                "bytes_read": stream.tell(), "annotation_bytes": annotation.stat().st_size,
                                "elapsed_seconds": time.monotonic() - started, "counts": dict(counts)}
                    write_json(work / "progress.json", progress)
                    print(json.dumps(progress), flush=True)
        database.commit()
        if checksum.hexdigest() != ANNOTATION_SHA256:
            raise ValueError("Cambrian10M annotation SHA256 mismatch")
        database.executescript("""
            CREATE INDEX pairs_asset ON pairs(asset,kind,line,turn);
            CREATE INDEX dialogues_asset ON dialogues(asset);
            CREATE INDEX groups_prefix ON groups(prefix,materialized);
        """)
        database.commit()
        groups = [dict(zip(("prefix", "image_count", "groups", "heldout_groups"), values))
                  for values in database.execute(
                      "SELECT prefix,image_count,COUNT(*),SUM(heldout) FROM groups GROUP BY prefix,image_count")]
        kinds = dict(database.execute("SELECT kind,COUNT(*) FROM pairs GROUP BY kind"))
        report = {"status": "complete", "annotation": str(annotation), "sha256": checksum.hexdigest(),
                  "revision": REVISION, "counts": dict(counts), "prefix_rows": dict(prefixes),
                  "image_groups": groups, "unique_pairs_by_kind": kinds,
                  "text_only_dialogues": database.execute("SELECT COUNT(*) FROM text_only").fetchone()[0],
                  "elapsed_seconds": time.monotonic() - started,
                  "policy": "Temporary conversion work database, not a tokenizer-filtered training sample index. "
                            "Raw dialogues and all native text are retained; delete work DB only after package validation."}
        if temporary is not None:
            write_json(work / "progress.json", {"state": "persisting_conversion_work", "updated_at": now(),
                                               "database_bytes": database_path.stat().st_size})
            database.close()
            shutil.copyfile(database_path, work / "annotations.sqlite")
        write_json(work / "ANNOTATIONS_COMPLETED.json", report)
        return report
    finally:
        database.close()
        if temporary is not None:
            temporary.cleanup()


class ArchiveParts(io.RawIOBase):
    def __init__(self, parts):
        super().__init__()
        self.parts = iter(parts)
        self.current = None
        self.proof = None
        self.checksum = None
        self.bytes_read = 0

    def readable(self):
        return True

    def readinto(self, buffer):
        while True:
            if self.current is None:
                self.proof = next(self.parts, None)
                if self.proof is None:
                    return 0
                path = checked_path(self.proof["path"])
                if path.stat().st_size != self.proof["bytes"]:
                    raise ValueError(f"archive part size changed: {path}")
                self.current = path.open("rb")
                self.checksum = hashlib.sha256()
                self.bytes_read = 0
            length = self.current.readinto(buffer)
            if length:
                self.checksum.update(memoryview(buffer)[:length])
                self.bytes_read += length
                return length
            self.current.close()
            self.current = None
            if self.bytes_read != self.proof["bytes"] or self.checksum.hexdigest() != self.proof["sha256"]:
                raise ValueError(f"archive part SHA256 mismatch: {self.proof['path']}")

    def close(self):
        if self.current is not None:
            self.current.close()
        super().close()


def available_archives(prefix, repository, original, expansion, new_media):
    expected = [entry for entry in repository["files"] if entry["filename"] == f"{prefix}.tar.gz"
                or entry["filename"].startswith(f"{prefix}.tar.gz_part")]
    if not expected:
        raise ValueError(f"no pinned archive for native prefix: {prefix}")
    expected.sort(key=lambda entry: int(entry["filename"].split("_part")[1]) if "_part" in entry["filename"] else 0)
    alternatives = {}
    for root in (expansion, new_media):
        manifest_path = root / "download_manifest.json"
        if not manifest_path.exists():
            continue
        manifest = json.loads(manifest_path.read_text())
        receipts_path = root / "verified_files.jsonl"
        receipts = {}
        if receipts_path.exists():
            for line in receipts_path.read_text().splitlines():
                try:
                    receipt = json.loads(line)
                except json.JSONDecodeError:
                    continue
                receipts[receipt["file"]["relative_path"]] = receipt
        for entry in manifest["files"]:
            receipt = receipts.get(entry["relative_path"])
            path = root / entry["relative_path"]
            if (receipt and entry.get("sha256") == receipt["sha256"] and path.is_file()
                    and path.stat().st_size == entry["bytes"] and path.stat().st_mtime_ns == receipt["mtime_ns"]):
                alternatives[entry["filename"]] = path
    result = []
    for entry in expected:
        path = original / entry["filename"]
        if not path.is_file() or path.stat().st_size != entry["bytes"]:
            path = alternatives.get(entry["filename"])
        if path is None:
            return None
        result.append({**entry, "path": str(checked_path(path))})
    return result


def stream_archive(prefix, parts, database_path, output_queue, stopped):
    database = connection(database_path, readonly=True)
    try:
        wanted = {json.loads(paths)[0]: asset for asset, paths in database.execute(
            "SELECT asset,paths FROM groups WHERE prefix=? AND image_count=1 AND materialized=0", (prefix,))}

        def emit(value):
            while not stopped.is_set():
                try:
                    output_queue.put(value, timeout=1.)
                    return
                except queue.Full:
                    pass
            raise RuntimeError("package writer stopped")

        with ArchiveParts(parts) as raw, io.BufferedReader(raw, 8 << 20) as stream:
            with tarfile.open(fileobj=stream, mode="r|gz") as archive:
                for member in archive:
                    if stopped.is_set():
                        return
                    if not member.isfile():
                        continue
                    name = safe_path(member.name)
                    asset = wanted.pop(name, None)
                    if asset is None:
                        archive.members.clear()
                        continue
                    if not 0 < member.size <= 128 << 20:
                        emit({"event": "invalid_media", "asset": asset, "path": name,
                              "reason": "image_member_size_outside_safety_limit"})
                        continue
                    with archive.extractfile(member) as image_stream:
                        payload = image_stream.read()
                    if len(payload) != member.size:
                        raise ValueError(f"truncated image member: {name}")
                    try:
                        with Image.open(io.BytesIO(payload)) as image:
                            shapes = [[image.height, image.width, 3]]
                    except (OSError, ValueError, Image.DecompressionBombError) as error:
                        emit({"event": "invalid_media", "asset": asset, "path": name,
                              "reason": f"{type(error).__name__}: {error}"})
                        continue
                    pairs = [dict(zip(("kind", "question", "answer", "line", "turn", "origin", "original_id", "occurrences"), row))
                             for row in database.execute(
                                 "SELECT kind,question,answer,line,turn,origin,original_id,occurrences "
                                 "FROM pairs WHERE asset=? ORDER BY kind,line,turn", (asset,))]
                    dialogues = [{"line": line, "data": json.loads(value)} for line, value in database.execute(
                        "SELECT line,payload FROM dialogues WHERE asset=? ORDER BY line", (asset,))]
                    heldout = database.execute("SELECT heldout FROM groups WHERE asset=?", (asset,)).fetchone()[0]
                    emit({"event": "asset", "asset": asset, "path": name, "prefix": prefix,
                          "payloads": [payload], "shapes": shapes, "pairs": pairs, "dialogues": dialogues,
                          "heldout": bool(heldout)})
                    archive.members.clear()
            while stream.read(8 << 20):
                pass
        emit({"event": "source_complete", "prefix": prefix, "missing": wanted, "parts": parts})
    except Exception as error:
        while not stopped.is_set():
            try:
                output_queue.put({"event": "source_failed", "prefix": prefix,
                                  "error": f"{type(error).__name__}: {error}"}, timeout=1.)
                break
            except queue.Full:
                pass
    finally:
        database.close()


def add_native_asset(package, item, train_prefixes):
    hashes = [hashlib.sha256(payload).hexdigest() for payload in item["payloads"]]
    uuid = digest(hashes)
    grouped = {}
    for pair in item["pairs"]:
        kind = "caption" if pair["kind"] == "caption" else "vqa"
        split = ("train" if item["prefix"] in train_prefixes and not item["heldout"]
                 and pair["kind"] != "review" else "review")
        grouped.setdefault((kind, split), []).append({
            "question": pair["question"], "answer": pair["answer"],
            "provenance": [{key: pair[key] for key in ("line", "turn", "origin", "original_id", "occurrences")}],
            "native": {"image": item["path"], "heldout_probe_image": item["heldout"]}})
    for (kind, split), pairs in grouped.items():
        partition = package.partition("cambrian10m", len(item["payloads"]), kind, split, uuid=uuid)
        partition.add(item["payloads"], item["shapes"], pairs,
                      {"native_image": item["path"], "annotation": "Cambrian10M.jsonl", "revision": REVISION},
                      image_hashes=hashes)
        metadata = partition.writer.get("meta", f"{uuid}/source_metadata")
        native_assets = metadata.setdefault("native_assets", [])
        if item["asset"] not in native_assets:
            native_assets.append(item["asset"])
            dialogues = partition.writer.get("meta", f"{uuid}/raw_dialogues") or []
            dialogues.extend(item["dialogues"])
            partition.writer.put("meta", f"{uuid}/raw_dialogues", dialogues, overwrite=True)
            partition.writer.put("meta", f"{uuid}/source_metadata", metadata, overwrite=True)


def load_protected_images(inventory):
    policy = inventory.get("derived_collections", {}).get("cambrian10m_image_count_v1", {}).get("probe_image_policy")
    if policy is None:
        return []
    payload = checked_path(policy["path"]).read_bytes()
    if hashlib.sha256(payload).hexdigest() != policy["sha256"]:
        raise ValueError("protected probe-image policy SHA256 differs")
    images = json.loads(payload)["images"]
    if not isinstance(images, list) or any(not isinstance(value, str) or safe_path(value) != value for value in images):
        raise ValueError("invalid protected probe-image paths")
    return sorted(set(images))


def apply_protected_images(database, images):
    report = {"requested": len(images), "already_protected": 0, "newly_protected": 0, "not_in_native": []}
    for path in images:
        asset = hashlib.sha256(json.dumps([path], ensure_ascii=False).encode()).hexdigest()
        row = database.execute("SELECT heldout FROM groups WHERE asset=?", (asset,)).fetchone()
        if row is None:
            report["not_in_native"].append(path)
        elif row[0]:
            report["already_protected"] += 1
        else:
            database.execute("UPDATE groups SET heldout=1 WHERE asset=?", (asset,))
            report["newly_protected"] += 1
    database.commit()
    return report


def write_text_only(package, database):
    directory = package.root / "cambrian10m/images_00/text/review"
    directory.mkdir(parents=True, exist_ok=False)
    metadata_directory = (Path(package.metadata_scratch.name) / "text_only"
                          if package.metadata_scratch is not None else None)
    writer = Writer(directory, metadata_directory=metadata_directory, image_sync=False)
    count = 0
    try:
        for line, payload in database.execute("SELECT line,payload FROM text_only ORDER BY line"):
            uuid = f"cambrian10m:text:{line}"
            writer.put("index", str(count), {"uuid": uuid, "num_steps": 1, "source_split": "review",
                                            "task_name": "cambrian10m", "image_count": 0})
            writer.put("meta", f"{uuid}/source_metadata", {"line": line, "dialogue": json.loads(payload)})
            count += 1
            if count % 2048 == 0:
                writer.commit()
        writer.commit()
    finally:
        writer.close()
    publish_metadata(directory, metadata_directory)
    files = {f"{component}/data.mdb": {"bytes": (directory / component / "data.mdb").stat().st_size}
             for component in COMPONENTS}
    marker = {"status": "complete", "format": "native_text_dialogue_v1", "dataset": "cambrian10m",
              "split": "review", "usage": "not_selected", "image_count": 0, "dialogues": count, "files": files,
              "policy": "Native zero-image dialogues retained, not registered as image VQA or selected for training."}
    write_json(directory / "COMPLETED.json", marker)
    with ImageReader() as reader:
        if reader.environment(directory / "index").stat()["entries"] != count:
            raise ValueError("zero-image dialogue count differs")
        for index in {0, count // 2, count - 1} if count else []:
            entry = reader.get(directory / "index", str(index))
            if "dialogue" not in reader.get(directory / "meta", f'{entry["uuid"]}/source_metadata'):
                raise ValueError("zero-image dialogue round trip failed")
    return {"directory": str(directory), "dialogues": count, "image_count": 0}


def build_package(work, output, inventory_path, repository_path, metadata_scratch="/tmp", workers=4, shard_count=64):
    work = checked_path(work)
    annotation = json.loads((work / "ANNOTATIONS_COMPLETED.json").read_text())
    if annotation.get("sha256") != ANNOTATION_SHA256:
        raise ValueError("the completed work does not describe the actual Cambrian10M annotation")
    if any(row["image_count"] != 1 for row in annotation["image_groups"]):
        raise ValueError("native multi-image groups need an explicit asset resolver; no images are discarded")
    inventory = load_inventory(inventory_path)
    repository = json.loads(Path(repository_path).read_text())
    if repository.get("revision") != REVISION:
        raise ValueError("repository metadata revision differs")
    original = Path(inventory["derived_collections"]["cambrian_lmdb_v1"]["raw_root"])
    expansion = Path(inventory["raw_collections"]["cambrian_media_expansion"]["root"])
    media = NEW_MEDIA_ROOT
    package = Package(output, metadata_scratch=metadata_scratch, shard_count=shard_count)
    write_json(package.root / "annotation_summary.json", annotation)
    annotation_directory = package.root / "annotation"
    annotation_directory.mkdir()
    native_annotation = annotation_directory / "Cambrian10M.jsonl"
    try:
        os.link(checked_path(annotation["annotation"]), native_annotation)
    except OSError:
        shutil.copyfile(checked_path(annotation["annotation"]), native_annotation)
    prefixes = sorted({row["prefix"] for row in annotation["image_groups"]})
    train_prefixes = TRAIN_PREFIXES
    completed, active = set(), {}
    messages = queue.Queue(maxsize=32)
    stopped = threading.Event()
    last_progress = 0.
    with tempfile.TemporaryDirectory(prefix="uflow-cambrian10m-build-", dir=metadata_scratch) as temporary:
        database_path = Path(temporary) / "annotations.sqlite"
        shutil.copyfile(work / "annotations.sqlite", database_path)
        database = connection(database_path)
        protected = load_protected_images(inventory)
        protection = apply_protected_images(database, protected)
        write_json(package.root / "probe_protection.json", {"images": protected, **protection})
        executor = ThreadPoolExecutor(max_workers=workers)
        try:
            with (package.root / "missing_media.jsonl").open("x") as missing_report:
                while len(completed) < len(prefixes):
                    for prefix in prefixes:
                        if prefix in completed or prefix in active or len(active) >= workers:
                            continue
                        parts = available_archives(prefix, repository, original, expansion, media)
                        if parts is not None:
                            active[prefix] = executor.submit(
                                stream_archive, prefix, parts, database_path, messages, stopped)
                    try:
                        item = messages.get(timeout=5.)
                    except queue.Empty:
                        item = None
                    if item and item["event"] == "asset":
                        if item["pairs"]:
                            add_native_asset(package, item, train_prefixes)
                            database.execute("UPDATE groups SET materialized=1 WHERE asset=?", (item["asset"],))
                        else:
                            missing_report.write(json.dumps({"event": "no_supported_question", "asset": item["asset"],
                                                             "image": item["path"], "dialogues": item["dialogues"]}) + "\n")
                            database.execute("UPDATE groups SET materialized=-3 WHERE asset=?", (item["asset"],))
                    elif item and item["event"] == "invalid_media":
                        missing_report.write(json.dumps(item) + "\n")
                        database.execute("UPDATE groups SET materialized=-2 WHERE asset=?", (item["asset"],))
                    elif item and item["event"] == "source_complete":
                        for path, asset in item["missing"].items():
                            missing_report.write(json.dumps({"image": path, "asset": asset, "prefix": item["prefix"]}) + "\n")
                            database.execute("UPDATE groups SET materialized=-1 WHERE asset=?", (asset,))
                        completed.add(item["prefix"])
                        package.sources.append({"prefix": item["prefix"], "verified_parts": item["parts"],
                                                "missing_members": len(item["missing"])})
                        active.pop(item["prefix"]).result()
                        database.commit()
                    elif item and item["event"] == "source_failed":
                        raise RuntimeError(f'{item["prefix"]}: {item["error"]}')
                    for future in active.values():
                        if future.done() and future.exception() is not None:
                            raise future.exception()
                    if time.monotonic() - last_progress >= 30:
                        database.commit()
                        package.progress(state="materializing", sources_complete=len(completed),
                                         sources_total=len(prefixes), active_sources=list(active),
                                         waiting_sources=[prefix for prefix in prefixes if prefix not in completed and prefix not in active])
                        last_progress = time.monotonic()
            database.commit()
            counts = dict(database.execute("SELECT materialized,COUNT(*) FROM groups GROUP BY materialized"))
            if counts.get(0, 0):
                raise ValueError("native image groups remain unaccounted for")
            text = write_text_only(package, database)
            if digest_file(native_annotation) != ANNOTATION_SHA256:
                raise ValueError("the packaged native annotation SHA256 differs")
            report = package.finish()
            write_json(package.root / "native_coverage.json", {
                "status": "complete", "annotation_rows": annotation["counts"]["rows"],
                "image_groups_by_status": counts, "text_only": text,
                "annotation_sha256": ANNOTATION_SHA256,
                "probe_protection": protection,
                "scope": "Actual Cambrian10M; all native prefixes processed. Missing archive members are explicit, "
                         "not zero-filled, and do not enter train. Existing train/review and probe boundaries preserved."})
            validate_package(package.root)
            return report
        finally:
            stopped.set()
            executor.shutdown(wait=True, cancel_futures=True)
            database.close()
            for partition in package.partitions.values():
                partition.writer.close()
            if package.metadata_scratch is not None:
                package.metadata_scratch.cleanup()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation", type=Path)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--inventory", type=Path, default=Path("data/dataset_info.json"))
    parser.add_argument("--repository", type=Path)
    parser.add_argument("--shard-count", type=int, default=64)
    args = parser.parse_args(argv)
    if args.build:
        if not args.output_root or not args.repository:
            parser.error("--build requires --output-root and --repository")
        print(json.dumps(build_package(args.work_root, args.output_root, args.inventory, args.repository,
                                       metadata_scratch=args.scratch or "/tmp",
                                       shard_count=args.shard_count)), flush=True)
    else:
        if not args.annotation:
            parser.error("annotation conversion requires --annotation")
        print(json.dumps(index_annotations(args.annotation, args.work_root, args.scratch)), flush=True)


if __name__ == "__main__":
    main()
