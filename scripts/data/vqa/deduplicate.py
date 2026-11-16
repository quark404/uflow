"""Build an exact global pair exclusion index, reading bucket media without rewriting it."""

import argparse
import atexit
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import heapq
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import re
import sqlite3
import shutil
import tempfile
import threading
import time
import unicodedata

from juice.dataloader.common.lmdb_reader import ImageReader
from juice.dataloader.common.shard_catalog import collection_members, verify_member
from juice.dataloader.vqa.adapters.lmdb_vqa import read_episode
from juice.dataloader.vqa.catalog import ImageCaption, load_catalog
from juice.dataloader.vqa.deduplication import DedupIndex, recipe_sha256


def image_digest(reader, source):
    with reader.read(source) as image:
        content = hashlib.sha256()
        content.update(json.dumps(image.size).encode())
        content.update(image.tobytes())
        return content.hexdigest()


_worker_reader = None


def _init_worker():
    global _worker_reader
    _worker_reader = ImageReader(max_open=64)
    atexit.register(_worker_reader.close)


def _read_chunk(request):
    directory, child, start, stop = request
    images = []
    pairs_seen = 0
    for index in range(start, stop):
        entry, pairs, image, _ = read_episode(_worker_reader, directory, index, child)
        pairs_seen += len(pairs)
        if pairs:
            images.append((index, entry["uuid"], pairs, image_digest(_worker_reader, image)))
    return pairs_seen, images


def _parallel_native_records(catalog, workers, chunk_size):
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_init_worker) as executor:
        ordered = sorted(catalog.items(), key=lambda item: item[1]["source"] == "cambrian10m")
        for name, spec in ordered:
            for member in collection_members(spec):
                directory, child, count, expected_pairs, _ = member
                verify_member(member)
                pending = deque()
                pairs_seen = 0
                requests = ((directory, child, start, min(start + chunk_size, count))
                            for start in range(0, count, chunk_size))
                for request in requests:
                    pending.append(executor.submit(_read_chunk, request))
                    if len(pending) < workers * 2:
                        continue
                    pairs_count, images = pending.popleft().result()
                    pairs_seen += pairs_count
                    yield from _chunk_records(name, spec, directory, images)
                while pending:
                    pairs_count, images = pending.popleft().result()
                    pairs_seen += pairs_count
                    yield from _chunk_records(name, spec, directory, images)
                if pairs_seen != expected_pairs:
                    raise ValueError(f"{directory}: full dedup scan disagrees with the published pair count")


def _chunk_records(name, spec, directory, images):
    kind = "caption" if spec["adapter"] == "lmdb_caption" else "vqa"
    for index, uuid, pairs, image_hash in images:
        for question_index, (question, answer) in pairs:
            metadata = {"sample_kind": kind, "question": question, "answer": answer}
            yield name, str(directory), index, question_index, ImageCaption(
                name, f"{uuid}:{question_index}", None, answer, metadata), image_hash


def native_records(catalog, workers=1, chunk_size=32):
    if workers < 1 or chunk_size < 1:
        raise ValueError("workers and chunk_size must be positive")
    if workers > 1:
        yield from _parallel_native_records(catalog, workers, chunk_size)
        return
    with ImageReader(max_open=64) as reader:
        ordered = sorted(catalog.items(), key=lambda item: item[1]["source"] == "cambrian10m")
        for name, spec in ordered:
            for member in collection_members(spec):
                directory, child, count, expected_pairs, _ = member
                verify_member(member)
                pairs_seen = 0
                for index in range(count):
                    episode = read_episode(reader, directory, index, child)
                    entry, pairs, image, _ = episode
                    pairs_seen += len(pairs)
                    for question_index, pair in pairs:
                        question, answer = pair
                        kind = "caption" if spec["adapter"] == "lmdb_caption" else "vqa"
                        metadata = {"sample_kind": kind, "question": question, "answer": answer}
                        yield name, str(directory), index, question_index, ImageCaption(
                            name, f"{entry['uuid']}:{question_index}", image, answer, metadata)
                if pairs_seen != expected_pairs:
                    raise ValueError(f"{directory}: full dedup scan disagrees with the published pair count")


def pair_signature(image_hash, record):
    kind = record.metadata.get("sample_kind", "vqa")
    texts = (("", record.caption) if kind == "caption"
             else (record.metadata["question"], record.metadata["answer"]))
    return hashlib.sha256(json.dumps(
        [image_hash, kind, *(unicodedata.normalize("NFC", text.strip()) for text in texts)],
        ensure_ascii=False, separators=(",", ":")).encode()).digest()


def dataset_cache_key(name, spec):
    members = collection_members(spec)
    identities = []
    for directory, child, images, pairs, marker_hash in members:
        actual_hash = hashlib.sha256((directory / "COMPLETED.json").read_bytes()).hexdigest()
        if marker_hash and actual_hash != marker_hash:
            raise ValueError(f"{directory}: completion marker differs from collection")
        identities.append((str(directory), child, images, pairs, actual_hash))
    return recipe_sha256({"version": 1, "name": name, "spec": spec, "members": identities})


class _ThreadedImageReader(ImageReader):
    def __init__(self):
        super().__init__(max_open=64)
        self.lock = threading.Lock()

    def environment(self, directory):
        with self.lock:
            return super().environment(directory)


def _scan_cache_rank(name, spec, rank, ranks, io_threads, chunk_size, path):
    reader = _ThreadedImageReader()

    def read(request):
        directory, child, start, stop = request
        images, pairs_seen = [], 0
        for index in range(start, stop):
            entry, pairs, image, _ = read_episode(reader, directory, index, child)
            pairs_seen += len(pairs)
            if pairs:
                images.append((index, entry["uuid"], pairs, image_digest(reader, image)))
        return pairs_seen, images

    counts = {}
    try:
        with sqlite3.connect(path) as connection, ThreadPoolExecutor(max_workers=io_threads) as executor:
            connection.execute("CREATE TABLE records (seq INTEGER PRIMARY KEY, directory TEXT, "
                               "image_index INTEGER, pair_index INTEGER, image_hash BLOB, signature BLOB)")
            for member in collection_members(spec):
                directory, child, total, _, _ = member
                verify_member(member)
                start = total * rank // ranks
                stop = total * (rank + 1) // ranks
                pending = deque()
                count = 0
                next_progress = 10000

                def consume(future):
                    pairs_seen, images = future.result()
                    for _, source, index, pair_index, record, image_hash in _chunk_records(
                            name, spec, directory, images):
                        connection.execute("INSERT INTO records(directory,image_index,pair_index,image_hash,signature) "
                                           "VALUES (?,?,?,?,?)",
                                           (source, index, pair_index, bytes.fromhex(image_hash),
                                            pair_signature(image_hash, record)))
                    return pairs_seen

                for position in range(start, stop, chunk_size):
                    pending.append(executor.submit(read, (directory, child, position, min(position + chunk_size, stop))))
                    if len(pending) >= io_threads * 2:
                        count += consume(pending.popleft())
                        if count >= next_progress:
                            print(json.dumps({"event": "dataset_cache_rank_progress", "dataset": name,
                                              "rank": rank, "pairs_seen": count}), flush=True)
                            next_progress = (count // 10000 + 1) * 10000
                while pending:
                    count += consume(pending.popleft())
                counts[str(directory)] = count
                connection.commit()
        return counts
    finally:
        reader.close()


def _build_parallel_cache(name, spec, path, ranks, io_threads, chunk_size):
    members = collection_members(spec)
    order = {str(directory): position for position, (directory, _, _, _, _) in enumerate(members)}
    with tempfile.TemporaryDirectory(prefix=".ranks-", dir=path.parent) as scratch:
        parts = [str(Path(scratch) / f"{rank:05}.sqlite") for rank in range(ranks)]
        with ProcessPoolExecutor(max_workers=ranks, mp_context=multiprocessing.get_context("spawn")) as executor:
            futures = [executor.submit(_scan_cache_rank, name, spec, rank, ranks, io_threads, chunk_size, parts[rank])
                       for rank in range(ranks)]
            counts = Counter()
            for rank, future in enumerate(futures):
                counts.update(future.result())
                print(json.dumps({"event": "dataset_cache_rank_complete", "dataset": name,
                                  "rank": rank, "ranks": ranks}), flush=True)
        for directory, _, _, expected_pairs, _ in members:
            if counts[str(directory)] != expected_pairs:
                raise ValueError(f"{directory}: full dedup scan disagrees with the published pair count")
        with sqlite3.connect(path) as connection:
            connection.executescript("""
                CREATE TABLE records (
                    seq INTEGER PRIMARY KEY, directory TEXT, image_index INTEGER, pair_index INTEGER,
                    image_hash BLOB, signature BLOB
                );
                CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT) WITHOUT ROWID;
            """)
            def rows(part):
                with sqlite3.connect(part) as source:
                    for directory, index, pair_index, image_hash, signature in source.execute(
                            "SELECT directory,image_index,pair_index,image_hash,signature FROM records ORDER BY seq"):
                        yield order[directory], directory, index, pair_index, image_hash, signature

            merged = heapq.merge(*(rows(part) for part in parts), key=lambda row: (row[0], row[2]))
            connection.executemany("INSERT INTO records(directory,image_index,pair_index,image_hash,signature) "
                                   "VALUES (?,?,?,?,?)",
                                   ((directory, index, pair_index, image_hash, signature)
                                    for _, directory, index, pair_index, image_hash, signature in merged))
        return sum(counts.values())


def prepare_dataset_cache(name, spec, cache_dir, workers=1, chunk_size=32, *, ranks=1, io_threads=1):
    if min(workers, chunk_size, ranks, io_threads) < 1:
        raise ValueError("workers, ranks, I/O threads and chunk size must be positive")
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name):
        raise ValueError(f"invalid dataset name: {name}")
    cache_dir = Path(cache_dir).resolve()
    if cache_dir.is_relative_to("/horizon-bucket"):
        raise ValueError("Build dataset indexes outside the bucket")
    key = dataset_cache_key(name, spec)
    directory = cache_dir / name
    path = directory / f"{key}.sqlite"
    if path.exists():
        with sqlite3.connect(f"{path.as_uri()}?mode=ro&immutable=1", uri=True) as connection:
            metadata = dict(connection.execute("SELECT key, value FROM metadata"))
            if metadata != {"status": "complete", "key": key}:
                raise ValueError(f"invalid dataset index: {path}")
        print(json.dumps({"event": "dataset_cache_reuse", "dataset": name, "path": str(path)}), flush=True)
        return path
    directory.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".building-", suffix=".sqlite", dir=directory)
    os.close(descriptor)
    temporary = Path(temporary)
    print(json.dumps({"event": "dataset_cache_build", "dataset": name, "path": str(path)}), flush=True)
    try:
        if ranks > 1 or io_threads > 1:
            count = _build_parallel_cache(name, spec, temporary, ranks, io_threads, chunk_size)
        else:
            count = _build_serial_cache(name, spec, temporary, workers, chunk_size)
        if dataset_cache_key(name, spec) != key:
            raise ValueError(f"{name}: source changed while constructing the dataset index")
        with sqlite3.connect(temporary) as connection:
            connection.executemany("INSERT INTO metadata VALUES (?,?)",
                                   (("status", "complete"), ("key", key)))
        try:
            os.link(temporary, path)
        except FileExistsError:
            return prepare_dataset_cache(name, spec, cache_dir, workers, chunk_size,
                                         ranks=ranks, io_threads=io_threads)
        print(json.dumps({"event": "dataset_cache_complete", "dataset": name,
                          "pairs_seen": count, "path": str(path)}), flush=True)
        return path
    finally:
        temporary.unlink(missing_ok=True)


def _build_serial_cache(name, spec, temporary, workers, chunk_size):
    with sqlite3.connect(temporary) as connection, ImageReader(max_open=32) as reader:
        connection.executescript("""
            CREATE TABLE records (
                seq INTEGER PRIMARY KEY, directory TEXT, image_index INTEGER, pair_index INTEGER,
                image_hash BLOB, signature BLOB
            );
            CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT) WITHOUT ROWID;
        """)
        previous, image_hash, count = None, None, 0
        for item in native_records({name: spec}, workers=workers, chunk_size=chunk_size):
            _, source, index, pair_index, record = item[:5]
            identity = source, index
            if identity != previous:
                image_hash = item[5] if len(item) == 6 else image_digest(reader, record.image)
                previous = identity
            connection.execute("INSERT INTO records(directory,image_index,pair_index,image_hash,signature) "
                               "VALUES (?,?,?,?,?)",
                               (source, index, pair_index, bytes.fromhex(image_hash),
                                pair_signature(image_hash, record)))
            count += 1
            if count % 10000 == 0:
                connection.commit()
                print(json.dumps({"event": "dataset_cache_progress", "dataset": name,
                                  "pairs_seen": count}), flush=True)
    return count


def cached_native_records(catalog, cache_dir, workers=1, chunk_size=32, *, ranks=1, io_threads=1):
    ordered = sorted(catalog.items(), key=lambda item: item[1]["source"] == "cambrian10m")
    for name, spec in ordered:
        path = prepare_dataset_cache(name, spec, cache_dir, workers, chunk_size,
                                     ranks=ranks, io_threads=io_threads)
        with sqlite3.connect(f"{path.as_uri()}?mode=ro&immutable=1", uri=True) as connection:
            for directory, index, pair_index, image_hash, signature in connection.execute(
                    "SELECT directory,image_index,pair_index,image_hash,signature FROM records ORDER BY seq"):
                yield name, directory, index, pair_index, None, image_hash.hex(), signature


def build_index(output, records, recipe, *, working_directory=None):
    output = Path(output).resolve()
    if output.is_relative_to("/horizon-bucket") or output.exists():
        raise FileExistsError("Use a fresh non-bucket output for deduplication")
    output.parent.mkdir(parents=True, exist_ok=True)
    work_dir = Path(working_directory).resolve() if working_directory is not None else output.parent
    if work_dir.is_relative_to("/horizon-bucket"):
        raise ValueError("Build deduplication scratch outside the bucket")
    work_dir.mkdir(parents=True, exist_ok=True)
    descriptor, work_name = tempfile.mkstemp(prefix=f".{output.name}-", suffix=".working.sqlite", dir=work_dir)
    os.close(descriptor)
    work = Path(work_name)
    connection = sqlite3.connect(work)
    counts, started = Counter(), time.monotonic()
    try:
        connection.executescript("""
            PRAGMA journal_mode=DELETE;
            PRAGMA temp_store=FILE;
            PRAGMA cache_size=-262144;
            CREATE TABLE samples (
                signature BLOB PRIMARY KEY, dataset TEXT, directory TEXT, image_index INTEGER, pair_index INTEGER
            ) WITHOUT ROWID;
            CREATE TABLE images (
                dataset TEXT, directory TEXT, image_index INTEGER, image_hash TEXT,
                PRIMARY KEY(dataset,directory,image_index)
            ) WITHOUT ROWID;
            CREATE TABLE excluded (
                dataset TEXT, directory TEXT, image_index INTEGER, pair_index INTEGER,
                PRIMARY KEY(dataset,directory,image_index,pair_index)
            ) WITHOUT ROWID;
            CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT) WITHOUT ROWID;
            CREATE TABLE discarded_images (
                dataset TEXT, directory TEXT, image_index INTEGER,
                PRIMARY KEY(dataset,directory,image_index)
            ) WITHOUT ROWID;
            CREATE TABLE members (
                dataset TEXT, directory TEXT, images_seen INTEGER, kept_images INTEGER, kept_pairs INTEGER,
                PRIMARY KEY(dataset,directory)
            ) WITHOUT ROWID;
        """)
        previous = None
        image_kept = False
        members = defaultdict(Counter)
        with ImageReader(max_open=32) as reader:
            for item in records:
                name, directory, index, pair_index, record = item[:5]
                identity = name, directory, index
                if identity != previous:
                    if previous is not None and not image_kept:
                        connection.execute("INSERT INTO discarded_images VALUES (?,?,?)", previous)
                    image_hash = item[5] if len(item) >= 6 else image_digest(reader, record.image)
                    connection.execute("INSERT INTO images VALUES (?,?,?,?)", (*identity, image_hash))
                    previous = identity
                    image_kept = False
                    members[name, directory]["images_seen"] += 1
                    counts["images_seen"] += 1
                signature = item[6] if len(item) == 7 else pair_signature(image_hash, record)
                cursor = connection.execute("INSERT OR IGNORE INTO samples VALUES (?,?,?,?,?)",
                                            (signature, name, directory, index, pair_index))
                if not cursor.rowcount:
                    connection.execute("INSERT INTO excluded VALUES (?,?,?,?)",
                                       (name, directory, index, pair_index))
                    counts["duplicate_pairs"] += 1
                else:
                    members[name, directory]["kept_pairs"] += 1
                    if not image_kept:
                        members[name, directory]["kept_images"] += 1
                        image_kept = True
                counts["pairs_seen"] += 1
                if counts["pairs_seen"] % 10000 == 0:
                    connection.commit()
                if counts["pairs_seen"] == 1000 or counts["pairs_seen"] % 10000 == 0:
                    print(json.dumps({"event": "dedup_progress", **counts,
                                      "dataset": name, "seconds": time.monotonic() - started}), flush=True)
        if previous is not None and not image_kept:
            connection.execute("INSERT INTO discarded_images VALUES (?,?,?)", previous)
        connection.executemany("INSERT INTO members VALUES (?,?,?,?,?)", [
            (*key, value["images_seen"], value["kept_images"], value["kept_pairs"])
            for key, value in members.items()])
        connection.execute("CREATE INDEX image_hash_index ON images(image_hash)")
        connection.executescript("""
            CREATE TABLE shared_images AS SELECT * FROM images WHERE image_hash IN (
                SELECT image_hash FROM images GROUP BY image_hash HAVING count(*) > 1
            );
            CREATE INDEX shared_member ON shared_images(dataset,directory,image_index);
            DROP TABLE images;
            DROP TABLE samples;
        """)
        report = {"version": 1, "status": "complete",
                  "identity": "decoded_rgb_sha256+supervision+native_question_answer",
                  "recipe_sha256": recipe_sha256(recipe), **counts,
                  "unique_pairs": counts["pairs_seen"] - counts["duplicate_pairs"],
                  "seconds": time.monotonic() - started}
        connection.execute("INSERT INTO metadata VALUES ('report',?)", (json.dumps(report),))
        connection.commit()
        connection.execute("VACUUM")
        connection.close()
        descriptor, copy_name = tempfile.mkstemp(prefix=f".{output.name}-", suffix=".copy", dir=output.parent)
        try:
            with work.open("rb") as source, os.fdopen(descriptor, "wb") as destination:
                shutil.copyfileobj(source, destination, length=8 << 20)
            os.link(copy_name, output)
        finally:
            Path(copy_name).unlink(missing_ok=True)
        return report
    finally:
        connection.close()
        work.unlink(missing_ok=True)


def publish_index(path, destination, recipe):
    from scripts.data.trajectory.publish import copy_file, digest
    from scripts.data.vqa.transfer import BUCKET_ROOT, create_json, within

    target = within(destination, BUCKET_ROOT / "juice_artifacts" / "vqa_extended", exists=False)
    with DedupIndex(path, recipe) as index:
        if index.connection.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("Dedup index failed SQLite integrity verification")
        report = index.report
    checksum = digest(Path(path))
    target.mkdir(parents=True, exist_ok=False)
    copied = target / "dedup.sqlite"
    copy_file(Path(path), copied)
    if digest(copied) != checksum:
        raise ValueError("Published dedup index failed SHA256 readback")
    with DedupIndex(copied, recipe):
        pass
    create_json(target / "PUBLISHED.json", {"status": "complete", "sha256": checksum, "report": report})
    return copied


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--output", help="new combined training index, unless --prepare-only is set")
    parser.add_argument("--cache-dir", required=True, help="persistent per-dataset indexes on JFS")
    parser.add_argument("--datasets", nargs="+", help="catalog entries to select, in training recipe order")
    parser.add_argument("--prepare-only", action="store_true", help="build dataset indexes without combining them")
    parser.add_argument("--working-directory", help="local SQLite scratch; final index remains at output")
    parser.add_argument("--workers", type=int, default=1, help="parallel bucket readers")
    parser.add_argument("--ranks", type=int, default=32, help="CPU processes per dataset")
    parser.add_argument("--io-threads", type=int, default=16, help="I/O threads per CPU process")
    parser.add_argument("--chunk-size", type=int, default=32, help="images per parallel work item")
    parser.add_argument("--publish-root", help="fresh owned bucket version; only after a complete successful scan")
    args = parser.parse_args()
    catalog = load_catalog(args.catalog)
    if args.datasets:
        if len(set(args.datasets)) != len(args.datasets):
            parser.error("--datasets cannot repeat an entry")
        missing = set(args.datasets) - catalog.keys()
        if missing:
            parser.error(f"unknown dataset entries: {sorted(missing)}")
        catalog = {name: catalog[name] for name in args.datasets}
    if args.prepare_only:
        if args.output or args.publish_root:
            parser.error("--prepare-only cannot be combined with --output or --publish-root")
        for name, spec in catalog.items():
            prepare_dataset_cache(name, spec, args.cache_dir, args.workers, args.chunk_size,
                                  ranks=args.ranks, io_threads=args.io_threads)
        return
    if not args.output:
        parser.error("--output is required unless --prepare-only is set")
    if Path(args.output).exists():
        with DedupIndex(args.output, catalog) as index:
            print(json.dumps({"event": "combined_index_reuse", "path": args.output,
                              "report": index.report}), flush=True)
    else:
        for name, spec in catalog.items():
            prepare_dataset_cache(name, spec, args.cache_dir, args.workers, args.chunk_size,
                                  ranks=args.ranks, io_threads=args.io_threads)
        print(json.dumps(build_index(
            args.output, cached_native_records(catalog, args.cache_dir, workers=args.workers,
                                               chunk_size=args.chunk_size, ranks=args.ranks,
                                               io_threads=args.io_threads), catalog,
            working_directory=args.working_directory)), flush=True)
    if args.publish_root:
        print(json.dumps({"event": "dedup_published",
                          "path": str(publish_index(args.output, args.publish_root, catalog))}), flush=True)


if __name__ == "__main__":
    main()
