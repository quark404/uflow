"""Build an exact global pair exclusion index, reading bucket media without rewriting it."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3
import shutil
import time
import unicodedata

from juice.dataloader.common.lmdb_reader import ImageReader
from juice.dataloader.common.shard_catalog import collection_members, verify_member
from juice.dataloader.vqa.adapters.lmdb_vqa import read_episode
from juice.dataloader.vqa.catalog import ImageCaption, load_catalog
from juice.dataloader.vqa.deduplication import DedupIndex, recipe_sha256


def native_records(catalog):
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


def build_index(output, records, recipe, *, working_directory=None):
    output = Path(output).resolve()
    if output.is_relative_to("/horizon-bucket") or output.exists():
        raise FileExistsError("Use a fresh non-bucket output for deduplication")
    output.parent.mkdir(parents=True, exist_ok=True)
    work = (Path(working_directory) / f"{output.name}.working.sqlite" if working_directory is not None
            else output.with_suffix(".working.sqlite"))
    work.parent.mkdir(parents=True, exist_ok=True)
    with work.open("xb"):
        pass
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
            for name, directory, index, pair_index, record in records:
                identity = name, directory, index
                if identity != previous:
                    if previous is not None and not image_kept:
                        connection.execute("INSERT INTO discarded_images VALUES (?,?,?)", previous)
                    with reader.read(record.image) as image:
                        content = hashlib.sha256()
                        content.update(json.dumps(image.size).encode())
                        content.update(image.tobytes())
                        image_hash = content.hexdigest()
                    connection.execute("INSERT INTO images VALUES (?,?,?,?)", (*identity, image_hash))
                    previous = identity
                    image_kept = False
                    members[name, directory]["images_seen"] += 1
                    counts["images_seen"] += 1
                kind = record.metadata.get("sample_kind", "vqa")
                texts = (("", record.caption) if kind == "caption"
                         else (record.metadata["question"], record.metadata["answer"]))
                signature = hashlib.sha256(json.dumps(
                    [image_hash, kind, *(unicodedata.normalize("NFC", text.strip()) for text in texts)],
                    ensure_ascii=False, separators=(",", ":")).encode()).digest()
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
                    print(json.dumps({"event": "dedup_progress", **counts,
                                      "seconds": time.monotonic() - started}), flush=True)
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
        with work.open("rb") as source, output.open("xb") as destination:
            shutil.copyfileobj(source, destination, length=8 << 20)
        return report
    finally:
        connection.close()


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
    parser.add_argument("--output", required=True)
    parser.add_argument("--working-directory", help="local SQLite scratch; final index remains at output")
    parser.add_argument("--publish-root", help="fresh owned bucket version; only after a complete successful scan")
    args = parser.parse_args()
    catalog = load_catalog(args.catalog)
    print(json.dumps(build_index(
        args.output, native_records(catalog), catalog,
        working_directory=args.working_directory)), flush=True)
    if args.publish_root:
        print(json.dumps({"event": "dedup_published",
                          "path": str(publish_index(args.output, args.publish_root, catalog))}), flush=True)


if __name__ == "__main__":
    main()
