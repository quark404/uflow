"""Separate Cambrian captions and build immutable, bucket-compatible VQA LMDBs."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import pickle
import re
import shutil
import socket
import sqlite3
import tarfile
import tempfile

import lmdb
from PIL import Image

from juice.data.adapters.cambrian_vqa import IMAGE_TAG, PROBE_HASHES, SHORT_CUE, normalized_row
from juice.data.adapters.lmdb_vqa import COMPONENTS, checked_source, read_episode
from juice.data.lmdb_reader import ImageReader


VERSION = 2
FORMAT = "grouped_image_vqa_v2"
CAPTION_PROMPTS = {
    "describe the following image", "describe this image", "describe the image",
    "describe the image concisely", "describe the given image",
    "write a detailed description of the given image",
    "explain the visual content of the image in great detail",
    "what do you think is going on in this snapshot", "what is this photo about'",
    "can you elaborate on the elements of the picture provided",
    "what are the key elements in this picture",
    "can you describe the main features of this image for me",
    "what do you see happening in this image",
    "can you describe what you see in the image",
    "can you describe the visual appearance of this image",
    "what is going in this image? give me a detailed description",
    "can you give me a detailed description about this image",
    "can you describe the overall scene in the image",
    "provide a brief description of the given image",
    "provide a detailed description of the given image",
    "give me multiple captions for this image", "give me a list of captions for this image",
    "given an image, you will generate a caption for the image",
    "write a caption for the image. when you write the caption, also consider the text on the image and decide the best way to fit them into your caption",
    "can you give me a caption and some background knowledge about this image",
    "caption this image. along with the caption, give me some background knowledge regarding this image",
    "provide a one-sentence caption for the provided image",
    "generate text description for the given face image",
}
CAPTION_OCR_PREFIX = "provide a one-sentence caption for the provided image. reference ocr token:"
CAPTION_STYLE_PREFIXES = (
    "describe the following image. ",
    "write a detailed description of the given image. ",
    "explain the visual content of the image in great detail. ",
)


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_path(value):
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise ValueError(f"invalid relative path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"unsafe relative path: {value!r}")
    return path.as_posix()


def classify(question):
    prompt = " ".join(question.lower().split()).rstrip(".!?")
    if (prompt in CAPTION_PROMPTS or prompt.startswith(CAPTION_OCR_PREFIX)
            or prompt.startswith(CAPTION_STYLE_PREFIXES)):
        return "caption"
    if re.search(r"\bcaptions?\b", prompt):
        return "review"
    return "vqa"


def identity(root, probes):
    manifest = json.loads((root / "download_manifest.json").read_text())
    annotation = next(item for item in manifest["files"] if item["filename"] == "jsons/Cambrian7M.jsonl")
    if (root / annotation["filename"]).stat().st_size != annotation["bytes"]:
        raise ValueError("annotation size differs from the pinned manifest")
    payload = {"version": VERSION, "manifest": manifest, "probe_sha256": digest_file(probes),
               "caption_prompts": sorted(CAPTION_PROMPTS), "caption_ocr_prefix": CAPTION_OCR_PREFIX,
               "caption_style_prefixes": CAPTION_STYLE_PREFIXES}
    signature = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return manifest, annotation, signature


def database(path, readonly=False):
    connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) if readonly else sqlite3.connect(path)
    connection.execute("PRAGMA cache_size=-131072")
    connection.execute("PRAGMA temp_store=MEMORY")
    if not readonly:
        connection.execute("PRAGMA journal_mode=DELETE")
    return connection


def prepare(root, output, probes, scratch=None):
    manifest, annotation, signature = identity(root, probes)
    marker = output / "annotations/COMPLETED.json"
    if marker.exists():
        completed = json.loads(marker.read_text())
        if completed["signature"] != signature:
            raise ValueError("annotation policy/input changed; choose a new output directory")
        if not (output / "annotations/pairs.sqlite").is_file():
            raise ValueError("completed annotation index is missing")
        write_json(output / "annotation_status.json", {"state": "complete", "updated_at": now(),
                                                       **completed["counts"]})
        return completed
    staging = output / ".annotations.partial"
    if staging.exists():
        if json.loads((staging / "OWNER.json").read_text()).get("signature") != signature:
            raise ValueError("refusing to replace unknown annotation staging directory")
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    write_json(staging / "OWNER.json", {"signature": signature})
    excluded = set(probes.read_text().splitlines())
    matched_probes = set()
    counts, prefixes = Counter(), Counter()
    digest = hashlib.sha256()
    if scratch is not None and shutil.disk_usage(scratch).free < 40 << 30:
        raise ValueError("scratch needs at least 40 GiB free; persistent outputs still go to JFS")
    temporary = tempfile.TemporaryDirectory(prefix="uflow-cambrian-", dir=scratch) if scratch else None
    index_path = Path(temporary.name) / "pairs.sqlite" if temporary else staging / "pairs.sqlite"
    connection = database(index_path)
    if temporary:
        connection.execute("PRAGMA max_page_count=4194304")
    connection.executescript("""
        CREATE TABLE pairs (
            pair_id TEXT PRIMARY KEY, source TEXT NOT NULL, image TEXT NOT NULL,
            kind TEXT NOT NULL, question TEXT NOT NULL, answer TEXT NOT NULL,
            line INTEGER NOT NULL, turn INTEGER NOT NULL, origin TEXT NOT NULL,
            original_id TEXT NOT NULL, occurrences INTEGER NOT NULL DEFAULT 1
        );
        CREATE TABLE heldout (image TEXT PRIMARY KEY);
    """)
    progress = output / "annotation_status.json"
    success = False
    try:
        with (root / annotation["filename"]).open("rb") as stream, \
                (staging / "rejected.jsonl").open("w") as rejected:
            for line_number, payload in enumerate(stream, 1):
                digest.update(payload)
                row = json.loads(payload)
                counts["rows"] += 1
                image = row.get("image")
                if image is None:
                    counts["text_only_rows"] += 1
                    continue
                image = safe_path(image)
                if "/" not in image:
                    raise ValueError(f"image has no source prefix at line {line_number}")
                source = image.split("/", 1)[0]
                prefixes[source] += 1
                normalized = normalized_row(row)
                if normalized is None:
                    counts["invalid_rows"] += 1
                    rejected.write(json.dumps({"line": line_number, "reason": "invalid_conversations"}) + "\n")
                    continue
                row_hash = hashlib.sha1((json.dumps(normalized, ensure_ascii=False) + "\n").encode()).hexdigest()
                if row_hash in excluded:
                    matched_probes.add(row_hash)
                    counts["probe_rows"] += 1
                    connection.execute("INSERT OR IGNORE INTO heldout VALUES (?)", (image,))
                turns = normalized["conversations"]
                for turn_index in range(0, len(turns), 2):
                    pair = turns[turn_index:turn_index + 2]
                    if len(pair) != 2 or [turn.get("from") for turn in pair] != ["human", "gpt"]:
                        counts["invalid_pairs"] += 1
                        rejected.write(json.dumps({"line": line_number, "turn": turn_index, "reason": "invalid_roles"}) + "\n")
                        continue
                    question = SHORT_CUE.sub("", IMAGE_TAG.sub("", pair[0]["value"])).strip()
                    answer = IMAGE_TAG.sub("", pair[1]["value"]).strip()
                    if not question or not answer:
                        counts["invalid_pairs"] += 1
                        rejected.write(json.dumps({"line": line_number, "turn": turn_index, "reason": "empty_pair"}) + "\n")
                        continue
                    kind = classify(question)
                    pair_id = hashlib.sha256(json.dumps([image, question, answer], ensure_ascii=False).encode()).hexdigest()
                    connection.execute("""INSERT INTO pairs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                        ON CONFLICT(pair_id) DO UPDATE SET occurrences=occurrences+1""",
                        (pair_id, source, image, kind, question, answer, line_number, turn_index,
                         str(row.get("source", "")), str(row.get("id", ""))))
                    counts[f"{kind}_pairs_before_dedup"] += 1
                if line_number % 20000 == 0:
                    connection.commit()
                    write_json(progress, {"state": "indexing", "updated_at": now(), "bytes_read": stream.tell(),
                                          "total_bytes": annotation["bytes"], **counts})
        connection.commit()
        if digest.hexdigest() != annotation["sha256"]:
            raise ValueError("annotation SHA256 mismatch; nothing is published")
        write_json(progress, {"state": "building_indexes", "updated_at": now(), **counts})
        connection.executescript("""
            CREATE INDEX source_kind_image ON pairs (source, kind, image);
            CREATE INDEX image_pairs ON pairs (image);
        """)
        summaries = [dict(zip(("source", "kind", "images", "pairs", "occurrences"), record)) for record in
                     connection.execute("SELECT source, kind, COUNT(DISTINCT image), COUNT(*), SUM(occurrences) "
                                        "FROM pairs GROUP BY source, kind")]
        heldout_images = connection.execute("SELECT COUNT(*) FROM heldout").fetchone()[0]
        counts["unique_pairs"] = sum(record["pairs"] for record in summaries)
        counts["duplicate_pairs"] = sum(record["occurrences"] - record["pairs"] for record in summaries)
        success = True
    finally:
        connection.close()
        if temporary:
            try:
                if success:
                    write_json(progress, {"state": "persisting_index", "updated_at": now(), **counts})
                    shutil.copyfile(index_path, staging / "pairs.sqlite")
            finally:
                temporary.cleanup()
    completed = {"status": "complete", "signature": signature, "completed_at": now(),
                 "annotation": annotation, "revision": manifest["revision"], "counts": dict(counts),
                 "prefix_rows": dict(prefixes), "sources": summaries, "heldout_images": heldout_images,
                 "probe_audit": {"expected_hashes": len(excluded), "matched_hashes": len(matched_probes),
                                 "unmatched_hashes": sorted(excluded - matched_probes)},
                 "policy": "Exact image/question/answer dedup; no answer-length filter; probe images excluded from VQA export; COCO review only."}
    write_json(staging / "COMPLETED.json", completed)
    staging.rename(marker.parent)
    write_json(progress, {"state": "complete", "updated_at": now(), **counts})
    return completed


def export_captions(root, output, prepared, index_path=None):
    directory = output / "captions"
    if (directory / "COMPLETED.json").exists():
        completed = json.loads((directory / "COMPLETED.json").read_text())
        if completed["signature"] != prepared["signature"]:
            raise ValueError("caption signature mismatch")
        return completed
    directory.mkdir(exist_ok=True)
    archives = {item["filename"] for item in json.loads((root / "download_manifest.json").read_text())["files"]}
    counts, files = Counter(), {}
    connection = database(index_path or output / "annotations/pairs.sqlite", readonly=True)
    try:
        for kind in ("caption", "review"):
            filename = f"{kind}.jsonl"
            temporary = directory / (filename + ".tmp")
            with temporary.open("w") as stream:
                for record in connection.execute("""SELECT pair_id, source, image, question, answer, line, turn,
                    origin, original_id, occurrences, image IN (SELECT image FROM heldout)
                    FROM pairs WHERE kind=? ORDER BY source, image, line, turn""", (kind,)):
                    pair_id, source, image, question, answer, line, turn, origin, original_id, occurrences, heldout = record
                    archive = f"{source}.tar.gz"
                    media_state = "archive_reference_not_decoded" if archive in archives else "archive_not_downloaded"
                    counts[f"{kind}_pairs"] += 1
                    counts[f"{kind}_{source}"] += 1
                    counts[f"{kind}_{media_state}"] += 1
                    value = {"id": pair_id, "kind": kind, "image": image, "prompt": question, "text": answer,
                             "source": source, "origin": origin, "original_id": original_id,
                             "line": line, "turn": turn, "occurrences": occurrences,
                             "usage": "not_selected", "probe_image": bool(heldout), "coco_review": source == "coco",
                             "media": {"state": media_state, "root": str(root), "archive": archive, "member": image}}
                    stream.write(json.dumps(value, ensure_ascii=False) + "\n")
            temporary.replace(directory / filename)
            files[filename] = {"bytes": (directory / filename).stat().st_size,
                               "sha256": digest_file(directory / filename)}
    finally:
        connection.close()
    completed = {"status": "complete", "signature": prepared["signature"], "completed_at": now(),
                 "format": "caption_annotations_with_original_archive_references_v1", "usage": "not_selected",
                 "counts": dict(counts), "files": files,
                 "media_materialized": False, "policy": "Audited exact whole-image description/caption prompts; unknown caption prompts in review.jsonl; no answer-length heuristic."}
    write_json(directory / "COMPLETED.json", completed)
    return completed


class HashingReader:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()

    def read(self, size=-1):
        payload = self.stream.read(size)
        self.digest.update(payload)
        return payload


class Writer:
    def __init__(self, directory):
        self.environments, self.transactions = {}, {}
        for component in COMPONENTS:
            location = directory / component
            location.mkdir(parents=True)
            self.environments[component] = lmdb.open(str(location), map_size=1 << 40, subdir=True)
        self.begin()

    def begin(self):
        self.transactions = {name: environment.begin(write=True) for name, environment in self.environments.items()}

    def put(self, component, key, value):
        if not self.transactions[component].put(key.encode(), pickle.dumps(value, protocol=4), overwrite=False):
            raise ValueError(f"duplicate output key: {component}/{key}")

    def commit(self):
        for transaction in self.transactions.values():
            transaction.commit()
        self.transactions.clear()
        self.begin()

    def close(self):
        for transaction in self.transactions.values():
            transaction.abort()
        for environment in self.environments.values():
            environment.close()


def specification(output, source):
    split = "review" if source == "coco" else "train"
    return {"adapter": "lmdb_vqa", "root": str(output / "vqa" / source), "source": f"cambrian_{source}",
            "split": split, "usage": "review_only" if split == "review" else "train", "format": FORMAT}


def export_source(root, output, source, prepared, index_path=None):
    source = safe_path(source)
    if "/" in source:
        raise ValueError("source must be one directory name")
    spec = specification(output, source)
    destination = Path(spec["root"]) / spec["split"]
    if destination.exists():
        _, completed = checked_source(spec, training=False)
        if completed.get("signature") != prepared["signature"]:
            raise ValueError("existing LMDB has a different signature")
        return completed
    manifest = json.loads((root / "download_manifest.json").read_text())
    archive = next((item for item in manifest["files"] if item["filename"] == f"{source}.tar.gz"), None)
    report_path = output / "reports" / f"{source}.json"
    if archive is None or not (root / archive["filename"]).is_file():
        report = {"state": "awaiting_archive", "source": source, "updated_at": now()}
        write_json(report_path, report)
        return report
    if (root / archive["filename"]).stat().st_size != archive["bytes"]:
        raise ValueError(f"{source}: archive size mismatch")
    staging = output / ".lmdb.partial" / source
    if staging.exists():
        if json.loads((staging / "OWNER.json").read_text()).get("signature") != prepared["signature"]:
            raise ValueError("refusing to replace unknown LMDB staging directory")
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    write_json(staging / "OWNER.json", {"signature": prepared["signature"]})
    connection = database(index_path or output / "annotations/pairs.sqlite", readonly=True)
    wanted = {record[0] for record in connection.execute("""SELECT DISTINCT image FROM pairs
        WHERE source=? AND kind='vqa' AND image NOT IN (SELECT image FROM heldout)""", (source,))}
    source_questions = connection.execute("SELECT COUNT(*) FROM pairs WHERE source=? AND kind='vqa'", (source,)).fetchone()[0]
    expected_questions = connection.execute("""SELECT COUNT(*) FROM pairs WHERE source=? AND kind='vqa'
        AND image NOT IN (SELECT image FROM heldout)""", (source,)).fetchone()[0]
    expected_images = len(wanted)
    counts = Counter()
    state = {"state": "running", "source": source, "started_at": now(), "expected_images": expected_images,
             "expected_questions": expected_questions}
    write_json(report_path, state)
    writer = Writer(staging)
    try:
        with (root / archive["filename"]).open("rb", buffering=8 << 20) as stream, \
                (staging / "skipped_members.jsonl").open("w") as skipped:
            hashing = HashingReader(stream)
            with tarfile.open(fileobj=hashing, mode="r|gz") as packed:
                for member in packed:
                    name = safe_path(member.name)
                    if not member.isfile():
                        if not member.isdir():
                            counts["skipped_nonregular_members"] += 1
                            skipped.write(json.dumps({"member": name, "type": member.type.decode("ascii"), "target": member.linkname}) + "\n")
                        continue
                    if name not in wanted:
                        continue
                    if member.size > 128 << 20:
                        raise ValueError(f"image member exceeds 128 MiB: {name}")
                    with packed.extractfile(member) as image_stream:
                        image_bytes = image_stream.read()
                    if len(image_bytes) != member.size:
                        raise ValueError(f"truncated archive image: {name}")
                    with Image.open(io.BytesIO(image_bytes)) as image, image.convert("RGB") as rgb:
                        shape = [rgb.height, rgb.width, 3]
                    records = list(connection.execute("""SELECT question, answer, line, turn, origin,
                        original_id, occurrences FROM pairs WHERE image=? AND kind='vqa' ORDER BY line, turn""", (name,)))
                    uuid = f"cambrian_{source}:{spec['split']}:{hashlib.sha256(name.encode()).hexdigest()[:32]}"
                    writer.put("index", str(counts["images"]), {"uuid": uuid, "num_steps": 1,
                               "task_name": spec["source"], "source_split": spec["split"], "source_image_id": name})
                    writer.put("meta", f"{uuid}/camera_names", ["image"])
                    writer.put("meta", f"{uuid}/image_shape", shape)
                    writer.put("meta", f"{uuid}/source_metadata", {"image": name, "archive": archive["filename"],
                               "revision": prepared["revision"], "annotation_sha256": prepared["annotation"]["sha256"],
                               "qa_provenance": [{"line": record[2], "turn": record[3], "origin": record[4],
                                                  "original_id": record[5], "occurrences": record[6]} for record in records]})
                    writer.put("labels", f"{uuid}/question_answer", [(0, [(record[0], record[1]) for record in records])])
                    writer.put("image", f"{uuid}/image/0", image_bytes)
                    wanted.remove(name)
                    counts["images"] += 1
                    counts["questions"] += len(records)
                    if counts["images"] % 256 == 0:
                        writer.commit()
                        write_json(report_path, {**state, **counts, "updated_at": now(), "archive_bytes_read": stream.tell()})
            while hashing.read(8 << 20):
                pass
            if hashing.digest.hexdigest() != archive["sha256"]:
                raise ValueError(f"{source}: archive SHA256 mismatch")
        if wanted:
            (staging / "missing_images.txt").write_text("\n".join(sorted(wanted)) + "\n")
            raise ValueError(f"{source}: {len(wanted)} required images missing; see {staging}/missing_images.txt")
        if counts["questions"] != expected_questions or not counts["images"]:
            raise ValueError(f"{source}: empty or inconsistent output counts")
        writer.commit()
    finally:
        writer.close()
        connection.close()
    write_json(report_path, {**state, **counts, "state": "validating", "updated_at": now()})
    indices = sorted({0, counts["images"] - 1, *(position * counts["images"] // 16 for position in range(16))})
    with ImageReader() as reader:
        for index in indices:
            _, pairs, image, _ = read_episode(reader, staging, index, spec)
            if not pairs:
                raise ValueError("empty episode after round-trip")
            with reader.read(image) as decoded:
                if decoded.mode != "RGB":
                    raise ValueError("round-trip image mode mismatch")
    files = {f"{component}/data.mdb": {"bytes": (staging / component / "data.mdb").stat().st_size,
                                     "sha256": digest_file(staging / component / "data.mdb")} for component in COMPONENTS}
    completed = {"status": "complete", "format": FORMAT, "dataset": spec["source"], "split": spec["split"],
                 "usage": spec["usage"], "signature": prepared["signature"], "completed_at": now(), **counts,
                 "source_questions": source_questions, "excluded_probe_questions": source_questions - expected_questions,
                 "timestep_semantics": "single_image_all_qa_at_step_zero", "files": files, "archive": archive,
                 "validation": {"all_images_decoded": True, "roundtrip_images": len(indices)},
                 "unmatched_probe_hashes": len(prepared.get("probe_audit", {}).get("unmatched_hashes", [])),
                 "policy": "Captions separate; all answers retained without token filtering; COCO review only; no bucket migration."}
    write_json(staging / "COMPLETED.json", completed)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging.rename(destination)
    checked_source(spec, training=False)
    write_json(report_path, {**state, **counts, "state": "complete", "updated_at": now(), "path": str(destination)})
    return completed


def publish_catalog(output):
    entries = {}
    for marker in sorted((output / "vqa").glob("*/train/COMPLETED.json")):
        source = marker.parents[1].name
        spec = specification(output, source)
        checked_source(spec)
        entries[f"cambrian_lmdb_{source.lower().replace('-', '_')}_train"] = spec
    catalog = {"version": 1, "datasets": entries}
    write_json(output / "dataset_info.json", catalog)
    if entries:
        write_json(output / "load_ready.yaml", {
            "run_name": "cambrian_lmdb_load_check", "dataset_info_path": str(output / "dataset_info.json"),
            "train_datasets": list(entries), "train_dataset_samples": [256] * len(entries),
            "image_space": "siglip2", "image_size": 224, "text_canvas": 128, "qa_answer_window": 32,
            "qa_rows_force_i2t": True, "num_workers": 2, "prefetch": 2, "micro_batch_size": 4,
            "batch_size": 4, "grad_accum_steps": 1, "num_steps": 1, "seed": 4242,
            "output_dir": "outputs/data-check/cambrian-lmdb"})
    return catalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--probes", type=Path, default=PROBE_HASHES)
    parser.add_argument("--sources", nargs="+")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--scratch", type=Path, help="optional temporary index location, e.g. /dev/shm; 16 GiB DB cap")
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    if output.is_relative_to(root) or root.is_relative_to(output) or output.is_relative_to(Path("/horizon-bucket")):
        parser.error("output must be a separate derived-data directory, never the raw source or bucket")
    if not 1 <= args.workers <= 4:
        parser.error("use 1-4 CPU conversion workers")
    if args.sources and (len(set(args.sources)) != len(args.sources) or any(
            safe_path(source) != source or "/" in source for source in args.sources)):
        parser.error("sources must be distinct, safe directory names")
    if args.scratch:
        args.scratch = args.scratch.resolve(strict=True)
        if args.scratch.is_relative_to(root) or args.scratch.is_relative_to(Path("/horizon-bucket")):
            parser.error("scratch must not write into raw inputs or the bucket")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".conversion.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = {"state": "running", "started_at": now(), "pid": os.getpid(), "host": socket.gethostname(),
                 "root": str(root), "output": str(output), "workers": args.workers}
        status = output / "conversion_status.json"
        write_json(status, state)
        cache = None
        try:
            prepared = prepare(root, output, args.probes, args.scratch)
            index_path = output / "annotations/pairs.sqlite"
            if args.scratch:
                if shutil.disk_usage(args.scratch).free < 2 * index_path.stat().st_size:
                    raise ValueError("not enough scratch space for the read-only index cache")
                cache = tempfile.TemporaryDirectory(prefix=f"uflow-cambrian-read-{os.getpid()}-", dir=args.scratch)
                cached_path = Path(cache.name) / "pairs.sqlite"
                shutil.copyfile(index_path, cached_path)
                index_path = cached_path
            export_captions(root, output, prepared, index_path)
            sources = args.sources or sorted({item["source"] for item in prepared["sources"] if item["kind"] == "vqa"})
            archive_sizes = {item["filename"].removesuffix(".tar.gz"): item["bytes"] for item in
                             json.loads((root / "download_manifest.json").read_text())["files"]}
            sources.sort(key=lambda source: archive_sizes.get(source, 0))
            results = {}
            if not args.prepare_only:
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    futures = {pool.submit(export_source, root, output, source, prepared, index_path): source for source in sources}
                    for future in as_completed(futures):
                        source = futures[future]
                        try:
                            result = future.result()
                            results[source] = result.get("state", result.get("status"))
                        except Exception as error:
                            results[source] = "failed"
                            report = output / "reports" / f"{source}.json"
                            previous = json.loads(report.read_text()) if report.exists() else {}
                            write_json(report, {**previous, "state": "failed", "source": source,
                                               "updated_at": now(), "error": str(error)})
                        catalog = publish_catalog(output)
                        write_json(status, {**state, "updated_at": now(), "sources": results,
                                           "registered_train_sources": len(catalog["datasets"])})
                        print(json.dumps({"source": source, "state": results[source]}), flush=True)
            state["state"] = "prepared" if args.prepare_only else (
                "complete" if all(value == "complete" for value in results.values()) else "partial")
            write_json(status, {**state, "updated_at": now(), "sources": results})
            return int("failed" in results.values())
        except BaseException as error:
            write_json(status, {**state, "state": "failed", "updated_at": now(), "error": str(error)})
            raise
        finally:
            if cache:
                cache.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
