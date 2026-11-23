"""Materialize captions using only our downloaded Cambrian images on JFS."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import io
import itertools
import json
from pathlib import Path
import time

from PIL import Image

from scripts.data.vqa.pretrain.prepare_lmdb import FORMAT, now, write_json
from juice.dataloader.vqa.adapters.lmdb_vqa import COMPONENTS, checked_source, read_episode
from juice.dataloader.vqa.catalog import source_path
from juice.dataloader.common.json_reader import iter_annotations
from juice.dataloader.common.lmdb_reader import ImageReader
from juice.dataloader.common.lmdb_writer import Writer


def specification(collection, source):
    split = "review" if source == "coco" else "train"
    return {"adapter": "lmdb_caption", "root": str(collection / "caption_lmdb" / source),
            "source": f"cambrian_caption_{source}", "split": split,
            "usage": "review_only" if split == "review" else "train", "format": FORMAT}


def read_image(root, row):
    image_path = source_path(root, row["image"]).resolve(strict=True)
    if not image_path.is_relative_to(root):
        raise ValueError("caption image escapes our downloaded source directory")
    if image_path.stat().st_size > 128 << 20:
        raise ValueError("caption image exceeds 128 MiB")
    payload = image_path.read_bytes()
    with Image.open(io.BytesIO(payload)) as image, image.convert("RGB") as rgb:
        shape = [rgb.height, rgb.width, 3]
    return row, payload, shape


def convert_source(root, collection, source, signature, io_workers=8):
    root, collection = Path(root).resolve(), Path(collection).resolve()
    if any(path.is_relative_to("/horizon-bucket") for path in (root, collection)):
        raise ValueError("caption conversion never reads or copies bucket data")
    if not source or Path(source).name != source or source in {".", ".."}:
        raise ValueError("source must be a single directory name")
    spec = specification(collection, source)
    destination = Path(spec["root"]) / spec["split"]
    if destination.exists():
        _, marker = checked_source(spec, training=False)
        if marker.get("signature") != signature:
            raise ValueError("caption source changed; do not overwrite completed LMDB")
        return marker
    images = (root / "extracted").resolve(strict=True)
    if not images.is_relative_to(root):
        raise ValueError("extracted images must stay within our own downloaded root")
    manifest = json.loads((root / "download_manifest.json").read_text())
    archive = next((entry for entry in manifest["files"] if entry["filename"] == f"{source}.tar.gz"), None)
    if archive is None or not (root / archive["filename"]).is_file():
        return {"state": "awaiting_own_download", "source": source}
    extraction_path = (images / source / ".juice_extraction_complete.json").resolve(strict=True)
    if not extraction_path.is_relative_to(root):
        raise ValueError("extraction marker must not refer outside our own downloaded root")
    extraction = json.loads(extraction_path.read_text())
    if extraction.get("sha256") != archive["sha256"] or extraction.get("revision") != manifest["revision"]:
        raise ValueError("download/extraction identity mismatch")
    staging = collection / ".caption_lmdb.partial" / source
    staging.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    started = time.monotonic()
    progress_path = collection / "caption_reports" / f"{source}.json"

    def progress(state, **extra):
        write_json(progress_path, {"state": state, "source": source, "updated_at": now(),
                   "elapsed_seconds": round(time.monotonic() - started, 3), **dict(counts), **extra})

    writer = Writer(staging)
    try:
        progress("running")
        with ThreadPoolExecutor(max_workers=io_workers) as pool:
            rows = (row for row in iter_annotations(collection / "captions/caption.jsonl")
                    if row["source"] == source)
            while batch := list(itertools.islice(rows, 64)):
                accepted = []
                for row in batch:
                    counts["annotation_pairs"] += 1
                    if row.get("probe_image"):
                        counts["excluded_probe_pairs"] += 1
                    elif row.get("kind") != "caption" or not isinstance(row.get("text"), str) or not row["text"].strip():
                        raise ValueError("invalid caption annotation")
                    else:
                        accepted.append(row)
                for row, payload, shape in pool.map(lambda row: read_image(images, row), accepted):
                    uuid = f"{spec['source']}:{spec['split']}:{hashlib.sha256(row['image'].encode()).hexdigest()[:32]}"
                    existing = writer.get("labels", f"{uuid}/question_answer")
                    pairs = existing[0][1] if existing else []
                    pair = (row.get("prompt") or "Describe the image.", row["text"].strip())
                    if pair in pairs:
                        counts["duplicate_pairs"] += 1
                        continue
                    if not existing:
                        writer.put("index", str(counts["images"]), {"uuid": uuid, "num_steps": 1,
                                   "task_name": spec["source"], "source_split": spec["split"],
                                   "source_image_id": row["image"]})
                        writer.put("meta", f"{uuid}/camera_names", ["image"])
                        writer.put("meta", f"{uuid}/image_shape", shape)
                        writer.put("image", f"{uuid}/image/0", payload)
                        metadata = {"image": row["image"], "sample_kind": "caption", "annotation_ids": []}
                        counts["images"] += 1
                    else:
                        metadata = writer.get("meta", f"{uuid}/source_metadata")
                    metadata["annotation_ids"].append(row["id"])
                    writer.put("labels", f"{uuid}/question_answer", [(0, pairs + [pair])], overwrite=bool(existing))
                    writer.put("meta", f"{uuid}/source_metadata", metadata, overwrite=bool(existing))
                    counts["captions"] += 1
                writer.commit()
                progress("running")
        if not counts["images"]:
            raise ValueError("no eligible caption images; do not publish an empty source")
    except BaseException as error:
        progress("failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        writer.close()
    indices = sorted({0, counts["images"] - 1, *(position * counts["images"] // 16 for position in range(16))})
    with ImageReader() as reader:
        for index in indices:
            _, pairs, image, _ = read_episode(reader, staging, index, spec)
            if not pairs:
                raise ValueError("empty caption group")
            with reader.read(image) as decoded:
                if decoded.mode != "RGB":
                    raise ValueError("round-trip decoding failed")
    marker = {"status": "complete", "format": FORMAT, "dataset": spec["source"], "split": spec["split"],
              "usage": spec["usage"], "sample_kind": "caption", "signature": signature,
              "completed_at": now(), "images": counts["images"], "questions": counts["captions"],
              "captions": counts["captions"], "counts": dict(counts),
              "files": {f"{component}/data.mdb": {"bytes": (staging / component / "data.mdb").stat().st_size}
                        for component in COMPONENTS},
              "validation": {"all_images_decoded": True, "roundtrip_images": len(indices)},
              "policy": "Only self-downloaded JFS media; no bucket reads/copies; probe exclusion; COCO review; no tokenizer truncation."}
    write_json(staging / "COMPLETED.json", marker)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging.rename(destination)
    checked_source(spec, training=False)
    progress("complete", path=str(destination))
    return marker


def publish_catalog(collection):
    catalog = json.loads((collection / "dataset_info.json").read_text())
    entries, review = dict(catalog["datasets"]), {}
    for path in sorted((collection / "caption_lmdb").glob("*/*/COMPLETED.json")):
        spec = specification(collection, path.parent.parent.name)
        checked_source(spec, training=False)
        (entries if spec["usage"] == "train" else review)[spec["source"]] = spec
    merged = {"version": 1, "datasets": entries, "review_only": review}
    write_json(collection / "image_text_dataset_info.json", merged)
    return merged


def caption_sources(path, expected_hash):
    checksum, sources = hashlib.sha256(), set()
    with path.open("rb") as stream:
        for line_number, payload in enumerate(stream, start=1):
            checksum.update(payload)
            if line_number == 1:
                payload = payload.removeprefix(b"\xef\xbb\xbf")
            if payload.strip():
                sources.add(json.loads(payload)["source"])
    if checksum.hexdigest() != expected_hash:
        raise ValueError("caption annotations do not match their completion marker")
    return sorted(sources, key=lambda source: (source == "coco", source))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--io-workers", type=int, default=8)
    args = parser.parse_args(argv)
    root, collection = args.root.resolve(strict=True), args.collection.resolve(strict=True)
    if not all(path.is_relative_to("/jfs-public") for path in (root, collection)):
        parser.error("only our downloaded JFS data may be converted; bucket is adaptation-only")
    if root.is_relative_to(collection) or collection.is_relative_to(root):
        parser.error("raw downloads and derived collection must be separate")
    if not 1 <= args.io_workers <= 32:
        parser.error("io-workers must be in [1,32]")
    completed = json.loads((collection / "captions/COMPLETED.json").read_text())
    expected_hash = completed["files"]["caption.jsonl"]["sha256"]
    signature = hashlib.sha256(f"caption-lmdb-v1:{completed['signature']}:{expected_hash}".encode()).hexdigest()
    with (collection / ".caption_conversion.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            sources = caption_sources(collection / "captions/caption.jsonl", expected_hash)
        except ValueError as error:
            parser.error(str(error))
        states = {}
        for source in sources:
            try:
                marker = convert_source(root, collection, source, signature, args.io_workers)
                states[source] = {"state": marker.get("state", marker.get("status")),
                                  "images": marker.get("images"), "captions": marker.get("captions")}
            except Exception as error:
                states[source] = {"state": "failed", "error": f"{type(error).__name__}: {error}"}
            publish_catalog(collection)
            write_json(collection / "caption_conversion_status.json", {"updated_at": now(), "sources": states,
                       "pending": [name for name in sources if name not in states]})
            print(json.dumps({"source": source, **states[source]}), flush=True)
    return int(any(state["state"] == "failed" for state in states.values()))


if __name__ == "__main__":
    raise SystemExit(main())
