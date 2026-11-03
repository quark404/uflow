"""Build a COCO QA train partition from native Cambrian annotations on JFS."""

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import re
import sqlite3
import zipfile

from PIL import Image

from data.image_text_lmdb.cambrian10m import ANNOTATION_SHA256, REVISION, load_protected_images
from data.image_text_lmdb.plan import checked_path
from data.image_text_lmdb.repack import Package, validate_package
from data.juice_pretrain_vqa.download import write_json
from juice.data.catalog import load_inventory


NATIVE_PATH = re.compile(r"^coco/(train2017|val2017)/([0-9]{12})\.(?:jpg|jpeg|png)$", re.I)
TRAIN_IMAGE = re.compile(r"^train2014/COCO_train2014_([0-9]{12})\.jpg$", re.I)
ANNOTATIONS_2017_MD5 = "f4bbac642086de4f52a3fdda2de5fa2c"


def native_id(path):
    match = NATIVE_PATH.fullmatch(path)
    if match is None:
        raise ValueError(f"unrecognized COCO native image path: {path}")
    return int(match.group(2)), match.group(1).lower()


def eligible_coco_images(groups, train_ids, val2014_ids, val2017_ids, protected_paths):
    protected = {native_id(path)[0] for path in protected_paths if path.startswith("coco/")}
    parsed = []
    for asset, paths, heldout in groups:
        if not isinstance(paths, list) or len(paths) != 1:
            raise ValueError("COCO train requires exactly one image per native group")
        identity, source_split = native_id(paths[0])
        parsed.append((identity, asset, source_split))
        if heldout or source_split == "val2017":
            protected.add(identity)
    selected, counts = defaultdict(list), Counter()
    for identity, asset, source_split in parsed:
        counts["native_groups"] += 1
        if identity in val2014_ids:
            counts["excluded_val2014"] += 1
        elif identity in val2017_ids:
            counts["excluded_val2017"] += 1
        elif identity in protected:
            counts["excluded_probe"] += 1
        elif identity not in train_ids:
            counts["excluded_not_train2014"] += 1
        else:
            selected[identity].append(asset)
            counts["eligible_groups"] += 1
    counts["eligible_image_ids"] = len(selected)
    return dict(selected), dict(counts)


def build(database_path, image_zip, output, train_ids, val2014_ids, val2017_ids, protected_paths,
          metadata_scratch=None):
    database_path, image_zip = checked_path(database_path), checked_path(image_zip)
    database = sqlite3.connect(database_path.as_uri() + "?mode=ro", uri=True)
    database.execute("PRAGMA query_only=ON")
    database.execute("PRAGMA cache_size=-262144")
    rows = database.execute("SELECT asset,paths,heldout FROM groups WHERE prefix='coco' AND image_count=1")
    groups = [(asset, json.loads(paths), heldout) for asset, paths, heldout in rows]
    multi = database.execute("SELECT COUNT(*) FROM groups WHERE prefix='coco' AND image_count!=1").fetchone()[0]
    if multi:
        database.close()
        raise ValueError("COCO has multi-image groups; explicit adaptation required")
    selected, counts = eligible_coco_images(groups, train_ids, val2014_ids, val2017_ids, protected_paths)
    package = Package(output, metadata_scratch=metadata_scratch)
    seen = set()
    try:
        with zipfile.ZipFile(image_zip) as archive:
            for entry in archive.infolist():
                match = TRAIN_IMAGE.fullmatch(entry.filename)
                if match is None:
                    continue
                identity = int(match.group(1))
                if identity not in selected:
                    continue
                if identity in seen:
                    raise ValueError(f"duplicate COCO image ID in archive: {identity}")
                seen.add(identity)
                pairs = []
                for asset in selected[identity]:
                    records = database.execute(
                        "SELECT question,answer,line,turn,origin,original_id,occurrences FROM pairs "
                        "WHERE asset=? AND kind='vqa' ORDER BY line,turn", (asset,))
                    pairs.extend({"question": question, "answer": answer,
                                  "provenance": [{"line": line, "turn": turn, "origin": origin,
                                                  "original_id": original_id, "occurrences": occurrences}],
                                  "native": {"coco_image_id": identity, "asset": asset}}
                                 for question, answer, line, turn, origin, original_id, occurrences in records)
                if not pairs:
                    counts["eligible_images_without_vqa"] = counts.get("eligible_images_without_vqa", 0) + 1
                    continue
                payload = archive.read(entry)
                with Image.open(io.BytesIO(payload)) as image:
                    image.verify()
                with Image.open(io.BytesIO(payload)) as image:
                    shape = [image.height, image.width, 3]
                package.partition("coco_qa", 1, "vqa", "train").add(
                    [payload], [shape], pairs, {"coco_image_id": identity, "annotation": "Cambrian10M.jsonl",
                                                "revision": REVISION, "image_split": "train2014"})
                if len(seen) % 5000 == 0:
                    package.progress(state="materializing", eligible_images=len(selected),
                                     processed_images=len(seen))
        missing = set(selected) - seen
        if missing:
            raise ValueError(f"eligible images missing from train2014 archive: {len(missing)}")
        if not package.partitions:
            raise ValueError("no COCO VQA pairs passed isolation")
        result = package.finish()
        validation = validate_package(package.root)
        partition = result["partitions"][0]
        counts["duplicate_pairs"] = partition["counts"].get("duplicate_pairs", 0)
        report = {"status": "complete", "images": partition["images"], "questions": partition["questions"],
                  "counts": counts, "validation": validation,
                  "scope": "Native Cambrian10M COCO VQA on COCO train2014 images; val2014, val2017 "
                           "and protected probe IDs excluded; exact pairs deduplicated per image. "
                           "Cross-dataset QA overlap and full image decode are not audited."}
        write_json(package.root / "coco_qa_report.json", report)
        return report
    finally:
        database.close()
        for partition in package.partitions.values():
            partition.writer.close()
        if package.metadata_scratch is not None:
            package.metadata_scratch.cleanup()


def image_ids(archive, member, expected):
    with zipfile.ZipFile(checked_path(archive)) as source:
        document = json.load(source.open(member))
    values = {row["id"] for row in document["images"]}
    if len(values) != expected or len(document["images"]) != expected:
        raise ValueError(f"unexpected COCO image IDs in {member}")
    return values


def verify_2017(path):
    checksum = hashlib.md5()
    with checked_path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            checksum.update(chunk)
    if checksum.hexdigest() != ANNOTATIONS_2017_MD5:
        raise ValueError("official COCO 2017 annotations MD5 differs")


def verify_receipt(root, filename):
    path = checked_path(root / "coco2014" / filename)
    receipts = [json.loads(line) for line in (root / "verified_files.jsonl").read_text().splitlines()]
    matching = [item for item in receipts if item["file"]["relative_path"] == f"coco2014/{filename}"]
    if len(matching) != 1:
        raise ValueError(f"missing or duplicate verified receipt for {filename}")
    receipt = matching[0]
    if path.stat().st_size != receipt["file"]["bytes"] or path.stat().st_mtime_ns != receipt["mtime_ns"]:
        raise ValueError(f"verified COCO input changed: {filename}")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--annotations-2017", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, default=Path("data/processing_info.json"))
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args(argv)
    work = checked_path(args.work_root)
    annotation = json.loads((work / "ANNOTATIONS_COMPLETED.json").read_text())
    if annotation.get("sha256") != ANNOTATION_SHA256 or annotation.get("revision") != REVISION:
        raise ValueError("native annotation identity differs")
    raw = checked_path(args.raw_root)
    annotations2014 = verify_receipt(raw, "annotations_trainval2014.zip")
    images = verify_receipt(raw, "train2014.zip")
    verify_2017(args.annotations_2017)
    train = image_ids(annotations2014, "annotations/captions_train2014.json", 82783)
    val2014 = image_ids(annotations2014, "annotations/captions_val2014.json", 40504)
    val2017 = image_ids(args.annotations_2017, "annotations/captions_val2017.json", 5000)
    protected = load_protected_images(load_inventory(args.inventory))
    report = build(work / "annotations.sqlite", images, args.output_root, train, val2014, val2017,
                   protected, metadata_scratch=args.scratch)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
