"""Freeze complete native benchmarks without training-reader text or answer filters."""

from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile

from PIL import Image

from evaluation.outputs import writable_output_path
from evaluation.vqa.benchmarks import mmstar, robospatial_home, whatsup
from juice.dataloader.common.lmdb_reader import ImageReader
from juice.dataloader.vqa.adapters.lmdb_vqa import checked_sources, read_episode


EXPECTED_COUNTS = {"robospatial_home": robospatial_home.CATEGORIES, "whatsup": whatsup.SPLITS,
                   "mmstar": mmstar.CATEGORIES}
LMDB_FORMAT = {"robospatial_home": "single_image_vqa_v1", "whatsup": "grouped_image_vqa_v2"}
OPTION_MARKERS = re.compile(r"(?:^|[\s,])([A-D]):\s*|(?m:^\s*\(([A-D])\)\s*)")
POSITION = re.compile(r"\bon the (top|bottom|left|right|behind)[.]?$", re.IGNORECASE)
RELATION = re.compile(r"\b(?:to the (left|right|front|behind|top) of|in (front) of|"
                      r"(above|below|behind|under|on))\s+(?:a|an|the)\s+", re.IGNORECASE)


def whatsup_item(question, answer, annotation):
    options = annotation["caption_options"]
    if not isinstance(options, list) or not 2 <= len(options) <= 4 or len(set(options)) != len(options):
        raise ValueError(f"invalid What'sUp options: {options!r}")
    if answer not in options or any(f"\n{number}. {option}\n" not in question
                                    for number, option in enumerate(options, 1)):
        raise ValueError(f"What'sUp prompt and native choices disagree: {question!r}")
    position = POSITION.search(answer)
    if position:
        relation = position[1].casefold()
    else:
        matches = list(RELATION.finditer(answer))
        if not matches:
            raise ValueError(f"unrecognized What'sUp relation: {answer!r}")
        relation = next(label.casefold() for label in matches[-1].groups() if label)
    return {"question": question, "options": options, "answer_number": options.index(answer) + 1,
            "relation": relation, "answer": answer}


def lmdb_rows(bench, source, split, reader):
    spec = {"root": str(source), "source": bench, "split": split, "format": LMDB_FORMAT[bench]}
    _, completed, members = checked_sources(spec, training=False)
    if len(members) != 1:
        raise ValueError(f"{bench}/{split}: unexpected layout for the pinned native source")
    directory, _, _ = members[0]
    if reader.environment(directory / "index").stat()["entries"] != completed["images"]:
        raise ValueError(f"{bench}/{split}: index count disagrees with completion marker")
    for index in range(completed["images"]):
        entry, pairs, image, _ = read_episode(reader, directory, index, spec)
        uuid = entry["uuid"]
        annotations = reader.get(directory / "meta", f"{uuid}/source_annotations")
        if len(annotations) != len(pairs) or not pairs:
            raise ValueError(f"{uuid}: annotations do not match questions")
        payload = reader.get(image.directory, image.keys[0])
        for (pair_index, (question, answer)), annotation in zip(pairs, annotations):
            if (annotation["question"], annotation["answer"]) != (question, answer):
                raise ValueError(f"{uuid}: stored QA differs from native annotation")
            item = {"question": question, "answer": answer, "category": split, "source_split": split,
                    "question_id": f"{uuid}:{pair_index}", "source_image_id": entry["source_image_id"],
                    "source_row": annotation["source_row"]}
            mask = None
            if bench == "whatsup":
                item.update(whatsup_item(question, answer, annotation))
                item["media_origin"] = {"Controlled": "controlled_capture", "COCO": "coco", "VG": "visual_genome"}[
                    split.split("_")[0]]
            else:
                item["source_file"] = annotation["source_file"]
                if annotation["category"] != split or (split != "context" and answer.casefold() not in ("yes", "no")):
                    raise ValueError(f"{uuid}: invalid RoboSpatial category or answer")
                if split == "context":
                    mask = annotation["mask"]["bytes"]
                    if not mask:
                        raise ValueError(f"{uuid}: context question missing its reference mask")
                    item["image_geometry"] = "full_frame"
            yield item, payload, mask


def mmstar_rows(source):
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(source).iter_batches(batch_size=64):
        for row in batch.to_pylist():
            index, question, answer = row["index"], row["question"], row["answer"]
            options = sorted({colon or paren for colon, paren in OPTION_MARKERS.findall(question)})
            if type(index) is not int or len(options) < 2 or answer not in options:
                raise ValueError(f"MMStar {index}: missing native choices or invalid answer key")
            category, subcategory = row["category"], row["l2_category"]
            if category not in mmstar.CATEGORIES or not subcategory:
                raise ValueError(f"MMStar {index}: invalid native category")
            metadata = row["meta_info"]
            item = {"question_id": index, "question": question, "answer_letter": answer,
                    "option_letters": options, "category": category, "l2_category": subcategory,
                    "source_split": "val", "original_split": metadata["split"],
                    "media_origin": metadata["source"], "source_image_path": metadata["image_path"]}
            image = row["image"]
            yield item, image["bytes"] if isinstance(image, dict) else image, None


def store_media(directory, component, payload):
    if not isinstance(payload, bytes) or not payload:
        raise ValueError(f"expected nonempty encoded bytes for {component}")
    digest = hashlib.sha256(payload).hexdigest()
    with Image.open(io.BytesIO(payload)) as image:
        suffix = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "GIF": ".gif", "BMP": ".bmp",
                  "TIFF": ".tiff"}.get(image.format)
        if suffix is None or getattr(image, "n_frames", 1) != 1:
            raise ValueError(f"unsupported or multi-frame {component} format: {image.format}")
        shape = image.size
        image.verify()
    relative = Path(component) / f"{digest}{suffix}"
    output = directory / relative
    if not output.exists():
        output.write_bytes(payload)
    return str(relative), digest, shape


def build_native_probe(bench, source, output_root):
    source = Path(source).resolve(strict=True)
    output = writable_output_path(Path(output_root) / bench)
    if output.is_relative_to(source if source.is_dir() else source.parent):
        raise ValueError("use an output directory outside the raw source")
    if output.exists():
        raise FileExistsError(f"choose a new probe version: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{bench}-") as staging:
        directory = Path(staging) / bench
        (directory / "images").mkdir(parents=True)
        if bench == "robospatial_home":
            (directory / "masks").mkdir()
        ids, counts, shard_sizes = set(), Counter(), []
        with ImageReader() as reader:
            streams = ([mmstar_rows(source)] if bench == "mmstar" else
                       [lmdb_rows(bench, source, split, reader) for split in EXPECTED_COUNTS[bench]])
            for shard, stream in enumerate(streams):
                items = []
                for item, image, mask in stream:
                    if item["question_id"] in ids:
                        raise ValueError(f"{bench}: duplicate question ID {item['question_id']}")
                    ids.add(item["question_id"])
                    counts[item["category"]] += 1
                    relative, digest, shape = store_media(directory, "images", image)
                    item.update(image_file=f"{bench}/{relative}", group_id=digest, media_sha256=digest)
                    if mask is not None:
                        relative, digest, mask_shape = store_media(directory, "masks", mask)
                        if mask_shape != shape:
                            raise ValueError(f"{item['question_id']}: mask and RGB dimensions differ")
                        item.update(mask_file=f"{bench}/{relative}", mask_sha256=digest)
                    items.append(item)
                shard_sizes.append(len(items))
                (directory / f"probe_shard{shard}.json").write_text(json.dumps({"items": items}, ensure_ascii=False))
        expected = EXPECTED_COUNTS[bench]
        if counts != expected:
            raise ValueError(f"{bench}: expected {sum(expected.values())} questions by group {expected}, found {dict(counts)}")
        funnel = {"total": len(ids), "kept": len(ids), "dropped": 0}
        report = {"bench": bench, "source": str(source), "shards": shard_sizes, **funnel, "per_category": dict(counts)}
        (directory / "drops.json").write_text(json.dumps({"funnel": funnel, "drops": []}))
        (directory / "BUILD_COMPLETED.json").write_text(json.dumps(report, indent=2))
        directory.rename(output)
    return report
