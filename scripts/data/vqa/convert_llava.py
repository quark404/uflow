"""Convert each full upstream dataset to the existing LMDB training layout on JFS."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import io
from itertools import islice
import json
from pathlib import Path
import time
import zipfile

from PIL import Image
import yaml

from juice.dataloader.common.json_reader import iter_annotations
from juice.dataloader.common.lmdb_reader import ImageReader
from juice.dataloader.common.lmdb_writer import Writer
from juice.dataloader.vqa.adapters.lmdb_vqa import COMPONENTS, checked_source, read_episode
from juice.dataloader.vqa.catalog import source_path
from juice.dataloader.vqa.datasets import get_source
from scripts.data.vqa.pretrain.download import write_json
from scripts.data.vqa.readers import member_name


def prepared_row(row, definition):
    profile = get_source(definition["source"])
    image = member_name(row["image"])
    if definition.get("archives"):
        if any(image.startswith(prefix) for prefix in definition["excluded_prefixes"]):
            return None
        if not any(image.startswith(prefix) for prefix in definition["training_prefixes"]):
            raise ValueError(f"{profile.name}: unclassified image split: {image}")
    turns = row["conversations"]
    if len(turns) % 2 or any(turn["from"] != ("human" if index % 2 == 0 else "gpt")
                            for index, turn in enumerate(turns)):
        raise ValueError(f"{profile.name}: expected paired human/gpt supervision")
    pairs = [(turns[index]["value"].replace("<image>", "").strip(), turns[index + 1]["value"].strip())
             for index in range(0, len(turns), 2)]
    if definition["kind"] == "caption":
        pairs = [("Describe the image.", answer) for _, answer in pairs]
    return image, pairs, str(row["id"])


def convert_dataset(name, definition, root, *, io_threads=8, split="train"):
    usage = {"train": "train", "validation": "evaluation_only"}[split]
    root = Path(root).resolve()
    if root.is_relative_to("/horizon-bucket"):
        raise ValueError("New datasets must be converted off bucket before publication")
    parent = root / name
    parent.mkdir(parents=True, exist_ok=False)
    output = parent / split
    annotation = source_path(Path(definition["root"]), definition["annotation"])
    source_stat = annotation.stat()
    counts, excluded_counts, recovered_images, started = Counter(), Counter(), {}, time.monotonic()
    status_path = parent / "conversion_status.json"

    def progress(state, **details):
        report = {"state": state, "dataset": name, "source": definition["source"],
                  "annotation": str(annotation), "output": str(output), "counts": dict(counts),
                  "recovered_images": recovered_images, "seconds": time.monotonic() - started, **details}
        write_json(status_path, report)
        print(json.dumps(report), flush=True)

    progress("running")
    writer = Writer(output, image_sync=False)
    spec = {"adapter": f"lmdb_{definition['kind']}", "source": definition["source"], "root": str(parent),
            "format": "grouped_image_vqa_v2", "split": split, "usage": usage}
    try:
        with ExitStack() as stack:
            archives = [stack.enter_context(zipfile.ZipFile(path)) for path in definition.get("archives", [])]
            repairs = definition.get("repair_images", {})
            repair_archives = {
                path: stack.enter_context(zipfile.ZipFile(path))
                for path in {item["archive"] for item in repairs.values()}
            }
            locations = {}
            for archive in archives:
                for member in archive.namelist():
                    if not member.endswith("/"):
                        if member in locations:
                            raise ValueError(f"duplicate image member across upstream archives: {member}")
                        locations[member] = archive

            def read(row):
                prepared = prepared_row(row, definition)
                if prepared is None:
                    return None
                image, pairs, identity = prepared
                if archives:
                    archive = locations.get(image)
                    if archive is None:
                        return None, None, None, image, None
                    payload = archive.read(image)
                else:
                    image_path = source_path(Path(definition["root"]) / definition["image_root"], image)
                    try:
                        payload = image_path.read_bytes()
                    except FileNotFoundError:
                        return None, None, None, image, None
                recovery = None
                try:
                    with Image.open(io.BytesIO(payload)) as decoded:
                        decoded.load()
                        shape = [decoded.height, decoded.width, 3]
                except OSError as error:
                    repair = repairs.get(image)
                    if repair is None or archives:
                        error.args = (f"{image}: {error}", *error.args[1:])
                        raise
                    payload = repair_archives[repair["archive"]].read(repair["member"])
                    try:
                        with Image.open(io.BytesIO(payload)) as decoded:
                            decoded.load()
                            shape = [decoded.height, decoded.width, 3]
                    except OSError as error:
                        error.args = (f"{image} ({repair['archive']}:{repair['member']}): {error}", *error.args[1:])
                        raise
                    recovery = (image, repair)
                return payload, shape, pairs, identity, recovery

            with ThreadPoolExecutor(max_workers=io_threads) as executor:
                rows = iter(iter_annotations(annotation))
                while True:
                    batch = list(islice(rows, 256))
                    if not batch:
                        break
                    for result in executor.map(read, batch):
                        counts["rows"] += 1
                        if result is None:
                            counts["excluded_split"] += 1
                            continue
                        payload, shape, pairs, identity, recovery = result
                        if payload is None:
                            counts["excluded_missing_images"] += 1
                            excluded_counts[identity] += 1
                            continue
                        if recovery is not None:
                            image, repair = recovery
                            counts["recovered_image_rows"] += 1
                            recovered_images[image] = repair
                        counts["input_pairs"] += len(pairs)
                        uuid = hashlib.sha256(payload).hexdigest()
                        previous = writer.get("labels", f"{uuid}/question_answer")
                        existing = previous[0][1] if previous else []
                        known, accepted = set(existing), []
                        for pair in pairs:
                            if not all(pair):
                                counts["empty_pairs"] += 1
                            elif pair in known:
                                counts["duplicate_pairs"] += 1
                            else:
                                known.add(pair)
                                accepted.append(pair)
                        if not accepted:
                            continue
                        if not previous:
                            writer.put("index", str(counts["images"]), {
                                "uuid": uuid, "num_steps": 1, "task_name": definition["source"],
                                "source_split": split, "source_image_id": identity})
                            writer.put("meta", f"{uuid}/camera_names", ["image"])
                            writer.put("meta", f"{uuid}/image_shape", shape)
                            writer.put("meta", f"{uuid}/source_metadata", {
                                "source": definition["source"], "upstream_id": identity,
                                "sample_kind": definition["kind"], "image_sha256": uuid})
                            writer.put("image", f"{uuid}/image/0", payload)
                            counts["images"] += 1
                        writer.put("labels", f"{uuid}/question_answer", [(0, existing + accepted)],
                                   overwrite=bool(previous))
                        counts["questions"] += len(accepted)
                    writer.commit()
                    if counts["rows"] % 4096 == 0:
                        progress("running")
        current_stat = annotation.stat()
        if not counts["questions"] or (current_stat.st_size, current_stat.st_mtime_ns) != (
                source_stat.st_size, source_stat.st_mtime_ns):
            raise ValueError("Conversion requires nonempty supervision and unchanged upstream annotations")
    except BaseException as error:
        progress("failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        writer.close()
    with ImageReader() as reader:
        for index in {0, counts["images"] // 2, counts["images"] - 1}:
            _, pairs, image, _ = read_episode(reader, output, index, spec)
            with reader.read(image) as decoded:
                assert pairs and decoded.mode == "RGB"
    marker = {"status": "complete", "format": spec["format"], "sample_kind": definition["kind"],
              "dataset": definition["source"], "split": split, "usage": usage,
              "images": counts["images"], "questions": counts["questions"], "counts": dict(counts),
              "excluded_images": dict(excluded_counts), "recovered_images": recovered_images,
              "annotation": str(annotation), "all_written_images_decoded": True,
              "deduplication": "encoded_image_and_native_pairs_within_dataset",
              "files": {f"{component}/data.mdb": {"bytes": (output / component / "data.mdb").stat().st_size}
                        for component in COMPONENTS}}
    write_json(output / "COMPLETED.json", marker)
    checked_source(spec, training=split == "train")
    progress("complete")
    return marker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="data/vqa/conversion.yaml")
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--io-threads", type=int, default=8)
    parser.add_argument("--dataset-workers", type=int, default=3)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    with ThreadPoolExecutor(max_workers=args.dataset_workers) as executor:
        list(executor.map(lambda name: convert_dataset(
            name, config["datasets"][name], config["output_root"], io_threads=args.io_threads,
            split=config["datasets"][name].get("split", "train")), args.datasets))


if __name__ == "__main__":
    main()
