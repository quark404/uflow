"""Read-only, seeded structure/image audits of every split in registered VQA LMDB roots."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import time

from juice.dataloader.vqa.adapters.lmdb_vqa import COMPONENTS, checked_source, read_episode
from juice.dataloader.vqa.catalog import load_catalog
from juice.dataloader.common.lmdb_reader import ImageReader, LMDBImage
from scripts.data.reports import report_path, write_report


def inspect_partition(spec, count, seed):
    directory, marker = checked_source(spec, training=False)
    files = [directory / "COMPLETED.json", *[directory / component / "data.mdb" for component in COMPONENTS]]
    before = {str(path): (path.stat().st_size, path.stat().st_mtime_ns) for path in files}
    checked_episodes = checked_frames = checked_pairs = 0
    errors, examples = [], []
    cameras = Counter()
    with ImageReader() as reader:
        episodes = reader.environment(directory / "index").stat()["entries"]
        indices = random.Random(seed).sample(range(episodes), min(count, episodes))
        for index in indices:
            try:
                entry, pairs, image, frame_indices = read_episode(reader, directory, index, spec)
                for _, pair in pairs:
                    if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                            or any(not isinstance(value, str) or not value.strip() for value in pair)):
                        raise ValueError("invalid question/answer pair")
                frame_sizes = []
                for key in image.keys:
                    with reader.read(LMDBImage(image.directory, (key,))) as frame:
                        frame_sizes.append(list(frame.size))
                    checked_frames += 1
                with reader.read(image) as model_image:
                    model_image_size = list(model_image.size)
                if len(examples) < 2:
                    examples.append({"uuid": entry["uuid"], "index": index, "qa_count": len(pairs),
                                     "question": pairs[0][1][0] if pairs else None,
                                     "answer": pairs[0][1][1] if pairs else None,
                                     "frame_sizes": frame_sizes, "frame_indices": frame_indices,
                                     "assembled_image_size": model_image_size})
                cameras[len(image.keys)] += 1
                checked_episodes += 1
                checked_pairs += len(pairs)
            except Exception as error:
                errors.append({"index": index, "error": f"{type(error).__name__}: {error}"})
    after = {str(path): (path.stat().st_size, path.stat().st_mtime_ns) for path in files}
    if before != after:
        errors.append({"error": "source file size/mtime changed during the check"})
    return {"directory": str(directory), "source": spec["source"], "split": spec["split"],
            "format": marker["format"], "training_allowed": spec["split"] == "train"
            and spec.get("usage") == "train" and marker.get("usage") != "evaluation_only",
            "completion_sha256": hashlib.sha256((directory / "COMPLETED.json").read_bytes()).hexdigest(),
            "source_images": marker.get("images"), "source_questions": marker.get("questions"),
            "index_episodes": episodes, "checked_episodes": checked_episodes, "decoded_frames": checked_frames,
            "checked_pairs": checked_pairs, "camera_counts": dict(cameras), "sample_indices": indices,
            "source_file_snapshot_unchanged": before == after, "examples": examples, "errors": errors}


def inspect_sources(catalog, count, seed):
    started = time.monotonic()
    partitions, errors = [], []
    for spec in load_catalog(catalog).values():
        if spec.get("adapter") not in {"lmdb_vqa", "lmdb_caption"}:
            continue
        try:
            root = Path(spec["root"])
            for directory in sorted(root.iterdir()):
                if not directory.is_dir() or not (directory / "COMPLETED.json").is_file():
                    continue
                partition_spec = dict(spec, split=directory.name)
                partition_seed = seed ^ int.from_bytes(hashlib.sha256(str(directory).encode()).digest()[:8], "big")
                try:
                    report = inspect_partition(partition_spec, count, partition_seed)
                    partitions.append(report)
                    print(json.dumps({"source": spec["source"], "split": directory.name,
                                      "episodes": report["checked_episodes"], "errors": len(report["errors"])}), flush=True)
                except Exception as error:
                    errors.append({"directory": str(directory), "error": f"{type(error).__name__}: {error}"})
        except Exception as error:
            errors.append({"source": spec["source"], "error": f"{type(error).__name__}: {error}"})
    failed = bool(errors or not partitions or any(partition["errors"] for partition in partitions))
    return {"state": "failed" if failed else "complete", "checked_at": datetime.now(timezone.utc).isoformat(),
            "seed": seed, "episodes_per_split": count, "partitions": partitions, "errors": errors,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "scope": "random episode samples across all discovered completed splits; not a full hash/semantic audit"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default="data/vqa/datasets.json")
    parser.add_argument("--episodes-per-split", type=int, default=8)
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--report", type=report_path, help="optional JFS JSON path; default: stdout only")
    args = parser.parse_args(argv)
    if args.episodes_per_split < 1:
        parser.error("episodes-per-split must be positive")
    report = inspect_sources(args.catalog, args.episodes_per_split, args.seed)
    write_report(report, args.report)
    return int(report["state"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
