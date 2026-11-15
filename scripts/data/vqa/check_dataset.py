"""Resolve named VQA/caption LMDBs and check every member with bounded image reads."""

import argparse
from datetime import datetime, timezone
import random
import time

from juice.dataloader.common.lmdb_reader import ImageReader
from juice.dataloader.vqa.adapters.lmdb_vqa import checked_sources, read_episode
from juice.dataloader.vqa.catalog import resolve_dataset_sources
from scripts.data.reports import report_path, write_report


def audit(catalog, datasets, media_group="images_01", samples=1, members_per_source=8):
    started = time.monotonic()
    report = {"checked_at": datetime.now(timezone.utc).isoformat(), "datasets": {}, "media_group": media_group,
              "scope": "all_selected_member_completion_markers_with_bounded_media_samples_no_training_or_publication"}
    with ImageReader() as reader:
        for dataset in datasets:
            print(f"checking {dataset}", flush=True)
            result = report["datasets"][dataset] = {"sources": {}, "errors": []}
            try:
                sources = resolve_dataset_sources(catalog, dataset, media_group=media_group)
                if not sources:
                    raise ValueError("no registered LMDB partition for this media group")
                for name, spec in sources.items():
                    _, marker, members = checked_sources(spec, training=False)
                    checked = 0
                    limit = min(members_per_source or len(members), len(members))
                    indices = sorted(random.Random(4242).sample(range(len(members)), limit))
                    for member_index in indices:
                        directory, child, _ = members[member_index]
                        count = reader.environment(directory / "index").stat()["entries"]
                        for index in range(min(samples, count)):
                            entry, pairs, image, _ = read_episode(reader, directory, index, child)
                            if not pairs or any(not question.strip() or not answer.strip() for _, (question, answer) in pairs):
                                raise ValueError(f"{entry['uuid']}: empty question or answer")
                            with reader.read(image) as decoded:
                                decoded.load()
                            checked += 1
                    if not checked:
                        raise ValueError("no valid episodes")
                    result["sources"][name] = {"reader": spec, "members": len(members), "images": marker["images"],
                                               "pairs": marker["questions"], "checked_episodes": checked,
                                               "checked_members": len(indices), "sampled_member_indices": indices}
                result["status"] = "passed"
            except Exception as error:
                result.update(status="failed", errors=[f"{type(error).__name__}: {error}"])
    failed = any(result["status"] != "passed" for result in report["datasets"].values())
    report.update(status="failed" if failed else "passed", elapsed_seconds=round(time.monotonic() - started, 3))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default="data/vqa/datasets.json")
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--media-group", choices=("images_01", "images_02", "video"), default="images_01")
    parser.add_argument("--samples-per-member", type=int, default=1)
    parser.add_argument("--members-per-source", type=int, default=8, help="media sample budget; 0 samples every member")
    parser.add_argument("--report", type=report_path)
    args = parser.parse_args(argv)
    if args.samples_per_member < 1 or args.members_per_source < 0:
        parser.error("samples-per-member must be positive and members-per-source must be nonnegative")
    report = audit(args.catalog, args.datasets, args.media_group, args.samples_per_member, args.members_per_source)
    write_report(report, args.report)
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
