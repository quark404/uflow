"""Scan all configured packs without generating tasks, copying images or training."""

import argparse
from pathlib import Path

import yaml

from juice.dataloader.trajectory.catalog import scan_catalog
from juice.dataloader.trajectory.collection import scan_collection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="data/trajectory/sources/abc130k.yaml")
    parser.add_argument("--work-dir", default="outputs/data-check/abc130k-catalog")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sources", nargs="+", help="Only scan these collection source names")
    args = parser.parse_args()
    if yaml.safe_load(Path(args.config).read_text()).get("kind") == "collection":
        report = scan_collection(args.config, args.work_dir, args.workers, args.sources)
        failed = report["status"] != "complete"
    else:
        if args.sources:
            parser.error("--sources requires a collection config")
        report = scan_catalog(args.config, args.work_dir, args.workers)
        failed = report["pack_failures"]
    if failed:
        raise SystemExit("Some packs failed. See catalog issues and rerun to retry; training selection is blocked.")


if __name__ == "__main__":
    main()
