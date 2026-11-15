"""Read-only check of selected source images; no downloads, copies or caches."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from juice.dataloader.vqa.catalog import load_image_captions
from juice.dataloader.common.lmdb_reader import ImageReader, LMDBImage
from juice.training.config import TrainConfig


def check_image(record, reader=None):
    if reader is None:
        with ImageReader() as owned_reader:
            return check_image(record, owned_reader)
    try:
        with reader.read(record.image) as image:
            image.load()
        return None
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        return {"dataset": record.dataset, "image": str(record.image), "error": str(error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base/base_vl.yaml")
    parser.add_argument("--images", type=int, default=8, help="number to decode; 0 checks every selected image")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.images < 0 or args.workers < 1:
        parser.error("--images must be >= 0 and --workers must be >= 1")
    cfg = TrainConfig.from_yaml(args.config)
    if not cfg.train_datasets:
        parser.error("this check needs train_datasets in the config")
    records, summaries = load_image_captions(cfg)
    print(json.dumps({"datasets": summaries}, ensure_ascii=False), flush=True)
    selected = records[:args.images] if args.images else records
    if any(isinstance(record.image, LMDBImage) for record in selected):
        with ImageReader() as reader:
            failures = [failure for record in selected if (failure := check_image(record, reader)) is not None]
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            failures = [failure for failure in executor.map(check_image, selected) if failure is not None]
    print(json.dumps({"checked_images": len(selected), "failed_images": len(failures),
                      "errors": failures[:20]}, ensure_ascii=False, indent=2), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
