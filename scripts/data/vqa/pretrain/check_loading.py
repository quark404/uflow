"""Check file-backed or LMDB VQA tensors and loading without model training."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import time

from PIL import Image
import torch

from juice.model.representations import load_tokenizer
from juice.dataloader.common.lmdb_reader import ImageReader
from juice.training.config import TrainConfig
from juice.dataloader.vqa.webdataset import make_loader
from juice.training.objectives.loss import I2T, sample_regimes_and_times
from scripts.data.reports import report_path, write_report


def check_sample(record, processor, reader=None):
    if reader is None:
        with ImageReader() as owned_reader:
            return check_sample(record, processor, owned_reader)
    with reader.read(record.image) as image:
        sample = processor({"png": image, "txt": record.caption, "json": record.metadata})
    if record.metadata is not None:
        start = record.metadata["answer_tok_start"]
        end = record.metadata["answer_tok_end"]
        expected = processor.tokenizer(record.caption, add_special_tokens=False)["input_ids"]
        if (sample["answer_tok_start"] != start or sample["qa_window"] != record.metadata["qa_window"]
                or sample["input_ids"][:end].tolist() != expected
                or int(sample["attention_mask"].sum()) != len(expected) + 1
                or not 1 <= end - start < record.metadata["qa_window"]):
            raise ValueError(f"{record.source_id}: QA token boundaries did not survive processing")
    return sample


def validate_loading(cfg, images_per_dataset, batches):
    started = time.monotonic()
    tokenizer = load_tokenizer(canvas=cfg.text_canvas)
    loader = make_loader(cfg, 0, 1, tokenizer)
    initialized = time.monotonic()
    stream = loader.dataset
    checked = Counter()
    errors = []
    with ImageReader() as reader:
        for record in stream.records:
            if images_per_dataset and checked[record.dataset] >= images_per_dataset:
                continue
            checked[record.dataset] += 1
            try:
                check_sample(record, stream.processor, reader)
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                errors.append({"dataset": record.dataset, "source_id": record.source_id,
                               "image": str(record.image), "error": str(error)})
    print(json.dumps({"checked_images": dict(checked), "image_errors": len(errors)}), flush=True)
    loader_rows = 0
    qa_rows = 0
    shapes = {}
    iteration_started = time.monotonic()
    if not errors:
        iterator = iter(loader)
        try:
            for _ in range(batches):
                batch = next(iterator)
                rows = int(batch["input_ids"].shape[0])
                if tuple(batch["pixel_values"].shape) != (rows, 3, cfg.image_size, cfg.image_size):
                    raise ValueError("unexpected image batch shape")
                if tuple(batch["input_ids"].shape) != (rows, cfg.text_canvas):
                    raise ValueError("unexpected text batch shape")
                qa = batch["answer_tok_start"] >= 1
                _, _, regimes = sample_regimes_and_times(cfg, rows, torch.device("cpu"), batch["answer_tok_start"])
                if cfg.qa_rows_force_i2t and not bool((regimes[qa] == I2T).all()):
                    raise ValueError("QA samples are not using the I2T objective")
                loader_rows += rows
                qa_rows += int(qa.sum())
                shapes = {key: list(value.shape) for key, value in batch.items()}
        finally:
            if cfg.num_workers:
                iterator._shutdown_workers()
    return {"state": "failed" if errors else "complete", "checked_at": datetime.now(timezone.utc).isoformat(),
            "config": cfg.to_dict(), "sources": stream.summaries, "checked_images": dict(checked),
            "failed_images": len(errors), "errors": errors[:20],
            "loader": {"workers": cfg.num_workers, "batches": batches if not errors else 0,
                       "rows": loader_rows, "qa_rows": qa_rows, "shapes": shapes,
                       "iteration_seconds": round(time.monotonic() - iteration_started, 3)},
            "initialization_seconds": round(initialized - started, 3),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "scope": "selected samples only; no model training, migration or source writes"}


def main(argv=None, *, default_config="data/vqa/configs/load.yaml", default_batches=16):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=default_config)
    parser.add_argument("--images-per-dataset", type=int, default=32, help="0 checks all selected records")
    parser.add_argument("--batches", type=int, default=default_batches)
    parser.add_argument("--report", type=report_path, help="optional JFS JSON path; default: stdout only")
    args = parser.parse_args(argv)
    if args.images_per_dataset < 0 or args.batches < 1:
        parser.error("images-per-dataset must be >= 0 and batches must be >= 1")
    cfg = TrainConfig.from_yaml(args.config)
    if not cfg.train_datasets:
        parser.error("this check requires file-backed or LMDB train_datasets")
    report = validate_loading(cfg, args.images_per_dataset, args.batches)
    write_report(report, args.report)
    return int(report["state"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
