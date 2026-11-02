"""Dataset-name lookup and deterministic in-memory sampling of original records."""

from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path

from juice.data.adapters import ADAPTERS
from juice.data.lmdb_reader import LMDBImage


@dataclass(frozen=True)
class ImageCaption:
    dataset: str
    source_id: str
    image: Path | LMDBImage
    caption: str
    metadata: dict | None = None


def source_path(root: Path, value: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("dataset paths must be nonempty strings")
    path = Path(os.path.abspath(root / Path(value).expanduser()))
    if not path.is_relative_to(root):
        raise ValueError(f"source path escapes dataset root: {value}")
    return path


def load_catalog(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as source:
        catalog = json.load(source)
    if not isinstance(catalog, dict) or catalog.get("version") != 1:
        raise ValueError("dataset_info must have version=1")
    entries = catalog.get("datasets")
    if not isinstance(entries, dict):
        raise ValueError("dataset_info must contain a datasets object")
    return entries


def sample_dataset(name: str, spec: dict, limit: int, seed: int) -> tuple[list[ImageCaption], dict]:
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
        raise ValueError("dataset sample limit must be an integer >= 0 (0 means all)")
    if not isinstance(spec, dict) or spec.get("adapter") not in ADAPTERS:
        raise ValueError(f"{name}: unknown adapter; choose from {sorted(ADAPTERS)}")
    root_value = spec.get("root")
    if not isinstance(root_value, str) or not Path(root_value).expanduser().is_absolute():
        raise ValueError(f"{name}: root must be an absolute source directory")
    root = Path(os.path.abspath(Path(root_value).expanduser()))
    annotation = source_path(root, spec.get("annotation"))
    image_root = source_path(root, spec.get("image_root", "."))
    adapter = ADAPTERS[spec["adapter"]]
    dataset_seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big") ^ seed
    rng = random.Random(dataset_seed)
    records = []
    seen_images = set()
    stats = {"dataset": name, "annotation": str(annotation), "rows": 0,
             "invalid": 0, "duplicate_paths": 0, "eligible": 0, "selected": 0}
    for row in adapter.iter_rows(annotation):
        stats["rows"] += 1
        pair = adapter.normalize(row)
        if pair is None:
            stats["invalid"] += 1
            continue
        image, caption = pair
        image_path = source_path(image_root, image)
        if image_path in seen_images:
            stats["duplicate_paths"] += 1
            continue
        seen_images.add(image_path)
        stats["eligible"] += 1
        record = ImageCaption(name, str(row.get("id", stats["rows"])), image_path, caption)
        if limit == 0 or len(records) < limit:
            records.append(record)
        else:
            position = rng.randrange(stats["eligible"])
            if position < limit:
                records[position] = record
    if not records or (limit and len(records) < limit):
        raise ValueError(f"{name}: requested {limit or 'all'} samples, only {len(records)} eligible records")
    rng.shuffle(records)
    stats["selected"] = len(records)
    return records, stats


def load_image_captions(cfg, tokenizer=None, preparation=None) -> tuple[list[ImageCaption], list[dict]]:
    if preparation is None:
        entries = load_catalog(cfg.dataset_info_path)
    else:
        entries = preparation.checked(lambda: load_catalog(cfg.dataset_info_path))
        preparation.agree((entries, cfg.train_datasets, cfg.train_dataset_samples))
    limits = cfg.train_dataset_samples or [0] * len(cfg.train_datasets)
    results, groups = {}, {}
    for name, limit in zip(cfg.train_datasets, limits):
        if name not in entries:
            raise ValueError(f"unknown dataset {name!r}; registered datasets: {sorted(entries)}")
        spec = entries[name]
        if isinstance(spec, dict) and spec.get("adapter") in {"lmdb_vqa", "lmdb_caption"}:
            from juice.data.adapters.lmdb_vqa import sample_dataset as sample_lmdb

            if tokenizer is None:
                from juice.representations import load_tokenizer
                tokenizer = load_tokenizer(canvas=cfg.text_canvas)
            results[name] = sample_lmdb(name, spec, limit, tokenizer, cfg, preparation=preparation)
        elif isinstance(spec, dict) and spec.get("adapter") == "cambrian_vqa":
            from juice.data.adapters.cambrian_vqa import checked_source

            group = checked_source(spec)
            groups.setdefault(group, []).append((name, spec, limit))
        else:
            results[name] = sample_dataset(name, spec, limit, cfg.seed)
    if groups:
        from juice.data.adapters.cambrian_vqa import sample_group
        if tokenizer is None:
            from juice.representations import load_tokenizer
            tokenizer = load_tokenizer(canvas=cfg.text_canvas)
        for requests in groups.values():
            results.update(sample_group(requests, tokenizer, cfg))
    records, summaries = [], []
    for name in cfg.train_datasets:
        selected, summary = results[name]
        records.extend(selected)
        summaries.append(summary)
    return records, summaries
