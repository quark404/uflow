"""Dataset-name lookup and deterministic in-memory sampling of original records."""

from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path

from juice.dataloader.vqa.adapters import ADAPTERS
from juice.dataloader.common.lmdb_reader import LMDBImage
from juice.dataloader.vqa.datasets import BY_SOURCE, get_source


REPO_DATASET_REGISTRY = Path("data/vqa/datasets.json")
REPO_REGISTRY_REFERENCE = f"repo://{REPO_DATASET_REGISTRY.as_posix()}"
REPO_ROOT = Path(__file__).resolve().parents[3]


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


def extension_registry(catalog_path, reference):
    catalog_path = Path(catalog_path)
    if reference == REPO_REGISTRY_REFERENCE or (
            reference == f"../{REPO_DATASET_REGISTRY}"
            and catalog_path.name == "vqa.json" and catalog_path.parent.name == "recipe"
            and (catalog_path.parent.parent / "recipe.lock.yaml").is_file()):
        return REPO_ROOT / REPO_DATASET_REGISTRY
    return catalog_path.parent / reference


def repo_registry_input(catalog_path, catalog):
    extension = catalog.get("extensions")
    registry = REPO_ROOT / REPO_DATASET_REGISTRY
    if extension is not None and extension_registry(catalog_path, extension["registry"]).resolve() == registry:
        return registry
    return None


def load_catalog(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as source:
        catalog = json.load(source)
    if not isinstance(catalog, dict) or catalog.get("version") not in {1, 2}:
        raise ValueError("dataset_info must have version=1 or version=2")
    entries = catalog.get("datasets")
    if not isinstance(entries, dict):
        raise ValueError("dataset_info must contain a datasets object")
    for dataset, entry in entries.items():
        if not isinstance(entry, dict):
            raise ValueError(f"{dataset}: dataset entry must be an object")
    if catalog["version"] == 1:
        result = {
            name: BY_SOURCE[entry["source"]].reader_spec(entry) if entry.get("source") in BY_SOURCE else entry
            for name, entry in entries.items()
        }
        extension = catalog.get("extensions")
        if extension is not None:
            registry = extension_registry(path, extension["registry"])
            for dataset in extension["datasets"]:
                selected = resolve_dataset_sources(registry, dataset)
                for name, spec in selected.items():
                    if spec.get("split") != "train" or spec.get("usage") in {"review_only", "evaluation_only"}:
                        continue
                    if name in result:
                        raise ValueError("Training extension repeats an already selected source")
                    spec = dict(spec, usage="train", training_approved=True)
                    if spec["adapter"] == "lmdb_caption":
                        spec["caption_overflow"] = "truncate"
                    if "collection" not in spec:
                        marker = Path(spec["root"]) / spec["split"] / "COMPLETED.json"
                        if spec["adapter"].startswith("lmdb_"):
                            details = json.loads(marker.read_text())
                            spec["image_key_layout"] = details.get("image_key_layout", "uuid_v1")
                    result[name] = spec
                if not selected:
                    raise ValueError(f"{dataset}: extension has no registered readable sources")
        return result
    result = {}
    for dataset, entry in entries.items():
        if "reader" not in entry:
            if "partitions" in entry:
                raise ValueError(f"{dataset}: readable partitions need a reader")
            continue
        reader, locations, partitions = entry["reader"], entry.get("locations"), entry.get("partitions")
        if (not isinstance(reader, dict) or not isinstance(locations, dict) or not locations
                or not isinstance(partitions, dict) or not partitions or "root" in reader):
            raise ValueError(f"{dataset}: reader, locations and partitions are required")
        profile = get_source(dataset)
        for partition, details in partitions.items():
            if not isinstance(details, dict):
                raise ValueError(f"{dataset}/{partition}: invalid named partition")
            names, override = details.get("names"), details.get("reader", {})
            if (not isinstance(names, dict) or not names or not isinstance(override, dict)
                    or "root" in override):
                raise ValueError(f"{dataset}/{partition}: invalid named partition")
            for location, name in names.items():
                root_value = locations.get(location)
                if (not isinstance(name, str) or not name or name in result
                        or not isinstance(root_value, str) or not Path(root_value).expanduser().is_absolute()):
                    raise ValueError(f"{dataset}/{partition}: duplicate name or invalid location")
                root = Path(root_value).expanduser()
                directory = source_path(root, details.get("path", "."))
                result[name] = {**profile.reader_spec({**reader, **override}), "root": str(directory)}
    return result


def load_inventory(path: str | Path) -> dict:
    """Resolve processing metadata without making it a training dependency."""
    path = Path(path)
    with path.open(encoding="utf-8") as source:
        inventory = json.load(source)
    if not isinstance(inventory, dict):
        raise ValueError("processing inventory must be an object")
    if inventory.get("version") != 2:
        return inventory
    root = path.parent.resolve()
    location = source_path(root, inventory["processing_info"]).resolve(strict=True)
    if not location.is_relative_to(root):
        raise ValueError("processing_info escapes the registry directory")
    with location.open(encoding="utf-8") as source:
        result = json.load(source)
    if not isinstance(result, dict) or result.get("version") != 1:
        raise ValueError("processing_info must be an object with version=1")
    return result


def resolve_dataset_sources(path, dataset, *, location="bucket", media_group="images_01"):
    """Explicitly select one registered dataset without changing training approval."""
    if media_group not in {"images_01", "images_02", "video"}:
        raise ValueError("media_group must be images_01, images_02 or video")
    registry = json.loads(Path(path).read_text())
    if registry.get("version") != 2:
        raise ValueError("Dataset-name selection requires the version=2 registry")
    entry = registry["datasets"][dataset]
    profile = get_source(dataset)
    root = Path(entry["locations"][location])
    if not root.is_absolute():
        raise ValueError(f"{dataset}: registered location must be absolute")
    if "reader" in entry:
        catalog = load_catalog(path)
        names = [
            details["names"][location] for partition, details in entry["partitions"].items()
            if location in details["names"]
            and (not set(partition.split("/")) & {"images_01", "images_02", "video"}
                 or media_group in partition.split("/"))
        ]
        return {name: catalog[name] for name in names}
    if "train_catalogs" in entry:
        catalog = load_catalog(entry["train_catalogs"][location])
        if any(spec.get("source") != profile.source for spec in catalog.values()):
            raise ValueError(f"{dataset}: published catalog contains another dataset")
        return {name: {**spec, "media_group": media_group} for name, spec in catalog.items()
                if spec.get("adapter", "").startswith("lmdb_")
                and (spec.get("media_group", "images_01") == media_group)}
    collection = root / "collection.json"
    value = json.loads(collection.read_text())
    if value.get("format") != "canonical_image_text_lmdb_v1":
        raise ValueError(f"{dataset}: unsupported collection format")
    groups = {}
    for member in value["families"][profile.source]["members"]:
        child = member["spec"]
        if media_group not in Path(child["root"]).parts:
            continue
        if child["source"] != profile.source:
            raise ValueError(f"{dataset}: collection contains another dataset")
        key = member["kind"], child["split"]
        usage = child.get("usage", "not_selected")
        if key in groups and groups[key]["usage"] != usage:
            raise ValueError(f"{dataset}: mixed approval within a collection partition")
        groups[key] = profile.reader_spec({
            "adapter": child["adapter"], "source": profile.source, "format": child["format"],
            "root": str(root), "collection": "collection.json", "split": child["split"],
            "media_group": media_group,
            "image_policy": {"images_01": "single", "images_02": "reference_grid", "video": "chronological_grid"}[media_group],
            "usage": usage,
        })
    return {f"{location}_{dataset}_{kind}_{media_group}_{split}": spec
            for (kind, split), spec in groups.items()}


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
        if spec.get("adapter") in {"lmdb_vqa", "lmdb_caption"}:
            from juice.dataloader.vqa.adapters.lmdb_vqa import sample_dataset as sample_lmdb

            if tokenizer is None:
                from juice.model.representations import load_tokenizer
                tokenizer = load_tokenizer(canvas=cfg.text_canvas)
            results[name] = sample_lmdb(name, spec, limit, tokenizer, cfg, preparation=preparation)
        elif spec.get("adapter") == "cambrian_vqa":
            from juice.dataloader.vqa.adapters.cambrian_vqa import checked_source

            group = checked_source(spec)
            groups.setdefault(group, []).append((name, spec, limit))
        else:
            results[name] = sample_dataset(name, spec, limit, cfg.seed)
    if groups:
        from juice.dataloader.vqa.adapters.cambrian_vqa import sample_group
        if tokenizer is None:
            from juice.model.representations import load_tokenizer
            tokenizer = load_tokenizer(canvas=cfg.text_canvas)
        for requests in groups.values():
            results.update(sample_group(requests, tokenizer, cfg))
    records, summaries = [], []
    for name in cfg.train_datasets:
        selected, summary = results[name]
        records.extend(selected)
        summaries.append(summary)
    return records, summaries
