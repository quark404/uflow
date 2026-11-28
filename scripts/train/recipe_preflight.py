"""Use the production mixed loader to exercise every input and validate real batches."""

from bisect import bisect_left
from dataclasses import fields, is_dataclass, replace
import json
from pathlib import Path
import random

import torch

from juice.dataloader.common.lmdb_reader import ImageReader
from juice.dataloader.common.preparation import DataPreparation
from juice.dataloader.mixed import make_mixed_loader, validate_mixed_batch
from juice.dataloader.trajectory.loader import validate_weighted_slots
from juice.dataloader.vqa.streaming import image_text_task
from juice.model.representations import load_tokenizer


def require_finite(value):
    if isinstance(value, torch.Tensor):
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f"nonfinite tensor in preflight: {tuple(value.shape)}")
    elif isinstance(value, dict):
        for item in value.values():
            require_finite(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            require_finite(item)
    elif is_dataclass(value):
        for field in fields(value):
            require_finite(getattr(value, field.name))


def check_trajectory(loader, cfg, slots):
    stream = loader.dataset
    dataset = stream.dataset
    validate_weighted_slots(dataset.ends, stream._window_rates, slots)
    start, names, items = 0, set(), []
    for episodes, stop in zip(dataset.episodes.datasets, dataset.episodes.ends, strict=True):
        name = episodes.config["name"]
        first = bisect_left(dataset.blocks, start, key=lambda block: block[0])
        last = bisect_left(dataset.blocks, stop, lo=first, key=lambda block: block[0])
        for position in range(first, last):
            if dataset.rules[dataset.blocks[position][1]].name != "action_policy":
                continue
            item = dataset[dataset.ends[position - 1] if position else 0]
            if item["source"] != name:
                raise ValueError(f"{name}: misrouted sample from {item['source']}")
            item["normalization"] = dataset.sources[name].get("normalization")
            items.append(item)
            names.add(name)
            break
        else:
            raise ValueError(f"{name}: no eligible action policy window")
        if len(items) == cfg.micro_batch_size:
            require_finite(loader.collate_fn(items))
            items.clear()
        start = stop
    if items:
        require_finite(loader.collate_fn(items))
    if names != cfg.trajectory_source_weights.keys():
        raise ValueError("trajectory source coverage disagrees with locked recipe")
    return len(names)


def check_image_text(loader, cfg, slots, buckets):
    stream = loader.dataset
    if set(stream.sources) != set(cfg.train_datasets):
        raise ValueError("image-text source coverage disagrees with locked recipe")
    rng, items = random.Random(cfg.seed), []
    with ImageReader(max_open=8) as reader:
        for name, members in stream.sources.items():
            for directory, _, _, _ in members:
                path = Path(directory).resolve(strict=True)
                if not any(path.is_relative_to(f"/horizon-bucket/{bucket}") for bucket in buckets):
                    raise ValueError(f"{name}: image-text shard is outside the profile mounts: {path}")
            records = stream.records(name, members, 0, slots, reader, rng)
            try:
                record = next(records)
                task = "caption_joint" if record.metadata.get("sample_kind") == "caption" else "vqa_answer"
                item = image_text_task(record, cfg.image_size, reader, task)
                if item["source"] != name:
                    raise ValueError(f"{name}: misrouted sample from {item['source']}")
                items.append(item)
            finally:
                records.close()
            if len(items) == cfg.micro_batch_size:
                require_finite(loader.collate_fn(items))
                items.clear()
    if items:
        require_finite(loader.collate_fn(items))
    return len(stream.sources)


def real_batches(cfg, world, buckets):
    slots = world * max(cfg.num_workers, 1)
    cfg = replace(cfg, num_workers=0)
    tokenizer = load_tokenizer(canvas=cfg.text_canvas)
    loader = make_mixed_loader(cfg, 0, world, tokenizer,
                               preparation=DataPreparation(io_threads=min(cfg.data_preparation_threads, 4)))
    try:
        trajectory = check_trajectory(loader.loaders["trajectory"], cfg, slots)
        print(json.dumps({"event": "finite_source_samples", "domain": "trajectory", "sources": trajectory}), flush=True)
        image_text = check_image_text(loader.loaders["vqa"], cfg, slots, buckets)
        print(json.dumps({"event": "finite_source_samples", "domain": "image_text", "sources": image_text}), flush=True)
        validation = loader.validation.datasets["trajectory"]
        for identity in validation.identities:
            reference = validation.dataset.episodes.descriptor(identity["episode_number"])[0]
            if reference.split != "val":
                raise ValueError("validation window is not from published val")
        require_finite(validation[0])
        verdict = {"trajectory_sources": trajectory, "image_text_sources": image_text,
                   "published_validation_episodes": len(validation.identities), "batches": []}
        batches = iter(loader)
        try:
            for domain in cfg.mixed_domain_cycle:
                batch = next(batches)
                validate_mixed_batch(batch, allow_caption=True)
                require_finite(batch)
                if batch["domain"] != domain or len(batch["items"]) != cfg.micro_batch_size:
                    raise ValueError("unexpected mixed-loader batch")
                verdict["batches"].append({"domain": domain, "size": len(batch["items"])})
        finally:
            batches.close()
        return verdict
    finally:
        loader.close()
        loader.validation.close()
        loader.loaders["trajectory"].dataset.dataset.close()
