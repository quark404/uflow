"""Exercise real training batches from the compiled sampler without an inventory scan."""

from dataclasses import fields, is_dataclass, replace
from itertools import islice
import random

import torch

from juice.dataloader.common.lmdb_reader import ImageReader
from juice.dataloader.mixed import make_mixed_loader, validate_mixed_batch
from juice.dataloader.vqa.streaming import image_text_task
from juice.model.representations import load_tokenizer
from juice.training.objectives.pre_vl import finish_trajectory_batch, prepare_batch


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


def check_batch(batch, domain, cfg, tokenizer):
    validate_mixed_batch(batch, allow_caption=True)
    require_finite(batch)
    prepared = (finish_trajectory_batch(batch["prepared"], cfg) if "prepared" in batch else
                prepare_batch(batch["items"], cfg, tokenizer, tokens=batch.get("tokens")))
    require_finite(prepared)
    if batch["domain"] != domain or len(batch["items"]) != cfg.micro_batch_size:
        raise ValueError("unexpected mixed-loader batch")


def image_text_probes(loader, cfg, tokenizer, observed):
    stream = loader.dataset
    representatives = {}
    for name in stream.sources:
        representatives.setdefault(stream.catalog[name]["adapter"], name)
    for adapter, name in representatives.items():
        if adapter in observed:
            continue
        task = "caption_joint" if adapter == "lmdb_caption" else "vqa_answer"
        with ImageReader() as reader:
            records = stream.records(name, stream.sources[name], 0, 1, reader, random.Random(cfg.seed))
            items = [image_text_task(record, cfg.image_size, reader, task)
                     for record in islice(records, cfg.micro_batch_size)]
            payload = loader.collate_fn(items)
            batch = {"domain": "vqa", **payload} if isinstance(payload, dict) else {"domain": "vqa", "items": payload}
            check_batch(batch, "vqa", cfg, tokenizer)
            observed.add(adapter)
    return sorted(observed)


def trajectory_layout_probes(dataset, layouts, observed, cfg, tokenizer):
    seen = {layouts[name] for name in observed}
    for block, (episode, _, _) in enumerate(dataset.blocks):
        source, _ = dataset.episodes.locate(episode)
        layout = layouts[source.config["name"]]
        if layout not in seen:
            item = dataset[dataset.ends[block - 1] if block else 0]
            require_finite(prepare_batch([item], cfg, tokenizer))
            seen.add(layout)
    return sorted(seen)


def real_batches(cfg, world, verified):
    cfg = replace(cfg, num_workers=0, trajectory_io_threads=0, shuffle_buffer=1,
                  source_camera_layouts=verified.camera_layouts)
    tokenizer = load_tokenizer(canvas=cfg.text_canvas)
    loader = make_mixed_loader(cfg, 0, 1, tokenizer, verified=verified, smoke=True)
    try:
        validation = loader.validation.datasets["trajectory"]
        require_finite(validation[0])
        require_finite(loader.validation.datasets["vqa"][0])
        loader.validation.close()
        verdict = {"trajectory_sources": len(verified.sources), "image_text_sources": len(verified.image_text["members"]),
                   "published_validation_episodes": len(validation.identities), "batches": [],
                   "planned_world": world}
        batches = iter(loader)
        try:
            checked, observed, trajectories = set(), set(), set()
            for domain in cfg.mixed_domain_cycle:
                batch = next(batches)
                if domain not in checked:
                    check_batch(batch, domain, cfg, tokenizer)
                    verdict["batches"].append({"domain": domain, "size": len(batch["items"]),
                                               "sources": sorted({item["source"] for item in batch["items"]})})
                    if domain == "vqa":
                        observed.update("lmdb_vqa" if item["task"] == "vqa_answer" else "lmdb_caption"
                                        for item in batch["items"])
                    else:
                        trajectories.update(item["source"] for item in batch["items"])
                    checked.add(domain)
                if checked == set(cfg.mixed_domain_cycle):
                    break
        finally:
            batches.close()
        verdict["image_text_adapters_sampled"] = image_text_probes(loader.loaders["vqa"], cfg, tokenizer, observed)
        verdict["trajectory_layouts_sampled"] = trajectory_layout_probes(
            loader.loaders["trajectory"].dataset.dataset, verified.camera_layouts, trajectories, cfg, tokenizer)
        return verdict
    finally:
        loader.close()
        loader.validation.close()
        loader.loaders["trajectory"].dataset.dataset.close()
