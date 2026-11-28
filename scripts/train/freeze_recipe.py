"""Compile the loader's resolved views and held-out samples offline."""

from contextlib import closing
from dataclasses import asdict
import json
from pathlib import Path
import random

from juice.dataloader.trajectory.catalog import CatalogEpisodes
from juice.dataloader.trajectory.common.publication import MEDIA_FIELDS, RECEIPT
from juice.dataloader.trajectory.loader import validate_training_sources
from juice.dataloader.vqa.streaming import StreamingImageText
from juice.model.representations import load_tokenizer
from juice.training.validation import validation_seed


MEDIA_MOUNT = Path("/horizon-bucket")


def freeze_source(source):
    with closing(CatalogEpisodes(source)) as checked:
        receipt = json.loads((Path(source["publication_root"]) / RECEIPT).read_text())
        return {"config": checked.config, "report": checked.report,
                "media": {key: receipt[key] for key in MEDIA_FIELDS if key in receipt},
                "packs": {row["path"]: row for row in receipt["packs"]},
                "bad_frames_sha256": checked.bad_frames_sha256}


def freeze_trajectory_windows(sources, candidates, rules, cfg):
    rng = random.Random(validation_seed(cfg) + 1)
    names = list(candidates)
    chosen = sorted(rng.sample(
        [(number, position) for number, name in enumerate(names) for position in sorted(candidates[name]["val"])],
        cfg.validation_trajectory_episodes))
    val = {}
    for number, position in chosen:
        name = names[number]
        row, blocks = candidates[name]["val"][position]
        windows = []
        for rule, parts in sorted(blocks.items()):
            index = rng.randrange(sum(len(anchors) for anchors in parts))
            for anchors in parts:
                if index < len(anchors):
                    windows.append([rule, int(anchors[index])])
                    break
                index -= len(anchors)
        val.setdefault(name, []).append({"row": row, "windows": windows})
    normalization = validate_training_sources(
        None, cfg.action_normalization, sources=[source["config"] for source in sources.values()],
        action_padding_mask_mode=cfg.action_padding_mask_mode, state_dim=cfg.state_dim)
    train_smoke = {name: [part["train"]] for name, part in candidates.items()}
    return normalization, val, {"train": train_smoke, "val": val}


def pick_windows(split, selection, blocks, rules, cfg):
    if split == "train":
        for position, rule, anchors in blocks:
            if rules[rule].name == "action_policy" and cfg.vla_tasks["action_policy"] > 0:
                return {"row": selection.rows[position], "windows": [[rule, int(anchors[0])]]}
        raise ValueError(f"{selection.config['name']}: no action policy window for preflight")
    selected = {}
    for position, rule, anchors in blocks:
        if cfg.vla_tasks[rules[rule].name] > 0:
            _, grouped = selected.setdefault(position, (selection.rows[position], {}))
            grouped.setdefault(rule, []).append(anchors)
    return selected


def freeze_image_text(cfg):
    tokenizer = load_tokenizer(canvas=cfg.text_canvas)
    world = cfg.batch_size // (cfg.micro_batch_size * cfg.grad_accum_steps)
    stream = StreamingImageText(cfg, 0, world, tokenizer)
    members, buckets = {}, set()
    for name, group in stream.sources.items():
        members[name] = []
        for directory, spec, images, pairs in group:
            resolved = directory.resolve(strict=True)
            if not directory.is_relative_to(MEDIA_MOUNT):
                raise ValueError(f"{name}: image-text shard is not on the Bucket: {directory}")
            bucket = directory.relative_to(MEDIA_MOUNT).parts[0]
            if not resolved.is_relative_to(MEDIA_MOUNT / bucket):
                raise ValueError(f"{name}: image-text shard escapes its Bucket: {directory}")
            buckets.add(bucket)
            members[name].append((str(directory), spec, images, pairs))
    selection = []
    for record, (directory, index, task) in zip(stream.validation.records, stream.validation.selected, strict=True):
        data = asdict(record)
        data.pop("image")
        selection.append((data, str(record.image.directory), record.image.keys, directory, index, task))
    return {"catalog": stream.catalog, "members": members, "weights": stream.weights, "validation": selection,
            "held_images": sorted(stream.held_images), "held_content": sorted(stream.held_content),
            "isolation": stream.validation.isolation, "buckets": sorted(buckets)}
