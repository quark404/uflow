"""Bounded, per-worker streams over immutable image-text LMDB shards."""

from collections import Counter
from bisect import bisect_right
from itertools import accumulate
import json
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import IterableDataset, get_worker_info

from juice.data.adapters.lmdb_vqa import episode_records
from juice.data.catalog import load_catalog
from juice.data.lmdb_reader import ImageReader
from juice.data.shard_catalog import collection_members, verify_member
from juice.train.data import balanced_slot_assignment
from juice.train.mixed_data import read_vqa_task
from juice.train.vla import CAPTION_TASKS


def slot_members(members, slot, slots, seed):
    order = list(range(len(members)))
    random.Random(seed).shuffle(order)
    if len(members) >= slots:
        groups = balanced_slot_assignment(order, [members[index][2] for index in order], slots)
        return [(members[index], 0, 1) for index in groups[slot]]
    position = slot % len(order)
    index = order[position]
    parts = (slots - 1 - position) // len(order) + 1
    part = slot // len(order)
    if members[index][2] < parts:
        raise ValueError("fewer image episodes than assigned rank/worker slots")
    return [(members[index], part, parts)]


def shuffled_records(records, capacity, rng):
    buffer = []
    for record in records:
        if len(buffer) < capacity:
            buffer.append(record)
            continue
        position = rng.randrange(len(buffer) + 1)
        if position == len(buffer):
            yield record
        else:
            yield buffer[position]
            buffer[position] = record
    rng.shuffle(buffer)
    yield from buffer


def image_text_task(record, image_size, reader, task):
    if task == "vqa_answer":
        return read_vqa_task(record, image_size, reader)
    with reader.read(record.image) as image:
        pixels = torch.from_numpy(np.array(
            image.convert("RGB").resize((image_size, image_size), Image.Resampling.BICUBIC),
            copy=True)).permute(2, 0, 1)[None]
    target = {"language_plan": record.caption}
    if task != "caption_i2t":
        target["future_vision"] = pixels
    return {"task": task, "source": record.dataset, "sample_id": record.source_id,
            "condition": {"vision": pixels, "instruction": ""},
            "target": target, "action_fields": ()}


def select_holdout(name, members, count, tokenizer, cfg):
    if not count:
        return []
    ends = list(accumulate(member[2] for member in members))
    if ends[-1] <= count:
        raise ValueError(f"{name}: not enough images for image-text validation and training")
    seed = cfg.seed if cfg.validation_seed is None else cfg.validation_seed
    rng = random.Random(f"{seed}:{name}")
    candidates = rng.sample(range(ends[-1]), min(ends[-1], max(1000, count * 100)))
    selected, verified = [], set()
    with ImageReader(max_open=64) as reader:
        for candidate in candidates:
            position = bisect_right(ends, candidate)
            member = members[position]
            directory, spec, _, _, _ = member
            index = candidate - (ends[position - 1] if position else 0)
            if directory not in verified:
                verify_member(member)
                verified.add(directory)
            records = episode_records(name, spec, directory, reader, index, tokenizer, cfg,
                                      Counter(), allow_mixed_caption=True)
            if records:
                record = rng.choice(records)
                task = (rng.choices(CAPTION_TASKS, weights=cfg.task_mixture, k=1)[0]
                        if record.metadata.get("sample_kind") == "caption" else "vqa_answer")
                selected.append((record, str(directory), index, task))
                if len(selected) == count:
                    return selected
    raise ValueError(f"{name}: unable to find {count} eligible image-text validation samples")


class StreamingImageText(IterableDataset):
    def __init__(self, cfg, rank, world, tokenizer, resume_key=0, preparation=None):
        if not 0 <= rank < world or tokenizer is None:
            raise ValueError("streaming image-text requires a valid rank and tokenizer")
        if type(cfg.shuffle_buffer) is not int or cfg.shuffle_buffer < 1:
            raise ValueError("streaming shuffle_buffer must be a positive integer")
        self.cfg, self.rank, self.world, self.tokenizer = cfg, rank, world, tokenizer
        self.seed = cfg.seed + resume_key * 7_368_787

        def load():
            catalog = load_catalog(cfg.dataset_info_path)
            result = {}
            for name in cfg.train_datasets:
                if name not in catalog:
                    raise ValueError(f"unknown dataset {name!r}")
                result[name] = collection_members(catalog[name])
            return result

        self.sources = preparation.checked(load) if preparation is not None else load()
        self.weights = cfg.vqa_source_weights or [1.] * len(self.sources)
        self.validation = None
        self.held_images = set()
        if cfg.validation_every:
            from juice.train.validation import ImageTextValidationDataset

            names = list(self.sources)
            counts = [cfg.validation_vqa_samples // len(names) + (index < cfg.validation_vqa_samples % len(names))
                      for index in range(len(names))]
            jobs = list(zip(names, counts))

            def select(job):
                name, count = job
                return select_holdout(name, self.sources[name], count, tokenizer, cfg)

            selected = ([entry for _, entries in preparation.map(select, jobs) for entry in entries]
                        if preparation is not None else [entry for job in jobs for entry in select(job)])
            self.held_images = {(directory, index) for _, directory, index, _ in selected}
            self.validation = ImageTextValidationDataset(selected, cfg.image_size)
        summary = [{"dataset": name, "physical_shards": len(members),
                    "candidate_images": sum(member[2] for member in members),
                    "candidate_pairs": sum(member[3] for member in members)}
                   for name, members in self.sources.items()]
        if preparation is not None:
            preparation.agree(summary)
        if rank == 0:
            print(json.dumps({"streaming_image_text_sources": summary, "source_weights": self.weights,
                              "filtering": "per_sample", "member_validation": "on_first_use"}), flush=True)

    def records(self, name, members, slot, slots, reader, rng):
        selected = slot_members(members, slot, slots, self.seed)
        verified = set()
        while True:
            order = list(selected)
            rng.shuffle(order)
            found = False

            def candidates():
                for member, part, parts in order:
                    directory, spec, images, _, _ = member
                    if directory not in verified:
                        verify_member(member)
                        verified.add(directory)
                    for index in range(part, images, parts):
                        if (str(directory), index) in self.held_images:
                            continue
                        stats = Counter()
                        yield from episode_records(name, spec, directory, reader, index, self.tokenizer,
                                                   self.cfg, stats, allow_mixed_caption=True)

            for record in shuffled_records(candidates(), self.cfg.shuffle_buffer, rng):
                found = True
                yield record
            if not found:
                raise ValueError(f"{name}: no eligible samples in worker slot {slot}")

    def __iter__(self):
        info = get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        slot, slots = self.rank * workers + worker, self.world * workers
        rng = random.Random(self.seed + 104729 * (slot + 1))
        names = list(self.sources)
        with ImageReader(max_open=64) as reader:
            streams = {name: self.records(name, members, slot, slots, reader, rng)
                       for name, members in self.sources.items()}
            while True:
                name = rng.choices(names, weights=self.weights, k=1)[0]
                record = next(streams[name])
                task = (rng.choices(CAPTION_TASKS, weights=self.cfg.task_mixture, k=1)[0]
                        if record.metadata.get("sample_kind") == "caption" else "vqa_answer")
                yield image_text_task(record, self.cfg.image_size, reader, task)
