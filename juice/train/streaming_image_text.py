"""Bounded, per-worker streams over immutable image-text LMDB shards."""

from collections import Counter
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


CAPTION_TASKS = ("caption_joint", "caption_t2i", "caption_i2t")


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
                if record.metadata.get("sample_kind") == "caption":
                    task = rng.choices(CAPTION_TASKS, weights=self.cfg.task_mixture, k=1)[0]
                    with reader.read(record.image) as image:
                        pixels = torch.from_numpy(np.array(
                            image.convert("RGB").resize((self.cfg.image_size, self.cfg.image_size),
                                                        Image.Resampling.BICUBIC), copy=True)).permute(2, 0, 1)[None]
                    target = {"language_plan": record.caption}
                    if task != "caption_i2t":
                        target["future_vision"] = pixels
                    yield {"task": task, "source": name, "sample_id": record.source_id,
                           "condition": {"vision": pixels, "instruction": ""},
                           "target": target, "action_fields": ()}
                else:
                    yield read_vqa_task(record, self.cfg.image_size, reader)
