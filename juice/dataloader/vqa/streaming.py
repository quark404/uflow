"""Bounded, per-worker streams over immutable VQA and caption LMDB shards."""

from collections import Counter
from bisect import bisect_right
from itertools import accumulate
import json
from pathlib import Path
import random

from torch.utils.data import IterableDataset, get_worker_info

from juice.dataloader.vqa.adapters.lmdb_vqa import episode_records
from juice.dataloader.vqa.catalog import load_catalog
from juice.dataloader.vqa.deduplication import DedupIndex
from juice.dataloader.common.lmdb_reader import ImageReader
from juice.dataloader.common.shard_catalog import collection_members, verify_member
from juice.dataloader.vqa.webdataset import balanced_slot_assignment
from juice.dataloader.mixed import read_vqa_task
from juice.training.objectives.vla import CAPTION_TASKS


def slot_members(members, slot, slots, seed, image_counts=None):
    sizes = [member[2] for member in members] if image_counts is None else image_counts
    order = list(range(len(members)))
    random.Random(seed).shuffle(order)
    if len(members) >= slots:
        groups = balanced_slot_assignment(order, [sizes[index] for index in order], slots)
        return [(members[index], 0, 1) for index in groups[slot]]
    position = slot % len(order)
    index = order[position]
    parts = (slots - 1 - position) // len(order) + 1
    part = slot // len(order)
    if sizes[index] < parts:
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
    from juice.model.representations import load_image

    if task == "vqa_answer":
        return read_vqa_task(record, image_size, reader)
    with reader.read(record.image) as image:
        pixels = load_image(image, image_size)[None]
    target = {"language_plan": record.caption}
    if task != "caption_i2t":
        target["future_vision"] = pixels
    return {"task": task, "source": record.dataset, "sample_id": record.source_id,
            "condition": {"vision": pixels, "instruction": ""},
            "target": target, "action_fields": ()}


def holdout_counts(capacities, total):
    if total > sum(capacities):
        raise ValueError("image-text holdout exceeds eligible capacity after reserving training worker samples")
    counts = [0] * len(capacities)
    remaining = total
    while remaining:
        for index, capacity in enumerate(capacities):
            if counts[index] < capacity:
                counts[index] += 1
                remaining -= 1
                if not remaining:
                    break
    return counts


def select_holdout(name, members, count, tokenizer, cfg, dedup=None):
    if not count:
        return []
    ends = list(accumulate(member[2] for member in members))
    if ends[-1] <= count:
        raise ValueError(f"{name}: not enough images for image-text validation and training")
    seed = cfg.seed if cfg.validation_seed is None else cfg.validation_seed
    rng = random.Random(f"{seed}:{name}")
    candidates = rng.sample(range(ends[-1]), min(ends[-1], max(1000, count * 100)))
    selected, verified = [], set()
    selections = {}
    with ImageReader(max_open=64) as reader:
        for candidate in candidates:
            position = bisect_right(ends, candidate)
            member = members[position]
            directory, spec, _, _ = member
            index = candidate - (ends[position - 1] if position else 0)
            if dedup is not None and str(directory) not in selections:
                selections[str(directory)] = dedup.member(name, str(directory))
            selection = selections.get(str(directory))
            if directory not in verified:
                verify_member(member)
                verified.add(directory)
            records = episode_records(name, spec, directory, reader, index, tokenizer, cfg,
                                      Counter(), allow_mixed_caption=True)
            if selection is not None:
                records = [record for record in records if selection.keep(
                    index, record.metadata["question_index"])]
            if records:
                record = rng.choice(records)
                task = (rng.choices(CAPTION_TASKS, weights=cfg.task_mixture, k=1)[0]
                        if record.metadata.get("sample_kind") == "caption" else "vqa_answer")
                selected.append((record, str(directory), index, task))
                if len(selected) == count:
                    return selected
    raise ValueError(f"{name}: unable to find {count} eligible image-text validation samples")


class StreamingImageText(IterableDataset):
    def __init__(self, cfg, rank, world, tokenizer, resume_key=0, preparation=None, *, verified=None):
        if not 0 <= rank < world or tokenizer is None:
            raise ValueError("streaming image-text requires a valid rank and tokenizer")
        if type(cfg.shuffle_buffer) is not int or cfg.shuffle_buffer < 1:
            raise ValueError("streaming shuffle_buffer must be a positive integer")
        self.cfg, self.rank, self.world, self.tokenizer = cfg, rank, world, tokenizer
        self.seed = cfg.seed + resume_key * 7_368_787
        if verified is not None:
            self._load_frozen(verified.image_text)
            return

        def load():
            catalog = load_catalog(cfg.dataset_info_path)
            entries = {name: catalog[name] for name in cfg.train_datasets}
            if any(spec["adapter"] not in ("lmdb_vqa", "lmdb_caption") for spec in entries.values()):
                raise ValueError("Training sources must be converted to LMDB before injection")
            members = {name: collection_members(spec) for name, spec in entries.items()}
            member_counts = {}
            if cfg.image_text_dedup_index:
                with DedupIndex(cfg.image_text_dedup_index) as dedup:
                    dedup.require_members(members)
                    member_counts = dedup.counts
            identities = [(str(member[0]), child["split"], child["adapter"])
                          for group in members.values() for member in group for child in (member[1],)]
            if len(identities) != len(set(identities)):
                raise ValueError("Image-text recipe repeats a physical source through aliases")
            if cfg.image_text_dedup_index:
                members = {name: [member for member in group if member_counts[name, str(member[0])][2]]
                           for name, group in members.items()}
                members = {name: group for name, group in members.items() if group}
                if not members:
                    raise ValueError("No unique image-text training pairs remain after full deduplication")
            return entries, members, member_counts

        self.catalog, self.sources, member_counts = preparation.checked(load) if preparation is not None else load()
        weights = dict(zip(cfg.train_datasets, cfg.vqa_source_weights or [1.] * len(cfg.train_datasets)))
        self.weights = [weights[name] for name in self.sources]
        self.validation = None
        self.held_images = set()
        self.held_content = set()
        if cfg.validation_every:
            from juice.training.validation import ImageTextValidationDataset

            names = list(self.sources)
            if cfg.image_text_dedup_index:
                reserved = world * max(cfg.num_workers, 1)
                capacities = [max(0, sum(member_counts[name, str(member[0])][1]
                                         for member in self.sources[name]) - reserved) for name in names]
                counts = holdout_counts(capacities, cfg.validation_vqa_samples)
            else:
                counts = [cfg.validation_vqa_samples // len(names) + (index < cfg.validation_vqa_samples % len(names))
                          for index in range(len(names))]
            jobs = list(zip(names, counts))

            def select(job):
                name, count = job
                if cfg.image_text_dedup_index:
                    with DedupIndex(cfg.image_text_dedup_index) as dedup:
                        return select_holdout(name, self.sources[name], count, tokenizer, cfg, dedup)
                return select_holdout(name, self.sources[name], count, tokenizer, cfg)

            selected = ([entry for _, entries in preparation.map(select, jobs) for entry in entries]
                        if preparation is not None else [entry for job in jobs for entry in select(job)])
            self.held_images = {(directory, index) for _, directory, index, _ in selected}
            if cfg.image_text_dedup_index:
                with DedupIndex(cfg.image_text_dedup_index) as dedup:
                    self.held_content = {dedup.member(record.dataset, directory).image_key(index)
                                         for record, directory, index, _ in selected}
            self.validation = ImageTextValidationDataset(selected, cfg.image_size)
            self.validation.isolation = ("decoded_rgb_image_across_selected_sources"
                                         if cfg.image_text_dedup_index else
                                         "physical_image_within_configured_lmdb_directories")
        summary = [{"dataset": name, "physical_shards": len(members),
                    "candidate_images": sum(member[2] for member in members),
                    "candidate_pairs": sum(member[3] for member in members)}
                   for name, members in self.sources.items()]
        if preparation is not None:
            preparation.agree(summary)
        if rank == 0:
            print(json.dumps({"streaming_image_text_sources": summary, "source_weights": self.weights,
                              "sources_without_retained_pairs": [name for name in self.catalog if name not in self.sources],
                              "filtering": "per_sample", "member_validation": "on_first_use"}), flush=True)

    def _load_frozen(self, plan):
        from juice.dataloader.common.lmdb_reader import LMDBImage
        from juice.dataloader.vqa.catalog import ImageCaption
        from juice.training.validation import ImageTextValidationDataset

        for path, expected in plan.get("dedup", {}).items():
            path = Path(path)
            stat = path.stat()
            if path.is_symlink() or [stat.st_size, stat.st_mtime_ns] != expected:
                raise ValueError(f"stale image-text dedup index: {path}")
        self.catalog = plan["catalog"]
        self.sources = {name: [(Path(path), spec, images, pairs) for path, spec, images, pairs in plan["members"][name]]
                        for name in self.cfg.train_datasets}
        self.weights = plan["weights"]
        self.held_images = {(path, index) for path, index in plan["held_images"]}
        self.held_content = set(plan["held_content"])
        selected = [(ImageCaption(**record, image=LMDBImage(Path(path), tuple(keys))), directory, index, task)
                    for record, path, keys, directory, index, task in plan["validation"]]
        self.validation = ImageTextValidationDataset(selected, self.cfg.image_size)
        self.validation.isolation = plan["isolation"]

    def records(self, name, members, slot, slots, reader, rng):
        from contextlib import ExitStack

        with ExitStack() as stack:
            dedup = (stack.enter_context(DedupIndex(self.cfg.image_text_dedup_index))
                     if self.cfg.image_text_dedup_index else None)
            yield from self._records(name, members, slot, slots, reader, rng, dedup)

    def _records(self, name, members, slot, slots, reader, rng, dedup):
        selections, blocked = {}, {}
        if dedup is not None:
            for member in members:
                directory = str(member[0])
                selection = dedup.member(name, directory)
                selections[directory] = selection
                blocked[directory] = (
                    {index for location, index in self.held_images if location == directory}
                    | {index for index, identity in selection.shared_images.items() if identity in self.held_content})
        retained = ([dedup.counts[name, str(member[0])][1] - len(
            blocked[str(member[0])] - selections[str(member[0])].discarded_images) for member in members]
                    if dedup is not None else None)
        selected = slot_members(members, slot, slots, self.seed, retained)
        verified = set()
        while True:
            order = list(selected)
            rng.shuffle(order)
            found = False

            def candidates():
                for member, part, parts in order:
                    directory, spec, images, _ = member
                    selection = selections.get(str(directory))
                    if directory not in verified:
                        verify_member(member)
                        verified.add(directory)
                    source_records = (
                        (index, record) for index in (selection.image_indices(
                            images, part, parts, blocked[str(directory)])
                                                     if selection else range(part, images, parts))
                        for record in episode_records(
                            name, spec, directory, reader, index, self.tokenizer,
                            self.cfg, Counter(), allow_mixed_caption=True))
                    for index, record in source_records:
                        if (str(directory), index) in self.held_images:
                            continue
                        if selection is not None and (
                                not selection.keep(index, record.metadata["question_index"])
                                or selection.image_key(index) in self.held_content):
                            continue
                        yield record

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
        with ImageReader(max_open=None) as reader:
            streams = {name: self.records(name, members, slot, slots, reader, rng)
                       for name, members in self.sources.items()}
            while True:
                name = rng.choices(names, weights=self.weights, k=1)[0]
                record = next(streams[name])
                task = (rng.choices(CAPTION_TASKS, weights=self.cfg.task_mixture, k=1)[0]
                        if record.metadata.get("sample_kind") == "caption" else "vqa_answer")
                yield image_text_task(record, self.cfg.image_size, reader, task)
