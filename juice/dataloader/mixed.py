"""Synchronized homogeneous microbatches for raw VQA and trajectory training."""

from array import array
import json
import random

import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from juice.dataloader.vqa.catalog import ImageCaption, load_catalog, load_image_captions
from juice.dataloader.common.lmdb_reader import ImageReader, LMDBImage
from juice.dataloader.common.profiling import attach_data_timings, data_phase, sample_timings
from juice.dataloader.trajectory.loader import collate_tasks, make_trajectory_loader, validate_training_sources


def validate_vqa_sources(cfg):
    entries = load_catalog(cfg.dataset_info_path)
    for name in cfg.train_datasets:
        source = entries.get(name, {})
        if (source.get("adapter") != "lmdb_vqa" or source.get("split") != "train"
                or source.get("image_policy", "single") != "single"):
            raise ValueError(f"{name}: mixed VQA requires single-image train LMDB QA, not video/caption/validation")


def read_vqa_task(record, image_size, reader):
    from juice.model.representations import load_image

    with reader.read(record.image) as image:
        with data_phase("image_resize"):
            pixels = load_image(image, image_size)
    return {"task": "vqa_answer", "source": record.dataset, "sample_id": record.source_id,
            "condition": {"vision": pixels[None],
                          "instruction": record.metadata["model_question"]},
            "target": {"language_plan": record.metadata["answer"]}, "action_fields": ()}


class CompactVQARecords:
    """Keep only training fields in packed columns; validation keeps the original records."""

    def __init__(self, records):
        self._text = bytearray()
        self._text_offsets = array("Q", [0])
        self._image_text = bytearray()
        self._image_offsets = array("Q", [0])
        self._record_images = array("I")
        self._record_sources = array("I")
        self._image_directories = array("I")
        self._directories, self._sources = [], []
        images, directories, sources = {}, {}, {}
        for record in records:
            image = record.image
            if not isinstance(image, LMDBImage) or len(image.keys) != 1:
                raise ValueError(f"{record.dataset}/{record.source_id}: compact VQA needs one LMDB image key")
            if image not in images:
                if image.directory not in directories:
                    directories[image.directory] = len(self._directories)
                    self._directories.append(image.directory)
                images[image] = len(self._image_directories)
                self._image_directories.append(directories[image.directory])
                self._image_text.extend(image.keys[0].encode("utf-8", errors="surrogatepass"))
                self._image_offsets.append(len(self._image_text))
            if record.dataset not in sources:
                sources[record.dataset] = len(self._sources)
                self._sources.append(record.dataset)
            self._record_images.append(images[image])
            self._record_sources.append(sources[record.dataset])
            for value in (record.source_id, record.metadata["model_question"], record.metadata["answer"]):
                self._text.extend(value.encode("utf-8", errors="surrogatepass"))
                self._text_offsets.append(len(self._text))

    def __len__(self):
        return len(self._record_images)

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        text_index = 3 * index
        values = [self._text[self._text_offsets[position]:self._text_offsets[position + 1]].decode(
                  "utf-8", errors="surrogatepass") for position in range(text_index, text_index + 3)]
        image_index = self._record_images[index]
        key = self._image_text[self._image_offsets[image_index]:self._image_offsets[image_index + 1]].decode(
            "utf-8", errors="surrogatepass")
        image = LMDBImage(self._directories[self._image_directories[image_index]], (key,))
        return ImageCaption(self._sources[self._record_sources[index]], values[0], image, "",
                            {"model_question": values[1], "answer": values[2]})


class VQAStream(IterableDataset):
    def __init__(self, cfg, rank, world, tokenizer, resume_key=0, preparation=None):
        if not 0 <= rank < world:
            raise ValueError("invalid mixed VQA distributed rank")
        if tokenizer is None:
            raise ValueError("mixed VQA requires the training tokenizer")
        if preparation is None:
            validate_vqa_sources(cfg)
        else:
            preparation.checked(lambda: validate_vqa_sources(cfg))
        self.cfg, self.rank, self.world = cfg, rank, world
        self.seed = cfg.seed + resume_key * 7_368_787
        self.records, summaries = load_image_captions(cfg, tokenizer, preparation=preparation)
        self.validation = None
        if cfg.validation_every:
            from juice.training.validation import split_vqa_holdout

            def split():
                self.records, self.validation = split_vqa_holdout(self.records, cfg)

            preparation.checked(split) if preparation is not None else split()
        self.groups = {name: [] for name in cfg.train_datasets}
        for index, record in enumerate(self.records):
            metadata = record.metadata or {}
            if (not metadata.get("question") or not metadata.get("answer")
                    or metadata.get("frame_indices") is not None
                    or len(metadata.get("image_keys", [])) != 1):
                raise ValueError(f"{record.dataset}/{record.source_id}: requires a single-image question/answer pair")
            self.groups[record.dataset].append(index)
        slots = world * max(cfg.num_workers, 1)
        for name, indices in self.groups.items():
            if len(indices) < slots:
                raise ValueError(f"{name}: fewer QA records than rank/worker slots; reduce workers or sample limits")
            random.Random(self.seed).shuffle(indices)
        if cfg.vqa_compact_index:
            def compact():
                if preparation is None or preparation.rank < world:
                    self.records = CompactVQARecords(self.records)

            preparation.checked(compact) if preparation is not None else compact()
        self.weights = cfg.vqa_source_weights or [1.] * len(self.groups)
        if rank == 0:
            print(json.dumps({"mixed_vqa_sources": summaries, "source_weights": self.weights}), flush=True)

    def indices_for_slot(self, worker, workers):
        slot = self.rank * workers + worker
        return {name: indices[slot::self.world * workers] for name, indices in self.groups.items()}

    def __iter__(self):
        info = get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        groups = self.indices_for_slot(worker, workers)
        rng = random.Random(self.seed + 104729 * (self.rank * workers + worker + 1))
        names = list(groups)
        with ImageReader() as reader:
            sample_number = 0
            while True:
                enabled = self.cfg.data_profile_every > 0 and sample_number % self.cfg.data_profile_every == 0
                with sample_timings(enabled or self.cfg.profile_image_io, image_io=self.cfg.profile_image_io) as timings:
                    with data_phase("sample_select"):
                        name = rng.choices(names, weights=self.weights, k=1)[0]
                        record = self.records[rng.choice(groups[name])]
                    item = read_vqa_task(record, self.cfg.image_size, reader)
                attach_data_timings(item, timings, sampled=enabled, image_io=self.cfg.profile_image_io,
                                    worker=worker, sample_number=sample_number)
                sample_number += 1
                yield item


class MixedLoader:
    def __init__(self, loaders, cycle, start_micro_step=0):
        if set(loaders) not in ({"vqa", "trajectory"}, {"trajectory"}, {"vqa"}) or set(cycle) != set(loaders) or start_micro_step < 0:
            raise ValueError("loader domains must match the cycle and have a nonnegative resume position")
        self.loaders, self.cycle, self.start_micro_step = loaders, tuple(cycle), start_micro_step

    def __iter__(self):
        return MixedIterator(self.loaders, self.cycle, self.start_micro_step)

    def close(self):
        for loader in self.loaders.values():
            iterator = getattr(loader, "_iterator", None)
            if iterator is not None:
                iterator._shutdown_workers()
                loader._iterator = None


class MixedIterator:
    def __init__(self, loaders, cycle, position):
        self.iterators, self.cycle, self.position = {}, cycle, position
        try:
            for domain in dict.fromkeys(cycle[position % len(cycle):] + cycle[:position % len(cycle)]):
                self.iterators[domain] = iter(loaders[domain])
        except BaseException:
            self.close()
            raise

    def __iter__(self):
        return self

    def __next__(self):
        if not self.iterators:
            raise StopIteration
        domain = self.cycle[self.position % len(self.cycle)]
        try:
            payload = next(self.iterators[domain])
            batch = {"domain": domain, **payload} if isinstance(payload, dict) else {"domain": domain, "items": payload}
        except BaseException:
            self.close()
            raise
        self.position += 1
        return batch

    def close(self):
        iterators, self.iterators = self.iterators, {}
        try:
            for iterator in iterators.values():
                close = getattr(iterator, "close", None)
                if close is not None:
                    close()
        finally:
            iterators.clear()


def make_mixed_loader(cfg, rank, world, tokenizer, resume_key=0, preparation=None, *, verified=None, smoke=False):
    if not cfg.image_text_only_training and verified is None:
        if preparation is None:
            validate_training_sources(cfg.trajectory_config, cfg.action_normalization)
        else:
            preparation.checked(lambda: validate_training_sources(cfg.trajectory_config, cfg.action_normalization))
    stream = None
    loaders = {}
    if not cfg.trajectory_only_training:
        if cfg.mixed_streaming_image_text:
            from juice.dataloader.vqa.streaming import StreamingImageText

            stream = StreamingImageText(cfg, rank, world, tokenizer, resume_key, preparation=preparation,
                                        verified=verified)
        else:
            stream = VQAStream(cfg, rank, world, tokenizer, resume_key, preparation=preparation)
        from juice.training.objectives.pre_vl import ImageTextCollator

        loaders["vqa"] = DataLoader(stream, batch_size=cfg.micro_batch_size, num_workers=cfg.num_workers,
                                    collate_fn=ImageTextCollator(cfg, tokenizer) if cfg.mixed_worker_tokenize else collate_tasks,
                                    drop_last=True,
                                    prefetch_factor=cfg.prefetch if cfg.num_workers else None)
    trajectory = None
    if not cfg.image_text_only_training:
        trajectory = make_trajectory_loader(cfg, rank, world, resume_key, tokenizer=tokenizer, preparation=preparation,
                                            **({"verified": verified, "smoke": smoke} if verified is not None else {}))
        loaders["trajectory"] = trajectory
    loader = MixedLoader(loaders, cfg.mixed_domain_cycle, resume_key * cfg.grad_accum_steps)
    loader.validation = None
    if cfg.validation_every:
        from juice.training.validation import HeldOutValidation

        loader.validation = HeldOutValidation(stream.validation if stream is not None else None,
                                              trajectory.dataset.validation if trajectory is not None else None,
                                              cfg, rank, world)
        if preparation is not None:
            preparation.agree(loader.validation.fingerprint)
        if rank == 0:
            print(json.dumps({"event": "validation_split", **loader.validation.summary}), flush=True)
    return loader


def validate_mixed_batch(batch, allow_caption=False):
    domain, items = batch["domain"], batch["items"]
    if domain not in ("vqa", "trajectory") or not items or any((item["task"] == "vqa_answer" or (
            allow_caption and item["task"] in ("caption_joint", "caption_t2i", "caption_i2t")))
           != (domain == "vqa") for item in items):
        raise ValueError("mixed microbatches must be nonempty and domain-homogeneous")


class WindowNormalizations:
    """Own the in-flight FP32 sum and resolve it only for a loss that uses it."""

    def __init__(self, totals, work, positions, scale):
        self.totals, self.work, self.positions, self.scale = totals, work, positions, scale
        self.values = None

    def wait(self):
        if self.work is not None:
            self.work.wait()
            self.work = None

    def for_microbatch(self, index):
        position = self.positions[index]
        if position is None:
            return None
        if self.values is None:
            self.wait()
            fractions = self.totals[:, 3] / self.totals[:, 3].sum()
            self.values = self.scale * fractions[:, None] / self.totals[:, :3].clamp_min(1)
        return self.values[position]


def start_window_normalizations(encodings, domains, cfg, device, *, async_op=True):
    from juice.training.objectives.vla import vla_target_counts
    import torch.distributed as dist

    names = (("trajectory",) if getattr(cfg, "trajectory_only_training", False)
             else ("vqa",) if getattr(cfg, "image_text_only_training", False)
             else ("vqa", "trajectory"))
    if len(encodings) != cfg.grad_accum_steps or len(domains) != len(encodings) or set(domains) != set(names):
        raise ValueError("loss window must contain a complete accumulation step and all configured domains")
    totals = torch.zeros(len(names), 4, dtype=torch.float32, device="cpu")
    for encoded, domain in zip(encodings, domains):
        position = names.index(domain)
        if not (cfg.language_protocol == "pre" and domain == "vqa"):
            totals[position, :3] += vla_target_counts(encoded, cfg).cpu()
        totals[position, 3] += encoded["task_ids"].shape[0]
    totals = totals.to(device)
    world = dist.get_world_size() if dist.is_initialized() else 1
    work = dist.all_reduce(totals, async_op=async_op) if world > 1 else None
    positions = [None if cfg.language_protocol == "pre" and domain == "vqa"
                 else names.index(domain) for domain in domains]
    return WindowNormalizations(totals, work, positions, cfg.grad_accum_steps * world)


def mixed_window_normalizations(encodings, domains, cfg, device):
    normalizations = start_window_normalizations(encodings, domains, cfg, device, async_op=False)
    return [normalizations.for_microbatch(index) for index in range(len(domains))]


def start_mixed_window(batches, cfg, tokenizer, device, *, async_op=True):
    from juice.training.objectives.pre_vl import finish_trajectory_batch, prepare_batch

    prepared = []
    for batch in batches:
        validate_mixed_batch(batch, allow_caption=cfg.mixed_streaming_image_text)
        if cfg.mixed_worker_tokenize and "tokens" not in batch:
            raise ValueError("mixed worker tokenization requires tokens from both domain loaders")
        if "prepared" in batch:
            prepared.append(finish_trajectory_batch(batch["prepared"], cfg))
        else:
            prepared.append(prepare_batch(batch["items"], cfg, tokenizer, tokens=batch.get("tokens"),
                                          defer_pixels=batch["domain"] == "trajectory"))
    if cfg.mixed_prepare_tasks:
        from juice.training.objectives.vla import prepare_task_sampling

        for item in prepared:
            if not item.get("image_text", False):
                item["encoded"]["task_sampling"] = prepare_task_sampling(item["encoded"], cfg)
    normalizations = start_window_normalizations([item["encoded"] for item in prepared],
                                                [batch["domain"] for batch in batches], cfg, device,
                                                async_op=async_op)
    if cfg.mixed_pin_memory:
        from juice.dataloader.transfer import pin_prepared_batch

        if torch.device(device).type != "cuda":
            raise ValueError("Mixed prepared pinning requires CUDA training")
        prepared = [pin_prepared_batch(item) for item in prepared]
    return prepared, normalizations


def prepare_mixed_window(batches, cfg, tokenizer, device):
    prepared, normalizations = start_mixed_window(batches, cfg, tokenizer, device, async_op=False)
    return [(item, normalizations.for_microbatch(index)) for index, item in enumerate(prepared)]


def mixed_metadata(batches, cfg, reference):
    domains = ("vqa", "trajectory")
    rows = []
    for batch in batches:
        counts = [sum(item["source"] == name for item in batch["items"]) if batch["domain"] == "vqa" else 0
                  for name in cfg.train_datasets]
        rows.append([float(batch["domain"] == domain) for domain in domains] + counts)
    return reference.new_tensor(rows)


def mixed_metrics(metrics, batch, cfg, *, metadata=None):
    """Fixed metric keys across ranks; losses are conditional on the data domain."""
    result = dict(metrics)
    domains = ("vqa", "trajectory")
    if metadata is None:
        metadata = mixed_metadata([batch], cfg, metrics["loss"])[0]
    for index, domain in enumerate(domains):
        selected = batch["domain"] == domain
        result[f"domain_{domain}"] = metadata[index]
        result[f"loss_{domain}"] = metrics["loss"] * selected
    for index, name in enumerate(cfg.train_datasets, start=len(domains)):
        result[f"rows_source_{name}"] = metadata[index]
    return result


def summarize_mixed_metrics(values, cfg, world):
    from juice.training.objectives.vla import summarize_vla_metrics

    result = summarize_vla_metrics(values, cfg)
    for domain in ("vqa", "trajectory"):
        fraction = result[f"domain_{domain}"]
        result[f"loss_{domain}"] = result[f"loss_{domain}"] / fraction if fraction else 0.
    for key in result:
        if key.startswith(("rows_", "active_")):
            result[key] *= cfg.grad_accum_steps * world
    return result
