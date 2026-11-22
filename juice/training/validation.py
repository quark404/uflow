"""Run-local held-out data and loss validation, separate from benchmark evaluation."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from copy import copy
import hashlib
import json
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, Subset

from juice.dataloader.common.lmdb_reader import ImageReader
from juice.dataloader.trajectory.loader import collate_tasks
from juice.training.objectives.pre_vl import prepare_batch, encode_batch
from juice.training.objectives.vla import summarize_vla_metrics, vla_flow_loss


def validation_seed(cfg):
    return cfg.seed if cfg.validation_seed is None else cfg.validation_seed


class VQAValidationDataset(Dataset):
    def __init__(self, records, image_size):
        self.records, self.image_size, self.reader = records, image_size, None

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        from juice.dataloader.mixed import read_vqa_task

        if self.reader is None:
            self.reader = ImageReader()
        return read_vqa_task(self.records[index], self.image_size, self.reader)

    def close(self):
        if self.reader is not None:
            self.reader.close()
            self.reader = None

    def __getstate__(self):
        return {**self.__dict__, "reader": None}


class ImageTextValidationDataset(VQAValidationDataset):
    def __init__(self, selected, image_size):
        super().__init__([record for record, _, _, _ in selected], image_size)
        self.selected = [(directory, index, task) for _, directory, index, task in selected]
        self.isolation = "physical_image_within_configured_lmdb_directories"

    def __getitem__(self, index):
        from juice.dataloader.vqa.streaming import image_text_task

        if self.reader is None:
            self.reader = ImageReader()
        return image_text_task(self.records[index], self.image_size, self.reader, self.selected[index][2])


def split_vqa_holdout(records, cfg):
    count = cfg.validation_vqa_samples
    if len(records) <= count:
        raise ValueError(f"VQA validation needs {count} held-out QA plus nonempty training data; got {len(records)}")
    selected = set(random.Random(validation_seed(cfg)).sample(range(len(records)), count))
    held = [record for index, record in enumerate(records) if index in selected]
    identities = {(record.dataset, record.source_id) for record in held}
    if len(identities) != count:
        raise ValueError("VQA validation requires unique QA identities")
    training = [record for record in records if (record.dataset, record.source_id) not in identities]
    return training, VQAValidationDataset(held, cfg.image_size)


class TrajectoryValidationDataset(Dataset):
    def __init__(self, dataset, identities, excluded_tasks):
        self.dataset, self.identities, self.excluded_tasks = dataset, identities, excluded_tasks

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        item = self.dataset[index]
        item["normalization"] = self.dataset.sources[item["source"]].get("normalization")
        return item

    def close(self):
        self.dataset.close()


def pinned_trajectory_indices(dataset, eligible, expected):
    from juice.dataloader.common.trajectory_cache_io import read_index_connection
    from juice.dataloader.trajectory.common.schema import EpisodeRef, episode_public_id

    episodes = dataset.episodes
    parts = getattr(episodes, "datasets", [episodes])
    if not all(hasattr(part, "ids") and hasattr(part, "config") for part in parts):
        return {index for index in eligible
                if (dataset.episodes[index].ref.source,
                    episode_public_id(dataset.episodes[index].ref,
                                      dataset.sources[dataset.episodes[index].ref.source])) in expected}
    selected, offset = set(), 0
    for part in parts:
        name = part.config["name"]
        wanted = {identity for source, identity in expected if source == name}
        if wanted:
            positions = {int(identity): offset + index for index, identity in enumerate(part.ids)
                         if offset + index in eligible}
            with read_index_connection(part.config["catalog"]) as connection:
                for identity, pack, uuid in connection.execute(
                        "SELECT id,pack,uuid FROM episodes WHERE split=? AND status='ready'", (part.split,)):
                    position = positions.get(identity)
                    if position is None:
                        continue
                    reference = EpisodeRef(name, part.split, pack, "", uuid, "", 0)
                    if episode_public_id(reference, dataset.sources[name]) in wanted:
                        selected.add(position)
        offset += len(part)
    return selected


def split_trajectory_holdout(dataset, cfg):
    count = cfg.validation_trajectory_episodes
    eligible = sorted({block[0] for block in dataset.blocks})
    if len(eligible) <= count:
        raise ValueError(f"trajectory validation needs {count} eligible episodes plus training episodes; got {len(eligible)}")
    rng = random.Random(validation_seed(cfg) + 1)
    selected = set(rng.sample(eligible, count))
    pinned = [(source, source["representations"]["xyz_stats"]) for source in dataset.sources.values()
              if (source.get("representations") or {}).get("xyz_stats")]
    if pinned:
        expected = {(item["source"], item["episode_id"]) for _, stats in pinned
                    for item in stats["validation_episodes"]}
        if (len(expected) != count
                or any(validation_seed(cfg) != stats["validation_seed"]
                       or {(item["source"], item["episode_id"]) for item in stats["validation_episodes"]} != expected
                       for _, stats in pinned)):
            raise ValueError("XYZ statistics require the exact held-out validation trajectories used when fitting")
        from juice.dataloader.trajectory.common.schema import episode_public_id

        selected = {item["episode_number"] for _, stats in pinned for item in stats["validation_episodes"]}
        observed = set()
        if len(selected) == count and selected.issubset(eligible):
            for index in selected:
                reference = (dataset.episodes.descriptor(index)[0] if hasattr(dataset.episodes, "descriptor")
                             else dataset.episodes[index].ref)
                observed.add((reference.source, episode_public_id(reference, dataset.sources[reference.source])))
        if observed != expected:
            selected = pinned_trajectory_indices(dataset, set(eligible), expected)
        if len(selected) != count or not selected.issubset(eligible):
            raise ValueError("XYZ statistics require the exact held-out validation trajectories used when fitting")
    held = copy(dataset)
    held.adapters = {}
    held.blocks, held.ends, held.counts = [], [], Counter()
    training_blocks, training_ends, training_counts = [], [], Counter()
    candidates = defaultdict(list)
    excluded_tasks = Counter()
    for episode, rule, anchors in dataset.blocks:
        if episode in selected:
            candidates[episode, rule].append(anchors)
            excluded_tasks[dataset.rules[rule].name] += len(anchors)
        else:
            training_blocks.append((episode, rule, anchors))
            training_ends.append((training_ends[-1] if training_ends else 0) + len(anchors))
            training_counts[dataset.rules[rule].name] += len(anchors)
    if set(training_counts) != set(dataset.counts):
        raise ValueError("held-out trajectories leave an enabled training task empty; choose another validation seed")
    identities = []
    try:
        for index in sorted(selected):
            reference = (dataset.episodes.descriptor(index)[0] if hasattr(dataset.episodes, "descriptor")
                         else dataset.episodes[index].ref)
            from juice.dataloader.trajectory.common.schema import episode_public_id

            identities.append({"episode_number": index, "source": reference.source,
                               "episode_id": episode_public_id(reference, dataset.sources[reference.source])})
    finally:
        dataset.close()
    for source in dataset.sources.values():
        stats = (source.get("representations") or {}).get("xyz_stats")
        observed = {(item["source"], item["episode_id"]) for item in identities}
        expected = {(item["source"], item["episode_id"]) for item in stats["validation_episodes"]} if stats else None
        if stats is not None and (validation_seed(cfg) != stats["validation_seed"] or observed != expected):
            raise ValueError("XYZ statistics require the exact held-out validation trajectories used when fitting")
    for (episode, rule), groups in sorted(candidates.items()):
        offset = rng.randrange(sum(len(anchors) for anchors in groups))
        for anchors in groups:
            if offset < len(anchors):
                anchor = int(anchors[offset])
                break
            offset -= len(anchors)
        if getattr(cfg, "vla_tasks", {}).get(dataset.rules[rule].name, 1) == 0:
            continue
        held.blocks.append((episode, rule, range(anchor, anchor + 1)))
        held.ends.append(len(held.blocks))
        held.counts[held.rules[rule].name] += 1
    held.episode_count = count
    held.source_counts = Counter(identity["source"] for identity in identities)
    dataset.episode_count = len(dataset.episodes) - count
    dataset.source_counts = dataset.source_counts - held.source_counts
    dataset.blocks, dataset.ends, dataset.counts = training_blocks, training_ends, training_counts
    return TrajectoryValidationDataset(held, identities, dict(excluded_tasks))


@contextmanager
def validation_random_state(seed, device):
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(seed)
            np.random.seed(seed % 2**32)
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(devices[0]):
                    torch.cuda.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def validation_metric_keys(cfg):
    labels = [label for modality in "VLA" for label in
              (f"loss_target_{modality}", f"time_{modality}",
               *(f"loss_task_{task}_{modality}" for task in cfg.vla_tasks))]
    if cfg.action_mode == "padded":
        labels.extend(("loss_A_native", "loss_A_padding"))
    from juice.training.monitoring.eef8_diagnostics import eef8_diagnostic_labels

    labels.extend(eef8_diagnostic_labels(cfg.eef8_diagnostics))
    labels.append("loss_txt_qa_tail")
    return tuple(sorted(["examples", *(f"rows_{task}" for task in cfg.vla_tasks),
                         *(f"diag_{kind}_{label}" for label in labels for kind in ("sum", "count"))]))


class HeldOutValidation:
    def __init__(self, vqa, trajectory, cfg, rank, world):
        self.cfg, self.rank, self.world = cfg, rank, world
        self.datasets = ({"vqa": vqa} if vqa is not None else {}) | (
            {"trajectory": trajectory} if trajectory is not None else {})
        self.manifest = {
            "seed": validation_seed(cfg), "vqa_samples": len(vqa) if vqa is not None else 0,
            "trajectory_episodes": len(trajectory.identities) if trajectory is not None else 0,
            "trajectory_samples": len(trajectory) if trajectory is not None else 0,
            "trajectory_tasks": dict(trajectory.dataset.counts) if trajectory is not None else {},
            "excluded_training_tasks": trajectory.excluded_tasks if trajectory is not None else {},
            "window_policy": "one_fixed_random_window_per_available_task_per_held_out_episode",
            "vqa_isolation": "QA_identity_not_image_level" if vqa is not None else None,
            "vqa": [{"source": record.dataset, "sample_id": record.source_id}
                    for record in vqa.records] if vqa is not None else [],
            "trajectory": trajectory.identities if trajectory is not None else [],
            "windows": [{"episode_number": episode, "task": trajectory.dataset.rules[rule].name,
                         "anchor": anchors[0]} for episode, rule, anchors in (
                             trajectory.dataset.blocks if trajectory is not None else [])],
        }
        if isinstance(vqa, ImageTextValidationDataset):
            self.manifest["vqa_isolation"] = vqa.isolation
            self.manifest["vqa"] = [
                {"source": record.dataset, "sample_id": record.source_id,
                 "directory": directory, "image_index": index, "task": task}
                for record, (directory, index, task) in zip(vqa.records, vqa.selected)
            ]
        self.fingerprint = hashlib.sha256(json.dumps(self.manifest, sort_keys=True).encode()).hexdigest()
        self.summary = {key: value for key, value in self.manifest.items() if key not in ("vqa", "trajectory", "windows")}
        self.summary["split_sha256"] = self.fingerprint
        self.loaders, self.pending = {}, {}

    def start(self):
        workers = max(1, self.cfg.num_workers)
        try:
            for position, (domain, dataset) in enumerate(self.datasets.items()):
                generator = torch.Generator().manual_seed(validation_seed(self.cfg) + self.rank + position)
                loader = DataLoader(
                    Subset(dataset, range(self.rank, len(dataset), self.world)),
                    batch_size=self.cfg.micro_batch_size, num_workers=workers,
                    collate_fn=collate_tasks, shuffle=False, drop_last=False, generator=generator,
                    persistent_workers=True, prefetch_factor=self.cfg.prefetch)
                self.loaders[domain] = loader
                self.pending[domain] = iter(loader)
        except BaseException:
            self.close()
            raise

    def close(self):
        self.pending.clear()
        for loader in self.loaders.values():
            iterator = getattr(loader, "_iterator", None)
            if iterator is not None:
                iterator._shutdown_workers()
                loader._iterator = None
        self.loaders.clear()
        for dataset in self.datasets.values():
            dataset.close()

    @torch.no_grad()
    def run(self, model, image_encoder, text_encoder, device, step):
        device = torch.device(device)
        started = time.monotonic()
        training_modes = {module: module.training for module in model.modules()}
        keys = validation_metric_keys(self.cfg)
        totals = torch.zeros(len(self.datasets), len(keys), dtype=torch.float64, device=device)
        try:
            model.eval()
            with validation_random_state(validation_seed(self.cfg) + self.rank, device):
                for position, domain in enumerate(self.datasets):
                    iterator = self.pending.pop(domain, None)
                    if iterator is None:
                        iterator = iter(self.loaders[domain])
                    for items in iterator:
                        encoded = encode_batch(prepare_batch(items, self.cfg, text_encoder.tokenizer),
                                               device, image_encoder, text_encoder)
                        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                            options = ({"record_eef8_diagnostics": True}
                                       if self.cfg.eef8_diagnostics != "off" else {})
                            _, metrics = vla_flow_loss(model, encoded, self.cfg, reduce_metrics=False, **options)
                        metrics["examples"] = totals.new_tensor(len(items))
                        totals[position] += torch.stack([metrics[key].double() for key in keys])
                if dist.is_initialized():
                    dist.all_reduce(totals)
                if not torch.isfinite(totals).all():
                    raise FloatingPointError("nonfinite held-out validation loss; no samples were skipped")
        finally:
            for module, training in training_modes.items():
                module.training = training
        domains = {}
        scales = {"V": self.cfg.lambda_img, "L": self.cfg.lambda_txt, "A": self.cfg.lambda_action}
        for domain, values in zip(self.datasets, totals.cpu().tolist()):
            result = summarize_vla_metrics(dict(zip(keys, values)), self.cfg)
            result["loss"] = sum(scales[modality] * result[f"loss_target_{modality}"] for modality in "VLA")
            domains[domain] = result
            if result["examples"] != len(self.datasets[domain]):
                raise RuntimeError(f"{domain}: validation sharding omitted or duplicated examples")
        loss = sum(self.cfg.mixed_domain_cycle.count(domain) / len(self.cfg.mixed_domain_cycle) * result["loss"]
                   for domain, result in domains.items())
        return {"event": "validation", "step": step, "split_sha256": self.fingerprint,
                "seconds": time.monotonic() - started, "loss": loss, "domains": domains,
                "trajectory_episodes": self.manifest["trajectory_episodes"]}
