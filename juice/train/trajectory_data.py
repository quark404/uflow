"""Opt-in bridge from regenerated raw trajectory tasks to existing VLA objectives."""

from bisect import bisect_right
from functools import lru_cache
import json
import math
import multiprocessing
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn import functional as functional
from torch.utils.data import DataLoader, IterableDataset, default_collate, get_worker_info

from juice.data.trajectories import build_task_dataset
from juice.data.trajectories.dataset import NO_INSTRUCTION_TASKS, TrajectoryTaskDataset
from juice.data.trajectories.language import require_english_text
from juice.data.trajectories.normalization import normalize_action, normalization_parameters, validate_normalization_contract
from juice.representations import IMAGE_SPACES, TextBatch
from juice.train.vla import TASKS
from juice.train.vla_data import prepare_record


def validate_training_sources(config_path, expected_mode=None):
    """Reject unresolved normalization before opening catalogs, encoders or CUDA."""
    path = Path(config_path)
    config = yaml.safe_load(path.read_text())
    if "episode_config" in config:
        source_path = path.resolve().parent / config["episode_config"]
        source = yaml.safe_load(source_path.read_text())
        if source.get("kind") == "collection":
            from juice.data.trajectories.collection import collection_sources

            _, sources, _ = collection_sources(source_path, config.get("episode_sources"))
        else:
            sources = [source]
    else:
        sources = config["sources"]
    contracts = {}
    for source in sources:
        bounds = source.get("normalization")
        try:
            resolved, scale, _ = normalization_parameters(bounds)
            width = scale.numel()
            if expected_mode is not None:
                validate_normalization_contract(bounds, expected_mode)
            normalize_action(torch.empty(0, width), torch.empty(0, width, dtype=torch.bool), bounds)
            contracts[source["name"]] = resolved
        except ValueError as error:
            raise ValueError(f"{source.get('name', 'trajectory')}: {error}") from error
    return contracts


def validate_episode(episode, cfg, sources, layouts):
    layout_key = episode.ref.source if cfg.action_mode == "padded" else "fixed"
    layout = (episode.action_fields, episode.action_semantics)
    if layouts.setdefault(layout_key, layout) != layout:
        raise ValueError("native action layouts/semantics differ within a source or fixed-action dataset")
    width = len(episode.action_fields)
    if (cfg.action_mode == "fixed" and width != cfg.action_dim) or not 0 < width <= cfg.action_dim:
        raise ValueError("trajectory native action width must match action_dim")
    if (episode.action_valid.any(axis=1) != episode.action_valid.all(axis=1)).any():
        raise ValueError("partial per-field validity needs an element-masked action bridge, not fixed native actions")
    bounds = sources[episode.ref.source].get("normalization")
    validate_normalization_contract(bounds, getattr(cfg, "action_normalization", "bounded"),
                                    episode.action_fields, episode.action_semantics)
    normalize_action(torch.from_numpy(episode.action_targets.copy()), torch.from_numpy(episode.action_valid.copy()), bounds)


def validate_dataset(dataset, cfg, *, check_episodes=True):
    if cfg.action_mode not in ("fixed", "padded") or cfg.action_representation != "continuous":
        raise ValueError("raw trajectory training requires fixed or padded continuous actions")
    if dataset.image_size != cfg.image_size:
        raise ValueError("trajectory and training image_size must agree")
    enabled = {name for name, weight in cfg.vla_tasks.items() if weight > 0 and name != "vqa_answer"}
    if enabled != set(dataset.counts):
        raise ValueError("vla_tasks must match generated trajectory tasks with positive weights")
    if check_episodes:
        layouts = {}
        for episode in dataset.episodes:
            validate_episode(episode, cfg, dataset.sources, layouts)
    for rule in dataset.rules:
        if rule.name != "goal_prediction" and rule.horizon != cfg.action_horizon:
            raise ValueError("model action_horizon must match every action-bearing task horizon")


def task_partitions(dataset, task_weights, indices):
    ends = np.asarray(dataset.ends, dtype=np.int64)
    starts = np.empty_like(ends)
    starts[0], starts[1:] = 0, ends[:-1]
    firsts = starts + (indices.start - starts) % indices.step
    counts = (ends - firsts + indices.step - 1) // indices.step
    present = counts > 0
    rule_numbers = np.fromiter((block[1] for block in dataset.blocks), dtype=np.intp, count=len(ends))[present]
    rule_weights = np.asarray([task_weights[rule.name] for rule in dataset.rules], dtype=np.float64)
    rule_counts = np.asarray([dataset.counts.get(rule.name, 0) for rule in dataset.rules], dtype=np.float64)
    firsts, counts = firsts[present], counts[present]
    weights = counts * rule_weights[rule_numbers] / rule_counts[rule_numbers]
    return firsts, counts, np.cumsum(weights)


class _SharedTaskProposal:
    def __init__(self, dataset, task_weights, stride):
        if type(stride) is not int or stride < 1:
            raise ValueError("trajectory sampling stride must be positive")
        self.stride = stride
        self.owner = id(dataset)
        self.blocks_id, self.ends_id = id(dataset.blocks), id(dataset.ends)
        self.signature = tuple((rule.name, task_weights[rule.name], dataset.counts.get(rule.name, 0))
                               for rule in dataset.rules)
        self.ends = np.array(dataset.ends, dtype=np.int64, copy=True)
        if not len(self.ends):
            raise ValueError("trajectory sampling requires nonempty task blocks")
        starts = np.empty_like(self.ends)
        starts[0], starts[1:] = 0, self.ends[:-1]
        lengths = self.ends - starts
        if (lengths <= 0).any():
            raise ValueError("trajectory task blocks must be nonempty and ordered")
        numbers = np.fromiter((block[1] for block in dataset.blocks), dtype=np.int32, count=len(self.ends))
        weights = np.asarray([entry[1] for entry in self.signature], dtype=np.float64)
        counts = np.asarray([entry[2] for entry in self.signature], dtype=np.float64)
        used = np.unique(numbers)
        if ((used < 0).any() or (used >= len(weights)).any() or (counts[used] <= 0).any()
                or (weights[used] <= 0).any() or not np.isfinite(weights[used]).all()):
            raise ValueError("invalid trajectory task counts or weights")
        self.max_counts = (lengths + stride - 1) // stride
        self.cumulative = np.cumsum(self.max_counts * weights[numbers] / counts[numbers])
        if not np.isfinite(self.cumulative[-1]) or self.cumulative[-1] <= 0:
            raise ValueError("trajectory sampling proposal has no positive probability")

    def matches(self, dataset, task_weights, stride):
        if (id(dataset) != self.owner or id(dataset.blocks) != self.blocks_id or id(dataset.ends) != self.ends_id
                or stride != self.stride or len(dataset.ends) != len(self.ends)
                or len(dataset.ends) == 0 or dataset.ends[-1] != self.ends[-1]):
            return False
        try:
            signature = tuple((rule.name, task_weights[rule.name], dataset.counts.get(rule.name, 0))
                              for rule in dataset.rules)
        except KeyError:
            return False
        return signature == self.signature

    def sample(self, slot, rng, max_attempts):
        for _ in range(max_attempts):
            position = bisect_right(self.cumulative, rng.random() * self.cumulative[-1], 0, len(self.ends) - 1)
            end = int(self.ends[position])
            start = int(self.ends[position - 1]) if position else 0
            first = start + (slot - start) % self.stride
            count = max(0, (end - first + self.stride - 1) // self.stride)
            offset = rng.randrange(int(self.max_counts[position]))
            if offset < count:
                return first + self.stride * offset
        return None


class _TaskSlotSampler:
    def __init__(self, proposal, dataset, task_weights, indices, rng, max_attempts=64):
        if (not isinstance(indices, range) or indices.step != proposal.stride
                or indices.stop != int(proposal.ends[-1]) or not 0 <= indices.start < proposal.stride
                or not indices or type(max_attempts) is not int or max_attempts < 1):
            raise ValueError("invalid trajectory worker slot")
        self.proposal, self.dataset, self.task_weights = proposal, dataset, task_weights
        self.indices, self.rng, self.max_attempts = indices, rng, max_attempts
        self.fallback = None

    def sample(self):
        if self.fallback is None:
            index = self.proposal.sample(self.indices.start, self.rng, self.max_attempts)
            if index is not None:
                return index
            self.fallback = task_partitions(self.dataset, self.task_weights, self.indices)
        firsts, counts, cumulative = self.fallback
        position = self.rng.choices(range(len(firsts)), cum_weights=cumulative, k=1)[0]
        return int(firsts[position]) + self.indices.step * self.rng.randrange(int(counts[position]))


class TrajectoryStream(IterableDataset):
    def __init__(self, cfg, rank, world, resume_key, tokenizer=None, preparation=None):
        if not 0 <= rank < world:
            raise ValueError("invalid trajectory distributed rank")
        if preparation is None:
            validate_training_sources(cfg.trajectory_config, cfg.action_normalization)
        else:
            preparation.checked(lambda: validate_training_sources(cfg.trajectory_config, cfg.action_normalization))
        layouts = {}

        @lru_cache(maxsize=65536)
        def text_filter(text):
            try:
                require_english_text(text, "trajectory text")
            except ValueError:
                return "language"
            tokens = tokenizer(text, add_special_tokens=True)["input_ids"]
            unknown = getattr(tokenizer, "unk_token_id", None)
            if unknown is not None and unknown in tokens:
                return "unknown_token"
            return "text_canvas" if len(tokens) > cfg.text_canvas else None

        def factory(episodes, sources, rules, cameras, image_size):
            dataset = TrajectoryTaskDataset(episodes, sources, rules, cameras, image_size,
                                            episode_validator=lambda episode: validate_episode(episode, cfg, sources, layouts),
                                            text_filter=text_filter if tokenizer is not None else None,
                                            preparation=preparation)
            if preparation is not None:
                all_layouts = list(preparation.exchange(layouts))
                for peer in all_layouts:
                    for name, layout in peer.items():
                        if layouts.setdefault(name, layout) != layout:
                            raise ValueError("native action layouts/semantics differ across preparation ranks")
            return dataset

        options = {"preparation": preparation} if preparation is not None else {}
        self.dataset = build_task_dataset(cfg.trajectory_config, dataset_factory=factory, **options)
        self.validation = None
        try:
            if cfg.validation_every:
                from juice.train.validation import split_trajectory_holdout

                def split():
                    self.validation = split_trajectory_holdout(self.dataset, cfg)

                preparation.checked(split) if preparation is not None else split()
            validate_dataset(self.dataset, cfg, check_episodes=False)
            if len(self.dataset) < world * max(cfg.num_workers, 1):
                raise ValueError("fewer trajectory tasks than rank/worker slots")

            def build_proposal():
                if cfg.num_workers > 1 and multiprocessing.get_context().get_start_method() == "fork":
                    return _SharedTaskProposal(self.dataset, cfg.vla_tasks, world * cfg.num_workers)
                return None

            self._sampling_proposal = preparation.checked(build_proposal) if preparation is not None else build_proposal()
        except BaseException:
            self.dataset.close()
            raise
        self.cfg, self.rank, self.world = cfg, rank, world
        self.seed = cfg.seed + resume_key * 7_368_787
        if rank == 0:
            print(json.dumps({"trajectory_tasks": self.dataset.summary()}, ensure_ascii=False), flush=True)

    def indices_for_slot(self, worker, workers):
        return range(self.rank * workers + worker, len(self.dataset), self.world * workers)

    def __getstate__(self):
        return {**self.__dict__, "_sampling_proposal": None}

    def __iter__(self):
        info = get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        indices = self.indices_for_slot(worker, workers)
        if not indices:
            raise ValueError("empty trajectory worker partition")
        rng = random.Random(self.seed + 104729 * (self.rank * workers + worker + 1))
        proposal = getattr(self, "_sampling_proposal", None)
        sampler = (_TaskSlotSampler(proposal, self.dataset, self.cfg.vla_tasks, indices, rng)
                   if proposal is not None and proposal.matches(self.dataset, self.cfg.vla_tasks, indices.step) else None)
        if sampler is None:
            firsts, counts, cumulative = task_partitions(self.dataset, self.cfg.vla_tasks, indices)
            partitions = range(len(firsts))
        try:
            while True:
                if sampler is None:
                    partition = rng.choices(partitions, cum_weights=cumulative, k=1)[0]
                    index = int(firsts[partition]) + indices.step * rng.randrange(int(counts[partition]))
                else:
                    index = sampler.sample()
                item = self.dataset[index]
                item["normalization"] = self.dataset.sources[item["source"]].get("normalization")
                yield item
        finally:
            self.dataset.close()


def collate_tasks(items):
    return items


def make_trajectory_loader(cfg, rank, world, resume_key=0, tokenizer=None, preparation=None):
    stream = TrajectoryStream(cfg, rank, world, resume_key, tokenizer=tokenizer, preparation=preparation)
    return DataLoader(stream, batch_size=cfg.micro_batch_size, num_workers=cfg.num_workers,
                      collate_fn=collate_tasks, drop_last=True,
                      prefetch_factor=cfg.prefetch if cfg.num_workers else None)


def tile_views(views):
    if views.ndim != 4 or views.shape[1] != 3 or views.dtype != torch.uint8 or not views.shape[0]:
        raise ValueError("trajectory views must be uint8 [C,3,H,W]")
    count, _, height, width = views.shape
    if (count == 1 and height and width and views.device.type == "cpu"
            and torch.get_default_device().type == "cpu" and torch.get_default_dtype() == torch.float32):
        return views[0].to(dtype=torch.float32, memory_format=torch.contiguous_format).div_(255)
    columns = math.ceil(math.sqrt(count))
    rows = math.ceil(count / columns)
    canvas = torch.zeros(3, rows * height, columns * width)
    for position, view in enumerate(views):
        row, column = divmod(position, columns)
        canvas[:, row * height:(row + 1) * height, column * width:(column + 1) * width] = view.float() / 255
    return functional.interpolate(canvas[None], size=(height, width), mode="bilinear", align_corners=False)[0]


@torch.no_grad()
def prepare_trajectory_batch(items, cfg, tokenizer):
    texts = ["" if item["task"] in NO_INSTRUCTION_TASKS else
             require_english_text(item["condition"]["instruction"], "trajectory instruction") for item in items]
    tokenized = tokenizer(texts, max_length=cfg.text_canvas, padding="max_length",
                                       truncation=False, return_tensors="pt")
    if tokenized["input_ids"].shape != (len(items), cfg.text_canvas):
        raise ValueError("trajectory instruction exceeds text_canvas; increase it explicitly")
    unknown_id = getattr(tokenizer, "unk_token_id", None)
    if unknown_id is not None and ((tokenized["input_ids"] == unknown_id) & tokenized["attention_mask"].bool()).any():
        raise ValueError("instruction contains unknown tokens; select a compatible tokenizer")
    text_batch = TextBatch.from_ids(tokenized["input_ids"], tokenized["attention_mask"])
    plan_rows = [row for row, item in enumerate(items) if "language_plan" in item["target"]]
    plan_batch = None
    if plan_rows:
        plans = [require_english_text(items[row]["target"]["language_plan"], "target language_plan",
                                     allow_numeric=items[row]["task"] == "vqa_answer") for row in plan_rows]
        plan_tokens = tokenizer(plans, max_length=cfg.text_canvas, padding="max_length",
                                             truncation=False, return_tensors="pt")
        if plan_tokens["input_ids"].shape != (len(plans), cfg.text_canvas):
            raise ValueError("trajectory language_plan exceeds text_canvas; increase it explicitly")
        unknown_id = getattr(tokenizer, "unk_token_id", None)
        if unknown_id is not None and ((plan_tokens["input_ids"] == unknown_id) & plan_tokens["attention_mask"].bool()).any():
            raise ValueError("language_plan contains unknown tokens; the current text encoder/tokenizer cannot represent this target language")
        plan_batch = TextBatch.from_ids(plan_tokens["input_ids"], plan_tokens["attention_mask"])
    plan_positions = {row: position for position, row in enumerate(plan_rows)}
    image_placeholder = torch.zeros(256, IMAGE_SPACES[cfg.image_space].latent_dim)
    text_placeholder = torch.zeros(cfg.text_canvas, 512)
    records, current_pixels, future_pixels, future_rows, goal_rows = [], [], [], [], []
    for row, item in enumerate(items):
        name = item["task"]
        if name not in cfg.vla_tasks or cfg.vla_tasks[name] <= 0:
            raise ValueError("unconfigured explicit trajectory objective")
        current_pixels.append(tile_views(item["condition"]["vision"]))
        record = {"current_vision": image_placeholder, "instruction": text_placeholder,
                  "instruction_mask": text_batch.valid[row], "action_native_dim": len(item["action_fields"])}
        if item.get("normalization") is not None:
            record["action_normalization"] = item["normalization"]
        if row in plan_positions:
            record.update(language_plan=text_placeholder, language_plan_mask=plan_batch.valid[plan_positions[row]])
        action_group = item["condition"] if "A" in TASKS[name][0] else item["target"]
        if "action" in action_group:
            validate_normalization_contract(item["normalization"], cfg.action_normalization, item["action_fields"])
            mask = action_group["action_mask"]
            if (mask.any(-1) != mask.all(-1)).any():
                raise ValueError("partial per-field validity needs an element-masked action bridge")
            record["action"] = normalize_action(action_group["action"], mask, item["normalization"])
            record["action_mask"] = mask.all(-1)
            if not record["action_mask"].any():
                raise ValueError("fixed-action bridge requires at least one fully valid action step")
        visual_group = item["condition"] if name == "inverse_dynamics" else item["target"]
        if "future_vision" in visual_group:
            is_goal = name == "goal_prediction"
            record["goal_vision" if is_goal else "future_vision"] = image_placeholder
            future_pixels.append(tile_views(visual_group["future_vision"]))
            future_rows.append(row)
            goal_rows.append(is_goal)
        prepared = prepare_record(record, cfg, _known_finite=(image_placeholder, text_placeholder))
        prepared["task_ids"] = torch.tensor(list(TASKS).index(name), dtype=torch.long)
        records.append(prepared)
    return {"encoded": default_collate(records), "text_batch": text_batch, "plan_batch": plan_batch,
            "plan_rows": plan_rows, "current_pixels": torch.stack(current_pixels),
            "future_pixels": torch.stack(future_pixels) if future_pixels else None,
            "future_rows": future_rows, "goal_rows": goal_rows}


@torch.no_grad()
def encode_prepared_trajectory_batch(prepared, device, image_encoder, text_encoder):
    device = torch.device(device)
    def move(value):
        return {key: move(item) for key, item in value.items()} if isinstance(value, dict) else value.to(device)
    encoded = move(prepared["encoded"])
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        encoded["current_vision"] = image_encoder(prepared["current_pixels"].to(device))
        encoded["instruction"] = text_encoder.encode(prepared["text_batch"].to(device), dtype=encoded["current_vision"].dtype)
        if prepared["plan_batch"] is not None:
            plan_features = text_encoder.encode(prepared["plan_batch"].to(device), dtype=encoded["current_vision"].dtype)
            encoded["L"][prepared["plan_rows"]] = plan_features.float()
        if prepared["future_pixels"] is not None:
            future_features = image_encoder(prepared["future_pixels"].to(device))
            for position, row in enumerate(prepared["future_rows"]):
                key = "goal_vision" if prepared["goal_rows"][position] else "V"
                encoded[key][row] = future_features[position].float()
    return encoded


@torch.no_grad()
def encode_trajectory_batch(items, cfg, device, image_encoder, text_encoder):
    prepared = prepare_trajectory_batch(items, cfg, text_encoder.tokenizer)
    return encode_prepared_trajectory_batch(prepared, device, image_encoder, text_encoder)
