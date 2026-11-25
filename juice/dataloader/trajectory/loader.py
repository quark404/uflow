"""Opt-in bridge from regenerated raw trajectory tasks to existing VLA objectives."""

from bisect import bisect_right
from contextlib import closing
from functools import lru_cache
import json
import math
import multiprocessing
import random
import resource
import sqlite3
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn import functional as functional
from torch.utils.data import DataLoader, IterableDataset, default_collate, get_worker_info

from juice.dataloader.trajectory import build_task_dataset
from juice.dataloader.trajectory.catalog import CatalogEpisodes, load_source_config
from juice.dataloader.common.profiling import attach_data_timings, data_phase, sample_timings
from juice.dataloader.trajectory.tasks import NO_INSTRUCTION_TASKS, TrajectoryTaskDataset
from juice.dataloader.trajectory.common.language import require_english_text
from juice.dataloader.trajectory.common.normalization import normalize_action, normalization_parameters, validate_normalization_contract
from juice.dataloader.trajectory.common.publication import LOGICAL_EPISODE_SPLIT, reject_published_xyz_stats
from juice.dataloader.trajectory.source_bundle import RAW_CLEAN_REPRESENTATION
from juice.model.action import EEF8_SLOT_MASK
from juice.model.representations import IMAGE_SPACES, TextBatch
from juice.training.objectives.vla import CAPTION_TASKS, TASKS
from juice.dataloader.vla import prepare_record


def load_training_sources(config_path):
    path = Path(config_path)
    config = yaml.safe_load(path.read_text())
    if "episode_config" in config:
        source_path = path.resolve().parent / config["episode_config"]
        source = yaml.safe_load(source_path.read_text())
        if source.get("kind") == "collection":
            from juice.dataloader.trajectory.collection import collection_sources

            _, sources, _ = collection_sources(source_path, config.get("episode_sources"))
        else:
            if source.get("split_policy") != LOGICAL_EPISODE_SPLIT and (
                    "publication_root" in source or "norm_stats" in source):
                source = load_source_config(source)
            sources = [source]
        for index, source in enumerate(sources):
            if source.get("split_policy") == LOGICAL_EPISODE_SPLIT:
                if source.get("norm_stats"):
                    reject_published_xyz_stats(source["name"], source.get("representations"))
                with closing(CatalogEpisodes(source)) as indexed:
                    sources[index] = indexed.config
    else:
        sources = config["sources"]
        if any("publication_root" in source or "norm_stats" in source
               or source.get("split_policy") == LOGICAL_EPISODE_SPLIT for source in sources):
            raise ValueError("versioned LMDB training sources require a catalog-backed episode_config")
    return sources


def validate_training_sources(config_path, expected_mode=None, *, camera_layouts=None, automatic_holdout=False,
                              action_padding_mask_mode="none", state_dim=0):
    """Verify normalization and logical publication indexes before opening encoders or CUDA."""
    contracts, manifest_sets = {}, []
    sources = load_training_sources(config_path)
    if automatic_holdout and any(source.get("split_policy") == LOGICAL_EPISODE_SPLIT for source in sources):
        raise ValueError("automatic holdout overlaps the fitted train split; use the published val catalog separately")
    for source in sources:
        bounds = source.get("normalization")
        try:
            resolved, scale, _ = normalization_parameters(bounds)
            width = scale.numel()
            if expected_mode is not None:
                validate_normalization_contract(bounds, expected_mode)
            conversion = source.get("action_conversion")
            representation_adapter = source.get("adapter") in ("hwm_representation_lmdb", RAW_CLEAN_REPRESENTATION)
            if representation_adapter and source.get("representations") is None:
                raise ValueError("Representation adapter requires explicit action/state coordinates")
            if source.get("representations") is not None:
                from juice.dataloader.trajectory.common.conversion import validate_source_conversion
                from juice.dataloader.trajectory.common.representation import (
                    representation_normalization,
                )

                representations = source["representations"]
                required = {"action", "state", "frame", "common_from_base", "calibration_provenance"}
                if (not representation_adapter or conversion is not None
                        or not isinstance(representations, dict) or not required <= set(representations)
                        or set(representations) - required - {"rotation_branch", "xyz_stats"}
                        or (representations.get("rotation_branch") is not None
                            and (representations["action"] != "eef7"
                                 or representations["rotation_branch"] != "window_continuous_v1"))
                        or any(representations[key] not in ("joint", "eef7", "eef8") for key in ("action", "state"))):
                    raise ValueError("Training representations require a dedicated native HWM overlay")
                options = source.get("options", {})
                validate_source_conversion(
                    {key: representations[key] for key in required - {"action", "state"}}
                    | {"type": "hwm_source_tcp_v1"}, options.get("family"),
                    source["name"], options.get("setting_type"))
                prefix = f"hwm_joint_target:{representations['action']}:"
                if not resolved["semantics"].startswith(prefix):
                    raise ValueError("Action representation and normalization semantics disagree")
                native_semantics = resolved["semantics"][len(prefix):]
                if source.get("split_policy") == LOGICAL_EPISODE_SPLIT:
                    from juice.dataloader.trajectory.sources import get_source

                    native_semantics = get_source(source["name"]).native_semantics
                expected = representation_normalization(
                    source["name"], representations["action"], native_semantics,
                    xyz_stats=representations.get("xyz_stats"))
                identity_keys = ("mode", "fields", "semantics")
                use_published = source.get("publication_root") and (
                    representations["action"] == "joint" or source.get("split_policy") == LOGICAL_EPISODE_SPLIT)
                action_keys = (identity_keys if use_published
                               else (*identity_keys, "scale", "shift", "provenance"))
                for key in action_keys:
                    if resolved[key] != expected[key]:
                        raise ValueError("Representation normalization must match the pinned source policy")
                state_bounds = source.get("state_normalization")
                if state_bounds is not None:
                    expected_state = representation_normalization(
                        source["name"], representations["state"], "", observed=True,
                        xyz_stats=representations.get("xyz_stats"))
                    if use_published and (representations["state"] == "joint"
                                          or source.get("split_policy") == LOGICAL_EPISODE_SPLIT):
                        valid_state = all(state_bounds.get(key) == expected_state[key] for key in identity_keys)
                    else:
                        valid_state = state_bounds == expected_state
                    if not valid_state:
                        raise ValueError("State normalization must use the independent observed-state contract")
                resolved = {**resolved, "representations": representations, "state_normalization": state_bounds}
            if conversion is not None:
                if conversion.get("type") == "hwm_source_tcp_v1":
                    raise ValueError("HWM source TCP is available for adapter audits only; "
                                     "approve source-specific normalization and frame/embodiment contracts before training")
                from juice.dataloader.trajectory.piper.eef import EEF_FIELDS, HWM_TCP_FIELDS, eef_semantics
                from juice.dataloader.trajectory.piper.fk import hwm_tcp_normalization, validate_conversion

                options = source.get("options", {})
                validate_conversion(conversion, options.get("family"), source.get("name"), options.get("setting_type"))
                is_hwm_tcp = conversion["type"] in ("hwm_piper_tcp_v1", "hwm_piper_ego_v1")
                validate_normalization_contract(bounds, "hwm_affine",
                                                HWM_TCP_FIELDS if is_hwm_tcp else EEF_FIELDS,
                                                eef_semantics(conversion))
                provenance = resolved.get("provenance")
                if not isinstance(provenance, dict) or provenance.get("action_conversion") != conversion:
                    raise ValueError("EEF normalization provenance must pin the complete action_conversion contract")
                if is_hwm_tcp:
                    expected = hwm_tcp_normalization(conversion, options.get("family"), source.get("name"),
                                                     options.get("setting_type"))
                    if (provenance.get("method") != expected["provenance"]["method"]
                            or resolved["scale"] != expected["scale"] or resolved["shift"] != expected["shift"]):
                        raise ValueError("HWM TCP requires the source's HWM gripper-only min-max statistics")
                if provenance.get("method") == "eef_train_xyz_q01_q99_rotvec_pi_gripper_v1":
                    from juice.dataloader.trajectory.common.eef_statistics import parse_eef_train_manifest

                    path = source.get("episode_manifest")
                    if (source.get("adapter") != "hwm_lmdb" or not source.get("catalog")
                            or not isinstance(path, str) or not Path(path).is_absolute()):
                        raise ValueError("fitted EEF normalization requires a catalog-backed absolute episode_manifest")
                    expected, manifest_hash = parse_eef_train_manifest(json.loads(Path(path).read_text()))
                    if manifest_hash != provenance.get("manifest_sha256"):
                        raise ValueError("EEF normalization manifest hash disagrees with training selection")
                    manifest_sets.append({identity[0] for identity in expected})
            if action_padding_mask_mode == EEF8_SLOT_MASK:
                from juice.dataloader.trajectory.common.representation import validate_eef8_slot_source

                validate_eef8_slot_source(source["name"], resolved, require_state=bool(state_dim))
            normalize_action(torch.empty(0, width), torch.empty(0, width, dtype=torch.bool), bounds)
            contracts[source["name"]] = resolved
        except ValueError as error:
            raise ValueError(f"{source.get('name', 'trajectory')}: {error}") from error
    names = {source["name"] for source in sources}
    conversion_types = {(source.get("action_conversion") or {}).get("type") for source in sources}
    if "hwm_piper_ego_v1" in conversion_types and conversion_types != {"hwm_piper_ego_v1"}:
        raise ValueError("HWM ego actions cannot be mixed with fixed-frame or native action sources")
    if len(sources) > 1 and any((source.get("action_conversion") or {}).get("type") == "hwm_piper_tcp_v1"
                                and source["action_conversion"]["frame"] == "base" for source in sources):
        raise ValueError("multiple sources cannot share uncalibrated source-specific base coordinates")
    if any(selected != names for selected in manifest_sets):
        raise ValueError("EEF statistics manifest sources must match the selected training sources")
    if manifest_sets:
        if len(manifest_sets) != len(sources):
            raise ValueError("all selected sources must use the shared fitted EEF normalization")
        fitted = list(contracts.values())
        first = fitted[0]
        if any((item["provenance"]["manifest_sha256"], item["scale"], item["shift"], item["semantics"])
               != (first["provenance"]["manifest_sha256"], first["scale"], first["shift"], first["semantics"])
               for item in fitted[1:]):
            raise ValueError("selected sources disagree on shared EEF statistics")
    if camera_layouts is not None:
        camera_layouts.update({source["name"]: source["camera_layout"]
                               for source in sources if "camera_layout" in source})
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
    if getattr(cfg, "state_dim", 0):
        from juice.dataloader.trajectory.common.representation import state_semantics

        state = episode.observations.get("robot/state")
        state_mask = episode.observations.get("robot/state_valid")
        if (state is None or state_mask is None or state.ndim != 2
                or state.shape[0] != episode.ref.length or not 0 < state.shape[1] <= cfg.state_dim):
            raise ValueError("State-enabled training requires actual observed states within state_dim")
        state_bounds = sources[episode.ref.source].get("state_normalization")
        validate_normalization_contract(state_bounds, "hwm_affine", episode.metadata["state_fields"],
                                        state_semantics(episode.ref.source))
        normalize_action(torch.from_numpy(state), torch.from_numpy(state_mask), state_bounds)


def validate_dataset(dataset, cfg, *, check_episodes=True):
    from juice.utils.mosaic import MOSAIC_SIZE, SINGLE_TOP, T_MOSAIC, camera_contract

    if cfg.action_mode not in ("fixed", "padded") or cfg.action_representation != "continuous":
        raise ValueError("raw trajectory training requires fixed or padded continuous actions")
    if dataset.image_size != cfg.image_size:
        raise ValueError("trajectory and training image_size must agree")
    if (getattr(dataset, "camera_layout", SINGLE_TOP) != getattr(cfg, "camera_layout", SINGLE_TOP)
            or (getattr(cfg, "camera_layout", SINGLE_TOP) != SINGLE_TOP
                and tuple(dataset.cameras) != camera_contract(cfg.camera_layout, cfg.cameras)[1])):
        raise ValueError("trajectory and training camera layout/order must agree")
    source_layouts = getattr(dataset, "source_camera_layouts", {})
    if getattr(cfg, "source_camera_layouts", {}) and cfg.source_camera_layouts != source_layouts:
        raise ValueError("training source_camera_layouts must match the selected source declarations")
    if T_MOSAIC in source_layouts.values() and (cfg.image_space != "siglip2" or cfg.image_size != MOSAIC_SIZE):
        raise ValueError("t_mosaic_3view requires 224px SigLIP2")
    image_text_tasks = {"vqa_answer"}
    if cfg.mixed_streaming_image_text:
        image_text_tasks.update(CAPTION_TASKS)
    configured = {name for name in cfg.vla_tasks if name not in image_text_tasks}
    enabled = {name for name in configured if cfg.vla_tasks[name] > 0}
    if not enabled <= set(dataset.counts) <= configured:
        raise ValueError("vla_tasks must match generated trajectory tasks")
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
                or (weights[used] < 0).any() or not np.isfinite(weights[used]).all()):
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


class _PackWindowIndex:
    def __init__(self, dataset, task_weights):
        pack_paths = getattr(dataset.episodes, "episode_pack_paths", None)
        if pack_paths is None:
            raise ValueError("pack_block_v1 requires catalog-backed LMDB trajectories")
        paths = pack_paths()
        self.ends = np.asarray(dataset.ends, dtype=np.int64)
        self.starts = np.concatenate(([0], self.ends[:-1]))
        rules = np.asarray([rule for _, rule, _ in dataset.blocks], dtype=np.intp)
        unit = np.asarray([task_weights[rule.name] / max(1, dataset.counts.get(rule.name, 0))
                           for rule in dataset.rules])
        self.unit_weights = unit[rules]
        self.packs = tuple(dict.fromkeys(paths))
        pack_numbers = {path: position for position, path in enumerate(self.packs)}
        self.pack_ids = np.fromiter((pack_numbers[paths[episode]] for episode, _, _ in dataset.blocks),
                                    dtype=np.intp, count=len(dataset.blocks))

    def slot(self, slot, stride):
        firsts = self.starts + (slot - self.starts) % stride
        counts = (self.ends - firsts + stride - 1) // stride
        return firsts, counts

    def plan(self, slots, stride, capacity, seed):
        masses = np.stack([np.bincount(self.pack_ids, self.slot(slot, stride)[1] * self.unit_weights,
                                      minlength=len(self.packs)) for slot in slots])
        order = np.flatnonzero(masses.any(axis=0)).tolist()
        random.Random(seed).shuffle(order)
        if not order or not masses.any(axis=1).all():
            raise ValueError("pack_block_v1 has a worker without positive sampling mass")
        primary = self._layout(masses, order, capacity)
        layouts = [] if primary is None else [primary]
        if primary is None or len(primary[1]) > 1:
            shuffled = order.copy()
            random.Random(f"{seed}:regroup").shuffle(shuffled)
            if shuffled != order and (alternate := self._layout(masses, shuffled, capacity)) is not None:
                layouts.append(alternate)
        if not layouts:
            raise ValueError("rank_shared found no layout preserving worker sampling probabilities within this pack cap; "
                             "increase trajectory_active_packs or use worker_independent")
        return _PackWindowPlan(layouts, self.packs, seed)

    def _layout(self, masses, order, capacity):
        width = min(capacity, len(order))
        while True:
            offsets = np.arange(0, len(order), width)
            cdf = np.add.reduceat(masses[:, order], offsets, axis=1).cumsum(axis=1)
            cdf /= cdf[:, -1:]
            groups = tuple(tuple(order[start:start + width]) for start in offsets)
            if self._fits_shared_window(cdf, groups, capacity):
                group_ids = np.full(len(self.packs), -1, dtype=np.intp)
                group_ids[order] = np.repeat(np.arange(len(groups)), [len(group) for group in groups])
                return cdf, groups, group_ids
            if width == 1:
                return None
            width = max(1, width // 2)

    @staticmethod
    def _fits_shared_window(cdf, groups, capacity):
        """Check the union on every interval of the shared quantile, not a random subset."""
        if len(cdf) == 1 or sum(map(len, groups)) <= capacity:
            return True
        boundaries = np.unique(np.concatenate(([0.], cdf.ravel())))[:-1]
        choices = np.sort([np.searchsorted(row, boundaries, side="right") for row in cdf], axis=0)
        sizes = np.asarray([len(group) for group in groups])
        return bool(np.all(sizes[choices[0]] + (sizes[choices[1:]] * (choices[1:] != choices[:-1])).sum(axis=0)
                           <= capacity))


class _PackWindowPlan:
    def __init__(self, layouts, packs, seed):
        self.layouts, self.packs, self.seed = layouts, packs, seed
        self.regroup_windows = len(layouts[0][1])

    def window(self, number, worker):
        layout = (number // self.regroup_windows) % len(self.layouts)
        cdf, groups, _ = self.layouts[layout]
        quantile = random.Random(f"{self.seed}:{number}").random()
        selected = tuple(int(np.searchsorted(row, quantile, side="right")) for row in cdf)
        active = frozenset(str(self.packs[pack]) for group in set(selected) for pack in groups[group])
        return (layout, selected[worker]), active


class _PackSlotSampler:
    def __init__(self, index, plan, slot, worker, workers, stride, cfg, rng):
        self.index, self.slot = index, slot
        self.plan, self.rng, self.stride = plan, rng, stride
        self.shared = cfg.trajectory_pack_scope == "rank_shared"
        self.worker, self.workers = worker, workers
        self.batch_size, self.batches = cfg.micro_batch_size, cfg.trajectory_pack_window_batches
        self.stagger = worker * cfg.trajectory_pack_stagger_batches // max(1, workers - 1) if self.shared else 0
        self.number, self.layout = -1, -1

    def prepare_layout(self, layout):
        index = self.index
        firsts, counts = index.slot(self.slot, self.stride)
        _, groups, group_ids = self.plan.layouts[layout]
        group_by_block = group_ids[index.pack_ids]
        valid = np.flatnonzero((counts > 0) & (index.unit_weights > 0))
        order = valid[np.argsort(group_by_block[valid], kind="stable")]
        self.offsets = np.searchsorted(group_by_block[order], np.arange(len(groups) + 1))
        self.firsts, self.counts = firsts[order], counts[order]
        self.cumulative = np.cumsum(self.counts * index.unit_weights[order])
        self.layout = layout

    def rotate(self, sample_number):
        batch = sample_number // self.batch_size
        if self.shared:
            batch = max(0, batch * self.workers + self.worker - self.stagger)
        number = batch // self.batches
        if number == self.number:
            return None
        self.number = number
        (layout, group), active = self.plan.window(number, self.worker if self.shared else 0)
        if layout != self.layout:
            self.prepare_layout(layout)
        start, stop = map(int, self.offsets[group:group + 2])
        self.bounds = start, stop
        return active

    def sample(self):
        start, stop = self.bounds
        low = self.cumulative[start - 1] if start else 0.
        threshold = low + self.rng.random() * (self.cumulative[stop - 1] - low)
        position = bisect_right(self.cumulative, threshold, start, stop - 1)
        return int(self.firsts[position]) + self.stride * self.rng.randrange(int(self.counts[position]))


class TrajectoryStream(IterableDataset):
    def __init__(self, cfg, rank, world, resume_key, tokenizer=None, preparation=None, *, build_task_cache=False):
        if not 0 <= rank < world:
            raise ValueError("invalid trajectory distributed rank")
        def validate_sources():
            contracts = validate_training_sources(cfg.trajectory_config, cfg.action_normalization,
                                                   automatic_holdout=bool(cfg.validation_every),
                                                   action_padding_mask_mode=getattr(cfg, "action_padding_mask_mode", "none"),
                                                   state_dim=getattr(cfg, "state_dim", 0))
            if cfg.validation_every and any(
                isinstance(item.get("provenance"), dict)
                and item["provenance"].get("method") == "eef_train_xyz_q01_q99_rotvec_pi_gripper_v1"
                for item in contracts.values()
            ):
                raise ValueError("automatic trajectory holdout would leak fitted EEF statistics; use a separately held-out validation set")

        if preparation is None:
            validate_sources()
        else:
            preparation.checked(validate_sources)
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

        def factory(episodes, sources, rules, cameras, image_size, **layout_options):
            cache_path = None
            cache_preparation = preparation
            cache_root = getattr(cfg, "trajectory_task_cache_dir", None)
            explicit_index = next((source["task_index"] for source in sources.values() if "task_index" in source), None)
            if hasattr(episodes, "datasets") and (cache_root is not None or explicit_index is not None):
                from juice.dataloader.common.preparation import DataPreparation
                from juice.dataloader.trajectory.collection_task_cache import prepare_collection_task_index

                return prepare_collection_task_index(
                    episodes, sources, rules, cameras, image_size, cfg, tokenizer, preparation or DataPreparation(),
                    lambda episode: validate_episode(episode, cfg, sources, layouts),
                    text_filter if tokenizer is not None else None, build=build_task_cache, layouts=layouts,
                    **layout_options)
            if cache_root is not None or explicit_index is not None:
                from juice.dataloader.common.preparation import DataPreparation
                from juice.dataloader.trajectory.catalog import writable_output
                from juice.dataloader.trajectory.task_cache import index_path, read_index, write_index
                from juice.dataloader.common.trajectory_cache_io import read_once

                cache_preparation = preparation or DataPreparation()
                started = time.monotonic()
                cache_path = Path(read_once(cache_preparation, lambda: explicit_index or str(
                    index_path(cache_root, "abc-tasks"))))

                def load_cache():
                    if not cache_path.is_file():
                        return None, "missing"
                    try:
                        return read_index(cache_path, episodes, rules), None
                    except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, IndexError,
                            OverflowError, AttributeError) as error:
                        return None, f"{type(error).__name__}: {error}"

                cached, reason = read_once(cache_preparation, load_cache)
                reasons = list(cache_preparation.exchange(reason))
                if all(value is None for value in reasons):
                    dataset = TrajectoryTaskDataset(episodes, sources, rules, cameras, image_size,
                                                    _prepared_index=cached, **layout_options)
                    dataset._index_generation = "loaded_persisted_task_index"
                    if cache_preparation.rank == 0:
                        print(json.dumps({"event": "trajectory_task_cache", "status": "hit",
                                          "seconds": time.monotonic() - started, "path": str(cache_path)}), flush=True)
                    return dataset
                if not build_task_cache:
                    raise RuntimeError(f"trajectory task cache missing or invalid: {cache_path}; "
                                       f"reasons: {sorted(set(value for value in reasons if value))}; "
                                       "prepare it offline before training")
                cache_preparation.checked(lambda: writable_output(cache_path) if cache_preparation.rank == 0 else None)
                if cache_preparation.rank == 0:
                    print(json.dumps({"event": "trajectory_task_cache", "status": "miss",
                                      "reasons": sorted(set(value for value in reasons if value)),
                                      "seconds": time.monotonic() - started}), flush=True)
                cached = None
            dataset = TrajectoryTaskDataset(
                episodes, sources, rules, cameras, image_size,
                episode_validator=lambda episode: validate_episode(episode, cfg, sources, layouts),
                text_filter=text_filter if tokenizer is not None else None, preparation=preparation, **layout_options)
            if preparation is not None:
                all_layouts = list(preparation.exchange(layouts))
                for peer in all_layouts:
                    for name, layout in peer.items():
                        if layouts.setdefault(name, layout) != layout:
                            raise ValueError("native action layouts/semantics differ across preparation ranks")
            if cache_path is not None:
                cache_preparation.checked(lambda: validate_dataset(dataset, cfg, check_episodes=False))
                cache_preparation.checked(
                    lambda: write_index(cache_path, dataset) if cache_preparation.rank == 0 else None)
                if cache_preparation.rank == 0:
                    print(json.dumps({"event": "trajectory_task_cache", "status": "written",
                                      "seconds": time.monotonic() - started, "path": str(cache_path)}), flush=True)
            return dataset

        options = {"preparation": preparation} if preparation is not None else {}
        self.dataset = build_task_dataset(cfg.trajectory_config, dataset_factory=factory, **options)
        self.validation = None
        self.cfg, self.rank, self.world = cfg, rank, world
        self.seed = cfg.seed + resume_key * 7_368_787
        self._pack_index = self._pack_plan = None
        try:
            if cfg.train_only_without_validation and any(
                    source.get("validation_episodes") != [] and source.get("split_policy") != LOGICAL_EPISODE_SPLIT
                    for source in self.dataset.sources.values()):
                raise ValueError("training without validation requires a published val split or validation_episodes: [] for every source")
            if not cfg.validation_every and any(
                    source.get("validation_episodes")
                    or ((source.get("representations") or {}).get("xyz_stats") or {}).get("validation_episodes")
                    for source in self.dataset.sources.values()):
                raise ValueError("XYZ statistics require the matching held-out validation split")
            if cfg.trajectory_image_read_mode != "parallel":
                setter = getattr(self.dataset.episodes, "set_image_read_mode", None)
                if setter is None:
                    raise ValueError("trajectory image read experiments require catalog episodes")
                setter(cfg.trajectory_image_read_mode)
            if cfg.validation_every:
                from juice.training.validation import split_trajectory_holdout

                def split():
                    self.validation = split_trajectory_holdout(self.dataset, cfg)

                preparation.checked(split) if preparation is not None else split()
            validate_dataset(self.dataset, cfg, check_episodes=False)
            if len(self.dataset) < world * max(cfg.num_workers, 1):
                raise ValueError("fewer trajectory tasks than rank/worker slots")

            def build_proposal():
                if getattr(cfg, "trajectory_sampling", "global_random") == "pack_block_v1":
                    self._pack_index = _PackWindowIndex(self.dataset, cfg.vla_tasks)
                    if cfg.trajectory_pack_scope == "rank_shared":
                        workers = max(cfg.num_workers, 1)
                        self._pack_plan = self._pack_index.plan(range(rank * workers, (rank + 1) * workers),
                                                                world * workers, cfg.trajectory_active_packs,
                                                                self._pack_seed())
                    if not cfg.num_workers and self.validation is not None:
                        self.validation.dataset.episodes = self.dataset.episodes.validation_reader()
                    return None
                if cfg.num_workers > 1 and multiprocessing.get_context().get_start_method() == "fork":
                    return _SharedTaskProposal(self.dataset, cfg.vla_tasks, world * cfg.num_workers)
                return None

            self._sampling_proposal = preparation.checked(build_proposal) if preparation is not None else build_proposal()
        except BaseException:
            self.dataset.close()
            raise
        if rank == 0:
            print(json.dumps({"trajectory_tasks": self.dataset.summary()}, ensure_ascii=False), flush=True)

    def indices_for_slot(self, worker, workers):
        return range(self.rank * workers + worker, len(self.dataset), self.world * workers)

    def _pack_seed(self):
        return f"trajectory-pack-v1:{self.seed}:{self.rank}"

    def __getstate__(self):
        return {**self.__dict__, "_sampling_proposal": None}

    def __iter__(self):
        info = get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        indices = self.indices_for_slot(worker, workers)
        if not indices:
            raise ValueError("empty trajectory worker partition")
        worker_seed = self.seed + 104729 * (self.rank * workers + worker + 1)
        rng = random.Random(worker_seed)
        jitter = None
        options = self.cfg.trajectory_color_jitter
        if options is not None and options["prob"]:
            from juice.dataloader.trajectory.color_jitter import TrajectoryColorJitter

            jitter = TrajectoryColorJitter(options, seed=worker_seed)
        proposal = getattr(self, "_sampling_proposal", None)
        sampler = (_TaskSlotSampler(proposal, self.dataset, self.cfg.vla_tasks, indices, rng)
                   if proposal is not None and proposal.matches(self.dataset, self.cfg.vla_tasks, indices.step) else None)
        pack_sampler = None
        if getattr(self, "_pack_index", None) is not None:
            plan = self._pack_plan
            if plan is None:
                plan = self._pack_index.plan([indices.start], indices.step, self.cfg.trajectory_active_packs,
                                             f"{self._pack_seed()}:{worker}")
            pack_sampler = _PackSlotSampler(self._pack_index, plan, indices.start, worker, workers,
                                            indices.step, self.cfg, rng)
        elif sampler is None:
            firsts, counts, cumulative = task_partitions(self.dataset, self.cfg.vla_tasks, indices)
            partitions = range(len(firsts))
        try:
            sample_number = 0
            while True:
                enabled = self.cfg.data_profile_every > 0 and sample_number % self.cfg.data_profile_every == 0
                with sample_timings(enabled or self.cfg.profile_image_io, image_io=self.cfg.profile_image_io) as timings:
                    with data_phase("sample_select"):
                        if pack_sampler is not None:
                            active = pack_sampler.rotate(sample_number)
                            if active is not None:
                                self.dataset.episodes.retain_packs(active)
                            index = pack_sampler.sample()
                        elif sampler is None:
                            partition = rng.choices(partitions, cum_weights=cumulative, k=1)[0]
                            index = int(firsts[partition]) + indices.step * rng.randrange(int(counts[partition]))
                        else:
                            index = sampler.sample()
                    item = self.dataset[index]
                    if jitter is not None:
                        with data_phase("trajectory_color_jitter"):
                            jitter(item)
                    item["normalization"] = self.dataset.sources[item["source"]].get("normalization")
                attach_data_timings(item, timings, sampled=enabled, image_io=self.cfg.profile_image_io,
                                    worker=worker, sample_number=sample_number)
                sample_number += 1
                yield item
        finally:
            self.dataset.close()


def collate_tasks(items):
    return items


def configure_trajectory_nofile(target):
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft != resource.RLIM_INFINITY:
        desired = target if hard == resource.RLIM_INFINITY else min(target, hard)
        if desired > soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (desired, hard))
            soft = desired
    return soft, hard


def _use_file_system_sharing(_worker_id):
    torch.multiprocessing.set_sharing_strategy("file_system")


def trajectory_worker_init(cfg):
    if cfg.trajectory_worker_sharing_strategy == "file_system":
        return _use_file_system_sharing
    return None


class TokenizedTaskCollator:
    def __init__(self, cfg, tokenizer):
        if tokenizer is None:
            raise ValueError("worker tokenization requires the training tokenizer")
        self.cfg, self.tokenizer = cfg, tokenizer

    def __call__(self, items):
        tokens = prepare_task_tokens(items, self.cfg, self.tokenizer)
        result = {"items": items, "tokens": tokens}
        if self.cfg.mixed_worker_prepare:
            result["prepared"] = prepare_trajectory_batch(items, self.cfg, self.tokenizer, tokens, defer_pixels=True)
        return result


def make_trajectory_loader(cfg, rank, world, resume_key=0, tokenizer=None, preparation=None):
    stream = TrajectoryStream(cfg, rank, world, resume_key, tokenizer=tokenizer, preparation=preparation)
    return DataLoader(stream, batch_size=cfg.micro_batch_size, num_workers=cfg.num_workers,
                      collate_fn=TokenizedTaskCollator(cfg, tokenizer) if cfg.mixed_worker_tokenize else collate_tasks,
                      drop_last=True,
                      worker_init_fn=trajectory_worker_init(cfg),
                      persistent_workers=bool(cfg.num_workers and cfg.trajectory_persistent_workers),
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
def prepare_task_tokens(items, cfg, tokenizer):
    texts = ["" if item["task"] in NO_INSTRUCTION_TASKS or item["task"].startswith("caption_") else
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
                                truncation=any(items[row]["task"].startswith("caption_") for row in plan_rows),
                                return_tensors="pt")
        if plan_tokens["input_ids"].shape != (len(plans), cfg.text_canvas):
            raise ValueError("trajectory language_plan exceeds text_canvas; increase it explicitly")
        unknown_id = getattr(tokenizer, "unk_token_id", None)
        if unknown_id is not None and ((plan_tokens["input_ids"] == unknown_id) & plan_tokens["attention_mask"].bool()).any():
            raise ValueError("language_plan contains unknown tokens; the current text encoder/tokenizer cannot represent this target language")
        plan_batch = TextBatch.from_ids(plan_tokens["input_ids"], plan_tokens["attention_mask"])
    return {"text_batch": text_batch, "plan_batch": plan_batch, "plan_rows": plan_rows}


@torch.no_grad()
def prepare_trajectory_batch(items, cfg, tokenizer, tokens=None, *, defer_pixels=False):
    tokens = prepare_task_tokens(items, cfg, tokenizer) if tokens is None else tokens
    text_batch, plan_batch, plan_rows = tokens["text_batch"], tokens["plan_batch"], tokens["plan_rows"]
    if (text_batch.ids.shape != (len(items), cfg.text_canvas)
            or plan_rows != [row for row, item in enumerate(items) if "language_plan" in item["target"]]
            or (plan_batch is None) != (not plan_rows)
            or (plan_batch is not None and plan_batch.ids.shape != (len(plan_rows), cfg.text_canvas))):
        raise ValueError("prepared tokens do not match the trajectory microbatch")
    plan_positions = {row: position for position, row in enumerate(plan_rows)}
    image_placeholder = torch.zeros(256, IMAGE_SPACES[cfg.image_space].latent_dim)
    text_placeholder = torch.zeros(cfg.text_canvas, 512)
    compact = getattr(cfg, "mixed_compact_features", False)
    zero_features = {"V": image_placeholder, "L": text_placeholder} if compact else None
    records, current_pixels, future_pixels, future_rows, goal_rows = [], [], [], [], []
    for row, item in enumerate(items):
        name = item["task"]
        if name not in cfg.vla_tasks or cfg.vla_tasks[name] <= 0:
            raise ValueError("unconfigured explicit trajectory objective")
        current_views = item["condition"]["vision"]
        current_pixels.append(current_views if defer_pixels else tile_views(current_views))
        record = {"current_vision": image_placeholder, "instruction": text_placeholder,
                  "instruction_mask": text_batch.valid[row], "action_native_dim": len(item["action_fields"])}
        if getattr(cfg, "state_dim", 0) and "state" in item["condition"]:
            from juice.dataloader.trajectory.common.representation import state_semantics

            state = item["condition"]["state"]
            state_mask = item["condition"]["state_mask"]
            state_bounds = item.get("state_normalization")
            validate_normalization_contract(state_bounds, "hwm_affine",
                                            semantics=state_semantics(item["source"]))
            if not state_mask.any():
                raise ValueError("Trajectory anchor has no valid observed state")
            record.update(state=normalize_action(state[None], state_mask[None], state_bounds)[0],
                          state_mask=state_mask)
        elif getattr(cfg, "state_dim", 0) and item["task"] not in {"vqa_answer", *CAPTION_TASKS}:
            raise ValueError("State-enabled trajectory training requires actual anchor observations")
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
            future_views = visual_group["future_vision"]
            future_pixels.append(future_views if defer_pixels else tile_views(future_views))
            future_rows.append(row)
            goal_rows.append(is_goal)
        prepared = prepare_record(record, cfg, _known_finite=(image_placeholder, text_placeholder),
                                  _zero_features=zero_features)
        if name in ("caption_joint", "caption_t2i"):
            prepared["current_vision_mask"].zero_()
        prepared["task_ids"] = torch.tensor(list(TASKS).index(name), dtype=torch.long)
        if compact:
            for key in ("current_vision", "instruction", "V", "L", "goal_vision"):
                prepared.pop(key)
        records.append(prepared)
    result = {"encoded": default_collate(records), "text_batch": text_batch, "plan_batch": plan_batch,
              "plan_rows": plan_rows, "future_rows": future_rows, "goal_rows": goal_rows}
    if defer_pixels:
        result["current_views"], result["future_views"] = current_pixels, future_pixels
    else:
        result["current_pixels"] = torch.stack(current_pixels)
        result["future_pixels"] = torch.stack(future_pixels) if future_pixels else None
    if compact:
        result["feature_shapes"] = ((len(items), *image_placeholder.shape), (len(items), *text_placeholder.shape))
    return result


@torch.no_grad()
def encode_prepared_trajectory_batch(prepared, device, image_encoder, text_encoder, *, non_blocking=False,
                                     merge_vision=False, merge_text=False):
    device = torch.device(device)
    def move(value):
        return {key: move(item) for key, item in value.items()} if isinstance(value, dict) else value.to(device, non_blocking=non_blocking)
    encoded = move(prepared["encoded"])
    if "feature_shapes" in prepared:
        image_shape, text_shape = prepared["feature_shapes"]
        encoded["V"] = torch.zeros(image_shape, device=device)
        encoded["L"] = torch.zeros(text_shape, device=device)
        encoded["goal_vision"] = torch.zeros(image_shape, device=device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        current_pixels = prepared["current_pixels"].to(device, non_blocking=non_blocking)
        future_features = None
        if merge_vision and prepared["future_pixels"] is not None:
            future_pixels = prepared["future_pixels"].to(device, non_blocking=non_blocking)
            features = image_encoder(torch.cat((current_pixels, future_pixels)))
            encoded["current_vision"], future_features = features.split((len(current_pixels), len(future_pixels)))
        else:
            encoded["current_vision"] = image_encoder(current_pixels)
        text_batch = prepared["text_batch"].to(device, non_blocking=non_blocking)
        plan_features = None
        if merge_text and prepared["plan_batch"] is not None:
            plan_batch = prepared["plan_batch"].to(device, non_blocking=non_blocking)
            combined = TextBatch(*(torch.cat((current, target)) for current, target in zip(text_batch, plan_batch)))
            features = text_encoder.encode(combined, dtype=encoded["current_vision"].dtype)
            encoded["instruction"], plan_features = features.split((len(text_batch.ids), len(plan_batch.ids)))
        else:
            encoded["instruction"] = text_encoder.encode(text_batch, dtype=encoded["current_vision"].dtype)
        if prepared["plan_batch"] is not None:
            if plan_features is None:
                plan_features = text_encoder.encode(prepared["plan_batch"].to(device, non_blocking=non_blocking),
                                                    dtype=encoded["current_vision"].dtype)
            encoded["L"][prepared["plan_rows"]] = plan_features.float()
        if prepared["future_pixels"] is not None:
            if future_features is None:
                future_features = image_encoder(prepared["future_pixels"].to(device, non_blocking=non_blocking))
            for position, row in enumerate(prepared["future_rows"]):
                key = "goal_vision" if prepared["goal_rows"][position] else "V"
                encoded[key][row] = future_features[position].float()
    return encoded


@torch.no_grad()
def encode_trajectory_batch(items, cfg, device, image_encoder, text_encoder):
    prepared = prepare_trajectory_batch(items, cfg, text_encoder.tokenizer)
    return encode_prepared_trajectory_batch(prepared, device, image_encoder, text_encoder)
