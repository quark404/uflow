"""Opt-in bridge from regenerated raw trajectory tasks to existing VLA objectives."""

from bisect import bisect_right
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import replace
from functools import lru_cache
from itertools import count
import json
import math
import multiprocessing
import random
import resource
import sqlite3
import time
from pathlib import Path
from queue import SimpleQueue
from threading import local

import numpy as np
import torch
import yaml
from torch.nn import functional as functional
from torch.utils.data import DataLoader, IterableDataset, default_collate, get_worker_info

from juice.dataloader.trajectory import build_task_dataset
from juice.dataloader.trajectory.catalog import CatalogEpisodes, load_source_config
from juice.dataloader.common.profiling import attach_data_timings, data_phase, sample_timings
from juice.dataloader.trajectory.tasks import NO_INSTRUCTION_TASKS, TrajectoryTaskDataset
from juice.dataloader.trajectory.common.hwm import CorruptHWMImageError
from juice.dataloader.trajectory.common.language import require_english_text
from juice.dataloader.trajectory.common.normalization import normalize_action, normalization_parameters, validate_normalization_contract
from juice.dataloader.trajectory.common.publication import (
    LOGICAL_EPISODE_SPLIT, eef8_publication_contract, reject_published_xyz_stats,
)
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
                              action_padding_mask_mode="none", state_dim=0, sources=None):
    """Verify normalization and logical publication indexes before opening encoders or CUDA."""
    contracts, manifest_sets = {}, []
    if sources is None:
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
            representations = source.get("representations")
            if representation_adapter and representations is None:
                raise ValueError("Representation adapter requires explicit action/state coordinates")
            if isinstance(representations, dict) and "osc" in representations:
                if (conversion is not None or source.get("split_policy") != LOGICAL_EPISODE_SPLIT
                        or not source.get("publication_root")):
                    raise ValueError("OSC training requires a verified logical EEF8 publication")
                eef8_publication_contract(source)
                resolved = {**resolved, "representations": representations,
                            "state_normalization": source["state_normalization"]}
            elif representations is not None:
                from juice.dataloader.trajectory.common.conversion import validate_source_conversion
                from juice.dataloader.trajectory.common.representation import (
                    representation_normalization,
                )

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


def source_weighted_window_rates(dataset, task_weights, source_weights):
    """Allocate each source its requested mass, split over its eligible tasks."""
    episodes = dataset.episodes
    if source_weights.keys() != dataset.sources.keys():
        raise ValueError("trajectory_source_weights must match every source")
    names = [source.config["name"] for source in episodes.datasets] if hasattr(episodes, "datasets") else list(dataset.sources)
    block_count = len(dataset.blocks)
    episode_ids = np.fromiter((block[0] for block in dataset.blocks), dtype=np.intp, count=block_count)
    if hasattr(episodes, "datasets"):
        sources = np.searchsorted(episodes.ends, episode_ids, side="right")
    else:
        sources = np.asarray([names.index(episodes[index].ref.source) for index in episode_ids]
                             if len(names) > 1 else np.zeros(block_count), dtype=np.intp)
    rules = np.fromiter((block[1] for block in dataset.blocks), dtype=np.intp, count=block_count)
    rule_count = len(dataset.rules)
    groups = sources * rule_count + rules
    sizes = np.diff(dataset.ends, prepend=0)
    totals = np.bincount(groups, weights=sizes, minlength=len(names) * rule_count).reshape(len(names), rule_count)
    weights = np.asarray([task_weights[rule.name] for rule in dataset.rules], dtype=np.float64)
    available = (totals > 0) @ weights
    source_mass = np.asarray([source_weights[name] for name in names], dtype=np.float64)
    missing = [name for name, mass, requested in zip(names, available, source_mass) if mass == 0 and requested > 0]
    if missing:
        raise ValueError(f"weighted trajectory sources have no enabled task windows: {missing}")
    source_mass /= source_mass.max()
    per_source = np.divide(source_mass, available, out=np.zeros_like(source_mass), where=available > 0)
    return per_source[sources] * weights[rules] / totals[sources, rules]


def validate_weighted_slots(ends, rates, stride):
    starts = np.asarray([0, *ends[:-1]], dtype=np.int64)
    lengths = np.asarray(ends) - starts
    active = rates > 0
    if np.any(lengths[active] >= stride):
        return
    first = starts[active] % stride
    stop = first + lengths[active]
    covered = np.bincount(first, minlength=stride + 1) - np.bincount(
        np.minimum(stop, stride), minlength=stride + 1)
    wraps = stop[stop > stride] - stride
    covered[0] += len(wraps)
    covered -= np.bincount(wraps, minlength=stride + 1)
    if (covered[:-1].cumsum() == 0).any():
        raise ValueError("trajectory_source_weights leave rank/worker slots without positive windows; reduce workers")


def task_partitions(dataset, task_weights, indices, window_rates=None):
    ends = np.asarray(dataset.ends, dtype=np.int64)
    starts = np.empty_like(ends)
    starts[0], starts[1:] = 0, ends[:-1]
    firsts = starts + (indices.start - starts) % indices.step
    counts = (ends - firsts + indices.step - 1) // indices.step
    present = counts > 0
    firsts, counts = firsts[present], counts[present]
    if window_rates is None:
        rule_numbers = np.fromiter((block[1] for block in dataset.blocks), dtype=np.intp, count=len(ends))[present]
        rule_weights = np.asarray([task_weights[rule.name] for rule in dataset.rules], dtype=np.float64)
        rule_counts = np.asarray([dataset.counts.get(rule.name, 0) for rule in dataset.rules], dtype=np.float64)
        weights = counts * rule_weights[rule_numbers] / rule_counts[rule_numbers]
    else:
        weights = counts * window_rates[present]
    return firsts, counts, np.cumsum(weights)


class _SharedTaskProposal:
    def __init__(self, dataset, task_weights, stride, window_rates=None):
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
        self.window_rates = window_rates
        self.cumulative = np.cumsum(self.max_counts * weights[numbers] / counts[numbers] if window_rates is None
                                    else self.max_counts * window_rates)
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
            self.fallback = task_partitions(self.dataset, self.task_weights, self.indices, self.proposal.window_rates)
        firsts, counts, cumulative = self.fallback
        position = self.rng.choices(range(len(firsts)), cum_weights=cumulative, k=1)[0]
        return int(firsts[position]) + self.indices.step * self.rng.randrange(int(counts[position]))


def trajectory_text_filter(tokenizer, canvas):
    @lru_cache(maxsize=65536)
    def check(text):
        try:
            require_english_text(text, "trajectory text")
        except ValueError:
            return "language"
        tokens = tokenizer(text, add_special_tokens=True)["input_ids"]
        unknown = getattr(tokenizer, "unk_token_id", None)
        if unknown is not None and unknown in tokens:
            return "unknown_token"
        return "text_canvas" if len(tokens) > canvas else None

    return check


class TrajectoryStream(IterableDataset):
    _window_rates = None

    def __init__(self, cfg, rank, world, resume_key, tokenizer=None, preparation=None, *, build_task_cache=False,
                 verified=None, smoke=False):
        if not 0 <= rank < world:
            raise ValueError("invalid trajectory distributed rank")
        source_weights = getattr(cfg, "trajectory_source_weights", {})

        def validate_sources():
            sources = load_training_sources(cfg.trajectory_config)
            published = [source for source in sources if source.get("split_policy") == LOGICAL_EPISODE_SPLIT]
            use_published_val = bool(cfg.validation_every and published)
            if use_published_val and any(
                source.get("split_policy") != LOGICAL_EPISODE_SPLIT
                or "val" not in source["splits"]
                or (source.get("representations") or {}).get("action") != "eef8"
                for source in sources
            ):
                raise ValueError("published trajectory validation requires a logical EEF8 val split for every source")
            if source_weights and source_weights.keys() != {source["name"] for source in sources}:
                raise ValueError("trajectory_source_weights must match every source")
            automatic_holdout = bool(cfg.validation_every and not use_published_val)
            if getattr(cfg, "trajectory_val_task_cache_dir", None) and not use_published_val:
                raise ValueError("a validation task cache requires a published val split")
            contracts = validate_training_sources(cfg.trajectory_config, cfg.action_normalization,
                                                   automatic_holdout=automatic_holdout, sources=sources,
                                                   action_padding_mask_mode=getattr(cfg, "action_padding_mask_mode", "none"),
                                                   state_dim=getattr(cfg, "state_dim", 0))
            if automatic_holdout and any(
                isinstance(item.get("provenance"), dict)
                and item["provenance"].get("method") == "eef_train_xyz_q01_q99_rotvec_pi_gripper_v1"
                for item in contracts.values()
            ):
                raise ValueError("automatic trajectory holdout would leak fitted EEF statistics; use a separately held-out validation set")
            return use_published_val

        use_published_val = (True if verified is not None else
                             preparation.checked(validate_sources) if preparation is not None else validate_sources())
        layouts = {}

        text_filter = trajectory_text_filter(tokenizer, cfg.text_canvas) if tokenizer is not None else None

        def factory(episodes, sources, rules, cameras, image_size, *, cache_config=cfg, **layout_options):
            cache_path = None
            cache_preparation = preparation
            cache_root = getattr(cache_config, "trajectory_task_cache_dir", None)
            explicit_index = next((source["task_index"] for source in sources.values() if "task_index" in source), None)
            if hasattr(episodes, "datasets") and (cache_root is not None or explicit_index is not None):
                from juice.dataloader.common.preparation import DataPreparation
                from juice.dataloader.trajectory.collection_task_cache import prepare_collection_task_index

                return prepare_collection_task_index(
                    episodes, sources, rules, cameras, image_size, cache_config, tokenizer, preparation or DataPreparation(),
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
        self.dataset = (verified.trajectory("train", preparation, smoke=smoke) if verified is not None
                        else build_task_dataset(cfg.trajectory_config, dataset_factory=factory, **options))
        self.validation = None
        self.cfg, self.rank, self.world = cfg, rank, world
        self.seed = cfg.seed + resume_key * 7_368_787
        try:
            if cfg.train_only_without_validation and any(
                    source.get("validation_episodes") != [] and source.get("split_policy") != LOGICAL_EPISODE_SPLIT
                    for source in self.dataset.sources.values()):
                raise ValueError("training without validation requires a published val split or validation_episodes: [] for every source")
            if verified is None and not cfg.validation_every and any(
                    source.get("validation_episodes")
                    or ((source.get("representations") or {}).get("xyz_stats") or {}).get("validation_episodes")
                    for source in self.dataset.sources.values()):
                raise ValueError("XYZ statistics require the matching held-out validation split")
            if cfg.trajectory_image_read_mode != "parallel":
                setter = getattr(self.dataset.episodes, "set_image_read_mode", None)
                if setter is None:
                    raise ValueError("trajectory image read experiments require catalog episodes")
                setter(cfg.trajectory_image_read_mode)
            if verified is not None:
                if cfg.validation_every:
                    self.validation = verified.trajectory("val", preparation, smoke=smoke)
            elif use_published_val:
                from juice.training.validation import published_trajectory_validation

                def val_factory(episodes, sources, rules, cameras, image_size, **layout_options):
                    if val_root := getattr(cfg, "trajectory_val_task_cache_dir", None):
                        return factory(episodes, sources, rules, cameras, image_size,
                                       cache_config=replace(cfg, trajectory_task_cache_dir=val_root),
                                       **layout_options)
                    return TrajectoryTaskDataset(
                        episodes, sources, rules, cameras, image_size,
                        episode_validator=lambda episode: validate_episode(episode, cfg, sources, layouts),
                        text_filter=text_filter if tokenizer is not None else None, preparation=preparation,
                        **layout_options)

                val = build_task_dataset(cfg.trajectory_config, allowed_split="val",
                                         dataset_factory=val_factory, **options)
                try:
                    def select_val():
                        return published_trajectory_validation(val, cfg)

                    self.validation = preparation.checked(select_val) if preparation is not None else select_val()
                except BaseException:
                    val.close()
                    raise
            elif cfg.validation_every:
                from juice.training.validation import split_trajectory_holdout

                def split():
                    self.validation = split_trajectory_holdout(self.dataset, cfg)

                preparation.checked(split) if preparation is not None else split()
            if not smoke:
                validate_dataset(self.dataset, cfg, check_episodes=False)
            if len(self.dataset) < world * max(cfg.num_workers, 1):
                raise ValueError("fewer trajectory tasks than rank/worker slots")

            if source_weights:
                self._window_rates = source_weighted_window_rates(self.dataset, cfg.vla_tasks, source_weights)
                validate_weighted_slots(self.dataset.ends, self._window_rates, world * max(cfg.num_workers, 1))

            def build_proposal():
                if cfg.num_workers > 1 and multiprocessing.get_context().get_start_method() == "fork":
                    return _SharedTaskProposal(self.dataset, cfg.vla_tasks, world * cfg.num_workers, self._window_rates)
                return None

            self._sampling_proposal = preparation.checked(build_proposal) if preparation is not None else build_proposal()
        except BaseException:
            self.dataset.close()
            if self.validation is not None:
                self.validation.close()
            raise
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
        if sampler is None:
            firsts, counts, cumulative = task_partitions(self.dataset, self.cfg.vla_tasks, indices, self._window_rates)
            partitions = range(len(firsts))

        def draw():
            if sampler is not None:
                return sampler.sample()
            partition = rng.choices(partitions, cum_weights=cumulative, k=1)[0]
            return int(firsts[partition]) + indices.step * rng.randrange(int(counts[partition]))

        def read(dataset, sample_number, index=None):
            enabled = self.cfg.data_profile_every > 0 and sample_number % self.cfg.data_profile_every == 0
            with sample_timings(enabled or self.cfg.profile_image_io, image_io=self.cfg.profile_image_io) as timings:
                if index is None:
                    with data_phase("sample_select"):
                        index = draw()
                item = dataset[index]
            return item, timings, enabled

        def finish(sample_number, item, timings, enabled):
            if jitter is not None:
                with sample_timings(timings is not None) as jitter_timings, data_phase("trajectory_color_jitter"):
                    jitter(item)
                if timings is not None:
                    timings.update(trajectory_color_jitter_seconds=jitter_timings["trajectory_color_jitter_seconds"])
                    timings["sample_total_seconds"] += jitter_timings["sample_total_seconds"]
            item["normalization"] = self.dataset.sources[item["source"]].get("normalization")
            attach_data_timings(item, timings, sampled=enabled, image_io=self.cfg.profile_image_io,
                                worker=worker, sample_number=sample_number)
            return item

        def next_valid(sample_number, read_candidate):
            for attempt in range(9):
                try:
                    return read_candidate(sample_number)
                except CorruptHWMImageError as error:
                    if attempt == 8:
                        raise RuntimeError(f"9 consecutive unreadable HWM samples: {error}") from error

        try:
            threads = self.cfg.trajectory_io_threads
            if not threads:
                def read_serial(number):
                    return read(self.dataset, number)

                for sample_number in count():
                    yield finish(sample_number, *next_valid(sample_number, read_serial))
                return

            with ExitStack() as stack:
                readers, state = SimpleQueue(), local()
                for _ in range(threads):
                    readers.put(stack.enter_context(closing(self.dataset.thread_reader())))

                def init_reader():
                    state.dataset = readers.get_nowait()

                def read_thread(sample_number, index):
                    return read(state.dataset, sample_number, index)

                pool = ThreadPoolExecutor(max_workers=threads, initializer=init_reader, thread_name_prefix="trajectory-io")
                stack.callback(pool.shutdown, wait=True, cancel_futures=True)
                numbers = count()

                def submit():
                    return pool.submit(read_thread, next(numbers), draw())

                pending = deque(submit() for _ in range(2 * threads))

                def read_pending(_):
                    try:
                        return pending.popleft().result()
                    finally:
                        pending.append(submit())

                for sample_number in count():
                    yield finish(sample_number, *next_valid(sample_number, read_pending))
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


def make_trajectory_loader(cfg, rank, world, resume_key=0, tokenizer=None, preparation=None, *, verified=None, smoke=False):
    stream = TrajectoryStream(cfg, rank, world, resume_key, tokenizer=tokenizer, preparation=preparation,
                              verified=verified, smoke=smoke)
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


def stack_trajectory_pixels(frames):
    """Keep homogeneous single-view pixels in uint8 until they reach the encoder device."""
    shape = frames[0].shape
    if (len(shape) == 4 and shape[:2] == (1, 3) and shape[-2] and shape[-1]
            and torch.get_default_device().type == "cpu" and torch.get_default_dtype() == torch.float32
            and all(frame.shape == shape and frame.dtype == torch.uint8 and frame.device.type == "cpu"
                    for frame in frames)):
        return torch.stack([frame[0] for frame in frames])
    return torch.stack([tile_views(frame) for frame in frames])


@torch.no_grad()
def prepare_task_tokens(items, cfg, tokenizer):
    texts = []
    for item in items:
        if item["task"] in NO_INSTRUCTION_TASKS or item["task"].startswith("caption_"):
            texts.append("")
            continue
        condition = item["condition"]
        instruction = require_english_text(condition["instruction"], "trajectory instruction")
        if camera := condition.get("camera_prompt"):
            instruction = f"{instruction}\n{camera}"
        texts.append(instruction)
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
    plan_positions = {row: position for position, row in enumerate(plan_rows)}
    image_placeholder = torch.zeros(256, IMAGE_SPACES[cfg.image_space].latent_dim)
    text_placeholder = torch.zeros(cfg.text_canvas, 512)
    compact = getattr(cfg, "mixed_compact_features", False)
    zero_features = {"V": image_placeholder, "L": text_placeholder} if compact else None
    records, current_pixels, future_pixels, future_rows, goal_rows = [], [], [], [], []
    for row, item in enumerate(items):
        frame = item.get("coordinate_frame", "base")
        if frame != "base" and (
                (("action" in item["condition"] or "action" in item["target"])
                 and (item.get("normalization") or {}).get("coordinate_frame") != frame)
                or ("state" in item["condition"]
                    and (item.get("state_normalization") or {}).get("coordinate_frame") != frame)):
            raise ValueError("camera-frame training requires matching action and state normalization statistics")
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
                                  _zero_features=zero_features, _trajectory_source=item["source"])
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

    def pixels_on_device(key):
        """A device divisor keeps CUDA on true division, not scalar reciprocal multiplication."""
        pixels = prepared[key].to(device, non_blocking=non_blocking)
        if pixels.dtype == torch.uint8:
            pixels = pixels.to(torch.float32)
            pixels.div_(pixels.new_full((), 255.0))
            if prepared["signed_pixels"]:
                pixels.mul_(2).sub_(1)
        return pixels

    encoded = move(prepared["encoded"])
    if "feature_shapes" in prepared:
        image_shape, text_shape = prepared["feature_shapes"]
        encoded["V"] = torch.zeros(image_shape, device=device)
        encoded["L"] = torch.zeros(text_shape, device=device)
        encoded["goal_vision"] = torch.zeros(image_shape, device=device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        current_pixels = pixels_on_device("current_pixels")
        future_features = None
        if merge_vision and prepared["future_pixels"] is not None:
            future_pixels = pixels_on_device("future_pixels")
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
                future_features = image_encoder(pixels_on_device("future_pixels"))
            for position, row in enumerate(prepared["future_rows"]):
                key = "goal_vision" if prepared["goal_rows"][position] else "V"
                encoded[key][row] = future_features[position].float()
    return encoded


@torch.no_grad()
def encode_trajectory_batch(items, cfg, device, image_encoder, text_encoder):
    prepared = prepare_trajectory_batch(items, cfg, text_encoder.tokenizer)
    return encode_prepared_trajectory_batch(prepared, device, image_encoder, text_encoder)
