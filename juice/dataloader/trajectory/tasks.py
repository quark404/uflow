"""Regenerate compact task indexes at loader construction; decode images on demand."""

from collections import Counter, defaultdict
from bisect import bisect_right
from contextlib import ExitStack
from copy import copy, deepcopy
from dataclasses import dataclass
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import ImageOps
import torch
from torch.utils.data import Dataset
import yaml

from juice.dataloader.trajectory.abc130k import dataset as abc130k
from juice.dataloader.trajectory.common import hwm
from juice.dataloader.trajectory.common.schema import EpisodeWindow, episode_identity, episode_public_id, make_adapter
from juice.dataloader.trajectory.common.language import require_english_text
from juice.dataloader.trajectory.conditioning.language import build_language_conditioning
from juice.dataloader.common.preparation import trajectory_chunks
from juice.dataloader.common.profiling import data_phase
from juice.utils.mosaic import MOSAIC_SIZE, SINGLE_TOP, T_MOSAIC, camera_contract, t_mosaic


LANGUAGE_TASKS = frozenset(("joint_la", "joint_lv", "joint_lva"))
NO_INSTRUCTION_TASKS = frozenset(("world_model_no_language",))
WORLD_MODEL_TASKS = frozenset(("world_model", "world_model_no_language"))
SUPPORTED_TASKS = frozenset(("action_policy", "goal_prediction", "inverse_dynamics", "joint_va")) | LANGUAGE_TASKS | WORLD_MODEL_TASKS


def segment_anchors(anchors, segments, horizon):
    for segment in segments:
        stop = segment.end_step_exclusive - horizon
        if isinstance(anchors, range):
            start = max(anchors.start, segment.start_step)
            start += (anchors.start - start) % anchors.step
            selected = range(start, min(anchors.stop, stop), anchors.step)
        else:
            selected = np.asarray(anchors, dtype=np.int64)
            selected = selected[(selected >= segment.start_step) & (selected < stop)]
        if len(selected):
            yield selected


def exclude_anchors(anchors, rejected):
    if not rejected:
        yield anchors
    elif isinstance(anchors, range):
        start = anchors.start
        for value in sorted(item for item in rejected if item in anchors):
            if start < value:
                yield range(start, value, anchors.step)
            start = value + anchors.step
        if start < anchors.stop:
            yield range(start, anchors.stop, anchors.step)
    else:
        selected = np.asarray([value for value in anchors if value not in rejected], dtype=np.int64)
        if len(selected):
            yield selected


def align_eef8_window(actions, valid, anchor):
    """Keep each arm on the quaternion branch of its observed anchor."""
    aligned = actions.copy()
    for offset in range(0, actions.shape[1], 8):
        quat = slice(offset + 3, offset + 7)
        previous = anchor[0][quat] if anchor is not None and anchor[1][quat].all() else None
        for step in np.flatnonzero(valid[:, offset:offset + 8].all(axis=1)):
            current = aligned[step, quat]
            if previous is not None and np.dot(previous, current) < 0:
                current *= -1
            previous = current
    return aligned


@dataclass(frozen=True)
class TaskRule:
    name: str
    horizon: int = 16
    anchor_stride: int = 1
    tail: str = "drop"
    require_success: bool = False

    def __post_init__(self):
        if self.name not in SUPPORTED_TASKS:
            raise ValueError(f"unknown trajectory task: {self.name}")
        if any(type(value) is not int or value < 1 for value in (self.horizon, self.anchor_stride)):
            raise ValueError("horizon and anchor_stride must be positive integers")
        if self.tail not in ("drop", "pad") or type(self.require_success) is not bool:
            raise ValueError("invalid tail policy or success requirement")
        if self.name in LANGUAGE_TASKS and self.tail != "drop":
            raise ValueError("language joint tasks require complete same-segment windows and tail=drop")

    @property
    def uses_action(self):
        return self.name not in ("goal_prediction", "joint_lv")

    @property
    def uses_future(self):
        return self.name not in ("action_policy", "joint_la")


def bad_window_anchors(rule, length, action_bad_frames, state_bad_frames, all_bad_frames):
    rejected = set(state_bad_frames) | all_bad_frames
    if rule.uses_action:
        for step in set(action_bad_frames) | all_bad_frames:
            rejected.update(range(max(0, step - rule.horizon), step))
    if rule.uses_future and not rule.uses_action and rule.name != "goal_prediction":
        for step in all_bad_frames:
            if step == length - 1 and rule.tail == "pad":
                rejected.update(range(max(0, step - rule.horizon), step))
            elif step >= rule.horizon:
                rejected.add(step - rule.horizon)
    return rejected


@dataclass(frozen=True)
class TaskRef:
    episode: int
    rule: int
    anchor: int
    target_step: int | None
    action_steps: tuple[int, ...]


class TrajectoryTaskDataset(Dataset):
    def __init__(self, episodes, sources, rules, cameras, image_size=224, *, episode_validator=None, text_filter=None,
                 preparation=None, _allow_empty=False, _prepared_index=None, camera_layout=SINGLE_TOP,
                 camera_lookup=None, camera_prompt=None, target_frame="base", conditioning_mode="raw",
                 conditioning_formatter=None, R_cam_to_canonical_base=None):
        if type(image_size) is not int or image_size < 1:
            raise ValueError("image_size must be positive")
        if not rules or len({rule.name for rule in rules}) != len(rules):
            raise ValueError("task names must be distinct and nonempty")
        self.episodes, self.sources, self.rules = episodes, sources, rules
        self.image_size = image_size
        self.cameras = tuple(cameras)
        self.camera_layout = camera_layout
        self.camera_lookup, self.camera_prompt = camera_lookup, camera_prompt
        self.target_frame, self.conditioning_mode = target_frame, conditioning_mode
        self.conditioning_formatter, self.R_cam_to_canonical_base = conditioning_formatter, R_cam_to_canonical_base
        self.source_camera_layouts = {name: source["camera_layout"] for name, source in sources.items()
                                      if "camera_layout" in source}
        if camera_layout != SINGLE_TOP:
            camera_contract(camera_layout, self.cameras)
        if T_MOSAIC in (camera_layout, *self.source_camera_layouts.values()):
            if image_size != MOSAIC_SIZE:
                raise ValueError("t_mosaic_3view requires image_size=224")
        if not self.cameras or len(set(self.cameras)) != len(self.cameras):
            raise ValueError("select distinct cameras explicitly")
        self.blocks, self.ends = [], []
        self.episode_lengths = []
        self.language_identities = []
        self.episode_contexts = []
        self.prepared_packs = defaultdict(set)
        self.counts = Counter()
        self.filtered_counts = Counter()
        self.source_counts = Counter()
        self.adapters = {}
        self.pid = os.getpid()
        if _prepared_index is not None:
            self.__dict__.update(_prepared_index)
            return
        if preparation is not None and (preparation.world > 1 or preparation.io_threads > 1):
            self._prepare_distributed(preparation, episode_validator, text_filter)
            if not self.ends and not _allow_empty:
                raise ValueError("no eligible trajectory tasks after boundary/validity filtering")
            return
        has_instruction_tasks = any(rule.name not in NO_INSTRUCTION_TASKS for rule in rules)
        seen = set()
        for episode_number, episode in enumerate(episodes):
            episode.validate()
            if episode_validator is not None:
                episode_validator(episode)
            instruction_reason = text_filter(episode.instruction) if text_filter is not None and has_instruction_tasks else None
            if text_filter is None and has_instruction_tasks:
                require_english_text(episode.instruction, "trajectory instruction")
                for segment in episode.language_segments:
                    if segment.language != "en":
                        raise ValueError("trajectory language segments must be English")
                    for text in (segment.text, *segment.variants):
                        require_english_text(text, "trajectory language_plan")
            self.source_counts[episode.ref.source] += 1
            self.prepared_packs[episode.ref.source].add(episode.ref.path)
            self.episode_lengths.append(episode.ref.length)
            self.language_identities.append(())
            report = episode.metadata.get("language_annotation", {})
            context = None
            if sources[episode.ref.source]["adapter"] == "abc130k_lmdb" and report.get("status") != "rejected":
                context = deepcopy({"reference": episode.ref, "instruction": episode.instruction,
                                    "cameras": episode.cameras, "metadata": episode.metadata,
                                    "language_segments": episode.language_segments})
                if episode.camera is not None:
                    context["camera"] = deepcopy(episode.camera)
                if episode.extras:
                    context["extras"] = deepcopy(episode.extras)
            self.episode_contexts.append(context)
            identity = episode_identity(episode.ref, sources[episode.ref.source])
            if identity in seen:
                raise ValueError(f"duplicate selected episode: {identity}")
            seen.add(identity)
            _, required = self.camera_selection(episode.ref.source)
            if not set(required) <= set(episode.cameras):
                raise ValueError(f"requested camera is absent in {identity}")
            selected = [episode.cameras.index(camera) for camera in required]
            frame_valid = episode.frame_valid[:, selected].all(axis=1)
            length = episode.ref.length
            complete_frames = bool(frame_valid.all())
            complete_actions = bool(episode.action_targets.shape[1] and episode.action_valid.all())
            action_bad_frames = episode.metadata.get("action_bad_frames", ())
            state_bad_frames = episode.metadata.get("state_bad_frames", ())
            all_bad_frames = set(episode.metadata.get("all_bad_frames", ()))
            for rule_number, rule in enumerate(rules):
                anchors = []
                if rule.require_success and episode.success is not True:
                    continue
                if rule.name == "goal_prediction" and length - 1 in all_bad_frames:
                    continue
                if complete_frames and (rule.name in ("goal_prediction", "joint_lv") or complete_actions):
                    stop = length - 1 if rule.name == "goal_prediction" or rule.tail == "pad" else max(0, length - rule.horizon)
                    anchors = range(0, stop, rule.anchor_stride)
                for anchor in (() if isinstance(anchors, range) else range(0, length - 1, rule.anchor_stride)):
                    if not frame_valid[anchor]:
                        continue
                    if rule.name == "goal_prediction":
                        if frame_valid[-1]:
                            anchors.append(anchor)
                        continue
                    stop = min(anchor + rule.horizon + 1, length)
                    if rule.tail == "drop" and stop - anchor - 1 != rule.horizon:
                        continue
                    validity = episode.action_valid[anchor + 1:stop]
                    if rule.uses_action and not validity.any():
                        continue
                    if rule.uses_future and not frame_valid[stop - 1]:
                        continue
                    if rule.name in WORLD_MODEL_TASKS and not validity.all():
                        continue
                    anchors.append(anchor)
                rejected = set()
                conversion = sources[episode.ref.source].get("action_conversion") or {}
                shard = episode.metadata.get("num_steps_per_shard")
                if conversion.get("type") == "hwm_piper_ego_v1" and shard and rule.name not in ("goal_prediction", "joint_lv"):
                    if rule.horizon > shard:
                        raise ValueError("HWM ego horizon cannot exceed a metadata shard")
                    # HWM does not load the next shard when remaining == pred_steps.
                    selected = anchors if isinstance(anchors, range) else set(anchors)
                    affected = [a for a in range(shard - rule.horizon, length - rule.horizon, shard)
                                if a in selected]
                    rejected = {a for a in affected if rule.name in WORLD_MODEL_TASKS
                                or not episode.action_valid[a + 1:a + rule.horizon].any()}
                if sources[episode.ref.source].get("state_normalization") is not None:
                    state = episode.observations["robot/state"]
                    state_mask = episode.observations["robot/state_valid"]
                    if state.ndim != 2 or state.shape[0] != length or state_mask.shape != state.shape:
                        raise ValueError("Observed states and masks must align with episode frames")
                    rejected.update(np.flatnonzero(~(state_mask & np.isfinite(state)).all(axis=1)).tolist())
                if action_bad_frames or state_bad_frames or all_bad_frames:
                    rejected.update(bad_window_anchors(rule, length, action_bad_frames, state_bad_frames, all_bad_frames))
                groups = segment_anchors(anchors, episode.language_segments, rule.horizon) if rule.name in LANGUAGE_TASKS else [anchors]
                groups = (part for group in groups for part in exclude_anchors(group, rejected))
                for group in groups:
                    if len(group):
                        reason = None if rule.name in NO_INSTRUCTION_TASKS else instruction_reason
                        if reason is None and text_filter is not None and rule.name in LANGUAGE_TASKS:
                            segment = next(segment for segment in episode.language_segments
                                           if segment.start_step <= group[0] < group[-1] + rule.horizon < segment.end_step_exclusive)
                            reason = text_filter(segment.text) if segment.language == "en" else "language"
                        if reason is not None:
                            self.filtered_counts[reason] += len(group)
                            continue
                        self.blocks.append((episode_number, rule_number, group if isinstance(group, range) else np.asarray(group, dtype=np.int64)))
                        self.ends.append((self.ends[-1] if self.ends else 0) + len(group))
                        self.counts[rule.name] += len(group)
        if not self.ends and not _allow_empty:
            raise ValueError("no eligible trajectory tasks after boundary/validity filtering")

    def _prepare_distributed(self, preparation, episode_validator, text_filter):
        preparation.agree((len(self.episodes), self.sources, self.rules, self.cameras, self.image_size, self.camera_layout,
                           getattr(self.episodes, "config_signature", None)))

        def prepare_chunk(bounds):
            if hasattr(self.episodes, "read_many"):
                episodes = self.episodes.read_many(range(*bounds), workers=preparation.io_threads,
                                                  readahead=preparation.io_readahead)
            else:
                episodes = [self.episodes[index] for index in range(*bounds)]
            chunk = TrajectoryTaskDataset(episodes, self.sources, self.rules, self.cameras, self.image_size,
                                          episode_validator=episode_validator, text_filter=text_filter,
                                          _allow_empty=True, camera_layout=self.camera_layout)
            return {"blocks": chunk.blocks, "lengths": chunk.episode_lengths, "language": chunk.language_identities,
                    "contexts": chunk.episode_contexts,
                    "packs": dict(chunk.prepared_packs),
                    "counts": chunk.counts, "filtered": chunk.filtered_counts, "sources": chunk.source_counts,
                    "identities": [episode_identity(episode.ref, self.sources[episode.ref.source]) for episode in episodes]}

        seen = set()
        started = last_reported = time.monotonic()
        lengths = getattr(self.episodes, "lengths", None)
        if lengths is not None and len(lengths) != len(self.episodes):
            raise ValueError("preparation lengths must match the selected episodes")
        jobs = trajectory_chunks(lengths) if lengths is not None else (
            (start, min(start + 32, len(self.episodes))) for start in range(0, len(self.episodes), 32))
        for (start, stop), chunk in preparation.map(prepare_chunk, jobs):
            for identity in chunk["identities"]:
                if identity in seen:
                    raise ValueError(f"duplicate selected episode: {identity}")
                seen.add(identity)
            for episode_number, rule_number, anchors in chunk["blocks"]:
                self.blocks.append((start + episode_number, rule_number, anchors))
                self.ends.append((self.ends[-1] if self.ends else 0) + len(anchors))
            self.episode_lengths.extend(chunk["lengths"])
            self.language_identities.extend(chunk["language"])
            self.episode_contexts.extend(chunk["contexts"])
            for source, paths in chunk["packs"].items():
                self.prepared_packs[source].update(paths)
            self.counts.update(chunk["counts"])
            self.filtered_counts.update(chunk["filtered"])
            self.source_counts.update(chunk["sources"])
            if preparation.rank == 0 and time.monotonic() - last_reported >= 30:
                print(json.dumps({"event": "preparing_trajectory_tasks", "episodes_seen": stop,
                                  "episodes_total": len(self.episodes), "preparation_ranks": preparation.worker_ranks,
                                  "seconds": time.monotonic() - started}), flush=True)
                last_reported = time.monotonic()

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def task_reference(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        block = bisect_right(self.ends, index)
        episode_number, rule_number, anchors = self.blocks[block]
        anchor = int(anchors[index - (self.ends[block - 1] if block else 0)])
        rule = self.rules[rule_number]
        length = self.episode_lengths[episode_number]
        if rule.name == "goal_prediction":
            return TaskRef(episode_number, rule_number, anchor, length - 1, ())
        steps = (tuple(step if step < length else -1 for step in range(anchor + 1, anchor + 1 + rule.horizon))
                 if rule.uses_action else ())
        target = min(anchor + rule.horizon, length - 1) if rule.uses_future else None
        return TaskRef(episode_number, rule_number, anchor, target, steps)

    def _adapter(self, source_name):
        if self.pid != os.getpid():
            self.close()
            self.pid = os.getpid()
        if source_name not in self.adapters:
            for adapter in self.adapters.values():
                adapter.close()
            self.adapters.clear()
            self.adapters[source_name] = make_adapter(self.sources[source_name]["adapter"], self.sources[source_name])
        return self.adapters[source_name]

    def camera_selection(self, source):
        if source in self.source_camera_layouts:
            return camera_contract(self.source_camera_layouts[source])
        return self.camera_layout, self.cameras

    def vision(self, episode_number, step, *, image=None, available_cameras=None, source=None):
        if image is not None:
            with data_phase("image_resize"), ImageOps.pad(image, (self.image_size, self.image_size)) as resized:
                return torch.from_numpy(np.array(resized, copy=True)).permute(2, 0, 1)[None]
        if hasattr(self.episodes, "read_image"):
            read_image = lambda camera: self.episodes.read_image(episode_number, step, camera)
        else:
            episode = self.episodes[episode_number]
            adapter = self._adapter(episode.ref.source)
            read_image = lambda camera: adapter.read_image(episode.ref, step, camera)
        if source is None and self.source_camera_layouts:
            source = (self.episodes.descriptor(episode_number)[0] if hasattr(self.episodes, "descriptor")
                      else self.episodes[episode_number].ref).source
        layout, cameras = self.camera_selection(source)
        if layout == T_MOSAIC:
            if available_cameras is None:
                available_cameras = self.episodes[episode_number].cameras
            if not set(cameras) <= set(available_cameras):
                raise ValueError("t_mosaic_3view requires top, left_wrist and right_wrist camera slots")
            with ExitStack() as stack:
                with data_phase("trajectory_image_read_decode"):
                    if hasattr(self.episodes, "read_views"):
                        views = self.episodes.read_views(episode_number, step, cameras)
                        for view in views.values():
                            stack.enter_context(view)
                    else:
                        views = {camera: stack.enter_context(read_image(camera)) for camera in cameras}
                with data_phase("image_resize"):
                    return torch.from_numpy(t_mosaic(views)).permute(2, 0, 1)[None]
        views = []
        for camera in cameras:
            with data_phase("trajectory_image_read_decode"):
                image = read_image(camera)
            with image:
                with data_phase("image_resize"), ImageOps.pad(image, (self.image_size, self.image_size)) as resized:
                    views.append(torch.from_numpy(np.array(resized, copy=True)).permute(2, 0, 1))
        return torch.stack(views)

    def __getitem__(self, index):
        with data_phase("task_resolve"):
            reference = self.task_reference(index)
        future_vision = None
        images = None
        if hasattr(self.episodes, "read_window_and_images") and len(self.cameras) == 1:
            source_ref = self.episodes.descriptor(reference.episode)[0] if self.source_camera_layouts else None
            use_single_read = source_ref is None or self.camera_selection(source_ref.source)[0] == SINGLE_TOP
        else:
            use_single_read = False
        if use_single_read:
            image_steps = ((reference.anchor, reference.target_step) if reference.target_step is not None
                           else (reference.anchor,))
            episode, images = self.episodes.read_window_and_images(
                reference.episode, reference.action_steps, image_steps, self.cameras[0], anchor=reference.anchor)
        else:
            with data_phase("trajectory_window"):
                if hasattr(self.episodes, "read_window"):
                    has_ego = any((source.get("action_conversion") or {}).get("type") == "hwm_piper_ego_v1"
                                  for source in self.sources.values())
                    source_episode = self.episodes.descriptor(reference.episode)[0] if has_ego else None
                    conversion = (self.sources[source_episode.source].get("action_conversion") or {}) if has_ego else {}
                    if conversion.get("type") == "hwm_piper_ego_v1":
                        episode = self.episodes.read_window(reference.episode, reference.action_steps, anchor=reference.anchor)
                    else:
                        episode = self.episodes.read_window(reference.episode, reference.action_steps)
                else:
                    source_episode = self.episodes[reference.episode]
                    conversion = self.sources[source_episode.ref.source].get("action_conversion") or {}
                    if conversion.get("type") == "hwm_piper_ego_v1":
                        episode = self._adapter(source_episode.ref.source).read_window(
                            source_episode.ref, reference.action_steps, anchor=reference.anchor)
                    else:
                        episode = EpisodeWindow.from_episode(source_episode, reference.action_steps)
        rule = self.rules[reference.rule]
        target = {}
        try:
            if rule.name in LANGUAGE_TASKS:
                segment = next(segment for segment in episode.language_segments
                               if segment.start_step <= reference.anchor < reference.anchor + rule.horizon < segment.end_step_exclusive)
                target["language_plan"] = require_english_text(segment.text, "trajectory language_plan")
            if images is None:
                current_vision = self.vision(reference.episode, reference.anchor, available_cameras=episode.cameras,
                                             source=episode.ref.source)
            else:
                current_vision = self.vision(reference.episode, reference.anchor, image=images[0])
                if reference.target_step is not None:
                    future_vision = self.vision(reference.episode, reference.target_step, image=images[1])
        finally:
            if images is not None:
                for image in images:
                    image.close()
        condition = {"vision": current_vision}
        source = self.sources[episode.ref.source]
        representations = source.get("representations") or {}
        eef8_actions = bool(reference.action_steps) and representations.get("action") == "eef8"
        use_eef8_anchor = eef8_actions and representations.get("state") == "eef8"
        condition_on_state = source.get("state_normalization") is not None
        if condition_on_state or use_eef8_anchor:
            if hasattr(self.episodes, "read_state"):
                state, state_mask = self.episodes.read_state(reference.episode, reference.anchor)
            else:
                observed = self.episodes[reference.episode].observations
                state = observed["robot/state"][reference.anchor]
                state_mask = observed["robot/state_valid"][reference.anchor]
        if condition_on_state:
            condition.update(state=torch.from_numpy(state), state_mask=torch.from_numpy(state_mask))
        if rule.name not in NO_INSTRUCTION_TASKS:
            instruction = require_english_text(episode.instruction, "trajectory instruction")
            if self.conditioning_mode != "raw":
                instruction = build_language_conditioning(
                    instruction, camera=episode.camera, extras=episode.extras, mode=self.conditioning_mode,
                    formatter=self.conditioning_formatter)
            condition["instruction"] = instruction
            if self.camera_lookup is not None:
                _, cameras = self.camera_selection(episode.ref.source)
                camera = self.camera_lookup(episode.ref, cameras[0], reference.anchor)
                if camera is not None:
                    condition["camera"] = camera
                    if self.camera_prompt is not None:
                        condition["camera_prompt"] = self.camera_prompt(camera)
        if reference.action_steps:
            destination = condition if rule.name in WORLD_MODEL_TASKS else target
            actions = episode.action_targets
            if eef8_actions:
                actions = align_eef8_window(actions, episode.action_valid, (state, state_mask) if use_eef8_anchor else None)
            elif representations.get("rotation_branch") == "window_continuous_v1":
                from juice.dataloader.trajectory.common.rotvec import unwrap_eef7_window

                actions = unwrap_eef7_window(actions, episode.action_valid)
            destination.update(action=torch.from_numpy(actions), action_mask=torch.from_numpy(episode.action_valid))
        if reference.target_step is not None:
            destination = condition if rule.name == "inverse_dynamics" else target
            destination["future_vision"] = (future_vision if future_vision is not None
                                            else self.vision(reference.episode, reference.target_step,
                                                             available_cameras=episode.cameras, source=episode.ref.source))
        camera_layout, cameras = self.camera_selection(episode.ref.source)
        layout = {"camera_layout": camera_layout} if camera_layout == T_MOSAIC else {}
        item = {**layout, "task": rule.name, "source": episode.ref.source,
                "episode_id": episode_public_id(episode.ref, self.sources[episode.ref.source]),
                "anchor_step": reference.anchor, "target_step": reference.target_step,
                "action_steps": tuple(episode.metadata.get("action_steps", reference.action_steps)), "cameras": cameras,
                "condition": condition, "target": target, "action_fields": episode.action_fields,
                "action_semantics": episode.action_semantics, "temporal_unit": episode.metadata.get("temporal_unit"),
                "action_metadata": episode.metadata,
                "state_normalization": source.get("state_normalization"),
                "goal_kind": episode.metadata.get("goal_kind") if rule.name == "goal_prediction" else None}
        if episode.camera is not None:
            item["camera"] = episode.camera
        if episode.extras:
            item["extras"] = episode.extras
        if self.target_frame != "base":
            from juice.dataloader.trajectory.geometry.transforms import transform_eef_channels

            if episode.metadata.get("coordinate_frame") != "base":
                raise ValueError("camera conversion requires an explicitly base-frame episode")
            absolute_eef = (episode.action_semantics.startswith("absolute_")
                            or episode.action_semantics.startswith("hwm_joint_target:eef")
                            or episode.action_semantics == "robocasa_panda_omron_base_osc_eef8_v1:command_at_destination")
            if reference.action_steps and not absolute_eef:
                raise ValueError("camera conversion requires absolute EEF poses, not relative controls")
            selected_camera = cameras[0]
            mapping = episode.metadata.get("camera_mapping", {})
            calibration = (episode.camera or {}).get(selected_camera)
            if calibration is None:
                calibration = (episode.camera or {}).get(mapping.get(selected_camera))
            if calibration is None:
                raise ValueError(f"camera calibration is missing for {selected_camera}")
            for group, key, representation in (
                    (condition, "state", representations.get("state")),
                    (condition, "action", representations.get("action")),
                    (target, "action", representations.get("action"))):
                if key in group:
                    if representation not in ("eef7", "eef8"):
                        raise ValueError("camera conversion requires an absolute eef7/eef8 representation")
                    values = transform_eef_channels(
                        group[key].numpy(), group[f"{key}_mask"].numpy(), representation, camera=calibration,
                        target_frame=self.target_frame, R_cam_to_canonical_base=self.R_cam_to_canonical_base)
                    group[key] = torch.from_numpy(values)
            if reference.action_steps:
                destination = condition if rule.name in WORLD_MODEL_TASKS else target
                if eef8_actions:
                    anchor = None
                    if use_eef8_anchor:
                        transformed_state = (condition["state"].numpy() if condition_on_state else
                                             transform_eef_channels(state, state_mask, "eef8", camera=calibration,
                                                 target_frame=self.target_frame,
                                                 R_cam_to_canonical_base=self.R_cam_to_canonical_base))
                        anchor = transformed_state, state_mask
                    destination["action"] = torch.from_numpy(
                        align_eef8_window(destination["action"].numpy(), episode.action_valid, anchor))
                elif representations.get("rotation_branch") == "window_continuous_v1":
                    destination["action"] = torch.from_numpy(
                        unwrap_eef7_window(destination["action"].numpy(), episode.action_valid))
            item["coordinate_frame"] = self.target_frame
        return item

    def summary(self):
        layout = {"camera_layout": self.camera_layout} if self.camera_layout != SINGLE_TOP else {}
        if self.source_camera_layouts:
            layout["source_camera_layouts"] = self.source_camera_layouts
        return {**layout, "episodes": getattr(self, "episode_count", len(self.episodes)), "candidate_tasks": len(self), "tasks": dict(self.counts),
                "episodes_per_source": dict(self.source_counts),
                "filtered_tasks": dict(self.filtered_counts),
                "image_size": self.image_size, "cameras": self.cameras,
                "generation": getattr(self, "_index_generation", "rebuilt_in_memory_at_loader_construction_no_persisted_windows"),
                "media_validation": "lazy_decode_on_access_not_full_media_validation"}

    def close(self):
        for adapter in self.adapters.values():
            adapter.close()
        self.adapters.clear()
        if hasattr(self.episodes, "close"):
            self.episodes.close()

    def __getstate__(self):
        return {**self.__dict__, "adapters": {}}

    def thread_reader(self):
        """Share the immutable task index, with private per-thread readers and caches."""
        reader = copy(self)
        if hasattr(self.episodes, "thread_reader"):
            reader.episodes = self.episodes.thread_reader()
        return reader


def build_task_dataset(config_path, allowed_split="train", selected_sources=None, dataset_factory=TrajectoryTaskDataset,
                       preparation=None):
    from juice.dataloader.common.preparation import DataPreparation

    preparation = preparation or DataPreparation()
    config = preparation.checked(lambda: yaml.safe_load(Path(config_path).read_text()))
    preparation.agree((config, allowed_split, selected_sources))
    if not isinstance(config, dict) or config.get("version") != 1:
        raise ValueError("trajectory config requires version=1")
    unknown = set(config) - {"version", "sources", "tasks", "cameras", "image_size", "episode_config", "episode_sources",
                             "max_episodes", "cache_episodes", "max_episodes_per_source", "camera_layout",
                             "target_frame", "conditioning_mode", "R_cam_to_canonical_base"}
    if unknown:
        raise ValueError(f"unknown trajectory settings: {sorted(unknown)}")
    rules = [TaskRule(**rule) for rule in config["tasks"]]
    layout = config.get("camera_layout", SINGLE_TOP)
    if "camera_layout" in config:
        camera_contract(layout, config["cameras"])
    layout_options = {"camera_layout": layout} if layout != SINGLE_TOP else {}
    for key in ("target_frame", "conditioning_mode", "R_cam_to_canonical_base"):
        if key in config:
            layout_options[key] = config[key]
    configured_sources = config.get("episode_sources")
    if "episode_sources" in config and configured_sources is None:
        raise ValueError("episode_sources must be a distinct nonempty list")
    if selected_sources is not None and configured_sources is not None and selected_sources != configured_sources:
        raise ValueError("selected_sources conflicts with configured episode_sources")
    selected_sources = selected_sources if selected_sources is not None else configured_sources
    if "episode_config" in config:
        from juice.dataloader.trajectory.catalog import build_episode_dataset

        if "sources" in config:
            raise ValueError("episode_config and inline sources are mutually exclusive")
        source_path = Path(config["episode_config"])
        if not source_path.is_absolute():
            source_path = Path(config_path).resolve().parent / source_path
        episodes = preparation.checked(lambda: build_episode_dataset(
            source_path, allowed_split, config.get("max_episodes"), config.get("cache_episodes", 2),
            config.get("max_episodes_per_source"), selected_sources))
        try:
            cameras = list(preparation.exchange(episodes.cameras))
            if any(not set(("top",) if layout == T_MOSAIC else config["cameras"]) <= set(value)
                   for value in cameras):
                raise ValueError("task cameras must match the source primary camera")
            dataset = dataset_factory(episodes, episodes.sources, rules, config["cameras"],
                                      config.get("image_size", 224), **layout_options)
            dataset.config_signature = json.dumps(config, sort_keys=True) + episodes.config_signature
            episodes.set_contexts(dataset.episode_contexts)
            if hasattr(episodes, "datasets"):
                episodes.set_prepared_packs(dataset.prepared_packs)
            else:
                episodes.set_prepared_packs(dataset.prepared_packs.get(episodes.config["name"], ()))
            episodes.close()
            return dataset
        except BaseException:
            episodes.close()
            raise
    if selected_sources is not None:
        raise ValueError("episode_sources/selected_sources require episode_config")
    if {"max_episodes", "cache_episodes", "max_episodes_per_source"} & config.keys():
        raise ValueError("top-level episode limits require episode_config")
    sources, episodes = {}, []
    physical_episodes = set()
    for source in config["sources"]:
        if source.get("split") != allowed_split:
            raise ValueError("split isolation: source split does not match this loader")
        name = source.get("name")
        if not isinstance(name, str) or not name or name in sources:
            raise ValueError("trajectory source names must be distinct and nonempty")
        sources[name] = source
        adapter = make_adapter(source["adapter"], source)
        try:
            for reference in adapter.discover(source):
                if reference.source != name or reference.split != allowed_split:
                    raise ValueError("adapter reference disagrees with source identity or requested split")
                identity = (str(Path(reference.path).resolve()), reference.uuid)
                if identity in physical_episodes:
                    raise ValueError("same physical episode selected through multiple source aliases")
                physical_episodes.add(identity)
                episodes.append(adapter.read_episode(reference))
        finally:
            adapter.close()
    dataset = dataset_factory(episodes, sources, rules, config["cameras"], config.get("image_size", 224), **layout_options)
    dataset.config_signature = json.dumps(config, sort_keys=True)
    return dataset
