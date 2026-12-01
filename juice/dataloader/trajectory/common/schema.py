"""Source-independent trajectories; actions are aligned to destination observations."""

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
from typing import Any
import numpy as np


@dataclass(frozen=True)
class EpisodeRef:
    source: str
    split: str
    path: str
    key: str
    uuid: str
    task: str
    length: int


def episode_identity(reference, source):
    if source.get("options", {}).get("identity_policy", "uuid") == "pack_uuid":
        return reference.source, str(Path(reference.path).resolve()), reference.uuid
    return reference.source, reference.uuid


def episode_public_id(reference, source):
    identity = episode_identity(reference, source)
    if len(identity) == 2:
        return reference.uuid
    return hashlib.sha256(identity[1].encode()).hexdigest() + ":" + reference.uuid


def validate_holdout_entries(entries, source=None):
    if not isinstance(entries, list) or any(
            not isinstance(item, dict)
            or any(not isinstance(item.get(key), str) or not item[key] for key in ("source", "episode_id"))
            or (source is not None and item["source"] != source)
            or ("episode_number" in item
                and (type(item["episode_number"]) is not int or item["episode_number"] < 0))
            for item in entries):
        raise ValueError("validation_episodes must list valid episode identities in the declared scope")
    if len({(item["source"], item["episode_id"]) for item in entries}) != len(entries):
        raise ValueError("duplicate validation episode identity")


@dataclass
class LanguageSegment:
    start_step: int
    end_step_exclusive: int
    text: str
    variants: tuple[str, ...] = ()
    language: str = "en"
    level: str = "subtask"
    origin: str = ""
    timebase: str = "retained_observation_step"
    metadata: dict = field(default_factory=dict)


@dataclass
class CameraCalibration:
    """Extrinsics map base to camera or camera to base, as explicitly declared."""

    camera_name: str
    intrinsics: Any
    extrinsics: Any
    extrinsics_direction: str
    image_size: tuple[int, int] | None = None
    frame_convention: str = "opencv"


@dataclass
class Episode:
    ref: EpisodeRef
    instruction: str
    cameras: tuple[str, ...]
    action_targets: np.ndarray
    action_valid: np.ndarray
    frame_valid: np.ndarray
    action_fields: tuple[str, ...]
    action_semantics: str
    metadata: dict = field(default_factory=dict)
    success: bool | None = None
    observations: dict[str, np.ndarray] = field(default_factory=dict)
    language_segments: tuple[LanguageSegment, ...] = ()
    camera: dict[str, CameraCalibration] | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def validate(self):
        length = self.ref.length
        if type(length) is not int or length < 2:
            raise ValueError("episode needs at least two observations")
        if not self.instruction.strip() or not self.cameras or len(set(self.cameras)) != len(self.cameras):
            raise ValueError("episode needs an instruction and distinct camera names")
        if self.action_targets.shape != (length, len(self.action_fields)):
            raise ValueError("action_targets must be [T,D], aligned to destination observations")
        if len(set(self.action_fields)) != len(self.action_fields) or not self.action_semantics:
            raise ValueError("action fields must be distinct and semantics explicit")
        if self.action_valid.shape != self.action_targets.shape or self.action_valid.dtype != np.bool_:
            raise ValueError("action_valid must be bool [T,D]")
        if self.frame_valid.shape != (length, len(self.cameras)) or self.frame_valid.dtype != np.bool_:
            raise ValueError("frame_valid must be bool [T,C]")
        if not np.isfinite(self.action_targets[self.action_valid]).all():
            raise ValueError("valid actions must be finite")
        if self.success is not None and type(self.success) is not bool:
            raise ValueError("success must be bool or unknown")
        for values in self.observations.values():
            if not isinstance(values, np.ndarray) or values.ndim < 1 or len(values) != length:
                raise ValueError("native observation sequences must retain the episode time axis")
        previous_end = 0
        for segment in self.language_segments:
            if (type(segment.start_step) is not int or type(segment.end_step_exclusive) is not int
                    or not previous_end <= segment.start_step < segment.end_step_exclusive <= length):
                raise ValueError("language segments must be ordered nonoverlapping half-open retained-step intervals")
            if (not isinstance(segment.text, str) or not segment.text.strip() or not segment.origin
                    or segment.timebase != "retained_observation_step"):
                raise ValueError("language segments require text, origin and the retained-step timebase")
            previous_end = segment.end_step_exclusive


def validate_action_steps(steps, length):
    steps = tuple(steps)
    if any(isinstance(step, (bool, np.bool_)) or not isinstance(step, (int, np.integer))
           or not -1 <= step < length for step in steps):
        raise ValueError("action steps must be integer destination indices or -1 padding")
    return np.asarray(steps, dtype=np.int64)


@dataclass
class EpisodeWindow:
    """Episode context with only the requested, ordered destination actions."""

    ref: EpisodeRef
    instruction: str
    cameras: tuple[str, ...]
    action_targets: np.ndarray
    action_valid: np.ndarray
    action_fields: tuple[str, ...]
    action_semantics: str
    metadata: dict
    language_segments: tuple[LanguageSegment, ...] = ()
    camera: dict[str, CameraCalibration] | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_episode(cls, episode, steps):
        steps = validate_action_steps(steps, episode.ref.length)
        actions = np.zeros((len(steps), len(episode.action_fields)), dtype=np.float32)
        valid = np.zeros(actions.shape, dtype=bool)
        present = steps >= 0
        valid[present] = episode.action_valid[steps[present]]
        actions[present] = np.where(valid[present], episode.action_targets[steps[present]], 0)
        return cls(episode.ref, episode.instruction, episode.cameras, actions, valid,
                   episode.action_fields, episode.action_semantics, episode.metadata, episode.language_segments,
                   camera=episode.camera, extras=episode.extras)


ADAPTERS = {}


def register_adapter(name, factory):
    if not name or name in ADAPTERS:
        raise ValueError(f"duplicate or empty trajectory adapter: {name}")
    ADAPTERS[name] = factory


def make_adapter(name, source=None):
    if name == "libero_plus_observed_lmdb":
        from juice.dataloader.trajectory.common import libero_v21
    if name == "hwm_representation_lmdb":
        from juice.dataloader.trajectory.common import representation
    if name in ("robotwin_clean_raw", "robotwin_clean_raw_representation"):
        from juice.dataloader.trajectory.common import robotwin_clean_raw

    if name not in ADAPTERS:
        raise ValueError(f"unknown trajectory adapter: {name}; available: {sorted(ADAPTERS)}")
    adapter = ADAPTERS[name]()
    if source is not None and hasattr(adapter, "configure"):
        adapter.configure(source)
    return adapter
