"""Native HWM trajectory adapters with optional source-specific EEF conversion."""

from collections import OrderedDict
import io
import logging
import os
from pathlib import Path
from threading import RLock
import time

import numpy as np
from PIL import Image
from torch.utils.data import get_worker_info

from juice.dataloader.common.lmdb_reader import unpack
from juice.dataloader.common.profiling import data_phase, image_read_details
from juice.dataloader.trajectory.common.schema import CameraCalibration, Episode, EpisodeRef, EpisodeWindow, register_adapter, validate_action_steps
from juice.dataloader.trajectory.common.storage import HWMStore
from juice.dataloader.trajectory.piper.eef import EEF_FIELDS, HWM_TCP_FIELDS, eef_semantics, piper_cartesian_to_eef
from juice.dataloader.trajectory.piper.fk import PiperFK, validate_conversion
from juice.dataloader.trajectory.robomind2 import source as r8


PRIMARY_CAMERAS = {
    "robotwin": ("head_camera",), "abc130k": ("top",),
    "agilex": ("front", "middle", "mid"), "agibot": ("head",),
    "droid": ("ext1",), "egodex": ("camera",), "interna1": ("head",),
    "libero": ("agentview",), "table30v2": ("cam_global", "cam_high"),
    "behavior": ("head",), "rh20t": (), "robocasa": ("robot0_agentview_left",),
}


class CorruptHWMImageError(OSError):
    """A frame could not be decoded after rereading the image LMDB."""


ROBOTWIN_DEFAULT_INSTRUCTIONS = {
    "block_hammer_beat": "Hit the block with a hammer.",
    "block_handover": "Left arm picks up a block and passes it to the right arm, which places it on the blue mat.",
    "blocks_stack_easy": "Stack red cubes first, then black cubes in a specific spot.",
    "blocks_stack_hard": "Stack red cubes first, then green, then blue cubes in a specific spot.",
    "bottle_adjust": "Pick up the bottle so its head faces up.",
    "container_place": "Move containers to a fixed plate.",
    "diverse_bottles_pick": "Lift two bottles with different designs to a designated location using both arms.",
    "dual_bottles_pick_easy": "Pick up a red bottle from the left and a green bottle from the right, and move them together to a designated location.",
    "dual_bottles_pick_hard": "Pick up a red bottle from the left and a green bottle from the right in any position, and move them together to a designated location.",
    "dual_shoes_place": "Pick up shoes from each side and place them in a blue area with heads facing left.",
    "empty_cup_place": "Place an empty cup on a cup mat.",
    "mug_hanging_easy": "Move a mug to the middle and hang it on a fixed rack.",
    "mug_hanging_hard": "Move a mug to the middle and hang it on a randomly placed rack.",
    "pick_apple_messy": "Pick up an apple from among other items.",
    "put_apple_cabinet": "Open a cabinet and place an apple inside.",
    "shoe_place": "Move shoes to the shoebox or the blue area with heads facing left.",
    "tool_adjust": "Pick up a tool so its head faces up.",
    "put_bottles_dustbin": "Put the bottles into the dustbin.",
    "bowls_stack": "Stack the bowls together and put them in a specific spot.",
    "classify_tactile": "Classify the block according to its shapes and put them in the corresponding positions.",
}


def select_instruction(value):
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, dict):
        return select_instruction(value.get("seen")) or select_instruction(value.get("instruction"))
    if isinstance(value, (list, tuple)):
        return next((text for item in value if (text := select_instruction(item))), None)
    return None


def record_matches(record, filters):
    return all(key in record and type(record[key]) is type(value) and record[key] == value
               for key, value in filters.items())


def joint_fields(width, family):
    if family == "agibot":
        if width != 20:
            raise ValueError("AgiBot expects its native 20-dimensional state")
        fields = tuple(f"{side}_{field}" for side in ("left", "right")
                       for field in [*(f"joint_{number}" for number in range(1, 8)), "gripper"])
        return fields + ("head_joint_1", "head_joint_2", "body_joint_1", "body_lift"), (7, 15)
    if family == "behavior":
        if width != 20:
            raise ValueError("BEHAVIOR expects its native 20-dimensional state")
        fields = tuple(f"torso_joint_{number}" for number in range(1, 5))
        fields += tuple(f"{side}_{field}" for side in ("left", "right")
                        for field in [*(f"joint_{number}" for number in range(1, 8)), "gripper"])
        return fields, (11, 19)
    if family == r8.FAMILY and width not in (14, 16):
        raise ValueError("RoboMind2 expects a native 14- or 16-dimensional dual-arm layout")
    dual = family in ("robotwin", "abc130k", "agilex", "interna1", "table30v2", r8.FAMILY) and width in (14, 16)
    if not dual and width not in (7, 8):
        raise ValueError(f"unsupported native joint layout: {family}, width={width}")
    arm_width = width // 2 if dual else width
    fields = tuple(f"{side}_{field}" for side in (("left", "right") if dual else ("arm",))
                   for field in [*(f"joint_{number}" for number in range(1, arm_width)), "gripper"])
    return fields, (arm_width - 1, width - 1) if dual else (width - 1,)


class HWMTrajectoryAdapter:
    primary_cameras = PRIMARY_CAMERAS

    def __init__(self):
        self.store = HWMStore(max_open=64)
        self.headers = OrderedDict()
        self.ego_frames = OrderedDict()
        self.header_lock = RLock()
        self.config = None
        self.eef_fk = None
        self.source_conversion = None
        self.source_fk = None
        self.read_osc_observations = False

    def configure(self, source):
        from copy import deepcopy

        from juice.dataloader.trajectory.abc130k.annotations import annotation_config

        source = deepcopy(source)
        self.headers.clear()
        self.ego_frames.clear()
        self.eef_fk = None
        self.source_conversion = None
        self.source_fk = None
        self.config = source
        self.family = source.get("options", {}).get("family")
        self.options = source.get("options", {})
        self.r8_profile = r8.SOURCES.get(source.get("name"))
        if self.family == r8.FAMILY or self.r8_profile is not None:
            profile = self.r8_profile
            if (profile is None or self.family != r8.FAMILY or self.options.get("setting_type") != profile.setting
                    or self.options.get("camera", profile.camera) != profile.camera):
                raise ValueError("RoboMind2 requires an explicit r8 profile and its pinned camera")
        elif self.family not in self.primary_cameras:
            raise ValueError(f"unsupported HWM family: {self.family}")
        self.action_conversion = source.get("action_conversion")
        if (self.action_conversion or {}).get("type") == "hwm_source_tcp_v1":
            from juice.dataloader.trajectory.common.conversion import validate_source_conversion

            validate_source_conversion(self.action_conversion, self.family, source.get("name"),
                                       self.options.get("setting_type"))
            self.source_conversion = self.action_conversion
            self.action_conversion = None
        if self.action_conversion is not None:
            validate_conversion(self.action_conversion, self.family, source.get("name"), self.options.get("setting_type"))
            if self.action_conversion["type"] in ("piper_recorded_xyzw_v1", "piper_recorded_xyzw_v2") and self.options.get("setting_type") not in {
                "horizon_piper_435_low_beijing", "horizon_piper_435_low_shanghai",
                "horizon_piper_435_high", "horizon_agilex_piper", "challenge_self_collect", "agilex",
            }:
                raise ValueError("Piper EEF conversion requires an explicitly supported robot setting")
        if self.options.get("index_length_policy", "strict") not in ("strict", "actual_records"):
            raise ValueError("index_length_policy must be strict or actual_records")
        if self.options.get("identity_policy", "uuid") not in ("uuid", "pack_uuid"):
            raise ValueError("identity_policy must be uuid or pack_uuid")
        if source.get("annotations") is not None and self.family != "abc130k":
            raise ValueError("external WAM annotations are currently supported only for ABC130K")
        self.annotations = annotation_config(source)
        if source.get("primary_camera", "top") != "top":
            raise ValueError("HWM adapters expose only the canonical primary camera 'top'")

    def accepts(self, record):
        return record_matches(record, self.options.get("record_filters", {}))

    def discover(self, source):
        self.configure(source)
        limit = source.get("max_episodes", 1)
        if type(limit) is not int or limit < 1:
            raise ValueError("max_episodes must be positive for bounded inline discovery")
        paths = source.get("paths", [])
        if not paths or len(paths) != len(set(paths)):
            raise ValueError("inline discovery requires distinct explicit paths")
        wanted = source.get("episode_ids", [])
        if not isinstance(wanted, list) or len(wanted) != len(set(wanted)) or len(wanted) > limit:
            raise ValueError("episode_ids must be distinct and fit max_episodes")
        references, seen = [], set()
        for path in paths:
            path = Path(path)
            if not path.is_absolute() or any(character in str(path) for character in "*?["):
                raise ValueError("inline pack paths must be explicit and absolute")
            if any(part in {"train", "val", "test"} - {source["split"]} for part in path.parts + path.resolve().parts):
                raise ValueError("split isolation: pack path disagrees with declared split")
            with self.store.transaction(path / "index") as transaction:
                for key, payload in transaction.cursor():
                    if key == b"__len__":
                        continue
                    record = unpack(payload)
                    if record.get("error") or not self.accepts(record) or (wanted and record.get("uuid") not in wanted):
                        continue
                    if self.r8_profile is not None and r8.route_record(record) != (self.r8_profile.setting, source["split"]):
                        continue
                    identity, length = record.get("uuid"), record.get("num_steps")
                    if not isinstance(identity, str) or not identity or type(length) is not int or length < 2:
                        continue
                    logical_identity = ((str(path.resolve()), identity)
                                        if self.options.get("identity_policy") == "pack_uuid" else identity)
                    if logical_identity in seen:
                        raise ValueError(f"duplicate selected trajectory UUID: {identity}")
                    seen.add(logical_identity)
                    if len(references) < limit:
                        references.append(EpisodeRef(source["name"], source["split"], str(path.resolve()), key.decode(),
                                                     identity, record.get("task_name", record.get("task", "")), length))
        if not references or set(wanted) - {reference.uuid for reference in references}:
            raise ValueError("requested episodes are absent, filtered or invalid")
        return references

    def read_metadata(self, reference):
        identity = (reference.path, reference.uuid)
        with self.header_lock:
            if identity in self.headers:
                self.headers.move_to_end(identity)
                return self.headers[identity]
        meta = Path(reference.path) / "meta"
        get = lambda key: self.store.get(meta, f"{reference.uuid}/{key}", optional=True)
        info = get("meta_data")
        info = {} if info is None else info
        if not isinstance(info, dict):
            raise ValueError("metadata must be a mapping")
        metadata_length = info.get("num_steps", reference.length)
        if metadata_length != reference.length and not (self.family == "egodex" and type(metadata_length) is int and metadata_length >= reference.length):
            raise ValueError("metadata and index episode lengths disagree")
        shard_size = get("num_steps_per_shard")
        if shard_size is not None and (type(shard_size) is not int or shard_size < 1):
            raise ValueError("invalid temporal shard size")
        cameras = get("camera_names")
        if cameras is None and self.family in ("egodex", "behavior"):
            cameras = list(self.primary_cameras[self.family])
        if not isinstance(cameras, (list, tuple)) or not cameras:
            raise ValueError("missing camera names")
        if isinstance(cameras[0], (list, tuple)):
            cameras = list(dict.fromkeys(camera for group in cameras for camera in group))
        if any(not isinstance(camera, str) or not camera for camera in cameras):
            raise ValueError("invalid camera names")
        preferred = self.options.get("camera")
        if self.family == "rh20t":
            wrists = info.get("wrist_cam")
            if isinstance(wrists, str):
                wrists = [wrists]
            if not isinstance(wrists, (list, tuple)):
                raise ValueError("RH20T requires wrist_cam metadata to exclude wrist views")
            candidates = sorted(set(cameras) - set(wrists))
            if preferred in wrists:
                raise ValueError("the selected RH20T primary camera is a wrist camera")
        elif self.family == r8.FAMILY:
            candidates = [self.r8_profile.camera]
        else:
            candidates = [camera for camera in self.primary_cameras[self.family] if camera in cameras]
        if self.action_conversion is not None and self.action_conversion["type"] == "hwm_piper_ego_v1":
            from juice.dataloader.trajectory.piper.ego import CAMERAS

            expected_camera = CAMERAS[reference.source]
            if preferred is not None and preferred != expected_camera:
                raise ValueError("HWM ego requires the configured HWM primary camera")
            camera = expected_camera
        else:
            camera = preferred or next(iter(candidates), None)
        if camera not in cameras:
            raise ValueError("no verified primary camera; provide an explicit source camera override")
        camera_mapping = get("camera_mapping")
        if camera_mapping is None:
            camera_mapping = {"top": camera}
        elif (not isinstance(camera_mapping, dict) or camera_mapping.get("top") != camera
              or any(not isinstance(name, str) or not isinstance(value, str) or value not in cameras
                     for name, value in camera_mapping.items())
              or len(set(camera_mapping.values())) != len(camera_mapping)):
            raise ValueError("invalid LMDB camera_mapping")
        instruction, origin = None, None
        task_name = reference.task or self.options.get("task_name_prefix_map", {}).get(reference.uuid.split("/", 1)[0])
        for key in ("instructions", "instruction"):
            instruction = select_instruction(get(key))
            if instruction:
                origin = f"episode/{key}"
                break
        if not instruction:
            for prefix in (reference.uuid, task_name):
                if not prefix:
                    continue
                for directory in self.options.get("instruction_paths", []):
                    instruction = select_instruction(self.store.get(directory, f"{prefix}/instruction", optional=True))
                    if instruction:
                        origin = f"instruction_lmdb:{directory}::{prefix}/instruction"
                        break
                if instruction:
                    break
        if not instruction:
            index_record = self.store.get(Path(reference.path) / "index", reference.key)
            candidates = [(info.get("instruction"), "meta_data.instruction"),
                          (index_record.get("instruction"), "index.instruction"),
                          (ROBOTWIN_DEFAULT_INSTRUCTIONS.get(task_name) if self.family == "robotwin" else None,
                           "hwm_default_instruction"),
                          (info.get("task_info", {}).get("task_name"), "meta_data.task_info.task_name"),
                          (info.get("task_name"), "meta_data.task_name"),
                          (task_name or info.get("task"), "index_or_explicit_prefix_map.task_name")]
            for value, origin in candidates:
                instruction = select_instruction(value)
                if instruction:
                    break
        if not instruction:
            raise ValueError("episode has neither a usable instruction nor an explicit task label")
        names = self.store.get(meta, "transform_names", optional=True) if self.family == "egodex" else None
        metadata = {"temporal_unit": "retained_observation_step", "num_steps_per_shard": shard_size,
                    "camera_mapping": camera_mapping, "instruction_origin": origin,
                    "family": self.family, "setting_type": self.options.get("setting_type"),
                    "task_name": task_name or info.get("task_name", ""),
                    "normalization": "deferred_raw_native_values", "goal_kind": "episode_end_not_verified_success"}
        if metadata_length != reference.length:
            metadata.update(source_metadata_length=metadata_length, retained_index_length=reference.length,
                            length_policy="index_length_authoritative_all_loaded_sequences_must_agree")
        if self.r8_profile is not None and self.r8_profile.group_by_source_uuid:
            metadata["source_uuid"] = r8.verify_reference(
                self.store.get(Path(reference.path) / "index", reference.key), reference)
        if self.family == "egodex":
            names = names if names is not None else info.get("transform_names")
            if not isinstance(names, (list, tuple)) or not names or len(set(names)) != len(names):
                raise ValueError("EgoDex requires distinct transform_names at the global meta key")
            metadata["transform_names"] = list(names)
        header = {"instruction": instruction, "cameras": tuple(camera_mapping), "metadata": metadata}
        if self.options.get("camera_metadata"):
            if "camera_calibrations" in info:
                header["camera"] = {name: CameraCalibration(**calibration)
                                    for name, calibration in info["camera_calibrations"].items()}
            if "extras" in info:
                header["extras"] = info["extras"]
        with self.header_lock:
            self.headers[identity] = header
            while len(self.headers) > 8:
                self.headers.popitem(last=False)
        return header

    def read_episode(self, reference):
        header = self.read_metadata(reference)
        metadata = dict(header["metadata"])
        observations = {}
        if reference.source in r8.SOURCES:
            record = self.store.get(Path(reference.path) / "index", reference.key)
            r8.verify_reference(record, reference)

        def read(suffix, optional=False):
            values = self.store.sequence(reference, suffix, metadata["num_steps_per_shard"], optional)
            if values is not None:
                observations[suffix] = values
            return values

        semantics = "absolute_observed_joint_target"
        command = False
        grippers = ()
        if self.family == "egodex":
            transforms = read("joint_state/transforms")
            confidence = read("joint_state/confidences")
            names = metadata["transform_names"]
            if transforms.shape != (reference.length, len(names), 4, 4) or confidence.shape != (reference.length, len(names)):
                raise ValueError("EgoDex transforms/confidence/names disagree")
            actions = transforms[..., :3, 3].reshape(reference.length, -1)
            fields = tuple(f"{name}.{axis}" for name in names for axis in ("x", "y", "z"))
            valid = np.repeat(np.isfinite(confidence) & (confidence > 0), 3, axis=1)
            valid &= np.isfinite(transforms).all(axis=(-1, -2)).repeat(3, axis=1)
            semantics = "absolute_observed_named_keypoint_xyz_world_m"
            metadata.update(coordinate_frame="source_world", confidence_policy="finite_and_positive_no_geometry_filter")
        elif self.family in ("libero", "robocasa"):
            if self.family == "libero":
                actions = read("action")
                read("observation/joint_state", optional=True)
                read("observation/ee_state", optional=True)
                fields = ("control_x", "control_y", "control_z", "control_rx", "control_ry", "control_rz", "gripper")
                semantics = "native_libero_eef_control_from_previous_observation"
            else:
                control = read("action/osc_action")
                grip = read("action/gripper").reshape(reference.length, -1)
                actions = np.concatenate((control, grip), axis=1)
                read("observation/ee_state")
                read("observation/gripper_state", optional=True)
                if self.source_conversion is not None or self.read_osc_observations:
                    read("action/base_motion")
                    read("action/control_mode")
                if self.read_osc_observations:
                    read("observation/base_position")
                    read("observation/base_rotation")
                fields = ("osc_x", "osc_y", "osc_z", "osc_rx", "osc_ry", "osc_rz", "gripper")
                semantics = "native_robocasa_osc_control_from_previous_observation"
            if actions.shape != (reference.length, 7):
                raise ValueError("native end-effector control must have seven fields")
            command, grippers = True, (6,)
            valid = np.isfinite(actions)
        else:
            suffix = "observation/robot_state/joint_position" if self.family == "behavior" else "observation/robot_state/joint_positions"
            actions = read(suffix).astype(np.float32, copy=True)
            if reference.source in ("robotwin2_clean_2500", "robodojo_v21"):
                read("observation/robot_state/observed_joint_positions")
                semantics = "lerobot_action_from_previous_observation"
            if self.family == "droid":
                grip = read("observation/robot_state/gripper_position").reshape(reference.length, 1)
                actions = np.concatenate((actions, grip), axis=1)
            if actions.ndim != 2:
                raise ValueError("joint state must be [T,D]")
            fields, grippers = joint_fields(actions.shape[1], self.family)
            ego = self.action_conversion is not None and self.action_conversion["type"] == "hwm_piper_ego_v1"
            hwm_valid = None
            if ego and self.family != "robotwin":
                hwm_valid = np.all(np.isfinite(actions) & (actions > -3.14) & (actions < 3.14), axis=1)
                actions = np.clip(actions, -3.14, 3.14)
            if self.family in ("abc130k", "agilex", "interna1"):
                master = read("observation/robot_state/master_joint_positions", optional=self.family != "abc130k")
                if master is not None:
                    if master.shape != actions.shape:
                        raise ValueError("master and observed joint layouts differ")
                    use_master = not (self.family == "agilex" and self.action_conversion is not None
                                      and self.action_conversion["type"] in ("hwm_piper_tcp_v1", "hwm_piper_ego_v1")
                                      and self.action_conversion["gripper_source"] == "observed")
                    if use_master:
                        actions[:, grippers] = master[:, grippers]
                        semantics = "absolute_observed_joint_target_with_master_gripper"
            if self.family == "behavior":
                mobile = read("observation/robot_state/mobile_traj")
                if mobile.shape != (reference.length, 3):
                    raise ValueError("BEHAVIOR mobile trajectory must be [T,3]")
                read("robot_action/joint_position")
                actions = np.concatenate((actions, mobile), axis=1)
                fields += ("mobile_x", "mobile_y", "mobile_yaw")
                semantics = "absolute_observed_joint_and_source_mobile_target"
            valid = np.isfinite(actions)
            if hwm_valid is not None:
                valid &= hwm_valid[:, None]
            if self.family == "droid":
                skip = read("observation/timestamp/skip_action").reshape(-1).astype(bool)
                valid[skip] = False
                metadata["skip_action_policy"] = "mask_at_original_destination_step_no_frame_compression"
            if reference.source in r8.SOURCES:
                actions, valid = r8.targets(actions, read("observation/robot_state/master_joint_positions"),
                                            np.arange(reference.length) > 0, source=reference.source)
                semantics = r8.ACTION_SEMANTICS
        actions = np.asarray(actions, dtype=np.float32)
        valid &= np.isfinite(actions)
        if command:
            actions = np.concatenate((np.zeros_like(actions[:1]), actions[:-1]))
            valid = np.concatenate((np.zeros_like(valid[:1]), valid[:-1]))
        if self.action_conversion is not None:
            cartesian = (read("observation/robot_state/cartesian_position")
                         if self.action_conversion["type"] in ("piper_recorded_xyzw_v1", "piper_recorded_xyzw_v2") else None)
            actions, valid = self._convert_eef(reference, cartesian, actions, valid, semantics)
            fields = HWM_TCP_FIELDS if self.action_conversion["type"] in ("hwm_piper_tcp_v1", "hwm_piper_ego_v1") else EEF_FIELDS
            semantics = eef_semantics(self.action_conversion)
            grippers = (0, 8) if self.action_conversion["type"] in ("hwm_piper_tcp_v1", "hwm_piper_ego_v1") else (6, 13)
        metadata.update(action_alignment=("command_t_minus_1_to_observation_t"
                                          if command or reference.source in ("robotwin2_clean_2500", "robodojo_v21")
                                          else "observed_target_at_t"),
                        gripper_indices=list(grippers), raw_action_width=len(fields),
                        media_validation="decode_on_access_not_all_frames_verified")
        metadata["coordinate_frame"] = metadata.get("coordinate_frame", "source_native")
        if self.family == "egodex":
            units = ["meter"] * len(fields)
        elif self.family in ("libero", "robocasa"):
            units = ["native_controller_coordinate"] * len(fields)
        else:
            units = ["radian"] * len(fields)
            if self.family == "agibot":
                units[19] = "native_lift_coordinate"
            if self.family == "behavior":
                units[3] = "native_torso_coordinate"
                units[-3:] = ["native_mobile_position", "native_mobile_position", "radian"]
        for column in grippers:
            units[column] = "unit_aperture" if reference.source in r8.SOURCES else "native_gripper_coordinate"
        if reference.source in r8.SOURCES:
            metadata["action_alignment"] = "same_destination_row_no_leading_label"
        metadata["action_units"] = units
        if self.action_conversion is not None:
            self._eef_metadata(metadata)
            if self.action_conversion["type"] == "hwm_piper_ego_v1":
                metadata["camera_anchor"] = "each_observation_step_for_episode_validation"
        frame_valid = np.ones((reference.length, len(header["cameras"])), dtype=bool)
        if self.family == "rh20t":
            info = self.store.get(Path(reference.path) / "meta", f"{reference.uuid}/meta_data")
            camera = metadata["camera_mapping"]["top"]
            shifts = np.asarray(info.get("image_time_shift", {}).get(camera, []), dtype=np.float64)
            if shifts.shape != (reference.length,):
                raise ValueError("RH20T primary camera needs per-frame timestamp offsets")
            frame_valid[:, header["cameras"].index("top")] = np.isfinite(shifts) & (np.abs(shifts) < 200)
            metadata["image_time_shift_limit_ms"] = 200
        episode = Episode(reference, header["instruction"], header["cameras"], actions, valid, frame_valid,
                          fields, semantics, metadata, observations=observations,
                          camera=header.get("camera"), extras=header.get("extras", {}))
        if self.annotations is not None:
            from juice.dataloader.trajectory.abc130k.annotations import attach_annotations

            attach_annotations(episode, self.annotations,
                               lambda: self.store.sequence(reference, "timestamp", metadata["num_steps_per_shard"]))
        if self.source_conversion is not None:
            from juice.dataloader.trajectory.common.conversion import (
                HWMJointConverter, convert_episode_targets, source_contract, tcp_fields,
            )

            conversion = self.source_conversion
            if source_contract(reference.source)["kind"] == "joint_fk":
                with self.header_lock:
                    if self.source_fk is None:
                        self.source_fk = HWMJointConverter(reference.source, conversion["common_from_base"])
                converted = self.source_fk.convert(actions, valid)
            else:
                converted = convert_episode_targets(episode, conversion["common_from_base"],
                                                     controller_contract=conversion["controller_contract"])
            episode.action_targets, episode.action_valid = converted.tcp()
            episode.action_fields = tcp_fields(len(converted.tcp_slots))
            episode.action_semantics = f"hwm_source_tcp_v1:{reference.source}:{semantics}"
            episode.observations["hwm/target_robot_state"] = converted.robot_state
            episode.observations["hwm/target_robot_state_valid"] = converted.valid
            episode.metadata.update(
                action_conversion=dict(conversion), coordinate_frame=conversion["frame"],
                native_action_semantics=semantics, gripper_indices=list(range(0, len(episode.action_fields), 8)),
                raw_action_width=len(episode.action_fields),
                action_units=(["openness_0_1" if self.family in ("libero", "robocasa")
                               else "native_gripper_coordinate"] + ["meter"] * 3 + ["unit_quaternion"] * 4)
                * len(converted.tcp_slots), auxiliary_target_fields=list(converted.auxiliary),
            )
            for key, values in converted.auxiliary.items():
                episode.observations[f"hwm/target/{key}"] = values
        episode.validate()
        return episode

    def read_window(self, reference, action_steps, *, anchor=None):
        if self.source_conversion is not None:
            return EpisodeWindow.from_episode(self.read_episode(reference), action_steps)
        ego = self.action_conversion is not None and self.action_conversion["type"] == "hwm_piper_ego_v1"
        if ego:
            return self._read_ego_window(reference, action_steps, anchor)
        row_routes = reference.source in r8.SOURCES
        if self.family not in ("agilex", "interna1", "robotwin", "table30v2") and not row_routes:
            return EpisodeWindow.from_episode(self.read_episode(reference), action_steps)
        steps = validate_action_steps(action_steps, reference.length)
        header = self.read_metadata(reference)
        metadata = dict(header["metadata"])
        shard_size = metadata["num_steps_per_shard"]
        stride = shard_size or reference.length
        present = steps >= 0
        shards = sorted(set((steps[present] // stride).tolist())) or [0]
        actions, cartesian, master_present = None, None, None
        routed_valid = np.zeros((len(steps), r8.gripper_columns(reference.source)[-1] + 1),
                                dtype=bool) if row_routes else None
        semantics = "absolute_observed_joint_target"
        if row_routes:
            r8.verify_reference(self.store.get(Path(reference.path) / "index", reference.key), reference)
            semantics = r8.ACTION_SEMANTICS
        if reference.source in ("robotwin2_clean_2500", "robodojo_v21"):
            semantics = "lerobot_action_from_previous_observation"
        with self.store.transaction(Path(reference.path) / "meta") as transaction:
            for shard in shards:
                start = shard * stride
                prefix = f"{reference.uuid}/" + (f"{shard}/" if shard_size else "")
                key = prefix + "observation/robot_state/joint_positions"
                observed = self.store.get(Path(reference.path) / "meta", key, array=True, transaction=transaction)
                if observed.ndim != 2 or len(observed) != min(stride, reference.length - start):
                    raise ValueError("joint shard length disagrees with index")
                fields, grippers = joint_fields(observed.shape[1], self.family)
                if actions is None:
                    actions = np.zeros((len(steps), len(fields)), dtype=np.float32)
                if observed.shape[1] != actions.shape[1]:
                    raise ValueError("joint layout changes between shards")
                selection = present & (steps // stride == shard)
                selected = steps[selection] - start
                if row_routes:
                    master = self.store.get(Path(reference.path) / "meta",
                                            prefix + "observation/robot_state/master_joint_positions",
                                            array=True, transaction=transaction)
                    if master.shape != observed.shape:
                        raise ValueError(f"{reference.source}: master and puppet joint layouts differ")
                    actions[selection], routed_valid[selection] = r8.targets(
                        observed[selected], master[selected], steps[selection] > 0, source=reference.source)
                else:
                    actions[selection] = observed[selected]
                if self.family in ("agilex", "interna1"):
                    master = self.store.get(Path(reference.path) / "meta",
                                            prefix + "observation/robot_state/master_joint_positions",
                                            array=True, optional=True, transaction=transaction)
                    if master_present is not None and master_present != (master is not None):
                        raise ValueError("incomplete optional master joint sequence")
                    master_present = master is not None
                    if master is not None:
                        if master.shape != observed.shape:
                            raise ValueError("master and observed joint layouts differ")
                        use_master = not (self.action_conversion is not None
                                          and self.action_conversion["type"] == "hwm_piper_tcp_v1"
                                          and self.action_conversion["gripper_source"] == "observed")
                        if use_master:
                            for column in grippers:
                                actions[selection, column] = master[steps[selection] - start, column]
                            semantics = "absolute_observed_joint_target_with_master_gripper"
                if self.action_conversion is not None and self.action_conversion["type"] in ("piper_recorded_xyzw_v1", "piper_recorded_xyzw_v2"):
                    pose = self.store.get(Path(reference.path) / "meta",
                                          prefix + "observation/robot_state/cartesian_position",
                                          array=True, transaction=transaction)
                    if pose.shape != (len(observed), 2, 7):
                        raise ValueError("Piper Cartesian shard must have shape [T,2,7]")
                    if cartesian is None:
                        cartesian = np.zeros((len(steps), 2, 7), dtype=pose.dtype)
                    cartesian[selection] = pose[steps[selection] - start]
        valid = routed_valid if row_routes else np.isfinite(actions) & present[:, None]
        actions[~valid] = 0
        if self.action_conversion is not None:
            actions, valid = self._convert_eef(reference, cartesian, actions, valid, semantics)
            fields = HWM_TCP_FIELDS if self.action_conversion["type"] == "hwm_piper_tcp_v1" else EEF_FIELDS
            semantics = eef_semantics(self.action_conversion)
            grippers = (0, 8) if self.action_conversion["type"] == "hwm_piper_tcp_v1" else (6, 13)
        metadata.update(action_alignment=("command_t_minus_1_to_observation_t"
                                          if reference.source in ("robotwin2_clean_2500", "robodojo_v21") else "observed_target_at_t"),
                        gripper_indices=list(grippers),
                        raw_action_width=len(fields), coordinate_frame="source_native",
                        media_validation="decode_on_access_not_all_frames_verified")
        metadata["action_units"] = ["native_gripper_coordinate" if column in grippers else "radian"
                                    for column in range(len(fields))]
        if row_routes:
            metadata["action_alignment"] = "same_destination_row_no_leading_label"
            for column in grippers:
                metadata["action_units"][column] = "unit_aperture"
        if self.action_conversion is not None:
            self._eef_metadata(metadata)
        return EpisodeWindow(reference, header["instruction"], header["cameras"], actions, valid, fields,
                             semantics, metadata, camera=header.get("camera"), extras=header.get("extras", {}))

    def _eef_metadata(self, metadata):
        if self.action_conversion["type"] in ("hwm_piper_tcp_v1", "hwm_piper_ego_v1"):
            metadata.update(
                coordinate_frame=self.action_conversion["frame"],
                action_units=(["native_gripper_coordinate"] + ["meter"] * 3 + ["unit_quaternion"] * 4) * 2,
                gripper_source=self.action_conversion["gripper_source"],
                action_conversion=dict(self.action_conversion),
            )
            return
        metadata.update(coordinate_frame=self.action_conversion["frame"],
                        action_units=["meter"] * 3 + ["radian"] * 3 + ["openness_0_1"],
                        action_conversion=dict(self.action_conversion))
        metadata["action_units"] *= 2

    def _convert_eef(self, reference, cartesian, actions, valid, semantics, anchor=None):
        if self.action_conversion["type"] in ("piper_recorded_xyzw_v1", "piper_recorded_xyzw_v2"):
            return piper_cartesian_to_eef(cartesian, actions, valid, self.action_conversion, semantics)
        if self.family == "robotwin" and Path(reference.path).resolve().name != "aloha_piper_27tasks_clean_200":
            raise ValueError("Piper FK post-training only accepts the RoboTwin clean pack")
        with self.header_lock:
            if self.eef_fk is None:
                self.eef_fk = PiperFK(self.action_conversion, self.family, self.config["name"],
                                      self.options.get("setting_type"))
            transform = None
            if self.action_conversion["type"] == "hwm_piper_ego_v1":
                from juice.dataloader.trajectory.piper.ego import camera_from_base

                key = (reference.path, reference.uuid)
                if key not in self.ego_frames:
                    self.ego_frames[key] = camera_from_base(self.store, reference, self.family, self.action_conversion)
                    while len(self.ego_frames) > 8:
                        self.ego_frames.popitem(last=False)
                self.ego_frames.move_to_end(key)
                transform = self.ego_frames[key]
                if anchor is not None and transform.ndim == 3:
                    transform = transform[anchor]
            return self.eef_fk.convert(actions, valid, semantics, transform)

    def _read_ego_window(self, reference, action_steps, anchor):
        if type(anchor) is not int or not 0 <= anchor < reference.length:
            raise ValueError("HWM ego window requires the current image anchor")
        steps = validate_action_steps(action_steps, reference.length)
        expected = np.arange(anchor + 1, anchor + 1 + len(steps))
        if not np.array_equal(steps, np.where(expected < reference.length, expected, -1)):
            raise ValueError("HWM ego window requires consecutive future steps from the anchor")
        header = self.read_metadata(reference)
        metadata = dict(header["metadata"])
        shard_size = metadata["num_steps_per_shard"]
        if shard_size is not None:
            # HWM reads the anchor shard and, when needed, at most its next shard.
            if len(steps) > shard_size:
                raise ValueError("HWM ego horizon cannot exceed a metadata shard")
            offset = anchor % shard_size
            end = (anchor // shard_size + 1 + (shard_size - offset < len(steps))) * shard_size
            steps = np.where(steps < end, steps, -1)
        present = steps >= 0
        stride = shard_size or reference.length
        shards = sorted(set((steps[present] // stride).tolist()))
        actions = np.zeros((len(steps), 14), dtype=np.float32)
        observed_valid = np.zeros(len(steps), dtype=bool)
        master_present = None
        with self.store.transaction(Path(reference.path) / "meta") as transaction:
            for shard in shards:
                start = shard * stride
                prefix = f"{reference.uuid}/" + (f"{shard}/" if shard_size else "")
                observed = self.store.get(Path(reference.path) / "meta",
                                          prefix + "observation/robot_state/joint_positions",
                                          array=True, transaction=transaction)
                if observed.shape != (min(stride, reference.length - start), 14):
                    raise ValueError("HWM ego joint shard must be [T,14]")
                select = present & (steps // stride == shard)
                raw = observed[steps[select] - start]
                observed_valid[select] = np.isfinite(raw).all(axis=1)
                if self.family != "robotwin":
                    observed_valid[select] &= ((raw > -3.14) & (raw < 3.14)).all(axis=1)
                    raw = np.clip(raw, -3.14, 3.14)
                actions[select] = raw
                if self.family in ("agilex", "interna1"):
                    master = self.store.get(Path(reference.path) / "meta",
                                            prefix + "observation/robot_state/master_joint_positions",
                                            array=True, optional=True, transaction=transaction)
                    if master_present is not None and master_present != (master is not None):
                        raise ValueError("incomplete optional master joint sequence")
                    master_present = master is not None
                    if master is not None:
                        if master.shape != observed.shape:
                            raise ValueError("master and observed joint layouts differ")
                        if self.family == "interna1" and self.action_conversion["gripper_source"] != "master":
                            raise ValueError("HWM InternA1 uses master gripper when available")
                        if self.action_conversion["gripper_source"] == "master":
                            actions[np.ix_(select, [6, 13])] = master[steps[select] - start][:, [6, 13]]
        if shards and self.action_conversion["gripper_source"] == "master" and master_present is not True:
            raise ValueError("HWM ego master gripper is missing")
        semantics = ("absolute_observed_joint_target_with_master_gripper"
                     if self.action_conversion["gripper_source"] == "master" else "absolute_observed_joint_target")
        valid = np.broadcast_to(observed_valid[:, None], actions.shape) & np.isfinite(actions)
        values, valid = self._convert_eef(reference, None, actions, valid, semantics, anchor)
        self._eef_metadata(metadata)
        metadata.update(action_alignment="hwm_consecutive_future_from_image_anchor",
                        gripper_indices=[0, 8], raw_action_width=16, anchor_step=anchor,
                        static_threshold=0.0, camera_anchor=anchor, action_steps=steps.tolist(),
                        media_validation="decode_on_access_not_all_frames_verified")
        return EpisodeWindow(reference, header["instruction"], header["cameras"], values, valid,
                             HWM_TCP_FIELDS, eef_semantics(self.action_conversion), metadata,
                             camera=header.get("camera"), extras=header.get("extras", {}))

    def read_image(self, reference, step, camera):
        if not 0 <= step < reference.length:
            raise IndexError("image step outside episode")
        original = self.image_camera(reference, camera)
        image_camera = f"rgb_{original}" if self.family == "behavior" else original
        shard, key = Path(reference.path) / "image", f"{reference.uuid}/{image_camera}/{step}"
        return self._decode_with_retry(shard, key, self.store.get(shard, key), reference, step, camera)

    def read_images(self, reference, steps, camera):
        steps = tuple(steps)
        if not steps or any(not 0 <= step < reference.length for step in steps):
            raise ValueError("batched images require valid steps")
        original = self.image_camera(reference, camera)
        image_camera = f"rgb_{original}" if self.family == "behavior" else original
        shard = Path(reference.path) / "image"
        keys = [f"{reference.uuid}/{image_camera}/{step}" for step in steps]
        payloads = self.store.get_many(shard, keys)
        images = []
        try:
            for step, key, payload in zip(steps, keys, payloads):
                images.append(self._decode_with_retry(shard, key, payload, reference, step, camera))
        except BaseException:
            for image in images:
                image.close()
            raise
        return images

    def _decode_with_retry(self, shard, key, payload, reference, step, camera):
        try:
            return self.decode_image(payload, reference, step, camera)
        except OSError:
            pass
        for delay in (0.02, 0.04):
            time.sleep(delay)
            try:
                return self.decode_image(self.store.get(shard, key), reference, step, camera)
            except OSError as error:
                last_error = error
        worker = get_worker_info()
        context = (f"HWM image decode failed after 3 attempts: source={reference.source} shard={shard} "
                   f"episode={reference.uuid} frame={step} camera={camera} key={key} "
                   f"rank={os.environ.get('RANK', '0')} worker={worker.id if worker else 'main'}: {last_error}")
        logging.getLogger(__name__).warning("%s", context)
        raise CorruptHWMImageError(context) from last_error

    def image_camera(self, reference, camera):
        mapping = self.read_metadata(reference)["metadata"]["camera_mapping"]
        if camera not in mapping:
            if tuple(mapping) == ("top",):
                raise ValueError("only the primary camera 'top' may be read")
            raise ValueError(f"camera {camera!r} is not mapped for {reference.uuid}")
        return mapping[camera]

    def decode_image(self, payload, reference, step, camera):
        if isinstance(payload, np.ndarray):
            if self.family == "libero" and payload.dtype == np.uint8 and payload.ndim == 3 and payload.shape[2] == 3:
                return Image.fromarray(payload[::-1, :, ::-1].copy())
            if payload.dtype != np.uint8 or payload.ndim > 2 or (payload.ndim == 2 and 1 not in payload.shape):
                raise ValueError("image arrays must be encoded uint8 bytes, not ambiguous raw BGR/RGB")
            payload = payload.tobytes()
        if not isinstance(payload, bytes):
            raise ValueError("expected encoded image bytes")
        with data_phase("trajectory_image_decode"), Image.open(io.BytesIO(payload)) as image:
            image_read_details(path=str(Path(reference.path) / "image"), episode_id=reference.uuid,
                               frame=step, camera=camera, encoded_bytes=len(payload),
                               width=image.width, height=image.height, format=image.format)
            image.load()
            result = image.convert("RGB")
        if self.family == "libero":
            flipped = result.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            result.close()
            return flipped
        return result

    def close(self):
        self.store.close()
        self.headers.clear()
        self.ego_frames.clear()
        self.eef_fk = None


register_adapter("hwm_lmdb", HWMTrajectoryAdapter)
