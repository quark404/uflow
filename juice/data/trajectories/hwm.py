"""Native trajectory adapters without HWM imports, FK, resampling or normalization."""

from collections import OrderedDict
import io
from pathlib import Path

import numpy as np
from PIL import Image

from juice.data.lmdb_reader import unpack
from juice.data.trajectories.schema import Episode, EpisodeRef, register_adapter
from juice.data.trajectories.storage import HWMStore


PRIMARY_CAMERAS = {
    "robotwin": ("head_camera",), "abc130k": ("top",),
    "agilex": ("front", "middle", "mid"), "agibot": ("head",),
    "droid": ("ext1",), "egodex": ("camera",), "interna1": ("head",),
    "libero": ("agentview",), "table30v2": ("cam_global", "cam_high"),
    "behavior": ("head",), "rh20t": (), "robocasa": ("robot0_agentview_left",),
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
    dual = family in ("robotwin", "abc130k", "agilex", "interna1", "table30v2") and width in (14, 16)
    if not dual and width not in (7, 8):
        raise ValueError(f"unsupported native joint layout: {family}, width={width}")
    arm_width = width // 2 if dual else width
    fields = tuple(f"{side}_{field}" for side in (("left", "right") if dual else ("arm",))
                   for field in [*(f"joint_{number}" for number in range(1, arm_width)), "gripper"])
    return fields, (arm_width - 1, width - 1) if dual else (width - 1,)


class HWMTrajectoryAdapter:
    def __init__(self):
        self.store = HWMStore()
        self.headers = OrderedDict()
        self.config = None

    def configure(self, source):
        from juice.data.trajectories.abc130k_annotations import annotation_config

        self.config = source
        self.family = source.get("options", {}).get("family")
        if self.family not in PRIMARY_CAMERAS:
            raise ValueError(f"unsupported HWM family: {self.family}")
        self.options = source.get("options", {})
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
            with self.store.environment(path / "index").begin() as transaction:
                for key, payload in transaction.cursor():
                    if key == b"__len__":
                        continue
                    record = unpack(payload)
                    if record.get("error") or not self.accepts(record) or (wanted and record.get("uuid") not in wanted):
                        continue
                    identity, length = record.get("uuid"), record.get("num_steps")
                    if not isinstance(identity, str) or not identity or type(length) is not int or length < 2:
                        continue
                    if identity in seen:
                        raise ValueError(f"duplicate selected trajectory UUID: {identity}")
                    seen.add(identity)
                    if len(references) < limit:
                        references.append(EpisodeRef(source["name"], source["split"], str(path.resolve()), key.decode(),
                                                     identity, record.get("task_name", record.get("task", "")), length))
        if not references or set(wanted) - {reference.uuid for reference in references}:
            raise ValueError("requested episodes are absent, filtered or invalid")
        return references

    def read_metadata(self, reference):
        identity = (reference.path, reference.uuid)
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
            cameras = list(PRIMARY_CAMERAS[self.family])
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
        else:
            candidates = [camera for camera in PRIMARY_CAMERAS[self.family] if camera in cameras]
        camera = preferred or next(iter(candidates), None)
        if camera not in cameras:
            raise ValueError("no verified primary camera; provide an explicit source camera override")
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
            candidates = [(info.get("instruction"), "meta_data.instruction"),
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
                    "camera_mapping": {"top": camera}, "instruction_origin": origin,
                    "family": self.family, "setting_type": self.options.get("setting_type"),
                    "task_name": task_name or info.get("task_name", ""),
                    "normalization": "deferred_raw_native_values", "goal_kind": "episode_end_not_verified_success"}
        if metadata_length != reference.length:
            metadata.update(source_metadata_length=metadata_length, retained_index_length=reference.length,
                            length_policy="index_length_authoritative_all_loaded_sequences_must_agree")
        if self.family == "egodex":
            names = names if names is not None else info.get("transform_names")
            if not isinstance(names, (list, tuple)) or not names or len(set(names)) != len(names):
                raise ValueError("EgoDex requires distinct transform_names at the global meta key")
            metadata["transform_names"] = list(names)
        header = {"instruction": instruction, "cameras": ("top",), "metadata": metadata}
        self.headers[identity] = header
        while len(self.headers) > 8:
            self.headers.popitem(last=False)
        return header

    def read_episode(self, reference):
        header = self.read_metadata(reference)
        metadata = dict(header["metadata"])
        observations = {}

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
                fields = ("osc_x", "osc_y", "osc_z", "osc_rx", "osc_ry", "osc_rz", "gripper")
                semantics = "native_robocasa_osc_control_from_previous_observation"
            if actions.shape != (reference.length, 7):
                raise ValueError("native end-effector control must have seven fields")
            command, grippers = True, (6,)
            valid = np.isfinite(actions)
        else:
            suffix = "observation/robot_state/joint_position" if self.family == "behavior" else "observation/robot_state/joint_positions"
            actions = read(suffix).astype(np.float32, copy=True)
            if self.family == "droid":
                grip = read("observation/robot_state/gripper_position").reshape(reference.length, 1)
                actions = np.concatenate((actions, grip), axis=1)
            if actions.ndim != 2:
                raise ValueError("joint state must be [T,D]")
            fields, grippers = joint_fields(actions.shape[1], self.family)
            if self.family in ("abc130k", "agilex", "interna1"):
                master = read("observation/robot_state/master_joint_positions", optional=self.family != "abc130k")
                if master is not None:
                    if master.shape != actions.shape:
                        raise ValueError("master and observed joint layouts differ")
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
            if self.family == "droid":
                skip = read("observation/timestamp/skip_action").reshape(-1).astype(bool)
                valid[skip] = False
                metadata["skip_action_policy"] = "mask_at_original_destination_step_no_frame_compression"
        actions = np.asarray(actions, dtype=np.float32)
        valid &= np.isfinite(actions)
        if command:
            actions = np.concatenate((np.zeros_like(actions[:1]), actions[:-1]))
            valid = np.concatenate((np.zeros_like(valid[:1]), valid[:-1]))
        metadata.update(action_alignment="command_t_minus_1_to_observation_t" if command else "observed_target_at_t",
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
            units[column] = "native_gripper_coordinate"
        metadata["action_units"] = units
        frame_valid = np.ones((reference.length, 1), dtype=bool)
        if self.family == "rh20t":
            info = self.store.get(Path(reference.path) / "meta", f"{reference.uuid}/meta_data")
            camera = metadata["camera_mapping"]["top"]
            shifts = np.asarray(info.get("image_time_shift", {}).get(camera, []), dtype=np.float64)
            if shifts.shape != (reference.length,):
                raise ValueError("RH20T primary camera needs per-frame timestamp offsets")
            frame_valid[:, 0] = np.isfinite(shifts) & (np.abs(shifts) < 200)
            metadata["image_time_shift_limit_ms"] = 200
        episode = Episode(reference, header["instruction"], ("top",), actions, valid, frame_valid,
                          fields, semantics, metadata, observations=observations)
        if self.annotations is not None:
            from juice.data.trajectories.abc130k_annotations import attach_annotations

            attach_annotations(episode, self.annotations,
                               lambda: self.store.sequence(reference, "timestamp", metadata["num_steps_per_shard"]))
        episode.validate()
        return episode

    def read_image(self, reference, step, camera):
        if camera != "top":
            raise ValueError("only the primary camera 'top' may be read")
        if not 0 <= step < reference.length:
            raise IndexError("image step outside episode")
        original = self.read_metadata(reference)["metadata"]["camera_mapping"][camera]
        image_camera = f"rgb_{original}" if self.family == "behavior" else original
        payload = self.store.get(Path(reference.path) / "image", f"{reference.uuid}/{image_camera}/{step}")
        if isinstance(payload, np.ndarray):
            if self.family == "libero" and payload.dtype == np.uint8 and payload.ndim == 3 and payload.shape[2] == 3:
                return Image.fromarray(payload[::-1, :, ::-1].copy())
            if payload.dtype != np.uint8 or payload.ndim > 2 or (payload.ndim == 2 and 1 not in payload.shape):
                raise ValueError("image arrays must be encoded uint8 bytes, not ambiguous raw BGR/RGB")
            payload = payload.tobytes()
        if not isinstance(payload, bytes):
            raise ValueError("expected encoded image bytes")
        with Image.open(io.BytesIO(payload)) as image:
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


register_adapter("hwm_lmdb", HWMTrajectoryAdapter)
