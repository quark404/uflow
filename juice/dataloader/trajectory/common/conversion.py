"""Pinned HWM source conversion, independent of training and temporal sampling."""

from dataclasses import dataclass
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from juice.dataloader.trajectory.piper.eef import rigid_transform


ROBOCASA_OSC_SOURCES = ("robocasa_pretrain", "robocasa_pretrain_mg")
ROBOCASA_OSC_V1 = "robocasa_panda_omron_base_osc_eef8_v1"
ROBOCASA_BASE_LIMITS = (0.005, 0.5)
ROBOCASA_GRIPPER_TOLERANCE = (0.005, 0.02)
ROBOCASA_TOP_CAMERA = "robot0_agentview_left"


def robocasa_osc_coordinates():
    return {
        "action": "eef8", "state": "eef8", "frame": "episode_initial_mobilebase0_center",
        "common_from_base": np.eye(4).tolist(),
        "calibration_provenance": "PandaOmron_MJCF_and_RoboSuite_1.5.2_OSC_POSE",
        "osc": {
            "version": ROBOCASA_OSC_V1, "controller_origin": "robot0_right_center",
            "observed_origin": "mobilebase0_center", "tcp_point": "gripper0_right_grip_site",
            "tcp_axes": "robot0_right_hand", "rotation_delta": "base_axis_angle_left_multiply",
            "translation_scale_m": 0.05, "rotation_scale_rad": 0.5,
            "control_mode": -1, "base_motion": "zero",
            "base_drift_limit_m_deg": list(ROBOCASA_BASE_LIMITS),
            "alignment": "raw_command_t_to_destination_t_plus_1_first_invalid",
            "gripper": "command_(1-u)/2_observed_(left-right)/0.08_unclipped",
            "observed_gripper_tolerance": list(ROBOCASA_GRIPPER_TOLERANCE),
            "top_camera": ROBOCASA_TOP_CAMERA,
        },
    }


def validate_robocasa_osc(source, coordinates, options):
    if (source not in ROBOCASA_OSC_SOURCES or coordinates != robocasa_osc_coordinates()
            or options["family"] != "robocasa" or options.get("setting_type") is not None
            or options.get("camera", ROBOCASA_TOP_CAMERA) != ROBOCASA_TOP_CAMERA
            or options.get("record_filters") != {
                "if_mobile": False, "if_mimicgen": source == "robocasa_pretrain_mg"}):
        raise ValueError("Explicit RoboCasa OSC EEF8 requires the pinned source, controller and frame")


@lru_cache(maxsize=49)
def _source_contract(name):
    if name == "robodojo_v21":
        return {"family": "robotwin", "setting": "arx_x5", "kind": "native_unverified",
                "kinematics": None, "joint_min_max": None,
                "config": "examples/simBenchmarks/RoboDojo/train_files/data_registry/data_config.py"}
    contracts = json.loads(Path(__file__).with_name("hwm_contracts.json").read_text())
    if name == "robotwin2_clean_2500":
        name = "robotwin2_0"
    if name not in contracts["sources"]:
        raise ValueError(f"Unknown HWM source: {name}")
    return contracts["sources"][name]


def source_contract(name):
    from copy import deepcopy

    return deepcopy(_source_contract(name))


@dataclass
class ConvertedState:
    robot_state: np.ndarray
    valid: np.ndarray
    tcp_slots: tuple[int, ...]
    auxiliary: dict[str, np.ndarray]
    has_joint_coordinates: bool = False

    def representation(self, name):
        if name == "joint":
            if not self.has_joint_coordinates:
                raise ValueError("This source has no converted joint coordinates; inverse FK is not inferred")
            return self.robot_state[..., 0].copy(), self.valid[..., 0].copy()
        if name == "eef7":
            return self.tcp("rotvec")
        if name == "eef8":
            values, mask = self.tcp("qwxyz")
            order = np.arange(values.shape[1]).reshape(-1, 8)[:, [1, 2, 3, 4, 5, 6, 7, 0]].reshape(-1)
            return values[:, order], mask[:, order]
        if name == "hwm_tcp8":
            return self.tcp("qwxyz")
        raise ValueError("Representation must be joint, eef7, eef8 or hwm_tcp8")

    def tcp(self, representation="qwxyz"):
        from scipy.spatial.transform import Rotation

        values = self.robot_state[:, self.tcp_slots]
        mask = self.valid[:, self.tcp_slots]
        if not self.tcp_slots:
            raise ValueError("This source has no robot TCP/gripper slots")
        if representation == "qwxyz":
            flat_shape = (len(values), len(self.tcp_slots) * 8)
            return values.reshape(flat_shape), mask.reshape(flat_shape)
        if representation != "rotvec":
            raise ValueError("TCP representation must be qwxyz or rotvec")
        output = np.zeros((*values.shape[:2], 7), dtype=np.float32)
        rows = mask.all(axis=-1)
        if rows.any():
            quat = values[rows, 4:8][:, [1, 2, 3, 0]]
            output[rows] = np.concatenate(
                (values[rows, 1:4], Rotation.from_quat(quat).as_rotvec(), values[rows, :1]), axis=-1)
        flat_shape = (len(values), len(self.tcp_slots) * 7)
        return output.reshape(flat_shape), np.repeat(rows[..., None], 7, axis=-1).reshape(flat_shape)


class HWMJointConverter:
    def __init__(self, source, common_from_base, *, verify_urdf=False):
        import pytorch_kinematics as pk
        import torch

        self.contract = source_contract(source)
        if self.contract["kind"] != "joint_fk":
            raise ValueError("Joint FK requires a joint-space source")
        self.source = source
        self.frame = rigid_transform(common_from_base, (4, 4))
        recipe = self.contract["kinematics"]
        payload = Path(recipe["urdf_path"]).read_bytes()
        if verify_urdf and hashlib.sha256(payload).hexdigest() != recipe["urdf_sha256"]:
            raise ValueError(f"{source}: URDF content disagrees with the pinned SHA-256")
        self.chain = pk.build_chain_from_urdf(payload)
        self.chain.to(dtype=torch.float32)
        self.names = self.chain.get_joint_parameter_names()
        self.ids = recipe.get("arm_joint_id")
        if self.ids is None:
            self.ids = [[self.names.index(name) for name in arm] for arm in recipe["arm_joint_names"]]
        self.links = recipe["arm_link_keys"]
        self.fingers = recipe.get("finger_keys", [[] for _ in self.links])
        self.offsets = recipe.get("ee_to_gripper", [None for _ in self.links])
        if (len(self.ids) != len(self.links) or len(self.fingers) != len(self.links)
                or len(self.offsets) != len(self.links)
                or any(len(ids) != len(links) for ids, links in zip(self.ids, self.links))
                or any(index < 0 or index >= len(self.names) for ids in self.ids for index in ids)):
            raise ValueError("HWM source chain layout mismatch")
        self.packed_indices = []
        self.tcp_slots = []
        cursor = 0
        for links, fingers, offset in zip(self.links, self.fingers, self.offsets):
            if fingers and offset is not None:
                raise ValueError("Finger links and synthetic TCP are mutually exclusive")
            self.packed_indices.extend(range(cursor, cursor + len(links)))
            cursor += len(links)
            if fingers or offset is not None:
                self.tcp_slots.append(cursor)
                self.packed_indices.append(cursor)
                cursor += 1
        if self.contract["family"] == "agibot":
            self.packed_indices = list(range(16)) + [18, 19]
        self.width = cursor

    def convert(self, joints, valid):
        import torch
        from scipy.spatial.transform import Rotation

        joints, valid = np.asarray(joints), np.asarray(valid, dtype=bool)
        family = self.contract["family"]
        expected = 23 if family == "behavior" else 20 if family == "agibot" else self.width
        if joints.ndim != 2 or joints.shape[1] != expected or valid.shape != joints.shape:
            raise ValueError(f"{self.source} requires joint/valid [T,{expected}]")
        packed = joints[:, self.packed_indices]
        rows = (valid[:, self.packed_indices] & np.isfinite(packed)).all(axis=1)
        output = np.zeros((len(joints), self.width, 8), dtype=np.float32)
        if rows.any():
            values = torch.zeros((int(rows.sum()), len(self.names)), dtype=torch.float32)
            cursor = 0
            for ids, fingers, offset in zip(self.ids, self.fingers, self.offsets):
                values[:, ids] = torch.as_tensor(packed[rows, cursor:cursor + len(ids)], dtype=torch.float32)
                cursor += len(ids) + bool(fingers or offset is not None)
            with torch.no_grad():
                poses = self.chain.forward_kinematics(values)
            states = []
            for links, fingers, offset in zip(self.links, self.fingers, self.offsets):
                matrices = [poses[key].get_matrix().cpu().numpy() for key in links + fingers]
                if offset is not None:
                    matrices.append(matrices[len(links) - 1] @ rigid_transform(offset, (4, 4)))
                matrices = self.frame @ np.stack(matrices, axis=1)
                quat = Rotation.from_matrix(matrices[..., :3, :3].reshape(-1, 3, 3)).as_quat()
                quat = quat[:, [3, 0, 1, 2]].reshape(*matrices.shape[:2], 4)
                quat = np.where(quat[..., :1] < 0, -quat, quat)
                state = np.concatenate((matrices[..., :3, 3], quat), axis=-1)
                if fingers or offset is not None:
                    state = np.concatenate((state[:, :len(links)], state[:, len(links):].mean(axis=1, keepdims=True)), axis=1)
                states.append(state)
            output[rows] = np.concatenate((packed[rows, :, None], np.concatenate(states, axis=1)), axis=-1)
        auxiliary = {}
        if family == "agibot":
            auxiliary["head_joint_state"] = joints[:, 16:18].copy()
            auxiliary["head_valid"] = valid[:, 16:18] & np.isfinite(joints[:, 16:18])
        elif family == "behavior":
            auxiliary["mobile_state"] = joints[:, 20:].copy()
            auxiliary["mobile_valid"] = valid[:, 20:] & np.isfinite(joints[:, 20:])
        return ConvertedState(output, np.broadcast_to(rows[:, None, None], output.shape).copy(),
                              tuple(self.tcp_slots), auxiliary, has_joint_coordinates=True)


def convert_control(source, control, ee_state=None, *, controller_contract):
    from scipy.spatial.transform import Rotation

    contract = source_contract(source)
    control = np.asarray(control, dtype=np.float64)
    if control.ndim != 2 or control.shape[1] != 7:
        raise ValueError("Single-arm control requires [T,7]")
    rows = np.isfinite(control).all(axis=1)
    output = np.zeros((len(control), 1, 8), dtype=np.float32)
    if contract["kind"] == "native_xyz_rotvec":
        if controller_contract != "verified_absolute_xyz_rotvec":
            raise ValueError("LIBERO pack absolute controller provenance must be verified")
        if not rows.any():
            return ConvertedState(output, np.zeros_like(output, dtype=bool), (0,), {})
        position = control[rows, :3]
        rotation = Rotation.from_rotvec(control[rows, 3:6])
    elif contract["kind"] == "osc_local_delta":
        published_osc = source in ROBOCASA_OSC_SOURCES and controller_contract == ROBOCASA_OSC_V1
        if not published_osc and controller_contract != "verified_stationary_osc_local_005_05":
            raise ValueError("RoboCasa requires verified stationary/base mode and local OSC scales")
        state = np.asarray(ee_state, dtype=np.float64)
        if state.shape != control.shape:
            raise ValueError("RoboCasa needs matching [T,7] xyz/qwxyz observations")
        rows &= np.isfinite(state).all(axis=1)
        if not np.allclose(np.linalg.norm(state[rows, 3:7], axis=1), 1, atol=1e-5):
            raise ValueError("RoboCasa observation quaternion must be unit qwxyz")
        if not rows.any():
            return ConvertedState(output, np.zeros_like(output, dtype=bool), (0,), {})
        position = state[rows, :3] + 0.05 * control[rows, :3]
        observed_rotation = Rotation.from_quat(state[rows, 3:7][:, [1, 2, 3, 0]])
        delta = Rotation.from_rotvec(0.5 * control[rows, 3:6])
        rotation = delta * observed_rotation if published_osc else observed_rotation * delta
    else:
        raise ValueError("This source is not a single-arm control source")
    if rows.any():
        quat = rotation.as_quat()[:, [3, 0, 1, 2]]
        quat = np.where(quat[:, :1] < 0, -quat, quat)
        output[rows, 0] = np.concatenate(((1 - control[rows, 6:7]) / 2, position, quat), axis=1)
    return ConvertedState(output, np.broadcast_to(rows[:, None, None], output.shape).copy(), (0,), {})


def align_control_destination(converted):
    values = np.zeros_like(converted.robot_state)
    valid = np.zeros_like(converted.valid)
    values[1:], valid[1:] = converted.robot_state[:-1], converted.valid[:-1]
    return ConvertedState(values, valid, converted.tcp_slots, converted.auxiliary)


def robocasa_base_pose(observations, length):
    from scipy.spatial.transform import Rotation

    xyz = np.asarray(observations["observation/base_position"], dtype=np.float64)
    quat = np.asarray(observations["observation/base_rotation"], dtype=np.float64)
    if (xyz.shape != (length, 3) or quat.shape != (length, 4) or not np.isfinite(xyz).all()
            or not np.allclose(np.linalg.norm(quat, axis=1), 1, atol=1e-5)):
        raise ValueError("RoboCasa requires finite observed base XYZ and unit qwxyz at every step")
    return xyz, Rotation.from_quat(quat[:, [1, 2, 3, 0]])


def project_robocasa_osc(episode):
    from scipy.spatial.transform import Rotation

    arrays = episode.observations
    source, length = episode.ref.source, episode.ref.length
    base_xyz, base_rotation = robocasa_base_pose(arrays, length)
    from_world = base_rotation[0].inv()
    offsets = from_world.apply(base_xyz - base_xyz[0])
    rotation = from_world * base_rotation
    grip = arrays["action/gripper"].reshape(length, 1)
    targets = convert_control(source, np.concatenate((arrays["action/osc_action"], grip), axis=1),
                              arrays["observation/ee_state"], controller_contract=ROBOCASA_OSC_V1)
    state = convert_observations(source, arrays, np.eye(4), state_contract="verified_hwm_robocasa_qwxyz_width008")
    for converted in (targets, state):
        rows = converted.valid[:, 0].all(axis=1)
        if rows.any():
            tcp = converted.robot_state[rows, 0].astype(np.float64)
            quat = (rotation[rows] * Rotation.from_quat(tcp[:, [5, 6, 7, 4]])).as_quat()[:, [3, 0, 1, 2]]
            tcp[:, 1:4] = rotation[rows].apply(tcp[:, 1:4]) + offsets[rows]
            tcp[:, 4:8] = np.where(quat[:, :1] < 0, -quat, quat)
            converted.robot_state[rows, 0] = tcp
    return align_control_destination(targets).representation("eef8"), state.representation("eef8")


def convert_human_transforms(transforms, confidence, common_from_world):
    from scipy.spatial.transform import Rotation

    transforms, confidence = np.asarray(transforms), np.asarray(confidence)
    if transforms.ndim != 4 or transforms.shape[-2:] != (4, 4) or confidence.shape != transforms.shape[:2]:
        raise ValueError("Human transforms/confidence require [T,K,4,4] and [T,K]")
    rows = np.isfinite(transforms).all(axis=(-1, -2)) & np.isfinite(confidence) & (confidence > 0)
    output = np.zeros((*confidence.shape, 8), dtype=np.float32)
    if rows.any():
        poses = rigid_transform(common_from_world, (4, 4)) @ transforms[rows]
        if (not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-5)
                or not np.allclose(poses[:, :3, :3].transpose(0, 2, 1) @ poses[:, :3, :3], np.eye(3), atol=1e-5)
                or not np.allclose(np.linalg.det(poses[:, :3, :3]), 1, atol=1e-5)):
            raise ValueError("Human poses must be rigid transforms")
        quat = Rotation.from_matrix(poses[:, :3, :3]).as_quat()[:, [3, 0, 1, 2]]
        quat = np.where(quat[:, :1] < 0, -quat, quat)
        output[rows] = np.concatenate((confidence[rows, None], poses[:, :3, 3], quat), axis=-1)
    return ConvertedState(output, np.broadcast_to(rows[..., None], output.shape).copy(), (), {})


def convert_episode_targets(episode, common_from_base, *, controller_contract=None):
    contract = source_contract(episode.ref.source)
    if contract["kind"] == "joint_fk":
        return HWMJointConverter(episode.ref.source, common_from_base).convert(
            episode.action_targets, episode.action_valid)
    arrays = episode.observations
    if contract["kind"] == "human_keypoints":
        return convert_human_transforms(arrays["joint_state/transforms"],
                                        arrays["joint_state/confidences"], common_from_base)
    if contract["kind"] == "native_xyz_rotvec":
        result = convert_control(episode.ref.source, arrays["action"], controller_contract=controller_contract)
    else:
        base = arrays.get("action/base_motion")
        mode = arrays.get("action/control_mode")
        if (base is None or mode is None or not np.isfinite(base).all() or not np.isfinite(mode).all()
                or not np.allclose(base, 0) or not np.allclose(mode, -1)):
            raise ValueError("RoboCasa conversion requires recorded zero base motion and control_mode=-1")
        result = convert_control(
            episode.ref.source,
            np.concatenate((arrays["action/osc_action"], arrays["action/gripper"].reshape(-1, 1)), axis=1),
            arrays["observation/ee_state"], controller_contract=controller_contract)
    result = align_control_destination(result)
    rows = episode.action_valid.all(axis=1)
    result.valid &= rows[:, None, None]
    result.robot_state[~result.valid] = 0
    return _transform_tcp(result, common_from_base)


def _transform_tcp(result, common_from_base):
    transform = rigid_transform(common_from_base, (4, 4))
    selected = result.valid.all(axis=-1)
    if selected.any():
        from scipy.spatial.transform import Rotation

        values = result.robot_state[selected]
        result.robot_state[selected, 1:4] = values[:, 1:4] @ transform[:3, :3].T + transform[:3, 3]
        rotation = Rotation.from_matrix(transform[:3, :3]) * Rotation.from_quat(values[:, 4:8][:, [1, 2, 3, 0]])
        quat = rotation.as_quat()[:, [3, 0, 1, 2]]
        result.robot_state[selected, 4:8] = np.where(quat[:, :1] < 0, -quat, quat)
    return result


def convert_observations(source, observations, common_from_base, *, state_contract=None, joint_converter=None):
    contract = source_contract(source)
    family = contract["family"]
    if contract["kind"] == "human_keypoints":
        raise ValueError("Human observations are excluded from robot action/state conversion")
    if contract["kind"] == "joint_fk":
        suffix = ("observation/robot_state/joint_position" if family == "behavior"
                  else "observation/robot_state/joint_positions")
        if suffix not in observations:
            raise ValueError("Native observed joints are required; action targets cannot substitute for state")
        joints = np.asarray(observations[suffix])
        extra = ("observation/robot_state/gripper_position" if family == "droid"
                 else "observation/robot_state/mobile_traj" if family == "behavior" else None)
        if extra is not None:
            if extra not in observations:
                raise ValueError(f"Missing observed state: {extra}")
            values = np.asarray(observations[extra])
            joints = np.concatenate((joints, values.reshape(len(joints), -1)), axis=1)
        converter = joint_converter or HWMJointConverter(source, common_from_base)
        if converter.source != source or not np.allclose(converter.frame, rigid_transform(common_from_base, (4, 4))):
            raise ValueError("Observed state converter must match source and frame")
        return converter.convert(joints, np.isfinite(joints))
    expected = ("verified_hwm_libero_rotvec_tcp_width008" if family == "libero"
                else "verified_hwm_robocasa_qwxyz_width008")
    if state_contract != expected:
        raise ValueError(f"Observed EEF state requires explicit provenance: {expected}")
    if any(key not in observations for key in ("observation/ee_state", "observation/gripper_state")):
        raise ValueError("Observed EEF pose and two finger positions are required; command gripper is not state")
    from scipy.spatial.transform import Rotation

    pose = np.asarray(observations["observation/ee_state"], dtype=np.float64)
    fingers = np.asarray(observations["observation/gripper_state"], dtype=np.float64)
    width = 6 if family == "libero" else 7
    if pose.ndim != 2 or pose.shape[1] != width or fingers.shape != (len(pose), 2):
        raise ValueError(f"{source} observed pose/fingers require [T,{width}] and [T,2]")
    rows = np.isfinite(pose).all(axis=1) & np.isfinite(fingers).all(axis=1)
    output = np.zeros((len(pose), 1, 8), dtype=np.float32)
    if rows.any():
        if family == "libero":
            rotation = (Rotation.from_rotvec(pose[rows, 3:6])
                        * Rotation.from_matrix([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]))
        else:
            if not np.allclose(np.linalg.norm(pose[rows, 3:7], axis=1), 1, atol=1e-5):
                raise ValueError("Observed RoboCasa quaternion must be unit qwxyz")
            rotation = Rotation.from_quat(pose[rows, 3:7][:, [1, 2, 3, 0]])
        quat = rotation.as_quat()[:, [3, 0, 1, 2]]
        quat = np.where(quat[:, :1] < 0, -quat, quat)
        gripper = (fingers[rows, :1] - fingers[rows, 1:2]) / 0.08
        output[rows, 0] = np.concatenate((gripper, pose[rows, :3], quat), axis=1)
    result = ConvertedState(output, np.broadcast_to(rows[:, None, None], output.shape).copy(), (0,), {})
    return _transform_tcp(result, common_from_base)


def validate_source_conversion(config, family, source, setting):
    contract = source_contract(source)
    required = {"type", "frame", "common_from_base", "calibration_provenance"}
    if contract["kind"] in ("native_xyz_rotvec", "osc_local_delta"):
        required.add("controller_contract")
    if (set(config) != required or config["type"] != "hwm_source_tcp_v1"
            or (family, setting) != (contract["family"], contract["setting"])
            or contract["kind"] == "human_keypoints"):
        raise ValueError("Source TCP conversion requires an exact supported source/family/setting contract")
    if not isinstance(config["frame"], str) or not config["frame"].strip():
        raise ValueError("Source TCP frame must be explicit")
    if not isinstance(config["calibration_provenance"], str) or not config["calibration_provenance"].strip():
        raise ValueError("Source TCP calibration provenance must be explicit")
    transform = rigid_transform(config["common_from_base"], (4, 4))
    if config["frame"] == "base" and not np.allclose(transform, np.eye(4), atol=1e-8):
        raise ValueError("base frame requires identity common_from_base")


def tcp_fields(arms, representation="hwm_tcp8"):
    fields = {
        "hwm_tcp8": ("gripper", "x", "y", "z", "qw", "qx", "qy", "qz"),
        "eef8": ("x", "y", "z", "qw", "qx", "qy", "qz", "gripper"),
        "eef7": ("x", "y", "z", "rotvec_x", "rotvec_y", "rotvec_z", "gripper"),
    }
    if representation not in fields:
        raise ValueError("TCP fields require eef7, eef8 or hwm_tcp8")
    return tuple(f"arm_{arm}_{field}" for arm in range(arms)
                 for field in fields[representation])
