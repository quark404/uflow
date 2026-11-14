"""Pinned HWM source conversion, independent of training and temporal sampling."""

from dataclasses import dataclass
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from juice.data.trajectories.piper_eef import rigid_transform
from juice.data.trajectories.hwm import HWMTrajectoryAdapter
from juice.data.trajectories.schema import register_adapter


@lru_cache(maxsize=49)
def _source_contract(name):
    contracts = json.loads(Path(__file__).with_name("hwm_contracts.json").read_text())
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
    def __init__(self, source, common_from_base):
        import pytorch_kinematics as pk
        import torch

        self.contract = source_contract(source)
        if self.contract["kind"] != "joint_fk":
            raise ValueError("Joint FK requires a joint-space source")
        self.source = source
        self.frame = rigid_transform(common_from_base, (4, 4))
        recipe = self.contract["kinematics"]
        payload = Path(recipe["urdf_path"]).read_bytes()
        if hashlib.sha256(payload).hexdigest() != recipe["urdf_sha256"]:
            raise ValueError("HWM source URDF SHA256 mismatch")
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
        if controller_contract != "verified_stationary_osc_local_005_05":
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
        rotation = (Rotation.from_quat(state[rows, 3:7][:, [1, 2, 3, 0]])
                    * Rotation.from_rotvec(0.5 * control[rows, 3:6]))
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


def target_joint_semantics(source, native_semantics="absolute_observed_joint_target"):
    if _source_contract(source)["family"] in ("agilex", "interna1"):
        if native_semantics not in (
                "absolute_observed_joint_target", "absolute_observed_joint_target_with_master_gripper",
                "absolute_observed_joint_target_with_optional_master_gripper"):
            raise ValueError("Unsupported native joint semantics for the optional-master target policy")
        return "absolute_observed_joint_target_with_optional_master_gripper"
    return native_semantics


def representation_normalization(source, representation, native_semantics, *, observed=False, xyz_stats=None):
    from juice.data.trajectories.hwm import joint_fields

    contract = source_contract(source)
    if contract["kind"] != "joint_fk" or len(contract["kinematics"]["arm_link_keys"]) != 2:
        raise ValueError("Training representations currently require an arm-only dual robot")
    statistics = np.asarray(contract["joint_min_max"], dtype=np.float64)
    native_fields, grippers = joint_fields(len(statistics), contract["family"])
    if len(grippers) != 2 or len(native_fields) != sum(
            len(links) + 1 for links in contract["kinematics"]["arm_link_keys"]):
        raise ValueError("Body/auxiliary joints require an explicit separate training schema")
    if representation == "joint":
        fields = native_fields
        scale, shift = statistics.T.tolist()
    elif representation in ("eef7", "eef8"):
        fields = tcp_fields(2, representation)
        width = 7 if representation == "eef7" else 8
        scale, shift = np.ones(len(fields)), np.zeros(len(fields))
        if representation == "eef7":
            scale.reshape(2, width)[:, 3:6] = np.pi
        if xyz_stats is not None:
            if representation != "eef8":
                raise ValueError("XYZ statistics currently require EEF8 actions")
            minimum = np.asarray(xyz_stats["minimum"], dtype=np.float64)
            maximum = np.asarray(xyz_stats["maximum"], dtype=np.float64)
            if (minimum.shape != (2, 3) or maximum.shape != (2, 3)
                    or not np.isfinite(minimum).all() or not np.isfinite(maximum).all()
                    or not (maximum > minimum).all()):
                raise ValueError("XYZ statistics need finite nondegenerate per-arm min/max")
            scale.reshape(2, width)[:, :3] = (maximum - minimum) / 2
            shift.reshape(2, width)[:, :3] = (maximum + minimum) / 2
        scale.reshape(2, width)[:, -1] = statistics[list(grippers), 0]
        shift.reshape(2, width)[:, -1] = statistics[list(grippers), 1]
        scale, shift = scale.tolist(), shift.tolist()
    else:
        raise ValueError("Representation must be joint, eef7 or eef8")
    result = {"mode": "hwm_affine", "fields": list(fields), "scale": scale, "shift": shift,
            "semantics": ("actual_observed_state_at_t_not_master_or_command" if observed else
                          f"hwm_joint_target:{representation}:{target_joint_semantics(source, native_semantics)}"),
            "provenance": {"method": "hwm_joint_or_tcp_gripper_affine_rotvec_pi_v1",
                           "source": source, "representation": representation,
                           "observed": observed, "hwm_config": contract["config"],
                           "contract_sha256": hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest(),
                           "xyz": "meters_unscaled", "rotation": "rotvec_div_pi_or_unit_qwxyz",
                           "clipping": False}}
    if xyz_stats is not None:
        result["provenance"]["xyz"] = "train_catalog_minmax_to_minus1_1"
        result["provenance"]["xyz_statistics_sha256"] = hashlib.sha256(
            json.dumps(xyz_stats, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    return result


def training_representation_source(source, action, state=None, *, calibration_provenance, rotation_branch=None,
                                   xyz_stats=None):
    from copy import deepcopy
    from juice.data.trajectories.normalization import resolve_normalization

    source = deepcopy(source)
    if source.get("adapter") != "hwm_lmdb" or source.get("action_conversion") is not None:
        raise ValueError("Select representations on an unconverted native HWM source")
    native = resolve_normalization(source["normalization"])
    if native["mode"] != "hwm_affine":
        raise ValueError("Native source must declare its HWM action semantics")
    if rotation_branch is not None and (action != "eef7" or rotation_branch != "window_continuous_v1"):
        raise ValueError("rotation_branch=window_continuous_v1 requires EEF7 actions")
    if xyz_stats is not None:
        expected = ("train_catalog_full_frame_xyz_minmax_v1", source["name"], "base", "eef8")
        actual = (xyz_stats.get("method"), xyz_stats.get("source"), xyz_stats.get("frame"),
                  xyz_stats.get("representation"))
        if (action != "eef8" or state not in (None, "eef8") or actual != expected or xyz_stats.get("version") != 1
                or xyz_stats.get("validation_seed") != 4242 or len(xyz_stats.get("validation_episodes", [])) != 100
                or xyz_stats.get("urdf_sha256") != _source_contract(source["name"])["kinematics"]["urdf_sha256"]):
            raise ValueError("XYZ statistics require the matching EEF8 source, FK and validation split")
        digest = hashlib.sha256()
        with Path(source["catalog"]).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != xyz_stats.get("catalog_sha256"):
            raise ValueError("XYZ statistics catalog does not match the training source")
    source["adapter"] = "hwm_representation_lmdb"
    source["representations"] = {
        "action": action, "state": state or "joint", "frame": "base",
        "common_from_base": np.eye(4).tolist(),
        "calibration_provenance": calibration_provenance}
    if rotation_branch is not None:
        source["representations"]["rotation_branch"] = rotation_branch
    if xyz_stats is not None:
        source["representations"]["xyz_stats"] = xyz_stats
    source["normalization"] = representation_normalization(source["name"], action, native["semantics"],
                                                            xyz_stats=xyz_stats)
    if state is not None:
        source["state_normalization"] = representation_normalization(
            source["name"], state, native["semantics"], observed=True, xyz_stats=xyz_stats)
    else:
        source.pop("state_normalization", None)
    return source


class HWMRepresentationAdapter(HWMTrajectoryAdapter):
    def configure(self, source):
        from copy import deepcopy

        source = deepcopy(source)
        self.representation_config = source.pop("representations", None)
        config = self.representation_config
        required = {"action", "state", "frame", "common_from_base", "calibration_provenance"}
        if (not isinstance(config, dict) or not required <= set(config)
                or set(config) - required - {"rotation_branch", "xyz_stats"}
                or (config.get("rotation_branch") is not None
                    and (config["action"] != "eef7" or config["rotation_branch"] != "window_continuous_v1"))
                or any(config[key] not in ("joint", "eef7", "eef8") for key in ("action", "state"))
                or source.get("action_conversion") is not None):
            raise ValueError("Representations require explicit joint/eef7/eef8 action/state and no prior conversion")
        validate_source_conversion(
            {key: config[key] for key in required - {"action", "state"}} | {"type": "hwm_source_tcp_v1"},
            source["options"]["family"], source["name"], source["options"].get("setting_type"))
        super().configure(source)
        self.representation_fk = HWMJointConverter(source["name"], config["common_from_base"])
        if len(self.representation_fk.tcp_slots) != len(self.representation_fk.links):
            raise ValueError("This representation loader requires arm-only joints; body sources need their own schema")

    def _represent_joints(self, values, valid, representation):
        if representation == "joint":
            if values.ndim != 2 or values.shape[1] != self.representation_fk.width or valid.shape != values.shape:
                raise ValueError("Native joint layout disagrees with the pinned robot")
            rows = (valid & np.isfinite(values)).all(axis=1)
            mask = np.broadcast_to(rows[:, None], values.shape).copy()
            return np.where(mask, values, 0).astype(np.float32), mask
        return self.representation_fk.convert(values, valid).representation(representation)

    def _convert_action(self, episode):
        fields, semantics = episode.action_fields, episode.action_semantics
        native_units = episode.metadata["action_units"]
        config = self.representation_config
        episode.action_targets, episode.action_valid = self._represent_joints(
            episode.action_targets, episode.action_valid, config["action"])
        arms = len(self.representation_fk.tcp_slots)
        if config["action"] != "joint":
            episode.action_fields = tcp_fields(arms, config["action"])
            width = 7 if config["action"] == "eef7" else 8
            episode.metadata.update(
                gripper_indices=list(range(width - 1, arms * width, width)),
                action_units=(["meter"] * 3 + (["rotation_vector_radian"] * 3 if width == 7 else ["unit_quaternion"] * 4)
                              + ["native_gripper_coordinate"]) * arms)
        target_semantics = target_joint_semantics(self.config["name"], semantics)
        episode.action_semantics = f"hwm_joint_target:{config['action']}:{target_semantics}"
        episode.metadata.update(
            representations=dict(config), native_action_semantics=semantics,
            state_fields=list(fields if config["state"] == "joint" else tcp_fields(arms, config["state"])),
            state_units=(list(native_units) if config["state"] == "joint" else
                         (["meter"] * 3 + (["rotation_vector_radian"] * 3 if config["state"] == "eef7"
                                          else ["unit_quaternion"] * 4) + ["native_gripper_coordinate"]) * arms),
            state_semantics="actual_observed_state_at_t_not_master_or_command",
            coordinate_frame=config["frame"], raw_action_width=len(episode.action_fields),
            urdf_sha256=self.representation_fk.contract["kinematics"]["urdf_sha256"])
        return episode

    def read_episode(self, reference):
        episode = self._convert_action(super().read_episode(reference))
        observed = episode.observations["observation/robot_state/joint_positions"]
        episode.observations["robot/state"], episode.observations["robot/state_valid"] = self._represent_joints(
            observed, np.isfinite(observed), self.representation_config["state"])
        episode.validate()
        return episode

    def read_window(self, reference, action_steps, *, anchor=None):
        from juice.data.trajectories.schema import EpisodeWindow

        if self.family in ("agilex", "robotwin"):
            return self._convert_action(super().read_window(reference, action_steps, anchor=anchor))
        return EpisodeWindow.from_episode(self.read_episode(reference), action_steps)

    def read_state(self, reference, anchor):
        if type(anchor) is not int or not 0 <= anchor < reference.length:
            raise ValueError("State must be read at a valid current-frame anchor")
        metadata = self.read_metadata(reference)["metadata"]
        shard_size = metadata["num_steps_per_shard"]
        stride = shard_size or reference.length
        prefix = f"{reference.uuid}/" + (f"{anchor // stride}/" if shard_size else "")
        suffix = "observation/robot_state/joint_positions"
        observed = self.store.get(Path(reference.path) / "meta", prefix + suffix, array=True)
        if observed.ndim != 2 or len(observed) != min(stride, reference.length - anchor // stride * stride):
            raise ValueError("Observed state shard length disagrees with index")
        observed = observed[anchor % stride:anchor % stride + 1]
        values, valid = self._represent_joints(observed, np.isfinite(observed), self.representation_config["state"])
        return values[0], valid[0]

    def close(self):
        super().close()
        self.representation_fk = None


register_adapter("hwm_representation_lmdb", HWMRepresentationAdapter)
