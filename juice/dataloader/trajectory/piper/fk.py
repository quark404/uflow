"""Opt-in, source-specific Piper FK for observed joint trajectories."""

import hashlib
import re
from pathlib import Path

import numpy as np

from juice.dataloader.trajectory.piper.eef import eef_semantics, rigid_transform


# URDF chain positions and TCP links are from the corresponding HWM settings.
FK_SOURCES = {
    "horizon_beijing": ("agilex", "horizon_piper_435_low_beijing", (0, 8), ("left_link6_tcp", "right_link6_tcp"), ()),
    "horizon_shanghai": ("agilex", "horizon_piper_435_low_shanghai", (0, 8), ("left_link6_tcp", "right_link6_tcp"), ()),
    "horizon_shanghai_fold_clothes": ("agilex", "horizon_piper_435_high", (0, 8), ("left_link6_tcp", "right_link6_tcp"), ()),
    "horizon_agilex_piper": ("agilex", "horizon_agilex_piper", (0, 8), ("left_link6_tcp", "right_link6_tcp"), ()),
    "horizon_shanghai_lowcam": ("agilex", "horizon_piper_435_low_shanghai", (0, 8), ("left_link6_tcp", "right_link6_tcp"), ()),
    "horizon_shanghai_highcam": ("agilex", "horizon_piper_435_high", (0, 8), ("left_link6_tcp", "right_link6_tcp"), ()),
    "agilex": ("agilex", "agilex", (0, 8), ("left_link6_tcp", "right_link6_tcp"), ()),
    "horizon_giga_piper": ("agilex", "horizon_piper_435_low_shanghai", (0, 8), ("left_link6_tcp", "right_link6_tcp"), ()),
    "table30v2_aloha": ("table30v2", "aloha", (0, 8), ("left_link6_tcp", "right_link6_tcp"), ()),
    "interna1_agile_split_aloha": ("interna1", "interna1_agile_split_aloha", (1, 9), ("left/link6_tcp", "right/link6_tcp"), ("lifting_joint",)),
    "robotwin2_0_piper": ("robotwin", "piper", (0, 8), ("left_link6_tcp", "right_link6_tcp"), ()),
}

HWM_URDF_SHA256 = {
    "agilex": "a51af052dc34de4b0630207f2df6d67444e2e9f2a75719bff1b40b7b3fc4c7a2",
    "table30v2": "a51af052dc34de4b0630207f2df6d67444e2e9f2a75719bff1b40b7b3fc4c7a2",
    "interna1": "a1b55c862a7b180f9ef03ad58b0f96a8d094a77f9b1adc95808e8c3947f365ec",
    "robotwin": "feed1958561bb1b40b851c45962d5a590114c7c63a78727ae56a1a4c555ab65e",
}


def validate_piper_fk_config(config, family, source_name, setting):
    from juice.dataloader.trajectory.piper.eef import validate_gripper_config

    if not isinstance(config, dict):
        raise ValueError("Piper FK requires a configuration mapping")
    ego = config.get("type") == "hwm_piper_ego_v1"
    hwm = config.get("type") in ("hwm_piper_tcp_v1", "hwm_piper_ego_v1")
    required = {"type", "frame", "gripper_source", "calibration_provenance",
                "urdf_path", "urdf_sha256"}
    if not ego:
        required.add("common_from_base")
    elif family == "table30v2":
        required |= {"camera_calibration_path", "camera_calibration_sha256"}
    if not hwm:
        required |= {"gripper_closed", "gripper_open", "tcp_from_link", "fixed_joints"}
    if set(config) != required or config.get("type") not in ("piper_fk_urdf_v1", "hwm_piper_tcp_v1", "hwm_piper_ego_v1"):
        raise ValueError("Piper FK requires the complete conversion contract")
    preset = FK_SOURCES.get(source_name)
    if preset is None or (family, setting) != preset[:2]:
        raise ValueError("Piper FK source, family and setting are not a supported combination")
    if hwm:
        if (not isinstance(config["frame"], str) or not re.fullmatch(r"[a-zA-Z0-9_]+", config["frame"])
                or config["gripper_source"] not in ("master", "observed")
                or not isinstance(config["calibration_provenance"], str)
                or not config["calibration_provenance"].strip()):
            raise ValueError("HWM TCP requires explicit frame, gripper source and calibration provenance")
        if family in ("robotwin", "table30v2") and config["gripper_source"] != "observed":
            raise ValueError("HWM RoboTwin/Table30 Piper uses observed gripper")
        if ego and config["frame"] != "hwm_ego_camera":
            raise ValueError("HWM ego conversion requires frame=hwm_ego_camera")
        if ego and family == "table30v2":
            from juice.dataloader.trajectory.piper.ego import TABLE30_CALIBRATION_SHA256

            if (not isinstance(config["camera_calibration_path"], str)
                    or not Path(config["camera_calibration_path"]).is_absolute()
                    or config["camera_calibration_sha256"] != TABLE30_CALIBRATION_SHA256):
                raise ValueError("Table30 needs the pinned HWM camera calibration path and SHA256")
    else:
        validate_gripper_config(config)
    if not isinstance(config["urdf_path"], str) or not Path(config["urdf_path"]).is_absolute():
        raise ValueError("Piper FK URDF path must be absolute")
    if not isinstance(config["urdf_sha256"], str) or not re.fullmatch(r"[a-f0-9]{64}", config["urdf_sha256"]):
        raise ValueError("Piper FK needs the exact lowercase SHA256 of its URDF")
    if hwm and config["urdf_sha256"] != HWM_URDF_SHA256[family]:
        raise ValueError("HWM TCP requires the source's pinned HWM URDF SHA256")
    transform = None if ego else rigid_transform(config["common_from_base"], (4, 4))
    if hwm and not ego:
        if config["frame"] == "base" and not np.allclose(transform, np.eye(4), atol=1e-8):
            raise ValueError("base frame requires an identity common_from_base")
    elif not hwm:
        rigid_transform(config["tcp_from_link"], (2, 4, 4))
        fixed = config["fixed_joints"]
        if (not isinstance(fixed, dict) or set(fixed) != set(preset[4])
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) for v in fixed.values())):
            raise ValueError(f"Piper FK requires explicit fixed joints: {preset[4]}")


def hwm_tcp_normalization(config, family, source_name, setting):
    """Reproduce HWM's default min-max on the gripper slot only."""
    from juice.dataloader.trajectory.piper.eef import HWM_TCP_FIELDS

    validate_piper_fk_config(config, family, source_name, setting)
    if config["type"] not in ("hwm_piper_tcp_v1", "hwm_piper_ego_v1"):
        raise ValueError("HWM TCP statistics require the HWM TCP conversion")
    if family in ("agilex", "interna1"):
        gripper = [(0.03857, 0.03633)] * 2
        hwm_config = "config_agilex_dataset.py" if family == "agilex" else "config_interna1_dataset.py"
    elif family == "table30v2":
        gripper = [(0.05555, 0.05285), (0.05485, 0.05225)]
        hwm_config = "config_table30v2_dataset.py"
    else:
        gripper = [(0.5, 0.5)] * 2
        hwm_config = "config_robotwin_dataset.py"
    scale, shift = np.ones(16), np.zeros(16)
    for arm, (arm_scale, arm_shift) in enumerate(gripper):
        scale[arm * 8], shift[arm * 8] = arm_scale, arm_shift
    return {
        "mode": "hwm_affine", "fields": list(HWM_TCP_FIELDS), "semantics": eef_semantics(config),
        "scale": scale.tolist(), "shift": shift.tolist(),
        "provenance": {
            "method": "hwm_tcp_slot_min_max_v1",
            "config": "starVLA/config/holobrain_data_configs/" + hwm_config,
            "setting": setting, "action_conversion": config,
            "formula": "(action - shift) / scale; gripper only, no clipping",
        },
    }


class PiperFK:
    def __init__(self, config, family, source_name, setting):
        validate_piper_fk_config(config, family, source_name, setting)
        try:
            import pytorch_kinematics as pk
            import torch
            from scipy.spatial.transform import Rotation
        except ImportError as error:
            raise ImportError("Piper FK needs the optional juice[piper-eef] dependencies") from error
        self.Rotation = Rotation
        payload = Path(config["urdf_path"]).read_bytes()
        if hashlib.sha256(payload).hexdigest() != config["urdf_sha256"]:
            raise ValueError("Piper FK URDF SHA256 mismatch")
        self.chain = pk.build_chain_from_urdf(payload)
        self.names = self.chain.get_joint_parameter_names()
        preset = FK_SOURCES[source_name]
        self.ids = [list(range(start, start + 6)) for start in preset[2]]
        if len(self.names) != len(self.chain.get_joints()) or max(self.ids[1]) >= len(self.names):
            raise ValueError("Piper FK URDF joint indexing disagrees with HWM")
        expected = [[f"{side}{separator}joint{i}" for i in range(1, 7)]
                    for side, separator in (("left", "/" if family == "interna1" else "_"),
                                            ("right", "/" if family == "interna1" else "_"))]
        if [[self.names[i] for i in ids] for ids in self.ids] != expected:
            raise ValueError("Piper FK URDF joint names/order disagree with source preset")
        hwm = config["type"] in ("hwm_piper_tcp_v1", "hwm_piper_ego_v1")
        fixed = {name: 0.0 for name in preset[4]} if hwm else config["fixed_joints"]
        if not set(fixed) <= set(self.names):
            raise ValueError("Piper FK fixed joint not found in URDF")
        self.links = preset[3]
        self.fixed = fixed
        self.common_from_base = (np.eye(4) if config["type"] == "hwm_piper_ego_v1"
                                 else rigid_transform(config["common_from_base"], (4, 4)))
        self.tcp_from_link = (np.broadcast_to(np.eye(4), (2, 4, 4))
                              if hwm
                              else rigid_transform(config["tcp_from_link"], (2, 4, 4)))
        self.config = config
        self.chain.to(dtype=torch.float32)

    def convert(self, joints, valid, native_semantics, common_from_base=None):
        import torch

        from juice.dataloader.trajectory.piper.eef import gripper_openness

        joints = np.asarray(joints)
        valid = np.asarray(valid, dtype=bool)
        if joints.ndim != 2 or joints.shape[1] != 14 or valid.shape != joints.shape:
            raise ValueError("Piper FK needs joint/valid [T,14]")
        rows = valid.all(axis=1) & np.isfinite(joints).all(axis=1)
        hwm = self.config["type"] in ("hwm_piper_tcp_v1", "hwm_piper_ego_v1")
        output = np.zeros((len(joints), 16 if hwm else 14), dtype=np.float32)
        expected = ("absolute_observed_joint_target_with_master_gripper" if self.config["gripper_source"] == "master"
                    else "absolute_observed_joint_target")
        if native_semantics != expected:
            raise ValueError("EEF gripper source disagrees with episode master/observed semantics")
        if rows.any():
            grip = (joints[rows][:, [6, 13]] if hwm
                    else gripper_openness(joints[rows], self.config, native_semantics))
            values = torch.zeros((int(rows.sum()), len(self.names)), dtype=torch.float32)
            for name, value in self.fixed.items():
                values[:, self.names.index(name)] = float(value)
            for arm, ids in enumerate(self.ids):
                values[:, ids] = torch.as_tensor(joints[rows, arm * 7:arm * 7 + 6], dtype=torch.float32)
            with torch.no_grad():
                poses = self.chain.forward_kinematics(values)
                try:
                    matrices = np.stack([poses[key].get_matrix().cpu().numpy() for key in self.links], axis=1)
                except KeyError as error:
                    raise ValueError(f"Piper FK TCP link missing in URDF: {error}") from error
            transform = self.common_from_base if common_from_base is None else np.asarray(common_from_base)
            if transform.shape == (len(joints), 4, 4):
                transform = transform[rows, None]
            elif transform.shape != (4, 4):
                raise ValueError("FK frame transform must be [4,4] or [T,4,4]")
            matrices = transform @ matrices @ self.tcp_from_link
            if not np.isfinite(matrices).all():
                raise ValueError("Piper FK produced nonfinite TCP matrices")
            rotation = self.Rotation.from_matrix(matrices[..., :3, :3].reshape(-1, 3, 3))
            if hwm:
                xyzw = rotation.as_quat().reshape(-1, 2, 4)
                wxyz = xyzw[..., [3, 0, 1, 2]]
                wxyz = np.where(wxyz[..., :1] < 0, -wxyz, wxyz)
                values = np.concatenate((grip[..., None], matrices[..., :3, 3], wxyz), axis=-1)
            else:
                values = np.concatenate((matrices[..., :3, 3], rotation.as_rotvec().reshape(-1, 2, 3),
                                         grip[..., None]), axis=-1)
            output[rows] = values.reshape(-1, output.shape[1])
        elif not hwm:
            # Validate semantics even when the requested window is entirely padding.
            gripper_openness(np.empty((0, 14)), self.config, native_semantics)
        return output, np.broadcast_to(rows[:, None], output.shape).copy()


def validate_conversion(config, family, source_name, setting):
    from juice.dataloader.trajectory.piper.eef import validate_piper_eef_config

    if isinstance(config, dict) and config.get("type") in ("piper_fk_urdf_v1", "hwm_piper_tcp_v1", "hwm_piper_ego_v1"):
        validate_piper_fk_config(config, family, source_name, setting)
    else:
        validate_piper_eef_config(config, family)


__all__ = ["PiperFK", "validate_conversion", "eef_semantics", "hwm_tcp_normalization"]
