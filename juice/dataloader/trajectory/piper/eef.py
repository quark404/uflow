"""Explicit, opt-in conversion of recorded dual-Piper Cartesian observations."""

import re

import numpy as np


EEF_FIELDS = tuple(f"{arm}_{field}" for arm in ("left", "right")
                   for field in ("x", "y", "z", "rx", "ry", "rz", "gripper"))
HWM_TCP_FIELDS = tuple(f"{arm}_{field}" for arm in ("left", "right")
                       for field in ("gripper", "x", "y", "z", "qw", "qx", "qy", "qz"))


def rigid_transform(value, shape):
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != shape or not np.isfinite(matrix).all():
        raise ValueError(f"rigid transform must be finite with shape {shape}")
    rotations = matrix[..., :3, :3]
    if (not np.allclose(matrix[..., 3, :], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(np.swapaxes(rotations, -1, -2) @ rotations, np.eye(3), atol=1e-6)
            or not np.allclose(np.linalg.det(rotations), 1, atol=1e-6)):
        raise ValueError("transform must be a proper homogeneous rigid transform")
    return matrix


def validate_gripper_config(config):
    if not isinstance(config["frame"], str) or not re.fullmatch(r"[a-zA-Z0-9_]+", config["frame"]):
        raise ValueError("EEF frame must be an explicit, identifier-safe calibrated frame")
    if config["gripper_source"] not in ("master", "observed"):
        raise ValueError("EEF gripper_source must be master or observed")
    if not isinstance(config["calibration_provenance"], str) or not config["calibration_provenance"].strip():
        raise ValueError("EEF calibration provenance is required")
    try:
        closed = np.asarray(config["gripper_closed"], dtype=np.float64)
        opened = np.asarray(config["gripper_open"], dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("EEF gripper endpoints must be two finite numbers") from error
    if closed.shape != (2,) or opened.shape != (2,) or not np.isfinite([closed, opened]).all() or np.any(closed == opened):
        raise ValueError("EEF gripper endpoints must be two distinct finite pairs")


def validate_piper_eef_config(config, family):
    keys = {"type", "frame", "gripper_source", "gripper_closed", "gripper_open", "calibration_provenance"}
    kind = config.get("type") if isinstance(config, dict) else None
    if kind == "piper_recorded_xyzw_v2":
        keys |= {"common_from_base", "candidate_from_tcp"}
    if kind not in ("piper_recorded_xyzw_v1", "piper_recorded_xyzw_v2") or set(config) != keys:
        raise ValueError("EEF conversion requires the complete recorded Piper contract")
    if family != "agilex":
        raise ValueError("recorded Piper conversion only supports the AgileX family")
    validate_gripper_config(config)
    if kind == "piper_recorded_xyzw_v2":
        rigid_transform(config["common_from_base"], (4, 4))
        rigid_transform(config["candidate_from_tcp"], (2, 4, 4))


def gripper_openness(joints, config, native_semantics):
    expected = ("absolute_observed_joint_target_with_master_gripper" if config["gripper_source"] == "master"
                else "absolute_observed_joint_target")
    if native_semantics != expected:
        raise ValueError("EEF gripper source disagrees with episode master/observed semantics")
    grip = (joints[:, [6, 13]] - np.asarray(config["gripper_closed"])) / (
        np.asarray(config["gripper_open"]) - np.asarray(config["gripper_closed"]))
    if np.any((grip < 0) | (grip > 1)):
        raise ValueError("Piper gripper outside calibrated closed/open endpoints")
    return grip


def piper_cartesian_to_eef(cartesian, joints, valid, config, native_semantics):
    """Convert [xyz,xyzw] to the candidate HWM Piper TCP, without changing source data."""
    cartesian = np.asarray(cartesian, dtype=np.float64)
    joints = np.asarray(joints)
    valid = np.asarray(valid, dtype=bool)
    count = len(joints)
    if cartesian.shape != (count, 2, 7) or joints.shape != (count, 14) or valid.shape != joints.shape:
        raise ValueError("Piper EEF requires Cartesian [T,2,7] and joint/valid [T,14]")
    gripper_openness(joints[:0], config, native_semantics)

    present = valid.all(axis=1)
    finite = np.isfinite(cartesian).all(axis=(1, 2)) & np.isfinite(joints[:, [6, 13]]).all(axis=1)
    norms = np.linalg.norm(cartesian[:, :, 3:7], axis=-1)
    if np.any(present[:, None] & finite[:, None] & (np.abs(norms - 1) > 1e-3)):
        raise ValueError("Piper Cartesian quaternions are not unit xyzw")
    rows = present & finite
    output = np.zeros((count, 14), dtype=np.float32)
    if rows.any():
        pose = cartesian[rows]
        q = pose[:, :, 3:7] / norms[rows, :, None]
        # T_recorded = T_tcp @ (Rz(pi/2), [0,0,-0.14]).
        x, y, z, w = np.moveaxis(q, -1, 0)
        q_tcp = np.stack(((x - y) / np.sqrt(2), (x + y) / np.sqrt(2),
                          (z - w) / np.sqrt(2), (w + z) / np.sqrt(2)), axis=-1)
        q_tcp = np.where(q_tcp[..., 3:4] < 0, -q_tcp, q_tcp)
        v, scalar = q_tcp[..., :3], q_tcp[..., 3]
        magnitude = np.linalg.norm(v, axis=-1)
        factor = np.divide(2 * np.arctan2(magnitude, scalar), magnitude,
                           out=np.full_like(magnitude, 2.0), where=magnitude > 1e-12)
        # The fixed offset is along z, so recorded and TCP z axes coincide.
        z_axis = np.stack((2 * (x * z + w * y), 2 * (y * z - w * x),
                           1 - 2 * (x * x + y * y)), axis=-1)
        grip = gripper_openness(joints[rows], config, native_semantics)
        eef = np.concatenate((pose[..., :3] + 0.14 * z_axis, v * factor[..., None], grip[..., None]), axis=-1)
        if config.get("type") == "piper_recorded_xyzw_v2":
            try:
                from scipy.spatial.transform import Rotation
            except ImportError as error:
                raise ImportError("Piper recorded v2 needs the optional juice[piper-eef] dependencies") from error
            matrices = np.broadcast_to(np.eye(4), (*eef.shape[:2], 4, 4)).copy()
            matrices[..., :3, :3] = Rotation.from_rotvec(eef[..., 3:6].reshape(-1, 3)).as_matrix().reshape(-1, 2, 3, 3)
            matrices[..., :3, 3] = eef[..., :3]
            matrices = (rigid_transform(config["common_from_base"], (4, 4)) @ matrices
                        @ rigid_transform(config["candidate_from_tcp"], (2, 4, 4)))
            eef[..., :3] = matrices[..., :3, 3]
            eef[..., 3:6] = Rotation.from_matrix(matrices[..., :3, :3].reshape(-1, 3, 3)).as_rotvec().reshape(-1, 2, 3)
        output[rows] = eef.reshape(-1, 14)
    mask = np.broadcast_to(rows[:, None], output.shape).copy()
    return output, mask


def eef_semantics(config):
    if config["type"] in ("hwm_piper_tcp_v1", "hwm_piper_ego_v1"):
        return f"absolute_hwm_tcp_pose_native_gripper_{config['frame']}"
    return f"absolute_observed_tcp_rotvec_{config['gripper_source']}_gripper_openness_{config['frame']}"
