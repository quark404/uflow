"""HWM's selected primary-camera frame for Piper TCP training."""

import hashlib
import json
from pathlib import Path

import numpy as np


CAMERAS = {
    "horizon_beijing": "middle",
    "horizon_shanghai": "middle",
    "horizon_shanghai_fold_clothes": "middle",
    "horizon_agilex_piper": "front",
    "horizon_shanghai_lowcam": "middle",
    "horizon_shanghai_highcam": "middle",
    "agilex": "mid",
    "horizon_giga_piper": "middle",
    "table30v2_aloha": "cam_high",
    "interna1_agile_split_aloha": "head",
    "robotwin2_0_piper": "head_camera",
}

TABLE30_CALIBRATION_SHA256 = "11e623f1a97f2e4cc9d94155f3e1567855248b3b1f7bf4727954515a3373b354"

# HWM's RoboTwin Piper config, base-to-world.
ROBOTWIN_BASE_TO_WORLD = np.array([
    [0, -1, 0, 0],
    [1, 0, 0, -0.45],
    [0, 0, 1, 0.75],
    [0, 0, 0, 1],
], dtype=np.float64)


def camera_from_base(store, reference, family, config, anchor=None):
    """Return HWM's camera-from-base for one anchor or each episode step."""
    camera = CAMERAS[reference.source]
    if anchor is not None and (type(anchor) is not int or not 0 <= anchor < reference.length):
        raise ValueError("HWM ego conversion needs a valid observation anchor")
    if family == "table30v2":
        payload = Path(config["camera_calibration_path"]).read_bytes()
        if hashlib.sha256(payload).hexdigest() != config["camera_calibration_sha256"]:
            raise ValueError("Table30 camera calibration SHA256 mismatch")
        try:
            matrix = np.asarray(json.loads(payload)["calibration"]["aloha"][camera], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("invalid HWM Table30 camera calibration") from error
        matrix = np.linalg.inv(matrix)
    else:
        extrinsics = store.get(Path(reference.path) / "meta", f"{reference.uuid}/extrinsic")
        if not isinstance(extrinsics, dict):
            raise ValueError("HWM ego camera extrinsics must be a mapping")
        key = "middle" if camera == "mid" and camera not in extrinsics else camera
        if key not in extrinsics:
            raise ValueError(f"missing HWM ego camera extrinsic: {camera}")
        value = extrinsics[key]
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        matrix = np.asarray(value, dtype=np.float64)
        if matrix.ndim == 3:
            if len(matrix) != reference.length:
                raise ValueError("dynamic camera extrinsic length disagrees with episode")
            if anchor is not None:
                matrix = matrix[anchor]
        if family == "robotwin" and matrix.shape[-2:] == (3, 4):
            padded = np.broadcast_to(np.eye(4), (*matrix.shape[:-2], 4, 4)).copy()
            padded[..., :3, :] = matrix
            matrix = padded
        if family == "interna1":
            matrix = np.linalg.inv(matrix)
        elif family == "robotwin":
            matrix = matrix @ ROBOTWIN_BASE_TO_WORLD
    if matrix.shape[-2:] != (4, 4) or matrix.ndim not in (2, 3) or not np.isfinite(matrix).all():
        raise ValueError("HWM ego camera transform must be finite homogeneous matrices")
    rotation = matrix[..., :3, :3]
    if (not np.allclose(matrix[..., 3, :], [0, 0, 0, 1], atol=1e-5)
            or not np.allclose(np.swapaxes(rotation, -1, -2) @ rotation, np.eye(3), atol=1e-5)
            or not np.allclose(np.linalg.det(rotation), 1, atol=1e-5)):
        raise ValueError("HWM ego camera transform is not rigid")
    return matrix
