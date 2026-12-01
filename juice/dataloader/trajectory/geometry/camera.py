"""Calibration helpers; T_a_b maps coordinates from frame b into frame a."""

import numpy as np


def intrinsics_matrix(intrinsics):
    values = np.asarray(intrinsics, dtype=np.float64)
    if values.shape == (4,):
        fx, fy, cx, cy = values
        values = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    if values.shape != (3, 3) or not np.isfinite(values).all():
        raise ValueError("camera intrinsics must be finite 3x3 or [fx, fy, cx, cy]")
    return values.copy()


def camera_from_base(camera):
    matrix = np.asarray(camera.extrinsics, dtype=np.float64)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1])
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-6)):
        raise ValueError("camera extrinsics must be a finite rigid 4x4 transform")
    if camera.extrinsics_direction == "T_cam_base":
        return matrix.copy()
    if camera.extrinsics_direction == "T_base_cam":
        return np.linalg.inv(matrix)
    raise ValueError("extrinsics_direction must be T_cam_base or T_base_cam")


def scale_intrinsics(intrinsics, original_size, output_size, *, crop_origin=(0, 0), crop_size=None):
    """Crop at (top, left), then resize; sizes are (height, width)."""
    height, width = original_size if crop_size is None else crop_size
    output_height, output_width = output_size
    top, left = crop_origin
    if min(height, width, output_height, output_width) <= 0:
        raise ValueError("image sizes must be positive")
    crop = np.array([[1, 0, -left], [0, 1, -top], [0, 0, 1]], dtype=np.float64)
    scale = np.diag([output_width / width, output_height / height, 1])
    return scale @ crop @ intrinsics_matrix(intrinsics)
