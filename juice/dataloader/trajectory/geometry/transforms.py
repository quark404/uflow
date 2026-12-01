"""Batched rigid poses with explicit frame and quaternion conventions."""

import numpy as np

from juice.dataloader.trajectory.geometry.camera import camera_from_base


OPENCV_RDF_TO_FLU = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float64)


def pose_to_matrix(pose, rotation="quat_wxyz"):
    from scipy.spatial.transform import Rotation

    pose = np.asarray(pose)
    widths = {"quat_wxyz": 7, "quat_xyzw": 7, "rotvec": 6}
    if rotation not in widths or pose.ndim < 1 or pose.shape[-1] != widths[rotation]:
        raise ValueError("pose must end in xyz and the declared quaternion or rotvec")
    flat = pose.reshape(-1, pose.shape[-1])
    if rotation == "rotvec":
        rotations = Rotation.from_rotvec(flat[:, 3:6]).as_matrix()
    else:
        quaternion = flat[:, 3:7]
        if rotation == "quat_wxyz":
            quaternion = quaternion[:, [1, 2, 3, 0]]
        rotations = Rotation.from_quat(quaternion).as_matrix()
    result = np.broadcast_to(np.eye(4), (len(flat), 4, 4)).copy()
    result[:, :3, :3], result[:, :3, 3] = rotations, flat[:, :3]
    return result.reshape(*pose.shape[:-1], 4, 4)


def matrix_to_pose(matrix, rotation="quat_wxyz"):
    from scipy.spatial.transform import Rotation

    matrix = np.asarray(matrix)
    if matrix.ndim < 2 or matrix.shape[-2:] != (4, 4):
        raise ValueError("pose matrix must end in 4x4")
    flat = matrix.reshape(-1, 4, 4)
    rotations = Rotation.from_matrix(flat[:, :3, :3])
    if rotation == "rotvec":
        angles = rotations.as_rotvec()
    elif rotation in ("quat_wxyz", "quat_xyzw"):
        angles = rotations.as_quat()
        if rotation == "quat_wxyz":
            angles = angles[:, [3, 0, 1, 2]]
    else:
        raise ValueError("rotation must be quat_wxyz, quat_xyzw or rotvec")
    return np.concatenate((flat[:, :3, 3], angles), axis=-1).reshape(*matrix.shape[:-2], -1)


def transform_eef_pose(pose, *, target_frame="base", source_frame="base", camera=None,
                       rotation="quat_wxyz", R_cam_to_canonical_base=None):
    """Transform absolute poses; ROS camera axes must already be FLU."""
    frames = ("base", "camera", "camera_base")
    if source_frame not in frames or target_frame not in frames:
        raise ValueError("frame must be base, camera or camera_base")
    if source_frame == target_frame:
        return pose
    if camera is None:
        raise ValueError("camera calibration is required for a frame conversion")
    cam_base = camera_from_base(camera)
    from_base = {"base": np.eye(4), "camera": cam_base}
    if "camera_base" in (source_frame, target_frame):
        if R_cam_to_canonical_base is None:
            if camera.frame_convention == "opencv":
                axes = OPENCV_RDF_TO_FLU
            elif camera.frame_convention == "ros":
                axes = np.eye(3)
            else:
                raise ValueError("provide canonical axes for this camera convention")
        else:
            axes = np.asarray(R_cam_to_canonical_base, dtype=np.float64)
        if (axes.shape != (3, 3) or not np.isfinite(axes).all()
                or not np.allclose(axes.T @ axes, np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(axes), 1, atol=1e-6)):
            raise ValueError("canonical camera rotation must be a proper 3x3 rotation")
        canonical_cam = np.eye(4)
        canonical_cam[:3, :3] = axes
        from_base["camera_base"] = canonical_cam @ cam_base
    transformed = from_base[target_frame] @ np.linalg.inv(from_base[source_frame]) @ pose_to_matrix(pose, rotation)
    dtype = np.asarray(pose).dtype
    return matrix_to_pose(transformed, rotation).astype(dtype if np.issubdtype(dtype, np.floating) else np.float64,
                                                        copy=False)


def transform_eef_channels(values, valid, representation, *, camera, target_frame,
                           R_cam_to_canonical_base=None):
    """Transform valid absolute eef7/eef8 arms, retaining grippers and padding."""
    width, rotation = {"eef7": (7, "rotvec"), "eef8": (8, "quat_wxyz")}[representation]
    values, valid = np.asarray(values), np.asarray(valid)
    if values.shape != valid.shape or values.shape[-1] % width:
        raise ValueError("EEF values and masks must have matching complete arm channels")
    output = values.copy()
    for offset in range(0, values.shape[-1], width):
        mask = valid[..., offset:offset + width]
        selected = mask.all(axis=-1)
        if np.any(mask.any(axis=-1) != selected):
            raise ValueError("cannot transform a partially valid EEF arm")
        if not np.any(selected):
            continue
        pose_width = width - 1
        poses = values[..., offset:offset + pose_width]
        output[..., offset:offset + pose_width][selected] = transform_eef_pose(
            poses[selected], target_frame=target_frame, camera=camera, rotation=rotation,
            R_cam_to_canonical_base=R_cam_to_canonical_base)
    return output
