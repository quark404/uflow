"""Independent CPU-only feasibility checks; never imports JUICE training."""

import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
from scipy.spatial.transform import Rotation


def load_module(root, relative_path):
    path = root / relative_path
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def probe(root):
    torch.set_num_threads(1)
    rotation = load_module(root, "starVLA/utils/rotation_convert.py")
    robocasa = load_module(root, "starVLA/dataloader/holobrain_dataset/robocasa/utils.py")
    libero = load_module(root, "examples/simBenchmarks/LIBERO/train_files/libero_eef10_codec.py")
    kinematics = load_module(root, "starVLA/dataloader/common/kinematics.py")
    hand = load_module(root, "starVLA/dataloader/holobrain_dataset/horizon_ego/transforms.py")
    random = np.random.default_rng(20261105)
    poses = random.uniform(-0.6, 0.6, (32, 6))
    delta = rotation.calculate_delta_eef(poses)
    recovered = rotation.delta2abs(delta, poses[0])
    translation_error = float(np.max(np.abs(poses[:, :3] - recovered[:, :3])))
    rotation_error = float(np.max(np.abs(
        rotation.batched_rpy_to_R(poses[:, 3:]) - rotation.batched_rpy_to_R(recovered[:, 3:])
    )))
    assert translation_error < 1e-9 and rotation_error < 1e-9
    singular_errors = {}
    for pitch in (np.pi / 2, -np.pi / 2):
        matrix = rotation.batched_rpy_to_R(np.array([[0.3, pitch, 0.7]]))
        reconstructed = rotation.batched_rpy_to_R(rotation.batched_R_to_rpy(matrix))
        singular_errors[str(pitch)] = float(np.max(np.abs(matrix - reconstructed)))

    state = np.concatenate((poses[:, :3], Rotation.from_rotvec(poses[:, 3:]).as_quat(scalar_first=True)), axis=1)
    control = random.uniform(-0.5, 0.5, (32, 6))
    target = robocasa.osc_action_to_ee_pose(state, control)
    restored = robocasa.ee_pose_to_osc_action(state, target)
    controller_error = float(np.max(np.abs(control - restored)))
    assert controller_error < 1e-9
    native = random.uniform(-0.5, 0.5, (32, 7)).astype(np.float32)
    codec_error = float(np.max(np.abs(libero.eef10_to_action(libero.action_to_eef10(native)) - native)))
    assert codec_error < 1e-6
    wrist = torch.zeros(1, 2, 3)
    middle = wrist + torch.tensor([0.1, 0.0, 0.0])
    index = middle + torch.tensor([0.0, 0.03, 0.0])
    pinky = middle - torch.tensor([0.0, 0.03, 0.0])
    thumb_tip = middle + torch.tensor([0.04, -0.02, 0.0])
    index_tip = middle + torch.tensor([0.04, 0.02, 0.0])
    tcp, openness, hand_rotation, valid = hand.EgoHandPoseTransform().compute_geometry(
        wrist=wrist, thumb_tip=thumb_tip, index_tip=index_tip, index_mcp=index,
        middle_mcp=middle, ring_mcp=middle, pinky_mcp=pinky,
    )
    assert valid.all()
    torch.testing.assert_close(tcp, (thumb_tip + index_tip) / 2)
    torch.testing.assert_close(openness, torch.full((1, 2), 0.04))
    torch.testing.assert_close(torch.linalg.det(hand_rotation), torch.ones(1, 2))
    _, degenerate_valid = hand.EgoHandPoseTransform._compute_palm_rotation(
        wrist, wrist, wrist, wrist, wrist,
    )
    assert not degenerate_valid.any()

    urdf_text = (
        '<robot name="probe"><link name="base"/><link name="arm"/><link name="tcp"/>'
        '<joint name="yaw" type="revolute"><parent link="base"/><child link="arm"/>'
        '<axis xyz="0 0 1"/><limit lower="-3.14" upper="3.14" effort="1" velocity="1"/></joint>'
        '<joint name="tool" type="fixed"><parent link="arm"/><child link="tcp"/>'
        '<origin xyz="1 0 0"/></joint></robot>'
    )
    with tempfile.TemporaryDirectory() as directory:
        urdf = Path(directory) / "probe.urdf"
        urdf.write_text(urdf_text)
        fk = kinematics.MultiArmKinematics(
            str(urdf), arm_link_keys=[["arm"]], arm_joint_names=[["yaw"]], finger_keys=[["tcp"]],
        )
        joints = torch.tensor([[0.0, 0.2], [np.pi / 2, 0.8]])
        result = fk.joint_state_to_robot_state(joints)
        expected_tcp = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        torch.testing.assert_close(result[:, 1, 1:4], expected_tcp, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(result[:, 1, 0], joints[:, 1])
        matrices = fk.joint_state_to_robot_state(joints, return_matrix=True)
        expected_rotation = torch.tensor(
            Rotation.from_rotvec([[0, 0, 0], [0, 0, np.pi / 2]]).as_matrix(), dtype=torch.float32,
        )
        torch.testing.assert_close(matrices[:, 1, :3, :3], expected_rotation, atol=1e-6, rtol=1e-6)
        embodiment = torch.eye(4)
        embodiment[2, 3] = 0.5
        transformed = fk.joint_state_to_robot_state(joints, embodiment, return_matrix=True)
        torch.testing.assert_close(transformed[:, 1, :3, 3], expected_tcp + torch.tensor([0, 0, 0.5]))

    presets = {}
    for path in sorted((root / "starVLA/config/holobrain_data_configs").glob("config_*_dataset.py")):
        source = path.read_text()
        paths = sorted({
            node.value for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.endswith(".urdf")
        })
        if paths:
            presets[path.name] = {
                "sha256": hashlib.sha256(source.encode()).hexdigest(),
                "literal_urdf_paths": {value: (root / value).is_file() for value in paths},
            }
    return {
        "hwm_root": str(root),
        "scope": "synthetic CPU checks using actual HWM modules; no real episodes or robot calibration checked",
        "source_sha256": {
            path: hashlib.sha256((root / path).read_bytes()).hexdigest()
            for path in (
                "starVLA/utils/rotation_convert.py",
                "starVLA/dataloader/common/kinematics.py",
                "starVLA/dataloader/holobrain_dataset/robocasa/utils.py",
                "examples/simBenchmarks/LIBERO/train_files/libero_eef10_codec.py",
                "starVLA/dataloader/holobrain_dataset/horizon_ego/transforms.py",
            )
        },
        "regular_pose_roundtrip": {"translation_max_abs": translation_error, "matrix_max_abs": rotation_error},
        "rpy_gimbal_lock_matrix_max_abs": singular_errors,
        "warnings": [
            f"HWM RPY singular branch fails reconstruction at pitch={pitch}: matrix error={error}"
            for pitch, error in singular_errors.items() if error > 1e-6
        ],
        "robocasa_controller_roundtrip_max_abs": controller_error,
        "libero_native_delta_eef10_roundtrip_max_abs": codec_error,
        "synthetic_urdf_fk_tcp_rotation_gripper_frame": "passed",
        "synthetic_hand_tcp_openness_rotation_degenerate_mask": "passed",
        "preset_assets": presets,
        "asset_scope": "literal .urdf strings only, resolved against HWM checkout; not a filesystem-wide search",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hwm-root", type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps(probe(arguments.hwm_root.resolve()), indent=2))
