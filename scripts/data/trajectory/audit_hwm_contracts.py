"""Bounded CPU numerical comparison against the pinned HWM FK implementation."""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from juice.dataloader.trajectory.common.conversion import HWMJointConverter
from scripts.data.reports import report_path, write_report


def audit(hwm_root):
    path = hwm_root / "starVLA/dataloader/common/kinematics.py"
    spec = importlib.util.spec_from_file_location("hwm_reference_kinematics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from juice.dataloader.trajectory.common import conversion as hwm_conversion

    contracts = json.loads(Path(hwm_conversion.__file__).with_name("hwm_contracts.json").read_text())
    reports = {}
    for name, contract in contracts["sources"].items():
        if contract["kind"] != "joint_fk":
            continue
        recipe = dict(contract["kinematics"])
        recipe["urdf"] = recipe.pop("urdf_path")
        recipe.pop("urdf_sha256")
        reference = module.MultiArmKinematics(**recipe)
        transform = np.eye(4)
        transform[:3, 3] = [0.12, -0.07, 0.24]
        converter = HWMJointConverter(name, transform)
        width = 23 if contract["family"] == "behavior" else 20 if contract["family"] == "agibot" else converter.width
        joints = (0.13 * np.sin(np.arange(4 * width).reshape(4, width))).astype(np.float32)
        valid = np.ones_like(joints, dtype=bool)
        actual = converter.convert(joints, valid)
        packed = torch.from_numpy(joints[:, converter.packed_indices])
        with torch.no_grad():
            expected = reference.joint_state_to_robot_state(packed, torch.from_numpy(transform.astype(np.float32))).numpy()
        joint_error = float(np.max(np.abs(actual.robot_state[..., :4] - expected[..., :4])))
        quat_error = float(np.max(np.minimum(np.max(np.abs(actual.robot_state[..., 4:] - expected[..., 4:]), axis=-1),
                                            np.max(np.abs(actual.robot_state[..., 4:] + expected[..., 4:]), axis=-1))))
        if max(joint_error, quat_error) > 2e-6:
            raise ValueError(f"{name}: HWM numerical disagreement {joint_error}/{quat_error}")
        _, tcp_valid = actual.tcp("rotvec")
        valid[-1] = False
        masked = converter.convert(joints, valid)
        if masked.valid[-1].any() or masked.robot_state[-1].any():
            raise ValueError(f"{name}: invalid destination was not masked")
        reports[name] = {
            "frames": len(joints), "input_width": width, "robot_state_shape": list(actual.robot_state.shape),
            "tcp_slots": list(actual.tcp_slots), "tcp7_width": tcp_valid.shape[1],
            "joint_xyz_max_error": joint_error, "quaternion_sign_invariant_max_error": quat_error,
            "mask_passed": True, "urdf_sha256": contract["kinematics"]["urdf_sha256"],
        }
    return {"scope": "49 source contracts; 41 FK sources, 4 synthetic frames/source; no real episode or media scan",
            "physical_calibration_verified": False, "hwm_files": contracts["hwm_files"], "fk_sources": reports}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hwm-root", type=Path, required=True)
    parser.add_argument("--output", type=report_path, required=True)
    arguments = parser.parse_args(argv)
    if arguments.output.exists():
        parser.error("use a new audit output; historical evidence must not be overwritten")
    report = audit(arguments.hwm_root)
    write_report(report, arguments.output)
    print(f"HWM FK comparisons passed: {len(report['fk_sources'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
