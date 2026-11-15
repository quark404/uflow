"""Bounded read-only FK feasibility probe on previously audited episode IDs."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from juice.dataloader.trajectory.common.schema import EpisodeRef
from juice.dataloader.trajectory.common.storage import HWMStore


NAMES = ("table30v2_aloha", "interna1_agile_split_aloha")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(hwm, base, historical_report):
    torch.set_num_threads(1)
    kinematics_path = hwm / "starVLA/dataloader/common/kinematics.py"
    spec = importlib.util.spec_from_file_location("hwm_kinematics", kinematics_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    settings = {
        "table30v2_aloha": (
            base / "urdf/urdf_v20260814/table30v2/aloha/piper_description_dualarm.pruned.urdf",
            [[f"{side}_link{i}" for i in range(1, 7)] for side in ("left", "right")],
            [list(range(6)), list(range(8, 14))],
            [["left_link6_tcp"], ["right_link6_tcp"]],
        ),
        "interna1_agile_split_aloha": (
            base / "urdf/urdf_v20260814/interna1/agile_split_aloha/split_aloha_mid_360_with_piper.sanitized.pruned.urdf",
            [[f"{side}/link{i}" for i in range(1, 7)] for side in ("left", "right")],
            [list(range(1, 7)), list(range(9, 15))],
            [["left/link6_tcp"], ["right/link6_tcp"]],
        ),
    }
    previous = json.loads(historical_report.read_text())
    report = {
        "scope": "previous action-audit episode IDs, up to 64 evenly sampled frames, numeric data only; FK candidates are not physically validated",
        "historical_report_sha256": digest(historical_report),
        "probe_sha256": digest(Path(__file__)),
        "hwm_kinematics_sha256": digest(kinematics_path),
        "sources": {},
    }
    store = HWMStore()
    try:
        for name in NAMES:
            urdf, links, indices, fingers = settings[name]
            fk = module.MultiArmKinematics(str(urdf), links, indices, fingers)
            source = report["sources"][name] = {"urdf_sha256": digest(urdf), "episodes": []}
            for old in previous["sources"][name]["episodes"]:
                entry = {"pack": old["pack"], "uuid": old["uuid"], "steps": old["length"]}
                source["episodes"].append(entry)
                try:
                    ref = EpisodeRef(name, "train", old["pack"], old["index_key"], old["uuid"], "", old["length"])
                    path = Path(ref.path)
                    shard = store.get(path / "meta", f"{ref.uuid}/num_steps_per_shard", optional=True)
                    joints = store.sequence(ref, "observation/robot_state/joint_positions", shard)
                    master = store.sequence(ref, "observation/robot_state/master_joint_positions", shard, optional=True)
                    cart = store.sequence(ref, "observation/robot_state/cartesian_position", shard, optional=True)
                    if joints.shape != (ref.length, 14) or not np.isfinite(joints).all():
                        raise ValueError(f"joint layout/nonfinite: {joints.shape}")
                    if master is not None and master.shape != joints.shape:
                        raise ValueError(f"master joint shape: {master.shape}")
                    selected = np.linspace(0, ref.length - 1, min(64, ref.length), dtype=int)
                    matrices = fk.joint_state_to_robot_state(
                        torch.tensor(joints[selected], dtype=torch.float32), return_matrix=True
                    ).detach().numpy()[:, [6, 13]]
                    if not np.isfinite(matrices).all():
                        raise ValueError("nonfinite FK")
                    rotvec = Rotation.from_matrix(matrices[..., :3, :3].reshape(-1, 3, 3)).as_rotvec()
                    roundtrip = Rotation.from_rotvec(rotvec).as_matrix()
                    entry.update(
                        status="fk_numeric_candidate_only", sampled_frames=len(selected),
                        joint_shape=list(joints.shape),
                        master_shape=None if master is None else list(master.shape),
                        cartesian_shape=None if cart is None else list(cart.shape),
                        rotation_roundtrip_max_abs=float(np.max(np.abs(roundtrip - matrices[..., :3, :3].reshape(-1, 3, 3)))),
                        physical_validation=False,
                    )
                    # Table30's flattened layout has not been established as xyz+xyzw.
                    # This is a falsifiable hypothesis, not a decoded ground truth.
                    if name == "table30v2_aloha" and cart is not None and cart.shape == (ref.length, 14):
                        pose = cart[selected].reshape(-1, 2, 7)
                        norms = np.linalg.norm(pose[..., 3:7], axis=-1)
                        entry["hypothesis_flat_xyz_xyzw_unit_norm_error"] = float(np.max(np.abs(norms - 1)))
                        if np.isfinite(pose).all() and np.all(np.abs(norms - 1) <= 1e-3):
                            recorded = Rotation.from_quat(pose[..., 3:7].reshape(-1, 4))
                            d_inv = Rotation.from_euler("z", -np.pi / 2)
                            tcp_rotation = (recorded * d_inv).as_matrix()
                            tcp_position = pose[..., :3] + 0.14 * recorded.apply(
                                np.tile([0., 0., 1.], (len(selected) * 2, 1))
                            ).reshape(-1, 2, 3)
                            entry["hypothesis_existing_piper_transform_position_max_abs_m"] = float(
                                np.max(np.abs(tcp_position - matrices[..., :3, 3])))
                            diff = np.swapaxes(tcp_rotation, -1, -2) @ matrices[..., :3, :3].reshape(-1, 3, 3)
                            entry["hypothesis_existing_piper_transform_rotation_max_rad"] = float(
                                np.max(Rotation.from_matrix(diff).magnitude()))
                    if name == "interna1_agile_split_aloha" and cart is not None and cart.shape == (ref.length, 2, 4, 4):
                        pose = cart[selected].astype(np.float64)
                        if np.isfinite(pose).all():
                            r = pose[..., :3, :3]
                            entry["matrix_bottom_row_max_abs_error"] = float(
                                np.max(np.abs(pose[..., 3, :] - [0, 0, 0, 1])))
                            entry["matrix_rotation_orthogonality_max_abs_error"] = float(
                                np.max(np.abs(np.swapaxes(r, -1, -2) @ r - np.eye(3))))
                            entry["matrix_rotation_det_max_abs_error"] = float(np.max(np.abs(np.linalg.det(r) - 1)))
                            if (entry["matrix_bottom_row_max_abs_error"] < 1e-3
                                    and entry["matrix_rotation_orthogonality_max_abs_error"] < 1e-3
                                    and entry["matrix_rotation_det_max_abs_error"] < 1e-3):
                                entry["hypothesis_raw_is_fk_base_tcp_position_max_abs"] = float(
                                    np.max(np.abs(pose[..., :3, 3] - matrices[..., :3, 3])))
                                diff = np.swapaxes(r, -1, -2) @ matrices[..., :3, :3]
                                entry["hypothesis_raw_is_fk_base_tcp_rotation_max_rad"] = float(
                                    np.max(Rotation.from_matrix(diff.reshape(-1, 3, 3)).magnitude()))
                except Exception as error:
                    entry.update(status="error", error=f"{type(error).__name__}: {error}")
    finally:
        store.close()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hwm-root", type=Path, required=True)
    parser.add_argument("--data-base", type=Path, required=True)
    parser.add_argument("--historical-report", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.hwm_root, args.data_base, args.historical_report), indent=2, allow_nan=False))
