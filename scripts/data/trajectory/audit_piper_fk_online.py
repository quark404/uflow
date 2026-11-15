"""Read-only bounded comparison of the online FK codec against HWM kinematics."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from juice.dataloader.trajectory.piper.fk import FK_SOURCES, PiperFK
from juice.dataloader.trajectory.common.schema import EpisodeRef
from juice.dataloader.trajectory.common.storage import HWMStore


URDFS = {
    "horizon_giga_piper": "agilex/piper/piper_description_dualarm.pruned.urdf",
    "table30v2_aloha": "table30v2/aloha/piper_description_dualarm.pruned.urdf",
    "interna1_agile_split_aloha": "interna1/agile_split_aloha/split_aloha_mid_360_with_piper.sanitized.pruned.urdf",
    "robotwin2_0_piper": "robotwin/piper/robotwin2_dual_arm_piper.pruned.urdf",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(hwm, base, recorded_report, expansion_report):
    torch.set_num_threads(1)
    kinematics = hwm / "starVLA/dataloader/common/kinematics.py"
    spec = importlib.util.spec_from_file_location("hwm_kinematics", kinematics)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    recorded = json.loads(recorded_report.read_text())
    expansion = json.loads(expansion_report.read_text())
    result = {"scope": "previously selected episodes; <=64 frames each; diagnostic identities and fake gripper endpoints; no physical validation",
              "input_sha256": {"recorded": digest(recorded_report), "expansion": digest(expansion_report)},
              "code_sha256": {"probe": digest(Path(__file__)), "codec": digest(Path(__file__).parents[3] / "juice/dataloader/trajectory/piper/fk.py"),
                              "hwm_kinematics": digest(kinematics)}, "sources": {}}
    store = HWMStore()
    try:
        for name, urdf_relative in URDFS.items():
            family, setting, starts, tcp, fixed = FK_SOURCES[name]
            urdf = base / "urdf/urdf_v20260814" / urdf_relative
            intern = family == "interna1"
            separator = "/" if intern else "_"
            links = [[f"{side}{separator}link{i}" for i in range(1, 7)] for side in ("left", "right")]
            hwm_fk = module.MultiArmKinematics(str(urdf), links,
                [list(range(start, start + 6)) for start in starts], [[link] for link in tcp])
            history = expansion if name in expansion["sources"] else recorded
            episodes = history["sources"][name]["episodes"]
            source = result["sources"][name] = {"urdf_sha256": digest(urdf), "episodes": []}
            for old in episodes[:6 if name in expansion["sources"] else 3]:
                entry = {"pack": old["pack"], "uuid": old["uuid"], "steps": old["steps"]}
                source["episodes"].append(entry)
                try:
                    ref = EpisodeRef(name, "train", old["pack"], "", old["uuid"], "", old["steps"])
                    path = Path(ref.path)
                    if family == "robotwin" and path.resolve().name != "aloha_piper_27tasks_clean_200":
                        raise ValueError("not RoboTwin clean")
                    shard = store.get(path / "meta", f"{ref.uuid}/num_steps_per_shard", optional=True)
                    observed = store.sequence(ref, "observation/robot_state/joint_positions", shard)
                    master = None if family == "robotwin" else store.sequence(
                        ref, "observation/robot_state/master_joint_positions", shard, optional=True)
                    if observed.shape != (ref.length, 14) or (master is not None and master.shape != observed.shape):
                        raise ValueError("joint/master shape mismatch")
                    selected = np.linspace(0, ref.length - 1, min(64, ref.length), dtype=int)
                    joints = observed[selected].copy()
                    if master is not None:
                        joints[:, [6, 13]] = master[selected][:, [6, 13]]
                    gripper = "master" if master is not None else "observed"
                    config = {"type": "piper_fk_urdf_v1", "frame": "diagnostic_only", "gripper_source": gripper,
                              "gripper_closed": [-1e6, -1e6], "gripper_open": [1e6, 1e6],
                              "calibration_provenance": "diagnostic_only_not_calibration", "urdf_path": str(urdf),
                              "urdf_sha256": digest(urdf), "common_from_base": np.eye(4).tolist(),
                              "tcp_from_link": [np.eye(4).tolist(), np.eye(4).tolist()],
                              "fixed_joints": {key: 0. for key in fixed}}
                    codec = PiperFK(config, family, name, setting)
                    semantics = ("absolute_observed_joint_target_with_master_gripper" if master is not None
                                 else "absolute_observed_joint_target")
                    converted, mask = codec.convert(joints, np.isfinite(joints), semantics)
                    if not mask.all():
                        raise ValueError("invalid frame")
                    matrices = hwm_fk.joint_state_to_robot_state(torch.tensor(observed[selected], dtype=torch.float32),
                                                                return_matrix=True).detach().numpy()[:, [6, 13]]
                    eef = converted.reshape(-1, 2, 7)
                    rotation = Rotation.from_rotvec(eef[..., 3:6].reshape(-1, 3)).as_matrix().reshape(-1, 2, 3, 3)
                    diff = rotation.swapaxes(-1, -2) @ matrices[..., :3, :3]
                    grip_expected = (joints[:, [6, 13]] + 1e6) / 2e6
                    entry.update(status="numeric_comparison_only", sampled_frames=len(selected), gripper_source=gripper,
                                 position_max_abs_m=float(np.max(np.abs(eef[..., :3] - matrices[..., :3, 3]))),
                                 rotation_max_rad=float(np.max(Rotation.from_matrix(diff.reshape(-1, 3, 3)).magnitude())),
                                 gripper_arithmetic_max_abs=float(np.max(np.abs(eef[..., 6] - grip_expected))),
                                 physical_validation=False)
                except Exception as error:
                    entry.update(status="error", error=f"{type(error).__name__}: {error}")
    finally:
        store.close()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hwm-root", type=Path, required=True)
    parser.add_argument("--data-base", type=Path, required=True)
    parser.add_argument("--recorded-report", type=Path, required=True)
    parser.add_argument("--expansion-report", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.hwm_root, args.data_base, args.recorded_report, args.expansion_report)
    print(json.dumps(report, indent=2, allow_nan=False))
    if any(entry["status"] == "error" for source in report["sources"].values() for entry in source["episodes"]):
        raise SystemExit(1)
