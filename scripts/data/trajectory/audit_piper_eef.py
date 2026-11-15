"""Read-only, bounded Piper conversion/FK audit; output JSON, not converted data."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from juice.dataloader.common.lmdb_reader import unpack
from juice.dataloader.trajectory.piper import eef as piper_eef
from juice.dataloader.trajectory.piper.eef import piper_cartesian_to_eef
from juice.dataloader.trajectory.common.schema import EpisodeRef
from juice.dataloader.trajectory.common.storage import HWMStore


NAMES = (
    "horizon_beijing", "horizon_shanghai", "horizon_shanghai_fold_clothes",
    "horizon_agilex_piper", "horizon_shanghai_lowcam", "horizon_shanghai_highcam",
    "horizon_giga_piper", "agilex", "challenge_self_collect", "robotwin2_0_piper",
)


def audit(hwm, base, packs, episodes_per_pack, frames):
    os.environ["HOLOBRAIN_DATA_BASE"] = str(base)
    specs = runpy.run_path(str(hwm / "starVLA/config/dataset_specs.py"))["TRAINING_DATASETS"]
    module_spec = importlib.util.spec_from_file_location("hwm_kinematics", hwm / "starVLA/dataloader/common/kinematics.py")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    urdfs = {
        "real": base / "urdf/urdf_v20260814/agilex/piper/piper_description_dualarm.pruned.urdf",
        "sim": base / "urdf/urdf_v20260814/robotwin/piper/robotwin2_dual_arm_piper.pruned.urdf",
    }
    fk = {key: module.MultiArmKinematics(
        str(path), arm_link_keys=[[f"{side}_link{i}" for i in range(1, 7)] for side in ("left", "right")],
        arm_joint_id=[list(range(6)), list(range(8, 14))],
        finger_keys=[[f"{side}_link6_tcp"] for side in ("left", "right")],
    ) for key, path in urdfs.items()}
    result = {"scope": "index-selected whole episodes; FK on evenly sampled frames, no image or physical calibration",
              "bounds": {"packs_per_source": packs, "episodes_per_pack": episodes_per_pack,
                         "frames_per_episode": frames},
              "code_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in {
                  "audit": Path(__file__), "converter": Path(piper_eef.__file__),
                  "hwm_specs": hwm / "starVLA/config/dataset_specs.py",
                  "hwm_kinematics": hwm / "starVLA/dataloader/common/kinematics.py",
              }.items()},
              "urdf_sha256": {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in urdfs.items()},
              "sources": {}}
    for spec in specs:
        name = spec["dataset_name"]
        if name not in NAMES:
            continue
        paths = spec["data_paths"]() if callable(spec["data_paths"]) else spec["data_paths"]
        paths = [paths] if isinstance(paths, str) else paths
        paths = sorted({str(Path(path).resolve()) for path in paths})
        if name == "robotwin2_0_piper":
            paths = [path for path in paths if Path(path).name == "aloha_piper_27tasks_clean_200"]
        if packs:
            paths = [paths[i] for i in np.linspace(0, len(paths) - 1, min(packs, len(paths)), dtype=int)]
        source = result["sources"][name] = {"packs": len(paths), "episodes": []}
        store = HWMStore()
        try:
            for path_text in paths:
                path = Path(path_text)
                try:
                    with store.environment(path / "index").begin() as txn:
                        records = []
                        for key, payload in txn.cursor():
                            if key == b"__len__":
                                continue
                            record = unpack(payload)
                            if record.get("error") or not isinstance(record.get("uuid"), str) or type(record.get("num_steps")) is not int or record["num_steps"] < 2:
                                continue
                            records.append((key.decode(), record))
                            if episodes_per_pack and len(records) >= episodes_per_pack:
                                break
                    for key, record in records:
                        entry = {"pack": path_text, "uuid": record["uuid"], "steps": record["num_steps"]}
                        source["episodes"].append(entry)
                        try:
                            ref = EpisodeRef(name, "train", path_text, key, record["uuid"], "", record["num_steps"])
                            shard = store.get(path / "meta", f"{ref.uuid}/num_steps_per_shard", optional=True)
                            joints = store.sequence(ref, "observation/robot_state/joint_positions", shard)
                            master = store.sequence(ref, "observation/robot_state/master_joint_positions", shard, optional=True)
                            cart = store.sequence(ref, "observation/robot_state/cartesian_position", shard, optional=True)
                            if joints.shape != (ref.length, 14) or not np.isfinite(joints).all():
                                raise ValueError(f"joint layout/nonfinite: {joints.shape}")
                            idx = (np.linspace(0, ref.length - 1, min(frames, ref.length), dtype=int)
                                   if frames else np.arange(ref.length))
                            predicted = fk["sim" if name == "robotwin2_0_piper" else "real"].joint_state_to_robot_state(
                                torch.tensor(joints[idx], dtype=torch.float32), return_matrix=True).detach().numpy()[:, [6, 13]]
                            entry.update(sampled_frames=len(idx), cartesian_shape=None if cart is None else list(cart.shape),
                                         gripper_source="master" if master is not None and name != "robotwin2_0_piper" else "observed",
                                         fk_finite=bool(np.isfinite(predicted).all()), fk_physical_validation=False)
                            if cart is None or cart.shape != (ref.length, 2, 7) or name == "robotwin2_0_piper":
                                entry["status"] = "fk_candidate_only_cartesian_contract_unresolved"
                                continue
                            native = joints[idx].copy()
                            if master is not None:
                                if master.shape != joints.shape:
                                    raise ValueError("master joint shape mismatch")
                                native[:, [6, 13]] = master[idx][:, [6, 13]]
                            diagnostic = {"gripper_source": entry["gripper_source"], "gripper_closed": [-1e6] * 2,
                                          "gripper_open": [1e6] * 2}
                            semantics = ("absolute_observed_joint_target_with_master_gripper" if master is not None
                                         else "absolute_observed_joint_target")
                            converted, valid = piper_cartesian_to_eef(cart[idx], native, np.isfinite(native), diagnostic, semantics)
                            if not valid.all():
                                raise ValueError("invalid candidate frame")
                            converted = converted.reshape(-1, 2, 7)
                            rotations = Rotation.from_rotvec(converted[..., 3:6].reshape(-1, 3)).as_matrix()
                            delta = np.transpose(rotations, (0, 2, 1)) @ predicted[..., :3, :3].reshape(-1, 3, 3)
                            position_error = float(np.max(np.abs(converted[..., :3] - predicted[..., :3, 3])))
                            rotation_error = float(np.max(Rotation.from_matrix(delta).magnitude()))
                            status = ("numerically_consistent_with_fk_not_physically_calibrated"
                                      if position_error <= 2e-5 and rotation_error <= 2e-4
                                      else "candidate_disagrees_with_fk")
                            entry.update(status=status, position_max_abs_m=position_error, rotation_max_rad=rotation_error)
                        except Exception as error:
                            entry.update(status="error", error=f"{type(error).__name__}: {error}")
                except Exception as error:
                    source["episodes"].append({"pack": path_text, "status": "pack_error", "error": str(error)})
        finally:
            store.close()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hwm-root", type=Path, required=True)
    parser.add_argument("--data-base", type=Path, required=True)
    parser.add_argument("--packs", type=int, default=3, help="evenly spaced packs per source; 0 means all")
    parser.add_argument("--episodes-per-pack", type=int, default=1, help="first eligible records; 0 means all")
    parser.add_argument("--frames", type=int, default=64, help="evenly spaced frames; 0 means every frame")
    args = parser.parse_args()
    if args.packs < 0 or args.episodes_per_pack < 0 or args.frames < 0:
        parser.error("pack, episode and frame limits must be nonnegative")
    torch.set_num_threads(1)
    print(json.dumps(audit(args.hwm_root, args.data_base, args.packs, args.episodes_per_pack, args.frames),
                     ensure_ascii=False, indent=2, allow_nan=False))
