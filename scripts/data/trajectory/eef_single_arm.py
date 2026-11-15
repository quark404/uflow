"""Bounded read-only EEF audit of paths resolved from the current HWM catalog."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import runpy

import numpy as np
from scipy.spatial.transform import Rotation

from juice.dataloader.trajectory.abc130k.dataset import unpack
from juice.dataloader.trajectory.common.storage import HWMStore


FAMILIES = {"libero", "robocasa", "droid", "table30v2", "rh20t"}


def encode_pose(position, rotation, gripper, valid=None):
    position = np.asarray(position, dtype=np.float64)
    matrices = np.asarray(rotation, dtype=np.float64)
    gripper = np.asarray(gripper, dtype=np.float64).reshape(-1, 1)
    count = len(position)
    if position.shape != (count, 3) or matrices.shape != (count, 3, 3) or len(gripper) != count:
        raise ValueError("single-arm pose shape mismatch")
    mask = np.ones((count, 7), dtype=bool)
    if valid is not None:
        row_valid = np.asarray(valid, dtype=bool)
        if row_valid.shape != (count,):
            raise ValueError("valid must contain one flag per original frame")
        mask &= row_valid[:, None]
    pose_valid = np.isfinite(position).all(axis=1) & np.isfinite(matrices).all(axis=(1, 2))
    for index in np.flatnonzero(pose_valid):
        matrix = matrices[index]
        pose_valid[index] = np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-6) and abs(np.linalg.det(matrix) - 1) < 1e-6
    mask[:, :6] &= pose_valid[:, None]
    mask[:, 6] &= np.isfinite(gripper[:, 0]) & (gripper[:, 0] >= 0) & (gripper[:, 0] <= 1)
    output = np.zeros((count, 7), dtype=np.float64)
    output[pose_valid, :3] = position[pose_valid]
    output[pose_valid, 3:6] = Rotation.from_matrix(matrices[pose_valid]).as_rotvec() if pose_valid.any() else np.empty((0, 3))
    output[:, 6] = np.where(mask[:, 6], gripper[:, 0], 0)
    output[~mask] = 0
    return output, mask


def align_command(command, mask):
    if command.ndim != 2 or command.shape[1] != 7 or mask.shape != command.shape or not len(command):
        raise ValueError("command and mask must be nonempty [T,7]")
    return np.concatenate((np.zeros_like(command[:1]), command[:-1])), np.concatenate((np.zeros_like(mask[:1]), mask[:-1]))


def matrix_error(original, converted, mask):
    valid = mask[:, :6].all(axis=1)
    if not valid.any():
        raise ValueError("no valid poses")
    restored = Rotation.from_rotvec(converted[valid, 3:6]).as_matrix()
    error = float(np.max(np.abs(restored - original[valid])))
    if error > 1e-6:
        raise ValueError(f"rotation roundtrip failed: {error}")
    return error


def current_specs(root, base):
    original = os.environ.get("HOLOBRAIN_DATA_BASE")
    os.environ["HOLOBRAIN_DATA_BASE"] = str(base)
    try:
        return runpy.run_path(str(root / "starVLA/config/dataset_specs.py"))["TRAINING_DATASETS"]
    finally:
        if original is None:
            os.environ.pop("HOLOBRAIN_DATA_BASE", None)
        else:
            os.environ["HOLOBRAIN_DATA_BASE"] = original


def sampled_arrays(store, path, record, frames):
    uuid = record["uuid"]
    shard_size = store.get(path / "meta", f"{uuid}/num_steps_per_shard", optional=True)
    prefix = f"{uuid}/" + ("0/" if shard_size else "")
    suffixes = (
        "action", "action/osc_action", "action/gripper", "action/base_motion", "action/control_mode",
        "action/target_cartesian_position", "action/target_gripper_position",
        "observation/ee_state", "observation/ee_states_abs", "observation/gripper_state",
        "observation/robot_state/cartesian_position", "observation/robot_state/ee_positions",
        "observation/robot_state/gripper_width", "observation/robot_state/gripper_position",
        "observation/robot_state/joint_positions", "observation/timestamp/skip_action",
    )
    result, evidence = {}, {}
    expected = min(shard_size or record["num_steps"], record["num_steps"])
    for suffix in suffixes:
        values = store.get(path / "meta", prefix + suffix, array=True, optional=True)
        if values is None:
            continue
        if values.ndim < 1 or len(values) != expected:
            raise ValueError(f"{suffix}: temporal length {values.shape} != {expected}")
        selected = values[:frames]
        result[suffix] = selected
        finite = selected[np.isfinite(selected)]
        evidence[suffix] = {
            "key": prefix + suffix, "stored_shape": list(values.shape),
            "sampled_shape": list(selected.shape), "finite_elements": int(np.isfinite(selected).sum()),
            "min": float(finite.min()) if finite.size else None, "max": float(finite.max()) if finite.size else None,
            "sample_sha256": hashlib.sha256(selected.tobytes()).hexdigest(),
        }
    return result, evidence


def convert(family, arrays, robocasa):
    if family == "libero":
        native = arrays["action"]
        if native.ndim != 2 or native.shape[1] != 7:
            raise ValueError("LIBERO action is not single-arm [T,7]")
        matrices = Rotation.from_rotvec(native[:, 3:6]).as_matrix()
        output, mask = encode_pose(native[:, :3], matrices, (1 - native[:, 6]) / 2)
        semantics = "package_native_xyz_rotvec_command; absolute interpretation requires pack provenance"
        checks = {"rotation_matrix_max_abs": matrix_error(matrices, output, mask)}
        aligned, aligned_mask = align_command(output, mask)
    elif family == "robocasa":
        state = arrays["observation/ee_state"]
        control = arrays["action/osc_action"]
        if state.shape != (len(control), 7) or control.shape[1:] != (6,):
            raise ValueError("RoboCasa pose/OSC shape mismatch")
        if "action/base_motion" not in arrays or not np.allclose(arrays["action/base_motion"], 0):
            raise ValueError("stationary arm-only probe requires zero base motion")
        if "action/control_mode" not in arrays or not np.allclose(arrays["action/control_mode"], -1):
            raise ValueError("probe covers recorded fixed -1 control mode only")
        if not np.allclose(np.linalg.norm(state[:, 3:], axis=1), 1, atol=1e-5):
            raise ValueError("non-unit source quaternion")
        target = robocasa.osc_action_to_ee_pose(state, control)
        matrices = Rotation.from_quat(target[:, 3:], scalar_first=True).as_matrix()
        output, mask = encode_pose(target[:, :3], matrices, (1 - arrays["action/gripper"]) / 2)
        recovered_pose = np.concatenate((output[:, :3], Rotation.from_rotvec(output[:, 3:6]).as_quat(scalar_first=True)), axis=1)
        restored = robocasa.ee_pose_to_osc_action(state, recovered_pose)
        error = float(np.max(np.abs(restored - control)))
        if error > 1e-6:
            raise ValueError(f"OSC reconstruction error {error}; check rotation aliasing")
        position_error = float(np.max(np.abs(target[:, :3] - state[:, :3] - 0.05 * control[:, :3])))
        checks = {"osc_roundtrip_max_abs": error, "rotation_matrix_max_abs": matrix_error(matrices, output, mask),
                  "position_scale_max_abs": position_error, "fixed_control_mode": -1}
        semantics = "HWM stationary OSC commanded pose in source ee_state frame; not achieved pose"
        aligned, aligned_mask = align_command(output, mask)
    elif family == "droid":
        pose = arrays["observation/robot_state/cartesian_position"]
        if pose.ndim != 2 or pose.shape[1] != 6:
            raise ValueError("DROID Cartesian observation is not [T,6]")
        skip = arrays["observation/timestamp/skip_action"].reshape(-1).astype(bool)
        matrices = Rotation.from_euler("xyz", pose[:, 3:]).as_matrix()
        output, mask = encode_pose(pose[:, :3], matrices, 1 - arrays["observation/robot_state/gripper_position"], ~skip)
        checks = {"rotation_matrix_max_abs": matrix_error(matrices, output, mask), "skip_masked_frames": int(skip.sum())}
        semantics = "achieved Cartesian observation; Euler xyz assumption must match pack exporter; not action command"
        aligned, aligned_mask = output, mask
    else:
        pose = arrays.get("observation/robot_state/cartesian_position")
        checks = {}
        if pose is not None and pose.ndim == 2 and pose.shape[1] == 7:
            norms = np.linalg.norm(pose[:, 3:], axis=1)
            checks["quaternion_norm_max_abs_from_one"] = float(np.max(np.abs(norms - 1)))
            checks["quaternion_order"] = "unresolved: unit norm does not distinguish xyzw from wxyz"
        elif pose is not None and pose.ndim == 2 and pose.shape[1] == 14:
            checks["single_arm"] = False
        return {"status": "fields_verified_conversion_blocked", "checks": checks,
                "reason": "Cartesian layout/TCP/rotation and gripper contract need exporter or calibration evidence; do not guess"}, None
    checks.update(sampled_frames=len(output), valid_pose_frames=int(mask[:, :6].all(axis=1).sum()), valid_gripper_frames=int(mask[:, 6].sum()))
    command_indices = np.arange(len(output)) - 1 if family != "droid" else np.arange(len(output))
    return {
        "status": "bounded_conversion_passed", "semantics": semantics, "checks": checks,
        "alignment": "command_t_to_destination_t_plus_1_first_invalid" if family != "droid" else "observed_target_at_original_t",
        "physical_validation": False, "full_dataset_validation": False,
    }, {"eef": aligned, "valid": aligned_mask, "destination_step": np.arange(len(output)),
        "source_step": command_indices, "native_eef": output, "native_valid": mask}


def audit(root, base, output, frames=32, episodes=2, packs=2):
    if not 2 <= frames <= 128 or not 1 <= episodes <= 4 or not 1 <= packs <= 4:
        raise ValueError("probe bounds: frames 2..128, episodes/packs 1..4")
    output.mkdir(parents=True, exist_ok=False)
    module_path = root / "starVLA/dataloader/holobrain_dataset/robocasa/utils.py"
    spec = importlib.util.spec_from_file_location("hwm_robocasa_utils", module_path)
    robocasa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(robocasa)
    report = {
        "checked_at": datetime.now(timezone.utc).isoformat(), "hwm_root": str(root), "data_base": str(base),
        "scope": "bounded deterministic first records/first temporal shard; numeric data only, no media or training",
        "bounds": {"frames": frames, "episodes_per_source": episodes, "packs_per_source": packs, "index_records_per_pack": 128},
        "source_sha256": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in (root / "starVLA/config/dataset_specs.py", module_path)},
        "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "sources": {},
    }
    for source in current_specs(root, base):
        family, name = source["dataset_type"], source["dataset_name"]
        if family not in FAMILIES:
            continue
        paths = source["data_paths"]
        paths = paths() if callable(paths) else paths
        paths = [paths] if isinstance(paths, str) else paths
        paths = sorted(set(paths))
        result = {
            "family": family, "setting_type": source.get("setting_type"), "configured_paths": paths,
            "filters": {key: source[key] for key in ("mobile", "mimicgen") if key in source},
            "packs": [], "episodes": [], "errors": [],
        }
        seen = set()
        attempts = 0
        store = HWMStore()
        try:
            for path_text in paths[:packs]:
                path = Path(path_text)
                pack_info = {"path": str(path), "resolved": str(path.resolve()), "components": {part: (path / part / "data.mdb").is_file() for part in ("index", "meta")}}
                result["packs"].append(pack_info)
                if any(part in path.parts for part in ("val", "test")):
                    raise ValueError("refuse validation/test paths in conversion experiment")
                if not all(pack_info["components"].values()):
                    result["errors"].append({"pack": str(path), "error": "missing index/meta data.mdb"})
                    continue
                with store.environment(path / "index").begin() as transaction:
                    records = [unpack(payload) for key, payload in itertools.islice(transaction.cursor(), 128) if key != b"__len__"]
                for record in records:
                    if attempts >= episodes:
                        break
                    if record.get("error") or record.get("num_steps", 0) < 2 or record.get("uuid") in seen:
                        continue
                    if family == "robocasa" and any(record.get("if_" + key) != source[key] for key in ("mobile", "mimicgen") if key in source):
                        continue
                    uuid = record["uuid"]
                    seen.add(uuid)
                    attempts += 1
                    try:
                        arrays, fields = sampled_arrays(store, path, record, frames)
                        try:
                            conversion, payload = convert(family, arrays, robocasa)
                        except (ValueError, KeyError, TypeError) as error:
                            conversion, payload = {"status": "fields_verified_conversion_blocked", "reason": str(error)}, None
                        episode = {"uuid": uuid, "pack": str(path), "episode_steps": record["num_steps"], "fields": fields, **conversion}
                        if payload is not None:
                            cache = f"{name}_{len(result['episodes'])}.npz"
                            np.savez_compressed(output / cache, **payload)
                            episode.update(sidecar=cache, sidecar_sha256=hashlib.sha256((output / cache).read_bytes()).hexdigest())
                        result["episodes"].append(episode)
                    except (ValueError, KeyError, TypeError) as error:
                        result["errors"].append({"uuid": uuid, "error": str(error)})
                if attempts >= episodes:
                    break
            if not result["episodes"]:
                result["errors"].append({"error": "no eligible episodes within bounded search"})
        except (ValueError, OSError, TypeError) as error:
            result["errors"].append({"error": str(error)})
        finally:
            store.close()
        report["sources"][name] = result
        (output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps({"source": name, "episodes": len(result["episodes"]), "errors": result["errors"]}), flush=True)
    report["summary"] = {
        "source_configs": len(report["sources"]),
        "sampled_episodes": sum(len(item["episodes"]) for item in report["sources"].values()),
        "converted_episodes": sum(episode["status"] == "bounded_conversion_passed" for item in report["sources"].values() for episode in item["episodes"]),
        "errors": sum(len(item["errors"]) for item in report["sources"].values()),
    }
    (output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hwm-root", type=Path, required=True)
    parser.add_argument("--data-base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.hwm_root.resolve(), args.data_base, args.output)["summary"]))
