"""Bounded, read-only action audit; never fit training statistics from these samples."""

import argparse
import ast
from collections import OrderedDict
from datetime import datetime
import glob
import hashlib
import io
import json
from pathlib import Path
import random
import subprocess

import numpy as np

from juice.dataloader.trajectory.abc130k.dataset import ArrayUnpickler, ReadonlyStore, unpack_array
from juice.dataloader.trajectory.catalog import writable_output


def config_table(path, source):
    tree = ast.parse(path.read_text())
    assignments = {target.id: node.value for node in tree.body if isinstance(node, ast.Assign)
                   for target in node.targets if isinstance(target, ast.Name)}

    def member(node, key):
        if isinstance(node, ast.Name):
            return member(assignments[node.id], key)
        if isinstance(node, ast.Dict):
            return next(value for name, value in zip(node.keys, node.values) if ast.literal_eval(name) == key)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict":
            return next(item.value for item in node.keywords if item.arg == key)
        raise ValueError("normalization table is not a literal configuration mapping")

    family = source["dataset_type"]
    root = {"agilex": "default_normalization_config", "interna1": "ROBOT_PROFILES",
            "rh20t": "scale_shift_config", "behavior": "BEHAVIOR1K_CONFIG"}.get(family, "dataset_config")
    node = assignments[root]
    if family in ("robotwin", "abc130k", "table30v2", "rh20t"):
        node = member(node, source["setting_type"])
    elif family == "interna1":
        profile = {"interna1_arx_lift2": "ARX Lift-2", "interna1_agile_split_aloha": "AgileX Split Aloha"}
        node = member(node, profile[source["setting_type"]])
    method = ast.literal_eval(member(node, "normalization_method"))
    table = ast.literal_eval(member(member(node, "joint_scale_shift"), method))
    table = np.asarray(table, dtype=np.float64)
    if table.ndim != 2 or table.shape[1] != 2 or not np.isfinite(table).all() or np.any(table[:, 0] == 0):
        raise ValueError("invalid HWM scale/shift table")
    return method, table


def summarize(values, names=None, grippers=(), non_angular=()):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("audit statistics need [steps, dimensions]")
    dimensions = []
    for column in range(values.shape[1]):
        raw = values[:, column]
        valid = raw[np.isfinite(raw)]
        dimensions.append({
            "index": column, "name": names[column] if names else f"dim_{column}",
            "role": "gripper" if column in grippers else "other_coordinate" if column in non_angular else "joint_angle",
            "finite": int(valid.size), "nonfinite": int(raw.size - valid.size),
            "min": float(valid.min()) if valid.size else None,
            "max": float(valid.max()) if valid.size else None,
            "q01_q50_q99": np.quantile(valid, [0.01, 0.5, 0.99]).tolist() if valid.size else None,
            "outside_pi": int((np.abs(valid) > np.pi).sum()),
            "outside_3_14": int((np.abs(valid) > 3.14).sum()),
            "outside_unit": int((np.abs(valid) > 1 + 1e-6).sum()),
        })
    angular = [item for item in dimensions if item["role"] == "joint_angle"]
    angular_values = [item for item in angular if item["finite"]]
    return {"rows": len(values), "width": values.shape[1], "dimensions": dimensions,
            "angular_min": min((item["min"] for item in angular_values), default=None),
            "angular_max": max((item["max"] for item in angular_values), default=None),
            "angular_outside_pi": sum(item["outside_pi"] for item in angular),
            "angular_elements": sum(item["finite"] for item in angular)}


def cpu_storage(payload):
    import torch

    if not isinstance(payload, bytes) or len(payload) > 32 * 1024 * 1024:
        raise ValueError("oversized tensor storage")
    return torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)


class AuditArrayUnpickler(ArrayUnpickler):
    def find_class(self, module, name):
        if (module, name) == ("torch.storage", "_load_from_bytes"):
            return cpu_storage
        if module == "torch._utils" and name in ("_rebuild_tensor", "_rebuild_tensor_v2"):
            import torch

            return getattr(torch._utils, name)
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        return super().find_class(module, name)


def numeric(store, path, key):
    with store.environment(path).begin() as transaction:
        payload = transaction.get(key.encode())
    if payload is None or len(payload) > 32 * 1024 * 1024:
        raise ValueError(f"missing or oversized numeric field: {key}")
    try:
        value = unpack_array(payload)
    except ValueError:
        value = AuditArrayUnpickler(io.BytesIO(payload)).load()
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if array.dtype.kind not in "buif" or array.ndim < 1:
        raise ValueError(f"not a numeric sequence: {key}")
    return array


def read_windows(store, pack, uuid, suffix, windows, shard_size):
    cache = {}
    pieces = []
    for start, stop in windows:
        position = start
        while position < stop:
            shard = position // shard_size if shard_size else None
            if shard not in cache:
                key = f"{uuid}/" + (f"{shard}/" if shard is not None else "") + suffix
                cache[shard] = numeric(store, pack / "meta", key)
            offset = position % shard_size if shard_size else position
            count = min(stop - position, shard_size - offset) if shard_size else stop - position
            part = cache[shard][offset:offset + count]
            if len(part) != count:
                raise ValueError(f"short action field: {suffix}, start={position}")
            pieces.append(part)
            position += count
    return np.concatenate(pieces)


def scalar_targets(family, observed, master=None):
    width = observed.shape[1]
    if family in ("robotwin", "abc130k", "agilex", "interna1", "table30v2"):
        grippers = [width // 2 - 1, width - 1] if width % 2 == 0 else [width - 1]
    elif family == "agibot":
        grippers = [7, 15]
    elif family == "behavior":
        grippers = [11, 19]
    else:
        grippers = [width - 1]
    non_angular = [19] if family == "agibot" else [3] if family == "behavior" else []
    limit = None if family in ("robotwin", "behavior") else 6.28 if family == "droid" else 3.14
    checked = [column for column in range(width) if family != "agibot" or column not in grippers]
    finite = np.isfinite(observed).all(axis=1)
    mask = finite if limit is None else finite & (np.abs(observed[:, checked]) < limit).all(axis=1)
    targets = observed.copy()
    bounded = observed.copy() if limit is None else np.clip(observed, -limit, limit)
    if family == "agibot":
        bounded[:, grippers] = np.clip(observed[:, grippers], -1000, 1000)
    if master is not None:
        if master.shape != observed.shape:
            raise ValueError("master/observed shape mismatch")
        if family in ("abc130k", "agilex", "interna1"):
            if grippers != [6, 13]:
                raise ValueError("HWM master-gripper indices [6,13] disagree with native layout")
            targets[:, grippers] = master[:, grippers]
            bounded[:, grippers] = master[:, grippers]
        elif family == "behavior":
            targets = master.copy()
            bounded = master.copy()
            bounded[:, 3] = 0
            for column in grippers:
                bounded[:, column] = np.where(master[:, column] == -1, 0.0, 0.1)
    mask &= np.isfinite(bounded).all(axis=1)
    return targets, bounded, mask, grippers, non_angular, limit


def episode_fields(store, pack, record, family, rng):
    uuid, length = record["uuid"], int(record["num_steps"])
    blocks = rng.sample(range((length - 2) // 32 + 1), min(2, (length - 2) // 32 + 1))
    windows = sorted((1 + block * 32, min(length, 1 + block * 32 + 32)) for block in blocks)
    shard_size = store.get(pack / "meta", f"{uuid}/num_steps_per_shard", optional=True)
    if shard_size is not None and (type(shard_size) is not int or shard_size < 1):
        raise ValueError("invalid num_steps_per_shard")

    def read(suffix):
        return read_windows(store, pack, uuid, suffix, windows, shard_size)

    evidence = {"uuid": uuid, "pack": str(pack), "length": length, "windows": windows,
                "num_steps_per_shard": shard_size}
    if family == "egodex":
        poses = read("joint_state/transforms")
        if poses.ndim != 4 or poses.shape[-2:] != (4, 4):
            raise ValueError("EgoDex expected [T,J,4,4] transforms")
        positions = poses[..., :3, 3].reshape(len(poses), -1)
        confidence = read("joint_state/confidences")
        meta = store.get(pack / "meta", f"{uuid}/meta_data")
        fields = {"hand_keypoint_xyz_world": (positions, (), tuple(range(positions.shape[1]))),
                  "confidence": (confidence.reshape(len(poses), -1), (), tuple(range(confidence.shape[1])))}
        names = store.get(pack / "meta", "transform_names", optional=True)
        if names is None:
            names = meta.get("transform_names")
        if names is None:
            evidence["compatibility_warning"] = "HWM requires the global meta key transform_names; absent in sampled source. No hand labels or openness inferred."
        else:
            distances = np.stack([np.linalg.norm(poses[:, names.index(side + "ThumbTip"), :3, 3]
                                                 - poses[:, names.index(side + "IndexFingerTip"), :3, 3], axis=-1)
                                  for side in ("left", "right")], axis=-1)
            fields["thumb_index_distance_m_without_geometry_masks"] = (distances, (0, 1), ())
        evidence["raw_pose_shape"] = list(poses.shape)
        return evidence, fields, None
    if family == "libero":
        action = read("action")
        joints = read("observation/joint_state")
        fields = {"eef_xyz_rotvec_gripper_action": (action, (6,), tuple(range(6))),
                  "auxiliary_observed_joints_not_hwm_action": (joints, (), ())}
        return evidence, fields, None
    if family == "robocasa":
        pose = read("observation/ee_state")
        control = read("action/osc_action")
        gripper = read("action/gripper").reshape(len(pose), -1)
        fields = {"observed_eef_xyz_quaternion": (pose, (), tuple(range(pose.shape[1]))),
                  "osc_control_not_joint_angles": (control, (), tuple(range(control.shape[1]))),
                  "master_gripper": (gripper, tuple(range(gripper.shape[1])), ())}
        evidence["filters"] = {key: record.get(key) for key in ("if_mobile", "if_mimicgen")}
        return evidence, fields, None
    suffix = "observation/robot_state/joint_position" if family == "behavior" else "observation/robot_state/joint_positions"
    observed = read(suffix).astype(np.float64)
    master = None
    if family == "droid":
        grip = read("observation/robot_state/gripper_position").reshape(len(observed), 1)
        observed = np.concatenate([observed, grip], axis=1)
    if family in ("abc130k", "agilex", "interna1"):
        key = f"{uuid}/" + (f"{windows[0][0] // shard_size}/" if shard_size else "") + "observation/robot_state/master_joint_positions"
        with store.environment(pack / "meta").begin() as transaction:
            has_master = transaction.get(key.encode()) is not None
        if has_master:
            master = read("observation/robot_state/master_joint_positions")
        evidence["master_gripper_available"] = has_master
    elif family == "behavior":
        master = read("robot_action/joint_position")
    targets, bounded, mask, grippers, non_angular, limit = scalar_targets(family, observed, master)
    if family == "droid":
        keep = ~read("observation/timestamp/skip_action").astype(bool).reshape(-1)
        mask &= keep
        evidence["skip_action_rows"] = int((~keep).sum())
    fields = {"raw_observed": (observed, grippers, non_angular),
              "raw_target_before_bounds": (targets, grippers, non_angular)}
    if family == "behavior":
        mobile = read("observation/robot_state/mobile_traj")
        fields["mobile_trajectory_not_arm_angles"] = (mobile, (), tuple(range(mobile.shape[1])))
    evidence.update(hwm_clip_limit=limit, hwm_valid_rows_before_noise=int(mask.sum()),
                    sampled_rows=len(observed), excluded_rows_before_noise=int((~mask).sum()))
    return evidence, fields, (bounded[mask], grippers, non_angular)


def pack_paths(source, family):
    excluded = {str(Path(path)) for pattern in source.get("exclude_patterns", []) for path in glob.glob(pattern)}
    candidates = sorted({str(Path(path)) for pattern in source["path_patterns"] for path in glob.glob(pattern)
                         if Path(path).is_dir()} - excluded)
    return [Path(path) for path in candidates if not (family == "abc130k" and "/val/" in path)
            and not (family == "egodex" and Path(path).name == "test")]


def eligible(record, name):
    if not isinstance(record, dict) or not record.get("uuid") or int(record.get("num_steps", 0)) < 2 or record.get("error"):
        return False
    if name.startswith("robocasa_"):
        if record.get("if_mobile") is not False:
            return False
        if name != "robocasa_target" and record.get("if_mimicgen") is not (name == "robocasa_pretrain_mg"):
            return False
    return True


def audit_source(name, source, hwm, seed, packs=3, episodes=6):
    family = source["dataset_type"]
    rng = random.Random(seed + int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big"))
    path = hwm / source["hwm_reader_config"]
    result = {"dataset_type": family, "status": "not_sampled", "hwm_reader_config": source["hwm_reader_config"],
              "config_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "episodes": [], "errors": [],
              "empty_or_filtered_packs": [], "fields": {}, "sampling_target_episodes": episodes}
    method, table = config_table(path, source)
    result.update(normalization_method=method, scale_shift=table.tolist())
    paths = pack_paths(source, family)
    result["candidate_packs_after_split_exclusions"] = len(paths)
    rng.shuffle(paths)
    store = ReadonlyStore(2)
    batches, layouts = {}, {}
    seen = set()
    usable_packs = 0
    per_pack = (episodes + min(packs, len(paths)) - 1) // max(1, min(packs, len(paths)))
    try:
        for pack in paths[:max(packs * 3, 1)]:
            if len(result["episodes"]) >= episodes or usable_packs >= packs or len(result["errors"]) >= 12:
                break
            try:
                with store.environment(pack / "index").begin() as transaction:
                    keys = [key.decode() for key in transaction.cursor().iternext(values=False) if key != b"__len__"]
                rng.shuffle(keys)
                loaded = 0
                for key in keys[:512]:
                    record = store.get(pack / "index", key)
                    if not eligible(record, name) or record["uuid"] in seen:
                        continue
                    seen.add(record["uuid"])
                    try:
                        evidence, fields, normalization = episode_fields(store, pack, record, family, rng)
                        if normalization is not None:
                            values, grippers, non_angular = normalization
                            if values.shape[1] != table.shape[0]:
                                raise ValueError(f"table width {len(table)} != raw width {values.shape[1]}")
                            normalized = (values - table[:, 1]) / table[:, 0]
                            if family == "agibot":
                                selected = list(range(16)) + [18, 19]
                                normalized = normalized[:, selected]
                                non_angular = [17]
                                evidence["normalization_selected_raw_dimensions"] = selected
                            fields["hwm_normalized_valid_targets_before_noise"] = (normalized, grippers, non_angular)
                        for field, (values, grippers, non_angular) in fields.items():
                            layout = (values.shape[1], tuple(grippers), tuple(non_angular))
                            if field in layouts and layouts[field] != layout:
                                raise ValueError(f"heterogeneous layout in {name}: {field}")
                        for field, (values, grippers, non_angular) in fields.items():
                            layouts[field] = (values.shape[1], tuple(grippers), tuple(non_angular))
                            batches.setdefault(field, []).append(values)
                        evidence["index_key"] = key
                        result["episodes"].append(evidence)
                        loaded += 1
                    except (ValueError, KeyError, IndexError, TypeError) as error:
                        result["errors"].append({"pack": str(pack), "uuid": record["uuid"], "error": str(error)})
                    if loaded >= per_pack or len(result["episodes"]) >= episodes or len(result["errors"]) >= 12:
                        break
                if loaded:
                    usable_packs += 1
                else:
                    result["empty_or_filtered_packs"].append(str(pack))
            except Exception as error:
                result["errors"].append({"pack": str(pack), "error": str(error)})
    finally:
        store.close()
    for field, values in batches.items():
        _, grippers, non_angular = layouts[field]
        result["fields"][field] = summarize(np.concatenate(values), grippers=grippers, non_angular=non_angular)
    result["status"] = "sampled" if result["episodes"] else "failed_or_unavailable"
    if result["errors"] and result["episodes"]:
        result["status"] = "sampled_with_errors"
    elif any(episode.get("compatibility_warning") for episode in result["episodes"]):
        result["status"] = "sampled_with_compatibility_warning"
    return result


def audit_lerobot(source, seed):
    import pyarrow.parquet as parquet

    root = Path(source["root"])
    info = json.loads((root / "meta/info.json").read_text())
    rng = random.Random(seed)
    episodes = [json.loads(line) for line in (root / "meta/episodes.jsonl").read_text().splitlines()]
    selected = rng.sample(episodes, min(6, len(episodes)))
    result = {"status": "not_sampled", "episodes": [], "errors": [], "fields": {},
              "scope": "additional_LeRobot_overlay_not_added_to_LMDB_totals_or_training", "features": {
                  name: info["features"][name] for name in ("action", "observation.state")}}
    batches = {name: [] for name in ("action", "observation.state")}
    for episode in selected:
        index = episode["episode_index"]
        relative = info["data_path"].format(episode_chunk=index // info["chunks_size"], episode_index=index)
        try:
            table = parquet.read_table(root / relative, columns=list(batches))
            indices = sorted(rng.sample(range(len(table)), min(64, len(table))))
            fields = {name: np.asarray(table[name].to_pylist(), dtype=np.float64)[indices] for name in batches}
            for name, values in fields.items():
                if values.ndim != 2 or values.shape[1] != 14:
                    raise ValueError("overlay action/state expected 14 scalar coordinates")
            for name, values in fields.items():
                batches[name].append(values)
            result["episodes"].append({"episode_index": index, "path": str(root / relative), "steps": indices})
        except Exception as error:
            result["errors"].append({"episode_index": index, "error": str(error)})
    for name, values in batches.items():
        if values:
            result["fields"][name] = summarize(np.concatenate(values), grippers=[6, 13])
    result["status"] = "sampled_with_errors" if result["errors"] else "sampled"
    if not result["episodes"]:
        result["status"] = "failed_or_unavailable"
    return result


def save_report(target, report):
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", default="data/trajectory/inventory.json")
    parser.add_argument("--hwm", default="../hwm")
    parser.add_argument("--output", default="outputs/data-check/hwm-actions/report.json")
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument("--sources", nargs="*")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--include-additional", action="store_true")
    args = parser.parse_args()
    inventory_path = Path(args.inventory)
    inventory_bytes = inventory_path.read_bytes()
    inventory = json.loads(inventory_bytes)
    target = writable_output(args.output)
    hwm = Path(args.hwm)
    code_digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report = {"checked_at": datetime.now().astimezone().isoformat(), "seed": args.seed,
              "hwm_commit": subprocess.check_output(["git", "-C", str(hwm), "rev-parse", "HEAD"], text=True).strip(),
              "inventory_sha256": hashlib.sha256(inventory_bytes).hexdigest(),
              "audit_code_sha256": code_digest,
              "scope": "random_source_packs_then_episodes_then_two_32_step_blocks_no_images_no_training",
              "limits": {"packs": 3, "episodes": 6, "blocks_per_episode": 2, "steps_per_block": 32},
              "not_global_extrema_or_training_statistics": True,
              "not_full_hwm_pipeline": "scalar value/mask rules only; no FK, image, noise, motion skipping, upsampling or model",
              "split_policy": "exclude explicit ABC val and EgoDex test; other sources retain inventory grouping, not new train splits",
              "sources": {}}
    if args.resume and target.exists():
        previous = json.loads(target.read_text())
        for key in ("seed", "hwm_commit", "inventory_sha256", "scope", "limits"):
            if previous[key] != report[key]:
                raise ValueError(f"resume audit mismatch: {key}")
        if previous.get("audit_code_sha256") != code_digest:
            raise ValueError("resume audit implementation changed; use a new report")
        report = previous
    for name, source in inventory["sources"].items():
        if args.sources and name not in args.sources:
            continue
        previous = report["sources"].get(name)
        if args.resume and previous and previous.get("status") == "sampled":
            current_hash = hashlib.sha256((hwm / source["hwm_reader_config"]).read_bytes()).hexdigest()
            if previous["config_sha256"] != current_hash:
                raise ValueError(f"resume source configuration changed: {name}")
            continue
        try:
            result = audit_source(name, source, hwm, args.seed)
        except Exception as error:
            result = {"status": "failed_or_unavailable", "errors": [str(error)]}
        report["sources"][name] = result
        save_report(target, report)
        print(json.dumps({"source": name, "status": result["status"], "episodes": len(result.get("episodes", [])),
                          "errors": result.get("errors", [])[:2]}, ensure_ascii=False), flush=True)
    if args.include_additional:
        report["additional_sources"] = {}
        additional = inventory["additional_sources"]
        for name in ("robotwin_fastwam_lerobot_overlay", "agibot_legacy_statistics_root", "egosuite"):
            try:
                if name == "egosuite":
                    result = {"status": "unavailable", "reason": "inventory has no confirmed dataset root"}
                elif name == "robotwin_fastwam_lerobot_overlay":
                    result = audit_lerobot(additional[name], args.seed)
                else:
                    source = dict(inventory["sources"]["agibot"], path_patterns=[additional[name]["root"] + "/*/shard_*"],
                                  exclude_patterns=[])
                    result = audit_source(name, source, hwm, args.seed)
            except Exception as error:
                result = {"status": "failed_or_unavailable", "errors": [str(error)]}
            report["additional_sources"][name] = result
            save_report(target, report)
            print(json.dumps({"additional_source": name, "status": result["status"],
                              "errors": result.get("errors", [])[:2]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
