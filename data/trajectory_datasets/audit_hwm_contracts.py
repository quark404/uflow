"""Bounded CPU HWM FK comparison or real bucket episode/task loading."""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from juice.data.trajectories.hwm_conversion import HWMJointConverter


def audit(hwm_root):
    path = hwm_root / "starVLA/dataloader/common/kinematics.py"
    spec = importlib.util.spec_from_file_location("hwm_reference_kinematics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from juice.data.trajectories import hwm_conversion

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


def audit_loads(plan_path, output, samples):
    import hashlib
    from datetime import datetime, timezone
    import yaml

    from juice.data.trajectories.collection import CHALLENGE_TASK_NAMES, write_report
    from juice.data.trajectories.dataset import TaskRule, TrajectoryTaskDataset
    from juice.data.trajectories.hwm import HWMTrajectoryAdapter
    from juice.data.trajectories import hwm_conversion
    from juice.data.trajectories.hwm_conversion import HWMRepresentationAdapter, representation_normalization, source_contract
    from juice.data.trajectories.normalization import normalize_action, denormalize_action
    from juice.data.trajectories.schema import EpisodeWindow

    plan = yaml.safe_load(plan_path.read_text())
    if plan.get("version") != 1 or plan.get("representations") != ["joint", "eef7", "eef8"] or samples < 1:
        raise ValueError("Load audit requires a versioned three-representation plan and positive sample count")
    report = {"checked_at": datetime.now(timezone.utc).isoformat(),
              "scope": "all_planned_sources_bounded_real_episode_and_five_task_loading_no_gpu_training",
              "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
              "converter_sha256": hashlib.sha256(Path(hwm_conversion.__file__).read_bytes()).hexdigest(),
              "contracts_sha256": hashlib.sha256(Path(hwm_conversion.__file__).with_name("hwm_contracts.json").read_bytes()).hexdigest(),
              "samples_per_source": samples, "physical_calibration_verified": False,
              "normalization": "fixed_hwm_affine_action_and_observed_state_roundtrip_no_clipping", "sources": {}}
    tasks = ("action_policy", "goal_prediction", "world_model", "joint_va", "world_model_no_language")
    for name, selection in plan["sources"].items():
        result = report["sources"][name] = {"status": "checking", "stage": selection["stage"], "episodes": [], "errors": []}
        print(f"loading {name}", flush=True)
        adapter = HWMTrajectoryAdapter()
        try:
            contract = source_contract(name)
            if (contract["family"] not in ("robotwin", "agilex", "table30v2", "interna1")
                    or name not in ("table30v2_aloha", "interna1_agile_split_aloha")
                    and contract["family"] not in ("robotwin", "agilex")):
                raise ValueError("Load plan contains an excluded embodiment")
            pack = Path(selection["pack"]).resolve()
            if not str(pack).startswith("/horizon-bucket/"):
                raise ValueError("Load audit must read original bucket media, not JFS or staged copies")
            paths = plan["instruction_paths"]
            options = {"family": contract["family"], "setting_type": contract["setting"],
                       "instruction_paths": paths.get(name, paths["default_agilex"] if contract["family"] == "agilex" else [])}
            if name == "challenge":
                options["task_name_prefix_map"] = CHALLENGE_TASK_NAMES
            elif name == "challenge_finetune":
                options["task_name_prefix_map"] = {task: task for task in CHALLENGE_TASK_NAMES.values()}
            source = {"name": name, "adapter": "hwm_lmdb", "options": options, "split": "train",
                      "paths": [str(pack)], "max_episodes": samples, "normalization": {"mode": "deferred"}}
            references = adapter.discover(source)
            if len(references) != samples:
                raise ValueError("Pack did not provide the requested real episode count")
            for reference in references:
                native = adapter.read_episode(reference)
                entry = {"pack": reference.path, "uuid": reference.uuid, "length": reference.length,
                         "native_semantics": native.action_semantics,
                         "urdf_sha256": contract["kinematics"]["urdf_sha256"], "modalities": {}}
                result["episodes"].append(entry)
                for representation in plan["representations"]:
                    configured = {**source, "adapter": "hwm_representation_lmdb", "representations": {
                        "action": representation, "state": representation, "frame": "base",
                        "common_from_base": np.eye(4).tolist(),
                        "calibration_provenance": "source_base_numeric_audit_only_not_physical_calibration"}}
                    converted_adapter = HWMRepresentationAdapter()
                    dataset = None
                    try:
                        converted_adapter.configure(configured)
                        episode = converted_adapter.read_episode(reference)
                        width = converted_adapter.representation_fk.width if representation == "joint" else (
                            7 if representation == "eef7" else 8) * len(converted_adapter.representation_fk.tcp_slots)
                        if episode.action_targets.shape != (reference.length, width):
                            raise ValueError("Converted action width mismatch")
                        state = episode.observations["robot/state"]
                        state_valid = episode.observations["robot/state_valid"]
                        if state.shape != episode.action_targets.shape or not np.isfinite(state[state_valid]).all():
                            raise ValueError("Converted observed state shape/finite mismatch")
                        if not state_valid.any() or not episode.action_valid.any():
                            raise ValueError("No valid robot action/state in the selected episode")
                        if representation == "joint":
                            np.testing.assert_array_equal(episode.action_targets,
                                                          np.where(native.action_valid, native.action_targets, 0))
                            observed = native.observations["observation/robot_state/joint_positions"]
                            np.testing.assert_allclose(state[state_valid], observed[state_valid], atol=1e-6)
                        else:
                            arm_width = 7 if representation == "eef7" else 8
                            grip_columns = [arm_width - 1, arm_width * 2 - 1]
                            rows = episode.action_valid.all(axis=1)
                            native_grips = native.metadata["gripper_indices"]
                            np.testing.assert_array_equal(episode.action_targets[rows][:, grip_columns],
                                                          native.action_targets[rows][:, native_grips])
                        if representation == "eef8":
                            for values, valid in ((state, state_valid), (episode.action_targets, episode.action_valid)):
                                values = values.reshape(-1, 2, 8)
                                valid = valid.reshape(-1, 2, 8).all(axis=-1)
                                np.testing.assert_allclose(np.linalg.norm(values[valid, 3:7], axis=-1), 1, atol=1e-5)
                        normalization_errors = {}
                        for label, values, valid in (
                                ("action", episode.action_targets, episode.action_valid),
                                ("state", state, state_valid)):
                            policy = representation_normalization(
                                name, representation, native.action_semantics, observed=label == "state")
                            raw, mask = torch.from_numpy(values.copy()), torch.from_numpy(valid.copy())
                            normalized = normalize_action(raw, mask, policy)
                            expected_values = (values - np.array(policy["shift"])) / np.array(policy["scale"])
                            np.testing.assert_allclose(
                                normalized.numpy()[valid], expected_values[valid], atol=2e-5, rtol=2e-6)
                            restored = denormalize_action(normalized, policy)
                            torch.testing.assert_close(restored[mask], raw[mask], atol=2e-5, rtol=2e-6)
                            if normalized[~mask].any():
                                raise ValueError("Normalization did not preserve invalid-channel masking")
                            normalization_errors[label] = float((restored[mask] - raw[mask]).abs().max())
                        steps = (0, reference.length // 2, reference.length - 1, -1)
                        window = converted_adapter.read_window(reference, steps)
                        expected = EpisodeWindow.from_episode(episode, steps)
                        np.testing.assert_array_equal(window.action_targets, expected.action_targets)
                        np.testing.assert_array_equal(window.action_valid, expected.action_valid)
                        rules = [TaskRule(name=task, horizon=min(4, reference.length - 1)) for task in tasks]
                        dataset = TrajectoryTaskDataset([episode], {name: configured}, rules, ["top"], image_size=32)
                        loaded = []
                        for block in range(len(dataset.blocks)):
                            item = dataset[dataset.ends[block - 1] if block else 0]
                            loaded.append(item["task"])
                            for values in (*item["condition"].values(), *item["target"].values()):
                                if isinstance(values, torch.Tensor) and not torch.isfinite(values).all():
                                    raise ValueError("Nonfinite loaded task tensor")
                        if set(loaded) != set(tasks):
                            raise ValueError("Not all five tasks could load real images/action windows")
                        entry["modalities"][representation] = {
                            "action_width": width, "state_width": state.shape[1],
                            "valid_action_rows": int(episode.action_valid.all(axis=1).sum()),
                            "valid_state_rows": int(state_valid.all(axis=1).sum()),
                            "tasks_loaded": loaded, "window_matches_episode": True,
                            "normalization_roundtrip_max_error": normalization_errors,
                            "action_gripper_preserved": True, "observed_state_independent": True}
                    finally:
                        if dataset is not None:
                            dataset.close()
                        converted_adapter.close()
                print(f"passed {name}: joint/eef7/eef8 and five tasks", flush=True)
            result["status"] = "passed"
        except Exception as error:
            result["status"] = "failed"
            result["errors"].append(f"{type(error).__name__}: {error}")
            print(f"failed {name}: {error}", flush=True)
        finally:
            adapter.close()
            write_report(output, report)
    report["passed_sources"] = sum(result["status"] == "passed" for result in report["sources"].values())
    report["status"] = "passed" if report["passed_sources"] == len(plan["sources"]) else "incomplete"
    write_report(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hwm-root", type=Path)
    parser.add_argument("--load-plan", type=Path)
    parser.add_argument("--samples-per-source", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.output.exists():
        raise ValueError("Use a new audit output; historical evidence must not be overwritten")
    if arguments.load_plan is not None:
        report = audit_loads(arguments.load_plan, arguments.output, arguments.samples_per_source)
        print(f"Real source loading passed: {report['passed_sources']}/{len(report['sources'])}")
        if report["status"] != "passed":
            raise SystemExit(1)
        return
    if arguments.hwm_root is None:
        parser.error("--hwm-root is required without --load-plan")
    report = audit(arguments.hwm_root)
    arguments.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"HWM FK comparisons passed: {len(report['fk_sources'])}")


if __name__ == "__main__":
    main()
