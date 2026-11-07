"""Extract pinned numeric FK contracts without scanning trajectory media."""

import argparse
import ast
import hashlib
import json
import uuid
from pathlib import Path

import numpy as np


def assignments(path, namespace, nodes=None):
    for node in nodes or ast.parse(path.read_text()).body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        try:
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
        except NameError:
            continue
    return namespace


def build(root, urdf_root):
    config_root = root / "starVLA/config/holobrain_data_configs"
    specs_path = root / "starVLA/config/dataset_specs.py"
    specs_node = next(node for node in ast.parse(specs_path.read_text()).body
                      if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "TRAINING_DATASETS"
                              for target in node.targets))
    import os

    specs = eval(compile(ast.Expression(specs_node.value), str(specs_path), "eval"),
                 {"os": os, "DATA_BASE": "/horizon-bucket/robot_lab2/datasets/all_data"})
    sources, files = {}, {}
    for spec in specs:
        family, setting = spec["dataset_type"], spec.get("setting_type")
        path = config_root / f"config_{family}_dataset.py"
        namespace = assignments(path, {"np": np, "Any": object, "uuid": uuid, "os": os})
        tree = ast.parse(path.read_text())
        recipe, normalization = None, None
        if family in ("robotwin", "table30v2", "abc130k"):
            preset = namespace["dataset_config"][setting]
            recipe = preset["kinematics" if family == "table30v2" else "kinematics_config"]
            normalization = preset["joint_scale_shift"]["min_max"]
        elif family in ("agibot", "rh20t"):
            recipe = namespace["kinematics_config"][setting or family]
            preset = namespace.get("scale_shift_config", {}).get(setting, namespace.get("dataset_config"))
            normalization = preset["joint_scale_shift"]["min_max"]
        elif family == "behavior":
            preset = namespace["BEHAVIOR1K_CONFIG"]
            recipe = preset["kinematics_config"]
            normalization = preset["joint_scale_shift"]["min_max"]
        elif family == "agilex":
            function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                            and node.name == "build_transforms")
            local = assignments(path, {"urdf": namespace["dataset_config"][setting]["urdf"]},
                                function.body)
            recipe = local.get("kinematics_config")
            if recipe is None:
                branch = next(node for node in function.body if isinstance(node, ast.If)
                              and any(isinstance(item, ast.Assign)
                                      and any(isinstance(target, ast.Name) and target.id == "kinematics_config"
                                              for target in item.targets) for item in node.body))
                recipe = assignments(path, {"urdf": namespace["dataset_config"][setting]["urdf"]},
                                     branch.body)["kinematics_config"]
            normalization = namespace["dataset_normalization_config"].get(
                spec["dataset_name"], namespace["default_normalization_config"])["joint_scale_shift"]["min_max"]
        elif family == "interna1":
            presets = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                           and node.name == "get_dataset_lmdb_config")
            local_presets = assignments(path, namespace.copy(), presets.body)
            preset = eval(compile(ast.Expression(next(node.value for node in presets.body
                                                     if isinstance(node, ast.Return))), str(path), "eval"),
                          local_presets)[setting]
            function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                            and node.name == "build_lmdb_transforms")
            local = assignments(path, {"urdf": preset["urdf"]}, function.body)
            key = "agilex" if "split_aloha" in setting else "arx"
            recipe = local[f"{key}_kinematics_config"]
            normalization = namespace["ROBOT_PROFILES"][preset["robot_type"]]["joint_scale_shift"]["min_max"]
        elif family == "droid":
            function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                            and node.name == "build_transforms")
            call = next(node for node in ast.walk(function) if isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Name) and node.func.id == "MultiArmKinematics")
            recipe = {keyword.arg: eval(compile(ast.Expression(keyword.value), str(path), "eval"), {})
                      for keyword in call.keywords}
            normalization = namespace["dataset_config"]["joint_scale_shift"]["min_max"]
        if recipe is not None:
            recipe = {key: value for key, value in recipe.items() if key in {
                "urdf", "arm_joint_id", "arm_joint_names", "arm_link_keys", "finger_keys", "ee_to_gripper"}}
            relative = recipe.pop("urdf").split("urdf_v20260814/")[-1]
            asset = urdf_root / relative
            recipe.update(urdf_path=str(asset), urdf_sha256=hashlib.sha256(asset.read_bytes()).hexdigest())
            kind = "joint_fk"
        else:
            kind = {"libero": "native_xyz_rotvec", "robocasa": "osc_local_delta",
                    "egodex": "human_keypoints"}[family]
        sources[spec["dataset_name"]] = {
            "family": family, "setting": setting, "kind": kind,
            "kinematics": recipe, "joint_min_max": normalization,
            "config": str(path.relative_to(root)),
        }
        files[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    files[str(specs_path.relative_to(root))] = hashlib.sha256(specs_path.read_bytes()).hexdigest()
    return {"version": 1, "hwm_files": files, "sources": sources}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hwm", type=Path, required=True)
    parser.add_argument("--urdf-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    contracts = build(arguments.hwm, arguments.urdf_root)
    lines = [json.dumps(name) + ": " + json.dumps(value, ensure_ascii=False)
             for name, value in contracts["sources"].items()]
    arguments.output.write_text(
        '{"version": 1, "hwm_files": ' + json.dumps(contracts["hwm_files"])
        + ', "sources": {\n' + ",\n".join(lines) + "\n}}\n")
    print(f"Extracted {len(contracts['sources'])} source contracts")


if __name__ == "__main__":
    main()
