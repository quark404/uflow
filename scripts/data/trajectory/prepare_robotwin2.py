"""Prepare missing RoboTwin-related catalogs from the pinned local HWM specification."""

import argparse
import ast
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

import yaml

from juice.dataloader.trajectory.collection import scan_collection
from juice.dataloader.trajectory.catalog import writable_output
from juice.training.recipes.robotwin2 import PRETRAIN_SOURCES, POSTTRAIN_SOURCES


def partition_beijing_robots(inventory):
    root = Path(inventory["data_base"]) / "horizon_beijing"
    piper = inventory["sources"]["horizon_beijing"]
    piper["exclude_patterns"] = [*piper["exclude_patterns"], f"{root}/*piper_x*"]
    inventory["sources"]["horizon_beijing_piper_x"]["path_patterns"] = [f"{root}/*piper_x*"]


def extend_inventory(inventory, hwm_root, contracts):
    path = Path(hwm_root) / "starVLA/config/dataset_specs.py"
    payload = path.read_bytes()
    checksum = hashlib.sha256(payload).hexdigest()
    if checksum != contracts["hwm_files"]["starVLA/config/dataset_specs.py"]:
        raise ValueError("HWM dataset specification differs from the pinned conversion contracts")
    assignment = next(node for node in ast.parse(payload).body if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "TRAINING_DATASETS"
                              for target in node.targets))
    namespace = {
        "os": os, "DATA_BASE": inventory["data_base"],
        "_glob_sorted": lambda *patterns, exclude_patterns=(): {
            "patterns": list(patterns),
            "exclude_patterns": ([exclude_patterns] if isinstance(exclude_patterns, str)
                                 else list(exclude_patterns or ()))},
    }
    specifications = eval(compile(ast.Expression(assignment.value), str(path), "eval"), namespace)
    result = deepcopy(inventory)
    added = []
    for specification in specifications:
        name = specification["dataset_name"]
        if name not in PRETRAIN_SOURCES + POSTTRAIN_SOURCES or name in result["sources"]:
            continue
        contract = contracts["sources"][name]
        if (specification["dataset_type"], specification.get("setting_type")) != (
                contract["family"], contract["setting"]):
            raise ValueError(f"HWM source/family/setting mismatch: {name}")
        paths = specification["data_paths"]
        selection = paths() if callable(paths) else {"patterns": list(paths), "exclude_patterns": []}
        result["sources"][name] = {
            "dataset_type": contract["family"], "setting_type": contract["setting"],
            "hwm_config": "starVLA/config/dataset_specs.py", "hwm_reader_config": contract["config"],
            "path_patterns": selection["patterns"], "exclude_patterns": selection["exclude_patterns"],
            "instruction_paths": specification.get("instruction_paths", []),
            "uflow_status": "catalog_scan_pending",
        }
        added.append(name)
    partition_beijing_robots(result)
    result["extension_provenance"] = {
        "hwm_root": str(hwm_root), "dataset_specs_sha256": checksum,
        "added_sources": added, "scope": "pinned_robotwin_sources_with_disjoint_beijing_robot_selection",
        "beijing_partition": "Piper-X including compound gripper names is excluded from Piper and selected under Piper-X",
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="data/trajectory/sources/robotwin.yaml", type=Path)
    parser.add_argument("--hwm-root", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--sources", nargs="+")
    arguments = parser.parse_args()
    config = yaml.safe_load(arguments.config.read_text())
    inventory_path = Path(config["inventory"])
    if not inventory_path.is_absolute():
        inventory_path = arguments.config.resolve().parent / inventory_path
    contracts = json.loads(Path("juice/dataloader/trajectory/common/hwm_contracts.json").read_text())
    inventory = extend_inventory(json.loads(inventory_path.read_text()), arguments.hwm_root, contracts)
    names = arguments.sources or [
        name for name in PRETRAIN_SOURCES + POSTTRAIN_SOURCES if name not in config["sources"]]
    if not names or len(set(names)) != len(names) or set(names) - set(PRETRAIN_SOURCES + POSTTRAIN_SOURCES):
        parser.error("sources must be a distinct nonempty subset of the RoboTwin plan")
    work = writable_output(arguments.work_dir.resolve() / "inventory.json").parent
    with (work / "inventory.json").open("x") as stream:
        json.dump(inventory, stream, ensure_ascii=False, indent=2)
    collection = {
        "version": 1, "kind": "collection", "inventory": str(work / "inventory.json"),
        "catalog_root": str(work / "catalogs"), "sources": names,
        "overrides": {name: {"index_length_policy": "actual_records"}
                      for name in names if name in (
                          "horizon_beijing", "horizon_beijing_piper_x",
                          "interna1_agile_split_aloha", "horizon_shanghai_highcam",
                          "horizon_shanghai_piper_x", "horizon_wuwen_piper_x")},
    }
    path = work / "collection.yaml"
    with path.open("x") as stream:
        yaml.safe_dump(collection, stream, sort_keys=False)
    report = scan_collection(path, work / "scan", arguments.workers)
    if report["status"] != "complete":
        raise SystemExit("Incomplete catalogs remain blocked; inspect collection-progress.json")


if __name__ == "__main__":
    main()
