"""Read the portable manifest for a single trajectory source."""

import json
import os
from pathlib import Path
import re

import yaml

from juice.dataloader.trajectory.common.schema import validate_holdout_entries


EEF8_REPRESENTATIONS = {"action": "eef8", "state": "eef8",
                        "calibration_provenance": "hwm_pinned_urdf_source_base_not_world_calibrated"}


def asset_path(base, value):
    if not isinstance(value, str) or not value:
        raise ValueError("trajectory asset path must be a nonempty string")
    path = Path(value)
    return value if path.is_absolute() else os.path.abspath(base / path)


def parse_source_bundle(document, directory):
    required = {"schema_version", "source", "catalog", "task_index", "validation_episodes"}
    optional = {"representations", "cameras", "identity_policy", "index_length_policy", "excluded_packs"}
    if (not isinstance(document, dict) or type(document.get("schema_version")) is not int
            or document["schema_version"] != 1 or not required <= document.keys()
            or document.keys() - required - optional):
        raise ValueError("source bundle requires schema_version=1, source, catalog, task_index and validation_episodes")
    name = document["source"]
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_]+", name):
        raise ValueError("invalid bundle source name")
    source = {key: value for key, value in document.items() if key not in ("schema_version", "source")}
    for key in ("catalog", "task_index"):
        source[key] = asset_path(directory, source[key])
        if not Path(source[key]).is_file():
            raise FileNotFoundError(f"{name}: missing {key}: {source[key]}")
    if not Path(source["task_index"]).match("tasks*.sqlite"):
        raise ValueError(f"{name}: task_index must be a tasks*.sqlite file")
    if "excluded_packs" in source:
        if not isinstance(source["excluded_packs"], list):
            raise ValueError(f"{name}: excluded_packs must be a list of catalog pack paths")
        source["excluded_packs"] = [asset_path(directory, value) for value in source["excluded_packs"]]
        if len(set(source["excluded_packs"])) != len(source["excluded_packs"]):
            raise ValueError(f"{name}: duplicate excluded pack")
    entries = source["validation_episodes"]
    if isinstance(entries, str):
        entries = yaml.safe_load(Path(asset_path(directory, entries)).read_text())
    validate_holdout_entries(entries, name)
    source["validation_episodes"] = entries
    if "cameras" in source:
        cameras = source["cameras"]
        if (not isinstance(cameras, list) or not cameras
                or any(not isinstance(camera, str) or not camera for camera in cameras)
                or len(set(cameras)) != len(cameras)):
            raise ValueError(f"{name}: cameras must be a distinct nonempty list")
    if "representations" in source:
        representations = source["representations"]
        if not isinstance(representations, dict):
            raise ValueError(f"{name}: representations must be a mapping")
        stats = representations.get("xyz_stats")
        if isinstance(stats, str):
            stats = json.loads(Path(asset_path(directory, stats)).read_text())
            if not isinstance(stats, dict):
                raise ValueError(f"{name}: expected an XYZ statistics object")
        if stats is not None:
            if not isinstance(stats, dict):
                raise ValueError(f"{name}: expected an XYZ statistics object")
            representations = {**EEF8_REPRESENTATIONS, **representations, "xyz_stats": stats}
            excluded = stats.get("validation_episodes")
            validate_holdout_entries(excluded, name)
            if ({row["episode_id"] for row in entries} != {row["episode_id"] for row in excluded}
                    or stats.get("excluded_validation_episodes", len(excluded)) != len(excluded)):
                raise ValueError(f"{name}: XYZ statistics do not exclude the declared holdout")
        required = EEF8_REPRESENTATIONS.keys()
        if not required <= representations.keys() or representations.keys() - required - {"rotation_branch", "xyz_stats"}:
            raise ValueError(f"{name}: representations require action, state and calibration_provenance")
        source["representations"] = representations
    return name, source


def load_source_bundles(references, directory):
    if not isinstance(references, (list, dict)) or not references:
        raise ValueError("source_bundles must be a nonempty list or source-to-path mapping")
    items = references.items() if isinstance(references, dict) else ((None, value) for value in references)
    bundles = {}
    for expected, value in items:
        path = Path(asset_path(directory, value))
        name, source = parse_source_bundle(yaml.safe_load(path.read_text()), path.parent)
        if isinstance(references, dict) and expected != name:
            raise ValueError(f"source bundle mapping key {expected!r} differs from manifest source {name!r}")
        if name in bundles:
            raise ValueError(f"duplicate source bundle: {name}")
        bundles[name] = source
    return bundles
