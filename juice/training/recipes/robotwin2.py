"""Separate, reproducible RoboTwin-related recipes over the existing mixed trainer."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

import yaml

from juice.dataloader.trajectory.loader import validate_training_sources
from juice.dataloader.trajectory.sources import get_source, stage_sources


PRETRAIN_SOURCES = tuple(name for name in stage_sources("pretrain") if name != "agilex")
POSTTRAIN_SOURCES = stage_sources("posttrain")
CLEAN_POSTTRAIN_SOURCES = stage_sources("posttrain_clean")


def load_xyz_statistics(path):
    document = yaml.safe_load(Path(path).read_text())
    if document["version"] != 3:
        return document
    sources = {}
    for name, settings in document["sources"].items():
        audit = yaml.safe_load(Path(settings["statistics"]).read_text())
        stats = audit["sources"][name] if audit["version"] == 2 else audit
        if (stats["source"] != name or stats["minimum"] != settings["minimum"]
                or stats["maximum"] != settings["maximum"]):
            raise ValueError("XYZ YAML bounds disagree with the fitted source statistics")
        sources[name] = stats
    return {"version": 2, "sources": sources}


def robotwin2_recipe(base, collection_path, task_path, *, action, state=None,
                     stage="pretrain", sources=None, episodes_per_source=None, rotation_branch=None, xyz_stats=None):
    if action not in ("joint", "eef7", "eef8") or state not in (None, "joint", "eef7", "eef8"):
        raise ValueError("action/state must be joint, eef7 or eef8; state may be disabled")
    groups = {"pretrain": PRETRAIN_SOURCES, "posttrain": POSTTRAIN_SOURCES,
              "posttrain_clean": CLEAN_POSTTRAIN_SOURCES}
    if stage not in groups:
        raise ValueError("stage must be pretrain, posttrain or posttrain_clean")
    if stage == "posttrain_clean" and action == "eef8" and xyz_stats is None:
        raise ValueError("Clean 2500 EEF8 training requires its own train-only XYZ statistics")
    collection_path = Path(collection_path).resolve()
    collection = yaml.safe_load(collection_path.read_text())
    names = ([name for name in groups[stage] if name in collection["sources"]]
             if sources is None else list(sources))
    if sources is None and stage == "pretrain" and xyz_stats is not None:
        names = [name for name in names if name != "horizon_grasp_anything"]
    if not names or len(set(names)) != len(names) or set(names) - set(groups[stage]):
        raise ValueError("sources must be a distinct nonempty subset of the selected stage")
    if "horizon_grasp_anything" in names and not {
            "horizon_beijing", "horizon_beijing_piper_x"}.issubset(names):
        raise ValueError("Grasp-Anything aliases require both canonical Beijing sources to select the correct robot")
    names.sort(key=groups[stage].index)
    if episodes_per_source is not None and (
            type(episodes_per_source) is not int or episodes_per_source < 1):
        raise ValueError("episodes_per_source must be positive or omitted for full catalogs")
    if set(names) - set(collection["sources"]):
        raise ValueError("selected sources are absent from the collection")
    inventory = Path(collection["inventory"])
    collection["inventory"] = str(inventory if inventory.is_absolute() else collection_path.parent / inventory)
    collection["sources"] = names
    collection["overrides"] = {
        name: deepcopy(collection.get("overrides", {}).get(name, {})) for name in names}
    collection["representations"] = {
        "action": action, "state": state,
        "calibration_provenance": "hwm_pinned_urdf_source_base_not_world_calibrated"}
    if rotation_branch is not None:
        if action != "eef7" or rotation_branch != "window_continuous_v1":
            raise ValueError("rotation_branch=window_continuous_v1 requires EEF7 actions")
        collection["representations"]["rotation_branch"] = rotation_branch
    if xyz_stats is not None:
        if action != "eef8" or state not in (None, "eef8"):
            raise ValueError("XYZ statistics require EEF8 actions and optional EEF8 state")
        if xyz_stats["version"] == 2:
            statistics = xyz_stats["sources"]
            if set(statistics) != set(names):
                raise ValueError("XYZ statistics must cover exactly the selected sources")
            if episodes_per_source is not None:
                raise ValueError("Multisource XYZ statistics use full catalogs with the fitted fixed holdout")
            for name in names:
                collection["overrides"][name]["representations"] = {
                    **collection["representations"], "xyz_stats": statistics[name]}
        else:
            if names != [xyz_stats["source"]]:
                raise ValueError("Single-source XYZ statistics must match the selected source")
            if episodes_per_source is not None and episodes_per_source <= len(xyz_stats["validation_episodes"]):
                raise ValueError("bounded XYZ selection must leave training episodes after the fitted holdout")
            collection["representations"]["xyz_stats"] = xyz_stats
    for name in names:
        if "normalization" in collection["overrides"][name]:
            continue
        collection["overrides"][name]["normalization"] = get_source(name).native_normalization()
    tasks = yaml.safe_load(Path(task_path).read_text())
    tasks.pop("episode_sources", None)
    tasks.pop("max_episodes", None)
    tasks.pop("max_episodes_per_source", None)
    if episodes_per_source is not None:
        tasks["max_episodes_per_source"] = episodes_per_source
    tasks["image_size"] = base.image_size
    cfg = replace(base, trajectory_task_cache_dir=None, action_dim=16,
                  state_dim=16 if state is not None else 0,
                  action_mode="padded", action_normalization="hwm_affine",
                  init_backbone_only=True)
    return cfg, collection, tasks


def abc130k_recipe(base, task_path, *, episodes=None):
    task_path = Path(task_path).resolve()
    tasks = yaml.safe_load(task_path.read_text())
    episode_path = Path(tasks["episode_config"])
    tasks["episode_config"] = str(
        episode_path if episode_path.is_absolute() else task_path.parent / episode_path)
    if episodes is not None:
        if type(episodes) is not int or episodes < 1:
            raise ValueError("episodes must be positive")
        tasks["max_episodes"] = episodes
    cfg = replace(base, state_dim=0, trajectory_task_cache_dir=None)
    return cfg, None, tasks


def robotwin2_trajectory_recipe(base, collection_path, task_path, *, action, state="joint",
                                stage="pretrain", sources=None, episodes_per_source=None, rotation_branch=None,
                                xyz_stats=None):
    cfg, collection, tasks = robotwin2_recipe(
        base, collection_path, task_path, action=action, state=state, stage=stage,
        sources=sources, episodes_per_source=episodes_per_source, rotation_branch=rotation_branch, xyz_stats=xyz_stats)
    task_names = {task["name"] for task in tasks["tasks"]}
    cfg = replace(cfg, trajectory_only_training=True, train_datasets=[], train_dataset_samples=[],
                  vqa_source_weights=[], mixed_streaming_image_text=False, vqa_compact_index=False,
                  mixed_domain_cycle=["trajectory"],
                  eef8_diagnostics=("action_state" if state == "eef8" else "action") if action == "eef8" else "off",
                  vla_tasks={name: weight for name, weight in cfg.vla_tasks.items() if name in task_names})
    return cfg, collection, tasks


def select_trajectory_tasks(cfg, tasks, selected=None, weights=None):
    from juice.training.objectives.vla import validate_tasks

    available = {task["name"] for task in tasks["tasks"]}
    selected = [task["name"] for task in tasks["tasks"]] if selected is None else list(selected)
    weights = {} if weights is None else weights
    if not selected or len(selected) != len(set(selected)) or set(selected) - available:
        raise ValueError("select distinct tasks present in the trajectory recipe")
    if weights.keys() - set(selected):
        raise ValueError("task weights refer to an unselected trajectory task")
    adjusted = {name: weights.get(name, cfg.vla_tasks.get(name, 1.0)) for name in selected}
    if any(type(value) not in (int, float) for value in adjusted.values()):
        raise ValueError("task weights must be numeric")
    validate_tasks(adjusted)
    enabled = {name: weight for name, weight in adjusted.items() if weight > 0}
    configured = {name: weight for name, weight in cfg.vla_tasks.items() if name not in available}
    configured.update(enabled)
    return replace(cfg, vla_tasks=configured), {
        **tasks, "tasks": [task for task in tasks["tasks"] if task["name"] in enabled]}


def write_robotwin2_recipe(directory, cfg, collection, tasks, *, allow_jfs=False):
    directory = Path(directory).resolve()
    if directory.is_relative_to("/horizon-bucket") or (not allow_jfs and directory.is_relative_to("/jfs-public")):
        raise ValueError("run recipes must be written to job output, not input storage")
    directory.mkdir(parents=True, exist_ok=False)
    files = []
    if collection is not None:
        collection_path = directory / "episodes.yaml"
        stats = (collection.get("representations") or {}).get("xyz_stats")
        if stats is not None and tasks.get("max_episodes_per_source") is not None:
            from juice.dataloader.trajectory.catalog import CatalogEpisodes
            from juice.dataloader.trajectory.collection import collection_sources
            from juice.dataloader.trajectory.common.schema import episode_public_id

            with NamedTemporaryFile(mode="w", dir=directory, suffix=".yaml") as temporary:
                yaml.safe_dump(collection, temporary, sort_keys=False)
                temporary.flush()
                _, sources, _ = collection_sources(temporary.name)
            episodes = CatalogEpisodes(sources[0])
            try:
                count = tasks["max_episodes_per_source"]
                if count > len(episodes):
                    raise ValueError("bounded XYZ selection exceeds the source catalog")
                held = {item["episode_number"] for item in stats["validation_episodes"]}
                for item in stats["validation_episodes"]:
                    reference = episodes.descriptor(item["episode_number"])[0]
                    if (reference.source, episode_public_id(reference, sources[0])) != (item["source"], item["episode_id"]):
                        raise ValueError("fitted XYZ holdout identities disagree with the source catalog")
                selected = held | set(random.Random(cfg.seed).sample(
                    [index for index in range(len(episodes)) if index not in held], count - len(held)))
                manifest = {"version": 1, "split": "train", "episodes": []}
                for index in sorted(selected):
                    reference = episodes.descriptor(index)[0]
                    manifest["episodes"].append({
                        "source": reference.source, "pack": reference.path, "uuid": reference.uuid})
            finally:
                episodes.close()
            manifest_path = directory / "episode_subset.json"
            manifest_path.write_text(json.dumps(manifest, indent=2))
            collection = deepcopy(collection)
            collection["overrides"][sources[0]["name"]]["episode_manifest"] = str(manifest_path)
            tasks = {key: value for key, value in tasks.items() if key != "max_episodes_per_source"}
        files.append((collection_path, collection))
        tasks = {**tasks, "episode_config": str(collection_path)}
    tasks_path = directory / "tasks.yaml"
    cfg = replace(cfg, trajectory_config=str(tasks_path))
    files.extend(((tasks_path, tasks), (directory / "train.yaml", cfg.to_dict())))
    for path, value in files:
        with path.open("x") as stream:
            yaml.safe_dump(value, stream, sort_keys=False)
    validate_training_sources(tasks_path, cfg.action_normalization)
    return cfg, directory / "train.yaml"
