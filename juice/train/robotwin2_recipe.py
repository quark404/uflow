"""Separate, reproducible RoboTwin-related recipes over the existing mixed trainer."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import yaml

from juice.data.trajectories.hwm import joint_fields
from juice.data.trajectories.hwm_conversion import source_contract, target_joint_semantics
from juice.train.trajectory_data import validate_training_sources


PRETRAIN_SOURCES = (
    "challenge", "challenge_finetune", "challenge_self_collect",
    "horizon_beijing", "horizon_beijing_piper_x", "horizon_grasp_anything", "horizon_shanghai",
    "horizon_shanghai_fold_clothes", "agilex", "robotwin1_0", "table30v2_aloha",
    "interna1_agile_split_aloha", "horizon_pnp", "horizon_shanghai_lowcam",
    "horizon_shanghai_highcam", "horizon_shanghai_piper_x", "horizon_giga_piper",
    "horizon_giga_piper_x", "horizon_agilex_piper", "horizon_wuwen_piper_x",
)
POSTTRAIN_SOURCES = (
    "robotwin2_0", "robotwin2_0_piper", "robotwin2_0_ur5_wsg",
    "robotwin2_0_arx_x5a", "robotwin2_0_franka_panda",
)


def robotwin2_recipe(base, collection_path, task_path, *, action, state=None,
                     stage="pretrain", sources=None, episodes_per_source=None):
    if action not in ("joint", "eef7", "eef8") or state not in (None, "joint", "eef7", "eef8"):
        raise ValueError("action/state must be joint, eef7 or eef8; state may be disabled")
    groups = {"pretrain": PRETRAIN_SOURCES, "posttrain": POSTTRAIN_SOURCES}
    if stage not in groups:
        raise ValueError("stage must be pretrain or posttrain")
    collection_path = Path(collection_path).resolve()
    collection = yaml.safe_load(collection_path.read_text())
    names = ([name for name in groups[stage] if name in collection["sources"]]
             if sources is None else list(sources))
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
    for name in names:
        if "normalization" in collection["overrides"][name]:
            continue
        contract = source_contract(name)
        fields, _ = joint_fields(len(contract["joint_min_max"]), contract["family"])
        semantics = target_joint_semantics(name)
        statistics = contract["joint_min_max"]
        collection["overrides"][name]["normalization"] = {
            "mode": "hwm_affine", "fields": list(fields), "semantics": semantics,
            "scale": [row[0] for row in statistics], "shift": [row[1] for row in statistics],
            "provenance": {"source": name, "hwm_config": contract["config"], "clipping": False}}
    tasks = yaml.safe_load(Path(task_path).read_text())
    tasks.pop("episode_sources", None)
    tasks.pop("max_episodes", None)
    tasks.pop("max_episodes_per_source", None)
    if episodes_per_source is not None:
        tasks["max_episodes_per_source"] = episodes_per_source
    tasks["image_size"] = base.image_size
    cfg = replace(base, trajectory_task_cache_dir=None, trajectory_image_read_mode="parallel", action_dim=16,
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


def write_robotwin2_recipe(directory, cfg, collection, tasks):
    directory = Path(directory).resolve()
    if directory.is_relative_to("/horizon-bucket") or directory.is_relative_to("/jfs-public"):
        raise ValueError("run recipes must be written to job output, not input storage")
    directory.mkdir(parents=True, exist_ok=False)
    files = []
    if collection is not None:
        collection_path = directory / "episodes.yaml"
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
