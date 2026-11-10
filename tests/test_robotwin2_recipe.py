import hashlib
import importlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from juice.data.trajectories.collection import collection_sources
from juice.train.config import TrainConfig
from juice.train.robotwin2_recipe import (
    POSTTRAIN_SOURCES, PRETRAIN_SOURCES, abc130k_recipe, robotwin2_recipe, write_robotwin2_recipe,
)
from juice.train.trajectory_data import validate_training_sources


BASE = Path("training_submit/5090/configs/v0_local_4gpu_smoke.yaml")
COLLECTION = Path("data/trajectory_datasets/robotwin2_training.yaml")
TASKS = Path("training_submit/5090/trajectory_tasks/abc130k_va_full.yaml")


class Robotwin2RecipeTests(unittest.TestCase):
    def test_preparation_extends_only_pinned_plan_without_changing_old_inventory(self):
        from data.trajectory_datasets.prepare_robotwin2 import extend_inventory

        specification = """TRAINING_DATASETS = [
    dict(dataset_name="horizon_pnp", dataset_type="agilex", setting_type="piper",
         data_paths=lambda: _glob_sorted(f"{DATA_BASE}/packs/*",
                                       exclude_patterns=f"{DATA_BASE}/packs/excluded"),
         instruction_paths=[f"{DATA_BASE}/instructions"]),
    dict(dataset_name="unrelated", dataset_type="agilex", data_paths=[]),
]
"""
        inventory = {"data_base": "/horizon-bucket/example", "sources": {
            "challenge": {"path_patterns": ["original"], "checked_at": "historical"}}}
        original = json.dumps(inventory, sort_keys=True)
        contracts = {
            "hwm_files": {"starVLA/config/dataset_specs.py":
                          hashlib.sha256(specification.encode()).hexdigest()},
            "sources": {"horizon_pnp": {
                "family": "agilex", "setting": "piper", "config": "pinned_reader"}}}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "starVLA/config/dataset_specs.py"
            path.parent.mkdir(parents=True)
            path.write_text(specification)
            result = extend_inventory(inventory, temporary, contracts)
            self.assertEqual(set(result["sources"]), {"challenge", "horizon_pnp"})
            self.assertEqual(result["sources"]["challenge"], inventory["sources"]["challenge"])
            source = result["sources"]["horizon_pnp"]
            self.assertEqual(source["path_patterns"], ["/horizon-bucket/example/packs/*"])
            self.assertEqual(source["exclude_patterns"], ["/horizon-bucket/example/packs/excluded"])
            self.assertEqual(source["instruction_paths"], ["/horizon-bucket/example/instructions"])
            self.assertEqual(json.dumps(inventory, sort_keys=True), original)
            path.write_text(specification + "\n")
            with self.assertRaisesRegex(ValueError, "pinned"):
                extend_inventory(inventory, temporary, contracts)

    def test_preparation_records_empty_pack_policy_without_overwriting_inputs(self):
        from data.trajectory_datasets import prepare_robotwin2

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inventory = root / "inventory.json"
            inventory.write_text('{"sources": {}}')
            config = root / "input.yaml"
            config.write_text(yaml.safe_dump({"inventory": str(inventory), "sources": []}))
            originals = {path: path.read_bytes() for path in (inventory, config)}
            arguments = ["prepare_robotwin2", "--config", str(config), "--hwm-root", temporary,
                         "--work-dir", str(root / "prepared"), "--sources",
                         "horizon_wuwen_piper_x", "horizon_giga_piper"]
            with patch("sys.argv", arguments), patch.object(
                    prepare_robotwin2, "extend_inventory", return_value={"sources": {}}), patch.object(
                    prepare_robotwin2, "scan_collection", return_value={"status": "complete"}) as scan:
                prepare_robotwin2.main()
                prepared = yaml.safe_load((root / "prepared/collection.yaml").read_text())
                self.assertEqual(prepared["overrides"], {
                    "horizon_wuwen_piper_x": {"index_length_policy": "actual_records"}})
                self.assertEqual(prepared["sources"], arguments[-2:])
                scan.assert_called_once()
                with self.assertRaises(FileExistsError):
                    prepare_robotwin2.main()
            self.assertEqual(originals, {path: path.read_bytes() for path in originals})

    def test_launcher_can_keep_platform_tensorboard_directory(self):
        launcher = importlib.import_module("training_submit.5090.train_robotwin2")
        with tempfile.TemporaryDirectory() as temporary:
            arguments = ["train_robotwin2", "--dataset", "abc130k", "--gpus", "2",
                         "--run-name", "abc_compat", "--output-root", temporary,
                         "--prepare-only", "--set", "tensorboard_dir=/job_tboard"]
            with patch("sys.argv", arguments), patch("sys.stdout", io.StringIO()):
                launcher.main()
            cfg = TrainConfig.from_yaml(Path(temporary) / "abc_compat/recipe/train.yaml")
            self.assertEqual(cfg.tensorboard_dir, "/job_tboard")
            self.assertEqual(cfg.batch_size, cfg.micro_batch_size * cfg.grad_accum_steps * 2)
            self.assertEqual(cfg.state_dim, 0)

    def test_interna1_recipe_declares_optional_master_gripper_target_policy(self):
        base = TrainConfig.from_yaml(BASE)
        source = "interna1_agile_split_aloha"
        collection = yaml.safe_load(COLLECTION.read_text())
        if source not in collection["sources"]:
            collection["sources"].append(source)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "collection.yaml"
            path.write_text(yaml.safe_dump(collection))
            for action in ("joint", "eef7", "eef8"):
                _, prepared, _ = robotwin2_recipe(
                    base, path, TASKS, action=action, state="joint", sources=[source])
                self.assertEqual(prepared["overrides"][source]["normalization"]["semantics"],
                                 "absolute_observed_joint_target_with_optional_master_gripper")
                self.assertEqual(prepared["representations"]["state"], "joint")

    def test_abc_compatibility_recipe_preserves_training_and_native_actions(self):
        base = TrainConfig.from_yaml(BASE)
        cfg, collection, tasks = abc130k_recipe(base, TASKS)
        self.assertIsNone(collection)
        self.assertIsNone(cfg.trajectory_task_cache_dir)
        self.assertEqual(cfg.action_dim, base.action_dim)
        self.assertEqual(cfg.action_normalization, base.action_normalization)
        self.assertEqual(cfg.trajectory_image_read_mode, base.trajectory_image_read_mode)
        self.assertEqual(cfg.vla_tasks, base.vla_tasks)
        self.assertEqual(cfg.train_datasets, base.train_datasets)
        self.assertEqual(cfg.state_dim, 0)
        with tempfile.TemporaryDirectory() as temporary:
            cfg, _ = write_robotwin2_recipe(temporary + "/recipe", cfg, collection, tasks)
            contracts = validate_training_sources(cfg.trajectory_config, "hwm_affine")
            self.assertEqual(list(contracts), ["abc130k"])
            self.assertNotIn("representations", contracts["abc130k"])
            cfg, collection, tasks = abc130k_recipe(base, TASKS, episodes=8)
            self.assertEqual(tasks["max_episodes"], 8)

    def test_three_actions_keep_full_image_text_and_leave_abc_unchanged(self):
        originals = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in (BASE, TASKS, COLLECTION)}
        base = TrainConfig.from_yaml(BASE)
        previous = base.to_dict()
        with tempfile.TemporaryDirectory() as temporary:
            for action in ("joint", "eef7", "eef8"):
                for state in (None, "joint"):
                    with self.subTest(action=action, state=state):
                        cfg, collection, tasks = robotwin2_recipe(
                            base, COLLECTION, TASKS, action=action, state=state, stage="posttrain")
                        cfg, path = write_robotwin2_recipe(
                            Path(temporary) / f"{action}-{state}", cfg, collection, tasks)
                        self.assertEqual(TrainConfig.from_yaml(path).to_dict(), cfg.to_dict())
                        self.assertEqual(cfg.train_datasets, base.train_datasets)
                        self.assertEqual(cfg.train_dataset_samples, [0] * 10)
                        self.assertTrue(cfg.mixed_streaming_image_text)
                        self.assertEqual(cfg.vla_tasks, base.vla_tasks)
                        self.assertIsNone(cfg.trajectory_task_cache_dir)
                        self.assertEqual(cfg.trajectory_image_read_mode, "parallel")
                        self.assertEqual(cfg.action_dim, 16)
                        self.assertEqual(cfg.state_dim, 16 if state else 0)
                        self.assertNotIn("max_episodes_per_source", tasks)
                        contracts = validate_training_sources(cfg.trajectory_config, "hwm_affine")
                        self.assertEqual(set(contracts), set(POSTTRAIN_SOURCES))
                        for contract in contracts.values():
                            self.assertEqual(contract["representations"]["action"], action)
                            self.assertEqual(contract["state_normalization"] is not None, state is not None)
                            self.assertLessEqual(len(contract["fields"]), 16)
            self.assertEqual(base.to_dict(), previous)
        self.assertEqual(originals, {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in originals})

    def test_stage_selection_limits_and_catalog_overrides(self):
        base = TrainConfig.from_yaml(BASE)
        cfg, collection, tasks = robotwin2_recipe(
            base, COLLECTION, TASKS, action="eef8", episodes_per_source=4)
        ready = yaml.safe_load(COLLECTION.read_text())["sources"]
        self.assertEqual(collection["sources"], [name for name in PRETRAIN_SOURCES if name in ready])
        self.assertFalse(set(collection["sources"]) & set(POSTTRAIN_SOURCES))
        self.assertEqual(tasks["max_episodes_per_source"], 4)
        self.assertLess(collection["sources"].index("horizon_beijing"),
                        collection["sources"].index("horizon_grasp_anything"))
        self.assertLess(collection["sources"].index("horizon_beijing_piper_x"),
                        collection["sources"].index("horizon_grasp_anything"))
        with self.assertRaisesRegex(ValueError, "canonical Beijing"):
            robotwin2_recipe(base, COLLECTION, TASKS, action="eef8", sources=["horizon_grasp_anything"])
        _, ordered, _ = robotwin2_recipe(
            base, COLLECTION, TASKS, action="eef8",
            sources=["horizon_grasp_anything", "horizon_beijing_piper_x", "horizon_beijing"])
        self.assertEqual(ordered["sources"],
                         ["horizon_beijing", "horizon_beijing_piper_x", "horizon_grasp_anything"])
        with tempfile.TemporaryDirectory() as temporary:
            cfg, _ = write_robotwin2_recipe(temporary + "/recipe", cfg, collection, tasks)
            config, sources, _ = collection_sources(Path(cfg.trajectory_config).parent / "episodes.yaml")
            self.assertTrue(all(source["catalog"].startswith("/horizon-bucket/") for source in sources))
            broken = {**config, "overrides": {
                **config["overrides"], "table30v2_aloha": {
                    **config["overrides"]["table30v2_aloha"], "catalog": "relative.sqlite"}}}
            path = Path(temporary) / "bad.yaml"
            path.write_text(yaml.safe_dump(broken))
            with self.assertRaisesRegex(ValueError, "absolute path"):
                collection_sources(path)
        for options in ({"stage": "bad"}, {"sources": ["robotwin2_0", "robotwin2_0"]},
                        {"stage": "pretrain", "sources": ["robotwin2_0"]},
                        {"episodes_per_source": 0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                robotwin2_recipe(base, COLLECTION, TASKS, action="joint", **options)
        with tempfile.TemporaryDirectory() as temporary:
            missing = yaml.safe_load(COLLECTION.read_text())
            missing["sources"] = [name for name in missing["sources"] if name != "horizon_pnp"]
            missing_path = Path(temporary) / "missing.yaml"
            missing_path.write_text(yaml.safe_dump(missing))
            with self.assertRaisesRegex(ValueError, "absent"):
                robotwin2_recipe(base, missing_path, TASKS, action="joint", sources=["horizon_pnp"])
        with self.assertRaisesRegex(ValueError, "input storage"):
            write_robotwin2_recipe("/horizon-bucket/unsafe", cfg, collection, tasks)
