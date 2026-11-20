"""Robot recipes preserve base training settings. Last modified: 2026-11-19."""

import hashlib
import importlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from juice.dataloader.trajectory.collection import collection_sources
from juice.training.config import TrainConfig
from juice.training.recipes.robotwin2 import (
    POSTTRAIN_SOURCES, PRETRAIN_SOURCES, abc130k_recipe, robotwin2_recipe, write_robotwin2_recipe,
)
from juice.dataloader.trajectory.loader import validate_training_sources


BASE = Path("deployment/5090/configs/v0_local_4gpu_smoke.yaml")
COLLECTION = Path("data/trajectory/sources/robotwin.yaml")
TASKS = Path("deployment/5090/configs/trajectory_tasks/abc130k_va_full.yaml")


class Robotwin2RecipeTests(unittest.TestCase):
    def test_pretrain_excludes_problematic_agilex_source(self):
        self.assertNotIn("agilex", PRETRAIN_SOURCES)
        self.assertIn("horizon_agilex_piper", PRETRAIN_SOURCES)
        base = TrainConfig.from_yaml(BASE)
        with self.assertRaisesRegex(ValueError, "selected stage"):
            robotwin2_recipe(base, COLLECTION, TASKS, action="joint", sources=["agilex"])

    def test_5090_mixed_entry_keeps_image_text_with_weighted_trajectory_tasks(self):
        launcher = importlib.import_module("deployment.5090.submit.launcher")
        with tempfile.TemporaryDirectory() as temporary:
            arguments = ["train_robotwin2", "--stage", "posttrain", "--action", "joint",
                         "--sources", "robotwin2_0", "--run-name", "weighted",
                         "--output-root", temporary, "--prepare-only",
                         "--tasks", "action_policy", "world_model_no_language",
                         "--task-weights", "action_policy=3", "world_model_no_language=1"]
            with patch("sys.argv", arguments), patch("sys.stdout", io.StringIO()):
                launcher.robotwin_main()
            cfg = TrainConfig.from_yaml(Path(temporary) / "weighted/recipe/train.yaml")
            self.assertEqual(cfg.vla_tasks["action_policy"], 3)
            self.assertEqual(cfg.vla_tasks["world_model_no_language"], 1)
            for name in ("vqa_answer", "caption_joint", "caption_t2i", "caption_i2t"):
                self.assertEqual(cfg.vla_tasks[name], 1)
            self.assertEqual(cfg.train_datasets, TrainConfig.from_yaml(BASE).train_datasets)

    def test_5090_trajectory_only_entry_excludes_image_text(self):
        launcher = importlib.import_module("deployment.5090.submit.launcher")
        with tempfile.TemporaryDirectory() as temporary:
            arguments = ["launcher", "--stage", "posttrain", "--action", "joint",
                         "--sources", "robotwin2_0", "--run-name", "trajectory",
                         "--output-root", temporary, "--prepare-only", "--trajectory-only"]
            with patch("sys.argv", arguments), patch("sys.stdout", io.StringIO()):
                launcher.robotwin_main()
            cfg = TrainConfig.from_yaml(Path(temporary) / "trajectory/recipe/train.yaml")
            self.assertTrue(cfg.trajectory_only_training)
            self.assertEqual(cfg.train_datasets, [])
            self.assertEqual(cfg.mixed_domain_cycle, ["trajectory"])

    def test_h20_task_weights_and_monitoring_are_saved_in_run_recipe(self):
        launcher = importlib.import_module("deployment.H20.submit.launcher")
        with tempfile.TemporaryDirectory() as temporary:
            arguments = ["train_robotwin2", "--stage", "posttrain", "--action", "joint",
                         "--state", "none", "--sources", "robotwin2_0", "--gpus", "2",
                         "--run-name", "weighted", "--output-root", temporary, "--prepare-only",
                         "--tasks", "action_policy", "world_model_no_language",
                         "--task-weights", "action_policy=3", "world_model_no_language=1"]
            with patch("sys.argv", arguments), patch("sys.stdout", io.StringIO()):
                launcher.main()
            cfg = TrainConfig.from_yaml(Path(temporary) / "weighted/recipe/train.yaml")
            self.assertEqual(cfg.vla_tasks, {"action_policy": 3, "world_model_no_language": 1})
            self.assertTrue(cfg.tensorboard)
            self.assertEqual(cfg.validation_every, 1000)
            self.assertEqual(cfg.validation_trajectory_episodes, 100)

    def test_zero_task_weight_keeps_index_rules_and_mixed_vqa(self):
        from juice.training.recipes.robotwin2 import select_trajectory_tasks

        base = TrainConfig.from_yaml(BASE)
        tasks = yaml.safe_load(TASKS.read_text())
        original = json.dumps(tasks, sort_keys=True)
        cfg, selected = select_trajectory_tasks(
            base, tasks, ["action_policy", "world_model_no_language"],
            {"action_policy": 3, "world_model_no_language": 0})
        self.assertEqual([task["name"] for task in selected["tasks"]],
                         ["action_policy", "world_model_no_language"])
        self.assertEqual(cfg.vla_tasks["action_policy"], 3)
        self.assertEqual(cfg.vla_tasks["world_model_no_language"], 0)
        self.assertEqual(cfg.vla_tasks["vqa_answer"], base.vla_tasks["vqa_answer"])
        self.assertEqual(json.dumps(tasks, sort_keys=True), original)

    def test_h20_training_entry_rejects_disabled_monitoring(self):
        launcher = importlib.import_module("deployment.H20.submit.launcher")
        for override in ("tensorboard=false", "validation_every=0"):
            with self.subTest(override=override), tempfile.TemporaryDirectory() as temporary:
                arguments = ["train_robotwin2", "--stage", "posttrain", "--action", "joint",
                             "--state", "none", "--sources", "robotwin2_0", "--run-name", "invalid",
                             "--output-root", temporary, "--prepare-only", "--set", override]
                with patch("sys.argv", arguments), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                    launcher.main()

    def test_invalid_task_weights_are_rejected(self):
        from juice.training.recipes.robotwin2 import select_trajectory_tasks

        base = TrainConfig.from_yaml(BASE)
        tasks = yaml.safe_load(TASKS.read_text())
        for selected, weights in (
                (["action_policy"], {"action_policy": -1}),
                (["action_policy"], {"action_policy": float("nan")}),
                (["action_policy"], {"action_policy": float("inf")}),
                (["action_policy"], {"action_policy": True}),
                (["action_policy"], {"action_policy": 0}),
                (["action_policy"], {"joint_va": 1}),
                (["unknown"], {}),
                (["action_policy", "action_policy"], {})):
            with self.subTest(selected=selected, weights=weights), self.assertRaises(ValueError):
                select_trajectory_tasks(base, tasks, selected, weights)

    def test_preparation_extends_only_pinned_plan_without_changing_old_inventory(self):
        from scripts.data.trajectory.prepare_robotwin2 import extend_inventory

        specification = """TRAINING_DATASETS = [
    dict(dataset_name="horizon_pnp", dataset_type="agilex", setting_type="piper",
         data_paths=lambda: _glob_sorted(f"{DATA_BASE}/packs/*",
                                       exclude_patterns=f"{DATA_BASE}/packs/excluded"),
         instruction_paths=[f"{DATA_BASE}/instructions"]),
    dict(dataset_name="unrelated", dataset_type="agilex", data_paths=[]),
]
"""
        inventory = {"data_base": "/horizon-bucket/example", "sources": {
            "challenge": {"path_patterns": ["original"], "checked_at": "historical"},
            "horizon_beijing": {"path_patterns": ["original_beijing"], "exclude_patterns": ["historical_exclusion"]},
            "horizon_beijing_piper_x": {"path_patterns": ["original_piper_x"]}}}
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
            self.assertEqual(set(result["sources"]), {
                "challenge", "horizon_beijing", "horizon_beijing_piper_x", "horizon_pnp"})
            self.assertEqual(result["sources"]["challenge"], inventory["sources"]["challenge"])
            self.assertEqual(result["sources"]["horizon_beijing"]["exclude_patterns"], [
                "historical_exclusion", "/horizon-bucket/example/horizon_beijing/*piper_x*"])
            self.assertEqual(result["sources"]["horizon_beijing_piper_x"]["path_patterns"], [
                "/horizon-bucket/example/horizon_beijing/*piper_x*"])
            source = result["sources"]["horizon_pnp"]
            self.assertEqual(source["path_patterns"], ["/horizon-bucket/example/packs/*"])
            self.assertEqual(source["exclude_patterns"], ["/horizon-bucket/example/packs/excluded"])
            self.assertEqual(source["instruction_paths"], ["/horizon-bucket/example/instructions"])
            self.assertEqual(json.dumps(inventory, sort_keys=True), original)
            path.write_text(specification + "\n")
            with self.assertRaisesRegex(ValueError, "pinned"):
                extend_inventory(inventory, temporary, contracts)

    def test_preparation_records_empty_pack_policy_without_overwriting_inputs(self):
        from scripts.data.trajectory import prepare_robotwin2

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
        launcher = importlib.import_module("deployment.5090.submit.launcher")
        with tempfile.TemporaryDirectory() as temporary:
            arguments = ["train_robotwin2", "--dataset", "abc130k", "--gpus", "2",
                         "--run-name", "abc_compat", "--output-root", temporary,
                         "--prepare-only", "--set", "tensorboard_dir=/job_tboard"]
            with patch("sys.argv", arguments), patch("sys.stdout", io.StringIO()):
                launcher.robotwin_main()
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
                        self.assertEqual(cfg.train_dataset_samples, [0] * len(base.train_datasets))
                        self.assertTrue(cfg.mixed_streaming_image_text)
                        self.assertEqual(cfg.vla_tasks, base.vla_tasks)
                        self.assertIsNone(cfg.trajectory_task_cache_dir)
                        self.assertEqual(cfg.trajectory_image_read_mode, base.trajectory_image_read_mode)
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
