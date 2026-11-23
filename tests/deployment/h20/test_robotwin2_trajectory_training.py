"""H20 trajectory and mixed recipe tests. Last modified: 2026-11-23."""

import importlib
import io
import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from juice.training.config import TrainConfig
from juice.dataloader.mixed import make_mixed_loader, mixed_window_normalizations
from juice.training.recipes.robotwin2 import POSTTRAIN_SOURCES, PRETRAIN_SOURCES, robotwin2_trajectory_recipe
from juice.training.engine import train
from juice.training.objectives.vla import vla_target_counts
from tests.helpers import trajectories as trajectory_fixtures
from tests.helpers.mixed_training import MixedDataTestCase, cpu_training
from tests.training.test_mixed_loss import LossPartitionFixture


class RobotwinTrajectoryRecipeTests(unittest.TestCase):
    def test_base_trajectory_config_resolves_after_move(self):
        import yaml

        base = TrainConfig.from_yaml("deployment/H20/configs/local_1b_bucket.yaml")
        task_path = Path(base.trajectory_config)
        task_settings = yaml.safe_load(task_path.read_text())
        self.assertTrue((task_path.parent / task_settings["episode_config"]).resolve().is_file())

    def test_h20_mixed_recipe_keeps_all_image_text_sources(self):
        launcher = importlib.import_module("deployment.H20.submit.launcher")
        with tempfile.TemporaryDirectory() as temporary:
            argv = ["train_robotwin2", "--stage", "posttrain", "--action", "joint", "--state", "none",
                    "--sources", "robotwin2_0", "--mixed-vqa", "--gpus", "1",
                    "--run-name", "mixed", "--output-root", temporary, "--prepare-only",
                    "--set", "micro_batch_size=8", "grad_accum_steps=2"]
            with patch("sys.argv", argv), patch("sys.stdout", io.StringIO()):
                launcher.main()
            cfg = TrainConfig.from_yaml(Path(temporary) / "mixed/recipe/train.yaml")
            full = TrainConfig.from_yaml("deployment/5090/configs/v0_local_4gpu_smoke.yaml")
            self.assertFalse(cfg.trajectory_only_training)
            self.assertEqual(cfg.train_datasets, full.train_datasets)
            self.assertEqual(len(cfg.train_datasets), 20)
            self.assertEqual(cfg.image_text_dedup_index, full.image_text_dedup_index)
            self.assertEqual(cfg.mixed_domain_cycle, ["vqa", "trajectory"])
            self.assertEqual((cfg.micro_batch_size, cfg.grad_accum_steps, cfg.batch_size), (8, 2, 16))
            self.assertTrue(cfg.tensorboard)
            self.assertGreater(cfg.validation_vqa_samples, 0)
            self.assertGreater(cfg.validation_trajectory_episodes, 0)

    def test_h20_mixed_pretrain_eef8_requires_statistics(self):
        launcher = importlib.import_module("deployment.H20.submit.launcher")
        argv = ["train_robotwin2", "--stage", "pretrain", "--action", "eef8", "--state", "none",
                "--mixed-vqa", "--run-name", "missing-stats", "--output-root", "/tmp", "--prepare-only"]
        with patch("sys.argv", argv), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            launcher.main()

    def test_h20_mixed_recipe_accepts_merged_catalog(self):
        import yaml

        launcher = importlib.import_module("deployment.H20.submit.launcher")
        with tempfile.TemporaryDirectory() as temporary:
            argv = ["train_robotwin2", "--stage", "pretrain", "--action", "joint", "--state", "none",
                    "--mixed-vqa", "--run-name", "mixed", "--output-root", temporary, "--prepare-only",
                    "--merged-catalog", "/bucket/merged.sqlite"]
            with patch("sys.argv", argv), patch("sys.stdout", io.StringIO()):
                launcher.main()
            collection = yaml.safe_load((Path(temporary) / "mixed/recipe/episodes.yaml").read_text())
            self.assertEqual(collection["merged_catalog"], "/bucket/merged.sqlite")

    def test_single_gpu_micro64_keeps_original_two_gpu_micro32_global_batch(self):
        launcher = importlib.import_module("deployment.H20.submit.launcher")
        with tempfile.TemporaryDirectory() as temporary:
            arguments = ["train_robotwin2", "--stage", "posttrain", "--action", "eef8",
                         "--state", "same", "--sources", "robotwin2_0", "--tasks", "action_policy",
                         "--gpus", "1", "--run-name", "micro64", "--output-root", temporary,
                         "--prepare-only", "--set", "micro_batch_size=64", "grad_accum_steps=2"]
            with patch("sys.argv", arguments), patch("sys.stdout", io.StringIO()):
                launcher.main()
            cfg = TrainConfig.from_yaml(Path(temporary) / "micro64/recipe/train.yaml")
            self.assertEqual((cfg.micro_batch_size, cfg.grad_accum_steps, cfg.batch_size), (64, 2, 128))
            self.assertEqual(cfg.state_dim, cfg.action_dim)
            cfg.validate_training_monitoring()

    def test_six_recipes_exclude_image_text(self):
        base = TrainConfig.from_yaml("deployment/H20/configs/local_1b_bucket.yaml")
        for stage, names in (("pretrain", PRETRAIN_SOURCES), ("posttrain", POSTTRAIN_SOURCES)):
            for action in ("joint", "eef7", "eef8"):
                with self.subTest(stage=stage, action=action):
                    cfg, collection, tasks = robotwin2_trajectory_recipe(
                        base, "data/trajectory/sources/robotwin.yaml",
                        "deployment/H20/configs/trajectory_tasks/abc130k_va_full.yaml",
                        stage=stage, action=action)
                    self.assertEqual(collection["sources"], list(names))
                    self.assertEqual(collection["representations"]["action"], action)
                    self.assertEqual(collection["representations"]["state"], "joint")
                    self.assertTrue(cfg.trajectory_only_training)
                    self.assertEqual(cfg.mixed_domain_cycle, ["trajectory"])
                    self.assertEqual(cfg.train_datasets, [])
                    self.assertEqual(set(cfg.vla_tasks), {task["name"] for task in tasks["tasks"]})
                    self.assertEqual(cfg.action_dim, 16)
                    self.assertEqual(cfg.eef8_diagnostics, "action" if action == "eef8" else "off")

    def test_h20_launcher_writes_each_recipe(self):
        launcher = importlib.import_module("deployment.H20.submit.launcher")
        with tempfile.TemporaryDirectory() as temporary:
            for stage in ("pretrain", "posttrain"):
                for action in ("joint", "eef7", "eef8"):
                    name = f"{stage}-{action}"
                    argv = ["train_robotwin2", "--stage", stage, "--action", action,
                            "--run-name", name, "--output-root", temporary, "--prepare-only",
                            "--set", "grad_accum_steps=1"]
                    with patch("sys.argv", argv), patch("sys.stdout", io.StringIO()):
                        launcher.main()
                    cfg = TrainConfig.from_yaml(Path(temporary) / name / "recipe/train.yaml")
                    import yaml
                    collection = yaml.safe_load((Path(temporary) / name / "recipe/episodes.yaml").read_text())
                    self.assertTrue(cfg.trajectory_only_training)
                    self.assertEqual(cfg.train_datasets, [])
                    self.assertEqual(cfg.grad_accum_steps, 1)
                    self.assertEqual(collection["representations"]["state"], action)
                    self.assertEqual(cfg.state_dim, 16)
                    self.assertEqual(cfg.eef8_diagnostics, "action_state" if action == "eef8" else "off")

    def test_h20_launcher_rejects_mismatched_state(self):
        launcher = importlib.import_module("deployment.H20.submit.launcher")
        argv = ["train_robotwin2", "--stage", "posttrain", "--action", "eef8", "--state", "joint",
                "--run-name", "mismatch", "--output-root", "/tmp", "--prepare-only"]
        with patch("sys.argv", argv), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            launcher.main()

    def test_h20_launcher_default_training_budget(self):
        launcher = importlib.import_module("deployment.H20.submit.launcher")
        with tempfile.TemporaryDirectory() as temporary:
            argv = ["train_robotwin2", "--stage", "posttrain", "--action", "joint", "--state", "none",
                    "--run-name", "default", "--output-root", temporary, "--prepare-only"]
            with patch("sys.argv", argv), patch("sys.stdout", io.StringIO()):
                launcher.main()
            cfg = TrainConfig.from_yaml(Path(temporary) / "default/recipe/train.yaml")
            self.assertEqual((cfg.micro_batch_size, cfg.grad_accum_steps, cfg.batch_size), (64, 2, 256))
            self.assertEqual((cfg.num_workers, cfg.prefetch, cfg.num_steps, cfg.warmup_steps), (16, 16, 15000, 1000))
            self.assertEqual((cfg.lr_schedule, cfg.learning_rate, cfg.min_learning_rate), ("cosine", 1e-4, 1e-6))
            self.assertTrue(cfg.compile_model)

    def test_h20_launcher_selects_source_and_policy(self):
        launcher = importlib.import_module("deployment.H20.submit.launcher")
        with tempfile.TemporaryDirectory() as temporary:
            argv = ["train_robotwin2", "--stage", "posttrain", "--action", "eef7", "--state", "none",
                    "--sources", "robotwin2_0", "--tasks", "action_policy",
                    "--run-name", "policy", "--output-root", temporary, "--prepare-only"]
            with patch("sys.argv", argv), patch("sys.stdout", io.StringIO()):
                launcher.main()
            recipe = Path(temporary) / "policy/recipe"
            cfg = TrainConfig.from_yaml(recipe / "train.yaml")
            import yaml
            collection = yaml.safe_load((recipe / "episodes.yaml").read_text())
            tasks = yaml.safe_load((recipe / "tasks.yaml").read_text())
            self.assertEqual(collection["sources"], ["robotwin2_0"])
            self.assertIsNone(collection["representations"]["state"])
            self.assertEqual(cfg.state_dim, 0)
            self.assertEqual(cfg.vla_tasks, {"action_policy": 1.0})
            self.assertEqual([task["name"] for task in tasks["tasks"]], ["action_policy"])
            self.assertEqual(tasks["tasks"][0]["horizon"], 16)


class TrajectoryOnlyTrainingTests(MixedDataTestCase):
    def setUp(self):
        super().setUp()
        additional = self.root / "trajectory/train/task/chunk_001"
        trajectory_fixtures.write_pack(additional, identity="held-out-episode")
        source = {**self.source, "paths": [*self.source["paths"], str(additional)], "max_episodes": 2}
        source.pop("episode_ids")
        trajectory_fixtures.write_config(self.path, source)
        self.cfg = replace(
            self.cfg, trajectory_only_training=True, train_datasets=[], train_dataset_samples=[],
            vqa_source_weights=[], mixed_domain_cycle=["trajectory"],
            vla_tasks={name: weight for name, weight in self.cfg.vla_tasks.items() if name != "vqa_answer"},
            output_dir=str(self.root / "runs"), num_steps=2, log_every=1, compile_model=False,
            validation_every=1, validation_trajectory_episodes=1, save_checkpoints=False)

    def test_fixed_episode_holdout_and_trajectory_only_training(self):
        loader = make_mixed_loader(self.cfg, 0, 1, self.text_encoder.tokenizer)
        try:
            held = {item["episode_id"] for item in loader.validation.manifest["trajectory"]}
            iterator = iter(loader)
            try:
                for _ in range(10):
                    batch = next(iterator)
                    self.assertEqual(batch["domain"], "trajectory")
                    self.assertFalse(held & {item["episode_id"] for item in batch["items"]})
            finally:
                iterator.close()
            fingerprint = loader.validation.fingerprint
        finally:
            loader.validation.close()
        with cpu_training(self.image_encoder, self.text_encoder):
            train(self.cfg)
        directory = Path(self.cfg.output_dir) / self.cfg.run_name
        manifest = json.loads((directory / "validation_split.json").read_text())
        records = [json.loads(line) for line in (directory / "validation.jsonl").read_text().splitlines()]
        self.assertEqual(manifest["vqa_samples"], 0)
        self.assertEqual(manifest["split_sha256"], fingerprint)
        self.assertEqual([record["step"] for record in records], [1, 2])
        self.assertTrue(all(set(record["domains"]) == {"trajectory"} for record in records))
        self.assertTrue(all(record["split_sha256"] == fingerprint for record in records))

    def test_rejects_mixed_sources_in_trajectory_only_mode(self):
        with self.assertRaises(ValueError):
            replace(self.cfg, train_datasets=["qa"])
        with self.assertRaises(ValueError):
            replace(self.cfg, mixed_domain_cycle=["vqa", "trajectory"])

    def test_accumulation_uses_all_trajectory_target_counts(self):
        fixture = LossPartitionFixture()
        cfg = fixture.cfg
        cfg.trajectory_only_training = True
        cfg.grad_accum_steps = 2
        encoded = fixture.domains["trajectory"][0]
        actual = mixed_window_normalizations([encoded, encoded], ["trajectory", "trajectory"], cfg, "cpu")
        expected = 2 / (2 * vla_target_counts(encoded, cfg)).clamp_min(1)
        for value in actual:
            torch.testing.assert_close(value, expected)

    def test_synthetic_trainer_writes_eef8_diagnostics_at_logging_and_validation_steps(self):
        import yaml

        task_config = yaml.safe_load(self.path.read_text())
        task_config["tasks"] = [task for task in task_config["tasks"] if task["name"] == "action_policy"]
        self.path.write_text(yaml.safe_dump(task_config))
        cfg = replace(self.cfg, action_dim=16, eef8_diagnostics="action",
                      vla_tasks={"action_policy": 1.0}, num_steps=4, log_every=3)
        with patch("juice.training.monitoring.eef8_diagnostics.validate_eef8_diagnostic_sources"), \
                cpu_training(self.image_encoder, self.text_encoder):
            train(cfg)
        directory = Path(cfg.output_dir) / cfg.run_name
        training = [json.loads(line) for line in (directory / "log.jsonl").read_text().splitlines()]
        validation = [json.loads(line) for line in (directory / "validation.jsonl").read_text().splitlines()]
        self.assertEqual([row["step"] for row in training], [1, 3, 4])
        self.assertEqual([row["step"] for row in validation], [1, 2, 3, 4])
        core = {f"eef8_{group}_{metric}" for group in ("xyz", "quat", "gripper")
                for metric in ("flow_mse", "prediction_mae")}
        for row in training:
            self.assertEqual({key for key in row if key.startswith("eef8_")}, core)
        self.assertTrue(all("eef8_gripper_flow_mse" in row["domains"]["trajectory"]
                            for row in validation))


if __name__ == "__main__":
    unittest.main()
