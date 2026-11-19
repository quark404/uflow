"""Clean2500 image-loss ablation contracts. Last modified: 2026-11-19."""

import importlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch


runner = importlib.import_module("deployment.H20.scripts.clean2500_lambda.run")
recipes = importlib.import_module("juice.training.recipes.robotwin2")


class Clean2500AblationTests(unittest.TestCase):
    def test_uses_joint_checked_clean2500_index(self):
        self.assertEqual(
            runner.INDEX,
            runner.BUCKET / "juice_artifacts/trajectory_task_cache/joint_checked_20261119T1748"
            / "posttrain/robotwin2_clean_2500/indexes/robotwin2_clean_2500/tasks.sqlite",
        )

    def test_four_recipes_preserve_cluster_training_contract(self):
        stats = {"version": 1, "source": "robotwin2_clean_2500", "validation_episodes": []}
        with tempfile.TemporaryDirectory() as temporary, \
                patch.object(recipes, "load_xyz_statistics", return_value=stats), \
                patch.object(recipes, "write_robotwin2_recipe") as write:
            output = Path(temporary)
            runner.prepare(output, output / "index")
            self.assertEqual(write.call_count, 4)
            for call, (label, weight) in zip(write.call_args_list, runner.LAMBDAS.items()):
                directory, cfg, collection, tasks = call.args
                self.assertEqual(directory, output / f"lambda_{label}/recipe")
                self.assertEqual((cfg.lambda_img, cfg.lambda_txt, cfg.lambda_action), (weight, .25, 1.))
                self.assertEqual(cfg.vla_tasks, runner.WEIGHTS)
                self.assertEqual((cfg.micro_batch_size, cfg.grad_accum_steps, cfg.batch_size), (64, 2, 256))
                self.assertEqual((cfg.num_workers, cfg.prefetch), (16, 32))
                self.assertEqual((cfg.num_steps, cfg.warmup_steps, cfg.lr_schedule), (15000, 1000, "cosine"))
                self.assertEqual((cfg.learning_rate, cfg.min_learning_rate), (1e-4, 1e-6))
                self.assertEqual((cfg.log_every, cfg.validation_every, cfg.ckpt_every), (20, 1000, 5000))
                self.assertEqual(cfg.validation_trajectory_episodes, 100)
                self.assertTrue(cfg.tensorboard and cfg.save_checkpoints and cfg.compile_model)
                self.assertTrue(cfg.mixed_compact_features and cfg.mixed_worker_prepare)
                self.assertEqual((cfg.trajectory_image_read_mode, cfg.mmrit_sdpa_backend), ("parallel", "cudnn"))
                self.assertEqual(collection["sources"], ["robotwin2_clean_2500"])
                self.assertEqual(collection["representations"]["action"], "eef8")
                self.assertEqual(collection["representations"]["state"], "eef8")
                self.assertEqual([task["name"] for task in tasks["tasks"]], list(runner.WEIGHTS))

    def test_lane_runs_in_order_and_stops_after_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            operation = root / "operation"
            operation.mkdir()
            with patch.object(runner, "SCRATCH_BASE", root / "scratch"), \
                    patch.object(runner, "gpu_check"), patch.object(runner.subprocess, "run") as run:
                runner.lane("45", root, operation)
                configs = [call.args[0][call.args[0].index("--config") + 1] for call in run.call_args_list]
                self.assertEqual(configs, [str(root / "lambda_08/recipe/train.yaml"),
                                           str(root / "lambda_05/recipe/train.yaml")])
                self.assertEqual(json.loads((root / "lane_45.json").read_text())["state"], "completed")
            with patch.object(runner, "SCRATCH_BASE", root / "scratch"), \
                    patch.object(runner, "gpu_check"), \
                    patch.object(runner.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "train")) as run:
                with self.assertRaises(subprocess.CalledProcessError):
                    runner.lane("67", root, operation)
                self.assertEqual(run.call_count, 1)
                state = json.loads((root / "lane_67.json").read_text())
                self.assertEqual((state["run"], state["state"]), ("lambda_03", "failed"))


if __name__ == "__main__":
    unittest.main()
