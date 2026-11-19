"""Validate the continuous cluster recipe without GPUs. Last modified: 2026-11-19."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from juice.dataloader.vqa.catalog import load_catalog
from juice.training.config import TrainConfig
from deployment.H20.submit.mixed_h20 import EMBODIED_VQA_SOURCES, VQA_SOURCES, cluster_rank, continuous_plan, validate_recipe, write_json


ROOT = Path(__file__).resolve().parents[3]


class MixedClusterTests(unittest.TestCase):
    def test_allocation_and_no_local_launch(self):
        environment = {"JUICE_CLUSTER_IO_CONFIRMED": "1", "WORKING_PATH": "/cluster/code",
                       "WORLD_SIZE": "32", "LOCAL_WORLD_SIZE": "8", "RANK": "25", "LOCAL_RANK": "1"}
        self.assertEqual(cluster_rank(environment), 25)
        self.assertEqual(cluster_rank({**environment, "WORLD_SIZE": "24", "RANK": "17"}), 17)
        with self.assertRaises(ValueError):
            cluster_rank({**environment, "WORLD_SIZE": "24"})
        for key, value in (("WORLD_SIZE", "8"), ("LOCAL_WORLD_SIZE", "4"), ("RANK", "32"),
                           ("LOCAL_RANK", "2"), ("JUICE_CLUSTER_IO_CONFIRMED", "0"), ("WORKING_PATH", "")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                cluster_rank({**environment, key: value})
        with self.assertRaises(ValueError):
            cluster_rank({})

    def test_full_recipe_only(self):
        cfg = TrainConfig.from_yaml(ROOT / "deployment/H20/configs/mixed_vqa_abc130k_h20_32gpu.yaml")
        source = validate_recipe(cfg)
        self.assertEqual(source["annotations"]["language"], "en")
        for overrides in ({"train_dataset_samples": [1024] * len(cfg.train_datasets)}, {"micro_batch_size": 2, "grad_accum_steps": 8},
                          {"compile_model": True}, {"ddp_bf16_compress": True}, {"save_keep": 2},
                          {"init_from": "old_checkpoint.pt"}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                validate_recipe(replace(cfg, **overrides))

    def test_full_embodied_local_and_legacy_recipes(self):
        cfg = TrainConfig.from_yaml(ROOT / "deployment/H20/configs/mixed_vqa_abc130k_h20_32gpu.yaml")
        self.assertEqual(tuple(cfg.train_datasets), EMBODIED_VQA_SOURCES)
        validate_recipe(replace(cfg, batch_size=64), world_size=4)
        validate_recipe(replace(cfg, batch_size=384), world_size=24)
        with self.assertRaises(ValueError):
            validate_recipe(cfg, world_size=24)
        validate_recipe(replace(cfg, train_datasets=list(VQA_SOURCES), train_dataset_samples=[0] * 4,
                                vqa_source_weights=[1.] * 4))
        with self.assertRaises(ValueError):
            validate_recipe(cfg, world_size=4)
        with self.assertRaises(ValueError):
            validate_recipe(replace(cfg, train_datasets=[*VQA_SOURCES, "bucket_robovqa_train"]))
        with self.assertRaises(ValueError):
            validate_recipe(replace(cfg, vqa_source_weights=[1., 1., 1., 1., 4.]))

    def test_continuous_training_budget(self):
        plan = continuous_plan(21900, 0.)
        self.assertEqual(plan["num_steps"], 21900)
        self.assertEqual(plan["max_runtime_seconds"], 86400)
        self.assertEqual(plan["ckpt_every"], 900)
        self.assertEqual(plan["checkpoint_reserve_seconds"], 600)
        self.assertEqual(plan["execution_mode"], "continuous_from_scratch")
        self.assertEqual(plan["data_policy"], "prepare_once_no_persisted_index")
        self.assertNotIn("resume", plan)
        self.assertEqual(continuous_plan(21900, 1200)["max_runtime_seconds"], 85200)

    def test_budget_exhaustion_and_invalid_timings(self):
        with self.assertRaises(RuntimeError):
            continuous_plan(21900, 86000)
        for steps in (True, 100, -1, 21900.5):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                continuous_plan(steps, 0.)
        for elapsed, budget in ((-1., 86400), (float("nan"), 86400), (0., float("inf"))):
            with self.subTest(elapsed=elapsed, budget=budget), self.assertRaises(ValueError):
                continuous_plan(21900, elapsed, budget)

    def test_submission_template_is_safe_and_full(self):
        config = json.loads((ROOT / "deployment/H20/configs/submit_cfg_mixed_h20_32gpu.json").read_text())
        self.assertFalse(config["execute"])
        self.assertEqual(config["num_workers"], 4)
        self.assertEqual(config["gpu_per_worker"], 8)
        self.assertEqual(config["queue_name"], "project-h20-horizon-labs-acloud")
        self.assertEqual(config["project_id"], "horizon-labs")
        self.assertIsNone(config["output_bucket"])
        self.assertNotIn("job_password", config)
        self.assertEqual(config["max_retries"], 0)
        self.assertEqual(config["wall_time"], 1500)
        self.assertEqual(config["env"]["JUICE_CLUSTER_IO_CONFIRMED"], "0")
        self.assertEqual(config["env"]["TENSORBOARD_DIR"], "/job_tboard")
        self.assertIn("mixed_h20.py", config["python_executable"])
        self.assertIn("data", config["to_upload"])
        self.assertIn("scripts", config["to_upload"])
        self.assertNotIn("configs", config["to_upload"])
        for path in config["to_upload"]:
            self.assertTrue((ROOT / path).exists(), path)
        self.assertNotIn("/jfs-public", "\n".join(config["cmd"]))
        recipe = TrainConfig.from_yaml(ROOT / "deployment/H20/configs/mixed_vqa_abc130k_h20_32gpu.yaml")
        self.assertEqual(recipe.output_dir, "/job_data/uflow")
        self.assertTrue(recipe.tensorboard)
        source = validate_recipe(recipe)
        for path in (source["catalog"], *source["splits"].values(), source["annotations"]["root"]):
            self.assertTrue(Path(path).is_relative_to("/horizon-bucket"))
        self.assertEqual(source["annotations"]["language"], "en")
        catalog = load_catalog(ROOT / recipe.dataset_info_path)
        for name in recipe.train_datasets:
            self.assertTrue(Path(catalog[name]["root"]).is_relative_to("/horizon-bucket"))

    def test_atomic_runtime_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "result.json"
            write_json(path, {"steps": 100})
            self.assertEqual(json.loads(path.read_text()), {"steps": 100})
            self.assertFalse(path.with_suffix(".tmp").exists())

    def test_24_gpu_template_only_changes_allocation_and_names(self):
        original = json.loads((ROOT / "deployment/H20/configs/submit_cfg_mixed_h20_32gpu.json").read_text())
        current = json.loads((ROOT / "deployment/H20/configs/submit_cfg_mixed_h20_24gpu.json").read_text())
        self.assertEqual((current["num_workers"], current["gpu_per_worker"]), (3, 8))
        for key in original.keys() | current.keys():
            if key not in ("num_workers", "job_name", "workspace_folder", "python_executable"):
                self.assertEqual(current[key], original[key], key)


if __name__ == "__main__":
    unittest.main()
