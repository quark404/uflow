"""Validate the full-data cluster gate and timing budget without GPUs or submission."""

import copy
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from juice.train.config import TrainConfig
from training_submit.mixed_h20 import ABC_TASKS, EMBODIED_VQA_SOURCES, VQA_SOURCES, check_pilot, cluster_rank, estimate_plan, validate_recipe, write_json


ROOT = Path(__file__).resolve().parents[1]


class MixedClusterTests(unittest.TestCase):
    def test_allocation_and_no_local_launch(self):
        environment = {"JUICE_CLUSTER_IO_CONFIRMED": "1", "WORKING_PATH": "/cluster/code",
                       "WORLD_SIZE": "32", "LOCAL_WORLD_SIZE": "8", "RANK": "25", "LOCAL_RANK": "1"}
        self.assertEqual(cluster_rank(environment), 25)
        for key, value in (("WORLD_SIZE", "8"), ("LOCAL_WORLD_SIZE", "4"), ("RANK", "32"),
                           ("LOCAL_RANK", "2"), ("JUICE_CLUSTER_IO_CONFIRMED", "0"), ("WORKING_PATH", "")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                cluster_rank({**environment, key: value})
        with self.assertRaises(ValueError):
            cluster_rank({})

    def test_full_recipe_only(self):
        cfg = TrainConfig.from_yaml(ROOT / "configs/vla/mixed_vqa_abc130k_h20_32gpu.yaml")
        source = validate_recipe(cfg)
        self.assertEqual(source["annotations"]["language"], "en")
        for overrides in ({"train_dataset_samples": [1024] * len(cfg.train_datasets)}, {"micro_batch_size": 2, "grad_accum_steps": 8},
                          {"compile_model": True}, {"ddp_bf16_compress": True}, {"save_keep": 2},
                          {"init_from": "old_checkpoint.pt"}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                validate_recipe(replace(cfg, **overrides))

    def test_full_embodied_local_and_legacy_recipes(self):
        cfg = TrainConfig.from_yaml(ROOT / "configs/vla/mixed_vqa_abc130k_h20_32gpu.yaml")
        self.assertEqual(tuple(cfg.train_datasets), EMBODIED_VQA_SOURCES)
        validate_recipe(replace(cfg, batch_size=64), world_size=4)
        validate_recipe(replace(cfg, train_datasets=list(VQA_SOURCES), train_dataset_samples=[0] * 4,
                                vqa_source_weights=[1.] * 4))
        with self.assertRaises(ValueError):
            validate_recipe(cfg, world_size=4)
        with self.assertRaises(ValueError):
            validate_recipe(replace(cfg, train_datasets=[*VQA_SOURCES, "bucket_robovqa_train"]))
        with self.assertRaises(ValueError):
            validate_recipe(replace(cfg, vqa_source_weights=[1., 1., 1., 1., 4.]))

    def test_embodied_source_must_be_exercised(self):
        records, result = self.pilot_records()
        with self.assertRaisesRegex(RuntimeError, "robo2vlm"):
            check_pilot(records, result, 100, EMBODIED_VQA_SOURCES)
        records[0]["rows_source_bucket_robo2vlm_train"] = 1.
        self.assertEqual(check_pilot(records, result, 100, EMBODIED_VQA_SOURCES)["status"], "PASS")

    def pilot_records(self):
        records = []
        for step in range(1, 101):
            record = {"step": step, "domain_vqa": .5, "domain_trajectory": .5, "loss": 2.,
                      "loss_vqa": 1., "loss_trajectory": 3., "weighted_loss_V": .5,
                      "weighted_loss_L": .25, "weighted_loss_A": 1.25, "sec_per_step": 3.,
                      "elapsed_seconds": 600 + 3 * step, "peak_allocated_gib": 88.1}
            for name in (*ABC_TASKS, "vqa_answer", *(f"source_{source}" for source in VQA_SOURCES)):
                record[f"rows_{name}"] = 1.
            records.append(record)
        return records, {"reason": "num_steps", "step": 100, "elapsed_seconds": 1100.}

    def test_pilot_and_budget(self):
        records, result = self.pilot_records()
        pilot = check_pilot(records, result, 100)
        self.assertEqual(pilot["initialization_seconds"], 600)
        self.assertEqual(pilot["checkpoint_seconds"], 200)
        plan = estimate_plan(pilot, 1200)
        self.assertEqual(plan["max_runtime_seconds"], 85200)
        self.assertEqual(plan["ckpt_every"], 1200)
        self.assertEqual(plan["checkpoint_reserve_seconds"], 600)
        self.assertGreater(plan["num_steps"], 24000)
        self.assertLess(plan["num_steps"], 26000)
        estimated = (plan["num_steps"] - 100) * plan["estimated_seconds_per_step_including_periodic_saves"]
        self.assertLessEqual(estimated + 720 + 600, plan["max_runtime_seconds"])

    def test_failed_gate_never_produces_plan(self):
        records, result = self.pilot_records()
        for key, value in (("sec_per_step", 4.), ("loss", float("nan")), ("loss_vqa", 2.), ("domain_vqa", .25)):
            broken = copy.deepcopy(records)
            broken[-1][key] = value
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                check_pilot(broken, result, 100)
        with self.assertRaises(RuntimeError):
            check_pilot(records[:-1], result, 100)
        with self.assertRaises(RuntimeError):
            check_pilot(records, {**result, "reason": "time_budget"}, 100)
        for record in records:
            record["rows_joint_lva"] = 0.
        with self.assertRaisesRegex(RuntimeError, "joint_lva"):
            check_pilot(records, result, 100)

    def test_budget_exhaustion_and_invalid_timings(self):
        records, result = self.pilot_records()
        pilot = check_pilot(records, result, 100)
        with self.assertRaises(RuntimeError):
            estimate_plan(pilot, 86000)
        for key, value in (("seconds_per_step", float("nan")), ("seconds_per_step", 4.),
                           ("initialization_seconds", -1.)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                estimate_plan({**pilot, key: value}, 1000)

    def test_submission_template_is_safe_and_full(self):
        config = json.loads((ROOT / "training_submit/submit_cfg_mixed_h20_32gpu.json").read_text())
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
        self.assertIn("mixed_h20.py", config["python_executable"])
        self.assertIn("data/trajectory_tasks", config["to_upload"])
        self.assertIn("data/trajectory_datasets", config["to_upload"])

    def test_atomic_runtime_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "result.json"
            write_json(path, {"steps": 100})
            self.assertEqual(json.loads(path.read_text()), {"steps": 100})
            self.assertFalse(path.with_suffix(".tmp").exists())


if __name__ == "__main__":
    unittest.main()
