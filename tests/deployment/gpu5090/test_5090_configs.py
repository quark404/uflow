"""CPU-only checks for isolated RTX 5090 mixed-training recipes. Last modified: 2026-11-17."""

from pathlib import Path
import unittest

import yaml

from juice.training.config import TrainConfig
from juice.training.engine import lr_at, training_summary
from juice.training.objectives.vla import TASKS


ROOT = Path(__file__).resolve().parents[3]
ABC_TASKS = {"action_policy", "goal_prediction", "world_model", "joint_va", "world_model_no_language"}
RECIPES = {"mixed_338m_smoke.yaml": 338013088, "mixed_1b_smoke.yaml": 998725536}


class RTX5090ConfigTests(unittest.TestCase):
    def test_active_recipes_preserve_pre_language_contract(self):
        directory = ROOT / "deployment/5090/configs"
        for path in directory.glob("*.yaml"):
            with self.subTest(recipe=path.name):
                config = TrainConfig.from_yaml(path)
                self.assertEqual(config.language_protocol, "pre")
                self.assertEqual((config.qa_answer_window, config.qa_window_tail_weight), (12, .1))
                self.assertEqual((config.token_t_span_prob, config.token_t_indep_prob), (.15, .1))
                self.assertEqual(config.task_mixture, [.556, .222, .222])
                self.assertTrue(config.qa_rows_force_i2t)
                self.assertEqual(config.lambda_txt, .25)
                self.assertEqual(config.micro_batch_size, 8)
                self.assertEqual(config.trajectory_checkpoint_every, 2)
                self.assertEqual((config.num_workers, config.prefetch), (16, 32))

    def test_legacy_cluster_recipes_share_optimization_settings(self):
        directory = ROOT / "deployment/5090/configs"
        baseline = TrainConfig.from_yaml(directory / "mixed_1b_4gpu_20k.yaml")
        for filename in ("mixed_1b_4gpu_20k.yaml", "mixed_1b_48gpu_40k.yaml"):
            with self.subTest(recipe=filename):
                config = TrainConfig.from_yaml(directory / filename)
                self.assertTrue(config.compile_model)
                self.assertTrue(config.mixed_worker_tokenize)
                self.assertTrue(config.mixed_merge_text)
                self.assertEqual((config.num_workers, config.prefetch), (16, 32))
        current = TrainConfig.from_yaml(directory / "mixed_1b_48gpu_40k.yaml").to_dict()
        baseline = baseline.to_dict()
        self.assertEqual({key for key in baseline if baseline[key] != current[key]},
                         {"run_name", "batch_size", "num_steps", "tensorboard_dir",
                          "ckpt_every", "ckpt_milestones", "save_keep", "validation_every", "validation_seed"})

    def test_formal_recipes_match_pretraining_learning_rate_schedule(self):
        for filename in ("mixed_1b_4gpu_20k.yaml", "mixed_1b_48gpu_40k.yaml"):
            with self.subTest(recipe=filename):
                config = TrainConfig.from_yaml(ROOT / "deployment/5090/configs" / filename)
                self.assertEqual((config.learning_rate, config.warmup_steps), (4e-4, 5000))
                self.assertAlmostEqual(lr_at(config, 0), 1.0798e-6)
                self.assertAlmostEqual(lr_at(config, 99), 8.98e-6)
                self.assertAlmostEqual(lr_at(config, 2499), 2.005e-4)
                self.assertAlmostEqual(lr_at(config, 4999), 4e-4)
                self.assertEqual(lr_at(config, 5000), 4e-4)

    def test_full_recipes_use_selected_o01_loader_settings(self):
        for filename in ("mixed_1b_full.yaml", "mixed_1b_4gpu_20k.yaml", "mixed_1b_48gpu_40k.yaml"):
            with self.subTest(recipe=filename):
                config = TrainConfig.from_yaml(ROOT / "deployment/5090/configs" / filename)
                self.assertEqual((config.num_workers, config.prefetch), (16, 32))

    def test_language_reference_uses_5090_loader_baseline(self):
        recipe = yaml.safe_load((ROOT / "deployment/5090/language_reference/recipe.yaml").read_text())
        self.assertEqual((recipe["num_workers"], recipe["prefetch"]), (16, 32))

    def test_sizes_and_single_card_batch(self):
        for filename, parameter_count in RECIPES.items():
            with self.subTest(recipe=filename):
                config = TrainConfig.from_yaml(ROOT / "deployment/5090/configs" / filename)
                summary = training_summary(config, 1)
                self.assertEqual(summary["parameter_count"], parameter_count)
                self.assertEqual(summary["minimum_model_state_bytes_per_rank"], parameter_count * 24)
                self.assertEqual((config.micro_batch_size, config.grad_accum_steps, config.batch_size), (8, 4, 32))
                self.assertIsNone(config.init_from)
                self.assertLess(summary["minimum_model_state_bytes_per_rank"] / 2**30, 23)

    def test_only_architecture_and_run_name_differ(self):
        small = TrainConfig.from_yaml(ROOT / "deployment/5090/configs/mixed_338m_smoke.yaml").to_dict()
        large = TrainConfig.from_yaml(ROOT / "deployment/5090/configs/mixed_1b_smoke.yaml").to_dict()
        changed = {key for key in small if small[key] != large[key]}
        self.assertEqual(changed, {"run_name", "hidden_size", "depth", "num_heads"})

    def test_vqa_keeps_language_but_abc_does_not_generate_it(self):
        for filename in RECIPES:
            config = TrainConfig.from_yaml(ROOT / "deployment/5090/configs" / filename)
            self.assertEqual(set(config.vla_tasks), ABC_TASKS | {"vqa_answer"})
            self.assertEqual(TASKS["vqa_answer"][1], "L")
            self.assertGreater(config.lambda_txt, 0)
            for name in ABC_TASKS:
                self.assertNotIn("L", TASKS[name][1])
                self.assertEqual(TASKS[name][2], name != "world_model_no_language")

    def test_debug_and_full_task_sets_match(self):
        for filename in ("abc130k_va_debug.yaml", "abc130k_va_full.yaml"):
            path = ROOT / "deployment/5090/trajectory_tasks" / filename
            data = yaml.safe_load(path.read_text())
            self.assertEqual({rule["name"] for rule in data["tasks"]}, ABC_TASKS)
            self.assertEqual(data["cameras"], ["top"])
            for rule in data["tasks"]:
                if rule["name"] != "goal_prediction":
                    self.assertEqual(rule["horizon"], 16)
            if "episode_config" in data:
                self.assertTrue((path.parent / data["episode_config"]).is_file())
            else:
                self.assertEqual(data["sources"][0]["max_episodes"], 1)
                self.assertEqual(data["sources"][0]["normalization"]["mode"], "hwm_affine")

    def test_smoke_is_bounded_and_does_not_write_bucket(self):
        for filename in RECIPES:
            config = TrainConfig.from_yaml(ROOT / "deployment/5090/configs" / filename)
            self.assertTrue(Path(config.output_dir).is_relative_to(
                "/jfs-public/smartauto/users/yaoting.huang-labs/uflow-training/5090"))
            self.assertEqual(config.train_dataset_samples, [64] * 5)
            self.assertEqual(config.vqa_source_weights, [1.] * 5)
            self.assertEqual(config.mixed_domain_cycle, ["vqa", "trajectory"])
            self.assertEqual(config.num_steps, 16)
            self.assertEqual(config.learning_rate, 1e-5)
            self.assertEqual(config.max_runtime_seconds, 900)
            self.assertFalse(config.save_checkpoints)
            self.assertTrue((ROOT / config.trajectory_config).is_file())

    def test_h20_recipe_retains_original_language_tasks(self):
        config = TrainConfig.from_yaml(ROOT / "configs/vla/mixed_vqa_abc130k_h20_32gpu.yaml")
        self.assertTrue({"joint_la", "joint_lv", "joint_lva"}.issubset(config.vla_tasks))
        self.assertEqual(config.hidden_size, 1792)
        self.assertEqual(config.batch_size, 512)


if __name__ == "__main__":
    unittest.main()
