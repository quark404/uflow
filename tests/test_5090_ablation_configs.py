from pathlib import Path
import unittest

import yaml

from juice.train.config import TrainConfig


ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "training_submit/5090/configs/performance"
VARIANTS = {
    "o05cl.yaml": {},
    "o05c.yaml": {"mixed_merge_text": False},
}


class AblationConfigTests(unittest.TestCase):
    def test_variants_only_change_intended_parameters(self):
        baseline = TrainConfig.from_yaml(DIRECTORY / "o05cl.yaml", run_name="same_run").to_dict()
        for filename, changes in VARIANTS.items():
            with self.subTest(config=filename):
                config = TrainConfig.from_yaml(DIRECTORY / filename, run_name="same_run")
                config.validate_batch_size(2)
                self.assertEqual(config.to_dict(), baseline | changes)

    def test_common_workload_and_measurement_are_fixed(self):
        for filename in VARIANTS:
            with self.subTest(config=filename):
                config = TrainConfig.from_yaml(DIRECTORY / filename)
                self.assertEqual((config.micro_batch_size, config.grad_accum_steps, config.batch_size), (2, 8, 32))
                self.assertEqual((config.num_steps, config.log_every), (VARIANTS[filename].get("num_steps", 500), 1))
                self.assertEqual((config.data_preparation_ranks, config.data_preparation_threads), (32, 16))
                self.assertEqual(config.train_dataset_samples, [0] * 5)
                self.assertEqual(config.vqa_source_weights, [1.] * 5)
                self.assertEqual(len(config.train_datasets), 5)
                self.assertEqual(config.mixed_domain_cycle, ["vqa", "trajectory"])
                self.assertFalse(config.save_checkpoints)
                self.assertGreater(config.validation_every, config.num_steps)
                self.assertEqual((config.validation_vqa_samples, config.validation_trajectory_episodes,
                                  config.validation_seed, config.seed), (1000, 100, 4242, 4242))
                self.assertTrue(config.tensorboard)
                self.assertTrue(config.compile_model)
                self.assertTrue(config.mixed_worker_tokenize)
                tasks = yaml.safe_load((ROOT / config.trajectory_config).read_text())
                self.assertIsNone(tasks.get("max_episodes"))
                self.assertIsNone(tasks.get("max_episodes_per_source"))

    def test_baseline_matches_frozen_measured_config_when_available(self):
        frozen = ROOT / ".output/cluster_submit/o05_followups_debug_20261105/source/training_submit/5090/configs/o05_followups/compile_text.yaml"
        if not frozen.is_file():
            self.skipTest("Historical snapshot is not available in this checkout")
        self.assertEqual(TrainConfig.from_yaml(frozen).to_dict(),
                         TrainConfig.from_yaml(DIRECTORY / "o05cl.yaml").to_dict())

    def test_active_directory_has_no_retired_or_duplicate_recipes(self):
        self.assertEqual({path.name for path in DIRECTORY.iterdir() if path.suffix in (".yaml", ".json")},
                         set(VARIANTS))


if __name__ == "__main__":
    unittest.main()
