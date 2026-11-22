"""Bucket-only Docker smoke contracts without real data or GPUs. Last modified: 2026-11-20."""

from pathlib import Path
import subprocess
import unittest

import yaml

from juice.dataloader.vqa.catalog import load_catalog
from juice.training.config import TrainConfig
from juice.training.engine import training_summary


ROOT = Path(__file__).resolve().parents[3]


class Bucket5090Tests(unittest.TestCase):
    def setUp(self):
        self.config = TrainConfig.from_yaml(ROOT / "deployment/5090/configs/mixed_1b_bucket_smoke.yaml")

    def test_same_model_and_domains_as_cluster_with_bounded_training(self):
        cluster = TrainConfig.from_yaml(ROOT / "deployment/5090/configs/mixed_1b_48gpu_40k.yaml")
        for name in ("hidden_size", "depth", "num_heads", "head_dim", "train_datasets", "vla_tasks",
                     "mixed_domain_cycle", "grad_accum_steps"):
            self.assertEqual(getattr(self.config, name), getattr(cluster, name))
        self.assertEqual((self.config.learning_rate, self.config.warmup_steps), (1e-5, 4))
        self.assertEqual((cluster.learning_rate, cluster.warmup_steps), (4e-4, 5000))
        self.assertEqual((self.config.micro_batch_size, cluster.micro_batch_size), (8, 8))
        self.assertEqual(training_summary(self.config, 1)["parameter_count"], 998707616)
        self.assertEqual(self.config.batch_size, 64)
        self.assertEqual(self.config.train_dataset_samples, [64] * 5)
        self.assertEqual((self.config.data_preparation_ranks, self.config.data_preparation_threads), (1, 16))
        self.assertEqual((self.config.num_steps, self.config.log_every, self.config.ckpt_every), (16, 1, 16))
        self.assertTrue(self.config.save_checkpoints)
        self.assertIsNone(self.config.init_from)
        self.assertEqual(self.config.output_dir, "/juice-output")

    def test_selected_inputs_are_bucket_only(self):
        catalog = load_catalog(ROOT / self.config.dataset_info_path)
        for name in self.config.train_datasets:
            source = catalog[name]
            self.assertEqual(source["adapter"], "lmdb_vqa")
            self.assertTrue(source["root"].startswith("/horizon-bucket/"))
        task_path = ROOT / self.config.trajectory_config
        task = yaml.safe_load(task_path.read_text())
        self.assertEqual(task["max_episodes"], 8)
        full = yaml.safe_load((ROOT / "deployment/5090/configs/trajectory_tasks/abc130k_va_full.yaml").read_text())
        self.assertEqual(task["tasks"], full["tasks"])
        source = yaml.safe_load((task_path.parent / task["episode_config"]).read_text())
        for path in (source["catalog"], source["annotations"]["root"], *source["splits"].values()):
            self.assertTrue(path.startswith("/horizon-bucket/"))

    def test_expanded_registry_preserves_the_explicit_training_selection(self):
        catalog = load_catalog(ROOT / self.config.dataset_info_path)
        for name in ("bucket_sat_vqa_images01_train", "bucket_infovqa_vqa_images01_train"):
            self.assertEqual(catalog[name]["usage"], "train")
            self.assertEqual(catalog[name]["image_policy"], "single")
            self.assertEqual(catalog[name]["image_count"], 1)
            self.assertNotIn(name, self.config.train_datasets)
        self.assertEqual(catalog["bucket_sat_vqa_images02_train"]["usage"], "not_selected")
        self.assertEqual(catalog["bucket_infovqa_vqa_images01_review"]["usage"], "review_only")
        self.assertNotIn("cambrian10m", catalog)

    def test_launcher_requires_explicit_output_mount_and_rejects_jfs(self):
        script = ROOT / "deployment/5090/scripts/run_bucket_smoke.sh"
        subprocess.run(["bash", "-n", str(script)], check=True)
        text = script.read_text()
        self.assertIn("[[ -e /jfs-public ]]", text)
        self.assertIn("mountpoint -q /juice-output", text)
        self.assertIn('mkdir "$RUN_ROOT"', text)
        self.assertIn('result["step"] != 16', text)
        self.assertIn("timeout --signal=TERM", text)


if __name__ == "__main__":
    unittest.main()
