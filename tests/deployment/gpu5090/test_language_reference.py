"""Frozen language-reference checks. Last modified: 2026-11-18."""

from collections import Counter
import importlib
import itertools
from pathlib import Path
import random
import unittest
from unittest import mock

import torch
import yaml

reference = importlib.import_module("deployment.5090.language_reference.run")
RandomTrainingPairs = reference.RandomTrainingPairs
language_means = reference.language_means
loss_totals = reference.loss_totals
state_digest = reference.state_digest
window_microbatches = reference.window_microbatches


class ReferenceTest(unittest.TestCase):
    def test_exact_5000_sample_windows_with_four_ranks_and_micro4(self):
        per_rank = [list(window_microbatches(40000, 5000, 4, rank, 4)) for rank in range(4)]
        for rows in zip(*per_rank):
            self.assertEqual(sum(row[2] * 4 for row in rows), 5000)
            self.assertEqual(sorted(row[2] for row in rows), [312, 312, 313, 313])
        self.assertEqual(len(per_rank[0]), 8)
        self.assertEqual(sum(row[2] * 4 for rows in per_rank for row in rows), 40000)

    def test_micro_means_and_pooled_tokens_are_distinct(self):
        metrics = {
            "loss_txt": torch.tensor(2.4), "loss_txt_flow": torch.tensor(2.),
            "loss_txt_qa_tail": torch.tensor(4.),
            "diag_sum_loss_target_L": torch.tensor(20.), "diag_count_loss_target_L": torch.tensor(10.),
            "diag_sum_loss_txt_qa_tail": torch.tensor(8.), "diag_count_loss_txt_qa_tail": torch.tensor(2.),
        }
        first = loss_totals(metrics, 4)
        metrics.update(loss_txt=torch.tensor(6.6), loss_txt_flow=torch.tensor(6.),
                       loss_txt_qa_tail=torch.tensor(6.), diag_sum_loss_target_L=torch.tensor(600.),
                       diag_count_loss_target_L=torch.tensor(100.),
                       diag_sum_loss_txt_qa_tail=torch.tensor(60.), diag_count_loss_txt_qa_tail=torch.tensor(10.))
        second = loss_totals(metrics, 4)
        result = language_means(first + second, 0.1)
        self.assertAlmostEqual(result["L"], 4.5, places=6)
        self.assertAlmostEqual(result["L_token"], 620 / 110 + 0.1 * 68 / 12)
        self.assertAlmostEqual(result["L"], result["L_flow"] + 0.1 * result["L_qa_tail"], places=6)
        torch.testing.assert_close(first[3:], torch.tensor([20., 10., 8., 2., 4.], dtype=torch.float64))

    def test_state_hash_detects_any_weight_or_buffer_change(self):
        model = torch.nn.Linear(3, 2).eval().requires_grad_(False)
        model.register_buffer("scale", torch.ones(1))
        modules = {"model": model}
        before = state_digest(modules)
        with torch.no_grad():
            model(torch.ones(4, 3))
        self.assertEqual(state_digest(modules), before)
        model.scale.add_(1)
        self.assertNotEqual(state_digest(modules), before)

    def test_uniform_image_draw_reuses_filtering_and_excludes_training_holdout(self):
        dataset = RandomTrainingPairs.__new__(RandomTrainingPairs)
        dataset.held_images = {("/horizon-bucket/robot_lab/train", 1)}
        dataset.tokenizer, dataset.cfg = object(), object()
        member = (Path("/horizon-bucket/robot_lab/train"), {"source": "qa"}, 10, 20, None)
        seen = Counter()

        def records(name, spec, directory, reader, index, tokenizer, config, stats, **kwargs):
            self.assertNotEqual(index, 1)
            self.assertTrue(kwargs["allow_mixed_caption"])
            seen[index] += 1
            return [index]

        with mock.patch.object(reference, "verify_member") as verify, \
                mock.patch.object(reference, "episode_records", side_effect=records):
            result = list(itertools.islice(
                dataset.records("qa", [member], 0, 1, None, random.Random(4242)), 100))
        self.assertEqual(len(result), 100)
        self.assertEqual(len(seen), 9)
        verify.assert_called_once_with(member)

    def test_recipe_preserves_frozen_sources_and_current_language_objective(self):
        from juice.training.config import TrainConfig

        recipe = yaml.safe_load((reference.HERE / "recipe.yaml").read_text())
        current = TrainConfig.from_yaml("deployment/5090/configs/v0_local_4gpu_smoke.yaml")
        self.assertEqual(len(recipe["train_datasets"]), 10)
        self.assertEqual(len(set(recipe["train_datasets"])), 10)
        self.assertTrue(set(recipe["train_datasets"]) <= set(current.train_datasets))
        self.assertEqual(recipe["vqa_source_weights"], [1] * 10)
        for key in ("dataset_info_path", "seed", "validation_seed",
                    "validation_vqa_samples", "task_mixture", "language_protocol", "image_size", "text_canvas",
                    "t_lognorm_mu", "t_lognorm_sigma", "t_shift", "text_t_mu", "text_t_sigma",
                    "text_t_shift", "noise_scale", "text_noise_scale", "token_t_span_prob",
                    "token_t_indep_prob", "lambda_txt", "qa_answer_window", "qa_window_tail_weight",
                    "qa_span_regimes", "qa_rows_force_i2t"):
            self.assertEqual(recipe[key], getattr(current, key), key)
        self.assertEqual(recipe["micro_batch_size"], 8)
        self.assertEqual(recipe["grad_accum_steps"], 8)


if __name__ == "__main__":
    unittest.main()
