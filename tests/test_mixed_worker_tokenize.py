import copy
from dataclasses import replace
import unittest
from unittest.mock import patch

import torch

from juice.train.config import TrainConfig
from juice.train.mixed_data import make_mixed_loader, prepare_mixed_window
from juice.train.trajectory_data import TokenizedTaskCollator, prepare_task_tokens, prepare_trajectory_batch
from tests.helpers.mixed_training import MixedDataTestCase


class MixedWorkerTokenizeTests(MixedDataTestCase):
    def assert_items_equal(self, before, after):
        if isinstance(before, torch.Tensor):
            torch.testing.assert_close(before, after, rtol=0, atol=0)
        elif isinstance(before, dict):
            self.assertEqual(before.keys(), after.keys())
            for key in before:
                self.assert_items_equal(before[key], after[key])
        elif isinstance(before, (list, tuple)):
            self.assertEqual(len(before), len(after))
            for first, second in zip(before, after):
                self.assert_items_equal(first, second)
        else:
            self.assertEqual(before, after)

    def test_opt_in_requires_mixed_training_and_boolean(self):
        self.assertFalse(TrainConfig(run_name="legacy").mixed_worker_tokenize)
        for value in (True, 1, "true"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                TrainConfig(run_name="legacy", mixed_worker_tokenize=value)

    def batches(self, cfg, resume_key):
        iterator = iter(make_mixed_loader(cfg, 0, 1, self.text_encoder.tokenizer, resume_key))
        try:
            return [next(iterator) for unused in range(8)]
        finally:
            iterator.close()

    def test_both_loaders_preserve_samples_tokens_and_window_denominators(self):
        for workers in (0, 2):
            for resume_key in (0, 3):
                with self.subTest(workers=workers, resume=resume_key):
                    cfg = replace(self.cfg, num_workers=workers, prefetch=4, train_dataset_samples=[0])
                    baseline = self.batches(cfg, resume_key)
                    candidate_cfg = replace(cfg, mixed_worker_tokenize=True)
                    candidate = self.batches(candidate_cfg, resume_key)
                    for before, after in zip(baseline, candidate):
                        self.assertEqual(before["domain"], after["domain"])
                        self.assert_items_equal(before["items"], after["items"])
                    for position in range(0, 8, cfg.grad_accum_steps):
                        before = prepare_mixed_window(baseline[position:position + cfg.grad_accum_steps],
                                                      cfg, self.text_encoder.tokenizer, "cpu")
                        with patch.object(self.text_encoder, "tokenizer", side_effect=AssertionError("retokenized")):
                            after = prepare_mixed_window(candidate[position:position + cfg.grad_accum_steps],
                                                         candidate_cfg, self.text_encoder.tokenizer, "cpu")
                        torch.testing.assert_close(before, after, rtol=0, atol=0)

    def test_token_cache_covers_joint_va_and_mixed_goal_future_rows(self):
        batches = self.batches(self.cfg, 0)
        vqa = batches[0]["items"][0]
        trajectory = next(item for batch in batches for item in batch["items"]
                          if item["task"] == "world_model")
        joint = copy.deepcopy(trajectory)
        joint["task"] = "joint_va"
        joint["target"]["action"] = joint["condition"].pop("action")
        joint["target"]["action_mask"] = joint["condition"].pop("action_mask")
        goal = copy.deepcopy(trajectory)
        goal["task"] = "goal_prediction"
        cfg = replace(self.cfg, vla_tasks={**self.cfg.vla_tasks, "joint_va": 1.})
        items = [vqa, trajectory, joint, goal]
        expected = prepare_trajectory_batch(items, cfg, self.text_encoder.tokenizer)
        rng = torch.random.get_rng_state()
        cached = TokenizedTaskCollator(cfg, self.text_encoder.tokenizer)(items)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        with patch.object(self.text_encoder, "tokenizer", side_effect=AssertionError("retokenized")):
            actual = prepare_trajectory_batch(items, cfg, self.text_encoder.tokenizer, tokens=cached["tokens"])
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)

    def test_missing_or_mismatched_tokens_and_invalid_text_are_rejected(self):
        batches = self.batches(self.cfg, 0)
        cfg = replace(self.cfg, mixed_worker_tokenize=True)
        with self.assertRaisesRegex(ValueError, "both domain loaders"):
            prepare_mixed_window(batches[:cfg.grad_accum_steps], cfg, self.text_encoder.tokenizer, "cpu")
        items = batches[0]["items"]
        tokens = prepare_task_tokens(items, cfg, self.text_encoder.tokenizer)
        tokens["plan_rows"] = []
        with self.assertRaisesRegex(ValueError, "do not match"):
            prepare_trajectory_batch(items, cfg, self.text_encoder.tokenizer, tokens=tokens)
        invalid = copy.deepcopy(items)
        invalid[0]["condition"]["instruction"] = "word " * (cfg.text_canvas + 1)
        with self.assertRaisesRegex(ValueError, "exceeds text_canvas"):
            TokenizedTaskCollator(cfg, self.text_encoder.tokenizer)(invalid)
        with self.assertRaisesRegex(ValueError, "requires the training tokenizer"):
            TokenizedTaskCollator(cfg, None)


if __name__ == "__main__":
    unittest.main()
