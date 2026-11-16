"""Guidance diagnostics preserve the baseline. Last modified: 2026-11-16."""

from types import SimpleNamespace
import unittest

import torch

from evaluation.vqa.analysis.guidance_ablation import GuidedModel


class ConditionalModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cfg = SimpleNamespace(action_mode="fixed")
        self.calls = []

    def forward(self, state, **kwargs):
        self.calls.append(kwargs)
        prediction = state + kwargs["image_condition"].sum() + kwargs["language_condition"].sum()
        return prediction, prediction, prediction


class GuidanceTest(unittest.TestCase):
    def test_baseline_calls_original_once_without_modification(self):
        base = ConditionalModel()
        model = GuidedModel(base)
        conditions = {
            "image_condition": torch.tensor([2.]), "language_condition": torch.tensor([3.]),
            "image_condition_mask": torch.tensor([True]), "language_condition_mask": torch.tensor([True]),
        }
        self.assertEqual(model(torch.tensor([1.]), **conditions)[1].item(), 6.)
        self.assertEqual(len(base.calls), 1)
        self.assertIs(base.calls[0]["image_condition"], conditions["image_condition"])

    def test_guidance_masks_both_conditions_without_mutating_inputs(self):
        for guidance in (0., .5, 2., 3.):
            with self.subTest(guidance=guidance):
                base = ConditionalModel()
                model = GuidedModel(base)
                model.guidance = guidance
                conditions = {
                    "image_condition": torch.tensor([2.]), "language_condition": torch.tensor([3.]),
                    "image_condition_mask": torch.tensor([True]), "language_condition_mask": torch.tensor([True]),
                }
                prediction = model(torch.tensor([1.]), **conditions)[1]
                self.assertEqual(prediction.item(), 1. + guidance * 5.)
                self.assertEqual(len(base.calls), 1 if guidance == 0 else 2)
                self.assertFalse(base.calls[0]["image_condition_mask"].any())
                self.assertFalse(base.calls[0]["language_condition_mask"].any())
                self.assertTrue(conditions["image_condition_mask"].all())
                self.assertEqual(conditions["image_condition"].item(), 2.)


if __name__ == "__main__":
    unittest.main()
