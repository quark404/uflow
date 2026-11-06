import copy
from dataclasses import replace
import unittest
from unittest.mock import patch

import torch

from juice.representations import TextBatch
from juice.train.config import TrainConfig
from juice.train.mixed_data import make_mixed_loader, prepare_mixed_window
from juice.train.trajectory_data import encode_prepared_trajectory_batch
from tests.helpers.mixed_training import MixedDataTestCase


class MixedNonBlockingTests(MixedDataTestCase):
    def test_opt_in_requires_mixed_training_and_boolean(self):
        self.assertFalse(TrainConfig(run_name="legacy").mixed_non_blocking)
        for value in (True, 1, "true"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                TrainConfig(run_name="legacy", mixed_non_blocking=value)
        self.assertTrue(replace(self.cfg, mixed_non_blocking=True).mixed_non_blocking)

    def test_text_batch_forwards_flag_for_every_field(self):
        batch = TextBatch.from_ids(torch.tensor([[3, 1, 0]]), torch.tensor([[1, 1, 0]]))
        original = torch.Tensor.to
        for enabled in (False, True):
            calls = []
            def transfer(tensor, device, **kwargs):
                calls.append(kwargs["non_blocking"])
                return original(tensor, device, **kwargs)
            with patch.object(torch.Tensor, "to", transfer):
                actual = batch.to("cpu", non_blocking=enabled)
            self.assertEqual(calls, [enabled] * len(batch))
            torch.testing.assert_close(batch, actual, rtol=0, atol=0)

    def test_prepared_transfers_cover_both_domains_without_value_or_rng_changes(self):
        cfg = replace(self.cfg, grad_accum_steps=8, batch_size=16)
        iterator = iter(make_mixed_loader(cfg, 0, 1, self.text_encoder.tokenizer))
        try:
            batches = [next(iterator) for unused in range(8)]
        finally:
            iterator.close()
        window = prepare_mixed_window(batches, cfg, self.text_encoder.tokenizer, "cpu")
        original = torch.Tensor.to
        seen_future = seen_plan = False
        for prepared, normalization in window:
            expected = encode_prepared_trajectory_batch(
                copy.deepcopy(prepared), "cpu", self.image_encoder, self.text_encoder)
            source_ids = set()
            def collect(value):
                if isinstance(value, torch.Tensor):
                    source_ids.add(id(value))
                elif isinstance(value, dict):
                    for item in value.values():
                        collect(item)
                elif isinstance(value, (tuple, list)):
                    for item in value:
                        collect(item)
            for key in ("encoded", "current_pixels", "future_pixels", "text_batch", "plan_batch"):
                collect(prepared[key])
            transferred = set()
            def transfer(tensor, *args, **kwargs):
                if id(tensor) in source_ids:
                    self.assertTrue(kwargs.get("non_blocking"))
                    transferred.add(id(tensor))
                return original(tensor, *args, **kwargs)
            rng = torch.random.get_rng_state()
            with patch.object(torch.Tensor, "to", transfer):
                actual = encode_prepared_trajectory_batch(
                    prepared, "cpu", self.image_encoder, self.text_encoder, non_blocking=True)
            self.assertEqual(transferred, source_ids)
            self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)
            seen_future |= prepared["future_pixels"] is not None
            seen_plan |= prepared["plan_batch"] is not None
        self.assertTrue(seen_future)
        self.assertTrue(seen_plan)


if __name__ == "__main__":
    unittest.main()
