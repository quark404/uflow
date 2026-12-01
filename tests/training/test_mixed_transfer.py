"""Mixed-batch pinning and CUDA copy lookahead. Last modified: 2026-12-01."""

import copy
from dataclasses import replace
import unittest
from unittest.mock import patch

import torch

from juice.model.representations import TextBatch
from juice.training.config import TrainConfig
from juice.dataloader.mixed import make_mixed_loader, prepare_mixed_window
from juice.dataloader.transfer import PreparedWindowCopy, map_tensors, pin_prepared_batch
from juice.dataloader.trajectory.loader import encode_prepared_trajectory_batch
from juice.training.engine import build_model
from juice.training.objectives.vla import vla_flow_loss
from tests.helpers.mixed_training import MixedDataTestCase


class MixedTransferTests(MixedDataTestCase):
    def window(self):
        cfg = replace(self.cfg, grad_accum_steps=8, batch_size=16)
        iterator = iter(make_mixed_loader(cfg, 0, 1, self.text_encoder.tokenizer))
        try:
            batches = [next(iterator) for unused in range(8)]
        finally:
            iterator.close()
        return prepare_mixed_window(batches, cfg, self.text_encoder.tokenizer, "cpu")

    def test_opt_in_and_dependencies(self):
        for name in ("mixed_pin_memory", "mixed_copy_stream"):
            self.assertFalse(getattr(TrainConfig(run_name="legacy"), name))
            for value in (True, 1, "true"):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    TrainConfig(run_name="legacy", **{name: value})
        with self.assertRaisesRegex(ValueError, "requires mixed_pin_memory"):
            replace(self.cfg, mixed_copy_stream=True)
        self.assertTrue(replace(self.cfg, mixed_copy_stream=True, mixed_pin_memory=True,
                                mixed_non_blocking=True).mixed_copy_stream)
        with self.assertRaisesRegex(ValueError, "CUDA"):
            PreparedWindowCopy([], "cpu", None)

    def test_pinning_covers_prepared_tensors_and_preserves_values_masks_and_rng(self):
        source_ids, pinned_ids = set(), set()
        for prepared, normalization in self.window():
            def collect(tensor):
                source_ids.add(id(tensor))
                return tensor

            map_tensors(prepared, collect)
            def pin(tensor):
                pinned_ids.add(id(tensor))
                return tensor.clone()

            rng = torch.random.get_rng_state()
            with patch.object(torch.Tensor, "is_pinned", return_value=False), \
                    patch.object(torch.Tensor, "pin_memory", pin):
                actual = pin_prepared_batch(prepared)
            self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
            self.assertIsInstance(actual["text_batch"], TextBatch)
            torch.testing.assert_close(actual, prepared, rtol=0, atol=0)
            self.assertEqual(normalization.device.type, "cpu")
        self.assertEqual(pinned_ids, source_ids)

    def test_lookahead_waits_before_recording_and_scheduling_next_copy(self):
        events = []
        stream = unittest.mock.Mock()
        compute = unittest.mock.Mock()
        stream.wait_stream.side_effect = lambda unused: events.append("copy_wait")
        compute.wait_stream.side_effect = lambda unused: events.append("compute_wait")
        window = [{"pixels": torch.zeros(2)} for unused in range(2)]

        def transfer(copier, position):
            events.append(f"copy{position}")
            return copier.window[position]

        with patch("juice.dataloader.transfer.torch.cuda.current_stream", return_value=compute), \
                patch.object(PreparedWindowCopy, "copy", transfer), \
                patch.object(torch.Tensor, "record_stream", side_effect=lambda unused: events.append("record")):
            copier = PreparedWindowCopy(window, "cuda", stream)
            self.assertIs(copier.get(0), window[0])
            self.assertIs(copier.get(1), window[1])
            with self.assertRaises(ValueError):
                copier.get(1)
        self.assertEqual(events, ["copy0", "compute_wait", "record", "copy1",
                                  "compute_wait", "record"])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_encoding_loss_and_gradients_match_o02(self):
        device = torch.device("cuda", 0)
        cfg = replace(self.cfg, grad_accum_steps=8, batch_size=16)
        model = build_model(cfg).to(device)
        window = self.window()
        reference_losses = reference_gradients = None
        for mode in ("o02", "pin", "stream"):
            model.zero_grad(set_to_none=True)
            torch.manual_seed(4242)
            prepared_window = copy.deepcopy(window)
            if mode != "o02":
                prepared_window = [(pin_prepared_batch(prepared), normalization)
                                   for prepared, normalization in prepared_window]
            copier = (PreparedWindowCopy([prepared for prepared, unused in prepared_window], device,
                                         torch.cuda.Stream(device=device)) if mode == "stream" else None)
            losses = []
            for position in range(len(window)):
                prepared, normalization = prepared_window[position]
                if copier is not None:
                    prepared = copier.get(position)
                encoded = encode_prepared_trajectory_batch(prepared, device, self.image_encoder,
                                                           self.text_encoder, non_blocking=mode != "o02")
                loss, unused = vla_flow_loss(model, encoded, cfg, loss_normalization=normalization.to(device))
                (loss / cfg.grad_accum_steps).backward()
                losses.append(loss.detach())
            gradients = [parameter.grad.clone() for parameter in model.parameters() if parameter.grad is not None]
            losses = torch.stack(losses)
            if mode == "o02":
                reference_losses, reference_gradients = losses, gradients
            else:
                torch.testing.assert_close(losses, reference_losses, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(gradients, reference_gradients, rtol=1e-5, atol=1e-6)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_pinning_copy_values_rng_and_buffer_lifetime(self):
        device = torch.device("cuda", 0)
        window = self.window()
        expected = [map_tensors(copy.deepcopy(prepared), lambda tensor: tensor.to(device))
                    for prepared, unused in window]
        pinned = [pin_prepared_batch(prepared) for prepared, unused in window]
        for prepared in pinned:
            map_tensors(prepared, lambda tensor: self.assertTrue(tensor.is_pinned()))
        stream = torch.cuda.Stream(device=device)
        cpu_rng, cuda_rng = torch.random.get_rng_state(), torch.cuda.get_rng_state(device)
        copier = PreparedWindowCopy(pinned, device, stream)
        observed = []
        for position in range(len(window)):
            prepared = copier.get(position)
            observed.append(map_tensors(prepared, lambda tensor: tensor.clone()))
            del prepared
            torch.empty(1024 * 1024, device=device).fill_(position)
        torch.cuda.synchronize(device)
        self.assertTrue(torch.equal(cpu_rng, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(cuda_rng, torch.cuda.get_rng_state(device)))
        for before, after in zip(expected, observed):
            torch.testing.assert_close(before, after, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "pinned CPU"):
            PreparedWindowCopy([prepared for prepared, unused in window], device, stream)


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
                if id(tensor) in source_ids and args == (torch.device("cpu"),):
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
