"""Mixed-training optimization regressions. Last modified: 2026-12-01."""

import copy
from dataclasses import replace
import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

from juice.model.representations import SigLIP2Encoder, T5TextEncoder, TextBatch
from juice.training.config import TrainConfig
from juice.dataloader.mixed import make_mixed_loader, prepare_mixed_window
from juice.dataloader.trajectory.loader import (
    TokenizedTaskCollator, encode_prepared_trajectory_batch, prepare_trajectory_batch, tile_views,
)
from juice.dataloader.transfer import PreparedWindowCopy, pin_prepared_batch
from juice.training.engine import encode_micro_batch, micro_step_loss, train
from juice.training.monitoring.metrics import step_usage
from juice.training.objectives.pre_vl import finish_trajectory_batch
from tests.helpers.mixed_training import MixedDataTestCase, cpu_training


class MixedOptimizationTests(MixedDataTestCase):
    def test_prepared_qa_flag_preserves_eager_features_for_qa_and_caption(self):
        from juice.training.objectives.pre_vl import encode_batch, prepare_batch

        cfg = replace(self.cfg, language_protocol="pre")
        text = TextBatch.from_ids(torch.tensor([[7, 8, 1, 0]]), torch.tensor([[1, 1, 1, 0]]))
        for task, span in (("vqa_answer", 2), ("caption_joint", -1)):
            spans = torch.tensor([span])
            items = [{"task": task, "condition": {"vision": [torch.zeros(3, 8, 8, dtype=torch.uint8)]}}]
            prepared = prepare_batch(items, cfg, None, {"text_batch": text, "spans": spans})
            self.assertEqual(prepared["has_qa"], span >= 1)
            expected = encode_micro_batch(
                {"pixel_values": prepared["pixel_values"], "input_ids": prepared["text_batch"].ids,
                 "attention_mask": prepared["text_batch"].valid, "answer_tok_start": spans},
                "cpu", self.image_encoder, self.text_encoder, False, merge_text=True)
            actual = encode_batch(prepared, "cpu", self.image_encoder, self.text_encoder, merge_text=True)
            self.assertTrue(actual.pop("image_text"))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_mixed_recipes_enable_batch_preparation_and_can_revert(self):
        root = Path(__file__).resolve().parents[2]
        paths = list((root / "deployment/H20/configs").glob("*.yaml"))
        paths += list((root / "deployment/5090/configs").glob("*.yaml"))
        recipes = []
        for path in paths:
            data = yaml.safe_load(path.read_text())
            if not isinstance(data, dict) or not data.get("mixed_training"):
                continue
            with self.subTest(recipe=path):
                cfg = TrainConfig.from_yaml(path)
                self.assertTrue(cfg.mixed_worker_tokenize)
                self.assertTrue(cfg.mixed_compact_features)
                self.assertTrue(cfg.mixed_worker_prepare)
                old = TrainConfig.from_yaml(path, mixed_compact_features=False, mixed_worker_prepare=False)
                self.assertFalse(old.mixed_compact_features)
                self.assertFalse(old.mixed_worker_prepare)
            recipes.append(path)
        self.assertTrue(recipes)

        data = self.cfg.to_dict()
        for name in ("mixed_worker_tokenize", "mixed_compact_features", "mixed_worker_prepare"):
            del data[name]
        cfg = TrainConfig(**data)
        self.assertTrue(cfg.mixed_worker_tokenize and cfg.mixed_compact_features and cfg.mixed_worker_prepare)
        old = TrainConfig(**{**data, "mixed_compact_features": False})
        self.assertFalse(old.mixed_compact_features or old.mixed_worker_prepare)

    def window(self, cfg=None):
        cfg = replace(cfg or self.cfg, grad_accum_steps=8, batch_size=16)
        iterator = iter(make_mixed_loader(cfg, 0, 1, self.text_encoder.tokenizer))
        try:
            batches = [next(iterator) for unused in range(8)]
        finally:
            iterator.close()
        return prepare_mixed_window(batches, cfg, self.text_encoder.tokenizer, "cpu")

    def test_new_switches_are_default_off_and_strict(self):
        for name in ("mixed_merge_vision", "mixed_merge_text", "mixed_defer_metrics", "mixed_prepare_tasks",
                     "mixed_compact_features"):
            self.assertFalse(getattr(TrainConfig(run_name="legacy"), name))
            self.assertTrue(getattr(replace(self.cfg, **{name: True}), name))
            for value in (True, 1, "true"):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    TrainConfig(run_name="legacy", **{name: value})
            with self.assertRaises(ValueError):
                replace(self.cfg, **{name: 1})
        for value in (0, -1, True, 1.5):
            with self.subTest(console=value), self.assertRaises(ValueError):
                TrainConfig(run_name="legacy", console_every=value)

    def test_encoder_merge_preserves_rows_masks_values_rng_and_reduces_calls(self):
        window = self.window()
        seen_future = seen_plan = False
        for prepared, normalization in window:
            expected = encode_prepared_trajectory_batch(copy.deepcopy(prepared), "cpu",
                                                       self.image_encoder, self.text_encoder)
            for options in ({"merge_vision": True}, {"merge_text": True},
                            {"merge_vision": True, "merge_text": True}):
                rng = torch.random.get_rng_state()
                with patch.object(self.image_encoder, "__call__", wraps=self.image_encoder.__call__) as image_call, \
                        patch.object(self.text_encoder, "encode", wraps=self.text_encoder.encode) as text_call:
                    actual = encode_prepared_trajectory_batch(copy.deepcopy(prepared), "cpu",
                                                             image_call, self.text_encoder, **options)
                    self.assertEqual(image_call.call_count, 1 + int(prepared["future_pixels"] is not None
                                                                  and not options.get("merge_vision")))
                    self.assertEqual(text_call.call_count, 1 + int(prepared["plan_batch"] is not None
                                                                 and not options.get("merge_text")))
                torch.testing.assert_close(expected, actual, rtol=0, atol=0)
                self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
                self.assertEqual(normalization.device.type, "cpu")
            seen_future |= prepared["future_pixels"] is not None
            seen_plan |= prepared["plan_batch"] is not None
        self.assertTrue(seen_future)
        self.assertTrue(seen_plan)

    def test_compact_features_preserve_encoded_values_and_window_normalization(self):
        baseline = self.window()
        candidate = self.window(replace(self.cfg, mixed_compact_features=True))
        for (expected, expected_normalization), (actual, actual_normalization) in zip(baseline, candidate):
            for name in ("current_vision", "instruction", "V", "L", "goal_vision"):
                self.assertNotIn(name, actual["encoded"])
            torch.testing.assert_close(expected_normalization, actual_normalization, rtol=0, atol=0)
            rng = torch.random.get_rng_state()
            expected_encoded = encode_prepared_trajectory_batch(
                copy.deepcopy(expected), "cpu", self.image_encoder, self.text_encoder, merge_vision=True, merge_text=True)
            actual_encoded = encode_prepared_trajectory_batch(
                copy.deepcopy(actual), "cpu", self.image_encoder, self.text_encoder, merge_vision=True, merge_text=True)
            torch.testing.assert_close(expected_encoded, actual_encoded, rtol=0, atol=0)
            self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))

    def test_compact_features_preserve_normalized_state(self):
        iterator = iter(make_mixed_loader(self.cfg, 0, 1, self.text_encoder.tokenizer))
        try:
            next(iterator)
            items = next(iterator)["items"]
        finally:
            iterator.close()
        for item in items:
            item["condition"]["state"] = torch.tensor([2., 4., 6., 8.])
            item["condition"]["state_mask"] = torch.tensor([True, True, False, True])
            item["state_normalization"] = {
                "mode": "hwm_affine", "fields": ["a", "b", "c", "d"],
                "scale": [2., 2., 2., 2.], "shift": [1., 1., 1., 1.],
                "semantics": "actual_observed_state_at_t_not_master_or_command",
                "provenance": {"fixture": True},
            }
        cfg = replace(self.cfg, state_dim=4)
        expected = prepare_trajectory_batch(items, cfg, self.text_encoder.tokenizer)
        actual = prepare_trajectory_batch(items, replace(cfg, mixed_compact_features=True), self.text_encoder.tokenizer)
        expected = encode_prepared_trajectory_batch(expected, "cpu", self.image_encoder, self.text_encoder)
        actual = encode_prepared_trajectory_batch(actual, "cpu", self.image_encoder, self.text_encoder)
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        torch.testing.assert_close(actual["state"][0], torch.tensor([.5, 1.5, 0., 3.5]))

    def test_wait_and_rss_telemetry_only_sample_at_log_boundaries(self):
        cfg = replace(self.cfg, output_dir=str(self.root), num_steps=4, log_every=3,
                      tensorboard=False, save_checkpoints=False, compile_model=False)
        with cpu_training(self.image_encoder, self.text_encoder), \
                patch("juice.training.engine.step_usage", wraps=step_usage) as usage, \
                patch("juice.training.monitoring.metrics.process_rss_gib", return_value=2.5) as rss:
            train(cfg)
        records = [json.loads(line) for line in (self.root / cfg.run_name / "log.jsonl").read_text().splitlines()]
        self.assertEqual([record["step"] for record in records], [1, 3, 4])
        self.assertEqual(usage.call_count, len(records))
        self.assertEqual(rss.call_count, len(records))
        for record in records:
            self.assertEqual((record["rss_rank0_gib"], record["rss_max_gib"]), (2.5, 2.5))
            self.assertGreater(record["data_wait_vqa_s"], 0)
            self.assertGreater(record["data_wait_trajectory_s"], 0)
            self.assertAlmostEqual(record["data_wait_s"], record["data_wait_vqa_s"] + record["data_wait_trajectory_s"])
            self.assertEqual(record["data_wait_max_rank"], 0)

    def test_single_rank_stop_keeps_final_checkpoint_and_optimizer_state(self):
        cfg = replace(self.cfg, output_dir=str(self.root), num_steps=3, ckpt_every=3, compile_model=False,
                      tensorboard=False, save_checkpoints=True, seed=4242)
        stopped = self.root / cfg.run_name
        stopped.mkdir()
        (stopped / "STOP").touch()
        with cpu_training(self.image_encoder, self.text_encoder):
            train(cfg)
            train(replace(cfg, run_name="one-step-reference"), max_steps=1)
        result = json.loads((stopped / "result.json").read_text())
        self.assertEqual((result["step"], result["reason"]), (1, "stop_file"))
        checkpoints = [torch.load(directory / "checkpoints/checkpoint_000001.pt", weights_only=True)
                       for directory in (stopped, self.root / "one-step-reference")]
        for name in ("model", "ema", "ema_fast", "optimizer"):
            torch.testing.assert_close(checkpoints[0][name], checkpoints[1][name], rtol=0, atol=0)

    @unittest.skipUnless(importlib.util.find_spec("tensorboard") is not None, "TensorBoard required")
    def test_logging_candidates_keep_all_json_records_and_identical_updates(self):
        snapshots = []
        for mode in ("baseline", "console", "no_tb", "merge_vision", "merge_text", "defer", "prepare_tasks",
                     "compact", "compact_worker"):
            cfg = replace(self.cfg, run_name=mode, output_dir=str(self.root / "runs"),
                          num_steps=4, log_every=1, console_every=3 if mode == "console" else 1,
                          tensorboard=mode != "no_tb", tensorboard_dir=str(self.root / "events"),
                          mixed_merge_vision=mode == "merge_vision", mixed_merge_text=mode == "merge_text",
                          mixed_defer_metrics=mode == "defer",
                          mixed_prepare_tasks=mode == "prepare_tasks",
                          mixed_compact_features=mode in ("compact", "compact_worker"),
                          mixed_worker_tokenize=mode == "compact_worker",
                          mixed_worker_prepare=mode == "compact_worker",
                          compile_model=False, ckpt_every=4, seed=4242)
            console = io.StringIO()
            with cpu_training(self.image_encoder, self.text_encoder), \
                    patch("juice.training.engine.print", side_effect=lambda value, **kwargs: console.write(str(value) + "\n")):
                train(cfg)
            directory = Path(cfg.output_dir) / cfg.run_name
            records = [json.loads(line) for line in (directory / "log.jsonl").read_text().splitlines()]
            printed = [json.loads(line) for line in console.getvalue().splitlines()]
            self.assertEqual([record["step"] for record in records], [1, 2, 3, 4])
            self.assertEqual([record["step"] for record in printed if "loss" in record],
                             [1, 3, 4] if mode == "console" else [1, 2, 3, 4])
            snapshots.append(torch.load(directory / "checkpoints/checkpoint_000004.pt", weights_only=True))
            if mode != "no_tb":
                from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

                events = EventAccumulator(str(self.root / "events" / cfg.run_name)).Reload()
                self.assertEqual([event.step for event in events.Scalars("train/loss")], [1, 2, 3, 4])
                for name in ("data_wait_vqa_s", "data_wait_trajectory_s", "data_wait_max_rank",
                             "rss_max_gib", "rss_rank0_gib"):
                    self.assertEqual([event.step for event in events.Scalars(f"train/{name}")], [1, 2, 3, 4])
            else:
                self.assertFalse((self.root / "events" / cfg.run_name).exists())
        for actual in snapshots[1:]:
            for name in ("model", "ema", "ema_fast", "optimizer"):
                torch.testing.assert_close(snapshots[0][name], actual[name], rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_inductor_compilation_preserves_mixed_objective_and_gradients(self):
        from juice.dataloader.transfer import map_tensors
        from juice.training.objectives.vla import vla_flow_loss
        from tests.helpers import vla as fixtures

        device = torch.device("cuda", 0)
        torch.manual_seed(4242)
        baseline = fixtures.model().to(device)
        candidate = copy.deepcopy(baseline)
        compiled = torch.compile(candidate)
        cpu_batch = fixtures.batch()
        encoded = map_tensors(cpu_batch, lambda tensor: tensor.to(device))
        pinned = map_tensors(cpu_batch, lambda tensor: tensor.pin_memory())
        transferred = map_tensors(pinned, lambda tensor: tensor.to(device, non_blocking=True))
        torch.testing.assert_close(encoded, transferred, rtol=0, atol=0)
        for task in ("vqa_answer", "action_policy", "goal_prediction", "world_model", "joint_va"):
            cfg = fixtures.config(task)
            losses, gradients = [], []
            for model, batch in ((baseline, encoded), (compiled, encoded), (compiled, transferred)):
                model.zero_grad(set_to_none=True)
                torch.manual_seed(4242)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, unused = vla_flow_loss(model, batch, cfg)
                loss.backward()
                losses.append(loss.detach())
                gradients.append([parameter.grad.clone() for parameter in model.parameters()
                                  if parameter.grad is not None])
            torch.testing.assert_close(losses[0], losses[1], rtol=.03, atol=.01)
            torch.testing.assert_close(gradients[0], gradients[1], rtol=.05, atol=.03)
            torch.testing.assert_close(losses[1], losses[2], rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(gradients[1], gradients[2], rtol=1e-5, atol=1e-6)

    def test_prepared_window_tasks_preserve_encodings_denominators_and_rng(self):
        baseline = self.window()
        candidate = self.window(replace(self.cfg, mixed_prepare_tasks=True))
        for (expected, expected_normalization), (actual, actual_normalization) in zip(baseline, candidate):
            sampling = actual["encoded"].pop("task_sampling")
            self.assertEqual(sampling["weights"].device.type, "cpu")
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)
            torch.testing.assert_close(expected_normalization, actual_normalization, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_merge_with_real_encoder_layers_and_wrappers(self):
        from transformers import SiglipVisionConfig, SiglipVisionModel, T5Config, T5EncoderModel

        device = torch.device("cuda", 0)
        image_encoder = SigLIP2Encoder.__new__(SigLIP2Encoder)
        torch.nn.Module.__init__(image_encoder)
        image_encoder.vision = SiglipVisionModel(SiglipVisionConfig(
            hidden_size=1152, intermediate_size=64, num_hidden_layers=1, num_attention_heads=16,
            image_size=16, patch_size=1, attention_dropout=0.)).to(device).eval().requires_grad_(False)
        image_encoder.eval()
        text_encoder = T5TextEncoder.__new__(T5TextEncoder)
        torch.nn.Module.__init__(text_encoder)
        text_encoder.model = T5EncoderModel(T5Config(
            vocab_size=2048, d_model=512, d_ff=64, num_layers=1, num_heads=8,
            dropout_rate=0.)).to(device).eval().requires_grad_(False)
        text_encoder.eval()
        window = self.window()
        for prepared, unused in window:
            for name in ("current_pixels", "future_pixels"):
                if prepared[name] is not None:
                    prepared[name] = torch.nn.functional.interpolate(prepared[name], size=(16, 16), mode="bilinear")
            baseline = encode_prepared_trajectory_batch(copy.deepcopy(prepared), device, image_encoder, text_encoder)
            for options in ({"merge_vision": True}, {"merge_text": True}):
                cpu_rng, cuda_rng = torch.random.get_rng_state(), torch.cuda.get_rng_state(device)
                actual = encode_prepared_trajectory_batch(copy.deepcopy(prepared), device,
                                                         image_encoder, text_encoder, **options)
                torch.testing.assert_close(baseline, actual, rtol=.03, atol=.05)
                self.assertTrue(torch.equal(cpu_rng, torch.random.get_rng_state()))
                self.assertTrue(torch.equal(cuda_rng, torch.cuda.get_rng_state(device)))


class MixedWorkerTokenizeTests(MixedDataTestCase):
    def assert_deferred_pixel_equivalence(self, device):
        device = torch.device(device)
        iterator = iter(make_mixed_loader(self.cfg, 0, 1, self.text_encoder.tokenizer))
        try:
            items = next(batch["items"] for batch in iterator if batch["domain"] == "trajectory")
        finally:
            iterator.close()
        expected_pixels = torch.arange(256, dtype=torch.uint8).reshape(1, 1, 16, 16).repeat(1, 3, 1, 1)
        pixels = expected_pixels.clone()
        views = pixels.transpose(-1, -2)
        self.assertFalse(views.is_contiguous())
        with torch.no_grad():
            for protocol in ("separate_v1", "pre"):
                cfg = replace(self.cfg, language_protocol=protocol)
                for current, future in (([views, pixels], []), ([views, views], [pixels]),
                                        ([views, pixels.repeat(2, 1, 1, 1)], [views]),
                                        ([views, pixels], [pixels.repeat(2, 1, 1, 1)])):
                    reference = prepare_trajectory_batch(items, cfg, self.text_encoder.tokenizer)
                    reference.update(current_views=current, future_views=future, future_rows=[0] if future else [],
                                     goal_rows=[False] if future else [])
                    prepared = finish_trajectory_batch(reference, cfg)
                    if device.type == "cuda":
                        copy_stream = PreparedWindowCopy([pin_prepared_batch(prepared)], device,
                                                         torch.cuda.Stream(device=device))
                        prepared = copy_stream.get(0)
                    observed = []
                    def encode(batch):
                        observed.append(batch)
                        return batch.new_zeros(len(batch), 256, 1152)

                    encode_prepared_trajectory_batch(prepared, device, encode, self.text_encoder)
                    for frames, key, actual in zip((current, future), ("current_pixels", "future_pixels"), observed):
                        expected = torch.stack([tile_views(frame) for frame in frames])
                        if protocol == "pre":
                            expected.mul_(2).sub_(1)
                        self.assertEqual(prepared[key].dtype, torch.uint8 if all(len(frame) == 1 for frame in frames)
                                         else torch.float32)
                        self.assertEqual((actual.cpu() - expected).abs().max().item(), 0.)
                    self.assertEqual(len(observed), 1 + bool(future))
                    if not future:
                        self.assertIsNone(prepared["future_pixels"])
        self.assertTrue(torch.equal(pixels, expected_pixels))

    def test_deferred_single_view_preserves_all_256_pixel_values(self):
        self.assert_deferred_pixel_equivalence("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_deferred_single_view_preserves_all_256_pixel_values(self):
        self.assert_deferred_pixel_equivalence("cuda")

    def test_uint8_transfer_preserves_mixed_updates_and_rng(self):
        cfg = replace(self.cfg, language_protocol="pre", output_dir=str(self.root), num_steps=2,
                      ckpt_every=2, tensorboard=False, compile_model=False, seed=4242,
                      mixed_worker_tokenize=True, mixed_compact_features=True, mixed_worker_prepare=True)

        def finish_eager(prepared, cfg):
            prepared = dict(prepared)
            for name in ("current", "future"):
                views = prepared.pop(f"{name}_views")
                prepared[f"{name}_pixels"] = torch.stack([tile_views(view) for view in views]) if views else None
            return finish_trajectory_batch(prepared, cfg)

        results = []
        for name, finish in (("eager", finish_eager), ("deferred", finish_trajectory_batch)):
            losses, gradients = [], []
            def measure_loss(*args, **kwargs):
                result = micro_step_loss(*args, **kwargs)
                losses.append(result[0].detach())
                return result

            clip = torch.nn.utils.clip_grad_norm_
            def measure_gradients(parameters, *args, **kwargs):
                gradients.append([parameter.grad.clone() for parameter in parameters])
                return clip(parameters, *args, **kwargs)

            with cpu_training(self.image_encoder, self.text_encoder), \
                    patch("juice.training.objectives.pre_vl.finish_trajectory_batch", side_effect=finish), \
                    patch("juice.training.engine.micro_step_loss", side_effect=measure_loss), \
                    patch.object(torch.nn.utils, "clip_grad_norm_", side_effect=measure_gradients):
                train(replace(cfg, run_name=name))
            checkpoint = torch.load(self.root / name / "checkpoints/checkpoint_000002.pt", weights_only=True)
            results.append((losses, gradients, torch.random.get_rng_state(),
                            {key: checkpoint[key] for key in ("model", "optimizer", "ema", "ema_fast")}))
        self.assertEqual(len(results[0][0]), 4)
        torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)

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
        self.assertFalse(TrainConfig(run_name="legacy").mixed_worker_prepare)
        for value in (True, 1, "true"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                TrainConfig(run_name="legacy", mixed_worker_tokenize=value)
        with self.assertRaisesRegex(ValueError, "requires worker tokenization and compact features"):
            replace(self.cfg, mixed_worker_prepare=True)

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

    def test_worker_preparation_preserves_mixed_batches_and_encoded_values(self):
        from juice.training.objectives.pre_vl import encode_batch

        for protocol in ("pre", "separate_v1"):
            cfg = replace(self.cfg, num_workers=2, prefetch=2, train_dataset_samples=[0],
                          language_protocol=protocol, mixed_worker_tokenize=True, mixed_compact_features=True)
            worker_cfg = replace(cfg, mixed_worker_prepare=True)
            baseline, candidate = self.batches(cfg, 0), self.batches(worker_cfg, 0)
            for before, after in zip(baseline, candidate):
                self.assertEqual(before["domain"], after["domain"])
                self.assert_items_equal(before["items"], after["items"])
                if after["domain"] == "trajectory":
                    self.assertIn("prepared", after)
                    self.assertNotIn("current_pixels", after["prepared"])
            for position in range(0, 8, cfg.grad_accum_steps):
                expected = prepare_mixed_window(baseline[position:position + cfg.grad_accum_steps],
                                                cfg, self.text_encoder.tokenizer, "cpu")
                actual = prepare_mixed_window(candidate[position:position + cfg.grad_accum_steps],
                                              worker_cfg, self.text_encoder.tokenizer, "cpu")
                for (left, left_norm), (right, right_norm) in zip(expected, actual):
                    torch.testing.assert_close(left_norm, right_norm, rtol=0, atol=0)
                    left = encode_batch(left, "cpu", self.image_encoder, self.text_encoder)
                    right = encode_batch(right, "cpu", self.image_encoder, self.text_encoder)
                    torch.testing.assert_close(left, right, rtol=0, atol=0)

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

    def test_missing_tokens_and_invalid_text_are_rejected(self):
        batches = self.batches(self.cfg, 0)
        cfg = replace(self.cfg, mixed_worker_tokenize=True)
        with self.assertRaisesRegex(ValueError, "both domain loaders"):
            prepare_mixed_window(batches[:cfg.grad_accum_steps], cfg, self.text_encoder.tokenizer, "cpu")
        items = batches[0]["items"]
        invalid = copy.deepcopy(items)
        invalid[0]["condition"]["instruction"] = "word " * (cfg.text_canvas + 1)
        with self.assertRaisesRegex(ValueError, "exceeds text_canvas"):
            TokenizedTaskCollator(cfg, self.text_encoder.tokenizer)(invalid)
        with self.assertRaisesRegex(ValueError, "requires the training tokenizer"):
            TokenizedTaskCollator(cfg, None)


if __name__ == "__main__":
    unittest.main()
