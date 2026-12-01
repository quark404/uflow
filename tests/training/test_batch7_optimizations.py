"""Batch 7 synchronization reductions. Last modified: 2026-12-01."""

import contextlib
import copy
from datetime import timedelta
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as multiprocessing
from packaging.version import Version
from transformers import __version__ as transformers_version

from juice.dataloader.mixed import mixed_metadata, mixed_metrics
from juice.dataloader.mixed import start_window_normalizations
from juice.model.action import eef8_slot_mask
from juice.model.backbone import MMRiT, MMRiTConfig
from juice.model.representations import T5TextEncoder, TextBatch
from juice.training.engine import update_ema
from juice.training.objectives.vla import TASKS, vla_flow_loss
from tests.training.test_mixed_loss import ddp_batch, pre_vqa_batch, trajectory_ddp_config


def legacy_metrics(metrics, batch, cfg, **kwargs):
    result = dict(metrics)
    for domain in ("vqa", "trajectory"):
        selected = batch["domain"] == domain
        result[f"domain_{domain}"] = metrics["loss"].new_tensor(float(selected))
        result[f"loss_{domain}"] = metrics["loss"] * selected
    for name in cfg.train_datasets:
        count = sum(item["source"] == name for item in batch["items"]) if batch["domain"] == "vqa" else 0
        result[f"rows_source_{name}"] = metrics["loss"].new_tensor(count)
    return result


def batch7_ddp_worker(rank, rendezvous):
    from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import bf16_compress_hook
    from juice.training.objectives.vla import CAPTION_TASKS

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    try:
        cfg = trajectory_ddp_config()
        trajectory = ddp_batch(rank, "trajectory")
        trajectory["A"] = trajectory["A"][..., :cfg.action_dim].contiguous()
        trajectory["action_native_dims"].fill_(8 if rank == 0 else 16)
        trajectory["action_dim_mask"] = eef8_slot_mask(trajectory["action_native_dims"], trajectory["valid"]["A"])
        trajectory["A"].masked_fill_(~trajectory["action_dim_mask"], 0)
        trajectory["task_ids"].fill_(list(TASKS).index("action_policy"))
        trajectory["state"] = torch.zeros(2, cfg.state_dim)
        trajectory["state_mask"] = torch.ones_like(trajectory["state"], dtype=torch.bool)
        encodings = (pre_vqa_batch(trajectory), trajectory)
        batches = ({"domain": "vqa", "items": [{"source": "test-vqa"}]},
                   {"domain": "trajectory", "items": [{"source": "trajectory"}] * 2})
        torch.manual_seed(301)
        initial = MMRiT(MMRiTConfig(image_latent_dim=8, image_grid=2, text_dim=8, text_bottleneck_dim=4,
            hidden_size=16, depth=cfg.depth, text_preamble_depth=1, num_heads=2, head_dim=8, time_tokens=1,
            action_dim=cfg.action_dim, action_mode=cfg.action_mode, state_dim=cfg.state_dim))
        results = []
        for baseline in (True, False):
            model = copy.deepcopy(initial)
            ddp = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters=False,
                        gradient_as_bucket_view=True, bucket_cap_mb=cfg.ddp_bucket_cap_mb)
            ddp.register_comm_hook(None, bf16_compress_hook)
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate,
                                          betas=(.9, cfg.adam_beta2), weight_decay=cfg.weight_decay)
            ema, ema_fast = (copy.deepcopy(model).requires_grad_(False) for _ in range(2))
            torch.manual_seed(601 + rank)
            steps = []
            with contextlib.ExitStack() as stack:
                if baseline:
                    stack.enter_context(mock.patch("juice.training.objectives.loss.caption_objectives",
                        side_effect=lambda device: torch.tensor([list(TASKS).index(task) for task in CAPTION_TASKS],
                                                                device=device)))
                    stack.enter_context(mock.patch("juice.training.objectives.vla.loss_scales",
                        side_effect=lambda device, dtype, *values: torch.tensor(values, device=device, dtype=dtype)))
                for step in range(3):
                    normalizations = start_window_normalizations(encodings, cfg.mixed_domain_cycle, cfg, "cpu")
                    metrics_by_micro, losses, sums, metadata = [], [], {}, None
                    for index, (encoded, batch) in enumerate(zip(encodings, batches)):
                        with ddp.no_sync() if index == 0 else contextlib.nullcontext():
                            loss, metrics = vla_flow_loss(ddp, encoded, cfg,
                                loss_normalization=normalizations.for_microbatch(index))
                            (loss / cfg.grad_accum_steps).backward()
                        if metadata is None:
                            metadata = mixed_metadata(batches, cfg, metrics["loss"])
                        transform = legacy_metrics if baseline else mixed_metrics
                        metrics = transform(metrics, batch, cfg, metadata=metadata[index])
                        losses.append(loss.detach().clone())
                        metrics_by_micro.append({key: value.detach().clone() for key, value in metrics.items()})
                        for key, value in metrics.items():
                            sums[key] = sums.get(key, 0.) + value.float()
                    keys = sorted(sums)
                    logged = torch.stack([sums[key] for key in keys]) / cfg.grad_accum_steps
                    dist.all_reduce(logged)
                    logged /= 2
                    gradients = [parameter.grad.detach().clone() for parameter in model.parameters()]
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm,
                                                          error_if_nonfinite=True)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=False)
                    update_ema(ema, model, cfg.ema_decay)
                    update_ema(ema_fast, model, cfg.ema_fast_decay)
                    steps.append((losses, metrics_by_micro, dict(zip(keys, logged.clone().unbind())), norm, gradients,
                                  copy.deepcopy(model.state_dict()), copy.deepcopy(optimizer.state_dict()),
                                  copy.deepcopy(ema.state_dict()), copy.deepcopy(ema_fast.state_dict()),
                                  torch.random.get_rng_state()))
            results.append(steps)
        torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


class Batch7OptimizationTests(unittest.TestCase):
    def test_two_rank_training_matches_legacy(self):
        with tempfile.TemporaryDirectory() as directory:
            multiprocessing.spawn(batch7_ddp_worker, args=(str(Path(directory) / "rendezvous"),),
                                  nprocs=2, join=True)

    def test_mixed_metadata_uses_one_tensor_and_keeps_values(self):
        cfg = SimpleNamespace(train_datasets=[f"source_{index}" for index in range(20)])
        original = torch.Tensor.new_tensor
        for domain in ("vqa", "trajectory"):
            batch = {"domain": domain, "items": [{"source": "source_0"}, {"source": "source_3"}]}
            metrics = {"loss": torch.tensor(1.25, dtype=torch.float64), "other": torch.tensor(9)}
            calls = []

            def counted(tensor, *args, **kwargs):
                calls.append(args[0])
                return original(tensor, *args, **kwargs)

            with mock.patch.object(torch.Tensor, "new_tensor", counted):
                result = mixed_metrics(metrics, batch, cfg)
            self.assertEqual(len(calls), 1)
            self.assertEqual(result["other"], metrics["other"])
            for name in ("vqa", "trajectory"):
                self.assertEqual(result[f"domain_{name}"].dtype, metrics["loss"].dtype)
                self.assertEqual(result[f"domain_{name}"], float(name == domain))
                self.assertEqual(result[f"loss_{name}"], metrics["loss"] * (name == domain))
            for index in range(20):
                expected = int(domain == "vqa" and index in (0, 3))
                self.assertEqual(result[f"rows_source_source_{index}"], expected)

        batches = [{"domain": domain, "items": [{"source": "source_0"}]}
                   for domain in ("vqa", "trajectory")]
        calls = []
        with mock.patch.object(torch.Tensor, "new_tensor", counted):
            metadata = mixed_metadata(batches, cfg, metrics["loss"])
            results = [mixed_metrics(metrics, batch, cfg, metadata=metadata[index])
                       for index, batch in enumerate(batches)]
        self.assertEqual(len(calls), 1)
        self.assertEqual(results[0]["rows_source_source_0"], 1)
        self.assertEqual(results[1]["rows_source_source_0"], 0)

    def test_loss_constants_are_cached_without_rng_changes(self):
        from juice.training.objectives.loss import caption_objectives
        from juice.training.objectives.vla import CAPTION_TASKS, loss_scales

        device = torch.device("cpu")
        before = torch.random.get_rng_state()
        captions = caption_objectives(device)
        scales = loss_scales(device, torch.float32, 1., .25, 1.)
        self.assertIs(captions, caption_objectives(device))
        self.assertIs(scales, loss_scales(device, torch.float32, 1., .25, 1.))
        torch.testing.assert_close(captions, torch.tensor([list(TASKS).index(task) for task in CAPTION_TASKS]))
        torch.testing.assert_close(scales, torch.tensor([1., .25, 1.]), rtol=0, atol=0)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_t5_prepared_mask_is_limited_to_supported_transformers(self):
        from transformers import T5Config, T5EncoderModel

        model = T5EncoderModel(T5Config(vocab_size=32, d_model=16, d_ff=32, num_layers=1,
                                        num_heads=2, dropout_rate=0.))
        with mock.patch("juice.model.representations._local_dir", return_value=None), \
                mock.patch("juice.model.representations.load_tokenizer"), \
                mock.patch.object(T5EncoderModel, "from_pretrained", return_value=model):
            for version, expected in (("4.46.0", False), ("5.12.0", False), ("5.13.1", True)):
                with mock.patch("transformers.__version__", version):
                    self.assertEqual(T5TextEncoder()._prepared_attention_mask, expected)

    @unittest.skipUnless(Version(transformers_version) >= Version("5.13"), "prepared T5 masks require Transformers 5.13")
    def test_t5_prepared_mask_matches_reference_without_mask_readback(self):
        from transformers import T5Config, T5EncoderModel

        torch.manual_seed(7)
        encoder = T5TextEncoder.__new__(T5TextEncoder)
        torch.nn.Module.__init__(encoder)
        encoder._prepared_attention_mask = True
        encoder.model = T5EncoderModel(T5Config(vocab_size=32, d_model=16, d_ff=32, num_layers=2,
                                                 num_heads=2, dropout_rate=0.)).eval()
        ids = torch.tensor([[2, 3, 1, 0], [3, 4, 5, 1]])
        for enabled in (False, True):
            for valid in (torch.tensor([[True, True, True, False], [True] * 4]),
                          torch.ones_like(ids, dtype=torch.bool), torch.zeros_like(ids, dtype=torch.bool)):
                batch = TextBatch(ids, valid, valid, ~valid, ~valid, valid.sum(-1))
                with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=enabled):
                    expected = encoder.model(input_ids=ids, attention_mask=valid.long()).last_hidden_state / .2
                    with mock.patch.object(encoder.model, "forward", wraps=encoder.model.forward) as call:
                        actual = encoder.encode(batch)
                self.assertEqual(call.call_args.kwargs["attention_mask"].ndim, 4)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        encoder._prepared_attention_mask = False
        with mock.patch.object(encoder.model, "forward", wraps=encoder.model.forward) as call:
            encoder.encode(batch)
        self.assertEqual(call.call_args.kwargs["attention_mask"].ndim, 2)


if __name__ == "__main__":
    unittest.main()
