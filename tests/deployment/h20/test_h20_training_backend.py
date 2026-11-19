"""H20 training backend configuration checks. Last modified: 2026-11-19."""

import contextlib
import copy
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from juice.model.backbone import MMRiT, MMRiTConfig, attention
from juice.training.config import TrainConfig
from juice.training.engine import build_model, wrap_distributed_model


ROOT = Path(__file__).resolve().parents[3]


class TrainingBackendTest(unittest.TestCase):
    def test_local_h20_launcher_defaults_to_accum2(self):
        script = (ROOT / "deployment/H20/scripts/run_robotwin2_local.sh").read_text()
        self.assertIn('grad_accum_steps="${UFLOW_ACCUM:-2}"', script)
        self.assertIn('micro_batch_size="${UFLOW_MICRO:-64}"', script)
        self.assertIn('deployment.H20.submit.launcher', script)

    def test_h20_configs_and_generic_defaults(self):
        generic = TrainConfig(run_name="generic")
        self.assertEqual((generic.mmrit_sdpa_backend, generic.ddp_bucket_cap_mb), ("auto", None))
        self.assertFalse(generic.mixed_merge_vision)
        for path in ("deployment/H20/configs/local_1b_bucket.yaml",
                     "deployment/H20/configs/mixed_vqa_abc130k_h20_32gpu.yaml"):
            cfg = TrainConfig.from_yaml(ROOT / path)
            self.assertEqual((cfg.mmrit_sdpa_backend, cfg.ddp_bucket_cap_mb), ("cudnn", 100))
            self.assertEqual(cfg.to_dict()["mmrit_sdpa_backend"], "cudnn")
        local = TrainConfig.from_yaml(ROOT / "deployment/H20/configs/local_1b_bucket.yaml")
        self.assertTrue(local.mixed_merge_vision)
        self.assertEqual((local.micro_batch_size, local.grad_accum_steps, local.batch_size, local.num_steps),
                         (64, 4, 512, 200))
        cluster = TrainConfig.from_yaml(ROOT / "deployment/H20/configs/mixed_vqa_abc130k_h20_32gpu.yaml")
        self.assertFalse(cluster.mixed_merge_vision)

    def test_invalid_config(self):
        for values in ({"mmrit_sdpa_backend": "invalid"}, {"ddp_bucket_cap_mb": 0},
                       {"ddp_bucket_cap_mb": True}, {"ddp_bucket_cap_mb": float("inf")}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                TrainConfig(run_name="invalid", **values)

    def test_model_backend_is_runtime_only_and_checkpoint_compatible(self):
        cfg = TrainConfig(run_name="test", hidden_size=32, depth=1, num_heads=2, head_dim=16,
                          mmrit_sdpa_backend="cudnn")
        model = build_model(cfg)
        self.assertTrue(all(block.sdpa_backend == "cudnn" for block in [*model.txt_blocks, *model.blocks]))
        restored = MMRiT(MMRiTConfig(**model.cfg.to_dict()))
        restored.load_state_dict(model.state_dict(), strict=True)
        self.assertTrue(all(block.sdpa_backend == "auto" for block in [*restored.txt_blocks, *restored.blocks]))

    def test_mask_and_scale_unchanged_under_cudnn_context(self):
        torch.manual_seed(1)
        q, k, v = (torch.randn(2, 2, 4, 8, requires_grad=True) for _ in range(3))
        bias = torch.tensor([[[[0., 0., 0., float("-inf")]]]]).expand(2, -1, -1, -1)
        expected = attention(q, k, v, 8, "sdpa", bias)
        with patch("torch.nn.attention.sdpa_kernel", return_value=contextlib.nullcontext()) as backend:
            actual = attention(q, k, v, 8, "sdpa", bias, "cudnn")
        backend.assert_called_once_with(torch.nn.attention.SDPBackend.CUDNN_ATTENTION)
        torch.testing.assert_close(actual, expected)
        expected_grad = torch.autograd.grad(expected.sum(), (q, k, v), retain_graph=True)
        actual_grad = torch.autograd.grad(actual.sum(), (q, k, v))
        for actual_item, expected_item in zip(actual_grad, expected_grad):
            torch.testing.assert_close(actual_item, expected_item)

    def test_ddp_receives_bucket_size(self):
        cfg = TrainConfig(run_name="test", ddp_bucket_cap_mb=100, ddp_gradient_as_bucket_view=True)
        model = torch.nn.Linear(2, 2)
        with patch("torch.nn.parallel.DistributedDataParallel") as ddp:
            wrap_distributed_model(model, cfg, 1)
        ddp.assert_called_once_with(model, device_ids=[1], gradient_as_bucket_view=True,
                                    find_unused_parameters=False, bucket_cap_mb=100)

    @unittest.skipUnless(os.environ.get("UFLOW_RUN_CUDNN_TEST") == "1", "opt-in CUDA test")
    def test_cuda_model_forward_and_gradient(self):
        torch.manual_seed(42)
        architecture = MMRiTConfig(image_latent_dim=32, image_grid=16, text_dim=32, text_bottleneck_dim=16,
                                   hidden_size=64, depth=1, text_preamble_depth=1, num_heads=1, head_dim=64,
                                   action_dim=32)
        reference = MMRiT(architecture).cuda()
        candidate = copy.deepcopy(reference)
        for block in [*candidate.txt_blocks, *candidate.blocks]:
            block.sdpa_backend = "cudnn"
        image = torch.randn(2, 256, 32, device="cuda")
        text = torch.randn(2, 128, 32, device="cuda")
        action = torch.randn(2, 16, 32, device="cuda")
        times = torch.rand(2, device="cuda")
        mask = torch.arange(128, device="cuda")[None, :] < torch.tensor([40, 100], device="cuda")[:, None]
        for trajectory in (False, True):
            outputs = []
            gradients = []
            for model in (reference, candidate):
                model.zero_grad(set_to_none=True)
                kwargs = {"action": action, "t_action": times} if trajectory else {"image_text": True}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    result = model(image, times, text, times, txt_key_mask=mask, **kwargs)
                    loss = sum(output.float().square().mean() for output in result)
                loss.backward()
                outputs.append(torch.cat([output.detach().float().flatten() for output in result]))
                gradients.append(torch.cat([parameter.grad.detach().float().flatten()
                                            for parameter in model.parameters() if parameter.grad is not None]))
            for first, second in zip((outputs[0], gradients[0]), (outputs[1], gradients[1])):
                relative_rmse = (first - second).norm() / first.norm().clamp_min(1e-12)
                self.assertLess(relative_rmse.item(), 0.02)


if __name__ == "__main__":
    unittest.main()
