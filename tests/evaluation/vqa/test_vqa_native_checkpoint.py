"""Native V/L checkpoint and joint-QA canvas regressions. Last modified: 2026-11-24."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from PIL import Image
import torch

from juice.model.backbone import MMRiT, MMRiTConfig
from juice.model.export import trainer_release_config
from juice.model.inference import CheckpointPolicy
from juice.model.pipeline import JuicePipeline
from juice.model import sampling
from juice.training.checkpoint import checkpoint_payload, save_checkpoint
from juice.training.config import TrainConfig


class FixtureText(torch.nn.Module):
    def __init__(self, canvas):
        super().__init__()
        self.canvas = canvas

    def tokenizer(self, text, **kwargs):
        return {"input_ids": [2, 3]}

    def encode(self, batch, dtype):
        self.last_batch = batch
        return torch.zeros((*batch.ids.shape, 8), dtype=dtype, device=batch.ids.device)

    def decode(self, ids):
        return "blue" if ids else ""


class FixtureImage(torch.nn.Module):
    def forward(self, image):
        return torch.zeros(len(image), 4, 8, device=image.device)


class FixtureHead(torch.nn.Module):
    def forward(self, states):
        logits = torch.zeros((*states.shape[:2], 4), device=states.device)
        logits[..., 1] = 1.
        logits[:, 2, 2] = 2.
        return logits


class NativeCheckpointTest(unittest.TestCase):
    def setUp(self):
        self.architecture = MMRiTConfig(image_latent_dim=8, image_grid=2, text_dim=8,
                                       text_bottleneck_dim=8, hidden_size=16, depth=1,
                                       text_preamble_depth=1, num_heads=2, head_dim=8, time_tokens=1)

    def test_pure_vl_roundtrip_uses_real_backbone_and_joint_sampler(self):
        model = MMRiT(self.architecture)
        config = TrainConfig(run_name="fixture")
        optimizer = torch.optim.AdamW(model.parameters())
        payload = checkpoint_payload(config, model, model, model, optimizer, 1)
        self.assertEqual(payload["objective_names"], [])
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch("juice.model.inference.build_image_encoder", return_value=FixtureImage()), \
                mock.patch("juice.model.inference.T5TextEncoder", side_effect=FixtureText), \
                mock.patch("juice.model.inference.ParallelTextHead.from_folder", return_value=FixtureHead()):
            path = Path(folder) / "native.pt"
            save_checkpoint(payload, path)
            policy = CheckpointPolicy.from_checkpoint(path, device="cpu", steps=2, weights="ema_fast",
                                                      text_head="fixture")
            self.assertEqual(policy.model.cfg.action_dim, 0)
            self.assertEqual(policy.vqa_metadata["protocol"], "juice_pre_joint_qa_v1")
            with Image.new("RGB", (4, 4)) as image:
                self.assertEqual(policy.answer([image], ["Color?"]), ["blue"])
                batches = []
                draws = []
                original_noise = sampling._noise

                def record_noise(shape, scale, generator, device):
                    draw = original_noise(shape, scale, generator, device)
                    draws.append((draw, scale))
                    return draw

                with policy.model.register_forward_pre_hook(lambda module, args: batches.append(len(args[0]))), \
                        mock.patch.object(sampling, "_noise", side_effect=record_noise):
                    self.assertEqual(policy.answer([image] * 4, ["Color?"] * 4, question_seeds=[4, 8, 15, 16]),
                                     ["blue"] * 4)
                    self.assertTrue(batches)
                    self.assertEqual(set(batches), {4})
                    self.assertEqual(len(draws), 4)
                    for index, seed in enumerate((4, 8, 15, 16)):
                        generator = torch.Generator().manual_seed(seed)
                        for draw, scale in draws:
                            single = original_noise((1, *draw.shape[1:]), scale, generator, draw.device)
                            self.assertTrue(torch.equal(draw[index:index + 1], single))
            with self.assertRaisesRegex(ValueError, "no action branch"):
                policy.predict_action([])
            policy.config.text_canvas = 64
            with Image.new("RGB", (4, 4)) as image:
                details = []
                self.assertEqual(policy.answer([image], ["Color?"], eval_text_canvas=256, diagnostics=details), ["blue"])
                self.assertEqual(details[0]["state_shape"], [256, 8])

    def test_vla_still_rejects_missing_objective_order_and_embedding_weights(self):
        model = MMRiT(replace(self.architecture, action_dim=4, use_objective_embedding=True))
        config = TrainConfig(run_name="fixture", action_dim=4)
        payload = checkpoint_payload(config, model, model, model, torch.optim.AdamW(model.parameters()), 1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "native.pt"
            save_checkpoint({**payload, "objective_names": []}, path)
            with self.assertRaisesRegex(ValueError, "objective order"):
                CheckpointPolicy.from_checkpoint(path, device="cpu", weights="model")
            missing = dict(payload["model"])
            missing.pop("objective_embed.weight")
            save_checkpoint({**payload, "model": missing}, path)
            with self.assertRaisesRegex(RuntimeError, "objective_embed.weight"):
                CheckpointPolicy.from_checkpoint(path, device="cpu", weights="model")

    def test_joint_qa_reserves_full_window_and_uses_same_canvas_for_all_masks(self):
        encoder = FixtureText(64)
        pipe = JuicePipeline.from_components(MMRiT(self.architecture), FixtureImage(), encoder, FixtureHead(),
                                             flow={"t_shift": 1., "noise_scale": 1., "text_noise_scale": 2.,
                                                   "text_t_shift": 1.},
                                             defaults={"answer": {"answer_window": 12, "steps": 1,
                                                                  "cfg_scale": 1., "precision": "fp32"}})
        pixels = torch.zeros(1, 3, 224, 224, dtype=torch.uint8)
        with self.assertRaisesRegex(ValueError, r"require 759 tokens, but canvas has 758"):
            pipe.answer_states(pixels, [[2] * 747], torch.Generator(), eval_text_canvas=758)
        with mock.patch("juice.model.pipeline.sample_joint", wraps=sampling.sample_joint) as sample:
            states = pipe.answer_states(pixels, [[2] * 747], torch.Generator(), eval_text_canvas=768)
        self.assertEqual(states.shape, (1, 768, 8))
        self.assertEqual(encoder.last_batch.valid[0].sum().item(), 748)
        self.assertEqual(encoder.last_batch.ids[0, 747].item(), 1)
        self.assertEqual(sample.call_args.kwargs["txt_key_mask"][0].sum().item(), 759)
        self.assertEqual((~sample.call_args.kwargs["txt_known"][0]).nonzero().flatten().tolist(), list(range(747, 759)))
        with self.assertRaisesRegex(ValueError, "require 129 tokens"):
            pipe.answer_states(pixels, [[2] * 117], torch.Generator(), eval_text_canvas=128)
        legacy = pipe.answer_states(pixels, [[2] * 117], torch.Generator())
        self.assertEqual(legacy.shape, (1, 128, 8))

    def test_release_preserves_non128_training_canvas_metadata(self):
        from safetensors.torch import save_file

        config = TrainConfig(run_name="fixture", text_canvas=64)
        document = trainer_release_config(config.to_dict(), self.architecture.to_dict(), "default")
        self.assertEqual(document["text_canvas"], 64)
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch("juice.model.pipeline.T5TextEncoder", return_value=FixtureText(128)):
            path = Path(folder)
            (path / "config.json").write_text(json.dumps(document))
            save_file(MMRiT(self.architecture).state_dict(), str(path / "model.safetensors"))
            self.assertEqual(JuicePipeline.from_pretrained(path, device="cpu").config["text_canvas"], 64)
