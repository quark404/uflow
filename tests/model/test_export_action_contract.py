"""Regression coverage for the Action model release boundary.

Last modified: 2026-11-24
"""

import json
from pathlib import Path
import tempfile
import unittest

import torch

from juice.model.backbone import MMRiT, MMRiTConfig
from juice.model.export import export


class ExportActionContractTests(unittest.TestCase):
    def test_action_checkpoint_requires_explicit_vqa_only(self):
        architecture = MMRiTConfig(image_latent_dim=8, image_grid=2, text_dim=8, text_bottleneck_dim=4,
                                   hidden_size=32, depth=1, text_preamble_depth=1, num_heads=2,
                                   head_dim=16, action_dim=4)
        model = MMRiT(architecture)
        config = {"image_space": "siglip2", "t_shift": 1, "text_t_shift": 1, "noise_scale": 1, "text_noise_scale": 1}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint, output = root / "input.pt", root / "release"
            torch.save({"architecture": architecture.to_dict(), "config": config, "model": model.state_dict()}, checkpoint)
            with self.assertRaisesRegex(ValueError, r"native \.pt.*--vqa-only"):
                export(checkpoint, "model", output, "default")
            self.assertFalse(output.exists())
            export(checkpoint, "model", output, "default", vqa_only=True)
            self.assertIs(json.loads((output / "config.json").read_text())["action_contract_supported"], False)
