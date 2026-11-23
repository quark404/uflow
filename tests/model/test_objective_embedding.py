"""Objective embedding and historical checkpoint contracts.

Last modified: 2026-11-23
"""
import unittest

import torch

from juice.model.backbone import MMRiT, MMRiTConfig


class ObjectiveEmbeddingTest(unittest.TestCase):
    def test_default_ignores_objective_and_legacy_weights_round_trip(self):
        parameters = dict(image_latent_dim=8, image_grid=2, text_dim=8,
                          text_bottleneck_dim=4, hidden_size=16, depth=1,
                          text_preamble_depth=1, num_heads=2, head_dim=8,
                          time_tokens=1, action_dim=3)
        default = MMRiT(MMRiTConfig(**parameters))
        self.assertFalse(hasattr(default, "objective_embed"))
        image, text, action = torch.randn(2, 4, 8), torch.randn(2, 4, 8), torch.randn(2, 3, 3)
        time = torch.full((2,), 0.5)
        def forward(model, objective):
            return model(image, time, text, time, action=action, t_action=time,
                         objective=torch.full((2,), objective, dtype=torch.long))
        for first, second in zip(forward(default, 0), forward(default, 1)):
            torch.testing.assert_close(first, second, rtol=0, atol=0)

        source = MMRiT(MMRiTConfig(**parameters, use_objective_embedding=True))
        with torch.no_grad():
            source.objective_embed.weight[0].zero_()
            source.objective_embed.weight[1].fill_(2)
        self.assertTrue(any(not torch.equal(first, second)
                            for first, second in zip(forward(source, 0), forward(source, 1))))
        legacy = source.cfg.to_dict()
        del legacy["use_objective_embedding"]
        legacy["use_task_embedding"] = True
        restored = MMRiT(MMRiTConfig.from_checkpoint(legacy, source.state_dict()))
        restored.load_state_dict(source.state_dict(), strict=True)
        for first, second in zip(forward(source, 1), forward(restored, 1)):
            torch.testing.assert_close(first, second, rtol=0, atol=0)
        del legacy["use_task_embedding"]
        self.assertTrue(MMRiTConfig.from_checkpoint(legacy, source.state_dict()).use_objective_embedding)


if __name__ == "__main__":
    unittest.main()
