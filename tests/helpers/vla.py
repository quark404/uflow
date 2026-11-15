"""Small CPU models, encoded batches and cached records for V/L/A tests."""

from types import SimpleNamespace

import torch

from juice.model.backbone import MMRiT, MMRiTConfig
from juice.training.objectives.vla import TASKS


def model(mode="continuous", enabled=True):
    return MMRiT(MMRiTConfig(image_latent_dim=8, image_grid=2, text_dim=8,
        text_bottleneck_dim=4, hidden_size=16, depth=1, text_preamble_depth=1,
        num_heads=2, head_dim=8, time_tokens=1, action_dim=3 if enabled else 0, action_adapter=mode,
        num_objectives=len(TASKS)))


def batch():
    encoded = {"V": torch.randn(2, 4, 8), "L": torch.randn(2, 6, 8), "A": torch.randn(2, 5, 3),
               "current_vision": torch.randn(2, 4, 8), "instruction": torch.randn(2, 6, 8)}
    encoded["valid"] = {modality: torch.ones(values.shape[:2], dtype=torch.bool)
                        for modality, values in encoded.items() if modality in "VLA"}
    encoded["present"] = {modality: torch.ones(2, dtype=torch.bool) for modality in "VLA"}
    encoded["instruction_mask"] = torch.ones(2, 6, dtype=torch.bool)
    encoded["current_vision_mask"] = torch.ones(2, 4, dtype=torch.bool)
    encoded["goal_vision"] = torch.randn(2, 4, 8)
    encoded["goal_present"] = torch.ones(2, dtype=torch.bool)
    encoded["goal_valid"] = torch.ones(2, 4, dtype=torch.bool)
    return encoded


def config(task):
    return SimpleNamespace(vla_tasks={task: 1.}, language_protocol="separate_v1", noise_scale=1., text_noise_scale=2.,
                           action_noise_scale=1., lambda_img=1., lambda_txt=.25, lambda_action=1.,
                           t_lognorm_mu=0., t_lognorm_sigma=1., t_shift=8.485,
                           text_t_mu=-1.5, text_t_sigma=.8, text_t_shift=1.,
                           action_t_mu=0., action_t_sigma=1., action_t_shift=1.)


def record():
    return {"current_vision": torch.zeros(256, 1152), "instruction": torch.zeros(8, 512),
        "instruction_mask": torch.tensor([1, 1, 0, 0, 0, 0, 0, 0]), "action": torch.zeros(4, 3)}
