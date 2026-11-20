"""Orthogonal horizon DCT with train-fitted, channel-pooled spectral scales."""

import math

import torch


def _basis(action):
    horizon = action.shape[1]
    position = torch.arange(horizon, device=action.device, dtype=torch.float32)
    frequency = position[:, None]
    basis = torch.cos((math.pi / horizon) * frequency * (position[None] + 0.5))
    factors = torch.full((horizon,), math.sqrt(2 / horizon), device=action.device)
    factors[0] = math.sqrt(1 / horizon)
    return basis * factors[:, None]


def action_channel_mask(enc, mode):
    action = enc["A"]
    if mode == "heterogeneous":
        return enc["action_dim_mask"].any(dim=1, keepdim=True).expand_as(action)
    if mode == "padded":
        dims = torch.arange(action.shape[-1], device=action.device)
        return (dims[None, None] < enc["action_native_dims"][:, None, None]).expand_as(action)
    return torch.ones_like(action, dtype=torch.bool)


def action_to_frequency(action, valid, scales):
    action = torch.where(valid, action.float(), 0)
    coefficients = torch.einsum("kh,bhd->bkd", _basis(action), action)
    scale = torch.as_tensor(scales, device=action.device, dtype=coefficients.dtype)[None, :, None]
    channels = valid.any(dim=1, keepdim=True)
    return torch.where(channels, coefficients / scale, 0)


def action_from_frequency(action, valid, scales):
    scale = torch.as_tensor(scales, device=action.device, dtype=torch.float32)[None, :, None]
    restored = torch.einsum("kh,bkd->bhd", _basis(action), action.float() * scale)
    return torch.where(valid, restored, 0)
