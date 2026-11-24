"""Action states stay in normalized physical coordinates, including the flow loss.

Adapters only project at the backbone boundary; the MLP cannot collapse a learned
latent target. Dataset-specific normalization must be applied before packing.
"""
from torch import nn

EEF8_SLOT_MASK = "eef8_slot_mask"
EEF8_SLOT_WIDTH = 16
EEF8_NATIVE_WIDTHS = (8, EEF8_SLOT_WIDTH)


def validate_action_padding_mask_mode(mode, cfg):
    if mode not in ("none", EEF8_SLOT_MASK):
        raise ValueError("action_padding_mask_mode must be none or eef8_slot_mask")
    if mode == EEF8_SLOT_MASK and (
            cfg.action_mode != "padded" or cfg.action_dim != EEF8_SLOT_WIDTH
            or cfg.state_dim not in (0, EEF8_SLOT_WIDTH) or cfg.action_normalization != "hwm_affine"):
        raise ValueError("eef8_slot_mask requires padded hwm_affine actions with action_dim=16 and state_dim=0 or 16")


def eef8_slot_mask(native_dims, valid_steps):
    import torch

    fields = torch.arange(EEF8_SLOT_WIDTH, device=valid_steps.device)
    return (fields < native_dims[..., None, None]) & valid_steps[..., None]


class ActionAdapter(nn.Module):
    def __init__(self, action_dim: int, width: int, mode: str = "continuous", hidden_dim: int = 256):
        super().__init__()
        if min(action_dim, width, hidden_dim) <= 0:
            raise ValueError("action dimensions must be positive")
        if mode == "continuous":
            self.encoder = nn.Linear(action_dim, width)
            self.decoder = nn.Linear(width, action_dim)
        elif mode == "mlp":
            self.encoder = nn.Sequential(nn.Linear(action_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, width))
            self.decoder = nn.Sequential(nn.Linear(width, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, action_dim))
        else:
            raise ValueError(f"unknown action adapter {mode!r}")
        self.action_dim = action_dim

    def encode(self, actions):
        if actions.ndim != 3 or actions.shape[-1] != self.action_dim:
            raise ValueError(f"actions must have shape [B, H, {self.action_dim}]")
        return self.encoder(actions)

    def decode(self, tokens):
        return self.decoder(tokens)


class ActionNormalizer:
    """Dynin Eq. (3) robust scaling, without the discrete binning step.

    Fit bounds on training data only (typically motion-channel p01/p99). Keep the
    gripper absolute; pass its calibrated bounds without accumulating deltas.
    Constant channels normalize to zero. Clipping makes inversion lossy outside bounds.
    """
    def __init__(self, lower, upper, eps=1e-6):
        import torch
        self.lower = torch.as_tensor(lower, dtype=torch.float32)
        self.upper = torch.as_tensor(upper, dtype=torch.float32)
        if (self.lower.ndim != 1 or self.lower.numel() == 0 or self.lower.shape != self.upper.shape
                or not torch.isfinite(self.lower).all() or not torch.isfinite(self.upper).all()
                or (self.upper < self.lower).any() or eps <= 0):
            raise ValueError("invalid per-channel action bounds")
        self.eps = eps

    def _bounds(self, x):
        if x.shape[-1] != self.lower.numel():
            raise ValueError("action dimension does not match normalization bounds")
        return self.lower.to(x), self.upper.to(x)

    def normalize(self, x):
        import torch
        lower, upper = self._bounds(x)
        z = (2 * (x - lower) / (upper - lower).clamp_min(self.eps) - 1).clamp(-1, 1)
        return torch.where(upper - lower > self.eps, z, torch.zeros_like(z))

    def denormalize(self, z):
        lower, upper = self._bounds(z)
        return lower + (z.clamp(-1, 1) + 1) * .5 * (upper - lower)


def pad_actions(actions, model_dim):
    """OpenPI-style trailing zero padding; does not change native action semantics."""
    import torch.nn.functional as F
    if actions.ndim < 2 or not 0 < actions.shape[-1] <= model_dim:
        raise ValueError("native action width must be positive and <= model action_dim")
    return F.pad(actions, (0, model_dim - actions.shape[-1]))


def unpad_actions(actions, native_dims):
    """Return a list of per-sample native action tensors (widths may differ)."""
    import torch
    dims = torch.as_tensor(native_dims)
    if (actions.ndim != 3 or dims.shape != (actions.shape[0],) or dims.dtype != torch.long
            or bool(((dims <= 0) | (dims > actions.shape[-1])).any())):
        raise ValueError("native_dims must be long [B] with widths within model action_dim")
    return [action[..., :width] for action, width in zip(actions, dims.tolist())]
