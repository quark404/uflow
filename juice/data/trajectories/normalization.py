"""Versioned raw-to-model policies, independent of task construction and HWM imports."""

from typing import Protocol
from copy import deepcopy

import numpy as np


HWM_ABC130K_MIN_MAX = {
    "mode": "hwm_affine",
    "provenance": {
        "repository": "hwm",
        "commit": "6330da1f47b7521aab7cad7d24a9a5c22c6a8801",
        "config": "starVLA/config/holobrain_data_configs/config_abc130k_dataset.py",
        "setting": "abc130k_dual_arm",
        "normalization_method": "min_max",
        "formula": "(action - shift) / scale; no clipping",
    },
    "fields": [f"{arm}_{field}" for arm in ("left", "right")
               for field in [*(f"joint_{number}" for number in range(1, 7)), "gripper"]],
    "semantics": "absolute_observed_joint_target_with_master_gripper",
    "scale": [0.352101557, 0.475206616, 0.476462012, 0.536535479, 0.421533844, 0.523023279, 0.406151585,
              0.368711112, 0.450517247, 0.479298040, 0.506920394, 0.433787882, 0.516657226, 0.378533170],
    "shift": [-0.456893168, 1.345365714, 1.053014417, -0.231537762, 0.137028558, -0.413514429, 0.460548091,
              0.511299894, 1.446781509, 1.138074794, -0.265883101, -0.122359766, 0.309457587, 0.413475551],
}


def resolve_normalization(config):
    if not isinstance(config, dict) or config.get("mode") == "deferred":
        raise ValueError("trajectory normalization is deferred; select an explicit policy")
    if "profile" in config:
        if (set(config) != {"mode", "profile"} or config["mode"] != "hwm_affine"
                or config["profile"] != "abc130k_hwm_min_max"):
            raise ValueError("unknown or overridden immutable normalization profile")
        return deepcopy(HWM_ABC130K_MIN_MAX)
    resolved = deepcopy(config)
    resolved.setdefault("mode", "bounded")
    if resolved["mode"] not in ("bounded", "hwm_affine") or not resolved.get("provenance"):
        raise ValueError("normalization requires a supported mode and versioned provenance")
    return resolved


def normalization_parameters(config):
    import torch

    resolved = resolve_normalization(config)
    if resolved["mode"] == "hwm_affine":
        if "scale" not in resolved or "shift" not in resolved or not resolved.get("fields") or not resolved.get("semantics"):
            raise ValueError("HWM affine normalization requires scale, shift, fields and semantics")
        scale = torch.as_tensor(resolved["scale"], dtype=torch.float32)
        shift = torch.as_tensor(resolved["shift"], dtype=torch.float32)
    else:
        if "lower" not in resolved or "upper" not in resolved:
            raise ValueError("normalization needs lower and upper bounds")
        lower = torch.as_tensor(resolved["lower"], dtype=torch.float32)
        upper = torch.as_tensor(resolved["upper"], dtype=torch.float32)
        if lower.shape != upper.shape or not (upper > lower).all():
            raise ValueError("normalization bounds must be strictly increasing")
        scale, shift = (upper - lower) / 2, (upper + lower) / 2
    if (scale.ndim != 1 or not scale.numel() or shift.shape != scale.shape
            or not torch.isfinite(scale).all() or not torch.isfinite(shift).all() or (scale == 0).any()):
        raise ValueError("normalization scale/shift must be finite vectors with nonzero scale")
    if resolved["mode"] == "hwm_affine" and (len(resolved["fields"]) != scale.numel()
            or len(set(resolved["fields"])) != scale.numel()):
        raise ValueError("normalization fields must match the scale/shift width without duplicates")
    return resolved, scale, shift


def validate_normalization_contract(config, expected_mode, fields=None, semantics=None):
    resolved, scale, shift = normalization_parameters(config)
    if resolved["mode"] != expected_mode:
        raise ValueError("source normalization mode disagrees with action_normalization")
    if resolved["mode"] == "hwm_affine":
        if fields is not None and tuple(resolved["fields"]) != tuple(fields):
            raise ValueError("normalization fields disagree with native action order")
        if semantics is not None and resolved["semantics"] != semantics:
            raise ValueError("normalization action semantics mismatch")
    return resolved, scale, shift


def normalize_action(action, mask, config):
    import torch

    if action.ndim != 2 or mask.shape != action.shape or mask.dtype != torch.bool:
        raise ValueError("action and bool mask must have matching [H,D] shapes")
    resolved, scale, shift = normalization_parameters(config)
    if action.shape[-1:] != scale.shape:
        raise ValueError("normalization width does not match native action fields")
    scale, shift = scale.to(action.device), shift.to(action.device)
    if not torch.isfinite(action[mask]).all():
        raise ValueError("valid action must be finite")
    if resolved["mode"] == "bounded":
        lower, upper = shift - scale, shift + scale
        if ((action < lower - 1e-6) | (action > upper + 1e-6))[mask].any():
            raise ValueError("valid action outside declared bounds; do not silently clip or fit on validation data")
    normalized = (torch.where(mask, action, shift) - shift) / scale
    if resolved["mode"] == "bounded":
        normalized = normalized.clamp(-1, 1)
    if not torch.isfinite(normalized[mask]).all():
        raise ValueError("normalization produced nonfinite valid values")
    return torch.where(mask, normalized, 0)


def denormalize_action(action, config):
    import torch

    resolved, scale, shift = normalization_parameters(config)
    if action.shape[-1:] != scale.shape or not torch.isfinite(action).all():
        raise ValueError("invalid normalized native action")
    values = action.clamp(-1, 1) if resolved["mode"] == "bounded" else action
    return values * scale.to(action.device) + shift.to(action.device)


class ActionNormalizer(Protocol):
    def __call__(self, values: np.ndarray, valid: np.ndarray, *, fields: tuple[str, ...],
                 semantics: str, source: str, metadata: dict, config: dict) -> np.ndarray: ...


NORMALIZERS: dict[str, ActionNormalizer] = {}


def register_action_normalizer(name, normalizer):
    if not name or name == "deferred" or name in NORMALIZERS or not callable(normalizer):
        raise ValueError("normalizer needs a distinct name and a callable implementation")
    NORMALIZERS[name] = normalizer


def normalize_episode_actions(episode, config):
    if (config or {}).get("mode") == "hwm_affine":
        import torch

        validate_normalization_contract(config, "hwm_affine", episode.action_fields, episode.action_semantics)
        return normalize_action(torch.from_numpy(episode.action_targets.copy()),
                                torch.from_numpy(episode.action_valid.copy()), config).numpy()
    mode = (config or {}).get("mode", "deferred")
    if mode == "deferred":
        raise ValueError("action normalization is deferred; select an explicit per-source policy before training")
    if mode not in NORMALIZERS:
        raise ValueError(f"unregistered action normalizer: {mode}")
    if not config.get("provenance"):
        raise ValueError("normalization requires versioned provenance")
    values = NORMALIZERS[mode](episode.action_targets.copy(), episode.action_valid.copy(),
                              fields=episode.action_fields, semantics=episode.action_semantics,
                              source=episode.ref.source, metadata=deepcopy(episode.metadata), config=deepcopy(config))
    values = np.asarray(values, dtype=np.float32)
    if values.shape != episode.action_targets.shape or not np.isfinite(values[episode.action_valid]).all():
        raise ValueError("normalizer changed action shape or produced nonfinite valid values")
    return np.where(episode.action_valid, values, 0)
