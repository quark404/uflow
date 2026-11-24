"""Weight loading, resume compatibility and atomic checkpoint retention."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import torch

from juice.training.config import TrainConfig


def load_weights(path: str | Path) -> dict[str, torch.Tensor]:
    """Read model weights from an export directory, safetensors or a checkpoint."""
    path = Path(path)
    if path.is_dir():
        path = path / "model.safetensors"
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path))
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)["model"]


def resolve_checkpoint_model_config(cfg: TrainConfig, architecture: dict, state_dict=None) -> TrainConfig:
    """Inherit the checkpoint's objective table and embedding without changing either."""
    from juice.model.backbone import MMRiTConfig

    checkpoint_config = MMRiTConfig.from_checkpoint(architecture, state_dict)
    enabled, count = checkpoint_config.use_objective_embedding, checkpoint_config.num_objectives
    if cfg.use_objective_embedding and not enabled:
        raise ValueError("checkpoint use_objective_embedding mismatch; posttraining and resume must preserve it")
    if cfg.num_objectives is not None and cfg.num_objectives != count:
        raise ValueError("checkpoint num_objectives mismatch; posttraining and resume must preserve it")
    return replace(cfg, use_objective_embedding=enabled, num_objectives=count)


def load_posttrain_weights(model, cfg, normalization_contract, path, *, payload=None):
    """Initialize every model parameter from the checkpoint's raw weights."""
    from juice.model.action_schema import check_action_checkpoint
    from juice.training.objectives.vla import TASKS

    if payload is None:
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    saved = payload["config"]
    keys = ("action_dim", "state_dim", "action_horizon", "language_protocol",
            "image_space", "image_size", "text_canvas")
    mismatches = [key for key in keys if saved.get(key) != getattr(cfg, key)]
    if mismatches:
        raise ValueError(f"posttrain checkpoint config mismatch: {', '.join(mismatches)}")
    check_action_checkpoint(model.cfg, payload["architecture"], payload["model"])
    if payload["objective_names"] != list(TASKS)[:getattr(model.cfg, "num_objectives", 12)]:
        raise ValueError("posttrain checkpoint objective_names mismatch")

    def representations(contracts):
        return {(item["representations"]["action"], item["representations"]["state"])
                for item in contracts.values()}

    if not getattr(cfg, "image_text_only_training", False):
        source_representations = representations(payload["trajectory_normalization"])
        target_representations = representations(normalization_contract)
        if not source_representations or not target_representations or not target_representations <= source_representations:
            raise ValueError("posttrain checkpoint action/state representation mismatch")
    model.load_state_dict(payload["model"], strict=True)


def load_backbone_weights(model, weights):
    """Reuse V/L weights while reinitializing schema-specific Action weights."""
    def action_key(key):
        return key.startswith(("action.", "act_", "state_projection.")) or ".act_" in key

    selected = {key: value for key, value in weights.items() if not action_key(key)}
    if ("objective_embed.weight" in selected and (not hasattr(model, "objective_embed")
            or selected["objective_embed.weight"].shape != model.objective_embed.weight.shape)):
        selected.pop("objective_embed.weight")
    missing, unexpected = model.load_state_dict(selected, strict=False)
    allowed = lambda key: action_key(key) or key.startswith(("visual_role.", "language_role.", "objective_embed."))
    if unexpected or any(not allowed(key) for key in missing):
        raise ValueError(f"incompatible backbone: missing={missing}, unexpected={unexpected}")


def loss_reduction_name(cfg: TrainConfig) -> str:
    if cfg.mixed_training and cfg.language_protocol == "pre":
        return "pre_vl_micro_trajectory_window_v1"
    return "domain_window_v1" if cfg.mixed_training else "micro_v1"


def check_loss_reduction(cfg: TrainConfig, payload: dict) -> None:
    saved = payload.get("config", {})
    if saved.get("action_padding_mask_mode", "none") != getattr(cfg, "action_padding_mask_mode", "none"):
        raise ValueError("checkpoint action_padding_mask_mode mismatch; resume must preserve it")
    if saved.get("action_prediction_target", "x") != getattr(cfg, "action_prediction_target", "x"):
        raise ValueError("checkpoint action_prediction_target mismatch; resume must preserve it")
    if saved.get("action_dim", 0) and saved.get("language_protocol", "separate_v1") != cfg.language_protocol:
        raise ValueError("checkpoint language protocol mismatch; the old separate QA model needs a new training run")
    if payload.get("loss_reduction", "micro_v1") != loss_reduction_name(cfg):
        raise ValueError("checkpoint loss reduction mismatch; old micro-mean training cannot be resumed as domain-window training")


def check_trajectory_resume(cfg: TrainConfig, payload: dict, normalization_contract: dict) -> None:
    from juice.utils.mosaic import source_camera_contract

    saved = payload.get("config", {})
    current = {key: getattr(cfg, key) for key in ("camera_layout", "cameras", "source_camera_layouts")
               if hasattr(cfg, key)}
    if any(source_camera_contract(saved, name) != source_camera_contract(current, name)
           for name in (normalization_contract or {None: None})):
        raise ValueError("checkpoint camera layout/order mismatch; resume requires the recorded camera contract")
    if saved.get("state_dim", 0) != getattr(cfg, "state_dim", 0):
        raise ValueError("checkpoint state_dim mismatch; state conditioning requires explicit backbone migration")
    if cfg.action_normalization == "hwm_affine" or "trajectory_normalization" in payload:
        if payload.get("trajectory_normalization") != normalization_contract:
            raise ValueError("checkpoint trajectory normalization profile/table mismatch")
    def is_hwm_ego(item):
        provenance = item.get("provenance")
        conversion = provenance.get("action_conversion") if isinstance(provenance, dict) else None
        return isinstance(conversion, dict) and conversion.get("type") == "hwm_piper_ego_v1"

    if any(is_hwm_ego(item) for item in normalization_contract.values()):
        if (not isinstance(saved, dict) or type(saved.get("action_horizon")) is not int
                or saved["action_horizon"] != cfg.action_horizon):
            raise ValueError("HWM ego checkpoint action_horizon mismatch; resume requires the recorded action_horizon")


def checkpoint_payload(cfg: TrainConfig, model, ema, ema_fast, opt, step: int, *, trajectory_normalization=None) -> dict:
    from juice.training.objectives.vla import TASKS
    from juice.dataloader.trajectory.loader import validate_training_sources

    return {
        "model": model.state_dict(), "ema": ema.state_dict(), "ema_fast": ema_fast.state_dict(),
        "optimizer": opt.state_dict(), "step": step, "config": cfg.to_dict(),
        "architecture": model.cfg.to_dict(),
        "loss_reduction": loss_reduction_name(cfg),
        "objective_names": list(TASKS)[:model.cfg.num_objectives] if cfg.action_dim else [],
        "trajectory_normalization": validate_training_sources(cfg.trajectory_config, cfg.action_normalization)
            if cfg.trajectory_config else trajectory_normalization or {},
    }


def save_checkpoint(payload: dict, path: Path) -> None:
    """Replace the destination only after a complete write; discard partial files."""
    temporary = path.with_suffix(".tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def prune_checkpoints(directory: Path, keep: int, milestones: list[int]) -> None:
    rolling = sorted(path for path in directory.glob("checkpoint_*.pt")
                     if int(path.stem.split("_")[1]) not in milestones)
    for old in rolling[:-keep]:
        old.unlink()
