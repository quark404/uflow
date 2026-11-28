"""Frozen-feature training records with optional clean observed-state conditioning.

Manifests contain paths to torch.save dictionaries, one window per file. Only
weights_only=True deserialization is used. Encoders run independently per variable
group upstream; never encode instruction + target plan as a single T5 sequence.
"""
from pathlib import Path
import random
import torch
from torch.utils.data import DataLoader, IterableDataset
from juice.model.action import EEF8_NATIVE_WIDTHS, EEF8_SLOT_MASK, eef8_slot_mask
from juice.model.representations import IMAGE_SPACES
from juice.dataloader.vqa.webdataset import read_manifest, balanced_slot_assignment


def prepare_record(record, cfg, *, _known_finite=(), _zero_features=None, _trajectory_source=None):
    zero_features = _zero_features or {}
    dims = {"V": (256, IMAGE_SPACES[cfg.image_space].latent_dim),
            "L": (cfg.text_canvas, 512), "A": (cfg.action_horizon, cfg.action_dim)}
    out = {}
    state_dim = getattr(cfg, "state_dim", 0)
    if state_dim:
        state = torch.as_tensor(record.get("state", torch.empty(0)), dtype=torch.float32)
        mask = torch.as_tensor(record.get("state_mask", torch.ones_like(state, dtype=torch.bool)), dtype=torch.bool)
        if (state.ndim != 1 or state.numel() > state_dim or mask.shape != state.shape
                or not torch.isfinite(state[mask]).all()):
            raise ValueError("state must be finite observed [D] with a matching field mask and D <= state_dim")
        out["state"] = torch.zeros(state_dim)
        out["state_mask"] = torch.zeros(state_dim, dtype=torch.bool)
        out["state"][:state.numel()] = torch.where(mask, state, 0)
        out["state_mask"][:state.numel()] = mask
    elif "state" in record or "state_mask" in record:
        raise ValueError("state records require state_dim > 0")
    heterogeneous = getattr(cfg, "action_mode", "fixed") == "heterogeneous"
    padded = getattr(cfg, "action_mode", "fixed") == "padded"
    slot_mask = getattr(cfg, "action_padding_mask_mode", "none") == EEF8_SLOT_MASK
    padded_action = None
    if padded:
        from juice.model.action import pad_actions
        raw_action = record.get("action")
        raw_action = None if raw_action is None else torch.as_tensor(raw_action, dtype=torch.float32)
        if raw_action is not None and (raw_action.ndim != 2 or raw_action.shape[0] != cfg.action_horizon):
            raise ValueError("padded action must have native shape [H,d_i]")
        native = record.get("action_native_dim", raw_action.shape[-1] if raw_action is not None
                            else getattr(cfg, "action_native_dim", None))
        if (type(native) is not int or not 0 <= native <= cfg.action_dim
                or (raw_action is not None and (native == 0 or raw_action.shape[-1] != native))):
            raise ValueError("padded records need a native width within model action_dim matching the action tensor")
        if slot_mask and ((native not in EEF8_NATIVE_WIDTHS and (native != 0 or raw_action is not None))
                          or ("state" in record and state.numel() != native)):
            raise ValueError("eef8_slot_mask requires native 8D or 16D EEF8 action and matching state")
        padded_action = torch.zeros(dims["A"]) if raw_action is None else pad_actions(raw_action, cfg.action_dim)
        out["action_native_dims"] = torch.tensor(native, dtype=torch.long)
    packed_action = element_mask = None
    if heterogeneous:
        from juice.model.action_schema import ActionSchema
        schema = ActionSchema(cfg.action_fields, cfg.action_layouts)
        layout = record.get("action_layout")
        packed_action, element_mask = schema.pack(record.get("action"), layout, cfg.action_horizon,
            record.get("action_dim_mask"), record.get("action_mask"))
        out["action_layout_ids"] = torch.tensor(schema.layout_id(layout), dtype=torch.long)
        out["action_dim_mask"] = element_mask
    elif "action_dim_mask" in record or "action_layout" in record:
        raise ValueError("native action layout metadata requires action_mode=heterogeneous")
    for key, shape in {"current_vision": dims["V"], "instruction": dims["L"]}.items():
        value = torch.as_tensor(record[key], dtype=torch.float32)
        if (tuple(value.shape) != shape
                or (not any(value is known for known in _known_finite) and not torch.isfinite(value).all())):
            raise ValueError(f"{key}: expected finite {shape}")
        out[key] = value
        mask_value = record["instruction_mask"] if key == "instruction" else record.get(f"{key}_mask", torch.ones(shape[0]))
        out[f"{key}_mask"] = torch.as_tensor(mask_value, dtype=torch.bool)
        if out[f"{key}_mask"].shape != (shape[0],) or not out[f"{key}_mask"].any():
            raise ValueError(f"invalid {key}_mask")
    out["present"], out["valid"] = {}, {}
    for m, key in zip("VLA", ("future_vision", "language_plan", "action")):
        present = key in record
        if key == "language_plan" and present and "language_plan_mask" not in record:
            raise ValueError("language_plan requires language_plan_mask")
        x = (torch.as_tensor(record[key], dtype=torch.float32) if present
             else zero_features[m] if m in zero_features else torch.zeros(dims[m]))
        if m == "A" and heterogeneous:
            x = packed_action
        elif m == "A" and padded:
            x = padded_action
        mask = torch.as_tensor(record.get(f"{key}_mask", torch.ones(dims[m][0]) if present else torch.zeros(dims[m][0])), dtype=torch.bool)
        if m == "A" and heterogeneous:
            mask = element_mask.any(-1) & present
        if (tuple(x.shape) != dims[m]
                or (present and not any(x is known for known in _known_finite) and not torch.isfinite(x).all())
                or mask.shape != dims[m][:1] or (present and not mask.any())):
            raise ValueError(f"{key}: invalid shape, mask, or nonfinite values")
        if m == "A" and slot_mask:
            mask = mask & present
            out["action_dim_mask"] = eef8_slot_mask(out["action_native_dims"], mask)
            x = torch.where(out["action_dim_mask"], x, 0)
        out[m] = x
        out["valid"][m] = mask
        out["present"][m] = torch.tensor(present)
    goal = record.get("goal_vision")
    out["goal_present"] = torch.tensor(goal is not None)
    out["goal_vision"] = (torch.as_tensor(goal, dtype=torch.float32) if goal is not None
                          else zero_features["V"] if "V" in zero_features else torch.zeros(dims["V"]))
    out["goal_valid"] = torch.full(dims["V"][:1], goal is not None, dtype=torch.bool)
    if (out["goal_vision"].shape != dims["V"]
            or (goal is not None and not any(out["goal_vision"] is known for known in _known_finite)
                and not torch.isfinite(out["goal_vision"]).all())):
        raise ValueError("invalid goal_vision")
    normalization_mode = getattr(cfg, "action_normalization", "bounded")
    if "action_normalization" in record or (normalization_mode == "hwm_affine" and out["present"]["A"]):
        from juice.dataloader.trajectory.common.normalization import validate_normalization_contract

        resolved, scale, _ = validate_normalization_contract(record.get("action_normalization"), normalization_mode)
        native_width = int(out["action_native_dims"]) if padded else cfg.action_dim
        if scale.numel() != native_width:
            raise ValueError("normalization width does not match native action fields")
        if slot_mask and not resolved["semantics"].startswith("hwm_joint_target:eef8:"):
            from juice.dataloader.trajectory.common.conversion import ROBOCASA_OSC_SOURCES, ROBOCASA_OSC_V1

            if (_trajectory_source not in ROBOCASA_OSC_SOURCES or native_width != 8
                    or resolved["semantics"] != f"{ROBOCASA_OSC_V1}:command_at_destination"):
                raise ValueError("eef8_slot_mask requires an EEF8 action normalization contract")
    if normalization_mode == "bounded" and out["present"]["A"] and out["A"].abs().max() > 1.00001:
        raise ValueError("action must be normalized to [-1,1] using training-split bounds")
    return out


class FeatureStream(IterableDataset):
    def __init__(self, cfg, rank, world, resume_key):
        self.cfg, self.rank, self.world = cfg, rank, world
        self.seed = cfg.seed + resume_key * 7368787
        self.paths, self.weights = [], []
        for manifest, count in zip(cfg.train_manifests, cfg.train_manifest_counts):
            entries = read_manifest(manifest)
            if not entries or count <= 0:
                raise ValueError(f"empty manifest or invalid count: {manifest}")
            self.paths.extend(entries)
            self.weights.extend([count / len(entries)] * len(entries))
        if len(set(self.paths)) != len(self.paths):
            raise ValueError("duplicate feature records in manifests")

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        slot = self.rank * workers + worker
        indices = balanced_slot_assignment(list(range(len(self.paths))), self.weights, self.world * workers)[slot]
        if not indices:
            raise ValueError("fewer feature records than workers; reduce num_workers")
        rng = random.Random(self.seed + slot)
        while True:
            i = rng.choices(indices, weights=[self.weights[j] for j in indices])[0]
            yield prepare_record(torch.load(self.paths[i], map_location="cpu", weights_only=True), self.cfg)


def make_vla_loader(cfg, rank, world, resume_key=0, tokenizer=None):
    if getattr(cfg, "mixed_training", False):
        from juice.dataloader.mixed import make_mixed_loader

        return make_mixed_loader(cfg, rank, world, tokenizer, resume_key)
    if getattr(cfg, "trajectory_config", None):
        from juice.dataloader.trajectory.loader import make_trajectory_loader

        return make_trajectory_loader(cfg, rank, world, resume_key)
    return DataLoader(FeatureStream(cfg, rank, world, resume_key), batch_size=cfg.micro_batch_size,
        num_workers=cfg.num_workers, drop_last=True,
        prefetch_factor=cfg.prefetch if cfg.num_workers else None)
