"""Recompute EEF8 clean-prediction MAE at saved checkpoints on fixed held-out windows."""

import argparse
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import numpy as np
from PIL import ImageOps
import torch
from torch.utils.data import DataLoader, Dataset

from juice.dataloader.trajectory.collection import collection_sources
from juice.dataloader.trajectory.common.schema import EpisodeRef, make_adapter
from juice.model.backbone import MMRiT, MMRiTConfig, sincos_2d
from juice.model.representations import T5TextEncoder, build_image_encoder
from juice.training.objectives.pre_vl import encode_batch, prepare_batch
from juice.training.objectives.vla import vla_flow_loss
from juice.training.validation import validation_random_state


class FixedPolicyWindows(Dataset):
    def __init__(self, source, split, config):
        self.source, self.config, self.adapter = source, config, None
        identities = {row["episode_number"]: row for row in split["trajectory"]}
        self.windows = []
        with sqlite3.connect(Path(source["catalog"]).as_uri() + "?mode=ro&immutable=1", uri=True) as connection:
            for window in split["windows"]:
                identity = identities[window["episode_number"]]
                if window["task"] != "action_policy" or identity["source"] != source["name"]:
                    raise ValueError("this MAE check requires one EEF8 policy source")
                rows = connection.execute(
                    "SELECT pack,split,key,uuid,task,length FROM episodes WHERE uuid=? AND status='ready'",
                    (identity["episode_id"],)).fetchall()
                if len(rows) != 1:
                    raise ValueError("held-out episode identity must resolve to exactly one catalog row")
                pack, partition, key, uuid, task, length = rows[0]
                reference = EpisodeRef(source["name"], partition, pack, key, uuid, task, length)
                self.windows.append((reference, window["anchor"]))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        if self.adapter is None:
            self.adapter = make_adapter(self.source["adapter"], self.source)
        reference, anchor = self.windows[index]
        steps = tuple(range(anchor + 1, anchor + self.config.action_horizon + 1))
        window = self.adapter.read_window(reference, steps)
        with self.adapter.read_image(reference, anchor, "top") as image:
            with ImageOps.pad(image, (self.config.image_size, self.config.image_size)) as resized:
                pixels = torch.from_numpy(np.array(resized, copy=True)).permute(2, 0, 1)[None]
        condition = {"vision": pixels, "instruction": window.instruction}
        if self.config.state_dim:
            state, mask = self.adapter.read_state(reference, anchor)
            condition.update(state=torch.from_numpy(state), state_mask=torch.from_numpy(mask))
        return {"task": "action_policy", "source": reference.source, "condition": condition,
                "target": {"action": torch.from_numpy(window.action_targets),
                           "action_mask": torch.from_numpy(window.action_valid)},
                "action_fields": window.action_fields, "normalization": self.source["normalization"],
                "state_normalization": self.source.get("state_normalization")}


def load_model(path, config, device):
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    architecture = MMRiTConfig.from_checkpoint(payload["architecture"], payload["model"])
    if (architecture.action_dim != 16 or architecture.state_dim != config.state_dim
            or architecture.action_representation != "continuous"
            or config.vla_tasks != {"action_policy": 1.0}):
        raise ValueError("this checkpoint analysis requires a continuous dual-arm EEF8 policy")
    with torch.device("meta"):
        model = MMRiT(architecture, sdpa_backend=config.mmrit_sdpa_backend)
    model.load_state_dict(payload["model"], strict=True, assign=True)
    model.pos_embed = sincos_2d(architecture.hidden_size, architecture.image_grid).unsqueeze(0)
    return model.to(device).eval().requires_grad_(False)


@torch.no_grad()
def evaluate(run, output, checkpoint_steps, device):
    config = SimpleNamespace(**json.loads((run / "config.json").read_text()))
    split = json.loads((run / "validation_split.json").read_text())
    _, sources, _ = collection_sources(run / "recipe/episodes.yaml")
    source = sources[0]
    if len(sources) != 1 or source["representations"]["action"] != "eef8":
        raise ValueError("MAE recomputation needs the matching single EEF8 source recipe")
    dataset = FixedPolicyWindows(source, split, config)
    loader = DataLoader(dataset, batch_size=1, num_workers=8, collate_fn=list,
                        shuffle=False, prefetch_factor=2)
    items = [batch[0] for batch in loader]
    device = torch.device(device)
    image_encoder = build_image_encoder(config.image_space).to(device).eval().requires_grad_(False)
    text_encoder = T5TextEncoder(canvas=config.text_canvas).to(device).eval().requires_grad_(False)
    encoded_shards = []
    for rank in range(2):
        shard = items[rank::2]
        encoded_shards.append([
            encode_batch(prepare_batch(shard[start:start + config.micro_batch_size], config, text_encoder.tokenizer),
                         device, image_encoder, text_encoder)
            for start in range(0, len(shard), config.micro_batch_size)])
    del image_encoder, text_encoder
    torch.cuda.empty_cache()
    scale = torch.tensor(source["normalization"]["scale"], device=device)
    result = {"source_run": str(run.resolve()),
              "split_sha256": split["split_sha256"], "examples": len(items),
              "validation_seeds": [config.validation_seed + rank for rank in range(2)],
              "original_world_size": 2, "micro_batch_size": config.micro_batch_size,
              "method": "fixed_noisy_input_clean_prediction_original_two_rank_partition",
              "quaternion": "raw_qwxyz_component_mae_no_prediction_unitization_or_sign_alignment",
              "weight_variant": "model", "checkpoints": []}
    for step in checkpoint_steps:
        path = run / "checkpoints" / f"checkpoint_{step:06d}.pt"
        model = load_model(path, config, device)
        captured = {}

        def capture_action(module, inputs, kwargs, outputs):
            prediction = outputs[2].detach()
            if getattr(config, "action_prediction_target", "x") == "v":
                prediction = kwargs["action"] + (1 - kwargs["t_action"][..., None]) * prediction.float()
            captured["prediction"] = prediction

        hook = model.register_forward_hook(capture_action, with_kwargs=True)
        absolute_sums = torch.zeros(16, dtype=torch.float64, device=device)
        counts = torch.zeros_like(absolute_sums)
        flow_sum, flow_count = 0.0, 0.0
        for rank, batches in enumerate(encoded_shards):
            with validation_random_state(config.validation_seed + rank, device):
                for encoded in batches:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        _, metrics = vla_flow_loss(model, encoded, config, reduce_metrics=False)
                    valid = encoded["valid"]["A"][..., None].expand_as(encoded["A"])
                    absolute = (captured.pop("prediction").float() - encoded["A"].float()).abs()
                    absolute_sums += torch.where(valid, absolute, 0).double().sum((0, 1))
                    counts += valid.sum((0, 1))
                    flow_sum += float(metrics["diag_sum_loss_target_A"])
                    flow_count += float(metrics["diag_count_loss_target_A"])
        hook.remove()
        per_field = absolute_sums / counts
        xyz = [0, 1, 2, 8, 9, 10]
        quat = [3, 4, 5, 6, 11, 12, 13, 14]
        gripper = [7, 15]
        row = {"step": step, "checkpoint": str(path), "flow_loss": flow_sum / flow_count,
               "xyz_mae_normalized": float(per_field[xyz].mean()),
               "xyz_mae_mm": float((per_field[xyz] * scale[xyz]).mean() * 1000),
               "quat_component_mae": float(per_field[quat].mean()),
               "gripper_mae_normalized": float(per_field[gripper].mean()),
               "gripper_mae_native": float((per_field[gripper] * scale[gripper]).mean())}
        result["checkpoints"].append(row)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(row), flush=True)
        del model
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-steps", type=int, nargs="+", default=[15000, 30000])
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    evaluate(args.run, args.output, args.checkpoint_steps, args.device)


if __name__ == "__main__":
    main()
