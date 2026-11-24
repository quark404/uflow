"""Export one real ABC example per configured task without training or encoders."""

import argparse
from dataclasses import replace
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from scripts.data.trajectory_tasks.inspect import task_index, validate_inspection_config
from juice.dataloader.trajectory.common.normalization import normalization_parameters
from juice.model.representations import load_tokenizer
from juice.training.config import TrainConfig
from juice.dataloader.trajectory.loader import TrajectoryStream, prepare_trajectory_batch


TASK_NAMES = (
    "action_policy", "goal_prediction", "world_model", "joint_va", "joint_la", "joint_lv", "joint_lva",
)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def export_examples(dataset, cfg, tokenizer, output, anchor=300):
    output = Path(output).resolve()
    if output.is_relative_to(Path("/horizon-bucket")):
        raise ValueError("example output must not be inside the read-only bucket")
    if output.exists():
        raise FileExistsError("choose a new output directory; existing examples are not overwritten")
    if len(dataset.episodes) != 1 or tuple(dataset.cameras) != ("top",):
        raise ValueError("examples require exactly one trajectory and the primary top camera")
    if {rule.name for rule in dataset.rules} != set(TASK_NAMES):
        raise ValueError("examples require all seven configured ABC tasks")
    items = []
    for name in TASK_NAMES:
        index = task_index(dataset, name, anchor)
        if index is None:
            raise ValueError(f"anchor {anchor} is not valid for {name}; choose a complete English segment window")
        item = dataset[index]
        item["normalization"] = dataset.sources[item["source"]]["normalization"]
        items.append(item)
    prepared = prepare_trajectory_batch(items, cfg, tokenizer)
    encoded = prepared["encoded"]
    output.mkdir(parents=True)
    shared = output / "shared"
    shared.mkdir()

    def save_array(filename, tensor):
        values = tensor.detach().cpu().numpy()
        np.save(shared / filename, values, allow_pickle=False)
        return {"path": f"../shared/{filename}", "shape": list(values.shape), "dtype": str(values.dtype)}

    images = {}

    def save_vision(step, views):
        pixels = views[0].permute(1, 2, 0).cpu().numpy()
        if step not in images:
            filename = f"vision_step_{step:06d}.png"
            Image.fromarray(pixels).save(shared / filename)
            images[step] = pixels
        elif not np.array_equal(images[step], pixels):
            raise ValueError("the same primary-camera frame changed between tasks")
        return {"path": f"../shared/vision_step_{step:06d}.png", "step": step,
                "tensor_shape": list(views.shape), "dtype": "uint8", "camera": "top", "color": "RGB"}

    native_action = items[0]["target"]["action"]
    native_mask = items[0]["target"]["action_mask"]
    native_descriptor = save_array("action_native.npy", native_action)
    save_array("action_native_mask.npy", native_mask)
    action_descriptor = save_array("action_model_32.npy", encoded["A"][0])
    mask_descriptor = save_array("action_step_mask.npy", encoded["valid"]["A"][0])
    fields = list(items[0]["action_fields"])
    table = np.column_stack((items[0]["action_steps"], native_action.numpy()))
    np.savetxt(shared / "action_native.csv", table, delimiter=",", fmt=["%d"] + ["%.9g"] * len(fields),
               header=",".join(["target_step", *fields]), comments="")
    manifest = []
    for row, item in enumerate(items):
        condition = {"vision": save_vision(anchor, item["condition"]["vision"]),
                     "instruction": item["condition"]["instruction"]}
        target = {}
        for group_name, group in (("condition", condition), ("target", target)):
            original = item[group_name]
            if "action" in original:
                torch.testing.assert_close(encoded["A"][row], encoded["A"][0], rtol=0, atol=0)
                torch.testing.assert_close(original["action"], native_action, rtol=0, atol=0)
                torch.testing.assert_close(original["action_mask"], native_mask)
                group.update(action={**action_descriptor, "native_path": native_descriptor["path"]},
                             action_mask=mask_descriptor)
            if "future_vision" in original:
                group["future_vision"] = save_vision(item["target_step"], original["future_vision"])
            if "language_plan" in original:
                group["language_plan"] = original["language_plan"]
        modalities = [name for name, key in (("V", "future_vision"), ("L", "language_plan"), ("A", "action"))
                      if key in target]
        sample = {"format": "uflow_trajectory_example_v1", "task": item["task"],
                  "episode_id": item["episode_id"], "anchor_step": anchor, "target_step": item["target_step"],
                  "action_steps": list(item["action_steps"]), "target_modalities": modalities,
                  "condition": condition, "target": target, "trajectory_metadata": "../trajectory.json"}
        task_dir = output / item["task"]
        task_dir.mkdir()
        write_json(task_dir / "sample.json", sample)
        manifest.append({"task": item["task"], "sample": f"{item['task']}/sample.json",
                         "target_modalities": modalities})

    episode = dataset.episodes[0]
    segment = next(segment for segment in episode.language_segments
                   if segment.start_step <= anchor < anchor + cfg.action_horizon < segment.end_step_exclusive)
    normalization, _, _ = normalization_parameters(items[0]["normalization"])
    write_json(output / "trajectory.json", {
        "generated_at": datetime.now().astimezone().isoformat(), "source": "abc130k", "split": episode.ref.split,
        "episode_id": episode.ref.uuid, "source_pack": episode.ref.path, "task": episode.ref.task,
        "instruction": episode.instruction, "retained_steps": episode.ref.length, "anchor_step": anchor,
        "horizon": cfg.action_horizon, "future_step": anchor + cfg.action_horizon,
        "terminal_step": episode.ref.length - 1, "camera": "top", "image_size": cfg.image_size,
        "segment": {"start_step": segment.start_step, "end_step_exclusive": segment.end_step_exclusive,
                    "language": "en", "text": segment.text, "origin": segment.origin},
        "normalization": normalization, "action_fields_native": fields,
        "native_action_shape": list(native_action.shape), "model_action_shape": list(encoded["A"][0].shape),
        "action_semantics": episode.action_semantics, "action_alignment": "destination steps t+1 through t+H",
        "padding": {"columns": [len(fields), cfg.action_dim], "value": 0,
                    "supervised_for_action_targets": True},
        "action_mask": "one boolean per horizon step; applies to all 32 dimensions including padded zeros",
        "text_canvas": cfg.text_canvas, "task_config_signature_sha256": hashlib.sha256(dataset.config_signature.encode()).hexdigest(),
        "scope": "seven raw-media examples before frozen encoders; not full-data training or a feature cache",
        "model_training_run": False, "samples": manifest,
        "assets_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(shared.iterdir())},
    })
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="examples/.vision/runs/abc130k")
    parser.add_argument("--anchor", type=int, default=300)
    parser.add_argument("--tokenizer-dir", default=os.environ.get("JUICE_T5_DIR"))
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if output.is_relative_to(Path("/horizon-bucket")) or output.exists():
        parser.error("output must be a new directory outside the read-only bucket")
    if not args.tokenizer_dir or not Path(args.tokenizer_dir).is_dir():
        parser.error("provide a local --tokenizer-dir or JUICE_T5_DIR; this export never downloads models")
    os.environ["JUICE_T5_DIR"] = str(Path(args.tokenizer_dir).resolve())
    cfg = replace(TrainConfig.from_yaml("deployment/H20/configs/mixed_vqa_abc130k_h20_32gpu.yaml"),
                  trajectory_config="examples/abc130k.yaml", num_workers=0)
    validate_inspection_config(cfg.trajectory_config, joint=True)
    torch.set_num_threads(1)
    tokenizer = load_tokenizer(canvas=cfg.text_canvas)
    stream = TrajectoryStream(cfg, rank=0, world=1, resume_key=0, tokenizer=tokenizer)
    try:
        manifest = export_examples(stream.dataset, cfg, tokenizer, output, args.anchor)
        print(json.dumps({"output": str(output), "samples": len(manifest), "tasks": list(TASK_NAMES)}, ensure_ascii=False))
    finally:
        stream.dataset.close()


if __name__ == "__main__":
    main()
