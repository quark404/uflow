"""Bounded trajectory previews and ABC English joint examples, without training."""

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
import yaml

from juice.dataloader.trajectory import build_task_dataset
from juice.dataloader.trajectory.abc130k.dataset import ABC130KAdapter
from juice.dataloader.trajectory.catalog import writable_output
from juice.dataloader.trajectory.common.language import require_english_text


MAX_INSPECT_EPISODES = 16
JOINT_TASKS = ("joint_va", "joint_la", "joint_lv", "joint_lva")


def validate_inspection_config(config_path, joint=False):
    config = yaml.safe_load(Path(config_path).read_text())
    if not isinstance(config, dict):
        raise ValueError("inspection requires a trajectory config mapping")
    sources = config.get("sources")
    if joint:
        if ("episode_config" in config or not isinstance(sources, list) or len(sources) != 1
                or not isinstance(sources[0], dict) or type(sources[0].get("max_episodes")) is not int
                or sources[0]["max_episodes"] != 1):
            raise ValueError("joint inspection requires one inline source with max_episodes=1, not a full catalog")
        if sources[0].get("adapter") != "abc130k_lmdb":
            raise ValueError("this bounded example is specific to ABC130K")
        return
    if "episode_config" in config:
        limits = [config.get("max_episodes")]
    elif isinstance(sources, list) and sources and all(isinstance(source, dict) for source in sources):
        limits = [source.get("max_episodes") for source in sources]
    else:
        limits = []
    if (not limits or any(type(limit) is not int or limit < 1 for limit in limits)
            or sum(limits) > MAX_INSPECT_EPISODES):
        raise ValueError(f"inspection requires explicit max_episodes totaling at most {MAX_INSPECT_EPISODES}; "
                         "use scripts.data.trajectory.status for full catalog counts")


def inspect(config, output, all_frames=False):
    started = time.monotonic()
    validate_inspection_config(config)
    output = writable_output(Path(output) / "report.json").parent
    dataset = build_task_dataset(config)
    try:
        report = {"checked_at": datetime.now().astimezone().isoformat(), **dataset.summary(),
                  "config_sha256": hashlib.sha256(dataset.config_signature.encode()).hexdigest(),
                  "episode_details": [], "task_examples": [], "checks": {}}
        for episode_number, episode in enumerate(dataset.episodes):
            positions = sorted({0, min(63, episode.ref.length - 1), episode.ref.length // 2, episode.ref.length - 1})
            preview = Image.new("RGB", (dataset.image_size * len(dataset.cameras), (dataset.image_size + 24) * len(positions)))
            drawing = ImageDraw.Draw(preview)
            for row, step in enumerate(positions):
                views = dataset.vision(episode_number, step)
                for column, pixels in enumerate(views):
                    image = Image.fromarray(pixels.permute(1, 2, 0).numpy())
                    preview.paste(image, (column * dataset.image_size, row * (dataset.image_size + 24)))
                    drawing.text((column * dataset.image_size + 4, row * (dataset.image_size + 24) + dataset.image_size + 4),
                                 f"{dataset.cameras[column]} step={step}", fill="white")
            preview.save(output / f"episode_{episode_number}.jpg")
            report["episode_details"].append({
                "source": episode.ref.source, "split": episode.ref.split, "uuid": episode.ref.uuid,
                "task": episode.ref.task, "length": episode.ref.length, "instruction": episode.instruction,
                "action_fields": episode.action_fields, "action_semantics": episode.action_semantics,
                "valid_action_elements": int(episode.action_valid.sum()), "action_elements": int(episode.action_valid.size),
                "action_min": np.nanmin(episode.action_targets, axis=0).tolist(),
                "action_max": np.nanmax(episode.action_targets, axis=0).tolist(),
                "decoded_steps_all_selected_cameras": positions, "success": episode.success,
                "metadata": episode.metadata,
            })
            if all_frames:
                for step in range(episode.ref.length):
                    dataset.vision(episode_number, step)
                    if step % 256 == 0:
                        print(json.dumps({"checking_episode": episode.ref.uuid, "frame": step,
                                          "total_frames": episode.ref.length}), flush=True)
        start = 0
        for block_number, (_, _, anchors) in enumerate(dataset.blocks):
            for offset in sorted({0, min(63, len(anchors) - 1), len(anchors) - 1}):
                item = dataset[start + offset]
                report["task_examples"].append({
                    "task": item["task"], "episode_id": item["episode_id"], "anchor_step": item["anchor_step"],
                    "target_step": item["target_step"], "action_steps": item["action_steps"],
                    "condition_keys": sorted(item["condition"]), "target_keys": sorted(item["target"]),
                    "condition_shapes": {key: list(value.shape) for key, value in item["condition"].items() if hasattr(value, "shape")},
                    "target_shapes": {key: list(value.shape) for key, value in item["target"].items() if hasattr(value, "shape")},
                })
            start = dataset.ends[block_number]
        report["checks"] = {"all_selected_action_shards": "passed", "selected_frame_decodes": "passed",
                            "task_boundary_examples": "passed", "all_frames_decoded": all_frames,
                            "success_label_verified": False, "model_training_run": False}
        if all_frames:
            report["media_validation"] = "all_selected_episode_frames_decoded"
        report["elapsed_seconds"] = time.monotonic() - started
        (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({**dataset.summary(), "media_validation": report["media_validation"],
                          "report": str(output / "report.json"),
                          "elapsed_seconds": report["elapsed_seconds"]}, ensure_ascii=False), flush=True)
    finally:
        dataset.close()
    return report


def task_index(dataset, name, anchor):
    start = 0
    for block, (_, rule, anchors) in enumerate(dataset.blocks):
        if dataset.rules[rule].name == name and anchor in anchors:
            offset = anchors.index(anchor) if isinstance(anchors, range) else int((anchors == anchor).nonzero()[0][0])
            return start + offset
        start = dataset.ends[block]
    return None


def describe_group(group):
    return {key: {"shape": list(value.shape), "dtype": str(value.dtype)} if isinstance(value, torch.Tensor) else value
            for key, value in group.items()}


def inspect_joint(config_path, output, anchor=300, check_tokenizer=False, text_canvas=128):
    validate_inspection_config(config_path, joint=True)
    output = writable_output(Path(output) / "report.json").parent
    dataset = build_task_dataset(config_path)
    try:
        episode = dataset.episodes[0]
        if dataset.cameras != ("top",) or not episode.language_segments:
            raise ValueError("joint example requires top camera and aligned English segments")
        rule = next(rule for rule in dataset.rules if rule.name == "joint_lva")
        if any(candidate.horizon != rule.horizon for candidate in dataset.rules if candidate.name in JOINT_TASKS):
            raise ValueError("the comparison requires a common joint-task horizon")
        index = task_index(dataset, "joint_lva", anchor)
        if index is None:
            raise ValueError("requested anchor is not an eligible joint_lva window")
        main = dataset[index]
        segment = next(segment for segment in episode.language_segments
                       if segment.start_step <= anchor < segment.end_step_exclusive)
        adapter = ABC130KAdapter()
        try:
            timestamps = adapter.read_timestamps(episode.ref, episode.metadata["num_steps_per_shard"])
        finally:
            adapter.close()
        future = anchor + rule.horizon
        for step, group, key in ((anchor, "condition", "vision"), (future, "target", "future_vision")):
            pixels = main[group][key][0].permute(1, 2, 0).numpy()
            with Image.fromarray(pixels) as image:
                image.save(output / f"top_step_{step}.png")
        examples = {}
        for name in JOINT_TASKS:
            index = task_index(dataset, name, anchor)
            if index is None:
                raise ValueError(f"missing comparison task: {name}")
            item = dataset[index]
            if "action" in item["target"]:
                torch.testing.assert_close(item["target"]["action"], torch.from_numpy(np.where(episode.action_valid[anchor + 1:future + 1],
                                                                            episode.action_targets[anchor + 1:future + 1], 0)))
                torch.testing.assert_close(item["target"]["action_mask"], torch.from_numpy(episode.action_valid[anchor + 1:future + 1]))
            if "future_vision" in item["target"]:
                torch.testing.assert_close(item["target"]["future_vision"], main["target"]["future_vision"])
            require_english_text(item["condition"]["instruction"], "instruction")
            if "language_plan" in item["target"]:
                require_english_text(item["target"]["language_plan"], "language_plan")
            examples[name] = {"condition": describe_group(item["condition"]), "target": describe_group(item["target"]),
                              "target_step": item["target_step"], "action_steps": item["action_steps"]}
        boundary_anchors = sorted({segment.end_step_exclusive - rule.horizon - 1,
                                   segment.end_step_exclusive - rule.horizon,
                                   segment.end_step_exclusive - 1, segment.end_step_exclusive})
        boundary_checks = [{"anchor": step, "future": step + rule.horizon,
                            "eligible": {name: task_index(dataset, name, step) is not None for name in JOINT_TASKS}}
                           for step in boundary_anchors if 0 <= step < episode.ref.length]
        report = {"checked_at": datetime.now().astimezone().isoformat(), "language": "en", **dataset.summary(),
                  "episode_id": episode.ref.uuid, "split": episode.ref.split, "length": episode.ref.length,
                  "num_steps_raw": episode.metadata["num_steps_raw"], "instruction": episode.instruction,
                  "annotation": episode.metadata["language_annotation"], "anchor": anchor, "horizon": rule.horizon,
                  "future_step": future, "anchor_timestamp_ns": int(timestamps[anchor]),
                  "future_timestamp_ns": int(timestamps[future]),
                  "elapsed_seconds": (int(timestamps[future]) - int(timestamps[anchor])) / 1e9,
                  "action_fields": episode.action_fields, "action_semantics": episode.action_semantics,
                  "first_action": main["target"]["action"][0].tolist(), "last_action": main["target"]["action"][-1].tolist(),
                  "segments": [{"start": current.start_step, "end_exclusive": current.end_step_exclusive,
                                "text": current.text, "variants": list(current.variants),
                                "eligible_anchors_horizon_stride1": max(0, current.end_step_exclusive - current.start_step - rule.horizon)}
                               for current in episode.language_segments],
                  "examples": examples, "boundary_checks": boundary_checks,
                  "normalization": dataset.sources[episode.ref.source].get("normalization"),
                  "model_training_run": False}
        if check_tokenizer:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            from juice.model.representations import load_tokenizer

            tokenizer = load_tokenizer(canvas=text_canvas)
            texts = list(dict.fromkeys([episode.instruction] + [text for current in episode.language_segments for text in current.variants]))
            tokenized = tokenizer(texts, add_special_tokens=True, truncation=False)
            lengths = [len(tokens) for tokens in tokenized["input_ids"]]
            unknown = sum(tokens.count(tokenizer.unk_token_id) for tokens in tokenized["input_ids"])
            if unknown or max(lengths) > text_canvas:
                raise ValueError("English tokenizer check failed: unknown tokens or insufficient text_canvas")
            report["tokenizer"] = {"model": tokenizer.name_or_path, "texts_checked": len(texts), "unknown_tokens": unknown,
                                   "max_tokens_with_eos": max(lengths), "text_canvas": text_canvas, "weights_loaded": False}
        (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({"report": str(output / "report.json"), "tasks": report["tasks"],
                          "example": examples["joint_lva"], "boundary_checks": boundary_checks,
                          "tokenizer": report.get("tokenizer")}, ensure_ascii=False, indent=2))
        return report
    finally:
        dataset.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="examples/abc130k.yaml")
    parser.add_argument("--output")
    parser.add_argument("--joint", action="store_true", help="compare four joint tasks on one annotated ABC episode")
    parser.add_argument("--all-frames", action="store_true", help="decode every frame of the bounded selection")
    parser.add_argument("--anchor", type=int, default=300)
    parser.add_argument("--check-tokenizer", action="store_true")
    parser.add_argument("--text-canvas", type=int, default=128)
    args = parser.parse_args()
    if args.joint:
        if args.all_frames:
            parser.error("--all-frames is only supported without --joint")
        inspect_joint(args.config, args.output or "outputs/data-check/abc-wam-en/joint-example",
                      args.anchor, args.check_tokenizer, args.text_canvas)
    else:
        if args.check_tokenizer:
            parser.error("--check-tokenizer requires --joint")
        inspect(args.config, args.output or "outputs/data-check/trajectory-tasks", args.all_frames)


if __name__ == "__main__":
    main()
