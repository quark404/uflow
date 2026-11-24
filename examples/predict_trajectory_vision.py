"""Generate paired VL2V/VA2V examples for a trajectory source and its matching checkpoint."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
from types import SimpleNamespace
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

import juice
from juice.dataloader.trajectory.catalog import CatalogEpisodes
from juice.dataloader.trajectory.tasks import TaskRule, TrajectoryTaskDataset
from juice.dataloader.trajectory.common.normalization import normalization_parameters
from juice.model.backbone import MMRiT, MMRiTConfig, sincos_2d
from juice.model.representations import build_image_decoder, build_image_encoder, T5TextEncoder, to_pil
from juice.dataloader.trajectory.loader import prepare_trajectory_batch, encode_prepared_trajectory_batch
from juice.training.objectives.vla import TASKS
from juice.model.vla_sampling import sample_vla


TASK_NAMES = {"VL2V": "goal_prediction", "VA2V": "world_model_no_language"}


def write_json(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def comparison(images, labels):
    width, height = images[0].size
    result = Image.new("RGB", (width * len(images), height + 28), "white")
    drawing = ImageDraw.Draw(result)
    for column, (image, label) in enumerate(zip(images, labels)):
        result.paste(image, (column * width, 28))
        drawing.text((column * width + 5, 6), label, fill="black")
    return result


def check_sampler_contract():
    encoded = {name: torch.zeros(1, 2, 3) for name in "VLA"}
    encoded.update(current_vision=torch.ones(1, 2, 3), instruction=torch.ones(1, 2, 3),
                   current_vision_mask=torch.ones(1, 2, dtype=torch.bool),
                   instruction_mask=torch.ones(1, 2, dtype=torch.bool),
                   goal_vision=torch.zeros(1, 2, 3))
    encoded["valid"] = {name: torch.ones(1, 2, dtype=torch.bool) for name in "VLA"}
    encoded["present"] = {name: torch.ones(1, dtype=torch.bool) for name in "VLA"}
    encoded["goal_valid"] = torch.ones(1, 2, dtype=torch.bool)
    encoded["A"].fill_(0.3)
    for task in TASK_NAMES.values():
        def model(image, image_time, text, text_time, **kwargs):
            assert bool(kwargs["language_condition_mask"].any()) == (task == "goal_prediction")
            if task == "world_model_no_language":
                torch.testing.assert_close(kwargs["action"], encoded["A"])
            return torch.ones_like(image), torch.ones_like(text), torch.ones_like(kwargs["action"])
        model.cfg = SimpleNamespace(action_representation="continuous", action_mode="fixed")
        generated = sample_vla(model, encoded, task=task, steps=2,
                               generator=torch.Generator().manual_seed(7))
        encoded["V"].fill_(99)
        encoded["goal_vision"].fill_(-99)
        repeated = sample_vla(model, encoded, task=task, steps=2,
                              generator=torch.Generator().manual_seed(7))
        torch.testing.assert_close(generated["V"], repeated["V"], rtol=0, atol=0)
    print(json.dumps({"sampler_contract": "passed", "target_leakage": False}), flush=True)


@torch.inference_mode()
def run(args):
    check_sampler_contract()
    started = time.monotonic()
    output = Path(args.output).absolute()
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = Path(args.checkpoint).absolute()
    status = checkpoint.stat()
    payload = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    config = SimpleNamespace(**payload["config"])
    split_path = Path(args.validation_split)
    split_bytes = split_path.read_bytes()
    split = json.loads(split_bytes)
    split_fingerprint = hashlib.sha256(json.dumps(
        {key: value for key, value in split.items() if key != "split_sha256"},
        sort_keys=True,
    ).encode()).hexdigest()
    if (split_fingerprint != split["split_sha256"]
            or split_fingerprint != payload["validation_split_sha256"]
            or payload["objective_names"] != list(TASKS)[:payload["architecture"]["num_objectives"]]
            or not set(TASK_NAMES.values()) <= set(config.vla_tasks)
            or not 1 <= args.count <= len(split["trajectory"])):
        raise ValueError("checkpoint objectives, heldout identity or requested sample count disagree")
    device = torch.device(args.device)
    torch.set_num_threads(1)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    with torch.device("meta"):
        model = MMRiT(MMRiTConfig(**payload["architecture"]))
    model.load_state_dict(payload[args.weights], strict=True, assign=True)
    model.pos_embed = sincos_2d(model.cfg.hidden_size, model.cfg.image_grid).unsqueeze(0)
    model = model.to(device).eval().requires_grad_(False)
    normalizations, checkpoint_step = payload["trajectory_normalization"], payload["step"]
    del payload
    text = T5TextEncoder(canvas=config.text_canvas).to(device).eval().requires_grad_(False)
    encoder = build_image_encoder(config.image_space).to(device).eval().requires_grad_(False)
    decoder = build_image_decoder(config.image_space).to(device).eval().requires_grad_(False)
    root = Path(juice.__file__).resolve().parent
    provenance = {
        "started_at": datetime.now(timezone.utc).isoformat(), "checkpoint": str(checkpoint),
        "checkpoint_step": checkpoint_step, "weights": args.weights,
        "checkpoint_size": status.st_size, "checkpoint_mtime_ns": status.st_mtime_ns,
        "trajectory_source": str(Path(args.source).resolve()),
        "source_code": str(root), "seed": args.seed, "sampling_steps": args.steps,
        "sampler": "existing trajectory Euler sampler; no additional CFG",
        "selection": "random distinct fixed-heldout episodes, random shared eligible anchor",
        "split_sha256": split["split_sha256"],
        "split_file_sha256": hashlib.sha256(split_bytes).hexdigest(),
        "task_mapping": TASK_NAMES, "count_per_task": args.count,
        "targets_enter_model": False, "training_run": False,
        "input_preprocessing": "unchanged checkpoint training trajectory preprocessing",
        "source_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                          for name in ("model/backbone.py", "model/vla_sampling.py", "model/representations.py",
                                       "dataloader/trajectory/loader.py")},
        "normalizations": normalizations,
    }
    write_json(output / "run.json", provenance)
    print(json.dumps({"event": "models_loaded", "step": checkpoint_step, "weights": args.weights,
                      "seconds": time.monotonic() - started}), flush=True)
    rng = random.Random(args.seed)
    candidates = rng.sample(split["trajectory"], len(split["trajectory"]))
    rules = [TaskRule(task, horizon=config.action_horizon) for task in TASK_NAMES.values()]
    catalog = CatalogEpisodes(args.source, split="train")
    rows, selected = [], 0
    try:
        for candidate in candidates:
            episode = catalog[candidate["episode_number"]]
            if episode.ref.uuid != candidate["episode_id"]:
                raise ValueError("heldout episode order no longer matches the original catalog")
            annotation = episode.metadata.get("language_annotation", {})
            if annotation.get("status") == "rejected":
                print(json.dumps({"skipped": episode.ref.uuid, "reason": annotation["reason"]}), flush=True)
                continue
            dataset = TrajectoryTaskDataset([episode], catalog.sources, rules, catalog.cameras, config.image_size)
            try:
                blocks = [number for number, (_, rule, _) in enumerate(dataset.blocks)
                          if dataset.rules[rule].name == "world_model_no_language"]
                if not blocks:
                    continue
                block = rng.choices(blocks, weights=[len(dataset.blocks[number][2]) for number in blocks])[0]
                anchor = int(rng.choice(dataset.blocks[block][2]))
                for label, task in TASK_NAMES.items():
                    block = next(number for number, (_, rule, anchors) in enumerate(dataset.blocks)
                                 if dataset.rules[rule].name == task and anchor in anchors)
                    anchors = dataset.blocks[block][2]
                    offset = anchors.index(anchor) if isinstance(anchors, range) else int(np.flatnonzero(anchors == anchor)[0])
                    item = dataset[(dataset.ends[block - 1] if block else 0) + offset]
                    item["normalization"] = normalizations[item["source"]]
                    assert tuple(normalization_parameters(item["normalization"])[0]["fields"]) == tuple(item["action_fields"])
                    folder = output / label / f"{selected + 1:02d}"
                    folder.mkdir(parents=True)
                    current = Image.fromarray(item["condition"]["vision"][0].permute(1, 2, 0).numpy())
                    target = Image.fromarray(item["target"]["future_vision"][0].permute(1, 2, 0).numpy())
                    current.save(folder / "condition.png")
                    target.save(folder / "target.png")
                    prepared = prepare_trajectory_batch([item], config, text.tokenizer)
                    target_pixels = prepared["future_pixels"]
                    prepared.update(future_pixels=None, future_rows=[], goal_rows=[])
                    encoded = encode_prepared_trajectory_batch(prepared, device, encoder, text)
                    assert not encoded["V"].any() and not encoded["goal_vision"].any()
                    seed = args.seed + selected
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        states = sample_vla(model, encoded, task=task, steps=args.steps,
                                            generator=torch.Generator(device=device).manual_seed(seed),
                                            noise_scales={"V": config.noise_scale, "L": config.text_noise_scale,
                                                          "A": config.action_noise_scale})["V"]
                        if not torch.isfinite(states).all():
                            raise FloatingPointError("generated image states contain nonfinite values")
                        prediction = to_pil(decoder(states))[0]
                        target_states = encoder(target_pixels.to(device))
                        reconstruction = to_pil(decoder(target_states))[0]
                    prediction.save(folder / "generated.png")
                    reconstruction.save(folder / "target_reconstruction.png")
                    panel = comparison([current, target, prediction, reconstruction],
                                       ["Current", "Ground truth", "Generated", "GT codec reconstruction"])
                    panel.save(folder / "comparison.png")
                    np.save(folder / "generated_latents.npy", states.float().cpu().numpy(), allow_pickle=False)
                    if label == "VA2V":
                        np.save(folder / "condition_actions_native.npy",
                                item["condition"]["action"].numpy(), allow_pickle=False)
                        np.save(folder / "condition_actions_normalized.npy",
                                encoded["A"].float().cpu().numpy(), allow_pickle=False)
                    row = {"sample": selected + 1, "label": label, "task": task,
                           "episode_id": item["episode_id"], "source_pack": episode.ref.path,
                           "heldout_episode_number": candidate["episode_number"], "anchor_step": anchor,
                           "target_step": item["target_step"], "seed": seed,
                           "instruction": item["condition"].get("instruction"),
                           "action_steps": list(item["action_steps"]), "action_semantics": item["action_semantics"],
                           "generated_state_rms": float(states.float().square().mean().sqrt()),
                           "latent_mse": float((states.float() - target_states.float()).square().mean()),
                           "comparison": str(folder.relative_to(output) / "comparison.png")}
                    write_json(folder / "sample.json", row)
                    rows.append(row)
                    print(json.dumps({**row, "elapsed_seconds": time.monotonic() - started}), flush=True)
            finally:
                dataset.close()
            selected += 1
            if selected == args.count:
                break
    finally:
        catalog.close()
    assert selected == args.count and len(rows) == args.count * 2
    final = checkpoint.stat()
    assert (status.st_size, status.st_mtime_ns) == (final.st_size, final.st_mtime_ns)
    for label in TASK_NAMES:
        panels = [Image.open(output / row["comparison"]) for row in rows if row["label"] == label]
        sheet = Image.new("RGB", (panels[0].width, panels[0].height * len(panels)), "white")
        for number, panel in enumerate(panels):
            sheet.paste(panel, (0, panel.height * number))
            panel.close()
        sheet.save(output / f"{label}_overview.png")
    write_json(output / "result.json", {"status": "complete", "samples": rows,
                                      "elapsed_seconds": time.monotonic() - started})
    (output / "README.md").write_text(
        "# 轨迹视觉生成样例\n\n"
        f"- 轨迹源配置：`{provenance['trajectory_source']}`。\n"
        f"- 本地 checkpoint：`{checkpoint}`，step={checkpoint_step}，权重 `{args.weights}`。\n"
        f"- 固定留出集中随机选 {args.count} 条不同轨迹，每条取一个有效锚点；seed={args.seed}。\n"
        f"- 两类任务各生成一次，共 {len(rows)} 张；原有 Euler 采样 {args.steps} 步，无额外 CFG。\n"
        "- VL2V：`goal_prediction`，当前图像＋全局语言指令 → **轨迹末帧**。\n"
        f"- VA2V：`world_model_no_language`，当前图像＋真实归一化动作 → **t+{config.action_horizon} 未来帧**，不输入语言。\n"
        "- 两类目标时间不同，不应把它们的图像误差直接当同任务比较。\n"
        "- 总览每行依次为：当前帧、真实目标、模型生成、真实目标的编码/解码重建。\n"
        "- `generated.png` 为模型采样状态经官方冻结 RAE decoder 反编码的像素图，不是真值拷贝。\n"
        "- 真值只用于保存和生成后的对照；不编码进入生成模型。保留训练时的预处理和动作归一化。\n"
        "- 样例用于定性查看，不是成功率评测；当前程序与训练、evaluation 无代码改动。\n\n"
        "![VL2V](VL2V_overview.png)\n\n![VA2V](VA2V_overview.png)\n"
    )
    print(json.dumps({"status": "complete", "output": str(output), "generated": len(rows),
                      "seconds": time.monotonic() - started}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True,
                        help="unused run directory, e.g. examples/.vision/runs/<run-id>")
    parser.add_argument("--validation-split", required=True)
    parser.add_argument("--weights", choices=("model", "ema", "ema_fast"), default="model")
    parser.add_argument("--source", required=True,
                        help="trajectory source YAML matching the checkpoint and held-out split")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--memory-fraction", type=float, default=0.38)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
