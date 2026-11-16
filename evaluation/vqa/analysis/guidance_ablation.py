"""Fixed-checkpoint VQAv2 guidance/step diagnostic; training is unchanged."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

import torch

from evaluation.outputs import writable_output_path
from deployment.model_server.policy import CheckpointPolicy
from evaluation.vqa.analysis.checkpoints import write_json
from evaluation.vqa.run import predict_probe
from evaluation.vqa.run.__main__ import check_inputs, load_profile
from evaluation.vqa.benchmark.score import score_files
from evaluation.vqa.run.suite import runtime_environment


class GuidedModel(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.base = model
        self.cfg = model.cfg
        self.guidance = 1.

    def forward(self, *args, **kwargs):
        if self.guidance == 1:
            return self.base(*args, **kwargs)
        unconditional = dict(kwargs)
        for modality in ("image", "language"):
            for suffix in ("condition", "condition_mask"):
                name = f"{modality}_{suffix}"
                unconditional[name] = torch.zeros_like(kwargs[name])
        reference = self.base(*args, **unconditional)
        if self.guidance == 0:
            return reference
        conditional = self.base(*args, **kwargs)
        return tuple(reference_state + self.guidance * (conditioned_state - reference_state)
                     for reference_state, conditioned_state in zip(reference, conditional))


def report(root):
    rows = [json.loads(path.read_text()) for path in sorted(root.rglob("w*_s*/COMPLETED.json"))]
    rows.sort(key=lambda row: (-row["accuracy"], row["steps"], row["guidance"]))
    write_json(root / "summary.json", rows)
    lines = [
        "# 单 checkpoint：引导系数与采样步数消融",
        "",
        "固定 AIDC 40k raw model、VQAv2 n1000、batch=32、seed=0、BF16+TF32。",
        "w 定义为 `x0_uncond + w * (x0_cond - x0_uncond)`；w=1 保持原生推理。",
        "无条件分支同时清零并屏蔽图像和问题条件，保留目标噪声、任务 ID 和序列形状。",
        "训练未包含同任务无条件丢弃；w≠1 是推理诊断，不是已训练的标准 CFG 分支。",
        "下表按 soft accuracy 排序；单 seed、同一 probe 调参，最高分不是独立测试集结论。",
        "",
        "| w | sampling steps | soft accuracy | 空答案 / 1000 | 非有限状态 | 推理秒 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(f'| {row["guidance"]:g} | {row["steps"]} | {100 * row["accuracy"]:.2f}%'
                     f' | {row["empty"]} | {row["nonfinite_states"]} | {row["seconds"]:.2f} |')
    if rows:
        best = rows[0]
        lines.extend(["", f'当前已完成组合中最高：w={best["guidance"]:g}、'
                      f'{best["steps"]} 步、{100 * best["accuracy"]:.2f}%。',
                      "", "输入身份、代码 SHA256 见各 worker/run.json；逐题答案与解码证据见各组合目录。"])
    with (root / "REPORT.md").open("x", encoding="utf-8") as output:
        output.write("\n".join(lines) + "\n")
    return rows


def run(args):
    profile = load_profile(checkpoint=args.checkpoint, batch=args.batch, result_root=args.result_root)
    check_inputs(profile)
    root = writable_output_path(args.result_root)
    root.mkdir(parents=True, exist_ok=False)
    config = profile["config"]
    config["output_root"] = str(root)
    os.environ.update(runtime_environment(config))
    for variable in ("HF_HOME", "TORCH_HOME", "XDG_CACHE_HOME", "TMPDIR"):
        Path(os.environ[variable]).mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    probe_path = Path(profile["probe_root"]) / "vqav2_n1000/probe_shard0.json"
    probe_bytes = probe_path.read_bytes()
    probe = json.loads(probe_bytes)
    if len(probe["items"]) != 1000:
        raise ValueError("use the published fixed VQAv2 n1000")
    from deployment.model_server import policy as policy_module
    from juice.model import backbone, vla_sampling

    source_files = [Path(__file__)] + [
        Path(module.__file__) for module in (policy_module, vla_sampling, backbone)]
    write_json(root / "run.json", {
        "started_at": datetime.now(timezone.utc).isoformat(), "arguments": vars(args),
        "checkpoint_size": Path(args.checkpoint).stat().st_size,
        "probe_sha256": hashlib.sha256(probe_bytes).hexdigest(),
        "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files},
        "guidance_definition": "uncond + w * (cond - uncond); mask and zero image/question conditions",
        "warning": "no same-objective unconditional dropout in training; diagnostic inference only",
    })
    policy = CheckpointPolicy.from_checkpoint(
        args.checkpoint, weights="model", steps=1, seed=0, text_head=config["text_head"])
    policy.model = GuidedModel(policy.model)
    for guidance in args.guidance:
        policy.model.guidance = guidance
        for steps in args.steps:
            policy.steps = steps
            folder = root / f"w{guidance:g}_s{steps}"
            folder.mkdir()
            diagnostics = []
            started = time.monotonic()
            rows = predict_probe(policy, probe["items"], profile["image_root"], args.batch,
                                 seed=0, diagnostics=diagnostics)
            torch.cuda.synchronize()
            seconds = time.monotonic() - started
            metadata = {
                **probe["meta"], "category": "vqa", "checkpoint": args.checkpoint, "weight_variant": "model",
                "model_adapter": "uflow", "protocol": "uflow_separate_question_answer_v1",
                "text_head": config["text_head"], "t5_dir": config["t5_dir"], "vision_dir": config["vision_dir"],
                "probe": str(probe_path), "probe_sha256": hashlib.sha256(probe_bytes).hexdigest(),
                "steps": steps, "cfg_scale": guidance, "seed": 0, "batch": args.batch,
                "precision": "bf16", "text_policy": "reference_inputs_no_extra_oov_filter",
                "text_canvas": policy.config.text_canvas, "answer_window": policy.config.qa_answer_window,
                "guidance_definition": "both_conditions_masked_uncond_plus_w_delta", "tf32": True,
            }
            write_json(folder / "answers.json", {"meta": metadata, "rows": rows})
            write_json(folder / "diagnostics.json", {"meta": metadata, "rows": diagnostics})
            metrics = score_files("vqav2_n1000", probe_path.parent, [folder / "answers.json"])
            write_json(folder / "metrics.json", metrics)
            result = {
                "guidance": guidance, "steps": steps, "n": metrics["n"], "accuracy": metrics["accuracy"],
                "empty": sum(not row["answer"] for row in rows), "seconds": seconds,
                "per_answer_type": metrics["per_answer_type"],
                "nonfinite_states": sum(not row["state_finite"] for row in diagnostics),
                "nonfinite_logits": sum(not row["logits_finite"] for row in diagnostics),
                "empty_reasons": dict(Counter(row["empty_reason"] for row in diagnostics if row["empty_reason"])),
            }
            write_json(folder / "COMPLETED.json", result)
            print(json.dumps(result), flush=True)
    summary = report(root)
    write_json(root / "COMPLETED.json", {"combinations": len(summary)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--result-root", required=True)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--guidance", type=float, nargs="+", default=[0., .5, 1., 2., 3.])
    parser.add_argument("--steps", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    args = parser.parse_args()
    if (args.batch <= 0 or any(step <= 0 for step in args.steps)
            or any(not torch.isfinite(torch.tensor(value)) or value < 0 for value in args.guidance)
            or len(set(args.steps)) != len(args.steps) or len(set(args.guidance)) != len(args.guidance)):
        parser.error("use positive batch/steps and unique finite nonnegative guidance values")
    run(args)


if __name__ == "__main__":
    main()
