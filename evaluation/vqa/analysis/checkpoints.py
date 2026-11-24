"""Evaluate completed checkpoints on the same fixed VQAv2 n1000, sharing frozen encoders."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import torch

from evaluation.outputs import new_output, writable_output_path
from juice.model.inference import CheckpointPolicy, decode_text_states
from evaluation.vqa.core.runner import check_inputs, load_profile, predict_probe, runtime_environment
from evaluation.vqa.core.metrics import score_files
from evaluation.vqa.core.registry import get_benchmark
from juice.model.heads import clean_answer, first_eos_answer
from juice.model.representations import TEXT_LATENT_STD


def write_json(path, payload):
    with new_output(path) as output:
        json.dump(payload, output, indent=2, ensure_ascii=False, allow_nan=False)
        output.write("\n")


@torch.inference_mode()
def head_controls(policy, items, batch_size):
    controls = {"training_answer_states": [], "training_answer_states_fixed_window": [],
                "reference_caption_states": []}
    for start in range(0, len(items), batch_size):
        batch = items[start:start + batch_size]
        with torch.autocast(policy.device.type, dtype=torch.bfloat16, enabled=policy.device.type == "cuda"):
            spans = None
            if policy.language_protocol == "pre":
                from juice.training.objectives.pre_vl import image_text_tokens

                tokens = image_text_tokens([
                    {"task": "vqa_answer", "condition": {"instruction": item["question"]},
                     "target": {"language_plan": item["answer"]}} for item in batch],
                    policy.config, policy.text_encoder.tokenizer)
                text_batch = tokens["plan_batch"].to(policy.device)
                spans = tokens["spans"].tolist()
            else:
                text_batch = policy.text_encoder.tokenize([item["answer"] for item in batch]).to(policy.device)
            states = policy.text_encoder.encode(text_batch, dtype=torch.bfloat16)
            if spans is not None:
                condition = policy.text_encoder.encode(tokens["text_batch"].to(policy.device), dtype=torch.bfloat16)
                positions = torch.arange(states.shape[1], device=policy.device)[None]
                swap = (positions < torch.tensor(spans, device=policy.device)[:, None]) | text_batch.pad
                states = torch.where(swap[..., None], condition, states)
            details = []
            answers = decode_text_states(states, policy.text_head(states), policy.text_encoder,
                                         policy.config.qa_answer_window, details, spans=spans)
            window_states = (torch.stack([row[span:span + policy.config.qa_answer_window]
                                          for row, span in zip(states, spans)])
                             if spans is not None else states[:, :policy.config.qa_answer_window])
            window_answers = decode_text_states(window_states, policy.text_head(window_states), policy.text_encoder,
                                                policy.config.qa_answer_window)
            reference_ids = torch.tensor([item["token_ids_64"] for item in batch], device=policy.device)
            reference_states = policy.text_encoder.model(
                input_ids=reference_ids, attention_mask=torch.ones_like(reference_ids)
            ).last_hidden_state / TEXT_LATENT_STD
            reference_tokens = policy.text_head(reference_states).argmax(-1).cpu()
        for item, answer, window_answer, detail, tokens in zip(batch, answers, window_answers, details, reference_tokens):
            controls["training_answer_states"].append({
                "question_id": item["question_id"], "expected": clean_answer(item["answer"]),
                "answer": answer, "empty_reason": detail["empty_reason"],
                "state_rms": detail["state_rms"],
            })
            controls["training_answer_states_fixed_window"].append({
                "question_id": item["question_id"], "expected": clean_answer(item["answer"]),
                "answer": window_answer,
            })
            reference_answer = clean_answer(policy.text_encoder.decode(first_eos_answer(
                tokens, item["answer_tok_start"], 12)))
            controls["reference_caption_states"].append({
                "question_id": item["question_id"], "expected": clean_answer(item["answer"]),
                "answer": reference_answer,
            })
    return {
        "purpose": "Text encoder/head reconstruction only; ground truth is supplied. NOT model VQA accuracy.",
        "results": {
            name: {"n": len(rows), "exact_reconstruction": sum(row["answer"] == row["expected"] for row in rows) / len(rows),
                   "empty": sum(not row["answer"] for row in rows), "rows": rows}
            for name, rows in controls.items()
        },
    }


def run(checkpoints, result_root, *, weights="ema_fast", batch=32, steps=16, append_short_answer=False):
    profile = load_profile(checkpoint=checkpoints[0], result_root=result_root, batch=batch,
                           append_short_answer=append_short_answer, rng_mode="legacy_batch_offset")
    config = profile["config"]
    config.update(weights=weights, steps=steps)
    root = writable_output_path(result_root)
    config["output_root"] = str(root)
    snapshots = {}
    for checkpoint in checkpoints:
        profile["config"]["checkpoint"] = str(Path(checkpoint).absolute())
        check_inputs(profile)
        status = Path(checkpoint).stat()
        snapshots[str(checkpoint)] = {"size_bytes": status.st_size, "mtime_ns": status.st_mtime_ns}
    config["checkpoint"] = str(Path(checkpoints[0]).absolute())
    probe_path = Path(profile["probe_root"]) / "vqav2_n1000/probe_shard0.json"
    probe_bytes = probe_path.read_bytes()
    probe = json.loads(probe_bytes)
    benchmark = get_benchmark("vqav2_n1000")
    if len(probe["items"]) != 1000:
        raise ValueError("use the published fixed 1000-question probe, not a resampled subset")
    root.mkdir(parents=True, exist_ok=False)
    os.environ.update(runtime_environment(config))
    for variable in ("HF_HOME", "TORCH_HOME", "XDG_CACHE_HOME", "TMPDIR"):
        Path(os.environ[variable]).mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    import juice

    juice_root = Path(juice.__file__).resolve().parent
    provenance = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "checkpoints": snapshots, "inference": config,
        "probe": str(probe_path),
        "training_code_root": str(juice_root),
    }
    write_json(root / "run.json", provenance)
    summary = []
    policy = None
    architecture = objectives = split = None
    try:
        for checkpoint in checkpoints:
            started = time.monotonic()
            status = Path(checkpoint).stat()
            if snapshots[str(checkpoint)] != {"size_bytes": status.st_size, "mtime_ns": status.st_mtime_ns}:
                raise ValueError("checkpoint changed since the evaluation snapshot")
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
            if policy is None:
                architecture, objectives, split = payload["architecture"], payload["objective_names"], payload["validation_split_sha256"]
                policy = CheckpointPolicy.from_checkpoint(checkpoint, weights=weights, steps=steps,
                                                          text_head=config["text_head"])
            else:
                if (payload["architecture"] != architecture or payload["objective_names"] != objectives
                        or payload["validation_split_sha256"] != split or payload["config"] != policy.config.__dict__):
                    raise ValueError("checkpoint architecture/config/holdout changed; do not pool this trend")
                policy.model.load_state_dict(payload[weights], strict=True)
            checkpoint_step = payload["step"]
            del payload
            folder = root / f"checkpoint_{checkpoint_step:06d}"
            folder.mkdir(exist_ok=False)
            diagnostics = []

            def progress(answered, total):
                print(json.dumps({"step": checkpoint_step, "answered": answered, "total": total,
                                  "seconds": round(time.monotonic() - started, 2)}), flush=True)

            rows = predict_probe(policy, probe["items"], profile["image_root"], batch, seed=0,
                                 diagnostics=diagnostics, progress=progress, benchmark=benchmark,
                                 append_short_answer=append_short_answer)
            metadata = {
                "category": "vqa", **probe["meta"], "checkpoint": str(checkpoint), "weight_variant": weights,
                "text_head": config["text_head"], "t5_dir": config["t5_dir"], "vision_dir": config["vision_dir"],
                "model_adapter": "uflow", **policy.vqa_metadata, "steps": steps,
                "seed": 0, "batch": batch, "append_short_answer": append_short_answer,
                "rng_mode": "legacy_batch_offset",
                "text_policy": "reference_inputs_no_extra_oov_filter", "text_canvas": policy.config.text_canvas,
                "probe": str(probe_path),
                "n_items": 1000, "n_answered": len(rows), "validation_split_sha256": split,
            }
            write_json(folder / "answers.json", {"meta": metadata, "rows": rows})
            write_json(folder / "diagnostics.json", {"meta": metadata, "rows": diagnostics})
            metrics = score_files("vqav2_n1000", probe_path.parent, [folder / "answers.json"])
            write_json(folder / "metrics.json", metrics)
            summary.append({
                "step": checkpoint_step, "weights": weights, "n": metrics["n"], "accuracy": metrics["accuracy"],
                "per_answer_type": metrics["per_answer_type"],
                "empty": sum(not row["answer"] for row in rows),
                "empty_reasons": dict(Counter(row["empty_reason"] for row in diagnostics if row["empty_reason"])),
                "nonfinite_states": sum(not row["state_finite"] for row in diagnostics),
                "nonfinite_logits": sum(not row["logits_finite"] for row in diagnostics),
                "seconds": round(time.monotonic() - started, 2),
            })
            write_json(folder / "COMPLETED.json", summary[-1])
            print(json.dumps(summary[-1]), flush=True)
        control_items = [{**item, "question": benchmark.format_prompt(item, append_short_answer=append_short_answer)}
                         for item in probe["items"]]
        write_json(root / "head_controls.json", head_controls(policy, control_items, batch))
        write_json(root / "summary.json", summary)
        write_json(root / "COMPLETED.json", {"results": summary, "finished_at": datetime.now(timezone.utc).isoformat()})
    except Exception as error:
        write_json(root / "FAILED.json", {"error": str(error), "completed_results": summary})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--result-root", required=True)
    parser.add_argument("--weights", choices=("model", "ema", "ema_fast"), default="ema_fast")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--append-short-answer", action="store_true")
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("steps must be positive")
    run(args.checkpoints, args.result_root, weights=args.weights, batch=args.batch, steps=args.steps,
        append_short_answer=args.append_short_answer)


if __name__ == "__main__":
    main()
