"""Answer isolated probe questions with the current mixed-training checkpoint."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from PIL import Image

from evaluation.outputs import new_output, writable_output_path


def predict_probe(policy, items, image_root, batch_size, *, seed=None, skip_batches=0, max_batches=0,
                  progress=None, diagnostics=None):
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    identities = [item["question_id"] for item in items]
    if len(set(identities)) != len(identities) or not items:
        raise ValueError("probe must be nonempty with unique question IDs")
    if type(skip_batches) is not int or type(max_batches) is not int or skip_batches < 0 or max_batches < 0:
        raise ValueError("batch partition offsets must be nonnegative integers")
    rows = []
    starts = list(range(0, len(items), batch_size))[skip_batches:]
    if max_batches:
        starts = starts[:max_batches]
    if not starts:
        raise ValueError("selected batch partition is empty")
    for start in starts:
        batch = items[start:start + batch_size]
        images = []
        try:
            for item in batch:
                with Image.open(Path(image_root) / item["image_file"]) as source:
                    images.append(source.convert("RGB"))
            if seed is not None and hasattr(policy, "generator"):
                policy.generator.manual_seed(seed + start)
            if diagnostics is None:
                answers = policy.answer(images, [item["question"] for item in batch])
            else:
                details = []
                answers = policy.answer(images, [item["question"] for item in batch], diagnostics=details)
                if len(details) != len(batch):
                    raise ValueError("VQA diagnostics must cover every question")
                diagnostics.extend({"question_id": item["question_id"], **detail}
                                   for item, detail in zip(batch, details))
            if len(answers) != len(batch):
                raise ValueError("VQA policy did not answer every question")
            rows.extend({"question_id": item["question_id"], "answer": answer}
                        for item, answer in zip(batch, answers))
            if progress is not None:
                progress(len(rows), len(items))
        finally:
            for image in images:
                image.close()
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text-head", required=True)
    parser.add_argument("--probe", required=True)
    parser.add_argument("--image-root", default="")
    parser.add_argument("--out", required=True)
    parser.add_argument("--diagnostics-out", help="optional generated-state/token/empty-answer evidence")
    parser.add_argument("--weights", choices=("model", "ema", "ema_fast"), default="ema_fast")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cfg-scale", type=float, default=None)
    parser.add_argument("--skip-batches", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=0)
    args = parser.parse_args(argv)
    destination = writable_output_path(args.out)
    if destination.exists():
        raise FileExistsError("choose a new result path; completed prediction JSON is not overwritten")
    if args.diagnostics_out:
        diagnostic_destination = writable_output_path(args.diagnostics_out)
        if diagnostic_destination == destination or diagnostic_destination.exists():
            raise FileExistsError("choose a separate new diagnostics path")
    from evaluation.vqa.run.suite import load_config, runtime_environment

    config = load_config()
    config["output_root"] = str(destination.parent)
    for field, variable in (("t5_dir", "JUICE_T5_DIR"), ("vision_dir", "JUICE_SIGLIP2_DIR")):
        config[field] = os.environ.get(variable) or config[field]
    environment = runtime_environment(config)
    for variable in ("HF_HOME", "TORCH_HOME", "XDG_CACHE_HOME", "TMPDIR"):
        Path(environment[variable]).mkdir(parents=True, exist_ok=True)
    os.environ.update(environment)
    from deployment.model_server.policy import CheckpointPolicy

    probe_path = Path(args.probe)
    probe_bytes = probe_path.read_bytes()
    probe = json.loads(probe_bytes)
    started = time.monotonic()
    policy = CheckpointPolicy.from_checkpoint(
        args.checkpoint, device=args.device, weights=args.weights,
        steps=args.steps, seed=args.seed, text_head=args.text_head, cfg_scale=args.cfg_scale,
    )
    inference_started = time.monotonic()

    def report_progress(answered, total):
        if answered % (args.batch * 25) == 0 or answered == total:
            print(json.dumps({"event": "vqa_progress", "answered": answered, "total": total,
                              "elapsed_seconds": round(time.monotonic() - inference_started, 3)}), flush=True)

    diagnostics = [] if args.diagnostics_out else None
    rows = predict_probe(policy, probe["items"], args.image_root, args.batch, seed=args.seed,
                         skip_batches=args.skip_batches, max_batches=args.max_batches, progress=report_progress,
                         diagnostics=diagnostics)
    metadata = {"category": "vqa", "checkpoint": args.checkpoint, "weight_variant": args.weights,
                "t5_dir": config["t5_dir"], "vision_dir": config["vision_dir"],
                "text_head": args.text_head, "probe": args.probe, **probe.get("meta", {}),
                "model_adapter": "uflow", **policy.vqa_metadata,
                "text_policy": "reference_inputs_no_extra_oov_filter",
                "probe_sha256": hashlib.sha256(probe_bytes).hexdigest(),
                "steps": args.steps, "seed": args.seed, "batch": args.batch,
                "skip_batches": args.skip_batches, "max_batches": args.max_batches,
                "n_items": len(probe["items"]), "n_answered": len(rows),
                "model_load_seconds": round(inference_started - started, 3),
                "inference_seconds": round(time.monotonic() - inference_started, 3)}
    with new_output(args.out) as output:
        json.dump({"meta": metadata, "rows": rows}, output, indent=2)
    if args.diagnostics_out:
        with new_output(args.diagnostics_out) as output:
            json.dump({"meta": metadata, "rows": diagnostics}, output, indent=2)


if __name__ == "__main__":
    main()
