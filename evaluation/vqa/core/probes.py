"""Build the reference probes using local T5 files and immutable output versions."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from evaluation.outputs import writable_output_path
from evaluation.vqa.core.manifest import canvas_identity
from evaluation.vqa.core.registry import (
    BENCHMARKS, FULL_PROBE_COUNTS, PROTOCOL_EXCLUSIONS, REFERENCE_COMMIT, get_benchmark, protocol_scope,
)
from juice.eval.vqa_probes import build
from juice.model.representations import TEXT_CANVAS


def local_tokenizer(directory):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(directory), local_files_only=True, model_max_length=TEXT_CANVAS)


def build_probe(bench, source, output_root, *, tokenizer=None, images=None, coco_val2017=None, strict_counts=False,
                full=False):
    if full and (bench not in FULL_PROBE_COUNTS or strict_counts):
        raise ValueError("full probes require a supported legacy benchmark and cannot use --strict-reference-counts")
    if get_benchmark(bench).native_probe:
        from evaluation.vqa.native_probes import build_native_probe

        if images or coco_val2017:
            raise ValueError("native probes derive their image and mask files from --src")
        return build_native_probe(bench, source, output_root)
    definition = BENCHMARKS[bench]
    output = writable_output_path(Path(output_root) / bench)
    if output.exists():
        raise FileExistsError(f"choose a new probe version: {output}")
    if definition["image_dir"] and not images:
        raise ValueError(f"{bench} requires the read-only COCO images directory")
    if bench == "vqav2_n1000" and not coco_val2017:
        raise ValueError("vqav2_n1000 requires COCO val2017 for the fixed question subset")
    image_dir = images if definition["image_dir"] else writable_output_path(images or output / "images")
    output.mkdir(parents=True, exist_ok=False)
    result = build(bench, source, image_dir, tokenizer, coco_val2017=coco_val2017, full=full,
                   protocol_exclusions=PROTOCOL_EXCLUSIONS.get(bench, ()))
    shards, drops = result["shards"], result["drops"]
    counts = [len(shard) for shard in shards]
    kept = sum(counts)
    funnel = {"total": kept + len(drops), "kept": kept, "dropped": len(drops),
              "dropped_by_reason": dict(Counter(drop["reason"] for drop in drops))}
    matches = counts == definition["shards"] and funnel["total"] == definition["total"]
    metadata = {"bench": bench, "split": definition["split"], "prompt_length": TEXT_CANVAS,
                "reference_commit": REFERENCE_COMMIT, "funnel": funnel, "n_shards": len(shards)}
    protocol = {"probe_protocol": "full_no_length_filter_v1"} if full else {}
    scope = protocol_scope(bench, funnel)
    if full and scope is not None:
        protocol["protocol_scope"] = scope
    metadata.update(protocol)
    if full:
        metadata.pop("prompt_length")
    for shard, items in enumerate(shards):
        (output / f"probe_shard{shard}.json").write_text(json.dumps(
            {"meta": {**metadata, "shard": shard, "n": len(items)}, "items": items}))
    (output / "drops.json").write_text(json.dumps({"funnel": funnel, "drops": drops, **protocol}))
    if result["annotations"] is not None:
        (output / "annotations.json").write_text(json.dumps({"annotations": result["annotations"]}))
    report = {"bench": bench, "source": str(source), **funnel, "shards": counts,
              "reference_counts_match": matches, "expected_shards": definition["shards"],
              "reference_commit": REFERENCE_COMMIT, **protocol}
    if full:
        report["full_counts_match"] = kept == FULL_PROBE_COUNTS[bench] and funnel["total"] == definition["total"]
        if not report["full_counts_match"]:
            (output / "BUILD_FAILED.json").write_text(json.dumps(report, indent=2))
            raise ValueError(f"{bench}: expected {FULL_PROBE_COUNTS[bench]} of {definition['total']} source questions, "
                             f"found {kept} of {funnel['total']}")
    if strict_counts and not matches:
        (output / "BUILD_FAILED.json").write_text(json.dumps(report, indent=2))
        raise ValueError("probe counts differ from the reference; no completion marker published")
    (output / "BUILD_COMPLETED.json").write_text(json.dumps(report, indent=2))
    return report


def plan_canvas_layout(tokenizer, datasets, model, config):
    from juice.tasks.planning import QA_TEMPLATE

    joint = model["architecture_mode"] == "joint_qa"
    identity = canvas_identity(config, model)
    mode = identity["canvas_policy"]
    buckets = identity["canvas_buckets"] if mode == "bucket" else [identity["fixed_canvas"]]
    auto_extend = identity.get("canvas_auto_extend", False)
    reserve = (1 if mode == "legacy_128" else max(1, model["answer_window"])) if joint else 0
    limit = buckets[-1] - reserve
    errors, layout = [], {}
    for name, data in datasets.items():
        benchmark = get_benchmark(name)
        prompts = [benchmark.format_prompt(item, append_short_answer=config["append_short_answer"])
                   for item in data["items"]]
        if joint:
            prompts = [QA_TEMPLATE.format(question=prompt) for prompt in prompts]
        lengths = [len(tokens) for tokens in tokenizer(prompts, add_special_tokens=not joint,
                                                      truncation=False, verbose=False)["input_ids"]]
        overflow = [{"question_id": item["question_id"], "required_canvas": length + reserve}
                    for item, length in zip(data["items"], lengths) if length > limit]
        if overflow and not auto_extend:
            errors.append(f"{name}: {len(overflow)}/{len(lengths)} prompts exceed {limit} available tokens; "
                          f"max={max(lengths)}, first overflows={overflow[:8]}")
        else:
            layout[name] = [[length, next((bucket for bucket in buckets if length + reserve <= bucket),
                                          ((length + reserve + 63) // 64) * 64)]
                            for length in lengths]
    if errors:
        raise ValueError("VQA prompts do not fit; will not truncate, filter or shorten the answer window:\n"
                         + "\n".join(errors))
    return layout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", choices=list(BENCHMARKS), required=True)
    parser.add_argument("--src", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--images")
    parser.add_argument("--coco-val2017")
    parser.add_argument("--t5-dir", default=os.environ.get("JUICE_T5_DIR"))
    parser.add_argument("--strict-reference-counts", action="store_true")
    parser.add_argument("--full", action="store_true", help="build an independent probe without length/answer filtering")
    args = parser.parse_args()
    native = get_benchmark(args.bench).native_probe
    if not native and not args.full and not args.t5_dir:
        parser.error("use --t5-dir or JUICE_T5_DIR; benchmark preparation does not download encoders")
    report = build_probe(args.bench, args.src, args.out,
                         tokenizer=None if native or args.full else local_tokenizer(args.t5_dir),
                         images=args.images, coco_val2017=args.coco_val2017,
                         strict_counts=args.strict_reference_counts, full=args.full)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
