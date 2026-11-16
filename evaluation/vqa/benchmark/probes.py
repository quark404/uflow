"""Build the reference probes using local T5 files and immutable output versions."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from evaluation.outputs import writable_output_path
from evaluation.vqa.benchmark.registry import BENCHMARKS, REFERENCE_COMMIT
from juice.eval.vqa_probes import build
from juice.model.representations import TEXT_CANVAS


def local_tokenizer(directory):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(directory), local_files_only=True, model_max_length=TEXT_CANVAS)


def build_probe(bench, source, output_root, *, tokenizer, images=None, coco_val2017=None, strict_counts=False):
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
    result = build(bench, source, image_dir, tokenizer, coco_val2017=coco_val2017)
    shards, drops = result["shards"], result["drops"]
    counts = [len(shard) for shard in shards]
    kept = sum(counts)
    funnel = {"total": kept + len(drops), "kept": kept, "dropped": len(drops),
              "dropped_by_reason": dict(Counter(drop["reason"] for drop in drops))}
    matches = counts == definition["shards"] and funnel["total"] == definition["total"]
    metadata = {"bench": bench, "split": definition["split"], "prompt_length": TEXT_CANVAS,
                "reference_commit": REFERENCE_COMMIT, "funnel": funnel, "n_shards": len(shards)}
    for shard, items in enumerate(shards):
        (output / f"probe_shard{shard}.json").write_text(json.dumps(
            {"meta": {**metadata, "shard": shard, "n": len(items)}, "items": items}))
    (output / "drops.json").write_text(json.dumps({"funnel": funnel, "drops": drops}))
    if result["annotations"] is not None:
        (output / "annotations.json").write_text(json.dumps({"annotations": result["annotations"]}))
    report = {"bench": bench, "source": str(source), **funnel, "shards": counts,
              "reference_counts_match": matches, "expected_shards": definition["shards"],
              "source_sha256_verified": False, "reference_commit": REFERENCE_COMMIT}
    if strict_counts and not matches:
        (output / "BUILD_FAILED.json").write_text(json.dumps(report, indent=2))
        raise ValueError("probe counts differ from the reference; no completion marker published")
    (output / "BUILD_COMPLETED.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", choices=list(BENCHMARKS), required=True)
    parser.add_argument("--src", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--images")
    parser.add_argument("--coco-val2017")
    parser.add_argument("--t5-dir", default=os.environ.get("JUICE_T5_DIR"))
    parser.add_argument("--strict-reference-counts", action="store_true")
    args = parser.parse_args()
    if not args.t5_dir:
        parser.error("use --t5-dir or JUICE_T5_DIR; benchmark preparation does not download encoders")
    report = build_probe(args.bench, args.src, args.out, tokenizer=local_tokenizer(args.t5_dir),
                         images=args.images, coco_val2017=args.coco_val2017,
                         strict_counts=args.strict_reference_counts)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
