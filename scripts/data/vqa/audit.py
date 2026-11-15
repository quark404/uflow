"""Sample completed image/text LMDBs without changing sources or training state."""

from __future__ import annotations

import argparse
import bisect
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
from types import SimpleNamespace

from juice.dataloader.vqa.adapters.lmdb_vqa import checked_source, episode_records, read_episode
from juice.dataloader.common.lmdb_reader import ImageReader
from juice.model.representations import TEXT_ENCODER_ID, TEXT_ENCODER_REVISION


def positive_integer(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def local_tokenizer(canvas):
    from transformers import AutoTokenizer

    local = os.environ.get("JUICE_T5_DIR")
    if local:
        directory = Path(local).expanduser().resolve(strict=True)
        if not directory.is_dir():
            raise ValueError("JUICE_T5_DIR must name a local model directory")
        tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True, model_max_length=canvas)
        identity = {"local_directory": str(directory)}
    else:
        tokenizer = AutoTokenizer.from_pretrained(TEXT_ENCODER_ID, revision=TEXT_ENCODER_REVISION,
                                                   local_files_only=True, model_max_length=canvas)
        identity = {"model": TEXT_ENCODER_ID, "revision": TEXT_ENCODER_REVISION}
    return tokenizer, identity


def selected_members(collection, families, kinds):
    if collection.get("format") != "canonical_image_text_lmdb_v1" or not isinstance(collection.get("families"), dict):
        raise ValueError("not a canonical image/text collection")
    unknown = set(families) - set(collection["families"])
    if unknown:
        raise ValueError(f"unknown families: {sorted(unknown)}")
    selected = defaultdict(list)
    for family, details in collection["families"].items():
        if families and family not in families:
            continue
        for member in details["members"]:
            kind, spec = member["kind"], member["spec"]
            if kind not in kinds or spec.get("split") != "train":
                continue
            if spec.get("adapter") != f"lmdb_{kind}":
                raise ValueError(f"{family}: adapter does not match member kind")
            images, pairs = member.get("images"), member.get("pairs")
            if type(images) is not int or images <= 0 or type(pairs) is not int or pairs < 0:
                raise ValueError(f"{family}: invalid member counts")
            selected[(family, kind)].append(member)
    if not selected:
        raise ValueError("no matching completed train-split members")
    return {key: sorted(members, key=lambda member: (member["spec"]["root"], member["spec"]["source"]))
            for key, members in selected.items()}


def sample_members(members, count, seed):
    ends, total = [], 0
    for member in members:
        total += member["images"]
        ends.append(total)
    picks = sorted(random.Random(seed).sample(range(total), min(count, total)))
    result = defaultdict(list)
    for pick in picks:
        position = bisect.bisect_right(ends, pick)
        result[position].append(pick - (ends[position - 1] if position else 0))
    return result


def audit_group(family, kind, members, tokenizer, sample_count, seed, canvas, answer_window, mode, subset=None):
    seed_key = f"{seed}:{family}:{kind}" if subset is None else f"{seed}:{family}:{subset}"
    selection = sample_members(members, sample_count, seed_key)
    summary = Counter()
    errors, sampled_members = [], []
    cfg = SimpleNamespace(mixed_training=kind == "vqa" and mode == "mixed",
                          text_canvas=canvas, qa_answer_window=answer_window)
    with ImageReader() as reader:
        for position, indices in selection.items():
            member = members[position]
            spec = member["spec"]
            sampled = {"root": spec["root"], "source": spec["source"], "indices": indices}
            sampled_members.append(sampled)
            try:
                directory, marker = checked_source(spec, training=False)
                marker_hash = hashlib.sha256((directory / "COMPLETED.json").read_bytes()).hexdigest()
                sampled["marker_sha256"] = marker_hash
                if member.get("marker_sha256") and member["marker_sha256"] != marker_hash:
                    raise ValueError("completion marker differs from collection provenance")
                if marker.get("images") != member["images"] or marker.get("questions") != member["pairs"]:
                    raise ValueError("completion marker counts differ from collection")
                if reader.environment(directory / "index").stat()["entries"] != member["images"]:
                    raise ValueError("LMDB index count differs from completion marker")
            except Exception as error:
                errors.append({"root": spec["root"], "stage": "member", "error": f"{type(error).__name__}: {error}"})
                summary["member_errors"] += 1
                summary["groups_not_examined"] += len(indices)
                continue
            for index in indices:
                try:
                    episode = read_episode(reader, directory, index, spec)
                    _, pairs, image, frames = episode
                    category = "single" if len(image.keys) == 1 and frames is None else "multi_or_video"
                    counts = Counter()
                    records = episode_records(family, spec, directory, reader, index, tokenizer, cfg, counts,
                                              loaded_episode=episode)
                    summary.update(counts)
                    summary["groups_examined"] += 1
                    summary[f"{category}_groups"] += 1
                    summary[f"{category}_pairs"] += len(pairs)
                    summary[f"{category}_text_rules_pass"] += len(records)
                except Exception as error:
                    summary["record_errors"] += 1
                    summary["groups_not_examined"] += 1
                    errors.append({"root": spec["root"], "index": index, "stage": "record",
                                   "error": f"{type(error).__name__}: {error}"})
    return {"family": family, "kind": kind, "subset": subset,
            "available_groups": sum(member["images"] for member in members),
            "available_pairs": sum(member["pairs"] for member in members),
            "requested_groups": sum(map(len, selection.values())), "sampled_members": sampled_members,
            "counts": dict(summary), "errors": errors}


def audit(collection_path, tokenizer, tokenizer_identity, *, families=(), kinds=("vqa", "caption"),
          sample_count=20, seed=4242, canvas=128, answer_window=32, mode="mixed", stratify="family"):
    if min(sample_count, canvas, answer_window) < 1:
        raise ValueError("sample count, canvas, and answer window must be positive")
    if mode not in {"mixed", "base"}:
        raise ValueError("mode must be mixed or base")
    if stratify not in {"family", "subset"}:
        raise ValueError("stratify must be family or subset")
    payload = Path(collection_path).read_bytes()
    collection = json.loads(payload)
    selected = selected_members(collection, families, kinds)
    strata = []
    for (family, kind), members in sorted(selected.items()):
        if stratify == "family":
            strata.append((family, kind, None, members))
        else:
            by_subset = defaultdict(list)
            for member in members:
                subset = member.get("subset")
                if not isinstance(subset, str) or not subset.strip():
                    raise ValueError(f"{family}: subset is required for stratified sampling")
                by_subset[subset].append(member)
            strata.extend((family, kind, subset, values) for subset, values in sorted(by_subset.items()))
    groups = [audit_group(family, kind, members, tokenizer, sample_count, seed, canvas, answer_window, mode, subset)
              for family, kind, subset, members in strata]
    return {"format": "image_text_sample_audit_v1", "created_at": datetime.now(timezone.utc).isoformat(),
            "collection": {"path": str(Path(collection_path).resolve()),
                           "sha256": hashlib.sha256(payload).hexdigest(), "updated_at": collection.get("updated_at"),
                           "state": collection.get("state")},
            "parameters": {"seed": seed, "groups_per_stratum": sample_count, "stratify": stratify,
                           "groups_per_family_kind": sample_count if stratify == "family" else None, "text_canvas": canvas,
                           "qa_answer_window": answer_window, "vqa_text_mode": mode,
                           "tokenizer": tokenizer_identity},
            "scope": f"Uniform sample of image groups within each {stratify} and kind; train split only. "
                     "Text-rule counts are not training approval, pair-uniform estimates, image-decode checks, "
                     "cross-source deduplication, or evaluation-leakage checks.",
            "groups": groups, "has_errors": any(group["errors"] for group in groups)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True, type=Path)
    parser.add_argument("--family", action="append", default=[])
    parser.add_argument("--kind", choices=("vqa", "caption", "both"), default="both")
    parser.add_argument("--sample-groups", type=positive_integer, default=20)
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--text-canvas", type=positive_integer, default=128)
    parser.add_argument("--answer-window", type=positive_integer, default=32)
    parser.add_argument("--mode", choices=("mixed", "base"), default="mixed")
    parser.add_argument("--stratify", choices=("family", "subset"), default="family")
    args = parser.parse_args(argv)
    tokenizer, identity = local_tokenizer(args.text_canvas)
    kinds = ("vqa", "caption") if args.kind == "both" else (args.kind,)
    report = audit(args.collection, tokenizer, identity, families=args.family, kinds=kinds,
                   sample_count=args.sample_groups, seed=args.seed, canvas=args.text_canvas,
                   answer_window=args.answer_window, mode=args.mode, stratify=args.stratify)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(report["has_errors"])


if __name__ == "__main__":
    raise SystemExit(main())
