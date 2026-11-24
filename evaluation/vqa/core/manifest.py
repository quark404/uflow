"""Frozen VQA inputs and the two identities shared by workers and scoring."""

import hashlib
import json
from pathlib import Path

from evaluation.vqa.core.registry import get_benchmark

RNG_MODES = ("per_question_v1", "legacy_batch_offset")
EVAL_FIELDS = frozenset(("benchmark", "dataset_fingerprint", "prompt_policy", "num_steps",
                         "cfg_scale", "rng_mode", "seed", "visual_protocol", "scorer_version"))


def canonical_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def question_seed(seed, benchmark, question_id):
    key = canonical_json(["per_question_v1", seed, benchmark, question_id]).encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")


def dataset(profile, name):
    directory = Path(profile["probe_root"]) / name
    files = get_benchmark(name).probe_files(directory)
    shards = [json.loads(path.read_text())["items"] for path in files]
    items = [item for shard in shards for item in shard]
    ids = [item["question_id"] for item in items]
    if not ids or any(type(value) not in (int, str) for value in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"{name}: frozen question IDs must be nonempty and unique")
    annotations = directory / "annotations.json"
    drops = json.loads((directory / "drops.json").read_text())
    if drops["funnel"].get("kept", len(items)) != len(items):
        raise ValueError(f"{name}: frozen probes do not cover the published kept count")
    return {"items": items, "annotations": json.loads(annotations.read_text())["annotations"]
            if annotations.is_file() else [], "drops": drops,
            "shard_sizes": [len(shard) for shard in shards]}


def evaluation_identity(name, data, config, cfg_scale):
    benchmark = get_benchmark(name)
    identity = {
        "benchmark": name,
        "dataset_fingerprint": hashlib.sha256(canonical_json(
            {key: data[key] for key in ("items", "annotations", "drops")}).encode()).hexdigest(),
        "prompt_policy": {"version": "frozen_probe_v1",
                          "append_short_answer": config["append_short_answer"] and name == "vqav2_n1000"},
        "num_steps": config["steps"], "cfg_scale": cfg_scale,
        "rng_mode": config["rng_mode"], "seed": config["seed"],
        "visual_protocol": "single_image", "scorer_version": benchmark.scorer_version,
    }
    if config["rng_mode"] == "legacy_batch_offset":
        identity["legacy_layout"] = {"batch": config["batch"], "shard_sizes": data["shard_sizes"]}
    return identity


def model_identity(profile):
    config = profile["config"]
    path = Path(config["checkpoint"])
    release = profile["model"] == "juice_release"
    if release:
        payload = json.loads((path / "config.json").read_text())
        aligned = True
        canvas, window = payload.get("text_canvas", 128), payload["defaults"]["answer"]["answer_window"]
        default_cfg = payload["defaults"]["answer"]["cfg_scale"]
        assets = [path / "config.json", path / "model.safetensors"]
    else:
        import torch
        from juice.model.inference import checkpoint_language_protocol

        payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        saved = payload["config"]
        aligned = checkpoint_language_protocol(saved, payload["architecture"].get("action_dim", 0)) == "pre"
        canvas, window = saved["text_canvas"], saved["qa_answer_window"]
        default_cfg = 3. if aligned else 1.
        assets = [path]
    if aligned:
        from juice.model.pipeline import validate_joint_qa_canvas

        validate_joint_qa_canvas(canvas)
    scale = default_cfg if config["cfg_scale"] is None else config["cfg_scale"]
    if not aligned and scale != 1.:
        raise ValueError("the historical separate-QA sampler has no pre time-swap guidance")
    for key in ("text_head", "t5_dir", "vision_dir"):
        assets.extend(Path(config[key]) / name for name in ("config.json", "model.safetensors"))
    stats = {}
    for asset in assets:
        stat = asset.stat()
        stats[str(asset)] = [stat.st_size, stat.st_mtime_ns]
    return {
        "release_dir" if release else "checkpoint_path": str(path),
        "weights_variant": config["weights"], "text_head_path": config["text_head"],
        "architecture_mode": "joint_qa" if aligned else "separate_v1",
        "text_canvas": canvas, "answer_window": window, "assets": stats,
        "device_type": config["device"].split(":")[0],
    }, scale


def work_chunks(names, datasets, chunk_size, rng_mode):
    chunks = []
    for name in names:
        data = datasets[name]
        start = 0
        sizes = (data["shard_sizes"] if rng_mode == "legacy_batch_offset" else
                 [min(chunk_size, len(data["items"]) - offset)
                  for offset in range(0, len(data["items"]), chunk_size)])
        for size in sizes:
            if size:
                chunks.append({"id": len(chunks), "benchmark": name, "start": start, "stop": start + size})
            start += size
    return chunks
