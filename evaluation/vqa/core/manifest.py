"""Frozen VQA inputs and the two identities shared by workers and scoring."""

import hashlib
import json
from pathlib import Path

from evaluation.vqa.core.registry import FULL_PROBE_COUNTS, get_benchmark

RNG_MODES = ("per_question_v1", "legacy_batch_offset")
DEFAULT_CANVAS_BUCKETS = (128, 256, 512, 768, 1024)
PROBE_FIELDS = ("probe_root", "image_root", "new_probe_root", "full_probe_root")
EVAL_FIELDS = frozenset(("benchmark", "dataset_fingerprint", "prompt_policy", "num_steps",
                         "cfg_scale", "rng_mode", "seed", "visual_protocol", "scorer_version"))


def canonical_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def question_seed(seed, benchmark, question_id):
    key = canonical_json(["per_question_v1", seed, benchmark, question_id]).encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")


def dataset_roots(profile, name):
    if get_benchmark(name).native_probe:
        root = Path(profile["new_probe_root"])
        return root / name, str(root)
    if profile.get("full_probe_root") and name in FULL_PROBE_COUNTS:
        root = Path(profile["full_probe_root"])
        return root / name, str(root)
    return Path(profile["probe_root"]) / name, profile["image_root"]


def bundle_profile(profile, bundle):
    bundle = Path(bundle).resolve()
    fields = {Path(path).name: path for path in profile.get("portable_probe_roots", {}).values()}
    relocated = {}
    for field in PROBE_FIELDS:
        if field in fields:
            path = (bundle / fields[field]).resolve()
            if not path.is_relative_to(bundle):
                raise ValueError(f"{field} escapes the frozen VQA bundle")
            relocated[field] = str(path)
    return {**profile, **relocated}


def dataset(profile, name):
    directory, image_root = dataset_roots(profile, name)
    benchmark = get_benchmark(name)
    full = profile.get("full_probe_root") and name in FULL_PROBE_COUNTS
    if (benchmark.native_probe or full) and not (directory / "BUILD_COMPLETED.json").is_file():
        raise FileNotFoundError(f"{name}: no complete probe at {directory}; build it with core.probes")
    files = benchmark.probe_files(directory)
    shards = [json.loads(path.read_text())["items"] for path in files]
    items = [item for shard in shards for item in shard]
    ids = [item["question_id"] for item in items]
    if not ids or any(type(value) not in (int, str) for value in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"{name}: frozen question IDs must be nonempty and unique")
    annotations = directory / "annotations.json"
    drops = json.loads((directory / "drops.json").read_text())
    if drops["funnel"].get("kept", len(items)) != len(items):
        raise ValueError(f"{name}: frozen probes do not cover the published kept count")
    if full and (drops.get("probe_protocol") != "full_no_length_filter_v1" or len(items) != FULL_PROBE_COUNTS[name]):
        raise ValueError(f"{name}: --full-probe-root requires a validated full probe at {directory}")
    return {"items": items, "image_root": image_root, "annotations": json.loads(annotations.read_text())["annotations"]
            if annotations.is_file() else [], "drops": drops,
            "shard_sizes": [len(shard) for shard in shards]}


def canvas_identity(config, model):
    policy = config["canvas_policy"]
    if model["architecture_mode"] != "joint_qa":
        if policy.startswith("fixed:"):
            raise ValueError("fixed canvas is only supported by joint-QA")
        return {"canvas_policy": "checkpoint", "fixed_canvas": model["text_canvas"],
                "answer_window": model["answer_window"]}
    identity = {"canvas_policy": policy, "answer_window": model["answer_window"]}
    if policy == "bucket":
        identity["canvas_buckets"] = list(config["canvas_buckets"])
        identity["canvas_auto_extend"] = config.get("canvas_auto_extend", False)
    else:
        identity["fixed_canvas"] = 128 if policy == "legacy_128" else int(policy.split(":")[1])
    return identity


def evaluation_identity(name, data, config, cfg_scale, model=None):
    benchmark = get_benchmark(name)
    identity = {
        "benchmark": name,
        "dataset_fingerprint": hashlib.sha256(canonical_json(
            {key: data[key] for key in ("items", "annotations", "drops")}).encode()).hexdigest(),
        "prompt_policy": {"version": benchmark.prompt_version,
                          "append_short_answer": config["append_short_answer"] and name == "vqav2_n1000"},
        "num_steps": config["steps"], "cfg_scale": cfg_scale,
        "rng_mode": config["rng_mode"], "seed": config["seed"],
        "visual_protocol": benchmark.visual_protocol, "scorer_version": benchmark.scorer_version,
    }
    if config["rng_mode"] == "legacy_batch_offset":
        identity["legacy_layout"] = {"batch": config["batch"], "shard_sizes": data["shard_sizes"]}
    if "canvas_policy" in config:
        identity.update(canvas_identity(config, model))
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

        with torch.device("meta"):
            payload = torch.load(path, map_location="meta", mmap=True, weights_only=True)
        if config["weights"] not in payload or not payload[config["weights"]]:
            raise ValueError(f"{path}: missing {config['weights']} weights")
        saved = payload["config"]
        aligned = checkpoint_language_protocol(saved, payload["architecture"].get("action_dim", 0)) == "pre"
        canvas, window = saved["text_canvas"], saved["qa_answer_window"]
        default_cfg = 3. if aligned else 1.
        assets = [path]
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


def work_chunks(names, datasets, chunk_size, rng_mode, canvas_layout=None, canvas_mode=None):
    chunks = []
    for name in names:
        data = datasets[name]
        if canvas_mode == "bucket" or (canvas_mode and canvas_mode.startswith("fixed:")):
            groups = {}
            for index, (_, canvas) in enumerate(canvas_layout[name]):
                groups.setdefault(canvas, []).append(index)
            for canvas, indices in sorted(groups.items()):
                for offset in range(0, len(indices), chunk_size):
                    chunks.append({"id": len(chunks), "benchmark": name, "canvas_bucket": canvas,
                                   "indices": indices[offset:offset + chunk_size]})
            continue
        start = 0
        sizes = (data["shard_sizes"] if rng_mode == "legacy_batch_offset" else
                 [min(chunk_size, len(data["items"]) - offset)
                  for offset in range(0, len(data["items"]), chunk_size)])
        for size in sizes:
            if size:
                chunks.append({"id": len(chunks), "benchmark": name, "start": start, "stop": start + size})
            start += size
    return chunks
