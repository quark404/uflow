"""Trusted platform settings shared by the canonical training submitters."""

from copy import deepcopy
from pathlib import Path

import yaml


_DOCUMENT = yaml.safe_load(Path(__file__).with_suffix(".yaml").read_text())
if _DOCUMENT["schema"] != 1:
    raise ValueError("unsupported cluster profile schema")

STORAGE = _DOCUMENT["storage"]
IMAGES = _DOCUMENT["images"]
QUEUES = _DOCUMENT["queues"]
HARDWARE_FIELDS = {
    "micro_batch_size": int,
    "grad_accum_steps": int,
    "trajectory_checkpoint_every": int,
    "trajectory_io_threads": int,
    "mixed_pin_memory": bool,
    "mixed_non_blocking": bool,
    "mixed_copy_stream": bool,
    "gc_after_first_step": str,
    "trajectory_io_threads": int,
    "mixed_pin_memory": bool,
    "mixed_non_blocking": bool,
    "mixed_copy_stream": bool,
    "gc_after_first_step": str,
    "ddp_bf16_compress": bool,
    "mmrit_sdpa_backend": str,
}


def hardware_overrides(profile):
    overrides = profile.get("hardware", {})
    if not isinstance(overrides, dict) or any(
        name not in HARDWARE_FIELDS or type(value) is not HARDWARE_FIELDS[name]
        for name, value in overrides.items()
    ):
        raise ValueError(f"{profile['name']}: only typed hardware fields may override a locked recipe")
    return overrides


def bucket_root(path, storage):
    path = Path(path)
    mount = Path(storage["bucket_mount"])
    if path.is_absolute() and ".." not in path.parts:
        for bucket in storage["buckets"].split(","):
            root = mount / bucket
            if path.is_relative_to(root) and path != root:
                return root
    raise ValueError(f"path is not on a configured Bucket mount: {path}")


def cluster_profile(name):
    if name not in _DOCUMENT["profiles"]:
        raise ValueError(f"unknown cluster profile: {name}")
    profile = _DOCUMENT["profiles"][name]
    if (profile["backend"] not in ("h20", "5090") or profile["nccl"] not in ("fabric", "loopback")
            or any(type(profile[field]) is not int or profile[field] < 1 for field in ("nodes", "gpus_per_node"))):
        raise ValueError(f"invalid cluster profile: {name}")
    profile = deepcopy({**profile, "name": name})
    hardware_overrides(profile)
    image = IMAGES["h20"] if profile["backend"] == "h20" else (
        IMAGES["gpu5090"].split(":", 1)[0] + "@" + IMAGES[profile["digest"]])
    runtime = _DOCUMENT["runtime"].get(profile["backend"], {})
    return {**profile, **QUEUES[profile["target"]], "image": image, "storage": dict(STORAGE),
            "runtime": deepcopy(runtime)}


def gpu5090_targets():
    targets = {}
    for name in _DOCUMENT["profiles"]:
        profile = cluster_profile(name)
        if profile["backend"] == "5090":
            nodes, cluster = targets.setdefault(profile["queue"], ([], profile["cluster"]))
            if cluster != profile["cluster"]:
                raise ValueError("a queue cannot map to multiple clusters")
            nodes.append(profile["nodes"])
    return {queue: (tuple(sorted(nodes)), cluster) for queue, (nodes, cluster) in targets.items()}
