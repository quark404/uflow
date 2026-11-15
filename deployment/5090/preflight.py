"""Verify the container, read-only mounts and frozen encoders before full preparation."""

import importlib.metadata
import hashlib
import json
import os
from pathlib import Path
import sys

import torch

from juice.model.representations import T5TextEncoder, build_image_encoder


def main():
    if sys.prefix != "/opt/juice-5090":
        raise RuntimeError("Use /opt/juice-5090/bin/python from the prepared container image")
    mounts = [line.split() for line in Path("/proc/mounts").read_text().splitlines()]
    bucket = [entry for entry in mounts if entry[1] == "/horizon-bucket"]
    if not bucket or "ro" not in bucket[-1][3].split(","):
        raise RuntimeError("Mount /horizon-bucket read-only before starting")
    expected = {"torch": "2.8.0+cu128", "torchvision": "0.23.0+cu128",
                "nvidia-nccl-cu12": "2.27.7", "transformers": "5.13.1"}
    packages = {name: importlib.metadata.version(name) for name in (
        *expected, "tokenizers", "huggingface_hub", "safetensors", "numpy", "pillow", "pyyaml", "lmdb")}
    for name, version in expected.items():
        if packages[name] != version:
            raise RuntimeError(f"{name}: expected {version}, got {packages[name]}")
    if torch.version.cuda != "12.8" or torch.cuda.nccl.version() != (2, 27, 3):
        raise RuntimeError("The selected base must retain CUDA 12.8 and its loaded NCCL 2.27.3")
    baseline = json.loads(Path("/opt/juice-base-runtime.json").read_text())
    for name, version in baseline["packages"].items():
        if importlib.metadata.version(name) != version:
            raise RuntimeError(f"Base runtime package changed: {name}")
        if Path(importlib.metadata.distribution(name).locate_file("")).resolve() != Path("/usr/local/lib/python3.10/dist-packages"):
            raise RuntimeError(f"Base runtime package was shadowed: {name}")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expose exactly one BF16-capable GPU")
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    if free_bytes / 2**30 < float(os.environ.get("JUICE_MIN_FREE_GPU_GIB", "30")):
        raise RuntimeError("The selected GPU has insufficient free memory")
    device = torch.device("cuda:0")
    weights = torch.randn(256, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    loss = (weights @ weights.T).float().square().mean()
    loss.backward()
    if not torch.isfinite(weights.grad).all():
        raise RuntimeError("BF16 backward produced nonfinite gradients")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        image_encoder = build_image_encoder("siglip2").to(device)
        image_features = image_encoder(torch.zeros(1, 3, 224, 224, device=device))
        text_encoder = T5TextEncoder(canvas=128).to(device)
    report = {
        "python": sys.version,
        "packages": packages,
        "cuda": torch.version.cuda,
        "nccl_loaded": torch.cuda.nccl.version(),
        "base_runtime": baseline,
        "gpu": torch.cuda.get_device_name(0),
        "capability": torch.cuda.get_device_capability(0),
        "free_gib_before_test": free_bytes / 2**30,
        "total_gib": total_bytes / 2**30,
        "bf16_backward_finite": True,
        "siglip_output_shape": list(image_features.shape),
        "t5_loaded": text_encoder is not None,
        "bucket_read_only": True,
        "models": {name: os.environ[name] for name in ("JUICE_T5_DIR", "JUICE_SIGLIP2_DIR")},
        "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                          for root in ("juice", "scripts", "configs", "data", "deployment/5090")
                          for path in sorted(Path(root).rglob("*"))
                          if path.is_file() and not path.is_symlink()
                          and (path.suffix in (".py", ".yaml", ".json", ".sh", ".txt") or path.name == "Dockerfile")},
    }
    torch.cuda.synchronize()
    Path(sys.argv[1]).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
