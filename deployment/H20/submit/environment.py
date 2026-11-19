"""Prepare node-local caches and offline encoder paths for H20 training."""

import os
import sys
import tempfile
from pathlib import Path


def outside_bucket(path: str | Path) -> Path:
    original = Path(path).expanduser().absolute()
    resolved = original.resolve()
    bucket = Path("/horizon-bucket")
    if original.is_relative_to(bucket) or resolved.is_relative_to(bucket.resolve()):
        raise ValueError(f"Writing under /horizon-bucket is forbidden: {path}")
    return resolved


def prepare_environment(output_root: Path) -> None:
    sys.dont_write_bytecode = True
    cache_root = outside_bucket(output_root / ".cache")
    caches = {
        "HF_HOME": "huggingface", "HF_HUB_CACHE": "huggingface/hub",
        "HF_ASSETS_CACHE": "huggingface/assets", "HF_DATASETS_CACHE": "huggingface/datasets",
        "TRANSFORMERS_CACHE": "huggingface/hub", "XDG_CACHE_HOME": "xdg",
        "TORCH_HOME": "torch", "TORCHINDUCTOR_CACHE_DIR": "torchinductor",
        "TRITON_CACHE_DIR": "triton", "CUDA_CACHE_PATH": "cuda",
    }
    for name, folder in caches.items():
        destination = outside_bucket(cache_root / folder)
        destination.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(destination)
    outside_bucket("/tmp")
    os.environ["TMPDIR"] = "/tmp"
    tempfile.tempdir = "/tmp"
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      PYTHONDONTWRITEBYTECODE="1")
    model_root = Path("/horizon-bucket/robot_lab/users/yaoting.huang-labs")
    for name, folder in {"JUICE_T5_DIR": "flan-t5-small",
                         "JUICE_SIGLIP2_DIR": "siglip2-so400m-patch14-224"}.items():
        os.environ.setdefault(name, str(model_root / folder))
        if not Path(os.environ[name]).is_dir():
            raise FileNotFoundError(f"{name} is not a readable model directory: {os.environ[name]}")
