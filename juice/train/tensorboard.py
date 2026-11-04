"""Optional rank-zero scalar logging for local and cluster training."""

from __future__ import annotations

import json
import os
from pathlib import Path


def check_tensorboard_available(cfg):
    if cfg.tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as error:
            raise RuntimeError(
                "TensorBoard is enabled but unavailable. Install the project [tensorboard] extra "
                "locally or rebuild the cluster image with tensorboard; no packages are installed during training."
            ) from error


def tensorboard_directory(cfg, run_directory):
    root = cfg.tensorboard_dir or os.environ.get("TENSORBOARD_DIR")
    directory = Path(root) / cfg.run_name if root else Path(run_directory) / "tensorboard"
    if any(path.is_relative_to("/horizon-bucket") for path in (directory.absolute(), directory.resolve())):
        raise ValueError("TensorBoard events must not be written to bucket inputs")
    return directory


def create_tensorboard_writer(cfg, run_directory, rank, start_step=0):
    if not cfg.tensorboard or rank != 0:
        return None
    check_tensorboard_available(cfg)
    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(
        log_dir=str(tensorboard_directory(cfg, run_directory)),
        max_queue=512, flush_secs=30, purge_step=start_step + 1 if start_step else None,
    )
    try:
        writer.add_text("run/config", "```json\n" + json.dumps(cfg.to_dict(), indent=2) + "\n```", start_step)
        writer.flush()
    except Exception:
        writer.close()
        raise
    return writer


def _write_scalars(writer, values, step):
    from tensorboard.compat.proto.summary_pb2 import Summary

    writer.file_writer.add_summary(
        Summary(value=[Summary.Value(tag=tag, simple_value=value) for tag, value in values.items()]), step,
    )


def write_training_scalars(writer, record):
    if writer is None:
        return
    groups = {
        "lr": "optim", "grad_norm": "optim",
        "sec_per_step": "performance", "last_step_seconds": "performance",
        "samples_per_second": "performance", "elapsed_seconds": "performance",
        "validation_seconds": "performance", "samples_seen": "performance",
        "peak_allocated_gib": "memory", "peak_reserved_gib": "memory",
    }
    values = {f"{groups.get(name, 'train')}/{name}": value for name, value in record.items()
              if name != "step" and type(value) in (float, int)}
    _write_scalars(writer, values, record["step"])


def write_validation_scalars(writer, record):
    if writer is None:
        return
    step = record["step"]
    values = {"validation/loss": record["loss"], "validation/seconds": record["seconds"],
              "validation/trajectory_episodes": record["trajectory_episodes"]}
    for domain, metrics in record["domains"].items():
        for name, value in metrics.items():
            if type(value) in (float, int):
                values[f"validation/{domain}/{name}"] = value
    _write_scalars(writer, values, step)
    writer.flush()
