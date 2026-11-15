"""Optional rank-zero scalar logging for local and cluster training."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time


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
    from tensorboard.compat.proto.event_pb2 import Event, SessionLog

    directory = tensorboard_directory(cfg, run_directory)
    timestamps = []
    for path in directory.glob("events.out.tfevents.*"):
        timestamp = path.name.split(".")[3]
        if timestamp.isdigit():
            timestamps.append(int(timestamp))
    if timestamps:
        delay = max(timestamps) + 1 - time.time()
        if delay > 2:
            raise RuntimeError("TensorBoard event timestamps are in the future; check the system clock")
        if delay > 0:
            time.sleep(delay)
    writer = SummaryWriter(
        log_dir=str(directory),
        max_queue=512, flush_secs=30, purge_step=start_step + 1 if start_step else None,
    )
    try:
        if start_step or not timestamps:
            writer.file_writer.add_event(Event(step=start_step + 1 if start_step else 0,
                                              session_log=SessionLog(status=SessionLog.START)))
        writer.add_text("run/config", "```json\n" + json.dumps(cfg.to_dict(), indent=2) + "\n```", start_step)
        _write_scalars(writer, {"startup/writer_ready": 1.0}, start_step)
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
    from juice.training.objectives.vla import TASKS

    groups = {
        "lr": "optim", "grad_norm": "optim",
        "sec_per_step": "performance", "last_step_seconds": "performance",
        "samples_per_second": "performance", "elapsed_seconds": "performance",
        "validation_seconds": "performance", "samples_seen": "performance",
        "peak_allocated_gib": "memory", "peak_reserved_gib": "memory",
    }
    excluded = {f"weighted_loss_{modality}" for modality in "VLA" if f"loss_{modality}" in record}
    if "domain_vqa" in record:
        excluded.add("domain_trajectory")
    if "domain_vqa" in record and "loss_vqa" in record:
        excluded.add("loss_task_vqa_answer")
    if "last_step_seconds" in record:
        excluded.add("samples_per_second")
    for task, (_, targets, _) in TASKS.items():
        excluded.add(f"rows_{task}")
        for modality in "VLA":
            if modality not in targets or (len(targets) == 1 and f"loss_task_{task}" in record):
                excluded.add(f"loss_task_{task}_{modality}")
    values = {f"{groups.get(name, 'train')}/{name}": value for name, value in record.items()
              if name != "step" and name not in excluded and not name.startswith("rows_source_")
              and type(value) in (float, int)}
    _write_scalars(writer, values, record["step"])


def write_validation_scalars(writer, record):
    if writer is None:
        return
    step = record["step"]
    values = {"validation/loss": record["loss"], "validation/seconds": record["seconds"]}
    fields = {
        "vqa": {"loss": "validation/vqa/loss", "loss_target_L": "validation/loss_L"},
        "trajectory": {
            "loss": "validation/trajectory/loss",
            "loss_target_V": "validation/loss_V",
            "loss_target_A": "validation/loss_A",
            "loss_A_native": "validation/trajectory/loss_A_native",
            **{f"loss_task_{task}": f"validation/trajectory/loss_task_{task}"
               for task in ("action_policy", "goal_prediction", "world_model", "joint_va",
                            "world_model_no_language")},
        },
    }
    for domain, metrics in record["domains"].items():
        if domain == "trajectory":
            fields["trajectory"].update({name: f"validation/trajectory/{name}" for name in metrics
                                         if name.startswith("eef8_")})
        if domain == "vqa" and any(metrics.get(f"rows_{task}", 0) for task in
                                    ("caption_joint", "caption_t2i", "caption_i2t")):
            fields["vqa"] = {
                "loss": "validation/image_text/loss",
                "loss_target_L": "validation/image_text/loss_L",
                "loss_target_V": "validation/image_text/loss_V",
                **{f"loss_task_{task}": f"validation/image_text/loss_task_{task}"
                   for task in ("vqa_answer", "caption_joint", "caption_t2i", "caption_i2t")
                   if metrics.get(f"rows_{task}", 0)},
            }
        for name, tag in fields.get(domain, {}).items():
            value = metrics.get(name)
            if type(value) in (float, int):
                values[tag] = value
    _write_scalars(writer, values, step)
    writer.flush()
