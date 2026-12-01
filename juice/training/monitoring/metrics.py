"""Project reduced metrics onto the shared stdout, JSONL and TensorBoard schema."""

import torch
import torch.distributed as dist

from juice.training.monitoring.profiling import process_rss_gib
from juice.training.objectives.vla import TASKS, summarize_vla_metrics


def step_usage(profiler, step_seconds, peak_gib, device, rank, world):
    """Keep rank waits in distinct slots of the existing MAX; ties select the lowest rank."""
    waits = [0.] * world
    waits[rank] = profiler.data_wait_s
    rss = process_rss_gib()
    usage = torch.tensor([step_seconds, peak_gib, *profiler.domain_wait_s.values(), rss, *waits], device=device)
    if world > 1:
        dist.all_reduce(usage, op=dist.ReduceOp.MAX)
    if rank == 0:
        step, peak, vqa, trajectory, rss_max, *rank_waits = usage.tolist()
        slowest = max(range(world), key=rank_waits.__getitem__)
        return {"last_step_seconds": step, "peak_allocated_gib": peak, "data_wait_s": rank_waits[slowest],
                "data_wait_vqa_s": vqa, "data_wait_trajectory_s": trajectory, "data_wait_max_rank": slowest,
                "rss_max_gib": rss_max, "rss_rank0_gib": rss}


def vla_loss_fields(summary, reduced, *, validation=False, detailed=False):
    fields = {"loss": summary["loss"]}
    for modality in "VLA":
        label = f"loss_target_{modality}"
        if reduced.get(f"diag_count_{label}", 0):
            name = f"loss_{modality}"
            fields[name] = summary[label if validation else name]
    for task, (_, targets, _) in TASKS.items():
        name = f"loss_task_{task}"
        active = [f"{name}_{modality}" for modality in targets
                  if reduced.get(f"diag_count_{name}_{modality}", 0)]
        if active:
            fields[name] = summary[name]
            if len(targets) > 1:
                fields.update((label, summary[label]) for label in active)
    if reduced.get("diag_count_loss_txt_qa_tail", 0):
        fields["loss_txt_qa_tail"] = summary["loss_txt_qa_tail"]
    if reduced.get("diag_count_loss_A_padding", 0):
        if reduced["diag_count_loss_A_native"]:
            fields["loss_A_native"] = summary["loss_A_native"]
        if summary["loss_A_padding"]:
            fields["loss_A_padding"] = summary["loss_A_padding"]
    fields.update((name, value) for name, value in summary.items()
                  if name.startswith("eef8_") and (detailed or not name.startswith("eef8_arm")))
    return fields


def training_loss_fields(reduced, cfg, world):
    if not cfg.action_dim:
        fields = {"loss": reduced["loss"]}
        if reduced["img_active_tokens"]:
            fields["loss_V"] = reduced["loss_img"]
        if reduced["txt_flow_tokens"]:
            fields["loss_L"] = reduced["loss_txt"]
            if reduced["rows_qa"] and cfg.qa_window_tail_weight:
                fields["loss_txt_qa_tail"] = reduced["loss_txt_qa_tail"]
        return fields
    if cfg.mixed_training:
        from juice.dataloader.mixed import summarize_mixed_metrics

        summary = summarize_mixed_metrics(reduced, cfg, world)
    else:
        summary = summarize_vla_metrics(reduced, cfg)
    fields = vla_loss_fields(summary, reduced, detailed=cfg.eef8_diagnostics_detailed)
    if cfg.mixed_training and not (cfg.trajectory_only_training or cfg.image_text_only_training):
        for domain in ("vqa", "trajectory"):
            if reduced[f"domain_{domain}"]:
                fields[f"loss_{domain}"] = summary[f"loss_{domain}"]
    return fields
