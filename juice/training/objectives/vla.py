"""Variable-group flow objectives with optional proprioceptive state conditioning.

Current vision / instruction are separate from future vision / language plan.
Actions always use normalized physical coordinates; adapters live inside MMRiT.
"""
import math
from contextlib import nullcontext
import torch
import torch.distributed as dist
from juice.model.action import EEF8_SLOT_MASK
from juice.training.objectives.loss import T_EPS, flow_denominator, sample_time

CAPTION_TASKS = ("caption_joint", "caption_t2i", "caption_i2t")

# (extra clean target groups, generated groups, use instruction)
TASKS = {
    "action_policy": ("", "A", True),
    "world_model": ("A", "V", True),
    "language_planning": ("", "L", True),
    "inverse_dynamics": ("V", "A", True),
    "goal_prediction": ("", "V", True),
    "task_understanding": ("", "L", False),
    "plan_conditioned_action": ("L", "A", True),
    "goal_conditioned_action": ("V", "A", True),
    "joint_va": ("", "VA", True),
    "joint_la": ("", "LA", True),
    "joint_lv": ("", "LV", True),
    "joint_lva": ("", "VLA", True),
    "vqa_answer": ("", "L", True),
    "world_model_no_language": ("A", "V", False),
    "caption_joint": ("", "VL", False),
    "caption_t2i": ("L", "V", False),
    "caption_i2t": ("", "L", False),
}


def validate_tasks(tasks):
    if not tasks or any(not math.isfinite(w) or w < 0 for w in tasks.values()) or sum(tasks.values()) <= 0:
        raise ValueError("vla_tasks needs finite nonnegative weights with positive total")
    if set(tasks) - TASKS.keys():
        raise ValueError(f"unknown VLA tasks: {set(tasks) - TASKS.keys()}")


def active_target_masks(enc, objective, targets=None):
    goal_rows = (objective == list(TASKS).index("goal_prediction")) | (objective == list(TASKS).index("goal_conditioned_action"))
    understanding = objective == list(TASKS).index("task_understanding")
    masks = {}
    for modality in "VLA":
        target = (torch.tensor([modality in definition[1] for definition in TASKS.values()], device=objective.device)
                  if targets is None else targets[modality])[objective, None]
        valid = enc["valid"][modality].bool() & enc["present"][modality][:, None]
        if modality == "V":
            valid = torch.where(goal_rows[:, None], enc["goal_valid"], valid)
        if modality == "L":
            valid = torch.where(understanding[:, None], enc["instruction_mask"], valid)
        masks[modality] = target & valid
    return masks


def vla_target_counts(enc, cfg):
    active = active_target_masks(enc, enc["task_ids"])
    counts = [active[modality].sum() for modality in "VLA"]
    if cfg.action_mode == "heterogeneous":
        counts[2] = (enc["action_dim_mask"] & active["A"][..., None]).any(-1).any(-1).sum()
    elif getattr(cfg, "action_padding_mask_mode", "none") == EEF8_SLOT_MASK:
        counts[2] = (enc["action_dim_mask"].any(-1) & active["A"]).sum()
    return torch.stack(counts).float()


def task_sampling_weights(enc, cfg):
    batch_size, device = enc["A"].shape[0], enc["A"].device
    tasks = list(cfg.vla_tasks)
    def available(task, modality):
        if modality == "V" and task in ("goal_prediction", "goal_conditioned_action"):
            return enc["goal_present"]
        if modality == "L" and task == "task_understanding":
            return torch.ones(batch_size, device=device, dtype=torch.bool)
        return enc["present"][modality]
    eligible = torch.stack([torch.stack([available(t, m) for m in set(TASKS[t][0] + TASKS[t][1])]).all(0)
                            for t in tasks], 1)
    if "task_ids" in enc:
        requested = enc["task_ids"]
        if requested.shape != (batch_size,) or requested.dtype != torch.long:
            raise ValueError("explicit trajectory task_ids must be long [B]")
        configured = torch.tensor([list(TASKS).index(task) for task in tasks], device=device)
        eligible &= requested[:, None] == configured[None]
    weights = torch.tensor(list(cfg.vla_tasks.values()), device=device, dtype=torch.float32)[None] * eligible
    if bool((weights.sum(1) == 0).any()):
        raise ValueError("sample has no eligible configured task; supply required target groups or change task mixture")
    return weights


def prepare_task_sampling(enc, cfg):
    if not getattr(cfg, "mixed_training", False) or "task_ids" not in enc:
        raise ValueError("prepared tasks require mixed training and explicit task_ids")
    tensors = [enc["A"], enc["task_ids"], enc["goal_present"], *enc["present"].values()]
    if any(tensor.device.type != "cpu" for tensor in tensors):
        raise ValueError("task sampling must be prepared on CPU")
    tasks = list(cfg.vla_tasks)
    return {
        "weights": task_sampling_weights(enc, cfg),
        "objective": torch.tensor([list(TASKS).index(task) for task in tasks]),
        "flags": torch.tensor([
            [task in ("goal_prediction", "goal_conditioned_action") for task in tasks],
            [task == "task_understanding" for task in tasks],
            [TASKS[task][2] for task in tasks],
            *[[modality in TASKS[task][1] for task in tasks] for modality in "VLA"],
            *[[modality in TASKS[task][0] for task in tasks] for modality in "VLA"],
        ]),
        "all_targets": torch.tensor([[modality in definition[1] for definition in TASKS.values()]
                                     for modality in "VLA"]),
    }


def sample_trajectory_time(modality, batch, cfg, device):
    if modality == "A" and getattr(cfg, "action_time_distribution", "logit_normal") == "beta_noise":
        noise_time = torch.rand(batch, device=device).pow(1.0 / 1.5).clamp_max(0.999)
        return 1.0 - noise_time
    parameters = {
        "V": (cfg.t_lognorm_mu, cfg.t_lognorm_sigma, cfg.t_shift),
        "L": (cfg.text_t_mu, cfg.text_t_sigma, cfg.text_t_shift),
        "A": (cfg.action_t_mu, cfg.action_t_sigma, cfg.action_t_shift),
    }
    return sample_time(batch, *parameters[modality], device)


def vla_flow_loss(model, enc, cfg, *, loss_normalization=None, reduce_metrics=True, profiler=None,
                  record_eef8_diagnostics=False):
    """Keep window-normalized loss local and preserve global diagnostic sums under the step's rank mean."""
    if enc.get("image_text", False):
        from juice.training.objectives.pre_vl import image_text_loss

        loss, metrics = image_text_loss(model, enc, cfg)
        if record_eef8_diagnostics:
            from juice.training.monitoring.eef8_diagnostics import eef8_diagnostic_labels

            zero = loss.detach().new_zeros(())
            metrics.update((f"diag_{kind}_{label}", zero)
                           for label in eef8_diagnostic_labels(cfg.eef8_diagnostics) for kind in ("sum", "count"))
        return loss, metrics
    states = {m: enc[m].float() for m in "VLA"}
    heterogeneous = getattr(cfg, "action_mode", "fixed") == "heterogeneous"
    slot_mask = getattr(cfg, "action_padding_mask_mode", "none") == EEF8_SLOT_MASK
    dim_mask = enc["action_dim_mask"] if heterogeneous or slot_mask else None
    action_kwargs = {}
    if "state" in enc:
        state_mask = enc["state_mask"]
        dropout = getattr(cfg, "state_dropout_prob", 0.0)
        if dropout and model.training:
            keep = torch.rand(state_mask.shape[0], device=state_mask.device) >= dropout
            state_mask = state_mask & keep[:, None]
        action_kwargs.update(state_condition=enc["state"], state_condition_mask=state_mask)
    if heterogeneous:
        action_kwargs.update(action_dim_mask=dim_mask, action_layout_ids=enc["action_layout_ids"])
    if dim_mask is not None:
        states["A"] = torch.where(dim_mask, states["A"], torch.zeros_like(states["A"]))
    b, device = states["A"].shape[0], states["A"].device
    tasks = list(cfg.vla_tasks)
    sampling = None
    if getattr(cfg, "mixed_prepare_tasks", False) and loss_normalization is not None:
        if not getattr(cfg, "mixed_training", False) or "task_sampling" not in enc:
            raise ValueError("mixed_prepare_tasks requires a prepared mixed window")
        sampling = enc["task_sampling"]
    weights = task_sampling_weights(enc, cfg) if sampling is None else sampling["weights"]
    choices = torch.multinomial(weights, 1).squeeze(1)
    objective = (torch.tensor([list(TASKS).index(t) for t in tasks], device=device)
                 if sampling is None else sampling["objective"])[choices]
    goal_rows = (torch.tensor([t in ("goal_prediction", "goal_conditioned_action") for t in tasks], device=device)
                 if sampling is None else sampling["flags"][0])[choices]
    understanding = (torch.tensor([t == "task_understanding" for t in tasks], device=device)
                     if sampling is None else sampling["flags"][1])[choices]
    states["V"] = torch.where(goal_rows[:, None, None], enc["goal_vision"].float(), states["V"])
    states["L"] = torch.where(understanding[:, None, None], enc["instruction"].float(), states["L"])
    times, noisy, visible = {}, {}, {}
    predict_action_velocity = getattr(cfg, "action_prediction_target", "x") == "v"
    active = active_target_masks(enc, objective, None if sampling is None else dict(zip("VLA", sampling["all_targets"])))
    for m, x in states.items():
        target = (torch.tensor([m in TASKS[t][1] for t in tasks], device=device)
                  if sampling is None else sampling["flags"][3 + "VLA".index(m)])[choices, None]
        condition = (torch.tensor([m in TASKS[t][0] for t in tasks], device=device)
                     if sampling is None else sampling["flags"][6 + "VLA".index(m)])[choices, None]
        valid = enc["valid"][m].bool() & enc["present"][m][:, None]
        if m == "V":
            valid = torch.where(goal_rows[:, None], enc["goal_valid"], valid)
        if m == "L":
            valid = torch.where(understanding[:, None], enc["instruction_mask"], valid)
        sampled_time = sample_trajectory_time(m, b, cfg, device)[:, None].expand(x.shape[:2])
        # No target length is exposed through attention or time embeddings.
        times[m] = torch.where(target, sampled_time, torch.ones_like(sampled_time))
        visible[m] = (condition & valid) | target.expand_as(valid)
        scale = {"V": cfg.noise_scale, "L": cfg.text_noise_scale, "A": cfg.action_noise_scale}[m]
        noise = torch.randn_like(x)
        if m == "A" and slot_mask:
            noise = torch.where(dim_mask, noise, 0)
        z = times[m][..., None] * x + (1 - times[m][..., None]) * noise * scale
        if m == "A" and predict_action_velocity:
            action_velocity = x - noise * scale
        noisy[m] = torch.where(visible[m][..., None], z, torch.zeros_like(z))
        if m == "A" and heterogeneous:
            noisy[m] = torch.where(dim_mask, noisy[m], torch.zeros_like(noisy[m]))
        if m == "A" and dim_mask is not None:
            visible[m] &= dim_mask.any(-1)
    use_instruction = (torch.tensor([TASKS[t][2] for t in tasks], device=device)
                       if sampling is None else sampling["flags"][2])[choices, None]
    instruction_mask = enc["instruction_mask"] & use_instruction
    with profiler.phase("model_forward") if profiler is not None else nullcontext():
        prediction = model(noisy["V"], times["V"], noisy["L"], times["L"], txt_key_mask=visible["L"],
            action=noisy["A"], t_action=times["A"], image_key_mask=visible["V"], action_key_mask=visible["A"],
            image_condition=enc["current_vision"], language_condition=enc["instruction"],
            image_condition_mask=enc["current_vision_mask"], language_condition_mask=instruction_mask, objective=objective, **action_kwargs)
    metrics, numerators, denominators, diagnostics = {}, [], [], {}
    for m, pred in zip("VLA", prediction):
        if m == "A" and predict_action_velocity:
            delta = pred - action_velocity
        else:
            floor = getattr(cfg, "action_flow_time_floor", T_EPS) if m == "A" else T_EPS
            delta = (pred - states[m]) / flow_denominator(
                times[m][..., None], getattr(cfg, "flow_time_weight_max", None), floor=floor)
        weight = active[m].float()
        if m == "A" and dim_mask is not None:
            elements = dim_mask & active[m][..., None]
            error = torch.where(elements, delta, torch.zeros_like(delta)).square()
            counts = elements.sum(-1)
            if heterogeneous:
                counts = counts.sum(-1)
                row_sums = error.sum((1, 2)) / counts.clamp_min(1)
                row_counts = (counts > 0).float()
            else:
                weight = (counts > 0).float()
                row_sums = (error.sum(-1) / counts.clamp_min(1)).sum(-1)
                row_counts = weight.sum(-1)
            metrics["active_A_elements"] = counts.sum().detach()
        else:
            error = delta.square().mean(-1)
            row_sums = (error * weight).sum(-1)
            row_counts = weight.sum(-1)
        numerators.append(row_sums.sum())
        denominators.append(row_counts.sum())
        metrics[f"active_{m}"] = weight.sum().detach()
        diagnostics[f"loss_target_{m}"] = (row_sums.sum().detach(), row_counts.sum())
        diagnostics[f"time_{m}"] = ((times[m] * weight).sum().detach(), weight.sum())
        for task_index, task_name in enumerate(tasks):
            selected_rows = choices == task_index
            diagnostics[f"loss_task_{task_name}_{m}"] = (
                (row_sums.detach() * selected_rows).sum(), (row_counts * selected_rows).sum())
        if m == "A" and getattr(cfg, "action_mode", "fixed") == "padded":
            native_fields = torch.arange(pred.shape[-1], device=device)[None, None, :] < enc["action_native_dims"][:, None, None]
            for label, fields in (("native", native_fields), ("padding", ~native_fields)):
                selected_elements = active[m][..., None] & fields
                if slot_mask:
                    selected_elements &= dim_mask
                diagnostic_delta = (torch.where(selected_elements, delta.detach(), 0) if slot_mask else delta.detach())
                diagnostics[f"loss_A_{label}"] = (
                    (diagnostic_delta.square() * selected_elements).sum(), selected_elements.sum())
    local_sums = torch.stack(numerators)
    totals = torch.stack((torch.stack([*local_sums.detach().unbind(), *[pair[0] for pair in diagnostics.values()]]),
                          torch.stack([*denominators, *[pair[1] for pair in diagnostics.values()]])))
    distributed_metrics = getattr(cfg, "mixed_training", False) and dist.is_initialized()
    world = dist.get_world_size() if distributed_metrics else 1
    reduced_world = world if reduce_metrics else 1
    diagnostic_rank_scale = world if not reduce_metrics and loss_normalization is not None else 1
    if reduce_metrics and distributed_metrics:
        with profiler.phase("metrics_reduce") if profiler is not None else nullcontext():
            dist.all_reduce(totals)
    scales = local_sums.new_tensor([cfg.lambda_img, cfg.lambda_txt, cfg.lambda_action])
    if loss_normalization is None:
        loss = (scales * local_sums * reduced_world / totals[1, :3].clamp_min(1)).sum()
        reported = totals[0, :3] / totals[1, :3].clamp_min(1)
    else:
        loss = (scales * local_sums * loss_normalization).sum()
        reported = totals[0, :3] * loss_normalization / reduced_world
    for modality, value in zip("VLA", reported):
        metrics[f"loss_{modality}"] = value
    for modality, value in zip("VLA", scales * reported):
        metrics[f"weighted_loss_{modality}"] = value
    if diagnostic_rank_scale != 1:
        totals[:, 3:].mul_(diagnostic_rank_scale)
    for index, name in enumerate(diagnostics, start=3):
        metrics[f"diag_sum_{name}"] = totals[0, index]
        metrics[f"diag_count_{name}"] = totals[1, index]
    for i, task in enumerate(tasks):
        metrics[f"rows_{task}"] = (choices == i).sum().detach()
    metrics["loss"] = (scales * reported).sum()
    metrics["diag_sum_loss_txt_qa_tail"] = local_sums.new_zeros(())
    metrics["diag_count_loss_txt_qa_tail"] = local_sums.new_zeros(())
    if record_eef8_diagnostics:
        from juice.training.monitoring.eef8_diagnostics import eef8_diagnostics

        diagnostic_action = prediction[2]
        if predict_action_velocity:
            diagnostic_action = noisy["A"] + (1 - times["A"][..., None]) * diagnostic_action.detach().float()
        diagnostic_target = states["A"]
        diagnostic_active = active["A"]
        details = eef8_diagnostics(diagnostic_action, diagnostic_target, times["A"], diagnostic_active,
                                   enc["action_native_dims"], cfg.eef8_diagnostics,
                                   enc.get("state"), enc.get("state_mask"))
        detail_totals = torch.stack((torch.stack([item[0] for item in details.values()]),
                                     torch.stack([item[1] for item in details.values()])))
        if reduce_metrics and distributed_metrics:
            dist.all_reduce(detail_totals)
        elif diagnostic_rank_scale != 1:
            detail_totals.mul_(diagnostic_rank_scale)
        for index, name in enumerate(details):
            metrics[f"diag_sum_{name}"] = detail_totals[0, index]
            metrics[f"diag_count_{name}"] = detail_totals[1, index]
    return loss, metrics


def summarize_vla_metrics(values, cfg):
    """Reduce additive diagnostics over the logged optimizer step, not zero-filled means."""
    result = {name: value for name, value in values.items() if not name.startswith(("diag_sum_", "diag_count_"))}
    for name, numerator in values.items():
        if name.startswith("diag_sum_"):
            label = name.removeprefix("diag_sum_")
            denominator = values[f"diag_count_{label}"]
            if label.startswith("eef8_") and not denominator:
                continue
            result[label] = numerator / denominator if denominator else 0.
    tail = getattr(cfg, "qa_window_tail_weight", 0.) * result.get("loss_txt_qa_tail", 0.)
    if "loss_target_L" in result:
        result["loss_target_L"] += tail
    if "loss_task_vqa_answer_L" in result:
        result["loss_task_vqa_answer_L"] += tail
    scales = {"V": cfg.lambda_img, "L": cfg.lambda_txt, "A": cfg.lambda_action}
    for task_name in cfg.vla_tasks:
        labels = {modality: f"loss_task_{task_name}_{modality}" for modality in "VLA"}
        if all(label in result for label in labels.values()):
            result[f"loss_task_{task_name}"] = sum(scales[modality] * result[label] for modality, label in labels.items())
    return result
