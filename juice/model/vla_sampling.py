"""Euler sampling for normalized V/L/A with optional clean observed State."""
import torch
from juice.training.objectives.vla import TASKS


@torch.no_grad()
def _sample_states(model, enc, task="action_policy", steps=25, generator=None, noise_scales=None,
                   *, action_prediction_target="x"):
    """Use the same frozen-feature batch as training. Targets are initialized from
    fresh noise; supplied target values only specify shapes, never conditions.
    Returns V/L/A normalized continuous states (no pixel/text/robot decoder).
    """
    if steps <= 0 or task not in TASKS:
        raise ValueError("invalid task or step count")
    if action_prediction_target not in ("x", "v"):
        raise ValueError("action_prediction_target must be x or v")
    clean, targets, use_instruction = TASKS[task]
    scales = {"V": 1., "L": 2., "A": 1.} if noise_scales is None else noise_scales
    states = {m: enc[m] for m in "VLA"}
    validity = dict(enc["valid"])
    if task in ("goal_prediction", "goal_conditioned_action"):
        states["V"] = enc["goal_vision"]
        validity["V"] = enc["goal_valid"]
    if task == "task_understanding":
        states["L"] = enc["instruction"]
        validity["L"] = enc["instruction_mask"]
    action_kwargs = {}
    if "state" in enc:
        action_kwargs.update(state_condition=enc["state"], state_condition_mask=enc["state_mask"])
    dim_mask = enc.get("action_dim_mask")
    if dim_mask is not None and getattr(model.cfg, "action_mode", "fixed") == "heterogeneous":
        action_kwargs.update(action_dim_mask=dim_mask, action_layout_ids=enc["action_layout_ids"])
    x, masks = {}, {}
    for m in "VLA":
        if m in clean and not bool((enc["goal_present"] if m == "V" and task == "goal_conditioned_action" else enc["present"][m]).all()):
            raise ValueError(f"missing clean condition {m}")
        ref = states[m]
        if m in targets:
            if isinstance(generator, (list, tuple)):
                if len(generator) != ref.shape[0]:
                    raise ValueError("one generator is required per batch element")
                noise = torch.cat([torch.randn(ref[index:index + 1].shape, generator=item,
                                               device=ref.device, dtype=ref.dtype)
                                   for index, item in enumerate(generator)])
            else:
                noise = torch.randn(ref.shape, generator=generator, device=ref.device, dtype=ref.dtype)
            x[m] = noise * scales[m]
            masks[m] = torch.ones(ref.shape[:2], device=ref.device, dtype=torch.bool)
        elif m in clean:
            x[m], masks[m] = ref.clone(), validity[m]
        else:
            x[m], masks[m] = torch.zeros_like(ref), torch.zeros(ref.shape[:2], device=ref.device, dtype=torch.bool)
    if dim_mask is not None:
        x["A"] = torch.where(dim_mask, x["A"], torch.zeros_like(x["A"]))
        masks["A"] = masks["A"] & dim_mask.any(-1)
    instruction_mask = enc["instruction_mask"] if use_instruction else torch.zeros_like(enc["instruction_mask"])
    for i in range(steps):
        times = {m: x[m].new_full(x[m].shape[:2], i / steps if m in targets else 1) for m in "VLA"}
        outputs = model(x["V"], times["V"], x["L"], times["L"], txt_key_mask=masks["L"],
            action=x["A"], t_action=times["A"], image_key_mask=masks["V"], action_key_mask=masks["A"],
            image_condition=enc["current_vision"], language_condition=enc["instruction"],
            image_condition_mask=enc["current_vision_mask"], language_condition_mask=instruction_mask,
            objective=torch.full((enc["A"].shape[0],), list(TASKS).index(task), device=enc["A"].device, dtype=torch.long), **action_kwargs)
        for m, pred in zip("VLA", outputs):
            if m in targets:
                velocity = (pred.to(x[m].dtype) if m == "A" and action_prediction_target == "v"
                            else (pred - x[m]) / max(1 - i / steps, .05))
                x[m] = x[m] + velocity / steps
                if m == "A" and dim_mask is not None:
                    x[m] = torch.where(dim_mask, x[m], torch.zeros_like(x[m]))
    return x


@torch.no_grad()
def sample_vla(model, enc, task="action_policy", steps=25, generator=None, noise_scales=None,
               *, action_prediction_target="x"):
    """Sample normalized trajectory states with continuous actions."""
    result = _sample_states(model, enc, task, steps, generator, noise_scales,
                            action_prediction_target=action_prediction_target)
    if getattr(model.cfg, "action_mode", "fixed") == "padded" and "A" in TASKS[task][0] + TASKS[task][1]:
        from juice.model.action import unpad_actions
        result["A_native"] = unpad_actions(result["A"], enc["action_native_dims"])
    return result
