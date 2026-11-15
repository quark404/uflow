"""Detached EEF8 action diagnostics; these values are never optimization objectives."""

import torch

from juice.training.objectives.loss import T_EPS


GROUPS = {
    "xyz": (0, 1, 2, 8, 9, 10),
    "quat": (3, 4, 5, 6, 11, 12, 13, 14),
    "gripper": (7, 15),
}
GRIPPER_METRICS = (
    "flow_mse", "target_mean", "prediction_mean", "prediction_mae",
    "target_step_abs_change", "prediction_step_abs_change",
    "target_step_change_fraction", "prediction_step_change_fraction",
)
STATE_METRICS = (
    "state_mean", "target_state_delta", "prediction_state_delta",
    "target_state_abs_delta", "prediction_state_abs_delta", "target_state_moving_fraction",
    "prediction_state_moving_fraction", "state_delta_direction_agreement",
)
GRIPPER_CHANGE_THRESHOLD = 0.05


def validate_eef8_diagnostic_sources(contracts, mode):
    if mode == "off":
        return
    for source, contract in contracts.items():
        representation = contract.get("representations") or {}
        if (representation.get("action") != "eef8"
                or (mode == "action_state"
                    and (representation.get("state") != "eef8" or not contract.get("state_normalization")))):
            raise ValueError(f"{source}: EEF8 diagnostics require EEF8 action and matching enabled state")


def eef8_diagnostic_labels(mode):
    if mode == "off":
        return ()
    labels = [f"eef8_{group}_{metric}" for group in GROUPS for metric in ("flow_mse", "prediction_mae")]
    labels.extend(f"eef8_arm{arm}_gripper_{name}" for arm in (0, 1)
                  for name in (*GRIPPER_METRICS, *(STATE_METRICS if mode == "action_state" else ())))
    return tuple(labels)


@torch.no_grad()
def eef8_diagnostics(prediction, target, time, active, native_dims, mode, state=None, state_mask=None):
    prediction = prediction.detach().float()
    target = target.detach().float()
    delta = (prediction - target) / (1 - time[..., None]).clamp_min(T_EPS)
    field_mask = torch.arange(16, device=prediction.device)[None, None, :] < native_dims[:, None, None]
    valid = active[..., None] & field_mask
    result = {}

    def add(label, values, mask):
        result[label] = (torch.where(mask, values, torch.zeros_like(values)).sum(), mask.sum())

    for group, indices in GROUPS.items():
        add(f"eef8_{group}_flow_mse", delta[..., indices].square(), valid[..., indices])
        add(f"eef8_{group}_prediction_mae", (prediction[..., indices] - target[..., indices]).abs(),
            valid[..., indices])
    for arm, index in enumerate((7, 15)):
        prefix = f"eef8_arm{arm}_gripper_"
        mask = valid[..., index]
        predicted, expected = prediction[..., index], target[..., index]
        add(prefix + "flow_mse", delta[..., index].square(), mask)
        add(prefix + "target_mean", expected, mask)
        add(prefix + "prediction_mean", predicted, mask)
        add(prefix + "prediction_mae", (predicted - expected).abs(), mask)
        adjacent = mask[:, 1:] & mask[:, :-1]
        target_step = (expected[:, 1:] - expected[:, :-1]).abs()
        prediction_step = (predicted[:, 1:] - predicted[:, :-1]).abs()
        add(prefix + "target_step_abs_change", target_step, adjacent)
        add(prefix + "prediction_step_abs_change", prediction_step, adjacent)
        add(prefix + "target_step_change_fraction", (target_step > GRIPPER_CHANGE_THRESHOLD).float(), adjacent)
        add(prefix + "prediction_step_change_fraction", (prediction_step > GRIPPER_CHANGE_THRESHOLD).float(), adjacent)
        if mode == "action_state":
            condition = state[:, index, None].detach().float()
            condition_valid = mask & state_mask[:, index, None]
            target_difference = expected - condition
            prediction_difference = predicted - condition
            add(prefix + "state_mean", condition.expand_as(expected), condition_valid)
            add(prefix + "target_state_delta", target_difference, condition_valid)
            add(prefix + "prediction_state_delta", prediction_difference, condition_valid)
            add(prefix + "target_state_abs_delta", target_difference.abs(), condition_valid)
            add(prefix + "prediction_state_abs_delta", prediction_difference.abs(), condition_valid)
            moving_target = target_difference.abs() > GRIPPER_CHANGE_THRESHOLD
            add(prefix + "target_state_moving_fraction", moving_target.float(), condition_valid)
            add(prefix + "prediction_state_moving_fraction",
                (prediction_difference.abs() > GRIPPER_CHANGE_THRESHOLD).float(), condition_valid)
            add(prefix + "state_delta_direction_agreement", (target_difference * prediction_difference > 0).float(),
                condition_valid & moving_target)
    return result
