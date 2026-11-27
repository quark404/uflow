"""RoboMind2 r8 native row routing and Franka Set2 target semantics."""

import numpy as np

PROFILE = "franka_set2"
NAME = "robomind2_franka_set2"
FAMILY = "robomind2"
TOP_CAMERA = "front"
ACTION_SEMANTICS = "absolute_observed_joint_target_with_master_gripper"
RELEASE = "robomind2_pretrain_r8"
PROFILES = frozenset(("franka_set1", PROFILE, "franka4", "ur01", "ur03"))
SPLITS = {"training": "train", "validation": "val"}
GRIPPERS = (7, 15)


def route_record(record):
    profile, split = record.get("robomind2_setting"), record.get("robomind2_split")
    if record.get("dataset_version") != "r8" or profile not in PROFILES or split not in SPLITS:
        raise ValueError(f"invalid RoboMind2 r8 profile/split: {profile!r}/{split!r}")
    return profile, SPLITS[split]


def verify_reference(record, reference):
    if (route_record(record) != (PROFILE, reference.split) or record.get("error")
            or (record.get("uuid"), record.get("task_name"), record.get("num_steps"))
            != (reference.uuid, reference.task, reference.length)):
        raise ValueError(f"{reference.uuid}: raw Set2 profile, split or task differs from the Catalog")


def excluded_destinations(bad_frames):
    return {0, *bad_frames}


def aperture(values):
    if values.ndim != 2 or values.shape[1] != 16:
        raise ValueError("Franka Set2 requires [T,16] native joint rows")
    result = np.array(values, dtype=np.float32, copy=True)
    result[:, GRIPPERS] = 1 - result[:, GRIPPERS]
    return result


def targets(puppet, master, labelled):
    if master.shape != puppet.shape:
        raise ValueError("Franka Set2 master and puppet joint layouts differ")
    action = aperture(puppet)
    action[:, GRIPPERS] = 1 - master[:, GRIPPERS]
    return action, np.isfinite(action) & labelled[:, None]
