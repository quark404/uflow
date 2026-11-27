"""RoboMind2 r8 native row routing and destination-row target semantics."""

from typing import NamedTuple

import numpy as np

PROFILE = "franka_set2"
NAME = "robomind2_franka_set2"
FAMILY = "robomind2"
TOP_CAMERA = "front"
ACTION_SEMANTICS = "absolute_observed_joint_target_with_master_gripper"
RELEASE = "robomind2_pretrain_r8"
PROFILES = frozenset(("franka_set1", PROFILE, "franka4", "ur01", "ur03"))
SPLITS = {"training": "train", "validation": "val"}


class NativeProfile(NamedTuple):
    setting: str
    camera: str
    arm_joints: int
    group_by_source_uuid: bool = False


SOURCES = {
    NAME: NativeProfile(PROFILE, TOP_CAMERA, 7),
    "robomind2_franka_set1": NativeProfile("franka_set1", "front", 7),
    "robomind2_ur01": NativeProfile("ur01", "top", 6, True),
    "robomind2_ur03": NativeProfile("ur03", "top", 6, True),
}


def route_record(record):
    profile, split = record.get("robomind2_setting"), record.get("robomind2_split")
    if record.get("dataset_version") != "r8" or profile not in PROFILES or split not in SPLITS:
        raise ValueError(f"invalid RoboMind2 r8 profile/split: {profile!r}/{split!r}")
    return profile, SPLITS[split]


def verify_reference(record, reference):
    profile = SOURCES[reference.source]
    if (route_record(record) != (profile.setting, reference.split) or record.get("error")
            or (record.get("uuid"), record.get("task_name"), record.get("num_steps"))
            != (reference.uuid, reference.task, reference.length)):
        raise ValueError(f"{reference.uuid}: raw {profile.setting} profile, split or task differs from the Catalog")
    return record_group(record, profile)


def record_group(record, profile):
    uuid = record.get("source_uuid" if profile.group_by_source_uuid else "uuid")
    if not isinstance(uuid, str) or not uuid:
        raise ValueError(f"{profile.setting}: missing original trajectory UUID for {record.get('uuid')!r}")
    return uuid


def excluded_destinations(bad_frames):
    return {0, *bad_frames}


def gripper_columns(source):
    arm_joints = SOURCES[source].arm_joints
    return arm_joints, 2 * arm_joints + 1


def aperture(values, *, source=NAME):
    grippers = gripper_columns(source)
    if values.ndim != 2 or values.shape[1] != grippers[-1] + 1:
        raise ValueError(f"{source}: expected [T,{grippers[-1] + 1}] native joint rows")
    result = np.array(values, dtype=np.float32, copy=True)
    result[:, grippers] = 1 - result[:, grippers]
    return result


def targets(puppet, master, labelled, *, source=NAME):
    if master.shape != puppet.shape:
        raise ValueError(f"{source}: master and puppet joint layouts differ")
    action = aperture(puppet, source=source)
    grippers = gripper_columns(source)
    action[:, grippers] = 1 - master[:, grippers]
    return action, np.isfinite(action) & labelled[:, None]
