"""Source-owned policy over the shared native LMDB and representation readers."""

from dataclasses import dataclass
from pathlib import Path


def native_options(entry, data_base, *, task_names=None, record_filters=None, instruction_groups=()):
    family = entry["dataset_type"]
    if record_filters is None and family == "robocasa":
        record_filters = {"if_mobile": False, "if_mimicgen": False}
    options = {
        "family": family, "setting_type": entry.get("setting_type"),
        "record_filters": dict(record_filters or {}), "adapter_version": 1,
    }
    if task_names:
        options["task_name_prefix_map"] = dict(task_names)
    instructions = entry.get("instruction_paths", [])
    if not instructions and data_base:
        groups = instruction_groups or ((family,) if family in ("agilex", "rh20t") else ())
        instructions = [str(Path(data_base) / "instructions_v2" / group) for group in groups]
    if instructions:
        options["instruction_paths"] = instructions
    return options


@dataclass(frozen=True)
class TrajectorySource:
    name: str
    family: str
    stage: str | None = None
    task_names: tuple[tuple[str, str], ...] = ()
    record_filters: tuple[tuple[str, bool], ...] = ()
    instruction_groups: tuple[str, ...] = ()
    native_semantics: str = "absolute_observed_joint_target"

    @property
    def representations(self):
        from juice.dataloader.trajectory.common.conversion import source_contract

        contract = source_contract(self.name)
        if contract["kind"] == "human_keypoints":
            return ()
        if contract["kind"] != "joint_fk":
            return ("eef7", "eef8")
        if self.name == "agibot":
            return ("joint", "eef8")
        links = contract["kinematics"]["arm_link_keys"]
        fingers = contract["kinematics"].get("finger_keys", [[] for _ in links])
        offsets = contract["kinematics"].get("ee_to_gripper", [None for _ in links])
        if any(not (finger or offset is not None) for finger, offset in zip(fingers, offsets)):
            return ("joint",)
        return ("joint", "eef7", "eef8")

    def options(self, entry, data_base):
        if entry["dataset_type"] != self.family:
            raise ValueError(f"{self.name}: inventory family differs from the source interface")
        return native_options(
            entry, data_base, task_names=self.task_names, record_filters=self.record_filters,
            instruction_groups=self.instruction_groups)

    def native_normalization(self):
        from juice.dataloader.trajectory.common.conversion import source_contract
        from juice.dataloader.trajectory.common.hwm import joint_fields
        from juice.dataloader.trajectory.common.representation import target_joint_semantics

        contract = source_contract(self.name)
        if contract["kind"] == "human_keypoints":
            raise ValueError(f"{self.name}: not a robot action source")
        if contract["kind"] != "joint_fk" or self.family == "behavior":
            raise ValueError(f"{self.name}: complete source-specific action normalization is still TODO")
        fields, _ = joint_fields(len(contract["joint_min_max"]), self.family)
        statistics = contract["joint_min_max"]
        return {
            "mode": "hwm_affine", "fields": list(fields),
            "semantics": target_joint_semantics(self.name, self.native_semantics),
            "scale": [row[0] for row in statistics], "shift": [row[1] for row in statistics],
            "provenance": {"source": self.name, "hwm_config": contract["config"], "clipping": False},
        }

    def represent(self, source, **representations):
        from juice.dataloader.trajectory.common.representation import training_representation_source

        if source["name"] != self.name or source["options"]["family"] != self.family:
            raise ValueError(f"{self.name}: representation source identity/family mismatch")
        for representation in (representations["action"], representations.get("state")):
            if representation is not None and representation not in self.representations:
                raise ValueError(f"{self.name}: unsupported representation {representation}; body channels must not be dropped")
        return training_representation_source(source, **representations)

    def convert_targets(self, episode, common_from_base, *, controller_contract=None):
        from juice.dataloader.trajectory.common.conversion import convert_episode_targets

        if episode.ref.source != self.name or not self.representations:
            raise ValueError(f"{self.name}: robot action source identity mismatch")
        return convert_episode_targets(episode, common_from_base, controller_contract=controller_contract)

    def convert_state(self, observations, common_from_base, *, state_contract=None):
        from juice.dataloader.trajectory.common.conversion import convert_observations

        return convert_observations(self.name, observations, common_from_base, state_contract=state_contract)


class RoboDojoSource(TrajectorySource):
    @property
    def representations(self):
        return ()


class PendingLeRobotSource(TrajectorySource):
    """Registered identity whose native LeRobot conversion is not yet available."""

    @property
    def representations(self):
        return ()
