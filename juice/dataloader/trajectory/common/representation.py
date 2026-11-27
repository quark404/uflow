"""Joint/EEF training views with shared action and observed-state normalization."""

import hashlib
import json
from pathlib import Path

import numpy as np

from juice.dataloader.trajectory.common.conversion import (
    HWMJointConverter, ROBOCASA_OSC_V1, _source_contract, project_robocasa_osc, source_contract, tcp_fields,
    validate_robocasa_osc, validate_source_conversion,
)
from juice.dataloader.trajectory.common.hwm import HWMTrajectoryAdapter
from juice.dataloader.trajectory.robomind2 import source as r8
from juice.dataloader.trajectory.common.schema import register_adapter, validate_holdout_entries
from juice.dataloader.trajectory.source_bundle import RAW_CLEAN_ADAPTER, RAW_CLEAN_REPRESENTATION


AGIBOT_DROPPED_BODY_DIMS = ("head_joint_1", "head_joint_2", "body_joint_1", "body_lift")


def project_joint_tcp(converter, values, valid, representation):
    projected, mask = converter.convert(values, valid).representation(representation)
    if converter.source == "agibot" and representation == "eef8":
        scale, shift = np.asarray(converter.contract["joint_min_max"])[[7, 15]].T
        projected[:, [7, 15]] = np.where(
            mask[:, [7, 15]], 0.5 + 0.5 * (projected[:, [7, 15]] - shift) / scale, 0)
    return projected, mask


def _tcp_units(arms, representation, *, unit_aperture=False):
    rotation = ["rotation_vector_radian"] * 3 if representation == "eef7" else ["unit_quaternion"] * 4
    return (["meter"] * 3 + rotation + ["unit_aperture" if unit_aperture else "native_gripper_coordinate"]) * arms


def target_joint_semantics(source, native_semantics="absolute_observed_joint_target"):
    if _source_contract(source)["family"] in ("agilex", "interna1"):
        if native_semantics not in (
                "absolute_observed_joint_target", "absolute_observed_joint_target_with_master_gripper",
                "absolute_observed_joint_target_with_optional_master_gripper"):
            raise ValueError("Unsupported native joint semantics for the optional-master target policy")
        return "absolute_observed_joint_target_with_optional_master_gripper"
    return native_semantics


def state_semantics(source):
    if source == "robotwin2_clean_2500":
        return "source_observation_state_at_t_physical_provenance_unknown"
    return "actual_observed_state_at_t_not_master_or_command"


def osc_eef8_normalization(source, *, observed=False):
    return {"mode": "hwm_affine", "fields": list(tcp_fields(1, "eef8")),
            "semantics": state_semantics(source) if observed else f"{ROBOCASA_OSC_V1}:command_at_destination",
            "scale": [1.0] * 7 + [0.5], "shift": [0.0] * 7 + [0.5]}


def validate_eef8_slot_source(source, contract, *, require_state):
    representations = contract.get("representations") or {}
    fields = tuple(contract.get("fields") or ())
    if (representations.get("action") != "eef8"
            or fields not in (tcp_fields(1, "eef8"), tcp_fields(2, "eef8"))):
        raise ValueError(f"{source}: eef8_slot_mask requires native single- or dual-arm EEF8 actions")
    if require_state:
        from juice.dataloader.trajectory.common.normalization import validate_normalization_contract

        if representations.get("state") != "eef8":
            raise ValueError(f"{source}: eef8_slot_mask requires matching EEF8 observed state")
        validate_normalization_contract(contract.get("state_normalization"), "hwm_affine",
                                        fields, state_semantics(source))


def representation_normalization(source, representation, native_semantics, *, observed=False, xyz_stats=None):
    from juice.dataloader.trajectory.common.hwm import joint_fields

    contract = source_contract(source)
    if contract["kind"] != "joint_fk":
        raise ValueError("Control sources require their own approved normalization, not a joint FK policy")
    statistics = np.asarray(contract["joint_min_max"], dtype=np.float64)
    native_fields, grippers = joint_fields(len(statistics), contract["family"])
    arms = len(grippers)
    arm_only = len(native_fields) == sum(len(links) + 1 for links in contract["kinematics"]["arm_link_keys"])
    agibot_eef8 = source == "agibot" and representation == "eef8"
    if contract["family"] == "behavior" or (representation != "joint" and not (arm_only or agibot_eef8)):
        raise ValueError("Body/auxiliary joints require an explicit separate training schema")
    if representation == "joint":
        fields = native_fields
        scale, shift = statistics.T.tolist()
    elif representation in ("eef7", "eef8"):
        fields = tcp_fields(arms, representation)
        width = 7 if representation == "eef7" else 8
        scale, shift = np.ones(len(fields)), np.zeros(len(fields))
        if representation == "eef7":
            scale.reshape(arms, width)[:, 3:6] = np.pi
        if xyz_stats is not None:
            if representation != "eef8":
                raise ValueError("XYZ statistics currently require EEF8 actions")
            minimum = np.asarray(xyz_stats["minimum"], dtype=np.float64)
            maximum = np.asarray(xyz_stats["maximum"], dtype=np.float64)
            if (minimum.shape != (arms, 3) or maximum.shape != (arms, 3)
                    or not np.isfinite(minimum).all() or not np.isfinite(maximum).all()
                    or not (maximum > minimum).all()):
                raise ValueError("XYZ statistics need finite nondegenerate per-arm min/max")
            scale.reshape(arms, width)[:, :3] = (maximum - minimum) / 2
            shift.reshape(arms, width)[:, :3] = (maximum + minimum) / 2
        scale.reshape(arms, width)[:, -1] = 0.5 if agibot_eef8 else statistics[list(grippers), 0]
        shift.reshape(arms, width)[:, -1] = 0.5 if agibot_eef8 else statistics[list(grippers), 1]
        scale, shift = scale.tolist(), shift.tolist()
    else:
        raise ValueError("Representation must be joint, eef7 or eef8")
    result = {"mode": "hwm_affine", "fields": list(fields), "scale": scale, "shift": shift,
            "semantics": (state_semantics(source) if observed else
                          f"hwm_joint_target:{representation}:{target_joint_semantics(source, native_semantics)}"),
            "provenance": {"method": "hwm_joint_or_tcp_gripper_affine_rotvec_pi_v1",
                           "source": source, "representation": representation,
                           "observed": observed, "hwm_config": contract["config"],
                           "contract_sha256": hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest(),
                           "xyz": "meters_unscaled", "rotation": "rotvec_div_pi_or_unit_qwxyz",
                           "clipping": False}}
    if xyz_stats is not None:
        result["provenance"]["xyz"] = "train_catalog_minmax_to_minus1_1"
        result["provenance"]["xyz_statistics_sha256"] = hashlib.sha256(
            json.dumps(xyz_stats, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    return result


def validate_xyz_statistics(name, action, state, statistics):
    expected = ("train_catalog_full_frame_xyz_minmax_v1", name, "base", "eef8")
    actual = tuple(statistics.get(field) for field in ("method", "source", "frame", "representation"))
    scope = statistics.get("validation_scope")
    if (action != "eef8" or state not in (None, "eef8") or actual != expected or statistics.get("version") != 1
            or type(statistics.get("validation_seed")) is not int or scope not in (None, "source")
            or statistics.get("urdf_sha256") != _source_contract(name)["kinematics"]["urdf_sha256"]):
        raise ValueError(f"{name}: XYZ statistics require the matching EEF8 source, FK and validation split")
    validate_holdout_entries(statistics.get("validation_episodes"), name if scope == "source" else None)


def training_representation_source(source, action, state=None, *, calibration_provenance, rotation_branch=None,
                                   xyz_stats=None):
    from copy import deepcopy
    from juice.dataloader.trajectory.common.normalization import resolve_normalization

    source = deepcopy(source)
    if source.get("adapter") not in ("hwm_lmdb", RAW_CLEAN_ADAPTER) or source.get("action_conversion") is not None:
        raise ValueError("Select representations on an unconverted native HWM source")
    native = resolve_normalization(source["normalization"])
    if native["mode"] != "hwm_affine":
        raise ValueError("Native source must declare its HWM action semantics")
    if rotation_branch is not None and (action != "eef7" or rotation_branch != "window_continuous_v1"):
        raise ValueError("rotation_branch=window_continuous_v1 requires EEF7 actions")
    if xyz_stats is not None:
        validate_xyz_statistics(source["name"], action, state, xyz_stats)
    source["adapter"] = RAW_CLEAN_REPRESENTATION if source["adapter"] == RAW_CLEAN_ADAPTER else "hwm_representation_lmdb"
    source["representations"] = {
        "action": action, "state": state or "joint", "frame": "base",
        "common_from_base": np.eye(4).tolist(),
        "calibration_provenance": calibration_provenance}
    if rotation_branch is not None:
        source["representations"]["rotation_branch"] = rotation_branch
    if xyz_stats is not None:
        source["representations"]["xyz_stats"] = xyz_stats
    source["normalization"] = representation_normalization(source["name"], action, native["semantics"],
                                                            xyz_stats=xyz_stats)
    if state is not None:
        source["state_normalization"] = representation_normalization(
            source["name"], state, native["semantics"], observed=True, xyz_stats=xyz_stats)
    else:
        source.pop("state_normalization", None)
    return source


class HWMRepresentationAdapter(HWMTrajectoryAdapter):
    def configure(self, source, *, verify_urdf=False):
        from copy import deepcopy
        from juice.dataloader.trajectory.common.publication import LOGICAL_EPISODE_SPLIT

        source = deepcopy(source)
        self.representation_config = source.pop("representations", None)
        config = self.representation_config
        if isinstance(config, dict) and "osc" in config:
            validate_robocasa_osc(source["name"], config, source["options"])
            if source.get("action_conversion") is not None:
                raise ValueError("RoboCasa OSC EEF8 cannot be combined with a prior action conversion")
            super().configure(source)
            self.read_osc_observations = True
            self.representation_fk = None
            return
        required = {"action", "state", "frame", "common_from_base", "calibration_provenance"}
        if (not isinstance(config, dict) or not required <= set(config)
                or set(config) - required - {"rotation_branch", "xyz_stats"}
                or (config.get("rotation_branch") is not None
                    and (config["action"] != "eef7" or config["rotation_branch"] != "window_continuous_v1"))
                or any(config[key] not in ("joint", "eef7", "eef8") for key in ("action", "state"))
                or source.get("action_conversion") is not None):
            raise ValueError("Representations require explicit joint/eef7/eef8 action/state and no prior conversion")
        validate_source_conversion(
            {key: config[key] for key in required - {"action", "state"}} | {"type": "hwm_source_tcp_v1"},
            source["options"]["family"], source["name"], source["options"].get("setting_type"))
        views = {config["action"], config["state"]}
        self.agibot_eef8 = source["name"] == "agibot" and "eef8" in views and views <= {"joint", "eef8"}
        self.unit_aperture = self.agibot_eef8 or source["name"] in r8.SOURCES
        if self.agibot_eef8 and config["frame"] != "base":
            raise ValueError("AgiBot EEF8 requires the pinned URDF base frame")
        super().configure(source)
        self.read_osc_observations = False
        self.representation_fk = HWMJointConverter(
            source["name"], config["common_from_base"],
            verify_urdf=verify_urdf or (source.get("split_policy") == LOGICAL_EPISODE_SPLIT and config["action"] == "eef8"))
        if (len(self.representation_fk.tcp_slots) != len(self.representation_fk.links)
                and views != {"joint"} and not self.agibot_eef8):
            raise ValueError("Body sources need their own EEF schema; do not drop body/auxiliary channels")

    def _represent_joints(self, values, valid, representation):
        if representation == "joint":
            width = 23 if self.family == "behavior" else 20 if self.family == "agibot" else self.representation_fk.width
            if values.ndim != 2 or values.shape[1] != width or valid.shape != values.shape:
                raise ValueError("Native joint layout disagrees with the pinned robot")
            if self.family in ("agibot", "behavior"):
                mask = valid & np.isfinite(values)
            else:
                rows = (valid & np.isfinite(values)).all(axis=1)
                mask = np.broadcast_to(rows[:, None], values.shape).copy()
            return np.where(mask, values, 0).astype(np.float32), mask
        return project_joint_tcp(self.representation_fk, values, valid, representation)

    def _convert_action(self, episode):
        fields, semantics = episode.action_fields, episode.action_semantics
        native_units = episode.metadata["action_units"]
        config = self.representation_config
        episode.action_targets, episode.action_valid = self._represent_joints(
            episode.action_targets, episode.action_valid, config["action"])
        arms = len(self.representation_fk.tcp_slots)
        if config["action"] != "joint":
            episode.action_fields = tcp_fields(arms, config["action"])
            width = 7 if config["action"] == "eef7" else 8
            episode.metadata.update(
                gripper_indices=list(range(width - 1, arms * width, width)),
                action_units=_tcp_units(arms, config["action"], unit_aperture=self.unit_aperture))
        if self.agibot_eef8:
            episode.metadata["dropped_body_dims"] = list(AGIBOT_DROPPED_BODY_DIMS)
        target_semantics = target_joint_semantics(self.config["name"], semantics)
        episode.action_semantics = f"hwm_joint_target:{config['action']}:{target_semantics}"
        episode.metadata.update(
            representations=dict(config), native_action_semantics=semantics,
            state_fields=list(fields if config["state"] == "joint" else tcp_fields(arms, config["state"])),
            state_units=(list(native_units) if config["state"] == "joint" else
                         _tcp_units(arms, config["state"], unit_aperture=self.unit_aperture)),
            state_semantics=state_semantics(self.config["name"]),
            coordinate_frame=config["frame"], raw_action_width=len(episode.action_fields),
            urdf_sha256=self.representation_fk.contract["kinematics"]["urdf_sha256"])
        return episode

    def read_episode(self, reference):
        episode = super().read_episode(reference)
        if self.read_osc_observations:
            (episode.action_targets, episode.action_valid), (state, valid) = project_robocasa_osc(episode)
            episode.observations.update({"robot/state": state, "robot/state_valid": valid})
            episode.action_fields = tcp_fields(1, "eef8")
            episode.action_semantics = osc_eef8_normalization(reference.source)["semantics"]
            units = _tcp_units(1, "eef8", unit_aperture=True)
            episode.metadata.update(representations=dict(self.representation_config), gripper_indices=[7],
                                    coordinate_frame=self.representation_config["frame"], raw_action_width=8,
                                    action_units=units, state_units=units, state_fields=list(episode.action_fields),
                                    state_semantics=state_semantics(reference.source))
            episode.validate()
            return episode
        episode = self._convert_action(episode)
        observed = np.concatenate(
            [episode.observations[key].reshape(reference.length, -1) for key in self._observed_keys()], axis=1)
        if reference.source in r8.SOURCES:
            observed = r8.aperture(observed, source=reference.source)
        episode.observations["robot/state"], episode.observations["robot/state_valid"] = self._represent_joints(
            observed, np.isfinite(observed), self.representation_config["state"])
        episode.validate()
        return episode

    def _observed_keys(self):
        if self.family == "behavior":
            return ("observation/robot_state/joint_position", "observation/robot_state/mobile_traj")
        if self.config["name"] == "robotwin2_clean_2500":
            return ("observation/robot_state/observed_joint_positions",)
        keys = ("observation/robot_state/joint_positions",)
        if self.family == "droid":
            keys += ("observation/robot_state/gripper_position",)
        return keys

    def read_window(self, reference, action_steps, *, anchor=None):
        from juice.dataloader.trajectory.common.schema import EpisodeWindow

        if self.family in ("agilex", "interna1", "robotwin", "table30v2") or reference.source in r8.SOURCES:
            return self._convert_action(super().read_window(reference, action_steps, anchor=anchor))
        return EpisodeWindow.from_episode(self.read_episode(reference), action_steps)

    def read_state(self, reference, anchor):
        if type(anchor) is not int or not 0 <= anchor < reference.length:
            raise ValueError("State must be read at a valid current-frame anchor")
        if self.read_osc_observations:
            arrays = self.read_episode(reference).observations
            return arrays["robot/state"][anchor], arrays["robot/state_valid"][anchor]
        metadata = self.read_metadata(reference)["metadata"]
        shard_size = metadata["num_steps_per_shard"]
        stride = shard_size or reference.length
        prefix = f"{reference.uuid}/" + (f"{anchor // stride}/" if shard_size else "")
        observations = []
        expected = min(stride, reference.length - anchor // stride * stride)
        for suffix in self._observed_keys():
            values = self.store.get(Path(reference.path) / "meta", prefix + suffix, array=True)
            if values.ndim not in (1, 2) or len(values) != expected:
                raise ValueError("Observed state shard length disagrees with index")
            observations.append(values[anchor % stride:anchor % stride + 1].reshape(1, -1))
        observed = np.concatenate(observations, axis=1)
        if reference.source in r8.SOURCES:
            observed = r8.aperture(observed, source=reference.source)
        values, valid = self._represent_joints(observed, np.isfinite(observed), self.representation_config["state"])
        return values[0], valid[0]

    def close(self):
        super().close()
        self.representation_fk = None


register_adapter("hwm_representation_lmdb", HWMRepresentationAdapter)
