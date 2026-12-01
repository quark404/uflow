"""LIBERO policy transport for explicitly identified delta or absolute EEF8 actions."""

import numpy as np
from scipy.spatial.transform import Rotation

from deployment.model_server.protocol import PolicyConnection
from evaluation.simulation.core.base import BaseSimEnv, PolicyClient
from juice.utils.mosaic import SINGLE_TOP, source_camera_contract


DELTA_FIELDS = ["control_x", "control_y", "control_z", "control_rx", "control_ry", "control_rz", "gripper"]
DELTA_SEMANTICS = "native_libero_delta_eef_control_from_previous_observation"
EEF8_FIELDS = [f"arm_0_{field}" for field in ("x", "y", "z", "qw", "qx", "qy", "qz", "gripper")]
# World xyz is the grip-site position; quaternion is the observed hand body
# orientation, and gripper is unit aperture (0 closed, 1 open).
EEF8_SEMANTICS = "libero_eef8_abs_qcont_world_observed_eef_unit_aperture_v1"
OSC_LIMITS = np.array([.05, .05, .05, .5, .5, .5])
PANDA_HAND_TO_SITE = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])


def _rotation(quat):
    """Validate an external xyzw quaternion before using it as a rotation."""
    quat = np.asarray(quat, dtype=np.float64)
    if quat.shape != (4,) or not np.isfinite(quat).all() or np.linalg.norm(quat) < 1e-8:
        raise ValueError("EEF quaternion must be finite and nonzero")
    return Rotation.from_quat(quat)


def eef8_to_osc(action, observation):
    """Convert world observed-hand EEF8 target to scaled world OSC delta."""
    position = np.asarray(observation["robot0_eef_pos"], dtype=np.float64)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("EEF position must be finite xyz")
    current = _rotation(observation["robot0_eef_quat"])
    target = _rotation(action[[4, 5, 6, 3]])
    # Left multiplication: R_target = R_delta_world @ R_current. SciPy's
    # as_rotvec selects the shortest quaternion hemisphere, including q == -q.
    rotation_delta = (target * current.inv()).as_rotvec()
    delta = np.concatenate((action[:3] - position, rotation_delta))
    return np.concatenate((np.clip(delta / OSC_LIMITS, -1., 1.), [1. - 2. * (action[7] > .5)]))


class ModelClient:
    def __init__(self, host="127.0.0.1", port=5694, *, unnorm_key, connection: PolicyClient | None = None,
                 execute_horizon=None, action_contract="auto"):
        self.client = connection if connection is not None else PolicyConnection(host, port)
        metadata = self.client.metadata
        try:
            contract = metadata.get("action_contracts", {}).get(unnorm_key, {})
            declared_delta = (contract.get("fields") == DELTA_FIELDS and contract.get("semantics") == DELTA_SEMANTICS
                              and len(contract.get("scale", [])) == 7)
            self.eef8 = (contract.get("fields") == EEF8_FIELDS and contract.get("semantics") == EEF8_SEMANTICS
                         and len(contract.get("scale", [])) == 8)
            legacy_delta = (not contract and metadata.get("action_format") == "libero_delta_7d"
                            and metadata.get("action_native_dim") == 7)
            selected = ("eef8_abs_qcont" if self.eef8 else
                        "delta_7d" if declared_delta or legacy_delta else None)
            layout, _ = source_camera_contract(metadata, unnorm_key)
            source_layout = (metadata.get("source_camera_layouts") or {}).get(unnorm_key)
            if (unnorm_key not in metadata["available_unnorm_keys"] or not unnorm_key.startswith("libero")
                    or selected is None or action_contract not in ("auto", selected) or layout != SINGLE_TOP
                    or (source_layout is None and metadata["image_count"] != 1)
                    or metadata["proprio_enabled"]):
                raise ValueError("LIBERO requires an explicitly declared 7D delta or world EEF8/qcont contract "
                                 "and single-top no-state policy")
            horizon = metadata["action_chunk_size"]
            self.execute_horizon = horizon if execute_horizon is None else execute_horizon
            if type(self.execute_horizon) is not int or not 0 < self.execute_horizon <= horizon:
                raise ValueError("execute_horizon must lie within the server action horizon")
        except Exception:
            if connection is None:
                self.client.close()
            raise
        self.unnorm_key = unnorm_key
        self.reset()

    def reset(self, *, episode_seed=0):
        self.instruction, self.chunk, self.offset = None, None, 0
        self.episode_seed, self.replan_idx = episode_seed, 0
        self.controller_verified = False

    def validate_env(self, env, observation):
        """Check the installed simulator rather than assuming default controller settings."""
        if not self.eef8:
            return
        try:
            robot = env.env.robots[0]
            controller = robot.controller
            valid = (len(env.env.robots) == 1 and robot.name == "Panda"
                     and type(robot.gripper).__name__ == "PandaGripper"
                     and controller.eef_name == robot.gripper.important_sites["grip_site"]
                     and controller.name == "OSC_POSE" and controller.use_delta
                     and controller.impedance_mode == "fixed" and controller.control_dim == 6
                     and controller.position_limits is None and controller.orientation_limits is None
                     and np.allclose(controller.input_min, -1) and np.allclose(controller.input_max, 1)
                     and np.allclose(controller.output_min, -OSC_LIMITS)
                     and np.allclose(controller.output_max, OSC_LIMITS))
            site = controller.sim.model.site_name2id(controller.eef_name)
            site_pos = controller.sim.data.site_xpos[site]
            site_ori = controller.sim.data.site_xmat[site].reshape(3, 3)
            hand_ori = _rotation(observation["robot0_eef_quat"]).as_matrix()
            valid = (valid and np.allclose(site_pos, observation["robot0_eef_pos"], atol=1e-6)
                     and np.allclose(hand_ori.T @ site_ori, PANDA_HAND_TO_SITE, atol=1e-5))
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
            raise ValueError("Cannot verify LIBERO OSC controller and observed Panda EEF frame") from error
        if not valid:
            raise ValueError("Unsupported LIBERO OSC controller or observed Panda EEF frame")
        self.controller_verified = True

    def close(self):
        self.client.close()

    def step(self, observation, instruction):
        if self.eef8 and not self.controller_verified:
            raise ValueError("EEF8 requires a verified LIBERO OSC controller before each episode")
        if instruction != self.instruction:
            self.instruction, self.chunk, self.offset, self.replan_idx = instruction, None, 0, 0
        if self.chunk is None or self.offset >= self.execute_horizon:
            image = np.ascontiguousarray(observation["agentview_image"][::-1, ::-1])
            response = self.client.predict_action({
                "examples": [{"lang": instruction, "image": [image]}], "unnorm_key": self.unnorm_key,
                "episode_seed": self.episode_seed, "replan_idx": self.replan_idx})
            self.replan_idx += 1
            if response.get("ok") is not True:
                raise RuntimeError(response.get("error", {}).get("message", "policy server failed"))
            # The server has already applied the checkpoint's action denormalization.
            actions = np.asarray(response["data"]["actions"])
            width = 8 if self.eef8 else 7
            if actions.shape != (1, self.client.metadata["action_chunk_size"], width) or not np.isfinite(actions).all():
                raise ValueError(f"LIBERO policy must return a finite [1,H,{width}] physical action chunk")
            self.chunk, self.offset = actions[0], 0
        action = self.chunk[self.offset].copy()
        self.offset += 1
        if self.eef8:
            return eef8_to_osc(action, observation)
        action[6] = 1. - 2. * (action[6] > .5)
        return action


def eval(task_env: BaseSimEnv, model, observation, instruction):
    return task_env.step(model.step(observation, instruction))
