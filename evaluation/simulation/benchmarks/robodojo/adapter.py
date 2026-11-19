"""XPolicyLab RoboDojo policy bridge for a verified UFlow joint checkpoint."""

import numpy as np

from deployment.model_server.protocol import PolicyConnection
from evaluation.simulation.core.base import PolicyClient


JOINT_FIELDS = [f"{arm}_{field}" for arm in ("left", "right")
                for field in [*(f"joint_{i}" for i in range(1, 7)), "gripper"]]
STATE_KEYS = ("left_arm_joint_state", "left_ee_joint_state",
              "right_arm_joint_state", "right_ee_joint_state")


class Model:
    """XPolicyLab RPC interface; actions are physical ARX X5 joint targets."""

    def __init__(self, config, *, connection: PolicyClient | None = None):
        self.client = connection or PolicyConnection(config.get("host", "127.0.0.1"), config.get("port", 5694))
        meta = self.client.metadata
        self.unnorm_key = config["unnorm_key"]
        contract = meta.get("action_contracts", {}).get(self.unnorm_key, {})
        if (not self.unnorm_key.startswith("robodojo") or self.unnorm_key not in meta["available_unnorm_keys"]
                or contract.get("fields") != JOINT_FIELDS or len(contract.get("scale", [])) != 14
                or contract.get("semantics") != "hwm_joint_target:joint:lerobot_action_from_previous_observation"
                or meta["image_count"] != 1 or meta["proprio_enabled"]):
            raise ValueError("RoboDojo requires a verified 14D ARX X5 joint contract and a single-camera no-state checkpoint")
        self.horizon = meta["action_chunk_size"]
        self.execute_horizon = config.get("execute_horizon")
        if self.execute_horizon is None:
            self.execute_horizon = self.horizon
        if not 0 < self.execute_horizon <= self.horizon:
            raise ValueError("execute_horizon must be within the checkpoint action horizon")
        self.task_name = config.get("task_name", "")
        self.reset()

    def reset(self):
        self.observations = {}
        self.latest = []

    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def update_obs_batch(self, obs_list):
        self.latest = []
        for obs in obs_list:
            index = int(obs.get("env_idx", 0))
            self.latest.append(index)
            vision = obs["vision"]
            camera = vision["cam_head"] if "cam_head" in vision else vision["head_camera"]
            instruction = obs.get("instruction") or obs.get("instructions") or self.task_name
            if isinstance(instruction, (list, tuple)):
                instruction = instruction[0]
            self.observations[index] = {"lang": str(instruction), "image": [camera["color"]]}

    def update_camera_pose_batch(self, obs_list):
        # UFlow uses only the main RGB image, not camera geometry.
        pass

    def get_action(self):
        return self.get_action_batch(self.latest[:1])[0]

    def get_action_batch(self, env_idx_list=None):
        indices = self.latest if env_idx_list is None else env_idx_list
        response = self.client.predict_action({"examples": [self.observations[i] for i in indices],
                                               "unnorm_key": self.unnorm_key})
        if not response.get("ok"):
            raise RuntimeError(response.get("error", {}).get("message", "policy server failed"))
        actions = np.asarray(response["data"]["actions"], dtype=np.float32)
        if actions.shape != (len(indices), self.horizon, 14) or not np.isfinite(actions).all():
            raise ValueError("policy server must return finite [batch, horizon, 14] physical joint targets")
        return [[dict(zip(STATE_KEYS, (a[:6], a[6:7], a[7:13], a[13:14])))
                 for a in chunk[:self.execute_horizon]] for chunk in actions]
