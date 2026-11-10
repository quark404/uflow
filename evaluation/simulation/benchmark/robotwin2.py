"""RoboTwin2 adapter: head RGB, language and absolute dual-arm joint controls."""

import numpy as np

from evaluation.simulation.protocol import PolicyConnection


class ModelClient:
    def __init__(self, host="127.0.0.1", port=5694, *, unnorm_key=None, execute_horizon=None,
                 connection=None, smoke_abc=False):
        self.client = connection if connection is not None else PolicyConnection(host, port)
        metadata = self.client.metadata
        keys = metadata.get("available_unnorm_keys", [])
        self.unnorm_key = unnorm_key or metadata.get("default_unnorm_key")
        if self.unnorm_key not in keys:
            raise ValueError("select an explicit RoboTwin unnorm_key from server metadata")
        contract = metadata.get("action_contracts", {}).get(self.unnorm_key)
        action_format, width = metadata.get("action_format"), metadata.get("action_native_dim")
        self.smoke_abc = smoke_abc
        if contract is not None:
            expected_fields = [f"{arm}_{field}" for arm in ("left", "right")
                               for field in [*(f"joint_{number}" for number in range(1, 7)), "gripper"]]
            semantics = ("absolute_observed_joint_target_with_master_gripper" if smoke_abc
                         else "absolute_observed_joint_target")
            valid = contract.get("fields") == expected_fields and contract.get("semantics") == semantics
            action_format, width = ("holobrain_joint_qpos" if valid else "source_native"), len(contract["scale"])
        source_valid = self.unnorm_key == "abc130k" if smoke_abc else self.unnorm_key.startswith("robotwin")
        if not source_valid or action_format != "holobrain_joint_qpos" or width != 14:
            raise ValueError("RoboTwin requires its own absolute 14D qpos profile; no delta/EEF/ABC conversion")
        horizon = metadata["action_chunk_size"]
        self.execute_horizon = horizon if execute_horizon is None else execute_horizon
        if type(self.execute_horizon) is not int or not 0 < self.execute_horizon <= horizon:
            raise ValueError("execute_horizon must lie within the server action horizon")
        self.executed_actions = 0
        self.reset("")

    def reset(self, task_description=""):
        self.task_description, self.chunk, self.offset, self.last_step = task_description, None, 0, None

    def close(self):
        self.client.close()

    def step(self, example, step=0):
        if self.smoke_abc and self.executed_actions:
            raise RuntimeError("ABC cross-source smoke permits only one action, not a RoboTwin benchmark rollout")
        instruction = example["lang"]
        if instruction != self.task_description or (self.last_step is not None and step != self.last_step + 1):
            self.reset(instruction)
        if self.chunk is None or self.offset >= self.execute_horizon:
            response = self.client.predict_action({"examples": [example], "unnorm_key": self.unnorm_key})
            if response.get("ok") is not True:
                raise RuntimeError(response.get("error", {}).get("message", "policy server failed"))
            actions = np.asarray(response["data"]["actions"])
            if actions.shape != (1, self.client.metadata["action_chunk_size"], 14) or not np.isfinite(actions).all():
                raise ValueError("policy server returned invalid physical qpos chunk")
            self.chunk, self.offset = actions[0], 0
        action = self.chunk[self.offset].copy()
        self.offset += 1
        self.last_step = step
        self.executed_actions += 1
        return action


def get_model(usr_args):
    return ModelClient(host=usr_args.get("host", "127.0.0.1"), port=usr_args.get("port", 5694),
                       unnorm_key=usr_args.get("unnorm_key"), execute_horizon=usr_args.get("execute_horizon"),
                       smoke_abc=usr_args.get("smoke_abc", False))


def reset_model(model):
    model.reset("")


def eval(task_env, model, observation):
    example = {"lang": task_env.get_instruction(),
               "image": [observation["observation"]["head_camera"]["rgb"]]}
    task_env.take_action(model.step(example, task_env.take_action_cnt), action_type="qpos")
