"""LIBERO adapter for explicitly declared single-camera 7D delta-action servers."""

import numpy as np

from deployment.model_server.protocol import PolicyConnection
from evaluation.simulation.core.base import BaseSimEnv, PolicyClient


class ModelClient:
    def __init__(self, host="127.0.0.1", port=5694, *, unnorm_key, connection: PolicyClient | None = None):
        self.client = connection if connection is not None else PolicyConnection(host, port)
        metadata = self.client.metadata
        if (unnorm_key not in metadata["available_unnorm_keys"]
                or not unnorm_key.startswith("libero")
                or metadata["action_format"] != "libero_delta_7d"
                or metadata["action_native_dim"] != 7
                or metadata["image_count"] != 1 or metadata["proprio_enabled"]):
            raise ValueError("LIBERO needs its own 7D delta/open-gripper contract and single-camera, no-state policy")
        self.unnorm_key = unnorm_key
        self.reset()

    def reset(self):
        self.instruction, self.chunk, self.offset = None, None, 0

    def close(self):
        self.client.close()

    def step(self, observation, instruction):
        if instruction != self.instruction:
            self.reset()
            self.instruction = instruction
        if self.chunk is None or self.offset == len(self.chunk):
            image = np.ascontiguousarray(observation["agentview_image"][::-1, ::-1])
            response = self.client.predict_action({
                "examples": [{"lang": instruction, "image": [image]}], "unnorm_key": self.unnorm_key})
            if response["ok"] is not True:
                raise RuntimeError(response["error"]["message"])
            actions = np.asarray(response["data"]["actions"])
            if actions.shape != (1, self.client.metadata["action_chunk_size"], 7) or not np.isfinite(actions).all():
                raise ValueError("LIBERO policy must return a finite [1,H,7] physical delta chunk")
            self.chunk, self.offset = actions[0], 0
        action = self.chunk[self.offset].copy()
        self.offset += 1
        action[6] = 1. - 2. * (action[6] > .5)
        return action


def eval(task_env: BaseSimEnv, model, observation, instruction):
    return task_env.step(model.step(observation, instruction))
