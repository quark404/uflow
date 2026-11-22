"""Create a separate model random stream for each episode replan."""

import torch


class EpisodePolicy:
    def __init__(self, policy):
        self.policy = policy

    def predict_action(self, examples, *, episode_seed, replan_idx, **kwargs):
        if (type(episode_seed) is not int or episode_seed < 0
                or type(replan_idx) is not int or replan_idx < 0):
            raise ValueError("episode_seed and replan_idx must be nonnegative integers")
        seed = (episode_seed + replan_idx * 0x9E3779B97F4A7C15) % (1 << 63)
        generator = torch.Generator(device=self.policy.device).manual_seed(seed)
        return self.policy.predict_action(examples, generator=generator, **kwargs)
