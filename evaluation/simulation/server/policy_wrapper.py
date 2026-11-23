"""Create a separate model random stream for each episode replan."""

import torch


class EpisodePolicy:
    def __init__(self, policy):
        self.policy = policy

    def generator(self, episode_seed, replan_idx):
        if (type(episode_seed) is not int or episode_seed < 0
                or type(replan_idx) is not int or replan_idx < 0):
            raise ValueError("episode_seed and replan_idx must be nonnegative integers")
        seed = (episode_seed + replan_idx * 0x9E3779B97F4A7C15) % (1 << 63)
        return torch.Generator(device=self.policy.device).manual_seed(seed)

    def predict_action(self, examples, *, episode_seed, replan_idx, **kwargs):
        return self.policy.predict_action(examples, generator=self.generator(episode_seed, replan_idx), **kwargs)

    def predict_batch(self, requests):
        generators = [self.generator(item["episode_seed"], item["replan_idx"]) for item in requests]
        options = {key: value for key, value in requests[0].items()
                   if key not in ("examples", "episode_seed", "replan_idx", "request_id")}
        return self.policy.predict_action([item["examples"][0] for item in requests],
                                          generator=generators, **options)
