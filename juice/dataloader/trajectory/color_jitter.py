"""Sample one photometric transform for all decoded RGB views in a trajectory window."""

import random

import torch
from torchvision.transforms.v2 import functional as vision


class TrajectoryColorJitter:
    def __init__(self, options, *, seed):
        self.prob = options["prob"]
        self.rng = random.Random(f"trajectory-color-jitter:{seed}")
        pairs = (
            ("brightness", vision.adjust_brightness),
            ("contrast", vision.adjust_contrast),
            ("saturation", vision.adjust_saturation),
            ("hue", vision.adjust_hue),
        )
        self.transforms = []
        for name, transform in pairs:
            width = options[name]
            if width:
                low, high = (-width, width) if name == "hue" else (max(0, 1 - width), 1 + width)
                self.transforms.append((transform, low, high))

    def __call__(self, item):
        if self.rng.random() >= self.prob or not self.transforms:
            return
        condition = item["condition"]
        future_group = condition if item["task"] == "inverse_dynamics" else item["target"]
        current, future = condition["vision"], future_group.get("future_vision")
        images = current if future is None else torch.cat((current, future))
        transforms = self.transforms.copy()
        self.rng.shuffle(transforms)
        for transform, low, high in transforms:
            images = transform(images, self.rng.uniform(low, high))
        condition["vision"] = images[:len(current)]
        if future is not None:
            future_group["future_vision"] = images[len(current):]
