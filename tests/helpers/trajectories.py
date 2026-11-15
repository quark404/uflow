"""Tiny synthetic episodes and LMDB packs; never read production trajectories."""

import io
import pickle

import lmdb
import numpy as np
from PIL import Image
import torch
import yaml

from juice.dataloader.trajectory.tasks import TrajectoryTaskDataset
from juice.dataloader.trajectory.common.hwm import PRIMARY_CAMERAS
from juice.dataloader.trajectory.common.schema import Episode, EpisodeRef, register_adapter
from juice.training.config import TrainConfig


class ToyAdapter:
    def read_image(self, reference, step, camera):
        return Image.new("RGB", (12, 8), (step * 20, 30, 40))

    def close(self):
        pass


def toy_episode(length=6, identity="episode", source="toy", width=2):
    reference = EpisodeRef(source, "train", "/not-read/train/pack", identity, identity, "task", length)
    actions = np.arange(length * width, dtype=np.float32).reshape(length, width)
    return Episode(reference, "move the object", ("top",), actions, np.ones_like(actions, dtype=bool),
                   np.ones((length, 1), dtype=bool), tuple(f"axis_{number}" for number in range(width)),
                   "synthetic_destination_state", {"temporal_unit": "retained_step", "goal_kind": "episode_end"})


def toy_dataset(rules, episodes=None):
    episodes = episodes or [toy_episode()]
    return TrajectoryTaskDataset(episodes, {episode.ref.source: {"adapter": "trajectory_test_toy"} for episode in episodes},
                                 rules, ["top"], image_size=8)


def write_pack(root, length=7, shard_size=4, bad=False, missing_image=False, identity="episode-1"):
    root.mkdir(parents=True)
    record = {"uuid": identity, "task_name": "test task", "num_steps": length, "error": bad}
    positions = np.arange(length * 14, dtype=np.float32).reshape(length, 14) / 100
    master = positions.copy()
    master[:, [6, 13]] = np.arange(length)[:, None] % 2
    values = {"index": {"0": record, "__len__": 1}, "meta": {
        f"{identity}/meta_data": {"source": "synthetic", "has_depth": False},
        f"{identity}/camera_names": ["top"], f"{identity}/instructions": "test task",
        f"{identity}/num_steps_per_shard": shard_size,
    }, "image": {}}
    for start in range(0, length, shard_size or length):
        prefix = f"{identity}/{start // shard_size}/" if shard_size else f"{identity}/"
        stop = min(start + (shard_size or length), length)
        values["meta"][prefix + "observation/robot_state/joint_positions"] = positions[start:stop]
        values["meta"][prefix + "observation/robot_state/master_joint_positions"] = master[start:stop]
    for step in range(length):
        if missing_image and step == length - 1:
            continue
        buffer = io.BytesIO()
        Image.new("RGB", (12, 8), (step * 20, 30, 40)).save(buffer, format="PNG")
        encoded = buffer.getvalue()
        values["image"][f"{identity}/top/{step}"] = np.frombuffer(encoded, dtype=np.uint8) if step % 2 else encoded
    for component, contents in values.items():
        with lmdb.open(str(root / component), map_size=8 * 1024 * 1024) as environment:
            with environment.begin(write=True) as transaction:
                for key, value in contents.items():
                    transaction.put(key.encode(), pickle.dumps(value, protocol=4))
    return positions, master


def source_config(root):
    return {"name": "abc_fixture", "adapter": "abc130k_lmdb", "split": "train", "paths": [str(root)],
            "episode_ids": ["episode-1"], "max_episodes": 1,
            "normalization": {"lower": [-4] * 14, "upper": [4] * 14, "provenance": "synthetic_test_only"}}


def write_config(path, source, horizon=2):
    config = {"version": 1, "image_size": 8, "cameras": ["top"], "sources": [source],
              "tasks": [{"name": name, "horizon": horizon} for name in
                        ("action_policy", "goal_prediction", "world_model")]}
    path.write_text(yaml.safe_dump(config))
    return config


def training_config(path, workers=0):
    return TrainConfig(run_name="test", trajectory_config=str(path), image_size=8, action_dim=14,
                       action_horizon=2, text_canvas=8, num_workers=workers, micro_batch_size=2,
                       vla_tasks={"action_policy": 1, "goal_prediction": 1, "world_model": 1})


class FakeTextEncoder:
    def tokenizer(self, texts, max_length, **kwargs):
        tokens = torch.zeros(len(texts), max_length, dtype=torch.long)
        tokens[:, :3] = torch.tensor([3, 4, 1])
        return {"input_ids": tokens, "attention_mask": tokens != 0}

    def encode(self, batch, dtype):
        return batch.ids[..., None].expand(-1, -1, 512).to(dtype=dtype) / 10


class FakeImageEncoder:
    def __call__(self, images):
        return images.mean((1, 2, 3))[:, None, None].expand(-1, 256, 1152)


def write_hwm_pack(path, family, identity="episode", shard_size=None, mobile=False, mimicgen=False, width=None):
    path.mkdir(parents=True)
    length = 6
    camera = PRIMARY_CAMERAS[family][0] if PRIMARY_CAMERAS[family] else "external"
    record = {"uuid": identity, "num_steps": length, "task_name": "pick object", "if_mobile": mobile, "if_mimicgen": mimicgen}
    info = {"num_steps": length}
    if family == "rh20t":
        info.update(wrist_cam=["wrist"], image_time_shift={camera: [0, 0, 250, 0, 0, 0]})
    meta = {f"{identity}/meta_data": info, f"{identity}/camera_names": [camera],
            f"{identity}/instructions": {"seen": ["pick object"], "unseen": ["do not use"]},
            f"{identity}/num_steps_per_shard": shard_size}
    if family in ("egodex", "behavior"):
        meta.pop(f"{identity}/camera_names")
    if width is None:
        width = 20 if family in ("agibot", "behavior") else 8 if family == "rh20t" else 7 if family == "droid" else 14
    joints = np.arange(length * width, dtype=np.float32).reshape(length, width) / 10
    sequences = {}
    if family == "egodex":
        transforms = np.tile(np.eye(4, dtype=np.float32), (length, 2, 1, 1))
        transforms[:, :, :3, 3] = np.arange(length)[:, None, None]
        sequences = {"joint_state/transforms": transforms, "joint_state/confidences": np.ones((length, 2), np.float32)}
        meta["transform_names"] = ["leftHand", "rightHand"]
    elif family == "libero":
        sequences = {"action": joints[:, :7]}
    elif family == "robocasa":
        sequences = {"action/osc_action": joints[:, :6], "action/gripper": joints[:, 6], "observation/ee_state": joints[:, :7]}
    elif family == "behavior":
        sequences = {"observation/robot_state/joint_position": joints,
                     "robot_action/joint_position": joints + 1,
                     "observation/robot_state/mobile_traj": np.ones((length, 3), np.float32)}
    else:
        sequences["observation/robot_state/joint_positions"] = joints
        if family in ("abc130k", "agilex", "interna1"):
            sequences["observation/robot_state/master_joint_positions"] = joints + 100
        if family == "droid":
            sequences["observation/robot_state/gripper_position"] = np.ones(length, np.float32)
            sequences["observation/timestamp/skip_action"] = np.array([False, False, True, False, False, False])
    for suffix, values in sequences.items():
        for start in range(0, length, shard_size or length):
            prefix = f"{identity}/" + (f"{start // shard_size}/" if shard_size else "")
            section = values[start:start + (shard_size or length)]
            meta[prefix + suffix] = torch.from_numpy(section.copy()) if family == "interna1" else section
    buffer = io.BytesIO()
    pixels = np.zeros((8, 12, 3), np.uint8)
    pixels[:4, :, 0] = 255
    pixels[4:, :, 2] = 255
    Image.fromarray(pixels).save(buffer, format="PNG")
    image_camera = f"rgb_{camera}" if family == "behavior" else camera
    images = {f"{identity}/{image_camera}/{step}": np.frombuffer(buffer.getvalue(), np.uint8) for step in range(length)}
    for component, contents in {"index": {"0": record, "__len__": 1}, "meta": meta, "image": images}.items():
        with lmdb.open(str(path / component), map_size=8 * 1024 * 1024) as environment:
            with environment.begin(write=True) as transaction:
                for key, value in contents.items():
                    transaction.put(key.encode(), pickle.dumps(value, protocol=4))
    return joints


register_adapter("trajectory_test_toy", ToyAdapter)
