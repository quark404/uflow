"""Named trajectory mosaics and train-only augmentation. Last modified: 2026-11-23."""

import io
from pathlib import Path
import tempfile
from unittest import TestCase, mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as parquet
from PIL import Image, ImageOps
import torch
import yaml

from juice.dataloader.trajectory.catalog import scan_catalog
from juice.dataloader.trajectory.color_jitter import TrajectoryColorJitter
from juice.dataloader.trajectory.common.schema import Episode, EpisodeRef
from juice.dataloader.trajectory.loader import TrajectoryStream
from juice.dataloader.trajectory.sources import get_source
from juice.dataloader.trajectory.tasks import TaskRule, TrajectoryTaskDataset, build_task_dataset
from juice.model.representations import TextBatch
from juice.training.config import TrainConfig
from juice.training.objectives.pre_vl import prepare_batch
from juice.utils.mosaic import MOSAIC_CAMERAS, MOSAIC_SLOTS, T_MOSAIC, t_mosaic
from scripts.data.trajectory.convert_robotwin_clean import convert_pack
from scripts.data.trajectory.publish_robotwin_clean import audit_pack


def solid(value):
    return np.full((12, 16, 3), value, dtype=np.uint8)


def png(value):
    stream = io.BytesIO()
    with Image.fromarray(solid(value)) as image:
        image.save(stream, format="PNG")
    return stream.getvalue()


class TrajectoryMosaicTests(TestCase):
    def test_patch_aligned_named_boxes_fill_and_reject_missing_or_empty(self):
        self.assertEqual(MOSAIC_SLOTS, {"top": (0, 0, 224, 140), "left_wrist": (0, 140, 112, 224),
                                        "right_wrist": (112, 140, 224, 224)})
        self.assertTrue(all(edge % 14 == 0 for box in MOSAIC_SLOTS.values() for edge in box))
        views = {"right_wrist": solid(203), "top": solid(47), "left_wrist": solid(119)}
        image = t_mosaic(views)
        self.assertEqual(image.shape, (224, 224, 3))
        self.assertTrue((image[:140] == 47).all())
        self.assertTrue((image[140:, :112] == 119).all())
        self.assertTrue((image[140:, 112:] == 203).all())
        for camera in views:
            with self.assertRaisesRegex(ValueError, "camera slots"):
                t_mosaic({name: view for name, view in views.items() if name != camera})
            with self.assertRaisesRegex(ValueError, "nonempty"):
                t_mosaic({**views, camera: views[camera][:0]})

    def test_jitter_applies_one_transform_to_the_full_canvas_and_both_frames(self):
        pixels = torch.from_numpy(t_mosaic(dict(zip(MOSAIC_CAMERAS, map(solid, (140, 60, 180)))))).permute(2, 0, 1)[None]
        item = {"task": "world_model", "condition": {"vision": pixels},
                "target": {"future_vision": pixels.clone()}}
        options = {"prob": 1., "brightness": 0., "saturation": 0., "hue": 0., "contrast": 0.5}
        jitter = TrajectoryColorJitter(options, seed=29)
        with mock.patch.object(jitter.rng, "uniform", return_value=0.5):
            jitter(item)
        result = item["condition"]["vision"]
        for left, top, right, bottom in MOSAIC_SLOTS.values():
            self.assertFalse(torch.equal(result[..., top:bottom, left:right], pixels[..., top:bottom, left:right]))
        self.assertFalse(torch.equal(result, pixels))
        self.assertTrue(torch.equal(result, item["target"]["future_vision"]))

    def test_single_and_mosaic_sources_share_one_task_dataset(self):
        class Episodes(list):
            def read_image(self, index, step, camera):
                return Image.fromarray(solid(40 + 20 * step + 50 * MOSAIC_CAMERAS.index(camera)))

        episodes = Episodes(Episode(EpisodeRef(source, "train", "/pack", source, source, "", 3),
                                    "Pick up the bottle.", cameras, np.zeros((3, 1), np.float32),
                                    np.ones((3, 1), bool), np.ones((3, len(cameras)), bool), ("joint",), "target")
                            for source, cameras in (("old", ("top",)), ("new", MOSAIC_CAMERAS)))
        sources = {"old": {"adapter": "hwm_lmdb"},
                   "new": {"adapter": "hwm_lmdb", "camera_layout": T_MOSAIC}}
        dataset = TrajectoryTaskDataset(episodes, sources, [TaskRule("world_model", horizon=1)], ("top",))
        single, multiple = dataset[0], dataset[2]
        self.assertEqual(single["cameras"], ("top",))
        self.assertEqual(multiple["cameras"], MOSAIC_CAMERAS)
        for sample, value in ((single, 40), (multiple, 40)):
            self.assertEqual(sample["condition"]["vision"][0, 0, 45, 120], value)
            self.assertEqual(sample["target"]["future_vision"][0, 0, 45, 120], value + 20)
        self.assertEqual(multiple["condition"]["vision"][0, 0, 167, 58], 90)
        self.assertEqual(multiple["target"]["future_vision"][0, 0, 167, 154], 160)

    def test_conversion_readback_targets_and_train_only_jitter(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = root / "data/chunk-000"
            data.mkdir(parents=True)
            episodes = []
            palette = {"cam_high": 70, "cam_left_wrist": 110, "cam_right_wrist": 155}
            for number in range(2):
                name = f"episode_{number:06d}"
                episodes.append({"episode_index": number, "source_episode_index": number,
                                 "length": 5, "tasks": ["Pick up the bottle."]})
                table = pa.table({"observation.state": [[0.] * 14] * 5, "action": [[0.] * 14] * 5,
                                  "frame_index": list(range(5)), "episode_index": [number] * 5,
                                  "timestamp": np.arange(5) / 50})
                parquet.write_table(table, data / f"{name}.parquet")
            pack = root / "packs" / "adjust_bottle"
            with mock.patch("scripts.data.trajectory.convert_robotwin_clean.png_frames",
                            side_effect=lambda path: iter([png(palette[path.parent.suffix[1:]])] * 5)) as decode:
                convert_pack(root, pack, "adjust_bottle", episodes, camera_layout=T_MOSAIC)
            self.assertEqual(decode.call_count, 6)
            self.assertEqual(audit_pack(pack), {"task": "adjust_bottle", "episodes": 2, "frames": 10,
                                                "camera_layout": T_MOSAIC})
            source = {"version": 1, "name": "robotwin2_clean_2500", "adapter": "hwm_lmdb",
                      "primary_camera": "top", "catalog": str(root / "catalog.sqlite"),
                      "splits": {"train": {"patterns": [str(pack)]}},
                      "options": {"family": "robotwin", "setting_type": "aloha_v2"},
                      "cameras": list(MOSAIC_CAMERAS),
                      "normalization": get_source("robotwin2_clean_2500").native_normalization()}
            source_config = root / "source-config.yaml"
            source_config.write_text(yaml.safe_dump(source))
            self.assertEqual(scan_catalog(source, root, workers=1)["splits"]["train"]["eligible_episodes"], 2)
            task_config = root / "tasks.yaml"
            spec = {"version": 1, "episode_config": source_config.name,
                    "tasks": [{"name": "world_model", "horizon": 1},
                              {"name": "goal_prediction", "require_success": False}]}
            task_config.write_text(yaml.safe_dump({**spec, "cameras": ["top"]}))
            single = build_task_dataset(task_config)
            try:
                expected = np.array(ImageOps.pad(Image.fromarray(solid(70)), (224, 224)))
                np.testing.assert_array_equal(single[0]["condition"]["vision"][0].permute(1, 2, 0), expected)
            finally:
                single.close()

            task_config.write_text(yaml.safe_dump({**spec, "camera_layout": T_MOSAIC,
                                                  "cameras": list(MOSAIC_CAMERAS)}))
            cfg = dict(run_name="mosaic", action_dim=14, action_mode="padded", action_horizon=1,
                       action_normalization="hwm_affine", mixed_training=True, trajectory_only_training=True,
                       trajectory_config=str(task_config), camera_layout=T_MOSAIC, cameras=list(MOSAIC_CAMERAS),
                       validation_every=1, validation_trajectory_episodes=1, num_workers=0,
                       mixed_domain_cycle=["trajectory"],
                       vla_tasks={"world_model": 1., "goal_prediction": 1.})
            plain = TrajectoryStream(TrainConfig(**cfg), 0, 1, 0)
            augmented = TrajectoryStream(TrainConfig(**cfg, trajectory_color_jitter={"prob": 1., "brightness": 0.3}),
                                         0, 1, 0)
            samples, jittered = iter(plain), iter(augmented)
            try:
                self.assertEqual(plain.dataset.vision(0, 0).shape, (1, 3, 224, 224))
                for _ in range(4):
                    base, changed = next(samples), next(jittered)
                    self.assertEqual((base["task"], base["anchor_step"]), (changed["task"], changed["anchor_step"]))
                    base_views, changed_views = base["condition"]["vision"], changed["condition"]["vision"]
                    self.assertEqual(base_views.shape, (1, 3, 224, 224))
                    self.assertFalse(torch.equal(base_views, changed_views))
                    self.assertTrue(torch.equal(changed_views, changed["target"]["future_vision"]))
                    for row, column, value in ((70, 112, 70), (182, 56, 110), (182, 168, 155)):
                        self.assertEqual(base_views[0, 0, row, column].item(), value)
                for unjittered, with_jitter_config in zip(plain.validation, augmented.validation, strict=True):
                    self.assertTrue(torch.equal(unjittered["condition"]["vision"],
                                                with_jitter_config["condition"]["vision"]))
                    self.assertTrue(torch.equal(unjittered["target"]["future_vision"],
                                                with_jitter_config["target"]["future_vision"]))
                ids = torch.tensor([[2, 1]])
                tokens = {"text_batch": TextBatch.from_ids(ids, ids.ne(0)), "spans": torch.tensor([0])}
                pixels = torch.from_numpy(solid(143)).permute(2, 0, 1)
                vqa = {"task": "vqa_answer", "condition": {"vision": pixels[None]}}
                for stream in (plain, augmented):
                    prepared = prepare_batch([vqa], stream.cfg, None, tokens)
                    self.assertTrue(torch.equal(prepared["pixel_values"][0], pixels))
            finally:
                samples.close()
                jittered.close()
                plain.validation.close()
                augmented.validation.close()
