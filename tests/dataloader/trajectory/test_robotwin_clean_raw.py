"""Clean2500 in-place indexing and frame-accurate reads. Last modified: 2026-11-23."""

import importlib.util
import json
from pathlib import Path
import tempfile
from unittest import TestCase, skipUnless

import numpy as np
import pyarrow as arrow
import pyarrow.parquet as parquet
import yaml

from juice.dataloader.trajectory.common.robotwin_clean_raw import CAMERA_STREAMS, source_paths
from juice.dataloader.trajectory.tasks import build_task_dataset
from juice.utils.mosaic import MOSAIC_CAMERAS, T_MOSAIC, t_mosaic
from scripts.data.trajectory.bundle import build_bundle, compose, verify_collection
from scripts.data.trajectory.index_robotwin_clean_raw import index_raw


@skipUnless(importlib.util.find_spec("av"), "requires optional robotwin-raw video decoder")
class Clean2500RawTest(TestCase):
    def test_index_bundle_reads_original_frames_and_preserves_action_alignment(self):
        import av

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source"
            (source / "meta").mkdir(parents=True)
            episodes = [{"episode_index": index, "length": 220} for index in range(2500)]
            episodes[0].update(length=6, source_episode_index=0, source_task="adjust_bottle",
                               tasks=["Pick up the bottle."])
            episodes[1]["length"] += 1
            (source / "meta/episodes.jsonl").write_text("".join(f"{json.dumps(row)}\n" for row in episodes))
            actions = np.arange(84, dtype=np.float32).reshape(6, 14) / 100
            states = actions[::-1].copy()
            parquet_path, _ = source_paths(source, episodes[0])
            parquet_path.parent.mkdir(parents=True)
            parquet.write_table(arrow.table({"action": actions.tolist(), "observation.state": states.tolist(),
                                             "frame_index": list(range(6)), "episode_index": [0] * 6,
                                             "timestamp": np.arange(6) / 50}), parquet_path)
            decoded = {}
            for channel, camera in enumerate(MOSAIC_CAMERAS):
                _, video_path = source_paths(source, episodes[0], CAMERA_STREAMS[camera][1])
                video_path.parent.mkdir(parents=True)
                with av.open(str(video_path), "w") as container:
                    stream = container.add_stream("mpeg4", rate=50)
                    stream.width, stream.height, stream.pix_fmt = 32, 24, "yuv420p"
                    stream.codec_context.gop_size = 2
                    for step in range(6):
                        pixels = np.full((24, 32, 3), 35 + 20 * step, dtype=np.uint8)
                        pixels[..., channel] += 60
                        for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                            container.mux(packet)
                    for packet in stream.encode(None):
                        container.mux(packet)
                with av.open(str(video_path)) as container:
                    decoded[camera] = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
            output = root / "assets"
            tasks = root / "tasks.yaml"
            tasks.write_text(yaml.safe_dump({"version": 1, "episode_config": "collection.yaml", "cameras": ["top"],
                                             "tasks": [{"name": "joint_va", "horizon": 1}]}))
            report = index_raw(source, output, tasks, 1, 4242)
            self.assertEqual(report["windows"], 5)
            manifest = output / "source.yaml"
            name = "robotwin2_clean_2500"
            build_bundle({"schema_version": 1, "source": name, "catalog": "catalog.sqlite",
                          "task_index": "tasks.sqlite", "validation_episodes": [], "camera_layout": T_MOSAIC,
                          "raw_root": "../source", "representations": {"xyz_stats": "xyz.json"}}, manifest)
            inventory = Path("data/trajectory/sources/robotwin2_clean_2500.json")
            collection = root / "collection.yaml"
            compose(collection, inventory, [manifest])
            self.assertEqual(verify_collection(collection, None, None)[0]["training_windows"], 5)
            dataset = build_task_dataset(tasks)
            try:
                episode = dataset.episodes[0]
                adapter = dataset.episodes.datasets[0].adapter
                native = adapter._episode(episode.ref)
                np.testing.assert_array_equal(native.action_targets[1:], actions[:-1])
                self.assertFalse(native.action_valid[0].any())
                np.testing.assert_array_equal(native.observations["observation/robot_state/observed_joint_positions"], states)
                for step in (5, 0, 4, 2):
                    actual = dataset.vision(0, step).numpy()[0].transpose(1, 2, 0)
                    expected = t_mosaic({camera: frames[step] for camera, frames in decoded.items()})
                    np.testing.assert_array_equal(actual, expected)
                sample = dataset[2]
                expected = t_mosaic({camera: frames[3] for camera, frames in decoded.items()})
                np.testing.assert_array_equal(sample["target"]["future_vision"].numpy()[0].transpose(1, 2, 0),
                                              expected)
                self.assertEqual(sample["cameras"], MOSAIC_CAMERAS)
            finally:
                dataset.close()
            self.assertFalse(adapter.videos)
