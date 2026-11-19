"""RoboDojo LMDB conversion contract. Last modified: 2026-11-19."""

import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lmdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as parquet

from scripts.data.trajectory.convert_robodojo import CAMERAS, convert_pack, convert_resumable_pack
from juice.dataloader.trajectory.common.hwm import HWMTrajectoryAdapter
from juice.dataloader.trajectory.sources import get_source


class RoboDojoConversionTest(unittest.TestCase):
    def test_completed_pack_is_reused_and_partial_attempt_is_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            episodes = [{"episode_index": 7, "length": 1, "tasks": ["task"]}]

            def failing_convert(source, output, selected, info):
                output.mkdir()
                (output / "partial").write_text("unfinished")
                raise RuntimeError("interrupted")

            with patch("scripts.data.trajectory.convert_robodojo.convert_pack", side_effect=failing_convert):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    convert_resumable_pack(root, root / "out", 0, episodes, {})
            self.assertEqual(len(list((root / "out/.partial").glob("*/pack/partial"))), 1)

            def successful_convert(source, output, selected, info):
                output.mkdir()
                result = {"source": "robodojo_v21", "episode_indices": [7], "episodes": 1, "frames": 1,
                          "action_next_state_different_frames": 0}
                import json
                (output / "COMPLETED.json").write_text(json.dumps(result))
                return result

            with patch("scripts.data.trajectory.convert_robodojo.convert_pack", side_effect=successful_convert):
                result = convert_resumable_pack(root, root / "out", 0, episodes, {})
            with patch("scripts.data.trajectory.convert_robodojo.convert_pack") as convert:
                self.assertEqual(convert_resumable_pack(root, root / "out", 0, episodes, {}), result)
                convert.assert_not_called()
            self.assertEqual(len(list((root / "out/.partial").glob("*/pack/partial"))), 1)

    def test_pack_preserves_cameras_task_and_distinct_action_state(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            data = source / "data/chunk-000"
            data.mkdir(parents=True)
            state = np.arange(42, dtype=np.float32).reshape(3, 14)
            action = state + 100
            table = pa.table({
                "action": action.tolist(), "observation.state": state.tolist(),
                "frame_index": [0, 1, 2], "episode_index": [0, 0, 0],
                "timestamp": [0.0, 0.04, 0.08],
            })
            parquet.write_table(table, data / "episode_000000.parquet")
            info = {"chunks_size": 1000, "fps": 25,
                    "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                    "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"}
            episodes = [{"episode_index": 0, "length": 3, "tasks": ["global task"]}]
            pack = root / "pack"
            with patch("scripts.data.trajectory.convert_robodojo.png_frames",
                       side_effect=lambda path: iter([b"a", b"b", b"c"])):
                result = convert_pack(source, pack, episodes, info)
            self.assertEqual(result["action_next_state_different_frames"], 2)
            with lmdb.open(str(pack / "meta"), readonly=True, lock=False) as env:
                with env.begin() as txn:
                    prefix = "robodojo_000000/"
                    read = lambda suffix: pickle.loads(txn.get((prefix + suffix).encode()))
                    np.testing.assert_array_equal(read("observation/robot_state/observed_joint_positions"), state)
                    targets = read("observation/robot_state/joint_positions")
                    self.assertTrue(np.isnan(targets[0]).all())
                    np.testing.assert_array_equal(targets[1:], action[:-1])
                    self.assertEqual(read("instructions"), "global task")
                    self.assertEqual(read("camera_names"), list(CAMERAS))
            with lmdb.open(str(pack / "image"), readonly=True, lock=False) as env:
                with env.begin() as txn:
                    for camera in CAMERAS:
                        self.assertEqual(pickle.loads(txn.get(f"robodojo_000000/{camera}/2".encode())), b"c")
            self.assertTrue((pack / "COMPLETED.json").is_file())
            source = {"name": "robodojo_v21", "adapter": "hwm_lmdb", "split": "train",
                      "paths": [str(pack)], "max_episodes": 1, "primary_camera": "top",
                      "options": {"family": "robotwin", "setting_type": "arx_x5"}}
            adapter = HWMTrajectoryAdapter()
            reference = adapter.discover(source)[0]
            try:
                episode = adapter.read_episode(reference)
                self.assertEqual(episode.instruction, "global task")
                self.assertEqual(episode.action_semantics, "lerobot_action_from_previous_observation")
                self.assertFalse(episode.action_valid[0].any())
                np.testing.assert_array_equal(episode.action_targets[1:], action[:-1])
                np.testing.assert_array_equal(episode.observations[
                    "observation/robot_state/observed_joint_positions"], state)
                window = adapter.read_window(reference, [1, 2])
                np.testing.assert_array_equal(window.action_targets, action[:2])
            finally:
                adapter.close()
            self.assertEqual(get_source("robodojo_v21").representations, ())
            with self.assertRaisesRegex(ValueError, "normalization"):
                get_source("robodojo_v21").native_normalization()


if __name__ == "__main__":
    unittest.main()
