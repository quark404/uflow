"""RoboTwin Clean conversion and distinct action/state alignment.

Last modified: 2026-11-17
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa

from juice.dataloader.trajectory.common.hwm import HWMTrajectoryAdapter
from juice.dataloader.trajectory.common.representation import state_semantics, training_representation_source
from juice.dataloader.trajectory.loader import validate_episode
from juice.dataloader.trajectory.sources import get_source, stage_sources
from juice.training.config import TrainConfig
from scripts.data.trajectory.convert_robotwin_clean import validate_alignment, write_episode
from scripts.data.trajectory.publish_robotwin_clean import copy_checked
from tests.helpers.trajectories import write_hwm_pack


class CleanRobotwinTests(unittest.TestCase):
    def test_publication_copy_is_verified_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, destination = root / "source", root / "target" / "data.mdb"
            source.write_bytes(b"clean dataset")
            receipt = copy_checked((source, destination))
            self.assertEqual(receipt["bytes"], len(b"clean dataset"))
            self.assertEqual(destination.read_bytes(), source.read_bytes())
            with self.assertRaises(FileExistsError):
                copy_checked((source, destination))

    def test_alignment_uses_original_episode_index_for_remapped_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            parquet = root / "episode_000200.parquet"
            video = root / "episode_000200.mp4"
            parquet.symlink_to(root / "episode_002200.parquet")
            video.symlink_to(root / "episode_002200.mp4")
            episode = {"episode_index": 200, "source_episode_index": 2200, "length": 2}
            table = pa.table({"frame_index": [0, 1], "episode_index": [2200, 2200],
                              "timestamp": [0.0, 0.02]})
            validate_alignment(table, episode, parquet, video)
            with self.assertRaises(ValueError):
                validate_alignment(table.set_column(1, "episode_index", pa.array([200, 200])),
                                   episode, parquet, video)
            video.unlink()
            video.symlink_to(root / "episode_002201.mp4")
            with self.assertRaises(ValueError):
                validate_alignment(table, episode, parquet, video)

    def test_alignment_and_independent_anchor_state(self):
        import lmdb
        with tempfile.TemporaryDirectory() as temporary:
            pack = Path(temporary) / "pack"
            states = write_hwm_pack(pack, "robotwin")
            actions = states + 50
            with lmdb.open(str(pack / "meta"), map_size=8 * 1024 * 1024) as env:
                with env.begin(write=True) as transaction:
                    transaction.delete(b"episode/observation/robot_state/joint_positions")
                    write_episode(transaction, "episode", states, actions)
            source = {"name": "robotwin2_clean_2500", "adapter": "hwm_lmdb", "split": "train",
                      "paths": [str(pack)], "max_episodes": 1, "primary_camera": "top",
                      "options": {"family": "robotwin", "setting_type": "aloha_v2"}}
            adapter = HWMTrajectoryAdapter()
            reference = adapter.discover(source)[0]
            try:
                episode = adapter.read_episode(reference)
                self.assertFalse(episode.action_valid[0].any())
                np.testing.assert_array_equal(episode.action_targets[1:], actions[:-1])
                window = adapter.read_window(reference, [1, 2, -1])
                np.testing.assert_array_equal(window.action_targets[:2], actions[:2])
                self.assertFalse(window.action_valid[-1].any())
                self.assertEqual(window.action_semantics, "lerobot_action_from_previous_observation")
            finally:
                adapter.close()
            source["normalization"] = get_source(source["name"]).native_normalization()
            source["catalog"] = str(Path(temporary) / "unused")
            source = training_representation_source(source, "joint", "joint", calibration_provenance="fixture")
            self.assertEqual(source["state_normalization"]["semantics"], state_semantics(source["name"]))
            from juice.dataloader.trajectory.common.representation import HWMRepresentationAdapter
            adapter = HWMRepresentationAdapter()
            adapter.configure(source)
            try:
                episode = adapter.read_episode(reference)
                self.assertEqual(episode.metadata["state_semantics"],
                                 "source_observation_state_at_t_physical_provenance_unknown")
                validate_episode(episode, TrainConfig(run_name="clean", action_dim=16, state_dim=16,
                                 action_mode="padded", action_normalization="hwm_affine"),
                                 {reference.source: source}, {})
                state, valid = adapter.read_state(reference, 2)
                np.testing.assert_array_equal(state, states[2])
                self.assertTrue(valid.all())
                np.testing.assert_array_equal(adapter.read_window(reference, [3]).action_targets[0], actions[2])
            finally:
                adapter.close()

    def test_source_is_not_in_existing_posttrain_defaults(self):
        self.assertNotIn("robotwin2_clean_2500", stage_sources("posttrain"))
        self.assertEqual(get_source("robotwin2_clean_2500").stage, "posttrain_clean")


if __name__ == "__main__":
    unittest.main()
