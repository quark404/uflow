"""Verify manifest-pinned trajectory EEF statistics.

Last modified: 2026-11-25
"""

import unittest
import json
import pickle
import tempfile
from pathlib import Path
from types import SimpleNamespace

import lmdb
import numpy as np
import yaml

from scripts.data.trajectory.fit_piper_eef_stats import fit
from juice.dataloader.trajectory.catalog import CatalogEpisodes, scan_catalog
from juice.dataloader.trajectory.common.eef_statistics import fit_eef_normalization
from juice.dataloader.trajectory.piper.eef import EEF_FIELDS, eef_semantics
from juice.dataloader.trajectory.common.schema import Episode, EpisodeRef
from juice.dataloader.trajectory.common.normalization import validate_normalization_contract
from juice.dataloader.trajectory.loader import TrajectoryStream, validate_training_sources
from tests.helpers.trajectories import write_hwm_pack


def fixture(source="first", pack="/tmp/pack", split="train"):
    conversion = {"type": "piper_recorded_xyzw_v1", "frame": "synthetic_only", "gripper_source": "master",
                  "gripper_closed": [0., 0.], "gripper_open": [1., 1.], "calibration_provenance": "synthetic"}
    values = np.zeros((4, 14), dtype=np.float32)
    values[:, [0, 1, 2, 7, 8, 9]] = np.arange(4)[:, None] + np.arange(6)[None, :]
    values[:, [6, 13]] = 0.5
    ref = EpisodeRef(source, split, pack, "key", "uuid", "task", 4)
    return Episode(ref, "task", ("top",), values, np.ones_like(values, dtype=bool),
                   np.ones((4, 1), dtype=bool), EEF_FIELDS, eef_semantics(conversion),
                   {"action_conversion": conversion, "family": "agilex", "setting_type": "agilex"})


def manifest(*episodes, split="train"):
    return {"version": 1, "split": split, "episodes": [
        {"source": e.ref.source, "pack": e.ref.path, "uuid": e.ref.uuid} for e in episodes]}


class EEFStatisticsTests(unittest.TestCase):
    def test_shared_contracts_match_existing_normalizer(self):
        first, second = fixture(), fixture("second", "/tmp/pack2")
        contracts = fit_eef_normalization([first, second], manifest(first, second), 4)
        for name, episode in (("first", first), ("second", second)):
            cfg = contracts[name]
            validate_normalization_contract(cfg, "hwm_affine", EEF_FIELDS, episode.action_semantics)
            self.assertEqual(cfg["provenance"]["sampled_frames_by_source"], {"first": 4, "second": 4})
            self.assertEqual(cfg["provenance"]["action_conversion"], episode.metadata["action_conversion"])
            self.assertEqual(cfg["scale"][6], 0.5)
            self.assertAlmostEqual(cfg["scale"][3], np.pi)
        self.assertEqual(contracts["first"]["scale"], contracts["second"]["scale"])

    def test_rejects_split_leakage_duplicates_missing_and_incompatible_semantics(self):
        first, second = fixture(), fixture("second", "/tmp/pack2")
        for episodes, requested in (([first], manifest(first, split="val")),
                                    ([fixture(split="val")], manifest(first)),
                                    ([first], manifest(first, second)),
                                    ([first, first], manifest(first)),
                                    ([first], manifest(first, first))):
            with self.subTest(episodes=episodes, requested=requested), self.assertRaises(ValueError):
                fit_eef_normalization(episodes, requested)
        second.metadata["action_conversion"]["gripper_source"] = "observed"
        second.action_semantics = eef_semantics(second.metadata["action_conversion"])
        with self.assertRaisesRegex(ValueError, "same frame"):
            fit_eef_normalization([first, second], manifest(first, second))

    def test_masks_and_degenerate_statistics(self):
        episode = fixture()
        episode.action_valid[0] = False
        result = fit_eef_normalization([episode], manifest(episode), 4)["first"]
        self.assertEqual(result["provenance"]["sampled_frames_by_source"]["first"], 3)
        episode.action_targets[:, [0, 1, 2, 7, 8, 9]] = 0
        with self.assertRaisesRegex(ValueError, "span"):
            fit_eef_normalization([episode], manifest(episode))

    def test_catalog_manifest_fit_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, pack = Path(tmp), Path(tmp) / "train" / "pack"
            write_hwm_pack(pack, "agilex")
            other = root / "train" / "other"
            write_hwm_pack(other, "agilex", identity="other")
            pose = np.zeros((6, 2, 7), np.float32)
            pose[:, :, :3] = np.arange(6)[:, None, None] / 10
            pose[:, :, 6] = 1
            with lmdb.open(str(pack / "meta")) as env, env.begin(write=True) as txn:
                txn.put(b"episode/observation/robot_state/cartesian_position", pickle.dumps(pose, protocol=4))
            conversion = {"type": "piper_recorded_xyzw_v1", "frame": "synthetic_only",
                          "gripper_source": "master", "gripper_closed": [100., 101.],
                          "gripper_open": [110., 111.], "calibration_provenance": "synthetic"}
            config = {"version": 1, "name": "fixture", "adapter": "hwm_lmdb",
                      "options": {"family": "agilex", "setting_type": "horizon_piper_435_low_beijing"},
                      "primary_camera": "top", "catalog": str(root / "catalog.sqlite"),
                      "splits": {"train": {"patterns": [str(pack), str(other)]}},
                      "normalization": {"mode": "deferred"}, "action_conversion": conversion}
            scan_catalog(config, root / "scan")
            path = root / "source.yaml"
            path.write_text(yaml.safe_dump(config))
            wanted = {"version": 1, "split": "train", "episodes": [
                {"source": "fixture", "pack": str(pack), "uuid": "episode"}]}
            result = fit(wanted, [path], 4)
            self.assertEqual(result["fixture"]["provenance"]["sampled_frames_by_source"], {"fixture": 4})
            provenance = result["fixture"]["provenance"]["source_catalogs"]["fixture"]
            self.assertEqual(provenance["source_config"], str(path))
            self.assertEqual(provenance["catalog"], config["catalog"])
            self.assertNotIn("catalog_sha256", provenance)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(wanted))
            config["episode_manifest"] = str(manifest_path)
            config["normalization"] = result["fixture"]
            path.write_text(yaml.safe_dump(config))
            dataset = CatalogEpisodes(path)
            try:
                self.assertEqual(len(dataset), 1)
                self.assertEqual(dataset[0].ref.uuid, "episode")
            finally:
                dataset.close()
            task_path = root / "task.yaml"
            task_path.write_text(yaml.safe_dump({"episode_config": path.name}))
            self.assertIn("fixture", validate_training_sources(task_path, "hwm_affine"))
            cfg = SimpleNamespace(trajectory_config=str(task_path), action_normalization="hwm_affine",
                                  validation_every=1)
            with self.assertRaisesRegex(ValueError, "would leak"):
                TrajectoryStream(cfg, rank=0, world=1, resume_key=None)
            wanted["episodes"][0]["uuid"] = "missing"
            manifest_path.write_text(json.dumps(wanted))
            with self.assertRaisesRegex(ValueError, "manifest hash"):
                validate_training_sources(task_path, "hwm_affine")
            with self.assertRaisesRegex(ValueError, "manifest hash disagrees"):
                fit(wanted, [path], 4)


if __name__ == "__main__":
    unittest.main()
