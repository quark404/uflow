"""Source-specific XYZ normalization. Last modified: 2026-11-23."""

from copy import deepcopy
import hashlib
import fnmatch
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import torch
import yaml

from juice.dataloader.trajectory.common.representation import (
    representation_normalization, training_representation_source,
)
from juice.training.config import TrainConfig
from juice.training.recipes.robotwin2 import load_xyz_statistics, robotwin2_recipe


class MultisourceXYZTests(unittest.TestCase):
    def test_beijing_partition_covers_compound_piper_x_names(self):
        from scripts.data.trajectory.prepare_robotwin2 import partition_beijing_robots
        from scripts.data.trajectory.fit_robotwin_xyz import validate_beijing_robot_catalogs

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "horizon_beijing"
            packs = [str(directory / name) for name in (
                "user-piper-task", "user-piper_x-task", "user-gripper_sleeve_sharp_piper_x-task")]
            inventory = {"data_base": str(root), "sources": {
                "horizon_beijing": {"path_patterns": [f"{directory}/*"], "exclude_patterns": []},
                "horizon_beijing_piper_x": {"path_patterns": [f"{directory}/*-piper_x-*"]}}}
            partition_beijing_robots(inventory)
            selected = {}
            sources = {}
            for name, spec in inventory["sources"].items():
                selected[name] = [pack for pack in packs
                                  if any(fnmatch.fnmatch(pack, pattern) for pattern in spec["path_patterns"])
                                  and not any(fnmatch.fnmatch(pack, pattern)
                                              for pattern in spec.get("exclude_patterns", []))]
                catalog = root / f"{name}.sqlite"
                with sqlite3.connect(catalog) as connection:
                    connection.execute("CREATE TABLE episodes(pack TEXT,split TEXT,status TEXT)")
                    connection.executemany("INSERT INTO episodes VALUES (?,'train','ready')",
                                           [(pack,) for pack in selected[name]])
                sources[name] = {"catalog": str(catalog)}
            self.assertEqual(selected["horizon_beijing"], packs[:1])
            self.assertEqual(selected["horizon_beijing_piper_x"], packs[1:])
            validate_beijing_robot_catalogs(sources)
            with sqlite3.connect(sources["horizon_beijing"]["catalog"]) as connection:
                connection.execute("INSERT INTO episodes VALUES (?,'train','ready')", (packs[-1],))
            with self.assertRaisesRegex(ValueError, "mixed robot catalog"):
                validate_beijing_robot_catalogs(sources)

    def test_beijing_robots_keep_separate_left_right_xyz_and_reject_swapped_tables(self):
        from juice.dataloader.trajectory.common.conversion import source_contract
        from juice.dataloader.trajectory.common.normalization import denormalize_action, normalize_action
        from juice.dataloader.trajectory.sources import get_source

        names = ("horizon_beijing", "horizon_beijing_piper_x")
        contracts = {name: source_contract(name) for name in names}
        self.assertNotEqual(contracts[names[0]]["setting"], contracts[names[1]]["setting"])
        self.assertNotEqual(contracts[names[0]]["kinematics"]["urdf_sha256"],
                            contracts[names[1]]["kinematics"]["urdf_sha256"])
        with tempfile.TemporaryDirectory() as temporary:
            catalog = Path(temporary) / "catalog.sqlite"
            catalog.write_bytes(b"test catalog identity")
            statistics, sources = {}, {}
            for number, name in enumerate(names):
                statistics[name] = {
                    "version": 1, "method": "train_catalog_full_frame_xyz_minmax_v1",
                    "source": name, "frame": "base", "representation": "eef8",
                    "minimum": [[-1 - number, -2, -3], [-4, -5 - number, -6]],
                    "maximum": [[1 + number, 2, 3], [4, 5 + number, 6]],
                    "validation_seed": 4242, "validation_scope": "source",
                    "validation_episodes": ([{"source": name, "episode_id": "held"}] if number else []),
                    "catalog_sha256": hashlib.sha256(catalog.read_bytes()).hexdigest(),
                    "urdf_sha256": contracts[name]["kinematics"]["urdf_sha256"]}
                sources[name] = {
                    "name": name, "adapter": "hwm_lmdb", "catalog": str(catalog),
                    "normalization": get_source(name).native_normalization(),
                    "options": {"family": "agilex", "setting_type": contracts[name]["setting"]}}
            for name in names:
                original_open = Path.open

                def no_catalog_read(path, *args, **kwargs):
                    if path == catalog:
                        raise AssertionError("startup read the entire source catalog")
                    return original_open(path, *args, **kwargs)

                with patch.object(Path, "open", new=no_catalog_read):
                    source = training_representation_source(
                        sources[name], "eef8", calibration_provenance="test", xyz_stats=statistics[name])
                self.assertNotIn("state_normalization", source)
                bounds = source["normalization"]
                self.assertEqual(bounds["provenance"]["source"], name)
                raw = np.zeros((2, 2, 8), dtype=np.float32)
                raw[0, :, :3] = statistics[name]["minimum"]
                raw[1, :, :3] = statistics[name]["maximum"]
                raw[:, :, 3] = 1
                raw[:, :, -1] = np.asarray(bounds["shift"]).reshape(2, 8)[:, -1]
                raw = torch.from_numpy(raw.reshape(2, 16))
                normalized = normalize_action(raw, torch.ones_like(raw, dtype=torch.bool), bounds)
                np.testing.assert_allclose(normalized.reshape(2, 2, 8)[0, :, :3], -1)
                np.testing.assert_allclose(normalized.reshape(2, 2, 8)[1, :, :3], 1)
                np.testing.assert_allclose(normalized.reshape(2, 2, 8)[:, :, 3], 1)
                np.testing.assert_allclose(denormalize_action(normalized, bounds), raw, atol=1e-6)
            with self.assertRaisesRegex(ValueError, "matching EEF8 source"):
                training_representation_source(
                    sources[names[0]], "eef8", calibration_provenance="test", xyz_stats=statistics[names[1]])

    def test_reusable_yaml_preserves_fitted_source_bounds_and_rejects_edits(self):
        from scripts.data.trajectory.fit_robotwin_xyz import xyz_yaml_table

        stats = {"version": 2, "sources": {
            "challenge": {"source": "challenge", "minimum": [[-1, -2, -3]] * 2,
                          "maximum": [[1, 2, 3]] * 2, "validation_episodes": [{"episode_number": 0}]}}}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            audit = root / "stats.json"
            audit.write_text(json.dumps(stats))
            table = xyz_yaml_table(stats, audit)
            path = root / "bounds.yaml"
            path.write_text(yaml.safe_dump(table))
            self.assertEqual(load_xyz_statistics(path), stats)
            table["sources"]["challenge"]["maximum"][0][0] = 100
            path.write_text(yaml.safe_dump(table))
            with self.assertRaisesRegex(ValueError, "disagree"):
                load_xyz_statistics(path)

    def test_pretrain_stats_are_source_specific_and_state_is_disabled(self):
        names = ["challenge", "robotwin1_0"]
        stats = {name: {"minimum": [[-1, -2, -3]] * 2,
                        "maximum": [[1, 2, 3]] * 2,
                        "source": name, "validation_episodes": []} for name in names}
        collection = {"inventory": "/inventory.json", "sources": names}
        tasks = {"tasks": [{"name": "action_policy", "horizon": 16}]}
        for name in names:
            representation_normalization(name, "joint", "absolute_observed_joint_target")
        with patch("juice.training.recipes.robotwin2.yaml.safe_load",
                   side_effect=[deepcopy(collection), deepcopy(tasks)]), \
                patch("pathlib.Path.read_text", return_value=""):
            cfg, selected, _ = robotwin2_recipe(
                TrainConfig(run_name="test"), "/collection.yaml", "/tasks.yaml",
                action="eef8", state=None, stage="pretrain", sources=names,
                xyz_stats={"version": 2, "sources": stats})
        self.assertEqual(cfg.state_dim, 0)
        for name in names:
            self.assertEqual(selected["overrides"][name]["representations"]["xyz_stats"], stats[name])
            bounds = representation_normalization(
                name, "eef8", "absolute_observed_joint_target", xyz_stats=stats[name])
            self.assertEqual(bounds["scale"][:3], [1, 2, 3])
            self.assertEqual(bounds["scale"][3:7], [1, 1, 1, 1])

    def test_stats_require_complete_selected_sources(self):
        with patch("juice.training.recipes.robotwin2.yaml.safe_load",
                   return_value={"inventory": "/inventory", "sources": ["challenge"]}), \
                patch("pathlib.Path.read_text", return_value=""), \
                self.assertRaisesRegex(ValueError, "selected sources"):
            robotwin2_recipe(TrainConfig(run_name="test"), "/collection", "/tasks",
                             action="eef8", sources=["challenge"],
                             xyz_stats={"version": 2, "sources": {}})

    def test_fitting_excludes_validation_and_keeps_per_source_bounds(self):
        from scripts.data.trajectory.fit_robotwin_xyz import fit_sources

        datasets, records = [], []
        for name, shift in (("challenge", 0), ("robotwin1_0", 10)):
            dataset = MagicMock()
            dataset.config = {"name": name, "catalog": f"/{name}.sqlite", "representations": {"action": "joint"}}
            dataset.adapter.representation_config = {"action": "joint"}
            dataset.__len__.return_value = 2
            def convert(values, mask):
                return SimpleNamespace(representation=lambda representation: (values, mask))
            dataset.adapter.representation_fk.convert.side_effect = convert
            datasets.append(dataset)
            for number in range(2):
                values = np.ones((2, 2, 8))
                values[0, :, :3] = shift + number
                values[1, :, :3] = shift + number + 2
                records.append(SimpleNamespace(
                    ref=SimpleNamespace(source=name, uuid=f"{name}-{number}"),
                    action_targets=values.reshape(2, 16),
                    action_valid=np.ones((2, 16), dtype=bool)))
        episodes = MagicMock()
        episodes.datasets = datasets
        episodes.sources = {name: {} for name in ("challenge", "robotwin1_0")}
        episodes.__len__.return_value = len(records)
        episodes.__getitem__.side_effect = records.__getitem__
        episodes.descriptor.side_effect = lambda number: (records[number].ref, {})
        split = {"seed": 4242, "trajectory_episodes": 1,
                 "trajectory": [{"episode_number": 0, "source": "challenge", "episode_id": "challenge-0"}]}
        contract = {"kinematics": {"arm_link_keys": [[], []], "urdf_sha256": "pinned"}}
        with patch("scripts.data.trajectory.fit_robotwin_xyz.source_contract", return_value=contract), \
                patch("scripts.data.trajectory.fit_robotwin_xyz.episode_public_id",
                      side_effect=lambda reference, source: reference.uuid), \
                patch("scripts.data.trajectory.fit_robotwin_xyz.file_sha256", return_value="catalog"):
            result = fit_sources(episodes, split)["sources"]
        self.assertEqual(result["challenge"]["minimum"], [[1, 1, 1], [1, 1, 1]])
        self.assertEqual(result["challenge"]["maximum"], [[3, 3, 3], [3, 3, 3]])
        self.assertEqual(result["robotwin1_0"]["minimum"], [[10, 10, 10], [10, 10, 10]])
        self.assertEqual(result["robotwin1_0"]["maximum"], [[13, 13, 13], [13, 13, 13]])
        self.assertEqual(result["challenge"]["validation_episodes"], split["trajectory"])


if __name__ == "__main__":
    unittest.main()
