"""Offline joint-value checks and clean task indexes. Last modified: 2026-11-19."""

import json
import pickle
import sqlite3
import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import lmdb
import numpy as np
import yaml

from juice.dataloader.trajectory.catalog import CatalogEpisodes, scan_catalog
from juice.dataloader.trajectory.task_cache import read_index, write_index
from juice.dataloader.trajectory.tasks import TaskRule, TrajectoryTaskDataset
from scripts.data.trajectory import check_joints
from scripts.data.trajectory.check_joints import clean_index, scan_source
from scripts.data.trajectory.reindex_joint_checks import reindex_source
from tests.helpers.trajectories import write_hwm_pack, write_pack


class TrajectoryJointCheckTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for number in range(2):
            write_pack(self.root / "train" / "task" / f"pack_{number}",
                       identity=f"episode-{number}", length=7)
        self.source = {
            "version": 1, "name": "abc", "adapter": "abc130k_lmdb",
            "primary_camera": "top", "catalog": str(self.root / "catalog.sqlite"),
            "splits": {"train": str(self.root / "train")},
            "normalization": {"lower": [-4] * 14, "upper": [4] * 14, "provenance": "test"},
        }
        scan_catalog(self.source, self.root / "catalog-work")
        self.episodes = CatalogEpisodes(self.source)
        self.addCleanup(self.episodes.close)
        self.rules = [
            TaskRule("action_policy", horizon=2), TaskRule("goal_prediction", horizon=2),
            TaskRule("world_model", horizon=2), TaskRule("joint_lv", horizon=2),
        ]
        dataset = TrajectoryTaskDataset(self.episodes, self.episodes.sources, self.rules, ("top",))
        for episode in range(2):
            dataset.blocks.append((episode, 3, range(0, 5)))
            dataset.counts["joint_lv"] += 5
        self.old = self.root / "old.sqlite"
        write_index(self.old, dataset)
        self.episodes.close()

    def set_joint(self, episode, step, field, value, *, master=False):
        directory = self.root / "train" / "task" / f"pack_{episode}" / "meta"
        suffix = "master_joint_positions" if master else "joint_positions"
        key = f"episode-{episode}/{step // 4}/observation/robot_state/{suffix}".encode()
        with lmdb.open(str(directory), map_size=8 * 1024 * 1024) as environment:
            with environment.begin(write=True) as transaction:
                values = pickle.loads(transaction.get(key))
                values[step % 4, field] = value
                transaction.put(key, pickle.dumps(values))

    def test_bad_observed_and_master_values_filter_action_and_state_windows(self):
        self.set_joint(0, 3, 2, 33088)
        self.set_joint(0, 5, 13, 1895, master=True)
        status = scan_source(self.source, self.root / "work", ranks=1, io_threads=2,
                             normalized_limit=10)
        self.assertEqual((status["episodes_checked"], status["steps_checked"], status["bad_steps"]), (2, 14, 2))
        output = self.root / "clean.sqlite"
        summary = clean_index(self.old, output, self.episodes, self.rules, self.root / "work")
        self.assertGreater(summary["removed_windows"], 0)
        cached = read_index(output, self.episodes, self.rules)
        anchors = {}
        for episode, rule, values in cached["blocks"]:
            if episode == 0:
                anchors.setdefault(self.rules[rule].name, []).extend(values)
        self.assertEqual(anchors["action_policy"], [0])
        self.assertEqual(anchors["world_model"], [0])
        self.assertEqual(anchors["joint_lv"], [0, 1, 2, 4])
        self.assertNotIn(3, anchors["goal_prediction"])
        self.assertIn(5, anchors["goal_prediction"])
        self.assertEqual(scan_source(self.source, self.root / "work", ranks=1, io_threads=1,
                                     normalized_limit=10)["bad_steps"], 2)
        with self.assertRaisesRegex(ValueError, "limit"):
            scan_source(self.source, self.root / "work", ranks=1, io_threads=1,
                        normalized_limit=20)

    def test_nonfinite_value_is_reported(self):
        self.set_joint(0, 3, 13, np.nan)
        status = scan_source(self.source, self.root / "work", ranks=1, io_threads=1,
                             normalized_limit=10)
        self.assertEqual(status["bad_steps"], 1)
        with sqlite3.connect(self.root / "work" / "joints.sqlite") as connection:
            bad = connection.execute("SELECT bad_steps FROM episodes WHERE position=0").fetchone()[0]
        self.assertIn('"step": 3', bad)
        self.assertIn("nonfinite", bad)

    def test_unfinished_scan_and_existing_index_are_not_written(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            clean_index(self.old, self.root / "clean.sqlite", self.episodes, self.rules, self.root / "work")
        scan_source(self.source, self.root / "work", ranks=1, io_threads=1, normalized_limit=10)
        output = self.root / "clean.sqlite"
        clean_index(self.old, output, self.episodes, self.rules, self.root / "work")
        with self.assertRaises(FileExistsError):
            clean_index(self.old, output, self.episodes, self.rules, self.root / "work")

    def test_ledger_shows_checked_excluded_and_pending_sources(self):
        work = self.root / "ledger-work"
        progress = work / "checked" / "progress.json"
        progress.parent.mkdir(parents=True)
        progress.write_text(json.dumps({
            "status": "indexed", "episodes_checked": 2, "episodes_total": 2,
            "steps_checked": 14, "bad_steps": 1, "removed_windows": 3,
            "new_index": "/jfs/checked/tasks.sqlite",
        }))
        ledger = self.root / "progress.md"
        with patch.object(check_joints, "action_sources", return_value=["checked", "pending", "agilex"]):
            check_joints._update_ledger(work, ledger)
        text = ledger.read_text()
        self.assertIn("| checked | indexed | 2/2 | 14 | 1 | 3 |", text)
        self.assertIn("| agilex | excluded |", text)
        self.assertNotIn("| pending |", text)
        self.assertIn("1 个来源未处理：`pending`", text)
        self.assertIn("progress.json", text)
        self.assertNotIn("`/jfs/checked/tasks.sqlite`", text)

    def test_scan_only_does_not_require_or_create_task_index(self):
        source = self.root / "source.yaml"
        source.write_text(yaml.safe_dump(self.source))
        task = self.root / "task.yaml"
        task.write_text(yaml.safe_dump({"episode_config": str(source), "tasks": []}))
        work = self.root / "scan-only"
        args = ["check_joints", "--task-config", str(task), "--source", "abc",
                "--work-dir", str(work), "--scan-only", "--ranks", "1", "--io-threads", "1"]
        with patch.object(sys, "argv", args), patch.object(check_joints, "_update_ledger"):
            check_joints.main()
        progress = json.loads((work / "abc" / "progress.json").read_text())
        self.assertEqual(progress["status"], "scanned")
        self.assertFalse(list(work.rglob("tasks.sqlite")))

    def test_padded_action_window_and_state_are_filtered_separately(self):
        rule = TaskRule("action_policy", horizon=4, tail="pad")
        bad = {"action": {5}, "state": {2}}
        self.assertEqual(check_joints.rejected_anchors(rule, bad), {1, 2, 3, 4})
        self.assertEqual(check_joints.rejected_anchors(TaskRule("joint_lv", horizon=2), bad), {2})
        self.assertEqual(check_joints.rejected_anchors(TaskRule("goal_prediction"), bad), {2})

    def test_first_action_placeholder_does_not_remove_windows(self):
        bad = {"action": {0}, "state": set()}
        for rule in self.rules:
            with self.subTest(task=rule.name):
                self.assertEqual(check_joints.rejected_anchors(rule, bad), set())

    def test_reuse_full_scan_for_selected_episodes(self):
        self.set_joint(1, 3, 2, 33088)
        scans = self.root / "scans"
        scan_source(self.source, scans / "abc", ranks=1, io_threads=1)
        self.episodes.ids = self.episodes.ids[1:]
        self.episodes.lengths = self.episodes.lengths[1:]
        selected = TrajectoryTaskDataset(self.episodes, self.episodes.sources, self.rules, ("top",))
        old = self.root / "selected.sqlite"
        write_index(old, selected)
        output = self.root / "output"
        result = reindex_source(self.episodes, old, self.rules, scans, output)
        work = output / "work" / "abc"
        with sqlite3.connect(work / "joints.sqlite") as connection:
            position, uuid, bad = connection.execute(
                "SELECT position,uuid,bad_steps FROM episodes").fetchone()
        self.assertEqual((position, uuid), (0, "episode-1"))
        self.assertEqual({item["step"] for item in json.loads(bad)}, {3})
        self.assertGreater(result["removed_windows"], 0)
        self.assertEqual(result["verification"], "all_original_and_filtered_blocks")

    def test_verify_filtered_blocks_detects_wrong_exclusions(self):
        rules = [TaskRule("action_policy", horizon=2), TaskRule("goal_prediction")]
        original = [(0, 0, range(6)), (0, 1, range(6)), (1, 0, range(3))]
        filtered = [(0, 0, range(0, 1)), (0, 0, range(3, 5)),
                    (0, 1, range(5)), (1, 0, range(3))]
        bad = {0: {"action": {3}, "state": {5}}}
        check_joints.verify_filtered_blocks(original, filtered, rules, bad)
        filtered[0] = (0, 0, range(2))
        with self.assertRaisesRegex(ValueError, "filtered windows"):
            check_joints.verify_filtered_blocks(original, filtered, rules, bad)

    def test_clean_robotwin_uses_distinct_action_and_observed_state(self):
        pack = self.root / "hwm" / "train" / "pack"
        write_hwm_pack(pack, "robotwin")
        with lmdb.open(str(pack / "meta")) as environment:
            with environment.begin(write=True) as transaction:
                prefix = "episode/observation/robot_state/"
                action = pickle.loads(transaction.get((prefix + "joint_positions").encode()))
                observed = action.copy()
                action[2, 3] = 33088
                observed[4, 5] = 33088
                transaction.put((prefix + "joint_positions").encode(), pickle.dumps(action))
                transaction.put((prefix + "observed_joint_positions").encode(), pickle.dumps(observed))
        source = {
            "version": 1, "name": "robotwin2_clean_2500", "adapter": "hwm_lmdb",
            "options": {"family": "robotwin"}, "primary_camera": "top",
            "catalog": str(self.root / "hwm.sqlite"),
            "splits": {"train": {"patterns": [str(pack)]}},
            "normalization": {"lower": [-10] * 14, "upper": [10] * 14},
        }
        scan_catalog(source, self.root / "hwm-catalog")
        status = scan_source(source, self.root / "hwm-work", ranks=1, io_threads=2)
        self.assertEqual(status["bad_steps"], 2)
        with sqlite3.connect(self.root / "hwm-work" / "joints.sqlite") as connection:
            bad = json.loads(connection.execute("SELECT bad_steps FROM episodes").fetchone()[0])
        self.assertEqual({(item["step"], item["kind"]) for item in bad}, {(2, "action"), (4, "state")})

    def test_native_control_and_behavior_do_not_pass_as_joint_checked(self):
        for family in ("libero", "behavior"):
            contract = {"kind": "native_xyz_rotvec" if family == "libero" else "joint_fk",
                        "family": family, "joint_min_max": [[1, 0]] * 20}
            with self.subTest(family=family), patch.object(check_joints, "source_contract", return_value=contract):
                with self.assertRaises(NotImplementedError):
                    check_joints._settings_for({"name": family, "catalog": "/test", "adapter": "hwm_lmdb"}, 10)


if __name__ == "__main__":
    unittest.main()
