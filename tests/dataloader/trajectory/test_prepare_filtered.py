"""Offline Catalog staging and publication-contract tests.

Last modified: 2026-11-29
"""

from contextlib import closing, redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import pickle
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import lmdb
import numpy as np

from juice.dataloader.trajectory.catalog import connect_readonly, initialize
from juice.dataloader.trajectory.common.conversion import source_contract
from juice.dataloader.trajectory.common.publication import NORM_STATS, QA_REPORT, check_logical_catalog
from juice.dataloader.trajectory.sources import get_source
from scripts.data.trajectory import prepare_filtered, publish_filtered


LENGTH = 40
JOINTS = "observation/robot_state/joint_positions"
MASTER = "observation/robot_state/master_joint_positions"


def write_store(directory, records):
    directory.mkdir(parents=True)
    with lmdb.open(str(directory), map_size=1024**2) as environment, environment.begin(write=True) as transaction:
        for key, value in records.items():
            transaction.put(key.encode(), pickle.dumps(value))


class PrepareFilteredTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.media = self.root / "media"
        self.catalog = self.root / "source.sqlite"
        self.staging = self.root / "staged"

    def make_catalog(self, name, packs, *, camera, gripper, old_mapping=False):
        config = {"version": 1, "name": name, "adapter": "hwm_lmdb", "splits": {}, "primary_camera": "top"}
        with closing(sqlite3.connect(self.catalog)) as database, database:
            initialize(database, config)
            report = {"source": name, "status": "complete", "pack_failures": 0, "primary_camera": "top"}
            database.execute("INSERT INTO metadata VALUES ('report', ?)", (json.dumps(report),))
            for pack_name, split, entries in packs:
                pack = self.media / split / pack_name
                index, meta, image = {"__len__": len(entries)}, {}, {}
                for identity, position, mode in entries:
                    index[identity] = {"uuid": identity, "num_steps": LENGTH}
                    state = np.full((LENGTH, 14), position, dtype=np.float32)
                    state[:, [6, 13]] = gripper / 2
                    master = np.full_like(state, 999)
                    master[:, [6, 13]] = gripper
                    if mode == "mask":
                        master[-1, 6] = np.nan
                    if mode != "no_master":
                        meta[f"{identity}/{MASTER}"] = master
                    if name == "robotwin2_clean_2500":
                        target = state.copy()
                        target[:, [6, 13]] = gripper
                        target[0] = np.nan
                        meta[f"{identity}/{JOINTS}"] = target
                        meta[f"{identity}/observation/robot_state/observed_joint_positions"] = state
                    else:
                        meta[f"{identity}/{JOINTS}"] = state
                    meta[f"{identity}/meta_data"] = {"num_steps": LENGTH, "instruction": "move"}
                    meta[f"{identity}/camera_names"] = [camera, "wrist"]
                    image[f"{identity}/{camera}/0"] = b"unopened during staging"
                    header = {"instruction": "move", "cameras": [camera, "wrist"],
                              "metadata": {"num_steps_per_shard": None, "preserved": True}}
                    if old_mapping:
                        header["metadata"]["camera_mapping"] = {"top": camera}
                    database.execute("""INSERT INTO episodes(pack,split,key,uuid,task,length,header,status)
                        VALUES (?,?,?,?,'task',?,?,'ready')""",
                        (str(pack), split, identity, identity, LENGTH, json.dumps(header)))
                write_store(pack / "index", index)
                write_store(pack / "meta", meta)
                write_store(pack / "image", image)
                database.execute("INSERT INTO packs VALUES (?,?,'fixture','scanned',?,?,NULL)",
                                 (str(pack), split, len(entries), len(entries)))

    def invoke(self, source, *extra, media=None):
        roots = (self.media,) if media is None else media
        with redirect_stdout(StringIO()) as stdout, \
                patch("juice.dataloader.trajectory.common.publication.MEDIA_MOUNTS", roots):
            prepare_filtered.main(["--source", source, "--catalog", str(self.catalog), "--staging", str(self.staging),
                                   "--version", "fixture", "--target-frames", "100", "--workers", "2",
                                   "--media-roots", *map(str, roots), *extra])
        return json.loads(stdout.getvalue())

    def stage(self, source, *extra, media=None):
        self.invoke(source, *extra, media=media)
        return tuple(json.loads((self.staging / name).read_text()) for name in (QA_REPORT, NORM_STATS))

    def check_logical(self, source, stats):
        with closing(connect_readonly(self.staging / "catalog.sqlite")) as database:
            packs = list(database.execute("SELECT split,path FROM packs"))
            rows = list(database.execute(
                "SELECT split,pack,uuid,length,status,"
                "json_extract(header,'$.metadata.camera_mapping') AS camera_mapping FROM episodes"))
            receipt = {
                "version": "fixture", "source_name": source, "media_root": str(self.media),
                "packs": [{"path": path} for _, path in packs],
                "splits": {split: {"episodes": count, "frames": frames} for split, count, frames in database.execute(
                    "SELECT split,COUNT(*),SUM(length) FROM episodes GROUP BY split")},
            }
            with patch("juice.dataloader.trajectory.common.publication.MEDIA_MOUNTS", (self.media,)):
                check_logical_catalog(self.staging, receipt, stats, packs, rows)

    def test_abc_backfills_top_without_changing_official_assignments_or_source_catalog(self):
        self.make_catalog("abc130k", [
            ("pack-a", "train", [("a-train", 0.5, "mask"), ("z-reject", 0.8, "no_master")]),
            ("pack-b", "val", [("b-val", 5.0, "clean")]),
        ], camera="top", gripper=0.6)
        conflict = self.root / "holdout.json"
        conflict.write_text(json.dumps(["a-train"]))
        with patch.dict(prepare_filtered.ABC_SPLITS, train=2, val=1):
            with self.assertRaisesRegex(ValueError, "official train"):
                self.stage("abc130k", "--holdout-file", str(conflict))
            qa, stats = self.stage("abc130k")
        self.assertEqual(qa["historical_ready_splits"], {"train": 2, "val": 1})
        self.assertEqual(qa["holdout_uuids"], ["b-val"])
        self.assertEqual(qa["rejected_episodes"], ["z-reject"])
        self.assertEqual(qa["bad_frames"]["episodes"], {"a-train": {"action_bad_frames": [39]}})
        self.assertEqual(stats["excluded_non_train"], {"b-val": "val"})
        self.assertEqual(stats["frame_count"], 39)
        self.assertEqual(stats["fit_episode_ids"], ["a-train"])
        np.testing.assert_allclose(stats["action_stats"]["mean"], [0.5] * 6 + [0.6] + [0.5] * 6 + [0.6])
        np.testing.assert_allclose(stats["state_stats"]["mean"], [0.5] * 6 + [0.3] + [0.5] * 6 + [0.3])
        with closing(connect_readonly(self.catalog)) as original, \
                closing(connect_readonly(self.staging / "catalog.sqlite")) as staged:
            query = "SELECT split,uuid,header FROM episodes ORDER BY uuid"
            old_rows = {uuid: json.loads(header) for _, uuid, header in original.execute(query)}
            self.assertNotIn("camera_mapping", old_rows["a-train"]["metadata"])
            for split, uuid, header in staged.execute(query):
                self.assertEqual(split, {"a-train": "train", "b-val": "val"}[uuid])
                old_rows[uuid]["metadata"]["camera_mapping"] = {"top": "top"}
                self.assertEqual(json.loads(header), old_rows[uuid])
        self.assertFalse((self.staging / "packs").exists())
        self.check_logical("abc130k", stats)

    def test_abc_eef8_fit_labels_master_gripper_targets_from_reader(self):
        self.make_catalog("abc130k", [
            ("pack-a", "train", [("a-train", 0.5, "clean")]),
            ("pack-b", "val", [("b-val", 5.0, "clean")]),
        ], camera="top", gripper=0.6)
        with patch.dict(prepare_filtered.ABC_SPLITS, train=1, val=1):
            _, stats = self.stage("abc130k")
        profile = get_source("abc130k")
        source = profile.represent({
            "name": "abc130k", "adapter": "hwm_lmdb", "primary_camera": "top", "cameras": ["top"],
            "options": profile.options({"dataset_type": "abc130k", "setting_type": "abc130k_dual_arm"}, None),
            "normalization": profile.native_normalization(),
        }, action="eef8", state="eef8", calibration_provenance="pinned_hwm_urdf_source_base_native")
        fk = SimpleNamespace(width=14, tcp_slots=(None, None), links=(None, None), contract=source_contract("abc130k"))

        def project(_, values, valid, representation):
            return (np.insert(values, (6, 13), 0, axis=1), np.insert(valid, (6, 13), True, axis=1))

        with closing(connect_readonly(self.staging / "catalog.sqlite")) as database, \
                patch("juice.dataloader.trajectory.common.representation.HWMJointConverter", return_value=fk), \
                patch.object(publish_filtered, "project_joint_tcp", side_effect=project):
            fitted = publish_filtered.fit_eef8(database, source, stats, {}, self.root)
        action, state = fitted["action_stats"], fitted["state_stats"]
        self.assertEqual(action["normalization"]["semantics"],
                         "hwm_joint_target:eef8:absolute_observed_joint_target_with_master_gripper")
        self.assertEqual(action["normalization"]["semantics"], f"hwm_joint_target:eef8:{profile.native_semantics}")
        self.assertEqual(state["normalization"]["semantics"], "actual_observed_state_at_t_not_master_or_command")
        np.testing.assert_allclose(np.asarray(action["mean"])[[7, 15]], 0.6)
        np.testing.assert_allclose(np.asarray(state["mean"])[[7, 15]], 0.3)

    def test_clean2500_uses_destination_aligned_reader_for_qa_and_holdout(self):
        source = "robotwin2_clean_2500"
        self.make_catalog(source, [
            ("pack", "train", [("train-episode", 0.4, "clean"), ("held-episode", 0.6, "clean")]),
        ], camera="head_camera", gripper=0.8)
        holdout = self.root / "holdout.json"
        holdout.write_text(json.dumps(["held-episode"]))
        qa, stats = self.stage(source, "--holdout-file", str(holdout))
        self.assertEqual(qa["rejected_episodes"], [])
        self.assertEqual(qa["added_release_holdout_uuids"], [])
        self.assertEqual(qa["accepted_holdout_episodes"], 1)
        self.assertEqual(qa["bad_frames"]["episodes"], {
            identity: {"action_bad_frames": [0]} for identity in ("train-episode", "held-episode")
        })
        self.assertEqual(stats["fit_episode_ids"], ["train-episode"])
        self.assertEqual(stats["frame_count"], LENGTH - 1)
        np.testing.assert_allclose(stats["action_stats"]["mean"], [0.4] * 6 + [0.8] + [0.4] * 6 + [0.8])
        np.testing.assert_allclose(stats["state_stats"]["mean"], [0.4] * 14)

    def test_catalog_only_backfills_even_episodes_with_unusable_action_without_running_qa(self):
        self.make_catalog("abc130k", [
            ("pack-a", "train", [("a-train", 0.5, "no_master")]),
            ("pack-b", "val", [("b-val", 5.0, "clean")]),
        ], camera="top", gripper=0.6)
        with patch.dict(prepare_filtered.ABC_SPLITS, train=1, val=1), \
                patch.object(prepare_filtered, "native_values") as read_values:
            result = self.invoke("abc130k", "--catalog-only")
        self.assertEqual(result["splits"], {"train": 1, "val": 1})
        self.assertEqual(result["backfilled_episodes"], 2)
        read_values.assert_not_called()
        with closing(connect_readonly(result["catalog"])) as database:
            rows = database.execute("SELECT split,uuid,header FROM episodes ORDER BY uuid")
            self.assertEqual([(split, uuid, json.loads(header)["metadata"]["camera_mapping"])
                              for split, uuid, header in rows],
                             [("train", "a-train", {"top": "top"}), ("val", "b-val", {"top": "top"})])
        self.assertEqual(list(self.staging.iterdir()), [self.staging / "catalog.sqlite"])

    def test_historical_holdout_and_optional_master_on_train_only_catalog(self):
        name = "horizon_shanghai_highcam"
        self.make_catalog(name, [
            ("pack-a", "train", [("train-observed", 0.5, "no_master"), ("train-master", 1.0, "clean")]),
            ("pack-b", "train", [("legacy-val", 5.0, "clean")]),
        ], camera="middle", gripper=0.16, old_mapping=True)
        plans = self.root / "sampling_plan.json"
        plans.write_text(json.dumps({"episodes": [{"uuid": "legacy-val"}, {"uuid": "not-in-catalog"}]}))
        fixed = self.root / "statistics.json"
        fixed.write_text(json.dumps({"sources": {name: {"validation_episodes": [
            {"source": name, "episode_id": "legacy-val"}]}}}))
        source = {"version": 1, "name": name, "adapter": "hwm_lmdb", "primary_camera": "top",
                  "options": {"family": "agilex", "setting_type": "horizon_piper_435_high"}, "splits": {}}
        with patch.object(prepare_filtered, "collection_sources", return_value=({}, [source], "")):
            qa, stats = self.stage(name, "--holdout-file", str(plans), "--holdout-file", str(fixed))
        self.assertEqual(qa["holdout_not_in_ready_catalog"], ["not-in-catalog"])
        self.assertEqual(qa["added_release_holdout_uuids"], [])
        self.assertEqual(stats["excluded_non_train"], {"legacy-val": "holdout"})
        self.assertEqual(stats["fit_episode_ids"], ["train-master", "train-observed"])
        self.assertEqual(stats["action_stats"]["mean"][0], 0.75)
        self.assertAlmostEqual(stats["action_stats"]["mean"][6], 0.12)
        self.assertAlmostEqual(stats["state_stats"]["mean"][6], 0.08)
        with closing(connect_readonly(self.staging / "catalog.sqlite")) as database:
            self.assertEqual(list(database.execute("SELECT DISTINCT split FROM packs"))[0][0], "train")
        self.check_logical(name, stats)

    def test_pnp_keeps_linked_components_and_falls_back_to_accepted_episodes(self):
        name = "horizon_pnp"
        self.make_catalog(name, [
            ("linked", "train", [("first", 0.5, "clean"), ("second", 1.0, "clean"), ("bad-legacy", 7.0, "clean")]),
        ], camera="middle", gripper=0.16, old_mapping=True)
        pack = self.media / "train" / "linked"
        external = self.root / "external"
        external.mkdir()
        for component in ("meta", "image"):
            target = external / component
            (pack / component).rename(target)
            (pack / component).symlink_to(target, target_is_directory=True)
        holdouts = self.root / "receipt.json"
        holdouts.write_text(json.dumps({"holdout_uuids": ["bad-legacy"]}))
        source = {"version": 1, "name": name, "adapter": "hwm_lmdb", "primary_camera": "top",
                  "options": {"family": "agilex", "setting_type": "horizon_piper_x_405_455"}, "splits": {}}
        with patch.object(prepare_filtered, "collection_sources", return_value=({}, [source], "")):
            qa, stats = self.stage(name, "--holdout-file", str(holdouts), media=(self.media, external))
        expected = min(("first", "second"), key=lambda uuid: hashlib.sha256(f"{name}/fixture/{uuid}".encode()).digest())
        self.assertEqual(qa["added_release_holdout_uuids"], [expected])
        self.assertEqual(qa["holdout_rejected_by_qa"], ["bad-legacy"])
        self.assertEqual(set(stats["fit_episode_ids"]), {"first", "second"} - {expected})
        with closing(connect_readonly(self.staging / "catalog.sqlite")) as database:
            self.assertEqual(database.execute("SELECT path,split FROM packs").fetchone()[:], (str(pack), "train"))
        self.assertEqual((pack / "meta").resolve(), external / "meta")
        self.assertEqual((pack / "image").resolve(), external / "image")

    def test_frame_budget_keeps_entire_packs(self):
        packs = [("a", 40), ("b", 60), ("c", 110), ("d", 20), ("e", 81)]
        self.assertEqual(list(prepare_filtered.group_packs(packs, 100)),
                         [("a", "b"), ("c",), ("d",), ("e",)])

    def test_staging_records_cross_root_targets_for_the_publisher(self):
        self.make_catalog("abc130k", [
            ("pack-a", "train", [("a-train", 0.5, "clean")]),
            ("pack-b", "val", [("b-val", 5.0, "clean")]),
        ], camera="top", gripper=0.6)
        pack = self.media / "train/pack-a"
        other = self.root / "other"
        other.mkdir()
        target = other / "image"
        (pack / "image").rename(target)
        (pack / "image").symlink_to(target)
        with patch.dict(prepare_filtered.ABC_SPLITS, train=1, val=1):
            with self.assertRaisesRegex(ValueError, "outside declared media roots"):
                self.invoke("abc130k")
            self.invoke("abc130k", media=(self.media, other))
        recorded = json.loads((self.staging / "component_targets.json").read_text())
        self.assertEqual(recorded, {str(pack): {"image": {
            "directory": str(target), "data_mdb": str(target / "data.mdb")}}})
