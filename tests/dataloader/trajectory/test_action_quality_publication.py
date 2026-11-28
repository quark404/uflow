"""Offline tests for trajectory QA, publication and independent camera storage.

Last modified: 2026-11-28
"""

from contextlib import closing, contextmanager, redirect_stdout
from fractions import Fraction
import hashlib
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import pickle
import shutil
import sqlite3
import tempfile
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import lmdb
import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as parquet
import yaml

from juice.dataloader.trajectory.catalog import CatalogEpisodes, initialize, scan_catalog
from juice.dataloader.trajectory.common.conversion import source_contract
from juice.dataloader.trajectory.common.hwm import joint_fields
from juice.dataloader.trajectory.common.normalization import denormalize_action, normalize_action
from juice.dataloader.trajectory.common.publication import RECEIPT, VERSION_MARKER, validate_media_packs
from juice.dataloader.trajectory.common.representation import state_semantics, target_joint_semantics
from juice.dataloader.trajectory.common.schema import LanguageSegment
from juice.dataloader.trajectory.loader import TrajectoryStream, validate_training_sources
from juice.dataloader.trajectory.sources import get_source
from juice.dataloader.trajectory.task_cache import read_index, write_index
from juice.dataloader.trajectory.tasks import SUPPORTED_TASKS, TaskRule, TrajectoryTaskDataset
from juice.training.config import TrainConfig
from juice.utils.mosaic import MOSAIC_CAMERAS, T_MOSAIC
from scripts.data.trajectory.action_quality import ActionQuality, EpisodeValues
from scripts.data.trajectory.check_sources import audit
from scripts.data.trajectory.convert_robotwin_clean import convert_version
from scripts.data.trajectory.publish_filtered import publish as publish_filtered
from scripts.data.trajectory.publish_robotwin_clean import audit_pack, publish_version
from tests.dataloader.trajectory.test_piper_fk import synthetic_urdf
from tests.helpers.trajectories import toy_episode


def eef_spec():
    return {"fields": ["x", "y", "z", "qw", "qx", "qy", "qz", "grip"], "semantics": "eef",
            "xyz": [[0, 1, 2]], "quaternion": [[3, 4, 5, 6]], "unit_gripper": [[7]],
            "bounds": {"x": [-200, 200]}, "step_thresholds": {"xyz": [5, 20], "rotation": [0.1, 0.5]}}


def episode(identity, values, split="train", *, state=None):
    return EpisodeValues(identity, split, len(values), values.copy(), values.copy() if state is None else state)


class ActionQualityTests(unittest.TestCase):
    def setUp(self):
        self.quality = ActionQuality({"action": eef_spec(), "state": eef_spec()}, top_k=1)
        self.values = np.tile([0., 0., 0., 1., 0., 0., 0., 0.3], (101, 1))
        self.values[:, 0] = np.arange(101) / 10

    def test_numeric_and_physical_gate_then_tail_ranking(self):
        valid = self.values.copy()
        valid[1::2, 3:7] *= -1
        warn = self.values.copy()
        warn[30, 0] += 10
        cases = {"nan": (0, 0, np.nan, "nonfinite"), "inf": (0, 0, np.inf, "nonfinite"),
                 "jump": (30, 0, 100, "xyz_step"), "quat": (30, 3, 0.5, "nonunit_quaternion"),
                 "grip": (30, 7, 1.1, "physical_bound")}
        rows = [episode("ok", valid), episode("warn", warn)]
        for identity, (row, column, value, _) in cases.items():
            invalid = self.values.copy()
            invalid[row, column] = value
            rows.append(episode(identity, invalid))
        dead = self.values.copy()
        dead[30] = 0
        rows.extend([episode("dead", dead), episode("shape", self.values[:, :-1])])
        report = self.quality.audit(rows)
        self.assertEqual(set(report["rejected_episodes"]), {*cases, "dead", "shape"})
        self.assertNotIn("ok", report["findings"])
        self.assertEqual({issue["level"] for issue in report["findings"]["warn"]}, {"warn"})
        for key, code in {**{key: spec[-1] for key, spec in cases.items()},
                          "dead": "all_zero_frame", "shape": "shape_mismatch"}.items():
            self.assertIn(code, {issue["code"] for issue in report["findings"][key]})
        self.assertEqual(report["channels"]["action"]["tail_episodes"][0]["episode_id"], "warn")
        self.assertEqual(report["accepted_frames"], len(valid) + len(warn))

    def test_rotation_step_is_geodesic_not_quaternion_sign(self):
        values = self.values.copy()
        values[1, 3:7] = [np.cos(0.35), np.sin(0.35), 0, 0]
        result = self.quality.inspect(episode("rotation", values))
        angles = [issue["maximum"] for issue in result if issue["code"] == "rotation_step"]
        np.testing.assert_allclose(angles, [0.7, 0.7], atol=1e-14)

    def test_sparse_failures_retain_indices_and_fit_only_clean_frames(self):
        spike = self.values.copy()
        spike[30, 0] = 100
        spike[70, 7] = np.nan
        short = self.values[:3].copy()
        short[1, 7] = np.nan
        rows = [episode("spike", spike), episode("short", short), episode("held", spike, "holdout")]
        qa = self.quality.audit(rows, source="agilex", version="fixture",
                                max_bad_fraction=0.4, minimum_clean_steps=2)
        masks = {kind: [29, 30, 31, 70] for kind in ("action_bad_frames", "state_bad_frames")}
        self.assertEqual(qa["bad_frames"]["episodes"], {"spike": masks, "held": masks})
        self.assertEqual(qa["rejected_episodes"], ["short"])
        stats = self.quality.fit(rows, qa, version="fixture")
        self.assertEqual((stats["fit_episode_ids"], stats["frame_count"]), (["spike"], 97))
        clean = np.delete(self.values, [29, 30, 31, 70], axis=0)
        np.testing.assert_allclose(stats["action_stats"]["p01"], np.percentile(clean, 1, axis=0))

    def test_declared_initial_action_placeholder_is_not_a_state_failure_or_a_spike(self):
        state = self.values[:2].copy()
        for placeholder in (np.nan, 0):
            with self.subTest(placeholder=placeholder):
                action = state.copy()
                action[0] = placeholder
                rows = [EpisodeValues("aligned", "train", len(state), action, state,
                                      action_first_step_placeholder=True)]
                qa = self.quality.audit(rows, source="fixture", version="fixture", max_bad_fraction=0.1)
                self.assertEqual(qa["rejected_episodes"], [])
                self.assertEqual(qa["bad_frames"]["episodes"], {"aligned": {"action_bad_frames": [0]}})
                self.assertEqual([issue["code"] for issue in qa["findings"]["aligned"]],
                                 ["action_first_step_placeholder"])
                self.assertEqual(self.quality.fit(rows, qa, version="fixture")["frame_count"], 1)

    def test_fit_excludes_holdout_val_and_bad_and_does_not_clip(self):
        import torch

        rejected = self.values.copy()
        rejected[5, 0] = 99
        state = self.values.copy()
        state[:, 0] *= 2
        other = self.values + [130, 0, 0, 0, 0, 0, 0, 0]
        rows = [episode("train", self.values, state=state), episode("val", other, "val"),
                episode("holdout", other, "holdout"), episode("bad", rejected)]
        norm = self.quality.fit(rows, self.quality.audit(rows), version="test")
        action, observed = norm["action_stats"], norm["state_stats"]
        self.assertEqual(norm["rejected_episodes"], ["bad"])
        self.assertEqual(norm["excluded_non_train"], {"holdout": "holdout", "val": "val"})
        self.assertEqual((norm["episode_count"], norm["frame_count"]), (1, 101))
        np.testing.assert_allclose([action["q_min"][0], action["q_max"][0]], [0.1, 9.9])
        np.testing.assert_allclose([observed["q_min"][0], observed["q_max"][0]], [0.2, 19.8])
        self.assertEqual(action["constant_channels"], [1, 2])
        policy = action["normalization"]
        raw = torch.as_tensor(self.values, dtype=torch.float32)
        scaled = normalize_action(raw, torch.ones_like(raw, dtype=torch.bool), policy)
        self.assertGreater(float(scaled[-1, 0]), 1.0)
        torch.testing.assert_close(scaled[:, 3:7], raw[:, 3:7], rtol=0, atol=0)
        torch.testing.assert_close(denormalize_action(scaled, policy), raw)


class FrameWindowTests(unittest.TestCase):
    def test_action_placeholder_keeps_first_observation_and_goal_windows(self):
        samples = toy_episode(length=6)
        samples.action_targets[0] = np.nan
        samples.action_valid[0] = False
        samples.observations["robot/state"] = toy_episode(length=6).action_targets
        samples.observations["robot/state_valid"] = np.ones_like(samples.action_valid)
        samples.metadata["action_bad_frames"] = (0, 3, 5)
        samples.metadata["state_bad_frames"] = (2,)
        samples.metadata["all_bad_frames"] = (4,)
        sources = {"toy": {"adapter": "trajectory_test_toy",
                           "state_normalization": {"lower": [-40] * 2, "upper": [40] * 2}}}
        rules = [TaskRule(name, horizon=2) for name in ("action_policy", "goal_prediction", "joint_lv")]
        samples.language_segments = (LanguageSegment(0, 6, "move the object", origin="synthetic"),)
        with closing(TrajectoryTaskDataset([samples], sources, rules, ["top"])) as dataset:
            refs = [dataset.task_reference(index) for index in range(len(dataset))]
        actual = {(rules[ref.rule].name, ref.anchor) for ref in refs}
        self.assertIn(("action_policy", 0), actual)
        self.assertNotIn(("action_policy", 1), actual)
        self.assertIn(("goal_prediction", 0), actual)
        self.assertNotIn(("goal_prediction", 2), actual)
        self.assertIn(("joint_lv", 0), actual)
        self.assertNotIn(("joint_lv", 2), actual)

    def test_exact_task_consumption_with_stride_and_padding(self):
        samples = toy_episode(length=12)
        samples.language_segments = (LanguageSegment(0, 12, "move the object", origin="synthetic"),)
        configured = {"toy": {"adapter": "trajectory_test_toy",
                              "state_normalization": {"lower": [-40] * 2, "upper": [40] * 2}}}
        samples.observations["robot/state"] = samples.action_targets.copy()
        samples.observations["robot/state_valid"] = samples.action_valid.copy()
        for stride in (1, 2):
            for tail in ("drop", "pad"):
                samples.metadata.pop("all_bad_frames", None)
                rules = [TaskRule(name=name, horizon=3, anchor_stride=stride,
                                  tail="drop" if name.startswith("joint_l") else tail)
                         for name in sorted(SUPPORTED_TASKS)]
                with closing(TrajectoryTaskDataset([samples], configured, rules, ["top"])) as baseline:
                    unfiltered = [baseline.task_reference(index) for index in range(len(baseline))]
                self.assertEqual({rule.name for rule in rules}, {rules[ref.rule].name for ref in unfiltered})
                for bad in ((0,), (3, 5), (11,), (1, 4, 6, 11)):
                    with self.subTest(stride=stride, tail=tail, bad=bad):
                        samples.metadata["all_bad_frames"] = bad
                        with closing(TrajectoryTaskDataset([samples], configured, rules, ["top"])) as filtered:
                            actual = [filtered.task_reference(index) for index in range(len(filtered))]
                        expected = [ref for ref in unfiltered
                                    if not set(bad).intersection((ref.anchor, ref.target_step, *ref.action_steps))]
                        self.assertEqual(actual, expected)

    def test_cache_identity_rejects_missing_or_changed_frame_mask(self):
        class Episodes(list):
            lengths = (12,)

        episodes = Episodes([toy_episode(length=12)])
        rule = [TaskRule("action_policy", horizon=3)]
        sources = {"toy": {"adapter": "trajectory_test_toy"}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index.sqlite"
            with closing(TrajectoryTaskDataset(episodes, sources, rule, ["top"])) as dataset:
                write_index(path, dataset)
            episodes.bad_frames_sha256 = "mask-one"
            episodes[0].metadata["action_bad_frames"] = (4,)
            with self.assertRaisesRegex(ValueError, "episode identity"):
                read_index(path, episodes, rule)
            with closing(TrajectoryTaskDataset(episodes, sources, rule, ["top"])) as dataset:
                write_index(path, dataset)
                self.assertEqual(tuple(read_index(path, episodes, rule)["blocks"]), tuple(dataset.blocks))
            episodes.bad_frames_sha256 = "mask-two"
            with self.assertRaisesRegex(ValueError, "episode identity"):
                read_index(path, episodes, rule)
            with closing(sqlite3.connect(path)) as connection, connection:
                connection.execute("DELETE FROM metadata WHERE key='episode_identity_sha256'")
            with self.assertRaisesRegex(ValueError, "verify bad_frames"):
                read_index(path, episodes, rule)


def frame_pixels(value):
    return (np.arange(30 * 40 * 3, dtype=np.uint16).reshape(30, 40, 3) + value).astype(np.uint8)


class Video:
    def __init__(self, value):
        self.value = value

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def decode(self, stream):
        for index in range(3):
            yield SimpleNamespace(pts=index, to_image=lambda: Image.fromarray(frame_pixels(self.value)))


class PublicationTests(unittest.TestCase):
    def source(self, root, publication):
        return {"version": 1, "name": "robotwin2_clean_2500", "adapter": "hwm_lmdb",
                "primary_camera": "top", "catalog": str(root / "catalog.sqlite"), "camera_layout": T_MOSAIC,
                "publication_root": str(publication),
                "splits": {"train": {"patterns": [str(publication / "packs/train/*")]}},
                "options": {"family": "robotwin", "setting_type": "aloha_v2"}}

    def test_missing_receipt_fails_before_catalog_or_data_load(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.source(root, root / "data")
            with self.assertRaisesRegex(ValueError, "missing PUBLISHED.json"):
                scan_catalog(source, root / "scan")
            with self.assertRaisesRegex(ValueError, "missing PUBLISHED.json"):
                CatalogEpisodes(source)

    def test_lossless_three_views_publication_and_missing_camera_gate(self):
        fields, grippers = joint_fields(14, "robotwin")
        spec = {"fields": list(fields), "joint": [list(range(6)), list(range(7, 13))],
                "unit_gripper": [[index] for index in grippers],
                "bounds": {name: [-3, 3] for index, name in enumerate(fields) if index not in grippers},
                "step_thresholds": {"joint": [0.3, 1]}}
        policy = {"action": {**spec, "semantics": "lerobot_action_from_previous_observation"},
                  "state": {**spec, "semantics": "observed_joint_position"}}
        stream_values = {"cam_high": 50, "cam_left_wrist": 100, "cam_right_wrist": 150}

        def fake_open(path, length):
            return (Video(stream_values[path.parent.suffix[1:]]),
                    SimpleNamespace(start_time=0, time_base=Fraction(1, 50)), 1)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data/chunk-000"
            data.mkdir(parents=True)
            labels = [[0.1 + step / 20] * 14 for step in range(3)]
            table = pa.table({"action": labels, "observation.state": labels, "frame_index": list(range(3)),
                              "episode_index": [0] * 3, "timestamp": np.arange(3) / 50})
            parquet.write_table(table, data / "episode_000000.parquet")
            rows = [{"episode_index": 0, "source_episode_index": 0, "source_task": "pick",
                     "length": 3, "tasks": ["Pick the object."]}]
            with patch("scripts.data.trajectory.convert_robotwin_clean.open_video", side_effect=fake_open):
                convert_version(root, root / "conversion", rows, {"clean_000000": "train"}, policy,
                                camera_layout=T_MOSAIC, workers=1)
            converted, published = root / "conversion", root / "published"
            marker = converted / VERSION_MARKER
            original = marker.read_text()
            marker.write_text(json.dumps({**json.loads(original), "image_encoding": {"format": "jpeg"}}))
            is_relative_to = Path.is_relative_to
            with patch.object(Path, "is_relative_to", autospec=True,
                              side_effect=lambda path, base: is_relative_to(path, root if base == "/tmp" else base)):
                with self.assertRaisesRegex(ValueError, "original-resolution PNG"):
                    publish_version(converted, published, 1, require_full=False)
                self.assertFalse(published.exists())
                marker.write_text(original)
                receipt = publish_version(converted, published, 1, require_full=False)
            self.assertEqual(receipt["split_policy"], "physical_pack_split")
            source = self.source(root, published)
            report = scan_catalog(source, root / "work", 1)
            undeclared = {key: value for key, value in source.items() if key != "publication_root"}
            with self.assertRaisesRegex(ValueError, "versioned LMDB requires publication_root"):
                scan_catalog(undeclared, root / "undeclared_work", 1)
            with self.assertRaisesRegex(ValueError, "versioned LMDB requires publication_root"):
                CatalogEpisodes(undeclared)
            (root / "source.yaml").write_text(yaml.safe_dump(source))
            tasks = root / "tasks.yaml"
            tasks.write_text(yaml.safe_dump({"episode_config": "source.yaml"}))
            contract = validate_training_sources(tasks, "hwm_affine")["robotwin2_clean_2500"]
            self.assertEqual(contract["provenance"]["lmdb_version"], receipt["version"])
            self.assertEqual(contract["state_normalization"]["provenance"]["lmdb_version"], receipt["version"])
            self.assertNotEqual(contract["scale"], contract["state_normalization"]["scale"])
            self.assertEqual(report["lmdb_version"], receipt["version"])
            self.assertEqual(receipt["pts_sync"], {"frames": 3, "max_ms": 0, "p95_ms": 0})
            smoke = audit(root / "source.yaml", source_config=True)
            self.assertEqual(smoke["status"], "passed", smoke)
            checked = smoke["sources"]["robotwin2_clean_2500"]["episodes"][0]["views"]["joint"]
            self.assertEqual(checked["state_normalization"]["scale"], contract["state_normalization"]["scale"])
            loaded = CatalogEpisodes(source)
            try:
                np.testing.assert_allclose(loaded[0].action_targets[1:], labels[:2])
                self.assertEqual(loaded.config["state_normalization"]["provenance"]["lmdb_version"], receipt["version"])
                for camera, value in zip(MOSAIC_CAMERAS, stream_values.values()):
                    with loaded.read_image(0, 1, camera) as image:
                        self.assertEqual(image.size, (40, 30))
                        np.testing.assert_array_equal(np.asarray(image), frame_pixels(value))
                self.assertEqual(json.loads((published / "norm_stats.json").read_text())["action_stats"]["frame_count"], 2)
            finally:
                loaded.close()
            pack = published / "packs/train/pick"
            with lmdb.open(str(pack / "image")) as images:
                with images.begin(write=True) as transaction:
                    for camera in ("head_camera", "left_camera", "right_camera"):
                        payload = pickle.loads(transaction.get(f"clean_000000/{camera}/1".encode()))
                        self.assertTrue(payload.startswith(b"\x89PNG\r\n\x1a\n"))
                    self.assertTrue(transaction.delete(b"clean_000000/right_camera/1"))
            with self.assertRaisesRegex(ValueError, "right_wrist has 2 image frames"):
                audit_pack(pack, quality=ActionQuality(policy), split="train", max_pts_skew_ms=1)
            with self.assertRaisesRegex(ValueError, "right_wrist has 2 image frames"):
                scan_catalog(source, root / "fresh_scan", 1)


class LogicalPublicationTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        self.mounts = (root / "legacy", root / "other_media")
        self.enterContext(patch("juice.dataloader.trajectory.common.publication.MEDIA_MOUNTS",
                                (*self.mounts, root / "challenge/legacy")))
        self.make_publication(root)

    def make_publication(self, root, name="agilex", multiplier=1):
        self.published = root / "published"
        self.published.mkdir(parents=True)
        self.pack = root / "legacy" / "shared"
        encoded = BytesIO()
        Image.fromarray(frame_pixels(50)).save(encoded, format="JPEG")
        for component in ("index", "meta", "image"):
            directory = self.pack / component
            directory.mkdir(parents=True)
            with lmdb.open(str(directory)) as environment, environment.begin(write=True) as transaction:
                transaction.put(b"example", pickle.dumps(encoded.getvalue() if component == "image" else 1))
                for identity in ("fitted", "held"):
                    if component == "meta":
                        for key, value in {"camera_names": ["mid"], "instructions": "Pick the object."}.items():
                            transaction.put(f"{identity}/{key}".encode(), pickle.dumps(value))
                    elif component == "image":
                        for step in range(3):
                            transaction.put(f"{identity}/mid/{step}".encode(), transaction.get(b"example"))

        profile = get_source(name)
        self.catalog = self.published / "catalog.sqlite"
        self.source = profile.represent({
            "version": 1, "name": name, "adapter": "hwm_lmdb", "primary_camera": "top",
            "camera_layout": "single_top", "catalog": str(self.catalog),
            "splits": {"train": None, "val": None}, "publication_root": str(self.published),
            "split_policy": "logical_episode_split", "norm_stats": str(self.published / "norm_stats.json"),
            "options": {"family": "agilex", "setting_type": name},
            "normalization": profile.native_normalization(),
        }, action="joint", state="joint", calibration_provenance="cpu_test")
        with closing(sqlite3.connect(self.catalog)) as connection, connection:
            initialize(connection, self.source)
            connection.execute("INSERT INTO metadata VALUES ('report', ?)", (json.dumps({
                "status": "complete", "source": name, "primary_camera": "top", "pack_failures": 0,
                "lmdb_version": "fixture", "split_policy": "logical_episode_split",
            }),))
            connection.execute("INSERT INTO packs VALUES (?, 'train', '', 'scanned', 3, 3, NULL)", (str(self.pack),))
            header = json.dumps({"metadata": {"camera_mapping": {"top": "mid"}}})
            connection.executemany("INSERT INTO episodes VALUES (?, ?, ?, ?, ?, 'pick', 3, ?, 'ready')", [
                (1, str(self.pack), "train", "1", "fitted", header), (2, str(self.pack), "val", "2", "held", header),
            ])
        fields = list(joint_fields(14, "agilex")[0])
        spec = {"fields": fields, "joint": [list(range(6)), list(range(7, 13))],
                "encoder_gripper": [[6], [13]], "bounds": {field: [-1, 1] for field in fields},
                "step_thresholds": {"joint": [1, 2]}}
        quality = ActionQuality({
            "action": {**spec, "semantics": "hwm_joint_target:joint:" + target_joint_semantics(name)},
            "state": {**spec, "semantics": state_semantics(name)},
        })
        values = np.broadcast_to(np.array([[0.1], [0.2], [0.4]]) * multiplier, (3, 14))
        rows = [episode("fitted", values), episode("held", values, "holdout"),
                episode("bad", np.full_like(values, np.nan))]
        self.qa = {**quality.audit(rows), "version": "fixture", "holdout_uuids": ["held"],
                   "holdout_not_in_ready_catalog": []}
        self.stats = {**quality.fit(rows, self.qa, version="fixture"), "fit_episode_ids": ["fitted"]}
        contract = {"version": "fixture", "split_policy": "logical_episode_split",
                    "camera_layout": "single_top", "media_root": str(self.pack.parent),
                    "image_encoding": {"format": "jpeg", "resolution": "original", "storage": "per_camera_frame"}}
        self.receipt = {**contract, "status": "complete", "source_name": name, "camera_mapping": {"top": "mid"},
                        "packs": [{"path": str(self.pack)}],
                        "splits": {split: {"episodes": 1, "frames": 3} for split in ("train", "val")}}
        self.write(VERSION_MARKER, {**contract, "source": name, "schema": 1})
        self.write("PUBLISHED.json", self.receipt)
        self.write("qa_report.json", self.qa)
        self.write("norm_stats.json", self.stats)
        self.write("rejected_episodes.json", ["bad"])
        self.source_path = self.published / "source.yaml"
        self.source_path.write_text(yaml.safe_dump(self.source))
        self.tasks = root / "tasks.yaml"
        self.tasks.write_text(yaml.safe_dump({"episode_config": str(self.source_path)}))

    def write(self, name, data):
        (self.published / name).write_text(json.dumps(data))

    def publish_with_media_roots(self, *, component_targets=None, roots=None, **options):
        owned = self.published.parent / "owned"
        destination = owned / "agilex" / "fixture"
        with patch("scripts.data.trajectory.publish_filtered.BUCKET_ROOT", owned), \
                patch("scripts.data.trajectory.publish_filtered.MEDIA_MOUNTS", self.mounts):
            return publish_filtered(self.published, destination, None, "jpeg",
                                    media_roots=self.mounts if roots is None else roots,
                                    component_targets=component_targets, **options)

    def move_holdout_to_second_pack(self):
        other_pack = self.mounts[1] / "second"
        shutil.copytree(self.pack, other_pack)
        with closing(sqlite3.connect(self.catalog)) as connection, connection:
            connection.execute("INSERT INTO packs SELECT ?,split,fingerprint,status,records,declared,error FROM packs",
                               (str(other_pack),))
            connection.execute("UPDATE episodes SET pack=? WHERE uuid='held'", (str(other_pack),))
        return other_pack

    def test_versioned_media_roots_allow_packs_from_two_mounts(self):
        self.move_holdout_to_second_pack()
        with self.assertRaisesRegex(ValueError, "pack.*declared media roots"):
            self.publish_with_media_roots(roots=self.mounts[:1])
        receipt = self.publish_with_media_roots()
        self.assertEqual(receipt["media_roots_version"], 1)
        self.assertEqual(receipt["media_roots"], list(map(str, self.mounts)))
        self.assertNotIn("media_root", receipt)
        with closing(CatalogEpisodes(Path(receipt["destination"]) / "source.yaml", split="val")) as dataset:
            self.assertEqual(len(dataset), 1)

    def test_parallel_media_verification_matches_serial_and_logs_progress(self):
        self.move_holdout_to_second_pack()
        receipts = []
        for workers in (1, 2):
            with self.subTest(workers=workers), redirect_stdout(StringIO()) as output:
                receipts.append(self.publish_with_media_roots(workers=workers, dry_run=True))
                log = output.getvalue()
                self.assertRegex(log, r"\[1/2\].* episodes=1 frames=3 .* cum_frames=3")
                self.assertRegex(log, r"\[2/2\].* episodes=1 frames=3 .* cum_frames=6")
                self.assertIn("packs=2 episodes=2 frames=6", log)
        self.assertEqual(receipts[0], receipts[1])

    def test_parallel_media_verification_names_missing_key_and_rejects_publish(self):
        other_pack = self.move_holdout_to_second_pack()
        with lmdb.open(str(other_pack / "image")) as environment, environment.begin(write=True) as transaction:
            self.assertTrue(transaction.delete(b"held/mid/1"))
        errors = []
        for workers in (1, 2):
            with self.subTest(workers=workers), self.assertRaisesRegex(
                    ValueError, r"other_media/second.*held: top has 2 image frames; expected 3.*held/mid/1") as error:
                self.publish_with_media_roots(workers=workers)
            errors.append(str(error.exception))
            self.assertFalse((self.published.parent / "owned/agilex/fixture").exists())
        self.assertEqual(errors[0], errors[1])

    def test_media_verification_stops_scheduling_and_releases_inflight_worker_on_failure(self):
        started = Barrier(2, timeout=5)
        visited = []
        released = []

        def verify(config, pack, episodes, cameras, image_format, stop):
            visited.append(pack)
            started.wait()
            if pack == "bad":
                raise ValueError("bad: missing front/1")
            released.append(stop.wait(5))

        with patch("juice.dataloader.trajectory.common.publication._validate_media_pack", side_effect=verify):
            with self.assertRaisesRegex(ValueError, "bad: missing front/1"):
                validate_media_packs(self.source, ("bad", "inflight", "not_submitted"), (), ("top",), "jpeg", workers=2)
        self.assertCountEqual(visited, ["bad", "inflight"])
        self.assertEqual(released, [True])

    def test_publish_and_reload_with_apsw_dict_rows(self):
        @contextmanager
        def read_dict_rows(path, *, named_rows=False):
            with closing(sqlite3.connect(path)) as connection:
                if named_rows:
                    connection.row_factory = lambda cursor, values: dict(zip(
                        (column[0] for column in cursor.description), values))
                yield connection

        with patch("juice.dataloader.trajectory.catalog.read_index_connection", read_dict_rows):
            receipt = self.publish_with_media_roots()
            root = Path(receipt["destination"])
            for split, expected in (("train", "fitted"), ("val", "held")):
                with closing(CatalogEpisodes(root / "source.yaml", split)) as dataset:
                    self.assertEqual([(pack, uuid) for _, pack, _, uuid, _ in dataset.index_rows()],
                                     [(str(self.pack), expected)])
            with closing(sqlite3.connect(root / "catalog.sqlite")) as edited, edited:
                edited.execute("UPDATE packs SET path=?", (str(self.pack.with_name("undeclared")),))
            with self.assertRaisesRegex(ValueError, "logical catalog packs do not match"):
                CatalogEpisodes(root / "source.yaml")

    def test_cross_root_component_requires_exact_pinned_targets(self):
        target = self.mounts[1] / "remote_image"
        target.parent.mkdir()
        (self.pack / "image").rename(target)
        (self.pack / "image").symlink_to(target, target_is_directory=True)
        components = {str(self.pack): {"image": {"directory": str(target), "data_mdb": str(target / "data.mdb")}}}
        with self.assertRaisesRegex(ValueError, "undeclared or changed component"):
            self.publish_with_media_roots()
        with self.assertRaisesRegex(ValueError, "outside declared media roots"):
            self.publish_with_media_roots(component_targets=components, roots=self.mounts[:1])
        receipt = self.publish_with_media_roots(component_targets=components)
        self.assertEqual(receipt["packs"][0]["component_targets"], components[str(self.pack)])
        alternate = shutil.copytree(target, target.parent / "alternate_image")
        (self.pack / "image").unlink()
        (self.pack / "image").symlink_to(alternate, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "undeclared or changed component"):
            CatalogEpisodes(Path(receipt["destination"]) / "source.yaml")

    def test_media_roots_reject_unapproved_ancestor_and_symlink_escape(self):
        with self.assertRaisesRegex(ValueError, "approved Bucket"):
            self.publish_with_media_roots(roots=(Path("/horizon-bucket"),))
        with self.assertRaisesRegex(ValueError, "approved Bucket"):
            self.publish_with_media_roots(roots=(self.pack.parent.parent,))
        self.mounts[1].symlink_to(self.pack.parent.parent, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "approved Bucket"):
            self.publish_with_media_roots()
        self.mounts[1].unlink()
        self.mounts[1].mkdir()
        outside = self.pack.parent.parent / "unapproved"
        shutil.move(self.pack / "meta", outside)
        (self.pack / "meta").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "outside declared media roots"):
            self.publish_with_media_roots()

    def test_versioned_media_roots_reject_empty_lmdb(self):
        self.mounts[1].mkdir()
        with lmdb.open(str(self.pack / "meta")) as environment, environment.begin(write=True) as transaction:
            transaction.drop(environment.open_db())
        with self.assertRaisesRegex(ValueError, "empty LMDB database"):
            self.publish_with_media_roots()

    def test_versioned_media_roots_validate_data_file_and_version(self):
        self.mounts[1].mkdir()
        original = self.pack / "meta/data.mdb"
        redirected = self.mounts[1] / "redirected.mdb"
        original.rename(redirected)
        original.symlink_to(redirected)
        with self.assertRaisesRegex(ValueError, "undeclared or changed component"):
            self.publish_with_media_roots()
        targets = {str(self.pack): {"meta": {"directory": str(original.parent), "data_mdb": str(redirected)}}}
        destination = Path(self.publish_with_media_roots(component_targets=targets)["destination"])
        for name in (RECEIPT, VERSION_MARKER):
            marker = destination / name
            marker.write_text(json.dumps({**json.loads(marker.read_text()), "media_roots_version": 2}))
        with self.assertRaisesRegex(ValueError, "unsupported .*media_roots contract"):
            CatalogEpisodes(destination / "source.yaml")

    def test_per_episode_camera_ids_are_validated_and_bound_to_the_catalog(self):
        destination = self.published.parent / "owned/agilex/fixture"
        media = self.pack.parent
        header = json.dumps({"metadata": {"camera_mapping": {"top": "front"}}})
        with closing(sqlite3.connect(self.catalog)) as connection, connection:
            connection.execute("UPDATE episodes SET header=? WHERE uuid='held'", (header,))
        with patch("scripts.data.trajectory.publish_filtered.BUCKET_ROOT", destination.parent.parent), \
                patch("scripts.data.trajectory.publish_filtered.MEDIA_MOUNTS", (media,)):
            with self.assertRaisesRegex(ValueError, "held:.*camera mapping"):
                publish_filtered(self.published, destination, media, "jpeg")
            with lmdb.open(str(self.pack / "meta")) as environment, environment.begin(write=True) as transaction:
                transaction.put(b"held/camera_names", pickle.dumps(["front"]))
            with lmdb.open(str(self.pack / "image")) as environment, environment.begin(write=True) as transaction:
                for step in (0, 2):
                    transaction.put(f"held/front/{step}".encode(), transaction.get(b"example"))
            with self.assertRaisesRegex(ValueError, "held: top has 2 image frames; expected 3"):
                publish_filtered(self.published, destination, media, "jpeg")
            self.assertFalse(destination.exists())
            with lmdb.open(str(self.pack / "image")) as environment, environment.begin(write=True) as transaction:
                transaction.put(b"held/front/1", transaction.get(b"example"))
            receipt = publish_filtered(self.published, destination, media, "jpeg")
        self.assertEqual(receipt["camera_ids_by_view"], {"top": ["front", "mid"]})
        for split in ("train", "val"):
            with closing(CatalogEpisodes(destination / "source.yaml", split=split)) as dataset:
                with dataset.read_image(0, 1, "top") as image:
                    self.assertEqual(image.mode, "RGB")
        for name in (VERSION_MARKER, "PUBLISHED.json"):
            path = destination / name
            payload = json.loads(path.read_text())
            payload["camera_ids_by_view"]["top"] = ["mid"]
            path.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, "camera inventory differs from the catalog"):
            CatalogEpisodes(destination / "source.yaml")

    def test_masked_eef8_fit_publish_load_and_contract_guards(self):
        media = self.pack.parent
        root = media.parent
        owned = root / "owned"
        destination = owned / "agilex" / "fixture"
        urdf = root / "fixture.urdf"
        urdf.write_text(synthetic_urdf())
        pinned = source_contract("agilex")
        pinned["kinematics"].update(urdf_path=str(urdf), urdf_sha256=hashlib.sha256(urdf.read_bytes()).hexdigest())
        state = np.broadcast_to(np.linspace(0.02, 0.12, 6, dtype=np.float32)[:, None], (6, 14)).copy()
        action = state.copy()
        action[:, [6, 13]] *= 2
        action[[1, 5], 6] = 2
        holdout = state + np.float32(0.45)
        with closing(sqlite3.connect(self.catalog)) as connection, connection:
            connection.execute("UPDATE episodes SET length=6")
        for identity, observed, master in (("fitted", state, action), ("held", holdout, holdout)):
            with lmdb.open(str(self.pack / "meta")) as environment, environment.begin(write=True) as transaction:
                for key, value in {
                    "meta_data": {"num_steps": 6}, "camera_names": ["mid"], "instructions": "Pick the object.",
                    "num_steps_per_shard": None, "observation/robot_state/joint_positions": observed,
                    "observation/robot_state/master_joint_positions": master,
                }.items():
                    transaction.put(f"{identity}/{key}".encode(), pickle.dumps(value))
            with lmdb.open(str(self.pack / "image")) as environment, environment.begin(write=True) as transaction:
                for step in range(6):
                    transaction.put(f"{identity}/mid/{step}".encode(), transaction.get(b"example"))
        quality = ActionQuality(self.qa["policy"])
        rows = [episode("fitted", action, state=state), episode("held", holdout, "holdout"),
                episode("bad", np.full_like(state, np.nan))]
        qa = {**quality.audit(rows, source="agilex", version="fixture", max_bad_fraction=0.5,
                              minimum_clean_steps=3), "holdout_uuids": ["held"], "holdout_not_in_ready_catalog": []}
        self.assertEqual(qa["bad_frames"]["episodes"], {"fitted": {"action_bad_frames": [1, 5]}})
        self.write("qa_report.json", qa)
        self.write("norm_stats.json", quality.fit(rows, qa, version="fixture"))

        with patch("juice.dataloader.trajectory.common.conversion._source_contract", return_value=pinned), \
                patch("scripts.data.trajectory.publish_filtered.BUCKET_ROOT", owned), \
                patch("scripts.data.trajectory.publish_filtered.MEDIA_MOUNTS", (media,)):
            receipt = publish_filtered(self.published, destination, media, "jpeg", representation="eef8")
            self.assertEqual(receipt["clean_train_frames"], 4)
            self.assertEqual(receipt["holdout_uuids"], ["held"])
            self.assertEqual(receipt["eef8_contract"]["urdf_sha256"], pinned["kinematics"]["urdf_sha256"])
            self.assertNotIn("bad_frames_sha256", receipt)
            for name in (VERSION_MARKER, "PUBLISHED.json"):
                path = destination / name
                metadata = json.loads(path.read_text())
                self.assertNotIn("bad_frames_sha256", metadata)
                path.write_text(json.dumps({**metadata, "bad_frames_sha256": f"legacy-{name}"}))
            published_path = destination / "source.yaml"
            self.tasks.write_text(yaml.safe_dump({"episode_config": str(published_path)}))
            loaded = validate_training_sources(self.tasks)["agilex"]
            self.assertEqual(loaded["representations"]["action"], "eef8")
            with self.assertRaisesRegex(ValueError, "automatic holdout overlaps"):
                validate_training_sources(self.tasks, automatic_holdout=True)
            self.tasks.write_text(yaml.safe_dump({"version": 1, "episode_config": str(published_path),
                                                 "cameras": ["top"], "tasks": [
                                                     {"name": "action_policy", "horizon": 2}]}))
            cfg = TrainConfig(run_name="published-val", trajectory_config=str(self.tasks),
                              mixed_training=True, trajectory_only_training=True, validation_every=1000,
                              mixed_domain_cycle=["trajectory"], tensorboard=True,
                              validation_trajectory_episodes=1, action_dim=16, state_dim=16, action_horizon=2,
                              action_mode="padded", action_normalization="hwm_affine", num_workers=0)
            stream = TrajectoryStream(cfg, 0, 1, 0)
            self.addCleanup(stream.dataset.close)
            self.addCleanup(stream.validation.close)
            self.assertEqual(stream.dataset.episodes.split, "train")
            self.assertEqual(stream.dataset.episodes.descriptor(0)[0].uuid, "fitted")
            self.assertEqual(stream.validation.dataset.episodes.split, "val")
            self.assertEqual(stream.validation.identities[0]["episode_id"], "held")
            self.assertEqual(stream.validation[0]["source"], "agilex")
            stats = json.loads((destination / "norm_stats.json").read_text())
            clean = [0, 2, 3, 4]
            for kind, values in (("action", action), ("state", state)):
                fitted = stats[f"{kind}_stats"]
                self.assertEqual(fitted["frame_count"], 4)
                np.testing.assert_allclose(fitted["p99"][7::8], np.percentile(values[clean][:, [6, 13]], 99, axis=0))
                self.assertEqual(fitted["normalization"]["scale"][3:7], [1] * 4)
                self.assertEqual(fitted["normalization"]["shift"][3:7], [0] * 4)
            with closing(CatalogEpisodes(published_path)) as data:
                self.assertEqual(data.bad_frames_sha256, stats["bad_frames_sha256"])
                self.assertEqual(data[0].metadata["action_bad_frames"], (1, 5))
                self.assertFalse(data[0].action_valid[[1, 5]].any())
                self.assertTrue(data[0].observations["robot/state_valid"][[1, 5]].all())
            smoke = audit(published_path, source_config=True)
            self.assertEqual(smoke["status"], "passed", smoke)
            self.assertEqual(smoke["sources"]["agilex"]["episodes"][0]["views"]["eef8"]["skipped_tasks"], [])
            configured = yaml.safe_load(published_path.read_text())
            with_xyz = {**configured["representations"], "xyz_stats": {"minimum": [], "maximum": []}}
            published_path.write_text(yaml.safe_dump({**configured, "representations": with_xyz}))
            with self.assertRaisesRegex(ValueError, "xyz_stats.*norm_stats"):
                validate_training_sources(self.tasks)
            published_path.write_text(yaml.safe_dump(configured))
            inventory = root / "inventory.json"
            inventory.write_text(json.dumps({"sources": {"agilex": {"dataset_type": "agilex"}}}))
            collection = root / "collection.yaml"
            self.tasks.write_text(yaml.safe_dump({"episode_config": str(collection)}))
            collection_config = {"version": 1, "kind": "collection", "inventory": str(inventory),
                                 "source_bundles": {"agilex": str(published_path)}}
            for overlay in ({"representations": with_xyz},
                            {"overrides": {"agilex": {"representations": with_xyz}}}):
                collection.write_text(yaml.safe_dump({**collection_config, **overlay}))
                with self.assertRaisesRegex(ValueError, "xyz_stats.*norm_stats"):
                    validate_training_sources(self.tasks)
            self.tasks.write_text(yaml.safe_dump({"episode_config": str(published_path)}))
            with self.assertRaisesRegex(ValueError, "representation, FK or TCP"):
                CatalogEpisodes({**configured, "representations": {**configured["representations"], "action": "joint",
                                                                  "state": "joint"}})
            original_urdf = urdf.read_text()
            urdf.write_text(original_urdf + "\n")
            with self.assertRaisesRegex(ValueError, "URDF content"):
                validate_training_sources(self.tasks)
            urdf.write_text(original_urdf)
            bad_fields = {**stats["action_stats"]["normalization"], "fields": [f"joint{index}" for index in range(16)]}
            wrong_stats = {**stats, "action_stats": {**stats["action_stats"], "normalization": bad_fields}}
            (destination / "norm_stats.json").write_text(json.dumps(wrong_stats))
            with self.assertRaisesRegex(ValueError, "published EEF8 normalization fields"):
                validate_training_sources(self.tasks)
            (destination / "norm_stats.json").write_text(json.dumps(stats))
            wrong_mask = {**qa["bad_frames"], "episodes": {"fitted": {"state_bad_frames": [1, 5]}}}
            (destination / "bad_frames.json").write_text(json.dumps(wrong_mask))
            with self.assertRaisesRegex(ValueError, "bad_frames identity"):
                CatalogEpisodes(published_path)
            (destination / "qa_report.json").write_text(json.dumps({**qa, "bad_frames": wrong_mask}))
            with self.assertRaisesRegex(ValueError, "bad_frames disagree with the normalization fit"):
                CatalogEpisodes(published_path)

    def test_native_jpeg_shared_pack_and_published_joint_norm(self):
        for split, expected in (("train", "fitted"), ("val", "held")):
            with closing(CatalogEpisodes(self.source, split)) as dataset:
                self.assertEqual([(pack, uuid) for _, pack, _, uuid, _ in dataset.index_rows()],
                                 [(str(self.pack), expected)])
        loaded = validate_training_sources(self.tasks, "hwm_affine")["agilex"]
        self.assertNotEqual(loaded["scale"], self.source["normalization"]["scale"])
        self.assertEqual(loaded["scale"], self.stats["action_stats"]["normalization"]["scale"])
        self.assertEqual(loaded["state_normalization"], self.stats["state_stats"]["normalization"])

    def test_rejects_split_overlap_bad_episode_and_fit_id_drift(self):
        with closing(sqlite3.connect(self.catalog)) as connection:
            for identity, reason in (("fitted", "duplicate episode UUID"), ("bad", "rejected episode"),
                                     ("other", "holdout identities")):
                with self.subTest(identity=identity):
                    with connection:
                        connection.execute("UPDATE episodes SET uuid=? WHERE split='val'", (identity,))
                    with self.assertRaisesRegex(ValueError, reason):
                        validate_training_sources(self.tasks)
            with connection:
                connection.execute("UPDATE episodes SET uuid='held' WHERE split='val'")
                connection.execute("UPDATE episodes SET uuid='new_train' WHERE split='train'")
            with self.assertRaisesRegex(ValueError, "fit identities"):
                CatalogEpisodes(self.source)

    def test_rejects_unreadable_pack_missing_opt_in_and_bad_scale(self):
        image_store = self.pack / "image/data.mdb"
        image_store.unlink()
        with self.assertRaisesRegex(ValueError, "unreadable media"):
            validate_training_sources(self.tasks)
        with self.assertRaisesRegex(ValueError, "norm_stats"):
            CatalogEpisodes({key: value for key, value in self.source.items() if key != "norm_stats"})
        self.stats["state_stats"]["normalization"]["scale"][0] = 0
        self.write("norm_stats.json", self.stats)
        with self.assertRaisesRegex(ValueError, "nonzero scale"):
            validate_training_sources(self.tasks)

    def test_collection_keeps_each_published_normalization_and_rejects_mismatch(self):
        root = self.published.parent
        agilex = self.source_path
        self.make_publication(root / "challenge", "challenge", multiplier=2)
        inventory = root / "inventory.json"
        inventory.write_text(json.dumps({"sources": {name: {"dataset_type": "agilex"}
                                                         for name in ("agilex", "challenge")}}))
        collection = root / "collection.yaml"
        config = {"version": 1, "kind": "collection", "inventory": str(inventory),
                  "source_bundles": {"agilex": str(agilex), "challenge": str(self.source_path)}}
        collection.write_text(yaml.safe_dump(config))
        self.tasks.write_text(yaml.safe_dump({"episode_config": str(collection)}))
        contracts = validate_training_sources(self.tasks, "hwm_affine")
        self.assertNotEqual(contracts["agilex"]["scale"], contracts["challenge"]["scale"])
        self.assertNotEqual(contracts["agilex"]["state_normalization"]["scale"],
                            contracts["challenge"]["state_normalization"]["scale"])
        collection.write_text(yaml.safe_dump({**config, "representations": {
            "action": "eef8", "state": "eef8", "calibration_provenance": "test"}}))
        with self.assertRaisesRegex(ValueError, "representation"):
            validate_training_sources(self.tasks)
        collection.write_text(yaml.safe_dump(config))
        invalid = self.stats["action_stats"]["normalization"]
        invalid["semantics"] = "hwm_joint_target:joint:wrong_timing"
        self.write("norm_stats.json", self.stats)
        with self.assertRaisesRegex(ValueError, "pinned source policy"):
            validate_training_sources(self.tasks)

    def test_publisher_dry_run_and_receipt_without_bucket_rename(self):
        owned = self.published.parent / "owned"
        destination = owned / "agilex" / "fixture"
        media = self.pack.parent
        image_store = self.pack / "image/data.mdb"
        before = image_store.read_bytes()
        with patch("scripts.data.trajectory.publish_filtered.BUCKET_ROOT", owned), \
                patch("scripts.data.trajectory.publish_filtered.MEDIA_MOUNTS", (media,)):
            with self.assertRaisesRegex(ValueError, "does not match declared png"):
                publish_filtered(self.published, destination, media, "png", dry_run=True)
            report = publish_filtered(self.published, destination, media, "jpeg", dry_run=True)
            self.assertEqual(report["status"], "validated_not_published")
            self.assertFalse(destination.exists())
            def no_bucket_mutation(original):
                def guarded(path, *args, **kwargs):
                    if Path(path).is_relative_to(owned) or any(
                            isinstance(value, Path) and value.is_relative_to(owned) for value in args):
                        raise OSError("Bucket does not support rename or unlink")
                    return original(path, *args, **kwargs)
                return guarded

            with patch("os.replace", side_effect=no_bucket_mutation(os.replace)), \
                    patch.object(Path, "unlink", autospec=True, side_effect=no_bucket_mutation(Path.unlink)):
                receipt = publish_filtered(self.published, destination, media, "jpeg")
            self.assertEqual(receipt["status"], "complete")
            self.assertEqual(set(destination.iterdir()), {destination / item["file"] for item in receipt["files"]}
                             | {destination / "PUBLISHED.json"})
            with self.assertRaisesRegex(ValueError, "new owned"):
                publish_filtered(self.published, destination, media, "jpeg")
        self.assertEqual(image_store.read_bytes(), before)
        with closing(CatalogEpisodes(destination / "source.yaml")) as dataset:
            self.assertEqual(len(dataset), 1)
