"""Offline tests for trajectory QA, publication and independent camera storage.

Last modified: 2026-11-24
"""

from contextlib import closing
from fractions import Fraction
from io import BytesIO
import json
import os
from pathlib import Path
import pickle
import sqlite3
import tempfile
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
from juice.dataloader.trajectory.common.hwm import joint_fields
from juice.dataloader.trajectory.common.normalization import denormalize_action, normalize_action
from juice.dataloader.trajectory.common.publication import VERSION_MARKER
from juice.dataloader.trajectory.common.representation import state_semantics, target_joint_semantics
from juice.dataloader.trajectory.loader import validate_training_sources
from juice.dataloader.trajectory.sources import get_source
from juice.utils.mosaic import MOSAIC_CAMERAS, T_MOSAIC
from scripts.data.trajectory.action_quality import ActionQuality, EpisodeValues
from scripts.data.trajectory.check_sources import audit
from scripts.data.trajectory.convert_robotwin_clean import convert_version
from scripts.data.trajectory.publish_filtered import publish as publish_filtered
from scripts.data.trajectory.publish_robotwin_clean import audit_pack, publish_version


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
        self.make_publication(Path(scratch.name))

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
