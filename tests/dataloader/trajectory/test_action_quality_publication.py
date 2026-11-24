"""Offline tests for trajectory QA, publication and independent camera storage.

Last modified: 2026-11-24
"""

from fractions import Fraction
import json
from pathlib import Path
import pickle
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

from juice.dataloader.trajectory.catalog import CatalogEpisodes, scan_catalog
from juice.dataloader.trajectory.common.hwm import joint_fields
from juice.dataloader.trajectory.common.normalization import denormalize_action, normalize_action
from juice.dataloader.trajectory.common.publication import VERSION_MARKER
from juice.dataloader.trajectory.loader import validate_training_sources
from juice.utils.mosaic import MOSAIC_CAMERAS, T_MOSAIC
from scripts.data.trajectory.action_quality import ActionQuality, EpisodeValues
from scripts.data.trajectory.check_sources import audit
from scripts.data.trajectory.convert_robotwin_clean import convert_version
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
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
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

        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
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
