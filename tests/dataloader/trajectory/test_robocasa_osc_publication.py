"""Offline tests for the explicit RoboCasa OSC publication contract.

Last modified: 2026-11-28
"""

from contextlib import closing, contextmanager, nullcontext
from io import BytesIO
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch
import yaml

from juice.dataloader.trajectory.catalog import CatalogEpisodes, initialize
from juice.dataloader.trajectory.common.conversion import convert_control, project_robocasa_osc
from juice.dataloader.trajectory.common.publication import QA_REPORT, SPLIT_MANIFEST, eef8_publication_contract
from juice.dataloader.trajectory.common.representation import osc_eef8_normalization
from juice.dataloader.trajectory.loader import validate_training_sources
from juice.dataloader.vla import prepare_record
from juice.model.representations import IMAGE_SPACES
from scripts.data.trajectory import check_sources, prepare_filtered, publish_filtered
from scripts.data.trajectory.action_quality import EpisodeValues, robocasa_osc_findings
from tests.dataloader.trajectory.test_prepare_filtered import LENGTH, write_store


SOURCE = "robocasa_pretrain"
CAMERA = "robot0_agentview_left"


def qwxyz(rotation):
    return rotation.as_quat()[..., [3, 0, 1, 2]]


def observations(position=0.1):
    length = LENGTH
    pose = np.column_stack((np.linspace(position, position + 0.06, length), np.zeros((length, 2)),
                            np.tile(qwxyz(Rotation.from_rotvec([0.6, 0, 0])), (length, 1))))
    return {
        "action/osc_action": np.tile([0.2, 0, 0, 0, 0.6, 0], (length, 1)),
        "action/gripper": np.tile([-1.0], (length, 1)),
        "action/base_motion": np.zeros((length, 4)),
        "action/control_mode": np.full((length, 1), -1),
        "observation/ee_state": pose,
        "observation/gripper_state": np.tile([0.02, -0.02], (length, 1)),
        "observation/base_position": np.tile([3., 1., 0.], (length, 1)),
        "observation/base_rotation": np.tile(qwxyz(Rotation.from_rotvec([0, 0, 0.7])), (length, 1)),
    }


def project(values):
    return project_robocasa_osc(SimpleNamespace(ref=SimpleNamespace(source=SOURCE, length=LENGTH),
                                                observations=values))


@contextmanager
def dict_reader(path, *, named_rows=False):
    with closing(sqlite3.connect(path)) as connection:
        if named_rows:
            connection.row_factory = lambda cursor, values: dict(zip(
                (column[0] for column in cursor.description), values))
        yield connection


class RoboCasaOSCContractTests(unittest.TestCase):
    def test_left_multiply_in_episode_initial_axes_and_keep_independent_state(self):
        raw = observations()
        initial = Rotation.from_rotvec([0, 0, 0.7])
        relative = Rotation.from_rotvec([0, 0, 0.02])
        displacement = np.array([0.002, 0.001, 0])
        raw["observation/base_position"][1:] += initial.apply(displacement)
        raw["observation/base_rotation"][1:] = qwxyz(initial * relative)
        raw["action/osc_action"][-1] = np.nan
        (targets, action_valid), (states, state_valid) = project(raw)
        observed = Rotation.from_rotvec([0.6, 0, 0])
        delta = Rotation.from_rotvec([0, 0.3, 0])
        np.testing.assert_allclose(targets[2, 3:7], qwxyz(relative * delta * observed), atol=1e-7)
        self.assertGreater(np.linalg.norm(targets[2, 3:7] - qwxyz(relative * observed * delta)), 0.08)
        legacy = convert_control(SOURCE, np.column_stack((np.nan_to_num(raw["action/osc_action"]), raw["action/gripper"])),
                                 raw["observation/ee_state"], controller_contract="verified_stationary_osc_local_005_05")
        np.testing.assert_allclose(legacy.representation("eef8")[0][0, 3:7], qwxyz(observed * delta), atol=1e-7)
        xyz = raw["observation/ee_state"][1, :3]
        np.testing.assert_allclose(targets[2, :3], relative.apply(xyz + [0.01, 0, 0]) + displacement, atol=1e-7)
        np.testing.assert_allclose(states[1, :3], relative.apply(xyz) + displacement, atol=1e-7)
        self.assertFalse(action_valid[0].any())
        self.assertTrue(action_valid[1:].all() and state_valid.all())
        self.assertEqual((targets[2, 7], states[1, 7]), (1, 0.5))

    def test_measured_base_drift_mode_and_gripper_findings(self):
        raw = observations()
        raw["observation/base_position"][5, 0] += 0.006
        raw["observation/base_rotation"][8] = qwxyz(Rotation.from_rotvec([0, 0, 0.71]))
        raw["action/base_motion"][2, 0] = 0.1
        raw["action/control_mode"][3, 0] = 0
        issues = {issue["code"]: issue for issue in robocasa_osc_findings(raw, LENGTH)}
        self.assertEqual(set(issues), {"robocasa_base_motion", "robocasa_control_mode", "robocasa_base_drift"})
        self.assertEqual(issues["robocasa_base_drift"]["exceeded"], ["translation", "rotation"])
        self.assertAlmostEqual(issues["robocasa_base_drift"]["displacement_m"], 0.006)
        raw["observation/gripper_state"][10:13, 0] = [0.08032, 0.0808, 0.0824]
        raw["observation/gripper_state"][10:13, 1] = 0
        (targets, mask), (states, _) = project(raw)
        np.testing.assert_allclose(states[10:13, -1], [1.004, 1.01, 1.03])
        quality = prepare_filtered.native_quality(prepare_filtered.source_config(SOURCE))
        episode = EpisodeValues("sample", "train", LENGTH, np.where(mask, targets, np.nan), states, True)
        self.assertEqual([(issue["code"], issue["level"], issue["frames"]) for issue in quality.inspect(episode)
                          if issue["array"] == "state"],
                         [("gripper_minor_overshoot", "warn", [10]), ("gripper_overshoot_review", "warn", [11]),
                          ("physical_bound", "fail", [12])])

    def test_stage_publish_and_check_with_sqlite_and_apsw_style_named_rows(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            catalog, target = root / "catalog.sqlite", root / "target.sqlite"
            media, staging, owned = root / "media", root / "stage", root / "owned"
            destination = owned / SOURCE / "fixture"
            fitted = self.make_catalog(catalog, media)
            with closing(sqlite3.connect(target)) as database, database:
                self.initialize(database, "robocasa_target")
                for index in range(40):
                    self.insert(database, media, str(index), str(index), f"EvalTask{index}", "train")
            holdout = root / "holdout.json"
            holdout.write_text('["validation"]')
            with patch("juice.dataloader.trajectory.common.publication.MEDIA_MOUNTS", (media,)), \
                    patch.object(publish_filtered, "MEDIA_MOUNTS", (media,)), \
                    patch.object(publish_filtered, "BUCKET_ROOT", owned):
                prepared = prepare_filtered.prepare(
                    SOURCE, catalog, staging, "fixture", media_roots=(media,), workers=2, target_frames=LENGTH,
                    holdout_files=(holdout,), target_catalog=target)
                self.assertGreater(prepared["shards"], 1)
                self.assertEqual(prepared["clean_train_frames"], 2 * LENGTH - 2)
                self.assertEqual(prepared["rejected_episodes"], 1)
                receipt = publish_filtered.publish(staging, destination, None, "jpeg", media_roots=(media,))
                self.assertEqual(set(receipt["splits"]), {"train", "val"})
                manifest = json.loads((destination / SPLIT_MANIFEST).read_text())
                qa = json.loads((destination / QA_REPORT).read_text())
                self.assertEqual(manifest["excluded_target_episodes"], {"leak": "evaltask0"})
                self.assertEqual(qa["robocasa_drift_breakdown"], {"translation": 1})
                norms = json.loads((destination / "norm_stats.json").read_text())
                for kind, samples in fitted.items():
                    stats = norms[f"{kind}_stats"]
                    expected = np.percentile(np.concatenate(samples), [1, 99], axis=0)
                    np.testing.assert_array_equal([stats["p01"], stats["p99"]], expected)
                    norm = stats["normalization"]
                    self.assertEqual((norm["scale"][3:], norm["shift"][3:]), ([1] * 4 + [0.5], [0] * 4 + [0.5]))
                source_path = destination / "source.yaml"
                tasks_path = root / "tasks.yaml"
                tasks_path.write_text(json.dumps({"episode_config": str(source_path)}))
                for reader in (None, dict_reader):
                    with nullcontext() if reader is None else patch(
                            "juice.dataloader.trajectory.catalog.read_index_connection", reader):
                        with closing(CatalogEpisodes(source_path)) as data:
                            self.assertEqual({row[3] for row in data.index_rows()}, {"train-a", "train-b"})
                        report = check_sources.audit(source_path, samples=1, image_size=32, source_config=True)
                        self.assertEqual(report["status"], "passed", report)
                        loaded = validate_training_sources(tasks_path, "hwm_affine",
                                                           action_padding_mask_mode="eef8_slot_mask", state_dim=16)
                        self.assertEqual(loaded[SOURCE]["semantics"], norms["action_stats"]["normalization"]["semantics"])
                        self.assertEqual(loaded[SOURCE]["state_normalization"], norms["state_stats"]["normalization"])
                receipt_path = destination / "PUBLISHED.json"
                receipt_path.unlink()
                with self.assertRaisesRegex(ValueError, "missing PUBLISHED.json"):
                    validate_training_sources(tasks_path)
                receipt_path.write_text(json.dumps(receipt))
                config = yaml.safe_load(source_path.read_text())
                config["representations"]["osc"]["rotation_delta"] = "right_multiply"
                forged_path = root / "forged.yaml"
                forged_path.write_text(json.dumps(config))
                tasks_path.write_text(json.dumps({"episode_config": str(forged_path)}))
                with self.assertRaisesRegex(ValueError, "pinned source, controller and frame"):
                    validate_training_sources(tasks_path)
                with closing(sqlite3.connect(destination / "catalog.sqlite")) as database, database:
                    database.execute("UPDATE episodes SET task='eval_task_0' WHERE uuid='train-a'")
                with self.assertRaisesRegex(ValueError, "target task escaped"):
                    CatalogEpisodes(source_path)
                (destination / SPLIT_MANIFEST).write_text(json.dumps({**manifest, "target_task_keys": []}))
                with self.assertRaisesRegex(ValueError, "mismatched RoboCasa split manifest"):
                    CatalogEpisodes(source_path)
            source = prepare_filtered.source_config(SOURCE)
            with self.assertRaisesRegex(ValueError, "pinned source"):
                eef8_publication_contract({**source, "name": "agibot"})

    def test_training_rejects_unpublished_osc_overlay(self):
        normalization = {**osc_eef8_normalization(SOURCE), "provenance": {"method": "test_only"}}
        source = {**prepare_filtered.source_config(SOURCE), "normalization": normalization}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "tasks.yaml"
            path.write_text(json.dumps({"sources": [source]}))
            with self.assertRaisesRegex(ValueError, "OSC training requires a verified logical EEF8 publication"):
                validate_training_sources(path)

    def test_slot_mask_accepts_osc_only_from_robocasa_trajectory(self):
        cfg = SimpleNamespace(action_mode="padded", action_normalization="hwm_affine",
                              action_padding_mask_mode="eef8_slot_mask", action_dim=16,
                              action_horizon=2, image_space="siglip2", text_canvas=8)
        normalization = {**osc_eef8_normalization(SOURCE), "provenance": {"method": "test_only"}}
        record = {"current_vision": torch.zeros(256, IMAGE_SPACES[cfg.image_space].latent_dim),
                  "instruction": torch.zeros(8, 512), "instruction_mask": torch.ones(8, dtype=torch.bool),
                  "action": torch.ones(2, 8), "action_normalization": normalization, "source": SOURCE}
        for source in (SOURCE, "robocasa_pretrain_mg"):
            batch = prepare_record(record, cfg, _trajectory_source=source)
            self.assertTrue(batch["action_dim_mask"][:, :8].all())
            self.assertFalse(batch["action_dim_mask"][:, 8:].any())
        for source in (None, "robocasa_target", "agilex"):
            with self.assertRaisesRegex(ValueError, "eef8_slot_mask requires an EEF8 action"):
                prepare_record(record, cfg, _trajectory_source=source)

    def initialize(self, database, name):
        initialize(database, {"version": 1, "name": name, "adapter": "hwm_lmdb", "splits": {},
                              "primary_camera": "top"})
        report = {"source": name, "status": "complete", "pack_failures": 0, "primary_camera": "top"}
        database.execute("INSERT INTO metadata VALUES ('report', ?)", (json.dumps(report),))

    def insert(self, database, pack, key, identity, task, split):
        header = {"instruction": "move", "cameras": ["top"],
                  "metadata": {"camera_mapping": {"top": CAMERA}, "num_steps_per_shard": None}}
        database.execute("""INSERT INTO episodes(pack,split,key,uuid,task,length,header,status)
            VALUES (?,?,?,?,?,?,?,'ready')""", (str(pack), split, key, identity, task, LENGTH, json.dumps(header)))

    def make_catalog(self, path, media):
        buffer = BytesIO()
        Image.new("RGB", (16, 16)).save(buffer, format="JPEG")
        expected = {"action": [], "state": []}
        groups = [
            [("train-a", "OtherTaskA", 0.1), ("leak", "Eval_Task0", 2.)],
            [("train-b", "OtherTaskB", 0.4), ("validation", "OtherTaskB", 4.), ("drift", "OtherTaskA", 8.)],
        ]
        with closing(sqlite3.connect(path)) as database, database:
            self.initialize(database, SOURCE)
            for number, group in enumerate(groups):
                pack = media / f"pack-{number}"
                rows, meta, images = {}, {}, {}
                for identity, task, position in group:
                    rows[identity] = {"uuid": identity, "num_steps": LENGTH, "task_name": task,
                                      "if_mimicgen": False, "if_mobile": False}
                    self.insert(database, pack, identity, identity, task, "train")
                    raw = observations(position)
                    if identity == "drift":
                        raw["observation/base_position"][5, 0] += 0.006
                    if identity.startswith("train"):
                        (targets, _), (states, _) = project(raw)
                        expected["action"].append(targets[1:])
                        expected["state"].append(states[1:])
                    for key, value in raw.items():
                        meta[f"{identity}/{key}"] = value
                    meta[f"{identity}/meta_data"] = {"num_steps": LENGTH, "instruction": "move"}
                    meta[f"{identity}/camera_names"] = [CAMERA]
                    images.update({f"{identity}/{CAMERA}/{step}": buffer.getvalue() for step in range(LENGTH)})
                rows["other-source"] = {"if_mimicgen": True, "if_mobile": False}
                count = len(rows)
                write_store(pack / "index", {"__len__": count, **rows})
                write_store(pack / "meta", meta)
                write_store(pack / "image", images)
                database.execute("INSERT INTO packs VALUES (?,'train','fixture','scanned',?,?,NULL)", (str(pack), count, count))
        return expected
