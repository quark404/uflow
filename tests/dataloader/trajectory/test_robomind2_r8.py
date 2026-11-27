"""Offline tests for RoboMind2's row routing and retained destinations.

Last modified: 2026-11-27
"""

from contextlib import closing, nullcontext
from io import BytesIO
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from juice.dataloader.trajectory.catalog import CatalogEpisodes, connect_readonly
from juice.dataloader.trajectory.common.conversion import _source_contract
from juice.dataloader.trajectory.common.representation import HWMRepresentationAdapter
from juice.dataloader.trajectory.common.schema import EpisodeRef
from juice.dataloader.trajectory.robomind2 import source as r8
from juice.dataloader.trajectory.robomind2.source import NAME
from scripts.data.trajectory import prepare_filtered, publish_filtered, robomind2_catalog
from tests.dataloader.trajectory.test_prepare_filtered import JOINTS, MASTER, write_store
from tests.dataloader.trajectory.test_robocasa_osc_publication import dict_reader


class RoboMind2Tests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.media = self.root / "media"
        self.pack = self.media / "shards/franka/franka/task/shard-000"
        self.catalog = self.root / "catalog.sqlite"
        self.staging = self.root / "staging"
        self.owned = self.root / "owned"
        self.destination = self.owned / NAME / "fixture"
        self.enterContext(patch("juice.dataloader.trajectory.common.publication.MEDIA_MOUNTS", (self.media,)))
        self.enterContext(patch.object(publish_filtered, "MEDIA_MOUNTS", (self.media,)))
        self.enterContext(patch.object(publish_filtered, "BUCKET_ROOT", self.owned))
        self.pin_fixture_urdf(NAME)

    def pin_fixture_urdf(self, source):
        recipe = _source_contract(source)["kinematics"]
        parts = ['<robot name="set2_fixture"><link name="base"/>']
        for joints, links, (tcp,) in zip(recipe["arm_joint_names"], recipe["arm_link_keys"], recipe["finger_keys"]):
            for joint, link, parent in zip(joints, links, ["base", *links]):
                parts.append(f'<link name="{link}"/><joint name="{joint}" type="revolute">'
                             f'<parent link="{parent}"/><child link="{link}"/><origin xyz="0.1 0 0"/>'
                             '<axis xyz="0 0 1"/><limit lower="-4" upper="4" effort="1" velocity="1"/></joint>')
            parts.append(f'<link name="{tcp}"/><joint name="{tcp}_fixed" type="fixed">'
                         f'<parent link="{links[-1]}"/><child link="{tcp}"/><origin xyz="0.1 0 0"/></joint>')
        urdf = self.root / f"{source}.urdf"
        urdf.write_text("".join([*parts, "</robot>"]))
        self.enterContext(patch.dict(recipe, urdf_path=str(urdf),
                                     urdf_sha256=hashlib.sha256(urdf.read_bytes()).hexdigest()))

    def fixture(self, *, changed_split=False, unknown_profile=False, source=NAME, cross_group=False):
        length = 20
        profile = r8.SOURCES[source]
        ur = profile.group_by_source_uuid
        if ur:
            self.pack = self.media / f"shards/ur/{profile.setting}/task/shard-000"
            self.pin_fixture_urdf(source)
        index, meta, images = {"__len__": 4 if ur else 3}, {}, {}
        jpeg = BytesIO()
        Image.new("RGB", (4, 4), (150, 100, 50)).save(jpeg, format="JPEG")
        rows = [("train", "training", profile.setting), ("val", "validation", profile.setting),
                ("other", "training", ("ur03" if ur else "franka_set1") if not unknown_profile else "unknown")]
        if ur:
            rows.append(("train_segment", "training", profile.setting))
        for key, (uuid, split, setting) in enumerate(rows):
            if uuid == "val" and changed_split:
                split = "training"
            index[str(key)] = {"dataset_version": "r8", "robomind2_setting": setting,
                               "robomind2_split": split, "uuid": uuid, "task_name": "task", "num_steps": length}
            if uuid == "other":
                continue
            if ur:
                index[str(key)]["source_uuid"] = "held" if uuid == "val" and not cross_group else "record"
            rest = [0, 0, 0, -0.5, 0, 0.3, 0.25] if ur else [0, 0, 0, -0.5, 0, 0.3, 0, 0.25]
            observed = np.tile(rest * 2, (length, 1)).astype(np.float32)
            observed[:, 0] = np.linspace(0.1, 0.2, length) if uuid != "val" else 1.5
            observed[:, len(rest)] = -0.4
            master = np.full_like(observed, 999)
            grippers = r8.gripper_columns(source)
            master[:, grippers] = [0.8, 0.4]
            master[0, grippers] = np.nan
            meta[f"{uuid}/num_steps_per_shard"] = 10
            for shard, start in enumerate(range(0, length, 10)):
                meta[f"{uuid}/{shard}/{JOINTS}"] = observed[start:start + 10]
                meta[f"{uuid}/{shard}/{MASTER}"] = master[start:start + 10]
            meta[f"{uuid}/camera_names"] = ["right", profile.camera]
            meta[f"{uuid}/source_step_indices"] = np.arange(length) * 2
            images.update({f"{uuid}/{profile.camera}/{step}": jpeg.getvalue() for step in range(length)})
        write_store(self.pack / "index", index)
        write_store(self.pack / "meta", meta)
        write_store(self.pack / "image", images)
        manifest = {"schema": "robomind2/native-meta/1", "release": "robomind2_pretrain_r8", "state": "READY",
                    "settings": {profile.setting: {
                        "shards": [str(self.pack.relative_to(self.media))], "cameras": ["right", profile.camera],
                        "urdf": f"assets/{profile.setting}/{profile.setting}_dualarm.urdf",
                        "counts": {split: {"records": 1, "sequences": count, "anchors": count * (length - 1)}
                                   for split, count in (("training", 2 if ur else 1), ("validation", 1))}}}}
        payload = json.dumps(manifest).encode()
        (self.media / "_DATASET.json").write_bytes(payload)
        sha = hashlib.sha256(payload).hexdigest()
        self.enterContext(patch.dict(_source_contract(source)["r8"], manifest_sha256=sha))
        (self.media / "_RELEASE.json").write_text(json.dumps({
            "schema": "robomind2/release-receipt/1", "release": manifest["release"], "state": "READY",
            "passed": True, "manifest_sha256": sha,
        }))

    def import_catalog(self, source=NAME):
        return robomind2_catalog.import_catalog(self.media, self.catalog, media_roots=[self.media], source=source)

    def test_import_routes_one_physical_pack_and_checks_every_profile(self):
        self.fixture()
        result = self.import_catalog()
        self.assertEqual(result["other_profile_rows"], 1)
        with closing(connect_readonly(self.catalog)) as connection:
            self.assertEqual(list(map(tuple, connection.execute("SELECT split FROM packs"))), [("logical",)])
            self.assertEqual(list(map(tuple, connection.execute("SELECT uuid,split FROM episodes ORDER BY key"))),
                             [("train", "train"), ("val", "val")])
            self.assertEqual(list(map(tuple, connection.execute("SELECT key,reason FROM issues"))),
                             [("2", "other_profile:franka_set1")])

    def test_import_rejects_unknown_profile_and_split_drift(self):
        self.fixture(unknown_profile=True)
        with self.assertRaisesRegex(ValueError, "profile"):
            self.import_catalog()
        self.assertFalse(self.catalog.exists())

    def test_import_rejects_frozen_split_count_mismatch(self):
        self.fixture(changed_split=True)
        with self.assertRaisesRegex(ValueError, "split counts"):
            self.import_catalog()
        self.assertFalse(self.catalog.exists())

    def test_ur_layout_uses_master_gripper_at_each_destination(self):
        source = "robomind2_ur01"
        puppet = np.tile(np.arange(14, dtype=np.float32), (3, 1))
        puppet[:, [6, 13]] = [0.2, 0.6]
        master = np.full_like(puppet, 99)
        master[:, [6, 13]] = [0.8, 0.1]
        targets, valid = r8.targets(puppet, master, np.array([False, True, True]), source=source)
        np.testing.assert_array_equal(targets[:, [0, 5, 7, 12]], puppet[:, [0, 5, 7, 12]])
        np.testing.assert_allclose(targets[:, [6, 13]], [[0.2, 0.9]] * 3)
        np.testing.assert_allclose(r8.aperture(puppet, source=source)[:, [6, 13]], [[0.8, 0.4]] * 3)
        self.assertFalse(valid[0].any())
        self.assertTrue(valid[1:].all())

    def test_ur_rejects_split_leakage_across_segments(self):
        source = "robomind2_ur01"
        self.fixture(source=source, cross_group=True)
        with self.assertRaisesRegex(ValueError, "source UUID .* crosses split"):
            self.import_catalog(source)
        self.assertFalse(self.catalog.exists())

    def test_ur_counts_each_segment_without_crossing_boundaries(self):
        source = "robomind2_ur01"
        self.fixture(source=source)
        report = self.import_catalog(source)
        self.assertEqual(report["official_splits"]["training"], {"records": 1, "sequences": 2, "anchors": 38})
        prepare_filtered.prepare(source, self.catalog, self.staging, "fixture", media_roots=[self.media], workers=2)
        destination = self.owned / source / "fixture"
        receipt = publish_filtered.publish(
            self.staging, destination, None, "jpeg", representation="eef8", media_roots=[self.media],
            component_targets={}, workers=2)
        self.assertEqual(receipt["clean_train_frames"], 38)
        self.assertEqual(receipt["camera_ids_by_view"], {"top": ["top"]})
        self.assertEqual(receipt["eef8_contract"]["r8"]["group_by"], "source_uuid")
        for backend in (None, dict_reader):
            with (patch("juice.dataloader.trajectory.catalog.read_index_connection", backend) if backend else
                  nullcontext()), closing(CatalogEpisodes(destination / "source.yaml")) as dataset:
                references = [dataset.reference_data(index)[0] for index in range(len(dataset))]
                self.assertEqual({ref.uuid for ref in references}, {"train", "train_segment"})
                samples = []
                for reference in references:
                    episode = dataset.adapter.read_episode(reference)
                    window = dataset.adapter.read_window(reference, [0, 1, 19, -1], anchor=0)
                    self.assertEqual(episode.metadata["source_uuid"], "record")
                    self.assertFalse(window.action_valid[[0, -1]].any())
                    np.testing.assert_array_equal(window.action_targets[1:3], episode.action_targets[[1, 19]])
                    self.assertEqual(window.action_targets.shape, (4, 16))
                    samples.append(episode.action_targets[1:])
                fitted = json.loads((destination / "norm_stats.json").read_text())["action_stats"]
                np.testing.assert_allclose([fitted["p01"], fitted["p99"]],
                                           np.percentile(np.concatenate(samples), [1, 99], axis=0), atol=1e-7)

    def test_prepare_publish_and_verify_both_row_backends(self):
        self.fixture()
        self.import_catalog()
        reference = EpisodeRef(NAME, "train", str(self.pack), "0", "train", "task", 20)
        with closing(HWMRepresentationAdapter()) as adapter:
            adapter.configure(prepare_filtered.source_config(NAME))
            native = adapter.read_episode(reference)
            self.assertFalse(native.action_valid[0].any())
            self.assertTrue(native.action_valid[1:].all())
            self.assertEqual(native.action_targets.shape, (20, 16))
            np.testing.assert_allclose(native.action_targets[1, [0, 7, 8, 15]],
                                       [0.1 + 0.1 / 19, 0.2, -0.4, 0.6])
            np.testing.assert_allclose(adapter.read_state(reference, 0)[0][[0, 7, 8, 15]],
                                       [0.1, 0.75, -0.4, 0.75])
        prepare_filtered.prepare(NAME, self.catalog, self.staging, "fixture",
                                 media_roots=[self.media], workers=2)
        qa = json.loads((self.staging / "qa_report.json").read_text())
        self.assertEqual((qa["findings"], qa["bad_frames"]["episodes"]), ({}, {}))
        targets = json.loads((self.staging / "component_targets.json").read_text())
        receipt = publish_filtered.publish(self.staging, self.destination, None, "jpeg", representation="eef8",
                                             media_roots=[self.media], component_targets=targets)
        self.assertEqual(receipt["clean_train_frames"], 19)
        stats = json.loads((self.destination / "norm_stats.json").read_text())
        self.assertEqual(stats["fit_episode_ids"], ["train"])
        self.assertEqual(stats["excluded_non_train"], {"val": "val"})
        for backend in (None, dict_reader):
            with (patch("juice.dataloader.trajectory.catalog.read_index_connection", backend) if backend else
                  nullcontext()), closing(CatalogEpisodes(self.destination / "source.yaml")) as dataset:
                dataset.resources()
                adapter = dataset.adapter
                episode = adapter.read_episode(reference)
                self.assertTrue(adapter.read_state(reference, 0)[1].all())
                window = adapter.read_window(reference, [0, 1, 19, -1], anchor=0)
                np.testing.assert_allclose(window.action_targets[1:3], episode.action_targets[[1, 19]])
                self.assertFalse(window.action_valid[0].any())
                self.assertFalse(window.action_valid[-1].any())
                for kind, values in (("action", episode.action_targets), ("state", episode.observations["robot/state"])):
                    fitted = stats[f"{kind}_stats"]
                    np.testing.assert_allclose([fitted["p01"], fitted["p99"]],
                                               np.percentile(values[1:], [1, 99], axis=0), atol=1e-7)
                    self.assertEqual(fitted["normalization"]["scale"][3:8], [1, 1, 1, 1, 0.5])
                    self.assertEqual(fitted["normalization"]["shift"][3:8], [0, 0, 0, 0, 0.5])
