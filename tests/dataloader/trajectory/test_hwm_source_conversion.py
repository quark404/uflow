"""HWM action and representation conversion. Last modified: 2026-11-26."""

import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from juice.dataloader.trajectory.common.conversion import HWMJointConverter, align_control_destination, convert_control, convert_human_transforms, convert_observations, source_contract, tcp_fields
from juice.dataloader.trajectory.common.representation import HWMRepresentationAdapter, representation_normalization


requires_pinned_urdf = unittest.skipUnless(os.environ.get("UFLOW_RUN_PINNED_URDF_TESTS") == "1",
                                           "requires pinned HWM URDF assets")


class HWMControlConversionTests(unittest.TestCase):
    def test_robotwin_eef8_matches_hwm_tcp_slot_normalization(self):
        import torch
        from juice.dataloader.trajectory.common.normalization import normalize_action

        values = torch.tensor([[0.1, -0.2, 0.3, 0.7, 0.1, 0.2, 0.3, 0.0,
                                -0.4, 0.5, 0.6, 0.8, -0.1, 0.2, -0.3, 1.0]])
        config = representation_normalization("robotwin2_0", "eef8", "absolute_observed_joint_target")
        actual = normalize_action(values, torch.ones_like(values, dtype=torch.bool), config)
        expected = values.clone()
        expected[:, [7, 15]] = (expected[:, [7, 15]] - 0.5) / 0.5
        torch.testing.assert_close(actual, expected)

    def test_optional_master_policy_does_not_hide_unknown_action_semantics(self):
        with self.assertRaisesRegex(ValueError, "Unsupported native joint semantics"):
            representation_normalization("agilex", "joint", "relative_joint_delta")

    def test_training_rejects_unapproved_new_tcp_recipe(self):
        import yaml
        from juice.dataloader.trajectory.loader import validate_training_sources

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "tasks.yaml"
            path.write_text(yaml.safe_dump({"sources": [{
                "name": "abc130k", "normalization": {"mode": "hwm_affine", "profile": "abc130k_hwm_min_max"},
                "action_conversion": {"type": "hwm_source_tcp_v1"},
            }]}))
            with self.assertRaisesRegex(ValueError, "approve source-specific"):
                validate_training_sources(path)

    def test_libero_requires_contract_and_keeps_destination_alignment(self):
        control = np.array([[1, 2, 3, 0, 0, 0, -1], [4, 5, 6, 0, 0, 0, 1]], dtype=float)
        with self.assertRaisesRegex(ValueError, "provenance"):
            convert_control("libero_spatial", control, controller_contract="unverified")
        state = convert_control("libero_spatial", control, controller_contract="verified_absolute_xyz_rotvec")
        values, mask = state.tcp("rotvec")
        np.testing.assert_allclose(values[:, [0, 1, 2, 6]], [[1, 2, 3, 1], [4, 5, 6, 0]])
        self.assertTrue(mask.all())
        aligned = align_control_destination(state)
        self.assertFalse(aligned.valid[0].any())
        np.testing.assert_equal(aligned.robot_state[1], state.robot_state[0])
        control[:] = np.nan
        self.assertFalse(convert_control("libero_spatial", control,
                                        controller_contract="verified_absolute_xyz_rotvec").valid.any())

    def test_robocasa_local_rotation_and_scale(self):
        from scipy.spatial.transform import Rotation

        state = np.array([[1, 2, 3, *Rotation.from_rotvec([0, 0, 1]).as_quat()[[3, 0, 1, 2]]]])
        control = np.array([[1, 2, 3, 0.2, 0, 0, -1]])
        result = convert_control("robocasa_pretrain", control, state,
                                 controller_contract="verified_stationary_osc_local_005_05")
        np.testing.assert_allclose(result.robot_state[0, 0, 1:4], [1.05, 2.1, 3.15])
        expected = Rotation.from_rotvec([0, 0, 1]) * Rotation.from_rotvec([0.1, 0, 0])
        actual = Rotation.from_quat(result.robot_state[0, 0, [5, 6, 7, 4]])
        np.testing.assert_allclose(actual.as_matrix(), expected.as_matrix(), atol=1e-6)
        state[:, 3:] = 0
        with self.assertRaisesRegex(ValueError, "unit"):
            convert_control("robocasa_pretrain", control, state,
                            controller_contract="verified_stationary_osc_local_005_05")

    def test_human_confidence_is_not_gripper(self):
        transforms = np.broadcast_to(np.eye(4), (2, 3, 4, 4)).copy()
        confidence = np.ones((2, 3))
        confidence[1, 0] = 0
        result = convert_human_transforms(transforms, confidence, np.eye(4))
        self.assertFalse(result.valid[1, 0].any())
        with self.assertRaisesRegex(ValueError, "no robot TCP"):
            result.tcp()

    def test_representation_order_and_control_has_no_joint_coordinates(self):
        control = np.array([[1, 2, 3, 0, 0, 0, -1], [4, 5, 6, 0, 0, 0, 1]], dtype=float)
        state = convert_control("libero_spatial", control, controller_contract="verified_absolute_xyz_rotvec")
        values, mask = state.representation("eef8")
        np.testing.assert_allclose(values, [[1, 2, 3, 1, 0, 0, 0, 1], [4, 5, 6, 1, 0, 0, 0, 0]])
        self.assertTrue(mask.all())
        np.testing.assert_equal(state.representation("eef7")[0], state.tcp("rotvec")[0])
        np.testing.assert_equal(state.representation("hwm_tcp8")[0], state.tcp()[0])
        self.assertEqual(tcp_fields(2, "eef8")[8:], tuple(f"arm_1_{field}" for field in
                                                       ("x", "y", "z", "qw", "qx", "qy", "qz", "gripper")))
        self.assertEqual(len(tcp_fields(2, "eef7")), 14)
        with self.assertRaisesRegex(ValueError, "inverse FK"):
            state.representation("joint")
        with self.assertRaisesRegex(ValueError, "Representation"):
            state.representation("rpy")

    def test_observed_state_requires_native_fields_and_provenance(self):
        with self.assertRaisesRegex(ValueError, "action targets cannot substitute"):
            convert_observations("abc130k", {}, np.eye(4))
        with self.assertRaisesRegex(ValueError, "excluded"):
            convert_observations("egodex", {}, np.eye(4))
        with self.assertRaisesRegex(ValueError, "provenance"):
            convert_observations("libero_goal", {}, np.eye(4))
        with self.assertRaisesRegex(ValueError, "command gripper is not state"):
            convert_observations("libero_goal", {"action": np.zeros((2, 7))}, np.eye(4),
                                 state_contract="verified_hwm_libero_rotvec_tcp_width008")

    def test_libero_observation_tcp_correction_gripper_and_no_shift(self):
        pose = np.array([[1, 2, 3, 0, 0, 0], [4, 5, 6, 0, 0, 0], [7, 8, 9, 0, 0, 0]], dtype=float)
        fingers = np.array([[0.03, -0.01], [0.02, -0.02], [np.nan, 0]])
        transform = np.eye(4)
        transform[0, 3] = 0.1
        result = convert_observations("libero_goal", {
            "observation/ee_state": pose, "observation/gripper_state": fingers,
        }, transform, state_contract="verified_hwm_libero_rotvec_tcp_width008")
        values, mask = result.representation("eef8")
        np.testing.assert_allclose(values[:2, :3], [[1.1, 2, 3], [4.1, 5, 6]])
        np.testing.assert_allclose(values[:2, -1], 0.5)
        np.testing.assert_allclose(values[:2, 3:7], [[2**-0.5, 0, 0, -2**-0.5]] * 2)
        self.assertTrue(mask[0].all())
        self.assertFalse(mask[2].any())
        self.assertFalse(values[2].any())

    def test_robocasa_observed_fingers_are_not_command_gripper(self):
        observations = {"observation/ee_state": np.array([[1, 2, 3, 1, 0, 0, 0]], dtype=float),
                        "observation/gripper_state": np.array([[0.01, -0.01]]),
                        "action/gripper": np.array([-1])}
        result = convert_observations("robocasa_pretrain", observations, np.eye(4),
                                      state_contract="verified_hwm_robocasa_qwxyz_width008")
        np.testing.assert_allclose(result.representation("eef8")[0], [[1, 2, 3, 1, 0, 0, 0, .25]])
        observations["observation/ee_state"][:, 3:] = 0
        with self.assertRaisesRegex(ValueError, "unit"):
            convert_observations("robocasa_pretrain", observations, np.eye(4),
                                 state_contract="verified_hwm_robocasa_qwxyz_width008")

    def test_robotwin_plan_excludes_distant_embodiments(self):
        import torch
        from juice.dataloader.trajectory.sources import SOURCES, stage_sources
        from juice.dataloader.trajectory.common.normalization import normalize_action, denormalize_action

        names = {name: SOURCES[name] for name in stage_sources("pretrain") + stage_sources("posttrain")}
        self.assertEqual(len(names), 25)
        self.assertEqual(sum(source.stage == "pretrain" for source in names.values()), 20)
        self.assertEqual(sum(source.stage == "posttrain" for source in names.values()), 5)
        self.assertFalse(set(names) & {"abc130k", "droid", "agibot", "egodex", "table30v2_dos_w1"})
        for name in names:
            contract = source_contract(name)
            self.assertEqual(contract["kind"], "joint_fk")
            self.assertEqual(len(contract["kinematics"]["arm_link_keys"]), 2)
            for representation in ("joint", "eef7", "eef8"):
                width = len(contract["joint_min_max"]) if representation == "joint" else 14 if representation == "eef7" else 16
                bounds = representation_normalization(name, representation, "absolute_observed_joint_target")
                self.assertEqual(len(bounds["fields"]), width)
                self.assertEqual(len(bounds["scale"]), width)
                self.assertTrue(np.isfinite(bounds["scale"]).all())
                self.assertFalse(bounds["provenance"]["clipping"])
                observed = representation_normalization(
                    name, representation, "absolute_observed_joint_target", observed=True)
                self.assertEqual(observed["scale"], bounds["scale"])
                self.assertEqual(observed["shift"], bounds["shift"])
                raw = torch.tensor([bounds["shift"]]) + 2 * torch.tensor([bounds["scale"]])
                valid = torch.ones_like(raw, dtype=torch.bool)
                normalized = normalize_action(raw, valid, bounds)
                torch.testing.assert_close(normalized, torch.full_like(raw, 2))
                torch.testing.assert_close(denormalize_action(normalized, bounds), raw)
                valid[:, -1] = False
                self.assertEqual(normalize_action(raw, valid, bounds)[0, -1], 0)
                if representation != "joint":
                    scale = np.array(bounds["scale"]).reshape(2, -1)
                    shift = np.array(bounds["shift"]).reshape(2, -1)
                    np.testing.assert_array_equal(scale[:, :3], 1)
                    np.testing.assert_array_equal(shift[:, :-1], 0)
                    np.testing.assert_allclose(scale[:, 3:-1], np.pi if representation == "eef7" else 1)
                    statistics = np.array(contract["joint_min_max"])
                    grippers = [len(statistics) // 2 - 1, len(statistics) - 1]
                    np.testing.assert_array_equal(scale[:, -1], statistics[grippers, 0])
                    np.testing.assert_array_equal(shift[:, -1], statistics[grippers, 1])
        single = representation_normalization("droid", "joint", "absolute_observed_joint_target")
        self.assertEqual(len(single["fields"]), 8)
        self.assertTrue(all(field.startswith("arm_") for field in single["fields"]))

    def test_representation_loader_rejects_ambiguous_configuration(self):
        adapter = HWMRepresentationAdapter()
        self.addCleanup(adapter.close)
        source = {"name": "robotwin2_0_piper", "options": {"family": "robotwin", "setting_type": "piper"},
                  "representations": {"action": "eef7", "state": "joint", "frame": "base",
                                      "common_from_base": np.eye(4).tolist(), "calibration_provenance": "synthetic_only"}}
        with self.assertRaisesRegex(ValueError, "no prior conversion"):
            adapter.configure({**source, "action_conversion": {"type": "hwm_source_tcp_v1"}})
        with self.assertRaisesRegex(ValueError, "joint/eef7/eef8"):
            adapter.configure({**source, "representations": {**source["representations"], "action": "rpy"}})


@unittest.skipUnless(importlib.util.find_spec("pytorch_kinematics"), "optional FK dependencies")
class HWMJointConversionTests(unittest.TestCase):
    @requires_pinned_urdf
    def test_agibot_eef8_uses_full_body_fk_and_keeps_fitted_gripper_polarity(self):
        from contextlib import closing
        import pickle
        import sqlite3

        import lmdb

        from juice.dataloader.trajectory.common.publication import eef8_publication_contract
        from juice.dataloader.trajectory.common.schema import EpisodeRef
        from juice.dataloader.trajectory.sources import get_source
        from scripts.data.trajectory.publish_filtered import fit_eef8
        from tests.helpers.trajectories import write_hwm_pack

        profile = get_source("agibot")
        source = profile.represent({
            "name": "agibot", "adapter": "hwm_lmdb", "primary_camera": "top", "cameras": ["top"],
            "options": profile.options({"dataset_type": "agibot"}, None),
            "normalization": profile.native_normalization(),
        }, action="eef8", state="eef8", calibration_provenance="pinned_hwm_urdf_source_base_native")
        scale, shift = np.asarray(source_contract("agibot")["joint_min_max"])[[7, 15]].T
        joints = np.zeros((6, 20), dtype=np.float32)
        joints[:, [7, 15]] = shift - scale
        joints[1, 19] = 0.1
        joints[2, 18] = 0.2
        joints[3, 16:18] = 0.4
        joints[4, [7, 15]] = shift + scale
        joints[5, 19] = np.nan
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pack = root / "pack"
            write_hwm_pack(pack, "agibot", identity="agibot-episode")
            with lmdb.open(str(pack / "meta")) as env, env.begin(write=True) as transaction:
                transaction.put(b"agibot-episode/observation/robot_state/joint_positions", pickle.dumps(joints))
            reference = EpisodeRef("agibot", "train", str(pack), "0", "agibot-episode", "pick object", len(joints))
            with closing(HWMRepresentationAdapter()) as adapter:
                adapter.configure(source, verify_urdf=True)
                episode = adapter.read_episode(reference)
                values = episode.action_targets
                self.assertEqual(values.shape, (6, 16))
                self.assertTrue(np.isfinite(values).all())
                self.assertTrue(episode.action_valid[:5].all())
                self.assertFalse(episode.action_valid[5].any())
                np.testing.assert_allclose(values[1] - values[0], [0, 0, 0.1, 0, 0, 0, 0, 0] * 2, atol=1e-6)
                for start in (0, 8):
                    self.assertGreater(np.linalg.norm(values[2, start:start + 3] - values[0, start:start + 3]), 0.01)
                np.testing.assert_array_equal(values[3], values[0])
                np.testing.assert_allclose(values[np.ix_([0, 4], [7, 15])], [[0, 0], [1, 1]], atol=1e-6)
                np.testing.assert_allclose(np.linalg.norm(values[:5].reshape(5, 2, 8)[:, :, 3:7], axis=-1), 1, atol=1e-6)
                observed, valid = adapter.read_state(reference, 1)
                np.testing.assert_allclose(observed, values[1], atol=1e-6)
                self.assertTrue(valid.all())
                self.assertEqual(episode.metadata["camera_mapping"], {"top": "head"})
                self.assertEqual(episode.metadata["dropped_body_dims"],
                                 ["head_joint_1", "head_joint_2", "body_joint_1", "body_lift"])
            receipt = eef8_publication_contract(source)
            self.assertEqual(receipt["dropped_body_dims"], episode.metadata["dropped_body_dims"])
            with closing(sqlite3.connect(":memory:")) as database:
                database.row_factory = sqlite3.Row
                database.execute("CREATE TABLE episodes(split,pack,key,uuid,task,length,status)")
                database.execute("INSERT INTO episodes VALUES (?,?,?,?,?,?,?)",
                                 ("train", str(pack), "0", reference.uuid, reference.task, reference.length, "ready"))
                stats = fit_eef8(database, source, {"fit_episode_ids": [reference.uuid], "frame_count": 5,
                                                   "percentiles": [1, 99], "version": "fixture"},
                                 {reference.uuid: {"all_bad_frames": [5]}}, root)
            for kind in ("action", "state"):
                fitted = stats[f"{kind}_stats"]
                np.testing.assert_allclose(np.asarray(fitted["max"])[[7, 15]], 1, atol=1e-6)
                np.testing.assert_allclose(np.asarray(fitted["min"])[[7, 15]], 0, atol=1e-6)
                self.assertEqual(np.asarray(fitted["normalization"]["scale"])[[7, 15]].tolist(), [0.5, 0.5])
                self.assertEqual(np.asarray(fitted["normalization"]["shift"])[[7, 15]].tolist(), [0.5, 0.5])

    def test_optional_master_targets_keep_one_semantic_policy_and_raw_gripper_values(self):
        import lmdb
        from juice.dataloader.trajectory.common.normalization import validate_normalization_contract
        from tests.helpers.trajectories import write_hwm_pack

        for name, family in (("agilex", "agilex"), ("interna1_agile_split_aloha", "interna1")):
            with tempfile.TemporaryDirectory() as temporary:
                pack = Path(temporary) / "train/pack"
                observed = write_hwm_pack(pack, family, shard_size=4)
                for master_present in (True, False):
                    with self.subTest(source=name, master_present=master_present):
                        if not master_present:
                            with lmdb.open(str(pack / "meta")) as environment:
                                with environment.begin(write=True) as transaction:
                                    for shard in (0, 1):
                                        transaction.delete(
                                            f"episode/{shard}/observation/robot_state/master_joint_positions".encode())
                        adapter = HWMRepresentationAdapter()
                        try:
                            source = {"name": name, "options": {
                                "family": family, "setting_type": source_contract(name)["setting"]},
                                "split": "train", "paths": [str(pack)], "max_episodes": 1,
                                "representations": {"action": "joint", "state": "joint", "frame": "base",
                                                    "common_from_base": np.eye(4).tolist(),
                                                    "calibration_provenance": "synthetic_only"}}
                            reference = adapter.discover(source)[0]
                            episode = adapter.read_episode(reference)
                            expected = observed.copy()
                            if master_present:
                                expected[:, [6, 13]] += 100
                            np.testing.assert_array_equal(episode.action_targets, expected)
                            np.testing.assert_array_equal(episode.observations["robot/state"], observed)
                            native = ("absolute_observed_joint_target_with_master_gripper" if master_present
                                      else "absolute_observed_joint_target")
                            self.assertEqual(episode.metadata["native_action_semantics"], native)
                            self.assertEqual(episode.action_semantics,
                                             "hwm_joint_target:joint:absolute_observed_joint_target_with_optional_master_gripper")
                            bounds = representation_normalization(name, "joint", native)
                            validate_normalization_contract(
                                bounds, "hwm_affine", episode.action_fields, episode.action_semantics)
                            window = adapter.read_window(reference, (0, 4, -1))
                            self.assertEqual(window.action_semantics, episode.action_semantics)
                            np.testing.assert_array_equal(window.action_targets[:2], expected[[0, 4]])
                            self.assertFalse(window.action_valid[-1].any())
                        finally:
                            adapter.close()

    @requires_pinned_urdf
    def test_all_pinned_joint_sources(self):
        import json
        from pathlib import Path
        from juice.dataloader.trajectory.common import conversion as hwm_conversion

        contracts = json.loads(Path(hwm_conversion.__file__).with_name("hwm_contracts.json").read_text())["sources"]
        self.assertEqual(len(contracts), 49)
        for name, contract in contracts.items():
            if contract["kind"] != "joint_fk":
                continue
            with self.subTest(source=name):
                converter = HWMJointConverter(name, np.eye(4))
                width = 23 if contract["family"] == "behavior" else 20 if contract["family"] == "agibot" else converter.width
                joints = np.zeros((3, width), dtype=np.float32)
                joints[1] = 0.1
                mask = np.ones_like(joints, dtype=bool)
                mask[2] = False
                result = converter.convert(joints, mask)
                self.assertFalse(result.valid[2].any())
                values, valid = result.tcp("rotvec")
                self.assertEqual(values.shape, (3, len(converter.tcp_slots) * 7))
                self.assertTrue(valid[:2].all())
                np.testing.assert_allclose(np.linalg.norm(result.robot_state[:2, :, 4:8], axis=-1), 1, atol=1e-6)
                if contract["family"] in ("behavior", "agibot"):
                    self.assertTrue(result.auxiliary)
                joint_values, joint_valid = result.representation("joint")
                np.testing.assert_allclose(joint_values[:2], joints[:2, converter.packed_indices])
                self.assertFalse(joint_valid[2].any())
                eef8, eef8_valid = result.representation("eef8")
                self.assertEqual(eef8.shape, (3, len(converter.tcp_slots) * 8))
                self.assertFalse(eef8_valid[2].any())
                from scipy.spatial.transform import Rotation

                arms = len(converter.tcp_slots)
                tcp7 = values.reshape(-1, arms, 7)
                tcp8 = eef8.reshape(-1, arms, 8)
                rows = eef8_valid.reshape(-1, arms, 8).all(axis=-1)
                np.testing.assert_allclose(tcp7[rows, :3], tcp8[rows, :3], atol=1e-6)
                np.testing.assert_allclose(tcp7[rows, -1], tcp8[rows, -1], atol=1e-6)
                np.testing.assert_allclose(
                    Rotation.from_rotvec(tcp7[rows, 3:6]).as_matrix(),
                    Rotation.from_quat(tcp8[rows, 3:7][:, [1, 2, 3, 0]]).as_matrix(),
                    atol=1e-6)
                suffix = ("observation/robot_state/joint_position" if contract["family"] == "behavior"
                          else "observation/robot_state/joint_positions")
                observations = {suffix: joints.copy()}
                if contract["family"] == "behavior":
                    observations[suffix] = joints[:, :20].copy()
                    observations["observation/robot_state/mobile_traj"] = joints[:, 20:].copy()
                elif contract["family"] == "droid":
                    observations[suffix] = joints[:, :7].copy()
                    observations["observation/robot_state/gripper_position"] = joints[:, 7:].copy()
                observations[suffix][2] = np.nan
                observations["observation/robot_state/master_joint_positions"] = np.ones_like(joints)
                observations["observation/timestamp/skip_action"] = np.ones(3, dtype=bool)
                observed = convert_observations(name, observations, np.eye(4))
                np.testing.assert_allclose(observed.robot_state[:2], result.robot_state[:2])
                self.assertTrue(observed.valid[:2].all())
                self.assertFalse(observed.valid[2].any())

    def test_source_name_is_not_a_family_guess(self):
        with self.assertRaisesRegex(ValueError, "Unknown"):
            source_contract("new_piper_with_unknown_calibration")

    @requires_pinned_urdf
    def test_loader_all_action_state_combinations_preserve_native_default(self):
        from itertools import product
        from juice.dataloader.trajectory.common.hwm import HWMTrajectoryAdapter
        from juice.dataloader.trajectory.common.schema import EpisodeWindow
        from tests.helpers.trajectories import write_hwm_pack

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "train/pack"
            observed = write_hwm_pack(path, "agilex", shard_size=4)
            source = {"name": "horizon_beijing", "options": {
                "family": "agilex", "setting_type": "horizon_piper_435_low_beijing"},
                "split": "train", "paths": [str(path)], "max_episodes": 1}
            native_adapter = HWMTrajectoryAdapter()
            self.addCleanup(native_adapter.close)
            reference = native_adapter.discover(source)[0]
            native = native_adapter.read_episode(reference)
            for action_mode, state_mode in product(("joint", "eef7", "eef8"), repeat=2):
                with self.subTest(action=action_mode, state=state_mode):
                    adapter = HWMRepresentationAdapter()
                    self.addCleanup(adapter.close)
                    adapter.configure({**source, "representations": {
                        "action": action_mode, "state": state_mode, "frame": "base",
                        "common_from_base": np.eye(4).tolist(), "calibration_provenance": "synthetic_only"}})
                    episode = adapter.read_episode(reference)
                    width = {"joint": 14, "eef7": 14, "eef8": 16}
                    self.assertEqual(episode.action_targets.shape, (6, width[action_mode]))
                    self.assertEqual(episode.observations["robot/state"].shape, (6, width[state_mode]))
                    self.assertEqual(len(episode.metadata["state_units"]), width[state_mode])
                    self.assertEqual(len(episode.metadata["state_fields"]), width[state_mode])
                    if state_mode == "joint":
                        np.testing.assert_equal(episode.observations["robot/state"], observed)
                    if action_mode == "joint":
                        np.testing.assert_equal(episode.action_targets, native.action_targets)
                    else:
                        grip = 6 if action_mode == "eef7" else 7
                        np.testing.assert_equal(episode.action_targets[:, [grip, grip * 2 + 1]],
                                                native.action_targets[:, [6, 13]])
                    window = adapter.read_window(reference, [0, 4, -1])
                    expected = EpisodeWindow.from_episode(episode, [0, 4, -1])
                    np.testing.assert_equal(window.action_targets, expected.action_targets)
                    self.assertFalse(window.action_valid[-1].any())
            np.testing.assert_equal(native_adapter.read_episode(reference).action_targets, native.action_targets)

    @requires_pinned_urdf
    def test_opt_in_adapter_preserves_default_and_window_masks(self):
        from juice.dataloader.trajectory.common.hwm import HWMTrajectoryAdapter
        from tests.helpers.trajectories import write_hwm_pack

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "train/pack"
            original = write_hwm_pack(path, "robotwin", shard_size=4)
            source = {"name": "robotwin2_0_piper", "options": {"family": "robotwin", "setting_type": "piper"},
                      "split": "train", "paths": [str(path)], "max_episodes": 1}
            adapter = HWMTrajectoryAdapter()
            self.addCleanup(adapter.close)
            reference = adapter.discover(source)[0]
            native = adapter.read_episode(reference)
            np.testing.assert_array_equal(native.action_targets, original)
            converted_source = {**source, "action_conversion": {
                "type": "hwm_source_tcp_v1", "frame": "base",
                "common_from_base": np.eye(4).tolist(), "calibration_provenance": "synthetic_test_only",
            }}
            adapter.configure(converted_source)
            episode = adapter.read_episode(reference)
            window = adapter.read_window(reference, [1, 5, -1])
            self.assertEqual(episode.action_targets.shape, (6, 16))
            self.assertEqual(episode.observations["hwm/target_robot_state"].shape, (6, 14, 8))
            np.testing.assert_allclose(window.action_targets[:2], episode.action_targets[[1, 5]])
            self.assertFalse(window.action_valid[-1].any())
            np.testing.assert_array_equal(original, native.action_targets)


if __name__ == "__main__":
    unittest.main()
