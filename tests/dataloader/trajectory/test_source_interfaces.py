"""Trajectory source registration and representation contracts.

Last modified: 2026-12-01
"""

import importlib
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from juice.dataloader.trajectory.catalog import signature
from juice.dataloader.trajectory.common.conversion import source_contract
from juice.dataloader.trajectory.common.representation import representation_normalization


class TrajectorySourceInterfaceTests(unittest.TestCase):
    def test_registry_order_and_special_policies(self):
        from juice.dataloader.trajectory.sources import SOURCES, get_source

        self.assertEqual(tuple(SOURCES), (
            "challenge", "challenge_finetune", "challenge_self_collect", "horizon_beijing",
            "horizon_beijing_piper_x", "horizon_grasp_anything", "horizon_shanghai",
            "horizon_shanghai_fold_clothes", "agilex", "robotwin1_0", "table30v2_aloha",
            "interna1_agile_split_aloha", "horizon_pnp", "horizon_shanghai_lowcam",
            "horizon_shanghai_highcam", "horizon_shanghai_piper_x", "horizon_giga_piper",
            "horizon_giga_piper_x", "horizon_agilex_piper", "horizon_wuwen_piper_x",
            "robotwin2_0", "robotwin2_0_piper", "robotwin2_0_ur5_wsg", "robotwin2_0_arx_x5a",
            "robotwin2_0_franka_panda", "robotwin2_clean_2500", "abc130k", "agibot", "droid",
            "egodex", "interna1_arx_lift2", "libero_goal", "libero_object", "libero_spatial",
            "libero_10", "table30v2_ur5", "table30v2_arx5", "table30v2_dos_w1",
            "behavior_manipulation", "behavior_navigation", "rh20t_flexiv", "rh20t_flexiv_v2",
            "rh20t_ur5", "rh20t_ur5_v2", "rh20t_franka", "rh20t_kuka", "rh20t_kuka_v2",
            "robocasa_pretrain", "robocasa_pretrain_mg", "robocasa_target", "robodojo_v21",
            "robomind2_franka_set1", "robomind2_franka_set2", "robomind2_ur01", "robomind2_ur03",
        ))
        self.assertEqual(get_source("horizon_grasp_anything").instruction_groups,
                         ("agilex", "horizon_piper_grasp_anything_2025"))
        self.assertEqual(get_source("robocasa_pretrain_mg").record_filters,
                         (("if_mobile", False), ("if_mimicgen", True)))
        self.assertEqual(get_source("robodojo_v21").representations, ())

    def test_each_pinned_source_has_a_registered_interface(self):
        from juice.dataloader.trajectory.sources import SOURCE_MODULES, SOURCES, get_source

        for name, profile in SOURCES.items():
            with self.subTest(name=name):
                module = importlib.import_module(SOURCE_MODULES[name])
                self.assertEqual(module.__name__, "juice.dataloader.trajectory.registry")
                self.assertIs(get_source(name), profile)
                self.assertEqual(profile.family, source_contract(name)["family"])
                self.assertNotIn(".sources.", module.__name__)
        with self.assertRaises(KeyError):
            get_source("unregistered")

    def test_rh20t_registry_preserves_order_and_options(self):
        from juice.dataloader.trajectory.registry import RH20T_NAMES
        from juice.dataloader.trajectory.sources import get_source

        names = ("rh20t_flexiv", "rh20t_flexiv_v2", "rh20t_ur5", "rh20t_ur5_v2",
                 "rh20t_franka", "rh20t_kuka", "rh20t_kuka_v2")
        self.assertEqual(RH20T_NAMES, names)
        for name in names:
            profile = get_source(name)
            self.assertEqual(profile.family, "rh20t")
            self.assertEqual(profile.options({"dataset_type": "rh20t"}, None),
                             {"family": "rh20t", "setting_type": None,
                              "record_filters": {}, "adapter_version": 1})

    def test_action_selection_excludes_humans_without_changing_historical_registry(self):
        from juice.dataloader.trajectory.sources import action_sources, get_source

        self.assertEqual(len(action_sources()), 53)
        self.assertNotIn("egodex", action_sources())
        self.assertEqual(get_source("egodex").representations, ())
        self.assertEqual(get_source("droid").representations, ("joint", "eef7", "eef8"))
        self.assertEqual(get_source("agibot").representations, ("joint", "eef8"))
        self.assertEqual(get_source("libero_goal").representations, ("eef7", "eef8"))

    def test_all_arm_only_sources_expose_normalized_action_and_observed_state(self):
        from juice.dataloader.trajectory.sources import SOURCES

        names = [name for name, source in SOURCES.items() if source.representations == ("joint", "eef7", "eef8")]
        self.assertEqual(len(names), 43)
        for name in names:
            profile = SOURCES[name]
            native = {
                "name": name, "adapter": "hwm_lmdb",
                "options": {"family": profile.family}, "normalization": profile.native_normalization(),
            }
            for representation in profile.representations:
                with self.subTest(source=name, representation=representation):
                    selected = profile.represent(native, action=representation, state=representation,
                                                 calibration_provenance="source_base_audit_only")
                    for key in ("fields", "scale", "shift"):
                        self.assertEqual(selected["normalization"][key], selected["state_normalization"][key])
                    fields = selected["normalization"]["fields"]
                    self.assertEqual(len(fields), len(set(fields)))

    def test_body_and_control_sources_do_not_invent_normalization(self):
        from juice.dataloader.trajectory.sources import get_source

        for name in ("behavior_manipulation", "libero_goal", "robocasa_pretrain", "egodex"):
            with self.subTest(source=name):
                with self.assertRaisesRegex(ValueError, "normalization|robot action"):
                    get_source(name).native_normalization()

    def test_all_robotwin_stages_support_three_actions_and_matching_state(self):
        from juice.dataloader.trajectory.sources import SOURCES, stage_sources

        self.assertEqual(len(stage_sources("pretrain")), 20)
        self.assertEqual(len(stage_sources("posttrain")), 5)
        for stage in ("pretrain", "posttrain"):
            for name in stage_sources(stage):
                profile = SOURCES[name]
                native = {
                    "version": 1, "name": name, "adapter": "hwm_lmdb",
                    "catalog": "/horizon-bucket/catalog.sqlite", "primary_camera": "top",
                    "splits": {"train": {"patterns": ["/horizon-bucket/packs/*"]}},
                    "options": {"family": profile.family, "setting_type": source_contract(name)["setting"]},
                    "normalization": profile.native_normalization(),
                }
                before = signature(native)
                for representation in ("joint", "eef7", "eef8"):
                    with self.subTest(name=name, representation=representation):
                        selected = profile.represent(
                            native, action=representation, state=representation,
                            calibration_provenance="pinned_source_base_not_world_calibrated")
                        expected = representation_normalization(
                            name, representation, native["normalization"]["semantics"])
                        self.assertEqual(selected["normalization"], expected)
                        self.assertEqual(selected["representations"]["state"], representation)
                        for key in ("fields", "scale", "shift"):
                            self.assertEqual(selected["normalization"][key], selected["state_normalization"][key])
                        self.assertEqual(signature(selected), before)
                        self.assertLessEqual(len(expected["fields"]), 16)
                        self.assertTrue(np.isfinite(expected["scale"]).all())
                self.assertEqual(native["adapter"], "hwm_lmdb")
                self.assertNotIn("representations", native)

    def test_source_options_keep_language_filters_and_robot_identity_separate(self):
        from juice.dataloader.trajectory.sources import get_source

        entry = {"dataset_type": "agilex", "setting_type": "challenge"}
        options = get_source("challenge").options(entry, None)
        self.assertEqual(options["task_name_prefix_map"]["倒水-AH202502130001"], "water_pouring")
        self.assertNotIn("task_name_prefix_map", get_source("challenge_self_collect").options(entry, None))
        entry = {"dataset_type": "agilex"}
        options = get_source("horizon_grasp_anything").options(entry, "/horizon-bucket/data")
        self.assertEqual(options["instruction_paths"], [
            "/horizon-bucket/data/instructions_v2/agilex",
            "/horizon-bucket/data/instructions_v2/horizon_piper_grasp_anything_2025",
        ])
        self.assertNotIn("instruction_paths", get_source("robotwin2_0").options({"dataset_type": "robotwin"}, None))
        with self.assertRaisesRegex(ValueError, "family"):
            get_source("robotwin2_0").options(entry, None)

    @unittest.skipUnless(os.environ.get("UFLOW_RUN_PINNED_URDF_TESTS") == "1", "requires pinned HWM URDF assets")
    @unittest.skipUnless(importlib.util.find_spec("pytorch_kinematics"), "optional FK dependencies")
    def test_extended_sources_load_windows_and_independent_state(self):
        from juice.dataloader.trajectory.common.representation import HWMRepresentationAdapter
        from juice.dataloader.trajectory.common.schema import EpisodeWindow
        from juice.dataloader.trajectory.sources import SOURCES
        from tests.helpers.trajectories import write_hwm_pack

        names = [name for name, source in SOURCES.items()
                 if source.representations == ("joint", "eef7", "eef8") and source.stage is None]
        names.append("agibot")
        for name in names:
            profile = SOURCES[name]
            contract = source_contract(name)
            width = len(contract["joint_min_max"]) - (1 if profile.family == "droid" else 0)
            with tempfile.TemporaryDirectory() as temporary:
                pack = Path(temporary) / "train" / "pack"
                write_hwm_pack(pack, profile.family, width=width, shard_size=4)
                native = {"name": name, "adapter": "hwm_lmdb", "split": "train",
                          "paths": [str(pack)], "max_episodes": 1,
                          "options": {"family": profile.family, "setting_type": contract["setting"]},
                          "normalization": profile.native_normalization()}
                for representation in profile.representations:
                    with self.subTest(source=name, representation=representation):
                        source = profile.represent(native, action=representation, state=representation,
                                                   calibration_provenance="synthetic_only")
                        adapter = HWMRepresentationAdapter()
                        try:
                            reference = adapter.discover(source)[0]
                            episode = adapter.read_episode(reference)
                            self.assertEqual(episode.action_targets.shape[1], len(source["normalization"]["fields"]))
                            expected = EpisodeWindow.from_episode(episode, (1, 3, -1))
                            actual = adapter.read_window(reference, (1, 3, -1), anchor=0)
                            np.testing.assert_array_equal(actual.action_targets, expected.action_targets)
                            np.testing.assert_array_equal(actual.action_valid, expected.action_valid)
                            state, valid = adapter.read_state(reference, 2)
                            np.testing.assert_array_equal(state, episode.observations["robot/state"][2])
                            np.testing.assert_array_equal(valid, episode.observations["robot/state_valid"][2])
                            self.assertTrue(valid.all())
                            if profile.family == "droid":
                                self.assertFalse(episode.action_valid[2].any())
                            if representation == "joint" and profile.family in ("abc130k", "interna1"):
                                grips = episode.metadata["gripper_indices"]
                                self.assertFalse(np.array_equal(state[grips], episode.action_targets[2, grips]))
                            if name == "droid":
                                from scripts.data.trajectory.check_sources import check_representation

                                report = check_representation(profile, native, reference, representation)
                                self.assertEqual(report["status"], "passed")
                                self.assertEqual(len(report["tasks"]), 5)
                        finally:
                            adapter.close()


if __name__ == "__main__":
    unittest.main()
