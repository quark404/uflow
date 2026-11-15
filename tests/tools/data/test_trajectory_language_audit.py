import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import lmdb
import yaml

from scripts.data.trajectory.audit_language import audit, describe_annotation, episode_fields, metadata_language_fields
from juice.dataloader.trajectory.common.hwm import HWMTrajectoryAdapter
from juice.dataloader.trajectory.common.schema import EpisodeRef, make_adapter
from tests.helpers.trajectories import write_hwm_pack


class LanguageAuditTest(unittest.TestCase):
    def test_instruction_variants_are_not_frame_labels_even_when_lengths_match(self):
        result = describe_annotation(["pick", "grasp", "take"], 3, "meta/instructions")
        self.assertEqual(result["kind"], "instruction_variants")

    def test_dense_text_alignment_and_blank_filtering(self):
        result = describe_annotation(["", "blank", "pick", "pick", "place", "None"], 6,
                                     "external:/instructions_v2::episode/subtask")
        self.assertEqual(result["kind"], "per_step_text")
        self.assertEqual(result["nonempty_items"], 3)
        self.assertEqual(result["distinct_nonempty_runs"], 2)
        self.assertEqual(result["examples"][0]["step"], 2)
        self.assertEqual(describe_annotation(["pick", "place"], 6, "meta_data.subtask")["kind"],
                         "text_list_without_matching_timeline")
        self.assertFalse(describe_annotation(["", "null"], 2, "subtask")["nonempty"])

    def test_endpoint_tags_preserve_boundary_ambiguity_and_detect_out_of_range(self):
        result = describe_annotation([(2, "blank"), (5, ["pick", "grasp"])], 6, "subtask")
        self.assertEqual(result["kind"], "end_step_tags")
        self.assertEqual(result["nonempty_segments"], 1)
        self.assertTrue(result["endpoints_within_retained_length"])
        self.assertEqual(result["endpoint_convention"], "unresolved_do_not_expand_to_frames_yet")
        self.assertEqual(result["examples"][0]["text_variants"], 2)
        self.assertFalse(describe_annotation([(12, "pick"), (9, "place")], 6, "subtask")["strictly_increasing"])
        self.assertFalse(describe_annotation([(12, "pick")], 6, "subtask")["endpoints_within_retained_length"])

    def test_original_frame_annotations_are_not_silently_rescaled(self):
        entries = [{"start_frame": 0, "end_frame": 736, "action_text": "open fridge", "skill": "Open"},
                   {"start_frame": 736, "end_frame": 803, "action_text": "move forward", "skill": "Move"}]
        result = describe_annotation(entries, 493, "meta_data.task_info.label_info.action_config")
        self.assertEqual(result["kind"], "frame_intervals")
        self.assertFalse(result["intervals_within_retained_length"])
        self.assertEqual(result["max_end"], 803)
        self.assertEqual(result["examples"][1]["start"], 736)
        self.assertNotIn("language_target_ready", result)

    def test_nested_fields_empty_annotations_and_clip_scalar(self):
        fields = metadata_language_fields({"task_info": {"label_info": {"action_config": []}},
                                           "instruction": "global goal", "joint_positions": [1, 2]})
        self.assertEqual(set(fields), {"meta_data.task_info.label_info.action_config", "meta_data.instruction"})
        self.assertFalse(describe_annotation([], 100, "subtask_annotations")["nonempty"])
        self.assertEqual(describe_annotation("pick up cup", 100, "skill_text")["kind"], "scalar_text")

    def test_audit_uses_metadata_only_and_does_not_enable_language_tasks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pack = root / "train" / "clip"
            write_hwm_pack(pack, "behavior", identity="clip")
            with lmdb.open(str(pack / "meta")) as environment:
                with environment.begin(write=True) as transaction:
                    transaction.put(b"clip/subtask_text", pickle.dumps("pick up and place cup"))
                    transaction.put(b"clip/skill_text", pickle.dumps("pick up cup"))
                    transaction.put(b"clip/subtask_annotations", pickle.dumps([]))
            inventory = {"sources": {"behavior": {"dataset_type": "behavior", "path_patterns": [str(pack)]}}}
            (root / "inventory.json").write_text(json.dumps(inventory))
            config = root / "collection.yaml"
            config.write_text(yaml.safe_dump({"version": 1, "kind": "collection", "inventory": "inventory.json",
                                              "catalog_root": str(root / "catalogs")}))
            evidence = root / "evidence.json"
            evidence.write_text(json.dumps({"sources": {"behavior": {"episodes": [{"pack": str(pack), "uuid": "clip"}]}}}))
            with patch.object(HWMTrajectoryAdapter, "read_image", side_effect=AssertionError("image read")), \
                 patch.object(HWMTrajectoryAdapter, "read_episode", side_effect=AssertionError("action read")):
                report = audit(config, evidence, root / "report.json", 1)
            self.assertEqual(report["summary"]["statuses"], {"complete": 1})
            episode = report["sources"]["behavior"]["episodes"][0]
            self.assertTrue(episode["has_clip_level_subtask"])
            self.assertFalse(episode["has_temporal_text_candidate"])
            self.assertFalse(episode["language_target_ready"])
            self.assertFalse(report["language_tasks_enabled"])
            self.assertFalse(report["actions_loaded"])
            incomplete = audit(config, evidence, root / "short.json", 2)
            self.assertEqual(incomplete["summary"]["statuses"], {"incomplete": 1})
            source = {"adapter": "hwm_lmdb", "options": {"family": "behavior"}, "primary_camera": "top"}
            adapter = make_adapter("hwm_lmdb", source)
            try:
                reference = EpisodeRef("behavior", "train", str(pack), "0", "clip", "pick object", 6)
                self.assertTrue(episode_fields(adapter, reference, max_keys=1)["meta_key_scan_truncated"])
            finally:
                adapter.close()


if __name__ == "__main__":
    unittest.main()
