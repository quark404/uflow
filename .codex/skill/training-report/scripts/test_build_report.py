"""Cluster report scope, stale snapshot and normalization regression tests."""

import json
from pathlib import Path
import tempfile
import unittest

from build_report import analyze_cluster, describe_data, report_catalog, terminal_summary


class ClusterReportTests(unittest.TestCase):
    def setUp(self):
        self.records = [{
            "step": index * 100, "loss_V": 1 / index, "loss_L": 0.2 / index,
            "loss_A": 0.5 / index, "loss": 1.55 / index,
            "loss_A_native": 1 / index, "loss_A_padding": 0.1 / index, "grad_norm": 2 / index,
        } for index in range(1, 51)]
        self.config = {"lambda_img": 1, "lambda_txt": 0.25, "lambda_action": 1,
                       "batch_size": 384, "warmup_steps": 100}
        self.observation = {"checked_at": "2026-11-02T06:36:21+00:00", "job_id": "cluster-test",
                            "status": "Running", "last_step_in_snapshot": 5000,
                            "events": [{"event": "training_ready", "world_size": 48, "global_batch_size": 384}]}

    def test_analysis_is_cluster_only_and_preserves_observation_time(self):
        result = analyze_cluster(self.records, self.config, self.observation, 20)
        self.assertEqual(result["run_scope"], "cluster_only")
        self.assertEqual(result["observed_at"], self.observation["checked_at"])
        self.assertEqual(result["early_late"]["late"]["step_range"], [3100, 5000])
        self.assertTrue(result["early_late"]["disjoint_full_windows"])
        self.assertNotIn("local", result)

    def test_wrong_batch_stale_snapshot_and_bad_loss_identity_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "batch"):
            analyze_cluster(self.records, self.config | {"batch_size": 32}, self.observation, 20)
        with self.assertRaisesRegex(ValueError, "disagree"):
            analyze_cluster(self.records, self.config, self.observation | {"last_step_in_snapshot": 5100}, 20)
        self.records[-1]["loss"] = 100
        with self.assertRaisesRegex(ValueError, "identity"):
            analyze_cluster(self.records, self.config, self.observation, 20)

    def test_short_logs_and_nonfinite_data_do_not_get_clean_health_claim(self):
        with self.assertRaisesRegex(ValueError, "disjoint"):
            analyze_cluster(self.records[:30], self.config, self.observation, 20)
        self.records[-1]["grad_norm"] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            analyze_cluster(self.records, self.config, self.observation, 20)

    def test_terminal_result_matches_metrics_and_controls_completed_budget(self):
        finished = {"event": "training_finished", "step": 5000, "reason": "num_steps", "elapsed_seconds": 10000}
        observation = self.observation | {
            "status": "Succeeded", "training_result": finished,
            "finished_at_utc": "2026-11-02T16:26:46+00:00", "platform_runtime_seconds": 11000,
            "events": [self.observation["events"][0] | {"initialization_seconds": 100}, finished]}
        config = self.config | {"num_steps": 5000}
        result = analyze_cluster(self.records, config, observation, 20)
        self.assertTrue(result["completed_budget"])
        self.assertAlmostEqual(result["training_loop_seconds_per_step"], 1.98)
        text = terminal_summary(observation, result)
        self.assertIn("2026-11-03 00:26:46", text)
        self.assertIn("num_steps", text)
        self.assertIn("不再估算", text)
        larger_budget = analyze_cluster(self.records, config | {"num_steps": 6000}, observation, 20)
        self.assertFalse(larger_budget["completed_budget"])
        stopped = analyze_cluster(self.records, config, observation | {
            "status": "Stopped", "training_result": finished | {"reason": "stop_file"}}, 20)
        self.assertFalse(stopped["completed_budget"])
        for override in ({"step": 4900}, {"elapsed_seconds": float("nan")}, {"elapsed_seconds": 50}):
            with self.assertRaisesRegex(ValueError, "Terminal"):
                analyze_cluster(self.records, config, observation | {"training_result": finished | override}, 20)

    def test_grouped_registry_expands_locations_and_preserves_legacy_sources(self):
        registry = {"version": 2, "datasets": {
            "sat": {
                "locations": {"bucket": "/horizon-bucket/robot_lab/sat", "jfs": "/jfs-public/sat"},
                "reader": {"adapter": "lmdb_vqa", "source": "sat"},
                "partitions": {"images_01/train": {
                    "path": "images_01/vqa",
                    "names": {"bucket": "bucket_sat_train", "jfs": "jfs_sat_train"},
                    "reader": {"split": "train", "usage": "train"}}}},
            "cambrian10m": {"usage": "not_selected"},
        }}
        catalog = report_catalog(registry)
        self.assertEqual(set(catalog), {"bucket_sat_train", "jfs_sat_train"})
        self.assertEqual(catalog["bucket_sat_train"]["root"], "/horizon-bucket/robot_lab/sat/images_01/vqa")
        self.assertEqual(catalog["jfs_sat_train"]["split"], "train")
        legacy = {"version": 1, "datasets": catalog}
        self.assertEqual(report_catalog(legacy), catalog)
        partition = registry["datasets"]["sat"]["partitions"]["images_01/train"]
        partition["path"] = "../../outside"
        with self.assertRaisesRegex(ValueError, "escapes"):
            report_catalog(registry)
        partition["path"] = "."
        partition["names"]["jfs"] = "bucket_sat_train"
        with self.assertRaisesRegex(ValueError, "repeats"):
            report_catalog(registry)
        with self.assertRaisesRegex(ValueError, "version"):
            report_catalog({"version": 3, "datasets": {}})

    def test_dataset_description_uses_same_run_observations_and_frozen_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data/tasks").mkdir(parents=True)
            (root / "data/catalog.json").write_text(json.dumps({"datasets": {
                name: {"source": name, "root": f"/horizon-bucket/robot_lab2/{name}", "split": "train"}
                for name in ("source_a", "source_b")}}))
            (root / "data/tasks/full.yaml").write_text("episode_config: ../episodes.yaml\ncameras: [top]\nimage_size: 224\n")
            (root / "data/episodes.yaml").write_text(
                "splits: {train: /horizon-bucket/robot_lab2/abc/train}\n"
                "catalog: /horizon-bucket/robot_lab/catalog.sqlite\n"
                "annotations: {root: /horizon-bucket/robot_lab/annotations}\n")
            config = {"dataset_info_path": "data/catalog.json", "trajectory_config": "data/tasks/full.yaml",
                      "train_datasets": ["source_a", "source_b"], "vqa_source_weights": [1, 1],
                      "text_canvas": 128, "qa_answer_window": 32, "image_size": 224,
                      "action_horizon": 16, "action_normalization": "hwm_affine", "action_dim": 32,
                      "num_steps": 40000, "batch_size": 384}
            observation = {"checked_at": "2026-11-02T06:49:38Z", "vqa_sources": [
                {"dataset": "source_a", "selected": 2, "source_questions": 3, "complete_scan": True},
                {"dataset": "source_b", "selected": 4, "source_questions": 5, "complete_scan": True}],
                "trajectory_summary": {"episodes": 9, "candidate_tasks": 12}}
            section, paths = describe_data(config, root, observation)
            self.assertIn("6条问答", section)
            self.assertIn("9条episode", section)
            self.assertIn("15,360,000次", section)
            self.assertIn("source_a/train", section)
            self.assertIn("2源VQA", section)
            self.assertEqual(len(paths), 6)
            without_observation, _ = describe_data(config, root)
            self.assertNotIn("6条问答", without_observation)
            self.assertNotIn("[E8", without_observation)
            (root / "data/catalog.json").write_text(json.dumps({"version": 2, "datasets": {
                name: {"locations": {"bucket": f"/horizon-bucket/robot_lab2/{name}"},
                       "reader": {"source": name},
                       "partitions": {"train": {"names": {"bucket": name}, "reader": {"split": "train"}}}}
                for name in ("source_a", "source_b")}}))
            grouped_section, grouped_paths = describe_data(config, root, observation)
            self.assertEqual(grouped_section, section)
            self.assertEqual(grouped_paths, paths)
            observation["vqa_sources"].pop()
            with self.assertRaisesRegex(ValueError, "sources do not match"):
                describe_data(config, root, observation)


if __name__ == "__main__":
    unittest.main()
