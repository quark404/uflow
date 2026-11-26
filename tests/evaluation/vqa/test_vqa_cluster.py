"""VQA cluster dry runs, node synchronization and sweeps. Last modified: 2026-11-25."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from PIL import Image
from safetensors.torch import save_file
import torch

from evaluation.vqa import submit
from evaluation.vqa.core import cluster, runner, sweep
from evaluation.vqa.core.manifest import bundle_profile, dataset
from evaluation.vqa.core.registry import get_benchmark
from tests.evaluation.vqa.test_vqa_campaign import FixturePolicy


class FixtureTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.inputs = self.root / "robot_lab"
        self.inputs.mkdir()
        self.output = self.root / "job-data"
        self.output.mkdir()
        Image.new("RGB", (4, 4)).save(self.inputs / "sample.png")
        probe = self.inputs / "probes" / "ai2d"
        items = [{"question_id": index, "image_id": index, "question": "Color?",
                  "image_file": "sample.png", "answer_letter": "A", "options": ["red", "blue"],
                  "n_options": 2} for index in range(7)]
        runner.atomic_write(probe / "probe_shard0.json", {"items": items})
        runner.atomic_write(probe / "drops.json", {"funnel": {"kept": len(items), "dropped": 0}})
        config = {"text_canvas": 128, "qa_answer_window": 12, "image_space": "siglip2"}
        self.checkpoint = self.inputs / "checkpoint_000005.pt"
        torch.save({"architecture": {"action_dim": 0}, "config": config,
                    "ema_fast": {"fixture": torch.zeros(1)}}, self.checkpoint)
        (self.inputs / "config.json").write_text("{}")
        save_file({"fixture": torch.zeros(1)}, self.inputs / "model.safetensors")
        self.profile = runner.load_profile(checkpoint=str(self.checkpoint), device="cpu", batch=2, bench="ai2d",
                                           probe_root=str(self.inputs / "probes"), image_root=str(self.inputs))
        self.profile["config"].update({field: str(self.inputs) for field in ("vision_dir", "t5_dir", "text_head")})
        self.tokenizer = mock.Mock(side_effect=lambda texts, **kwargs: {"input_ids": [[2] * 5 for _ in texts]})

    def dry_run(self, *args, profile=None, mirror=False):
        profile = profile or self.profile
        profile = {**profile, "config": {**profile["config"], "device": "cuda"}}
        inspection = ["--job-data-mirror", str(self.output)] if mirror else []
        with mock.patch.object(submit, "BUCKETS", (self.inputs,)), \
                mock.patch.object(submit, "snapshot", return_value={"git_head": "fixture",
                                                                  "source_mode": "git_archive"}), \
                mock.patch.object(submit, "load_entries", return_value={"five": profile}), \
                mock.patch.object(submit, "execute") as execute, \
                mock.patch("evaluation.vqa.core.probes.local_tokenizer", return_value=self.tokenizer), \
                mock.patch("torch.cuda.device_count", side_effect=AssertionError("dry-run must not probe GPUs")), \
                mock.patch("builtins.print"):
            submit.main(["--dry-run", "--run-name", "fixture", "--directory", str(self.root / "operations"),
                         *inspection, *args])
        execute.assert_not_called()
        return runner.read_json(self.root / "operations/accepted_job.json")

    def test_strict_preflight_writes_only_a_dry_run_receipt_and_reports_idle_ranks(self):
        mount = self.root / "missing-job-data"
        with mock.patch.object(submit, "JOB_DATA", mount):
            result = self.dry_run("--queue", "5090", "--nodes", "2", "--gpus-per-node", "4", "--chunk-size", "2")
        self.assertEqual(result["status"], "dry_run_passed")
        self.assertEqual(result["image"], "docker.hobot.cc/imagesys/starvla-robotwin:20260806")
        self.assertEqual(result["output_inspection"], "cluster_startup")
        self.assertFalse(result["submitted"])
        self.assertEqual(result["reports"]["five"]["chunks_per_rank"], [1, 1, 1, 1, 0, 0, 0, 0])
        self.assertEqual(result["reports"]["five"]["idle_ranks"], [4, 5, 6, 7])
        self.assertFalse(mount.exists())
        encoded = json.dumps(result).lower()
        for forbidden in ("job_id", "credential", "password", "token", "download", "https://"):
            self.assertNotIn(forbidden, encoded)
        launcher = self.root / "operations/source/vqa_bundle/launch.sh"
        self.assertIn("vqa_bundle/cluster_entry.py", launcher.read_text())
        self.assertTrue((launcher.parent / "cluster_entry.py").is_file())
        manifest = runner.read_json(launcher.parent / "manifest.json")
        command = manifest["aidi_command"][0]
        result = subprocess.check_output(["bash", "-c", f'MACHINE_RANK=1; {command}; bash -c \'echo "$NODE_RANK"\''],
                                         env={"PATH": os.environ["PATH"]}, text=True)
        self.assertEqual(result.strip(), "1")

    def test_5090_image_default_and_override(self):
        for queue in ("5090-bj", "project-5090-horizon-labs-aidc"):
            with self.subTest(queue=queue):
                self.assertEqual(submit.resources(queue, 1, 1)[1],
                                 "docker.hobot.cc/imagesys/starvla-robotwin:20260806")
                override = "registry.example/eval:custom"
                self.assertEqual(submit.resources(queue, 1, 1, image=override)[1], override)

    def test_rejects_output_collision_and_invalid_topology(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            self.dry_run("--nodes", "0")
        (self.output / "uflow/vqa/fixture").mkdir(parents=True)
        with self.assertRaisesRegex(FileExistsError, "already exists"):
            self.dry_run(mirror=True)

    def test_cluster_checks_storage_before_launching_and_never_touches_existing_output(self):
        from evaluation.vqa import cluster_entry

        mount = self.root / "runtime-job-data"
        destination = mount / "uflow/vqa/fixture"
        manifest_path = self.root / "manifest.json"
        runner.atomic_write(manifest_path, {"output_path": str(destination), "resume": False,
                                           "topology": cluster.topology(1, 8), "attempt_id": "1" * 32})
        with mock.patch.object(cluster_entry, "JOB_DATA", mount), \
                mock.patch.object(cluster, "launch") as launch:
            with self.assertRaisesRegex(FileNotFoundError, "mount"):
                cluster_entry.launch(manifest_path)
            self.assertFalse(mount.exists())
            launch.assert_not_called()
            mount.mkdir()
            cluster_entry.launch(manifest_path)
            self.assertTrue(destination.is_dir())
            launch.assert_called_once_with(manifest_path)
            (destination / "keep").touch()
            launch.reset_mock()
            with self.assertRaisesRegex(FileExistsError, "already exists"):
                cluster_entry.launch(manifest_path)
            self.assertEqual(list(destination.iterdir()), [destination / "keep"])
            launch.assert_not_called()

    def test_cluster_peer_waits_for_current_attempt_before_writing(self):
        from evaluation.vqa import cluster_entry

        destination = self.output / "uflow/vqa/fixture"
        manifest_path = self.root / "manifest.json"
        attempt = "1" * 32
        runner.atomic_write(manifest_path, {"output_path": str(destination), "resume": False,
                                           "topology": cluster.topology(2, 4), "attempt_id": attempt})
        with mock.patch.object(cluster_entry, "JOB_DATA", self.output), \
                mock.patch.dict(os.environ, {"NODE_RANK": "1"}, clear=True), \
                mock.patch.object(runner, "wait_for_plan", side_effect=TimeoutError) as wait, \
                mock.patch.object(cluster, "launch") as launch:
            with self.assertRaises(TimeoutError):
                cluster_entry.launch(manifest_path)
            self.assertEqual(wait.call_args.args[0], destination / "nodes" / attempt / "ready.json")
            self.assertFalse(destination.exists())
            launch.assert_not_called()

    def test_rejects_missing_checkpoint(self):
        self.checkpoint.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "checkpoint_000005"):
            self.dry_run()

    def test_rejects_missing_weight_variant(self):
        config = {**self.profile["config"], "weights": "ema"}
        with self.assertRaisesRegex(ValueError, "missing ema weights"):
            self.dry_run(profile={**self.profile, "config": config})

    def test_rejects_missing_probe(self):
        self.profile["probe_root"] = str(self.root / "missing")
        with self.assertRaisesRegex(FileNotFoundError, "no probes"):
            self.dry_run()

    def test_rejects_legacy_overlength_before_launch(self):
        self.profile["config"]["canvas_policy"] = "legacy_128"
        self.tokenizer.side_effect = lambda texts, **options: {"input_ids": [[2] * 140 for _ in texts]}
        with self.assertRaisesRegex(ValueError, "required_canvas"):
            self.dry_run()

    def test_local_probe_bundle_preserves_context_mask_scoring(self):
        source = self.root / "probes"
        bench = source / "robospatial_home"
        bench.mkdir(parents=True)
        Image.new("RGB", (4, 4)).save(bench / "question.png")
        Image.new("L", (4, 4), 255).save(bench / "mask.png")
        example = {"question_id": 1, "question": "Where can it go?", "category": "context",
                   "image_file": "robospatial_home/question.png", "mask_file": str(bench / "mask.png")}
        runner.atomic_write(bench / "probe_shard0.json", {"items": [example]})
        runner.atomic_write(bench / "BUILD_COMPLETED.json", {})
        runner.atomic_write(bench / "drops.json", {"funnel": {"kept": 1, "dropped": 0}})
        self.profile.update(benchmarks=["robospatial_home"], new_probe_root=str(source))
        bundle = self.root / "vqa_bundle"
        with mock.patch.object(submit, "BUCKETS", (self.inputs,)):
            portable = submit.portable_entries({"five": self.profile}, bundle, stage_local=True, allow_jfs=False)
            resolved = cluster.resolved_entries(portable, bundle)["five"]
            moved = bundle.rename(self.root / "other_node_bundle")
            data = dataset(bundle_profile(resolved, moved), "robospatial_home")
            submit.verify_media({"robospatial_home": data}, moved.resolve(), False)
        item = data["items"][0]
        self.assertFalse(Path(item["mask_file"]).is_absolute())
        self.assertEqual(get_benchmark("robospatial_home").score_prediction("[(0.5, 0.5)]", item, data), (1., "ok"))

    def test_sweep_reuses_models_components_and_keeps_resume_outputs_isolated(self):
        second = self.inputs / "checkpoint_000010.pt"
        second.write_bytes(self.checkpoint.read_bytes())
        entries = {"five": self.profile, "ten": {**self.profile, "config": {**self.profile["config"],
                                                                           "checkpoint": str(second)}}}
        destination = self.root / "sweep"
        launched, loaded = [], []

        def inline(attempt, workers, config, command_for, check_failed):
            for rank, device in workers:
                command = command_for(rank, device)
                launched.append((rank, command))
                sweep.sweep_worker(runner.read_json(Path(command[-3])), rank, device)

        def load_policy(profile, device, *, frozen_components):
            components = (frozen_components.text(128), frozen_components.vision("siglip2"),
                          frozen_components.head(profile["config"]["text_head"]))
            loaded.append((profile["config"]["checkpoint"], components))
            return FixturePolicy()

        with mock.patch.object(runner, "launch_residents", side_effect=inline), \
                mock.patch.object(runner, "load_policy", side_effect=load_policy), \
                mock.patch("evaluation.vqa.core.probes.local_tokenizer", return_value=self.tokenizer) as tokenizer, \
                mock.patch("juice.model.representations.T5TextEncoder", return_value=torch.nn.Identity()) as text, \
                mock.patch("juice.model.representations.build_image_encoder",
                           return_value=torch.nn.Identity()) as vision, \
                mock.patch("juice.model.heads.ParallelTextHead.from_folder",
                           return_value=torch.nn.Identity()) as head, mock.patch("builtins.print"):
            sweep.run_sweep(entries, destination, chunk_size=2)
            self.assertEqual(len(launched), 1)
            self.assertEqual([path for path, _ in loaded], [str(self.checkpoint), str(second)])
            self.assertEqual(loaded[0][1], loaded[1][1])
            for loader in (tokenizer, text, vision, head):
                loader.assert_called_once()
            marker = destination / "five/COMPLETED.json"
            original_mtime = marker.stat().st_mtime_ns
            (destination / "ten/COMPLETED.json").unlink()
            runner.chunk_path(destination / "ten", 0).unlink()
            sweep.run_sweep(entries, destination, chunk_size=2, resume=True)
            self.assertEqual([path for path, _ in loaded], [str(self.checkpoint), str(second), str(second)])
            self.assertEqual(marker.stat().st_mtime_ns, original_mtime)
        result = runner.read_json(destination / "sweep_summary.json")
        self.assertEqual(list(result["checkpoints"]), ["five", "ten"])
        self.assertTrue(result["protocols_match"])
        self.assertEqual(result["checkpoints"]["five"]["benchmarks"], result["checkpoints"]["ten"]["benchmarks"])
        self.assertIn("| ten |", (destination / "sweep_summary.md").read_text())

    def test_checkpoint_file_paths_and_duplicate_labels(self):
        manifest = self.root / "checkpoints.json"
        runner.atomic_write(manifest, ["five=robot_lab/checkpoint_000005.pt", "other.pt"])
        specs = sweep.checkpoint_specs(None, manifest)
        self.assertEqual(specs, [("five", str(self.checkpoint)), (None, str(self.root / "other.pt"))])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            sweep.profile_entries([specs[0]] * 2, lambda _: self.profile)


class TopologyTest(unittest.TestCase):
    def test_rank_mapping_in_single_and_multi_node_launches(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for nodes, cards in ((1, 2), (1, 8), (2, 4)):
                spec = submit.resources("H20", nodes, cards)[2]
                rank = nodes - 1
                attempt = f"{cards:032x}"
                manifest = root / "manifest.json"
                runner.atomic_write(manifest, {"topology": spec, "attempt_id": attempt, "output_path": str(root),
                                               "wall_minutes": 1, "resume": False, "chunk_size": 128,
                                               "entries": {}, "protocols": {}})
                with mock.patch.object(sweep, "run_sweep") as infer, mock.patch.object(sweep, "score_sweep") as score:
                    cluster.launch(manifest, environment={"MACHINE_RANK": str(rank), "WORLD_SIZE": str(nodes * cards)})
                call = infer.call_args.kwargs
                self.assertEqual((call["num_nodes"], call["node_rank"], call["expected_gpus"], call["gpus"]),
                                 (nodes, rank, cards, "auto"))
                self.assertEqual(call["stage"], "infer" if nodes > 1 else "all")
                if nodes > 1:
                    self.assertTrue((root / "nodes" / attempt / "node_1.done.json").is_file())
                    with mock.patch.object(sweep, "run_sweep"), mock.patch.object(sweep, "score_sweep") as score:
                        cluster.launch(manifest, environment={"NODE_RANK": "0", "WORLD_SIZE": "2"})
                    score.assert_called_once_with(root)
                else:
                    score.assert_not_called()
            with self.assertRaisesRegex(ValueError, "WORLD_SIZE"):
                cluster.cluster_rank(cluster.topology(2, 4), {"NODE_RANK": "0", "WORLD_SIZE": "4"})

    def test_rank_zero_does_not_wait_after_another_node_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            attempt = "c" * 32
            manifest = root / "manifest.json"
            runner.atomic_write(manifest, {"topology": cluster.topology(2, 4), "attempt_id": attempt,
                                           "output_path": str(root), "wall_minutes": 1, "resume": False,
                                           "chunk_size": 128, "entries": {}, "protocols": {}})
            markers = root / "nodes" / attempt
            with mock.patch.object(sweep, "run_sweep", side_effect=RuntimeError("worker died")), \
                    self.assertRaisesRegex(RuntimeError, "worker died"):
                cluster.launch(manifest, environment={"GROUP_RANK": "1"})
            self.assertEqual(runner.read_json(markers / "node_1.failed.json"), {"attempt_id": attempt, "node_rank": 1})
            with mock.patch.object(sweep, "run_sweep"), mock.patch.object(sweep, "score_sweep") as score, \
                    mock.patch.object(cluster.time, "sleep") as sleep, \
                    self.assertRaisesRegex(RuntimeError, "node 1 failed"):
                cluster.launch(manifest, environment={"GROUP_RANK": "0"})
            sleep.assert_not_called()
            score.assert_not_called()
