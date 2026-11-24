"""VQA resident workers, strict receipts and paired statistics. Last modified: 2026-11-24."""

import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock

from PIL import Image
import torch

from evaluation.vqa import run
from evaluation.vqa.analysis.compare import compare, main as compare_main
from evaluation.vqa.core import runner
from juice.model.pipeline import SHORT_ANSWER
from juice.model.sampling import _noise


class FixturePolicy:
    def __init__(self):
        self.generator = torch.Generator()
        self.vqa_metadata = {"cfg_scale": 3., "protocol": "juice_pre_joint_qa_v1",
                             "text_canvas": 128, "answer_window": 12}

    def answer(self, images, questions, *, diagnostics, question_seeds, eval_text_canvas=None):
        canvas = eval_text_canvas or 128
        generators = [torch.Generator().manual_seed(seed) for seed in question_seeds]
        noise = _noise((len(questions), canvas, 2), 1., generators, "cpu")
        answers = []
        for question, sample in zip(questions, noise):
            diagnostics.append({"noise": sample.tolist(), "prompt": question})
            answers.append("B" if sample[0, 0] > 0 else "A")
        return answers


class CampaignTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        Image.new("RGB", (4, 4)).save(self.root / "sample.png")
        self.names = ["ai2d", "vqav2_n1000"]
        for name in self.names:
            directory = self.root / "probes" / name
            directory.mkdir(parents=True)
            items = [{"question_id": index, "image_id": index // 2, "question": f"Color? {SHORT_ANSWER}",
                      "image_file": "sample.png", "answer_letter": "B", "options": ["red", "blue"],
                      "n_options": 2, "category": "color"} for index in range(13)]
            for shard, part in zip((0, 3, 11), (items[:3], items[3:9], items[9:])):
                runner.atomic_write(directory / f"probe_shard{shard}.json", {"items": part})
            runner.atomic_write(directory / "drops.json", {"funnel": {"kept": len(items), "dropped": 1},
                                                          "drops": [{"question_id": 88}]})
            if name == "vqav2_n1000":
                runner.atomic_write(directory / "annotations.json", {"annotations": [
                    {"question_id": index, "answer_type": "other", "answers": [{"answer": "B"}] * 10}
                    for index in range(len(items))]})
        checkpoint = self.root / "tiny.pt"
        torch.save({"architecture": {"action_dim": 0}, "config": {"text_canvas": 128, "qa_answer_window": 12},
                    "ema_fast": {"fixture": torch.zeros(1)}}, checkpoint)
        (self.root / "config.json").touch()
        (self.root / "model.safetensors").touch()
        self.profile = runner.load_profile(checkpoint=str(checkpoint), result_root=self.root,
                                           probe_root=str(self.root / "probes"), image_root=str(self.root),
                                           bench=",".join(self.names), device="cpu")
        self.profile["config"].update({field: str(self.root) for field in ("text_head", "vision_dir", "t5_dir")})
        self.seen = []

    def launch_inline(self, root, attempt, ranks, devices, batch, config):
        self.seen.extend(ranks)
        for rank, device in reversed(list(zip(ranks, devices))):
            runner.worker(root, attempt / "plan.json", rank, device, batch)

    def execute(self, name, workers, batch, *, canvas_policy="bucket", **options):
        profile = {**self.profile, "config": {**self.profile["config"], "batch": batch}}
        profile["config"]["canvas_policy"] = canvas_policy

        def tokenizer(texts, *, add_special_tokens, truncation, verbose):
            self.assertFalse(add_special_tokens)
            self.assertFalse(truncation)
            lengths = [int(match[1]) if (match := re.search(r"TOKENS=(\d+)", text)) else len(text.split())
                       for text in texts]
            return {"input_ids": [[2] * length for length in lengths]}

        with mock.patch.object(runner, "local_devices", return_value=["cpu"] * workers), \
                mock.patch.object(runner, "launch_workers", side_effect=self.launch_inline), \
                mock.patch.object(runner, "load_policy", side_effect=lambda *args: FixturePolicy()) as loader, \
                mock.patch("evaluation.vqa.core.probes.local_tokenizer", return_value=tokenizer), \
                mock.patch("builtins.print"):
            result = runner.run_profile(profile, run_dir=self.root / name, chunk_size=3, **options)
        self.assertEqual(loader.call_count, len(set(self.seen)))
        self.seen.clear()
        return result

    def artifacts(self, run_dir):
        paths = [run_dir / "summary.json", *sorted((run_dir / "chunks").glob("*.json")),
                 *sorted((run_dir / "records").glob("*.jsonl"))]
        return {str(path.relative_to(run_dir)): path.read_bytes() for path in paths}

    def test_one_worker_matches_four_workers_at_fixed_batch(self):
        serial = self.execute("serial", 1, 2)
        parallel = self.execute("parallel", 4, 2)
        self.assertEqual(self.artifacts(serial), self.artifacts(parallel))
        first = runner.read_json(runner.chunk_path(parallel, 0))["rows"][0]
        second = runner.read_json(runner.chunk_path(parallel, 5))["rows"][0]
        self.assertNotEqual(first["noise"], second["noise"])
        self.assertEqual(first["prompt"], f"Color? {SHORT_ANSWER}")
        self.assertEqual(second["prompt"], "Color?")
        run_doc = runner.read_json(parallel / "run.json")
        self.assertEqual(run_doc["model_identity"]["architecture_mode"], "joint_qa")
        self.assertEqual(run_doc["eval_identity"]["ai2d"]["cfg_scale"], 3.)
        record = json.loads((parallel / "records/vqav2_n1000.jsonl").read_text().splitlines()[0])
        self.assertIsNone(record["correct"])
        self.assertEqual(record["group_id"], 0)
        choices = [json.loads(line) for line in (parallel / "records/ai2d.jsonl").read_text().splitlines()]
        self.assertEqual(choices[0]["group_id"], "sample.png")
        self.assertEqual(choices[-1]["parse_status"], "filtered")

    def test_cross_bucket_layout_rng_and_scores_match_across_workers_and_batch_sizes(self):
        lengths = [52, 200, 400, 600, 747]
        expected = dict(zip(lengths, (128, 256, 512, 768, 768)))
        for name in self.names:
            for path in (self.root / "probes" / name).glob("probe_shard*.json"):
                document = runner.read_json(path)
                for item in document["items"]:
                    item["question"] = f"TOKENS={lengths[item['question_id'] % len(lengths)]}"
                runner.atomic_write(path, document)

        serial = self.execute("buckets_serial", 1, 2)
        parallel = self.execute("buckets_parallel", 4, 5)
        self.assertEqual(self.artifacts(serial), self.artifacts(parallel))
        for path in (serial / "chunks").glob("*.json"):
            chunk = runner.read_json(path)
            for row in chunk["rows"]:
                canvas = expected[row["prompt_tokens"]]
                self.assertEqual(row["canvas_bucket"], canvas)
                self.assertEqual(chunk["chunk"]["canvas_bucket"], canvas)
                self.assertEqual(len(row["noise"]), canvas)
        metrics = runner.read_json(serial / "metrics/ai2d.json")
        self.assertEqual({key: value["n"] for key, value in metrics["by_canvas_bucket"].items()},
                         {"128": 3, "256": 3, "512": 3, "768": 4})
        records = [json.loads(line) for line in (parallel / "records/ai2d.jsonl").read_text().splitlines()]
        self.assertEqual({record["question_id"]: record["canvas_bucket"] for record in records[:-1]},
                         {index: expected[lengths[index % len(lengths)]] for index in range(13)})
        with self.assertRaisesRegex(ValueError, r"ai2d:.*required_canvas.*759"):
            self.execute("too_small", 1, 2, canvas_policy="fixed:128")
        self.assertFalse((self.root / "too_small").exists())

    def test_legacy_and_bucket_receipts_cannot_be_compared(self):
        legacy = self.execute("legacy", 1, 2, canvas_policy="legacy_128")
        bucketed = self.execute("bucketed", 1, 2)
        with self.assertRaisesRegex(ValueError, "eval_identity.*canvas_policy"):
            compare(legacy, bucketed)

    def test_resume_reassigns_only_missing_chunks_and_rejects_dirty_identity(self):
        reference = self.execute("reference", 1, 2)
        partial = self.execute("partial", 4, 2, stage="infer")
        for number in (0, 3, 7):
            runner.chunk_path(partial, number).unlink()
        kept = runner.chunk_path(partial, 1)
        receipt = runner.read_json(kept)
        runner.atomic_write(kept, {**receipt, "eval_identity": {**receipt["eval_identity"], "num_steps": 999}})
        with self.assertRaisesRegex(ValueError, "dirty VQA chunk"):
            self.execute("partial", 2, 2, stage="infer", resume=True)
        runner.atomic_write(kept, receipt)
        kept_mtime = kept.stat().st_mtime_ns
        with self.assertRaisesRegex(ValueError, "missing 3 of 10"):
            runner.score_run(partial)
        with self.assertRaisesRegex(ValueError, "batch must match"):
            self.execute("partial", 2, 4, stage="infer", resume=True)
        self.execute("partial", 2, 2, stage="infer", resume=True, attempt_id="retry")
        self.assertEqual(kept.stat().st_mtime_ns, kept_mtime)
        plan = runner.read_json(partial / "attempts/retry/plan.json")
        self.assertEqual([chunk["id"] for chunk in plan["pending"]], [0, 3, 7])
        run.main(["--stage", "score", "--run-dir", str(partial)])
        self.assertEqual(self.artifacts(reference), self.artifacts(partial))
        with self.assertRaisesRegex(FileExistsError, "already completed"):
            runner.score_run(partial)

    def test_multinode_reuses_one_snapshot_even_when_rank_zero_already_finished(self):
        reference = self.execute("reference", 1, 2)
        for rank in (0, 1):
            result = self.execute("distributed", 2, 2, stage="infer", num_nodes=2, node_rank=rank, attempt_id="first")
        runner.score_run(result)
        self.assertEqual(self.artifacts(reference), self.artifacts(result))

    def test_single_worker_launcher_assigns_visible_ordinals_and_logs(self):
        with mock.patch("torch.cuda.device_count", return_value=8):
            self.assertEqual(runner.local_devices("cuda", "auto"), [f"cuda:{value}" for value in range(8)])
            self.assertEqual(runner.local_devices("cuda", "2,6"), ["cuda:2", "cuda:6"])
            with self.assertRaises(ValueError):
                runner.local_devices("cuda", "2,2")
        attempt = self.root / "attempt"
        attempt.mkdir()
        with mock.patch.object(runner.subprocess, "Popen", side_effect=[
                mock.Mock(poll=lambda: 0), mock.Mock(poll=lambda: 0)]) as popen:
            runner.launch_workers(self.root, attempt, [2, 3], ["cuda:0", "cuda:1"], 5, self.profile["config"])
        self.assertEqual([call.args[0][-3:] for call in popen.call_args_list],
                         [["2", "cuda:0", "5"], ["3", "cuda:1", "5"]])
        self.assertTrue((attempt / "worker-0003.log").is_file())


class CompareTest(unittest.TestCase):
    def test_clustered_delta_ci_and_both_mcnemar_tests(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            identity = {"benchmark": "ai2d", "dataset_fingerprint": "same",
                        "prompt_policy": {"append_short_answer": False}, "num_steps": 16, "cfg_scale": 1.,
                        "rng_mode": "per_question_v1", "seed": 0, "visual_protocol": "single_image",
                        "scorer_version": "reference_v1"}
            for model, successes in (("a", [0, 0, 1, 1]), ("b", [1, 1, 1, 1])):
                output = root / model
                runner.atomic_write(output / "run.json", {"eval_identity": {"ai2d": identity},
                                                         "model_identity": {"checkpoint_path": f"{model}.pt"}})
                runner.atomic_write(output / "COMPLETED.json", {})
                runner.atomic_write(output / "records/ai2d.jsonl", [
                    {"question_id": qid, "group_id": qid // 2, "category": ("first", "second")[qid // 2],
                     "score": float(valid), "correct": bool(valid), "prediction": "B", "parse_status": "ok"}
                    for qid, valid in enumerate(successes)], jsonl=True)
            args = root / "a", root / "b"
            report = compare(*args)["benchmarks"]["ai2d"]
            self.assertEqual(report["difference_b_minus_a"], .5)
            self.assertEqual(report["cluster_bootstrap_ci95"], [0., 1.])
            self.assertEqual(report["categories"]["first"]["difference_b_minus_a"], 1.)
            self.assertEqual(report["categories"]["second"]["difference_b_minus_a"], 0.)
            self.assertEqual(report["mcnemar"]["b_only_correct"], 2)
            self.assertAlmostEqual(report["mcnemar"]["exact_p"], .5)
            self.assertAlmostEqual(report["mcnemar"]["continuity_corrected_p"], .4795001222)
            with mock.patch("builtins.print"):
                compare_main([*map(str, args), "--bench", "ai2d", "--output-dir", str(root / "report")])
            self.assertIn("+50.00", (root / "report/comparison.md").read_text())
            self.assertTrue((root / "report/comparison.json").is_file())
            for field, difference in (("num_steps", 8), ("prompt_policy", {"append_short_answer": True})):
                with self.subTest(field=field):
                    run_path = root / "b/run.json"
                    document = runner.read_json(run_path)
                    runner.atomic_write(run_path, {**document, "eval_identity": {"ai2d": {**identity, field: difference}}})
                    with self.assertRaisesRegex(ValueError, field):
                        compare(*args)
                    contrast = compare(*args, allow_protocol_diff=True)
                    self.assertEqual(contrast["comparison"], "protocol_contrast")
                    self.assertEqual(list(contrast["benchmarks"]["ai2d"]["protocol_diff"]), [field])
