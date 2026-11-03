"""CPU regression checks for the standalone benchmark suite, not benchmark runs."""

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from PIL import Image

from evaluation.vqa.benchmarks import BENCHMARKS, select_benchmarks
from evaluation.vqa.build_probes import build_probe, local_tokenizer
from evaluation.vqa.run import predict_probe
from evaluation.vqa.score import score_files
from evaluation.vqa.submission import make_submission
from evaluation.vqa.suite import commands, load_config, runtime_environment, summarize


class SuiteTest(unittest.TestCase):
    def test_reference_benchmarks_counts_and_submission_are_fixed(self):
        from juice.eval.vqa_probes import BENCHES

        self.assertEqual(set(BENCHMARKS), set(BENCHES))
        self.assertEqual(len(select_benchmarks("all")), 11)
        self.assertNotIn("vqav2_testdev", select_benchmarks("all"))
        self.assertEqual(BENCHMARKS["gqa"]["shards"], [3145, 3145, 3144, 3144])
        self.assertEqual(BENCHMARKS["mmmu"]["kept"], 622)
        self.assertEqual(BENCHMARKS["pope"]["metric"], "accuracy")
        self.assertEqual(select_benchmarks("vqav2_testdev"), ["vqav2_testdev"])
        with self.assertRaises(ValueError):
            select_benchmarks("bucket_gqa_train")

    def test_configuration_and_environment_do_not_change_global_state(self):
        config = load_config()
        before = dict(os.environ)
        with tempfile.TemporaryDirectory() as directory:
            config["output_root"] = directory
            environment = runtime_environment(config)
        self.assertEqual(environment["HF_HUB_OFFLINE"], "1")
        self.assertEqual(environment["JUICE_T5_DIR"], config["t5_dir"])
        self.assertEqual(dict(os.environ), before)
        self.assertTrue(config["text_head"].startswith("/horizon-bucket/"))

    def test_prepare_and_run_commands_cover_the_reference_shards(self):
        config = load_config()
        config["checkpoint"] = "/models/uflow.pt"
        preparation = commands(config, "prepare", select_benchmarks("all"))
        self.assertEqual(len(preparation), 11)
        vqav2 = preparation[0]
        self.assertIn("--coco-val2017", vqav2)
        running = commands(config, "run", ["gqa"])
        self.assertEqual(len(running), 4)
        self.assertTrue(all("--checkpoint" in command and "--text-head" in command for command in running))
        self.assertTrue(all("--batch" in command and "--seed" in command for command in running))
        self.assertEqual(len(commands(config, "run", ["vqav2_n1000"])), 1)
        with self.assertRaises(ValueError):
            commands(config, "score", ["vqav2_testdev"])

    def test_summary_has_no_fabricated_results_and_uses_correct_metrics(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "metrics").mkdir()
            (root / "metrics/gqa.json").write_text(json.dumps(
                {"category": "vqa", "bench": "gqa", "accuracy": .6,
                 "inference": {"checkpoint": "same", "steps": 16}}))
            report = summarize(root, ["gqa", "mme"])
        self.assertEqual(report["benchmarks"]["gqa"]["value"], .6)
        self.assertEqual(report["benchmarks"]["mme"]["status"], "not_scored")
        self.assertFalse(report["complete"])


class PreparationTest(unittest.TestCase):
    def test_local_tokenizer_never_downloads_or_writes_to_bucket(self):
        with mock.patch("transformers.AutoTokenizer.from_pretrained") as loader:
            local_tokenizer("/readonly/t5")
        self.assertTrue(loader.call_args.kwargs["local_files_only"])

    def test_builder_records_counts_and_refuses_existing_or_bucket_outputs(self):
        result = {"shards": [[{"question_id": 7, "image_file": "/readonly/image.png"}]],
                  "drops": [], "annotations": [{"question_id": 7}]}
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch("evaluation.vqa.build_probes.build", return_value=result):
                report = build_probe("vqav2_n1000", directory, directory + "/probes",
                                     tokenizer=object(), images="/readonly/val2014", coco_val2017="/readonly/val2017")
                self.assertEqual(report["kept"], 1)
                self.assertFalse(report["reference_counts_match"])
                self.assertTrue((Path(directory) / "probes/vqav2_n1000/BUILD_COMPLETED.json").is_file())
                with self.assertRaises(FileExistsError):
                    build_probe("vqav2_n1000", directory, directory + "/probes", tokenizer=object(),
                                images="/readonly/val2014", coco_val2017="/readonly/val2017")
        with self.assertRaises(ValueError):
            build_probe("gqa", "/readonly/gqa", "/horizon-bucket/robot_lab/probes", tokenizer=object())


class InferenceTest(unittest.TestCase):
    def test_reference_scientific_symbols_and_unknown_tokens_are_not_extra_filtered(self):
        from tests.test_simulation_eval import make_policy

        class Tokenizer:
            unk_token_id = 99

            def __call__(self, texts, **kwargs):
                return {"input_ids": [[2, 99, 1] for text in texts]}

        policy = make_policy()
        policy.text_encoder.tokenizer = Tokenizer()
        images = [Image.new("RGB", (224, 224))]
        encoded = policy._encode(images, ["What is λ?"], domain="vqa")
        self.assertEqual(encoded["instruction"].shape, (1, 6, 8))
        with self.assertRaisesRegex(ValueError, "English"):
            policy._encode(images, ["What is λ?"], domain="trajectory")

    def test_batch_partitioning_reuses_seed_plus_batch_start_and_never_reads_answers(self):
        class Policy:
            generator = torch.Generator()

            def answer(self, images, questions):
                self.assert_no_reference(questions)
                return [str(value) for value in torch.randint(10000, (len(images),), generator=self.generator).tolist()]

            def assert_no_reference(self, questions):
                if any("secret" in question for question in questions):
                    raise AssertionError("reference answer leaked")

        with tempfile.TemporaryDirectory() as folder:
            Image.new("RGB", (8, 8)).save(Path(folder) / "sample.png")
            items = [{"question_id": index, "question": "What color?", "answer": "secret", "image_file": "sample.png"}
                     for index in range(7)]
            full = predict_probe(Policy(), items, folder, 2, seed=3)
            first = predict_probe(Policy(), items, folder, 2, seed=3, max_batches=2)
            second = predict_probe(Policy(), items, folder, 2, seed=3, skip_batches=2)
            self.assertEqual(full, first + second)


class ScoringTest(unittest.TestCase):
    def test_scoring_and_summary_reject_every_inference_identity_mismatch(self):
        fields = ("checkpoint", "weight_variant", "text_head", "protocol", "steps", "seed", "batch",
                  "cfg_scale", "precision", "text_policy", "text_canvas", "answer_window", "t5_dir", "vision_dir")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "metrics").mkdir()
            (root / "probe_shard0.json").write_text(json.dumps({"items": [
                {"question_id": index, "n_options": 2, "options": ["red", "blue"], "answer_letter": "A"}
                for index in (1, 2)]}))
            (root / "drops.json").write_text(json.dumps({"funnel": {"dropped": 0}}))
            metadata = {"category": "vqa", "bench": "ai2d", "checkpoint": "same"}
            first, second = root / "first.json", root / "second.json"
            first.write_text(json.dumps({"meta": metadata, "rows": [{"question_id": 1, "answer": "A"}]}))
            (root / "metrics/gqa.json").write_text(json.dumps(
                {"category": "vqa", "bench": "gqa", "accuracy": .6, "inference": metadata}))
            for field in (None, *fields):
                with self.subTest(field=field):
                    modified = dict(metadata)
                    if field is not None:
                        modified[field] = "different"
                    second.write_text(json.dumps({"meta": modified, "rows": [{"question_id": 2, "answer": "A"}]}))
                    (root / "metrics/ai2d.json").write_text(json.dumps(
                        {"category": "vqa", "bench": "ai2d", "accuracy": .6, "inference": modified}))
                    if field is None:
                        self.assertEqual(score_files("ai2d", root, [first, second])["accuracy"], 1)
                        self.assertTrue(summarize(root, ["gqa", "ai2d"])["complete"])
                    else:
                        with self.assertRaisesRegex(ValueError, "versions"):
                            score_files("ai2d", root, [first, second])
                        with self.assertRaisesRegex(ValueError, "versions"):
                            summarize(root, ["gqa", "ai2d"])

    def test_mcq_full_set_accuracy_and_probe_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            probe = root / "probe_shard0.json"
            probe.write_text(json.dumps({"items": [
                {"question_id": index, "n_options": 2, "options": ["red", "blue"], "answer_letter": "A"}
                for index in (1, 2)]}))
            (root / "drops.json").write_text(json.dumps({"funnel": {"dropped": 1}}))
            answer_file = root / "answers.json"
            metadata = {"category": "vqa", "bench": "ai2d", "probe": str(probe),
                        "probe_sha256": hashlib.sha256(probe.read_bytes()).hexdigest(),
                        "checkpoint": "model", "text_head": "head", "protocol": "uflow_separate_question_answer_v1"}
            answer_file.write_text(json.dumps({"meta": metadata, "rows": [
                {"question_id": 1, "answer": "A"}, {"question_id": 2, "answer": "B"}]}))
            metrics = score_files("ai2d", root, [answer_file])
            self.assertEqual(metrics["accuracy"], .5)
            self.assertAlmostEqual(metrics["full_set_accuracy"], 1 / 3)
            metadata["probe_sha256"] = "bad"
            answer_file.write_text(json.dumps({"meta": metadata, "rows": [
                {"question_id": 1, "answer": "A"}, {"question_id": 2, "answer": "B"}]}))
            with self.assertRaisesRegex(ValueError, "probe"):
                score_files("ai2d", root, [answer_file])

    def test_testdev_submission_is_complete_and_not_a_local_score(self):
        questions = {"testdev": [2, 4], "test": [1, 2, 3, 4]}
        rows = [{"question_id": 2, "answer": "yes"}, {"question_id": 4, "answer": "blue"}]
        result = make_submission(rows, questions)
        self.assertEqual(result, [{"question_id": 1, "answer": ""}, {"question_id": 2, "answer": "yes"},
                                  {"question_id": 3, "answer": ""}, {"question_id": 4, "answer": "blue"}])
        for invalid in (rows[:1], rows + rows[:1], rows + [{"question_id": 99, "answer": "x"}]):
            with self.assertRaises(ValueError):
                make_submission(invalid, questions)


if __name__ == "__main__":
    unittest.main()
