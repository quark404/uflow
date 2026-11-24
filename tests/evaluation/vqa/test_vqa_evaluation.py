"""Standalone VQA suite regression. Last modified: 2026-11-23."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from PIL import Image

from evaluation.vqa.core.registry import BENCHMARKS, select_benchmarks
from evaluation.vqa.core.probes import build_probe, local_tokenizer
from evaluation.vqa.core.runner import predict_probe
from evaluation.vqa.core.runner import check_inputs, load_profile, run_commands, run_profile
from evaluation.vqa.core.metrics import score_files
from evaluation.vqa.core.runner import commands, load_config, runtime_environment, summarize


class SuiteTest(unittest.TestCase):
    def test_checkpoint_trend_shares_encoders_and_records_full_coverage(self):
        from evaluation.vqa.analysis.checkpoints import run
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(os.environ):
            root = Path(directory)
            probe = root / "probes/vqav2_n1000"
            probe.mkdir(parents=True)
            (probe / "probe_shard0.json").write_text(json.dumps({
                "meta": {}, "items": [{"question_id": index} for index in range(1000)]}))
            checkpoints = [root / f"{step}.pt" for step in (5000, 10000)]
            for checkpoint in checkpoints:
                checkpoint.touch()
            config = SimpleNamespace(text_canvas=128, qa_answer_window=32)
            policy = mock.Mock(config=config, vqa_metadata={
                "protocol": "uflow_separate_question_answer_v1", "answer_start": 0,
                "answer_window": 32, "text_canvas": 128, "cfg_scale": 1., "precision": "bf16"})
            payloads = [{"step": step, "architecture": {}, "objective_names": [],
                         "validation_split_sha256": "fixed", "config": vars(config), "ema_fast": {}}
                        for step in (5000, 10000)]
            profile = {"config": {"text_head": "head", "t5_dir": "text", "vision_dir": "vision"},
                       "probe_root": str(root / "probes"), "image_root": directory}

            def predictions(policy, items, image_root, batch, **kwargs):
                kwargs["diagnostics"].extend(
                    {"empty_reason": "first_eos", "state_finite": True, "logits_finite": True}
                    for item in items)
                return [{"question_id": item["question_id"], "answer": ""} for item in items]

            with mock.patch("evaluation.vqa.analysis.checkpoints.load_profile", return_value=profile), \
                    mock.patch("evaluation.vqa.analysis.checkpoints.check_inputs"), \
                    mock.patch("evaluation.vqa.analysis.checkpoints.runtime_environment",
                               return_value={key: str(root / "cache") for key in ("HF_HOME", "TORCH_HOME", "XDG_CACHE_HOME", "TMPDIR")}), \
                    mock.patch("evaluation.vqa.analysis.checkpoints.torch.load", side_effect=payloads), \
                    mock.patch("evaluation.vqa.analysis.checkpoints.CheckpointPolicy.from_checkpoint", return_value=policy) as loading, \
                    mock.patch("evaluation.vqa.analysis.checkpoints.predict_probe", side_effect=predictions), \
                    mock.patch("evaluation.vqa.analysis.checkpoints.head_controls", return_value={"control": True}), \
                    mock.patch("evaluation.vqa.analysis.checkpoints.score_files",
                               return_value={"n": 1000, "accuracy": 0., "per_answer_type": {}}):
                run([str(path) for path in checkpoints], root / "results")
            loading.assert_called_once()
            policy.model.load_state_dict.assert_called_once_with({}, strict=True)
            results = json.loads((root / "results/summary.json").read_text())
            self.assertEqual([row["step"] for row in results], [5000, 10000])
            self.assertEqual([row["empty"] for row in results], [1000, 1000])
            self.assertTrue((root / "results/COMPLETED.json").is_file())

    def test_reference_benchmarks_use_only_vqav2_n1000(self):
        from juice.eval.vqa_probes import MCQ_BENCHES, SHORT_ANSWER_BENCHES

        self.assertEqual(set(BENCHMARKS), set(SHORT_ANSWER_BENCHES + MCQ_BENCHES))
        self.assertEqual(len(select_benchmarks("all")), 11)
        self.assertNotIn("vqav2_testdev", select_benchmarks("all"))
        self.assertEqual(BENCHMARKS["gqa"]["shards"], [3145, 3145, 3144, 3144])
        self.assertEqual(BENCHMARKS["mmmu"]["kept"], 622)
        self.assertEqual(BENCHMARKS["pope"]["metric"], "accuracy")
        self.assertEqual(select_benchmarks("gqa, ai2d"), ["gqa", "ai2d"])
        for invalid in ("bucket_gqa_train", "vqav2_testdev", "vqav2_val", "gqa,gqa", ""):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                select_benchmarks(invalid)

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
        self.assertTrue(config["source_root"].startswith(
            "/horizon-bucket/robot_lab/users/yaoting.huang-labs/evaluation/vqa/"))

    def test_run_commands_cover_the_reference_shards(self):
        config = load_config()
        config["checkpoint"] = "/models/uflow.pt"
        running = commands(config, "run", ["gqa"])
        self.assertEqual(len(running), 4)
        self.assertTrue(all("--checkpoint" in command and "--text-head" in command for command in running))
        self.assertTrue(all("--batch" in command and "--seed" in command for command in running))
        self.assertEqual(len(commands(config, "run", ["vqav2_n1000"])), 1)

    def test_published_bucket_probes_are_read_only_and_results_stay_separate(self):
        config = load_config()
        config["checkpoint"] = "/models/uflow.pt"
        bucket = "/horizon-bucket/robot_lab/users/yaoting.huang-labs/evaluation/vqa/vqav2/v1"
        running = commands(config, "run", ["vqav2_n1000"], probe_root=bucket + "/probes", image_root=bucket)
        command = running[0]
        self.assertEqual(command[command.index("--probe") + 1], bucket + "/probes/vqav2_n1000/probe_shard0.json")
        self.assertEqual(command[command.index("--image-root") + 1], bucket)
        self.assertTrue(command[command.index("--out") + 1].startswith(config["output_root"]))
        scoring = commands(config, "score", ["vqav2_n1000"], probe_root=bucket + "/probes")[0]
        self.assertEqual(scoring[scoring.index("--probe-dir") + 1], bucket + "/probes/vqav2_n1000")
        self.assertTrue(scoring[scoring.index("--out") + 1].startswith(config["output_root"]))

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
            with mock.patch("evaluation.vqa.core.probes.build", return_value=result):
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


class RunProfileTest(unittest.TestCase):
    def test_profile_uses_bucket_benchmarks_and_an_explicit_checkpoint(self):
        profile = load_profile(checkpoint="/models/native.pt")
        self.assertEqual(profile["model"], "uflow")
        self.assertEqual(profile["benchmarks"], ["vqav2_n1000"])
        self.assertEqual(profile["config"]["checkpoint"], "/models/native.pt")
        self.assertEqual(profile["probe_root"], profile["image_root"] + "/probes")
        self.assertEqual(profile["image_root"],
                         "/horizon-bucket/robot_lab/users/yaoting.huang-labs/evaluation/vqa/reference_20261104_v1")
        self.assertEqual(profile["config"]["weights"], "ema_fast")
        jobs = run_commands(profile)
        self.assertEqual(len(jobs), 2)
        self.assertEqual(jobs[0][2], "evaluation.vqa.core.runner")
        self.assertEqual(jobs[1][2], "evaluation.vqa.core.metrics")
        self.assertIn(profile["probe_root"] + "/vqav2_n1000/probe_shard0.json", jobs[0])

    def test_default_profile_does_not_silently_select_an_old_debug_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "set --checkpoint"):
            load_profile()

    def test_result_root_precedence_and_unique_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.dict(os.environ, {"UFLOW_EVAL_RESULT_ROOT": folder + "/platform"}):
                environment_profile = load_profile(checkpoint="/models/native.pt")
                explicit_profile = load_profile(result_root=folder + "/explicit", checkpoint="/models/native.pt",
                                                batch=2, device="cpu")
                another_profile = load_profile(result_root=folder + "/explicit", checkpoint="/models/native.pt")
            self.assertTrue(environment_profile["config"]["output_root"].startswith(folder + "/platform/"))
            self.assertTrue(explicit_profile["config"]["output_root"].startswith(folder + "/explicit/"))
            self.assertNotEqual(explicit_profile["config"]["output_root"], another_profile["config"]["output_root"])
            self.assertEqual(explicit_profile["config"]["checkpoint"], "/models/native.pt")
            self.assertEqual(explicit_profile["config"]["batch"], 2)
            self.assertEqual(explicit_profile["config"]["device"], "cpu")
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_dry_run_does_not_create_outputs_check_inputs_or_initialize_models(self):
        with tempfile.TemporaryDirectory() as folder:
            profile = load_profile(result_root=folder + "/results", checkpoint="/models/native.pt")
            with mock.patch("evaluation.vqa.core.runner.check_inputs") as checking:
                with mock.patch("evaluation.vqa.core.runner.subprocess.Popen") as process:
                    with mock.patch("builtins.print"):
                        run_profile(profile, dry_run=True)
            checking.assert_not_called()
            process.assert_not_called()
            self.assertFalse(Path(profile["config"]["output_root"]).exists())
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_bucket_and_tracked_repository_outputs_are_rejected(self):
        for root in ("/horizon-bucket", "/horizon-bucket/robot_lab/users/yaoting.huang-labs/evaluation/results",
                     str(Path(__file__).resolve().parents[3] / "evaluation/vqa/results")):
            with self.subTest(root=root), self.assertRaisesRegex(ValueError, "never bucket"):
                load_profile(result_root=root, checkpoint="/models/native.pt")
        with self.assertRaisesRegex(ValueError, "positive"):
            load_profile(batch=0)

    def test_cli_checkpoint_is_relative_to_working_directory(self):
        profile = load_profile(checkpoint="models/native.pt")
        self.assertEqual(profile["config"]["checkpoint"], str(Path.cwd() / "models/native.pt"))

    def test_benchmark_and_prepared_asset_overrides_generate_the_whole_suite(self):
        profile = load_profile(bench="all", probe_root="prepared/probes", image_root="prepared",
                               checkpoint="/models/native.pt")
        self.assertEqual(profile["benchmarks"], list(BENCHMARKS))
        self.assertEqual(profile["probe_root"], str(Path.cwd() / "prepared/probes"))
        self.assertEqual(profile["image_root"], str(Path.cwd() / "prepared"))
        jobs = run_commands(profile)
        running = [command for command in jobs if command[2] == "evaluation.vqa.core.runner"]
        scoring = [command for command in jobs if command[2] == "evaluation.vqa.core.metrics"]
        self.assertEqual(len(running), 41)
        self.assertEqual(len(scoring), 11)
        self.assertTrue(all(profile["image_root"] in command for command in running))
        self.assertEqual({command[command.index("--bench") + 1] for command in scoring}, set(BENCHMARKS))
        self.assertNotIn("vqav2_testdev", " ".join(" ".join(command) for command in jobs))
        with self.assertRaisesRegex(ValueError, "only vqav2_n1000"):
            load_profile(bench="vqav2_testdev")

    def test_failed_probe_build_is_rejected_before_outputs_or_inference(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            probe = root / "probes/gqa"
            probe.mkdir(parents=True)
            (probe / "BUILD_FAILED.json").write_text("{}")
            profile = load_profile(bench="gqa", probe_root=str(root / "probes"),
                                   image_root=folder, result_root=str(root / "results"),
                                   checkpoint="/models/native.pt")
            with self.assertRaisesRegex(ValueError, "preparation failed"):
                run_profile(profile)
            self.assertFalse((root / "results").exists())

    def test_mcq_probe_does_not_require_a_separate_annotations_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            profile = load_profile(result_root=folder, checkpoint="/models/native.pt")
            for filename in ("checkpoint.pt", "config.json", "model.safetensors"):
                (root / filename).touch()
            for field in ("t5_dir", "vision_dir", "text_head"):
                profile["config"][field] = folder
            profile["config"]["checkpoint"] = str(root / "checkpoint.pt")
            profile["probe_root"], profile["image_root"] = folder, folder
            profile["benchmarks"] = ["ai2d"]
            probe = root / "ai2d"
            probe.mkdir()
            for filename in ("drops.json", *(f"probe_shard{shard}.json" for shard in range(4))):
                (probe / filename).touch()
            check_inputs(profile)

    def test_bucket_publication_must_finish_before_a_run_is_created(self):
        with tempfile.TemporaryDirectory() as folder:
            profile = load_profile(result_root=folder, checkpoint="/models/native.pt",
                                   probe_root="/horizon-bucket/unit-test-bundle/probes",
                                   image_root="/horizon-bucket/unit-test-bundle")
            with mock.patch.object(Path, "is_file", autospec=True,
                                   side_effect=lambda path: path.name != "TRANSFER_COMPLETED.json"):
                with self.assertRaisesRegex(FileNotFoundError, "TRANSFER_COMPLETED.json"):
                    run_profile(profile)
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_missing_checkpoint_fails_before_creating_a_run(self):
        with tempfile.TemporaryDirectory() as folder:
            profile = load_profile(result_root=folder + "/results", checkpoint=folder + "/missing.pt")
            with self.assertRaisesRegex(FileNotFoundError, "not visible"):
                run_profile(profile)
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_runner_records_completed_and_failed_runs_without_overwriting(self):
        for failed in (False, True):
            with self.subTest(failed=failed), tempfile.TemporaryDirectory() as folder:
                profile = load_profile(result_root=folder, checkpoint="/models/native.pt")
                root = Path(profile["config"]["output_root"])
                with mock.patch("evaluation.vqa.core.runner.check_inputs"):
                    with mock.patch("evaluation.vqa.core.runner.run_commands", return_value=[]):
                        with mock.patch("evaluation.vqa.core.runner.summarize", return_value={"complete": not failed}):
                            with mock.patch("builtins.print"):
                                if failed:
                                    with self.assertRaisesRegex(RuntimeError, "without all"):
                                        run_profile(profile)
                                else:
                                    run_profile(profile)
                                with self.assertRaises(FileExistsError):
                                    run_profile(profile)
                self.assertTrue((root / "run.json").is_file())
                self.assertTrue((root / "run.log").is_file())
                self.assertEqual((root / "COMPLETED.json").exists(), not failed)
                self.assertEqual((root / "FAILED.json").exists(), failed)
                self.assertEqual((root / "summary.json").exists(), not failed)


class InferenceTest(unittest.TestCase):
    def test_native_runner_loads_policy_and_preserves_receipt_protocol(self):
        from types import SimpleNamespace

        from evaluation.vqa.core.runner import shard_main as run_shard
        from juice.model.pipeline import SHORT_ANSWER

        policy = SimpleNamespace(config=SimpleNamespace(qa_answer_window=32, text_canvas=128),
                                 vqa_metadata={"protocol": "uflow_separate_question_answer_v1",
                                               "answer_start": 0, "answer_window": 32,
                                               "text_canvas": 128, "cfg_scale": 1., "precision": "fp32"},
                                 answer=mock.Mock(return_value=["blue"]))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            Image.new("RGB", (8, 8)).save(root / "sample.png")
            probe = root / "probe_shard0.json"
            question = f"What color? {SHORT_ANSWER}"
            probe.write_text(json.dumps({"meta": {"bench": "vqav2_n1000"}, "items": [
                {"question_id": 7, "question": question, "image_file": "sample.png"}]}))
            destination = root / "answers.json"
            enabled_destination = root / "answers_cued.json"
            shard_args = ["--checkpoint", "/models/native.pt", "--text-head", "/models/text_head",
                          "--probe", str(probe), "--image-root", folder, "--device", "cpu",
                          "--batch", "1", "--steps", "4", "--seed", "3"]
            with mock.patch.dict(os.environ):
                with mock.patch("juice.model.inference.CheckpointPolicy.from_checkpoint", return_value=policy) as loader:
                    with mock.patch("builtins.print"):
                        run_shard([*shard_args, "--out", str(destination)])
                        run_shard([*shard_args, "--out", str(enabled_destination), "--append-short-answer"])
            self.assertEqual(loader.call_args_list, [
                mock.call("/models/native.pt", device="cpu", weights="ema_fast",
                          steps=4, seed=3, text_head="/models/text_head", cfg_scale=None)] * 2)
            self.assertEqual([call.args[1] for call in policy.answer.call_args_list], [["What color?"], [question]])
            result = json.loads(destination.read_text())
            enabled = json.loads(enabled_destination.read_text())
            self.assertIs(result["meta"]["append_short_answer"], False)
            self.assertIs(enabled["meta"]["append_short_answer"], True)
            self.assertEqual(enabled["rows"], result["rows"])
            self.assertEqual(enabled["meta"]["text_canvas"], result["meta"]["text_canvas"])
            self.assertEqual(enabled["meta"]["answer_window"], result["meta"]["answer_window"])
            self.assertNotIn("probe_sha256", result["meta"])
        self.assertEqual(result["rows"], [{"question_id": 7, "answer": "blue"}])
        self.assertEqual(result["meta"]["model_adapter"], "uflow")
        self.assertEqual(result["meta"]["protocol"], "uflow_separate_question_answer_v1")
        self.assertEqual(result["meta"]["answer_start"], 0)
        self.assertEqual(result["meta"]["answer_window"], 32)
        self.assertEqual(result["meta"]["text_canvas"], 128)

    def test_reference_scientific_symbols_and_unknown_tokens_are_not_extra_filtered(self):
        from types import SimpleNamespace
        from juice.model.inference import CheckpointPolicy
        from juice.model.representations import TextBatch
        from tests.helpers.vla import model

        class FakeText:
            def tokenize(self, texts):
                ids = torch.tensor([[2, 1, 0, 0, 0, 0]] * len(texts))
                return TextBatch.from_ids(ids, ids.ne(0))

            def encode(self, batch, dtype):
                return torch.zeros(len(batch.ids), 6, 8, dtype=dtype)

        class Tokenizer:
            unk_token_id = 99

            def __call__(self, texts, **kwargs):
                return {"input_ids": [[2, 99, 1] for text in texts]}

        network = model()
        config = SimpleNamespace(action_horizon=5, text_canvas=6, image_size=224)
        text = FakeText()
        text.tokenizer = Tokenizer()
        policy = CheckpointPolicy(network, config, {}, lambda pixels: torch.zeros(len(pixels), 4, 8), text)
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
    def test_vqav2_uses_ten_reference_soft_accuracy_and_requires_full_coverage(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "probe_shard0.json").write_text(json.dumps({"items": [
                {"question_id": identity} for identity in (1, 2)]}))
            (root / "drops.json").write_text(json.dumps({"funnel": {"dropped": 0}}))
            (root / "annotations.json").write_text(json.dumps({"annotations": [
                {"question_id": 1, "answer_type": "other",
                 "answers": [{"answer": answer} for answer in ["red"] * 3 + ["blue"] * 7]},
                {"question_id": 2, "answer_type": "other",
                 "answers": [{"answer": "blue"}] * 10}]}))
            answer_file = root / "answers.json"
            metadata = {"category": "vqa", "bench": "vqav2_n1000", "checkpoint": "same"}
            rows = [{"question_id": 1, "answer": "red"}, {"question_id": 2, "answer": "blue"}]
            answer_file.write_text(json.dumps({"meta": metadata, "rows": rows}))
            self.assertAlmostEqual(score_files("vqav2_n1000", root, [answer_file])["accuracy"], .95)
            answer_file.write_text(json.dumps({"meta": metadata, "rows": rows[:1]}))
            with self.assertRaisesRegex(ValueError, "every probe question"):
                score_files("vqav2_n1000", root, [answer_file])

    def test_scoring_and_summary_reject_every_inference_identity_mismatch(self):
        fields = ("checkpoint", "weight_variant", "text_head", "model_adapter", "protocol", "steps", "seed", "batch",
                  "cfg_scale", "precision", "text_policy", "text_canvas", "answer_window", "t5_dir", "vision_dir",
                  "append_short_answer")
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

    def test_mcq_full_set_accuracy(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            probe = root / "probe_shard0.json"
            probe.write_text(json.dumps({"items": [
                {"question_id": index, "n_options": 2, "options": ["red", "blue"], "answer_letter": "A"}
                for index in (1, 2)]}))
            (root / "drops.json").write_text(json.dumps({"funnel": {"dropped": 1}}))
            answer_file = root / "answers.json"
            metadata = {"category": "vqa", "bench": "ai2d", "probe": str(probe),
                        "checkpoint": "model", "text_head": "head", "protocol": "uflow_separate_question_answer_v1"}
            answer_file.write_text(json.dumps({"meta": metadata, "rows": [
                {"question_id": 1, "answer": "A"}, {"question_id": 2, "answer": "B"}]}))
            metrics = score_files("ai2d", root, [answer_file])
            self.assertEqual(metrics["accuracy"], .5)
            self.assertAlmostEqual(metrics["full_set_accuracy"], 1 / 3)

if __name__ == "__main__":
    unittest.main()
